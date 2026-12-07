// ---------------------------------------------------------------------------------------------
// Domain lint for the playground's JSON: question definitions and labeled rows.
// Errors block "Use these questions and rows"; warnings are advice.
// ---------------------------------------------------------------------------------------------
import { type DomainIssue, isObj, ptr } from "./json";

const TYPES = ["noul", "choice", "score", "spans"];
const LIMIT = 500;
const list = (xs: string[], max = 6) => (xs.length > max ? `${xs.slice(0, max).join(", ")}, …` : xs.join(", "));

type Push = (path: string, message: string, on?: DomainIssue["on"]) => void;
function collector() {
  const out: DomainIssue[] = [];
  const err: Push = (path, message, on) => out.length < LIMIT && out.push({ path, message, severity: "error", on });
  const warn: Push = (path, message, on) => out.length < LIMIT && out.push({ path, message, severity: "warning", on });
  return { out, err, warn };
}

export function lintQuestions(v: unknown): DomainIssue[] {
  const { out, err, warn } = collector();
  if (!isObj(v)) {
    err("", 'Questions must be an object: { "name": { "type", "instructions", "criteria" } }', "open");
    return out;
  }
  if (!Object.keys(v).length) warn("", "No questions yet", "open");
  for (const [name, q] of Object.entries(v)) {
    const p = ptr("", name);
    if (!isObj(q)) {
      err(p, "A question must be an object with type, instructions and criteria");
      continue;
    }
    const type = q.type;
    if (type === undefined) err(p, 'Missing "type" (noul, choice, score or spans)', "key");
    else if (typeof type !== "string" || !TYPES.includes(type)) err(ptr(p, "type"), `type must be one of ${TYPES.join(", ")}`);
    if (q.instructions === undefined) warn(p, 'Missing "instructions": the model reads them to understand the question', "key");
    else if (typeof q.instructions !== "string" || !q.instructions.trim()) warn(ptr(p, "instructions"), "instructions should be a non-empty string");

    const c = q.criteria;
    const cp = ptr(p, "criteria");
    if (type === "noul" && c !== undefined) {
      if (!isObj(c)) err(cp, 'noul criteria must be an object with "true" and/or "false"');
      else
        for (const [k, d] of Object.entries(c)) {
          if (k !== "true" && k !== "false") warn(ptr(cp, k), 'noul criteria only use the keys "true" and "false"', "key");
          else if (typeof d !== "string") warn(ptr(cp, k), "The description should be a string");
        }
    }
    if (type === "choice" || type === "spans") {
      const what = type === "choice" ? "options" : "labels";
      if (c === undefined) err(p, `Missing "criteria": an object of ${what} and their descriptions`, "key");
      else if (!isObj(c)) err(cp, `criteria must be an object of ${what} and their descriptions`);
      else {
        const n = Object.keys(c).length;
        if (type === "choice" && n < 2) err(cp, "A choice needs at least 2 options");
        if (type === "spans" && n < 1) err(cp, "Spans need at least 1 label");
        for (const [k, d] of Object.entries(c)) {
          if (typeof d !== "string") warn(ptr(cp, k), "The description should be a string");
          else if (!d.trim()) warn(ptr(cp, k), `Describe "${k}" so the model knows what it means`);
        }
      }
      if (type === "spans" && q.threshold !== undefined && !(typeof q.threshold === "number" && q.threshold >= 0 && q.threshold <= 1))
        warn(ptr(p, "threshold"), "threshold must be a number between 0 and 1");
    }
    if (type === "score") {
      if (c === undefined) err(p, 'Missing "criteria": an array of level descriptions, lowest first', "key");
      else if (!Array.isArray(c)) err(cp, "score criteria must be an array of level descriptions, lowest first");
      else {
        if (c.length < 2) err(cp, "A score needs at least 2 levels");
        c.forEach((d, i) => typeof d !== "string" && warn(ptr(cp, i), "A level description should be a string"));
      }
    }
    const known = new Set(["type", "instructions", "criteria", ...(type === "spans" ? ["threshold"] : [])]);
    for (const k of Object.keys(q)) if (!known.has(k)) warn(ptr(p, k), `Unknown field "${k}"`, "key");
  }
  return out;
}

/** Reads a span `path` like "body" or "items[0].name" out of an object state. */
function at(state: unknown, path: string): unknown {
  return path
    .split(/\.|\[|\]/)
    .filter(Boolean)
    .reduce<unknown>((o, k) => (o !== null && typeof o === "object" ? (o as Record<string, unknown>)[k] : undefined), state);
}

function lintAnswer(q: Record<string, unknown>, name: string, a: unknown, p: string, state: unknown, warn: Push) {
  if (a === null) return;
  const c = q.criteria;
  const probs = (keys: string[] | undefined) => {
    if (!isObj(a) || !("probabilities" in a)) return false;
    const pr = a.probabilities;
    if (!isObj(pr)) warn(ptr(p, "probabilities"), "probabilities must be an object of option → probability");
    else if (keys)
      for (const [k, v] of Object.entries(pr)) {
        if (!keys.includes(k)) warn(ptr(ptr(p, "probabilities"), k), `"${k}" is not an option of ${name} (${list(keys)})`, "key");
        else if (typeof v !== "number" || v < 0 || v > 1) warn(ptr(ptr(p, "probabilities"), k), "A probability must be a number from 0 to 1");
      }
    return true;
  };
  switch (q.type) {
    case "noul":
      if (typeof a === "boolean") return;
      if (typeof a === "number" && a >= 0 && a <= 1) return;
      warn(p, "Expected true or false (or a probability from 0 to 1)");
      return;
    case "choice": {
      const opts = isObj(c) ? Object.keys(c) : undefined;
      if (typeof a === "string") {
        if (opts && !opts.includes(a)) warn(p, `"${a}" is not an option of ${name} (${list(opts)})`);
        return;
      }
      if (!probs(opts)) warn(p, `Expected one of: ${opts ? list(opts) : "the options"}`);
      return;
    }
    case "score": {
      const levels = Array.isArray(c) ? c.length : undefined;
      if (typeof a === "number") {
        if (levels !== undefined && (a < 0 || a > levels - 1)) warn(p, `Score out of range: ${name} has levels 0 to ${levels - 1}`);
        return;
      }
      if (typeof a === "string") {
        if (Array.isArray(c) && !c.includes(a) && !(/^\d+$/.test(a) && Number(a) < c.length)) warn(p, `"${a}" is not a level of ${name}: use a number from 0 to ${c.length - 1}`);
        return;
      }
      if (!probs(levels ? Array.from({ length: levels }, (_, i) => String(i)) : undefined)) warn(p, `Expected a level number${levels ? ` from 0 to ${levels - 1}` : ""}`);
      return;
    }
    case "spans": {
      if (!Array.isArray(a)) {
        warn(p, 'Expected an array of spans: [{"label", "start", "end"}] or [{"label", "text"}]');
        return;
      }
      const labels = isObj(c) ? Object.keys(c) : undefined;
      a.forEach((s, i) => {
        const sp = ptr(p, i);
        if (!isObj(s)) return warn(sp, 'A span must be an object: {"label", "start", "end"} or {"label", "text"}');
        if (typeof s.label !== "string") warn(sp, 'Missing "label"', "open");
        else if (labels && !labels.includes(s.label)) warn(ptr(sp, "label"), `"${s.label}" is not a label of ${name} (${list(labels)})`);
        const path = s.path;
        if (path !== undefined && typeof path !== "string") return warn(ptr(sp, "path"), "path must be a string like \"body\" or \"items[0].name\"");
        const target = path ? at(state, path) : state;
        if (typeof target !== "string") {
          warn(path ? ptr(sp, "path") : sp, path ? `"${path}" is not a text field of the state` : 'The state is not text: add "path" to point at a text field', path ? "value" : "open");
          return;
        }
        if ("start" in s || "end" in s) {
          const { start, end } = s;
          if (!Number.isInteger(start) || !Number.isInteger(end)) warn(sp, "start and end must be whole numbers", "open");
          else if ((start as number) < 0 || (end as number) > target.length || (start as number) >= (end as number))
            warn(sp, `start/end must satisfy 0 ≤ start < end ≤ ${target.length} (the text length)`, "open");
        } else if ("text" in s) {
          if (typeof s.text !== "string" || !s.text) warn(ptr(sp, "text"), "text must be a non-empty string");
          else if (!target.includes(s.text)) warn(ptr(sp, "text"), `"${s.text}" does not appear in the ${path ? `"${path}" field` : "state"}`);
        } else warn(sp, 'A span needs "start" and "end", or "text"', "open");
      });
      return;
    }
  }
}

export function lintRows(rows: unknown, questions: Record<string, unknown> | undefined): DomainIssue[] {
  const { out, err, warn } = collector();
  if (!Array.isArray(rows)) return out;
  if (!rows.length) warn("", "No rows yet", "open");
  for (let i = 0; i < rows.length && out.length < LIMIT; i++) {
    const r = rows[i];
    const p = ptr("", i);
    if (!isObj(r)) {
      err(p, 'A row must be an object: {"state": …, "answers": {…}}');
      continue;
    }
    if (!("state" in r)) err(p, 'Missing "state"', "open");
    if (!("answers" in r)) err(p, 'Missing "answers"', "open");
    else if (!isObj(r.answers)) err(ptr(p, "answers"), "answers must be an object keyed by question name");
    for (const k of Object.keys(r)) if (k !== "state" && k !== "answers") warn(ptr(p, k), `Unknown field "${k}": rows have "state" and "answers"`, "key");
    if (!isObj(r.answers) || !questions) continue;
    const ap = ptr(p, "answers");
    if (!Object.keys(r.answers).length) warn(ap, "No answers: this row teaches nothing");
    for (const [name, a] of Object.entries(r.answers)) {
      const q = questions[name];
      if (!isObj(q)) warn(ptr(ap, name), `"${name}" is not a question (${list(Object.keys(questions))})`, "key");
      else lintAnswer(q, name, a, ptr(ap, name), r.state, warn);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// suggestions for the object editor
// ---------------------------------------------------------------------------------------------
export function suggestQuestionValue(path: string): string[] | undefined {
  return /^\/[^/]+\/type$/.test(path) ? TYPES : undefined;
}

export function suggestQuestionKey(parent: string): string[] | undefined {
  return /^\/[^/]+$/.test(parent) ? ["type", "instructions", "criteria", "threshold"] : undefined;
}

const unesc = (s: string) => s.replace(/~1/g, "/").replace(/~0/g, "~");

export function suggestRowValue(path: string, questions: Record<string, unknown> | undefined): string[] | undefined {
  const m = /^\/\d+\/answers\/([^/]+)(\/\d+\/label)?$/.exec(path);
  const q = m && questions?.[unesc(m[1])];
  if (!isObj(q) || !isObj(q.criteria)) return undefined;
  if (m![2] ? q.type === "spans" : q.type === "choice") return Object.keys(q.criteria);
  return undefined;
}

export function suggestRowKey(parent: string, questions: Record<string, unknown> | undefined): string[] | undefined {
  if (/^\/\d+$/.test(parent)) return ["state", "answers"];
  if (/^\/\d+\/answers$/.test(parent)) return questions ? Object.keys(questions) : undefined;
  if (/^\/\d+\/answers\/[^/]+\/\d+$/.test(parent)) return ["label", "start", "end", "text", "path"];
  return undefined;
}
