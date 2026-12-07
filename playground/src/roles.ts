// ---------------------------------------------------------------------------------------------
// Field roles: which JSON parts hunch defines (fixed), which names the user chooses (and must
// keep consistent across questions and rows), and which parts are free content.
// One source of truth for the raw editor, the tree editor, the labeling card and the anatomy view.
// ---------------------------------------------------------------------------------------------
import { h } from "./dom";
import { isObj, unptr } from "./json";

/**
 * fixed   — a keyword hunch defines; spell it exactly (state, answers, type, criteria, …)
 * enum    — a value hunch defines (the question types: noul, choice, score, spans)
 * name    — a name the user chooses; it is linked: the same spelling must appear elsewhere
 * content — free content: the user's data, instructions, descriptions, numbers
 */
export type Role = "fixed" | "enum" | "name" | "content";

/** Which document a path belongs to. "question" is a single question (the edit dialog). */
export type RoleDoc = "questions" | "question" | "rows";

export interface RoleInfo {
  role: Role;
  /** Short label for the tooltip header, e.g. "Required by hunch". */
  title: string;
  /** One or two sentences explaining what this field is. */
  detail: string;
  /** For fixed keys: whether hunch needs it. */
  required?: boolean;
  /** For names: a link id shared by every place the same name appears ("q:team", "opt:team:payments", "label:slots:device"). */
  link?: string;
}

export interface RoleCtx {
  /** The current questions (used to know a question's type inside rows). */
  questions?: Record<string, unknown>;
  /** For doc "question": the question's own name. */
  qname?: string;
}

const TYPES = ["noul", "choice", "score", "spans"];
export const QUESTION_TYPES = TYPES;

const FIXED = (detail: string, required = true): RoleInfo => ({ role: "fixed", title: required ? "Required by hunch" : "Optional, defined by hunch", detail, required });
const CONTENT = (title: string, detail: string): RoleInfo => ({ role: "content", title, detail });
const NAME = (link: string, detail: string): RoleInfo => ({ role: "name", title: "Your name", detail, link });

const qType = (ctx: RoleCtx, q: string) => {
  const v = ctx.questions?.[q];
  return isObj(v) && typeof v.type === "string" ? v.type : undefined;
};

/** Splits a path into the question-relative segments: [qname, ...rest]. */
function questionSegs(doc: RoleDoc, path: string, ctx: RoleCtx): [string, string[]] | undefined {
  const segs = unptr(path);
  if (doc === "question") return [ctx.qname ?? "", segs];
  if (!segs.length) return undefined;
  return [segs[0], segs.slice(1)];
}

/** Role of an object member's KEY at `path` (the member's own path, e.g. "/team/criteria"). */
export function keyRole(doc: RoleDoc, path: string, ctx: RoleCtx = {}): RoleInfo | undefined {
  if (doc === "rows") return rowKeyRole(path, ctx);
  const qs = questionSegs(doc, path, ctx);
  if (!qs) return undefined;
  const [q, rest] = qs;
  const type = qType(ctx, q);
  if (doc === "questions" && rest.length === 0)
    return NAME(`q:${q}`, `The name of this question. You choose it, but every row's "answers" must use exactly this spelling to label it.`);
  const [k, sub, ...more] = rest;
  if (sub === undefined) {
    if (k === "type") return FIXED(`What kind of answer this question has: noul (yes/no), choice (pick one option), score (ordered levels) or spans (pieces of the text).`);
    if (k === "instructions") return FIXED(`The question in plain words. The model reads it to understand what you are asking. Recommended.`, false);
    if (k === "criteria") return FIXED(type === "noul" ? `Optional descriptions of what "true" and "false" mean.` : type === "score" ? `The levels, lowest first: a list of descriptions.` : type === "spans" ? `The span labels you want extracted, each with a description.` : `The options to pick from, each with a description.`, type !== "noul");
    if (k === "threshold") return FIXED(`Minimum probability for a span to be returned (0 to 1, default 0.5).`, false);
    return undefined;
  }
  if (k === "criteria" && more.length === 0) {
    if (type === "noul") return { ...FIXED(sub === "true" ? `Describes what a "yes" answer means.` : `Describes what a "no" answer means.`, false), title: "Defined by hunch" };
    if (type === "spans") return NAME(`label:${q}:${sub}`, `A span label you named. Rows mark pieces of text with {"label": "${sub}", …} using exactly this spelling.`);
    if (type === "choice" || type === undefined) return NAME(`opt:${q}:${sub}`, `An option you named. Rows answer "${q}" with exactly this spelling.`);
  }
  return undefined;
}

/** Role of a VALUE at `path`. */
export function valueRole(doc: RoleDoc, path: string, value: unknown, ctx: RoleCtx = {}): RoleInfo | undefined {
  if (doc === "rows") return rowValueRole(path, value, ctx);
  const qs = questionSegs(doc, path, ctx);
  if (!qs) return undefined;
  const [, rest] = qs;
  const [k, sub] = rest;
  if (k === "type" && sub === undefined) return { role: "enum", title: "A value hunch defines", detail: `One of: ${TYPES.join(", ")}.` };
  if (k === "instructions") return CONTENT("Your text", "Free text: write the question the way you would ask a person.");
  if (k === "criteria" && sub !== undefined) return CONTENT("Your text", "A description the model reads to tell options apart. Concrete examples help.");
  if (k === "threshold") return CONTENT("Your number", "A probability from 0 to 1.");
  return undefined;
}

function rowKeyRole(path: string, ctx: RoleCtx): RoleInfo | undefined {
  const segs = unptr(path);
  // segs[0] is the row index
  const [, k, q, j, f] = segs;
  if (k === undefined) return undefined;
  if (segs.length === 2) {
    if (k === "state") return FIXED(`The input: the text or JSON the model reads. Everything inside it is your own data.`);
    if (k === "answers") return FIXED(`The outputs: the correct label for each question, keyed by question name. A row may skip questions.`);
    return { role: "content", title: "Not used by hunch", detail: `Rows only use "state" and "answers"; "${k}" is ignored.` };
  }
  if (k === "state") return CONTENT("Your data", "Any field names you like: this is the input the model reads.");
  if (k === "answers") {
    if (segs.length === 3) return NAME(`q:${q}`, ctx.questions && !(q in ctx.questions) ? `"${q}" is not one of your questions, so this label is ignored. Names must match a question exactly.` : `A question name. It must match a question in Questions exactly.`);
    if (qType(ctx, q) === "spans" && j !== undefined && f !== undefined && segs.length === 5) {
      if (f === "label") return FIXED(`Which span label this is.`);
      if (f === "start" || f === "end") return FIXED(`Where the span ${f}s: a character offset into the text (JS string index).`, false);
      if (f === "text") return FIXED(`The span's exact text, as an alternative to start/end.`, false);
      if (f === "path") return FIXED(`For object states: which text field the span is in, e.g. "body".`, false);
    }
    if (isObj(ctx.questions?.[q]) && segs.length === 4 && j === "probabilities") return FIXED(`Soft label: a probability per option instead of one answer.`, false);
  }
  return undefined;
}

function rowValueRole(path: string, value: unknown, ctx: RoleCtx): RoleInfo | undefined {
  const segs = unptr(path);
  const [, k, q, j, f] = segs;
  if (k === "state") return CONTENT("Your data", "The input the model reads.");
  if (k !== "answers" || q === undefined) return undefined;
  const type = qType(ctx, q);
  if (segs.length === 3) {
    if (type === "choice" && typeof value === "string") return NAME(`opt:${q}:${value}`, `An option of "${q}". It must match one of the option names in Questions exactly.`);
    if (type === "noul") return CONTENT("The label", "true or false: the correct answer for this row.");
    if (type === "score") return CONTENT("The label", "The correct level, as a number (0 is the lowest).");
    return undefined;
  }
  if (type === "spans" && segs.length === 5 && f === "label" && typeof value === "string")
    return NAME(`label:${q}:${value}`, `A span label of "${q}". It must match one of the labels in Questions exactly.`);
  if (type === "spans" && segs.length === 5) return CONTENT("Your value", f === "text" ? "The exact text of the span." : f === "path" ? "The text field the span is in." : "A character offset.");
  void j;
  return undefined;
}

/** Which keys hunch allows inside the object at `parent` (for "+ Add field" guardrails). Undefined = anything goes. */
export function allowedKeys(doc: RoleDoc, parent: string, ctx: RoleCtx = {}): { key: string; required: boolean; detail: string }[] | undefined {
  const segs = unptr(parent);
  if (doc === "rows") {
    if (segs.length === 1) return [{ key: "state", required: true, detail: "The input" }, { key: "answers", required: true, detail: "The labels" }];
    if (segs.length === 2 && segs[1] === "answers") return Object.keys(ctx.questions ?? {}).map((k) => ({ key: k, required: false, detail: "A question" }));
    if (segs.length === 4 && segs[1] === "answers" && qType(ctx, segs[2]) === "spans")
      return [
        { key: "label", required: true, detail: "The span label" },
        { key: "start", required: false, detail: "Start offset" },
        { key: "end", required: false, detail: "End offset" },
        { key: "text", required: false, detail: "Or the exact text" },
        { key: "path", required: false, detail: "Text field, for object states" },
      ];
    return undefined;
  }
  const rel = doc === "question" ? segs : segs.slice(1);
  const q = doc === "question" ? ctx.qname ?? "" : segs[0];
  if ((doc === "question" && rel.length === 0) || (doc === "questions" && segs.length === 1)) {
    const type = qType(ctx, q);
    return [
      { key: "type", required: true, detail: "noul, choice, score or spans" },
      { key: "instructions", required: false, detail: "The question in words" },
      { key: "criteria", required: type !== "noul", detail: "Options, levels or labels" },
      ...(type === "spans" ? [{ key: "threshold", required: false, detail: "Minimum span probability" }] : []),
    ];
  }
  if (rel.length === 1 && rel[0] === "criteria" && qType(ctx, q) === "noul")
    return [{ key: "true", required: false, detail: 'What "yes" means' }, { key: "false", required: false, detail: 'What "no" means' }];
  return undefined;
}

// ---------------------------------------------------------------------------------------------
// shared UI: legend, tooltip, linked-name highlighting
// ---------------------------------------------------------------------------------------------
export function roleLegend(): HTMLElement {
  return h(
    "div",
    { class: "role-legend", "aria-label": "What the colors mean" },
    h("span", { class: "rl fixed" }, h("i", {}), "hunch keyword", h("small", {}, " spell exactly")),
    h("span", { class: "rl name" }, h("i", {}), "your name", h("small", {}, " must match everywhere")),
    h("span", { class: "rl content" }, h("i", {}), "your content", h("small", {}, " anything")),
  );
}

let tipEl: HTMLElement | undefined;
/** Shows the role tooltip near a point (client coordinates). Extra lines (e.g. "used in 640 rows") go below. */
export function showRoleTip(info: RoleInfo, x: number, y: number, name?: string, extra?: string) {
  tipEl ??= document.body.appendChild(h("div", { class: "role-tip", role: "tooltip" }));
  tipEl.replaceChildren(
    h("div", { class: `rt-head ${info.role}` }, name ? h("code", {}, name) : null, h("span", {}, info.title), info.required === false && info.role === "fixed" ? h("small", {}, "optional") : null),
    h("div", { class: "rt-body" }, info.detail),
    ...(extra ? [h("div", { class: "rt-extra" }, extra)] : []),
  );
  tipEl.style.display = "block";
  const r = tipEl.getBoundingClientRect();
  const left = Math.max(8, Math.min(x + 12, innerWidth - r.width - 8));
  const top = y + 18 + r.height > innerHeight ? y - r.height - 10 : y + 18;
  tipEl.style.left = `${left}px`;
  tipEl.style.top = `${top}px`;
}
export function hideRoleTip() {
  if (tipEl) tipEl.style.display = "none";
}

/** Linked-name highlighting across the whole page: every element with data-link === id. */
let current = "";
const listeners = new Set<(id: string) => void>();
export function highlightLink(id: string) {
  if (id === current) return;
  current = id;
  document.querySelectorAll(".link-on").forEach((e) => e.classList.remove("link-on"));
  if (id) document.querySelectorAll(`[data-link="${CSS.escape(id)}"]`).forEach((e) => e.classList.add("link-on"));
  listeners.forEach((f) => f(id));
}
export const currentLink = () => current;
/** Lets views that can't use data-link (e.g. the raw editor's highlight layer) react to link changes. */
export function onLinkChange(f: (id: string) => void): () => void {
  listeners.add(f);
  return () => listeners.delete(f);
}

/** "q:team" → "team"; "opt:team:payments" → "payments". */
export const linkName = (id: string) => id.split(":").slice(-1)[0] ?? "";
