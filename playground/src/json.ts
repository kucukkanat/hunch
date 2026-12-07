// ---------------------------------------------------------------------------------------------
// JSON tooling for the editors: a strict parser with precise error positions, value locations
// (JSON Pointer -> text offsets), a JSONL wrapper, and a per-line syntax highlighter.
// ---------------------------------------------------------------------------------------------

export type Severity = "error" | "warning";

/** A problem found in the text. Offsets are into the whole text; `path` is a JSON Pointer. */
export interface Issue {
  message: string;
  severity: Severity;
  start: number;
  end: number;
  path?: string;
}

/** A problem found by a domain linter, located by JSON Pointer instead of offsets. */
export interface DomainIssue {
  path: string;
  message: string;
  severity: Severity;
  /** What to underline in raw mode: the key, the whole value (default) or just its opening bracket. */
  on?: "key" | "value" | "open";
}

/** Where a value (and, for object members, its key) sits in the text. */
export interface Loc {
  start: number;
  end: number;
  keyStart?: number;
  keyEnd?: number;
}

export interface Parsed {
  value: unknown;
  error?: Issue;
  warnings: Issue[];
  locs: Map<string, Loc>;
}

export const ptr = (base: string, key: string | number) => `${base}/${String(key).replace(/~/g, "~0").replace(/\//g, "~1")}`;
export const unptr = (p: string): string[] => (p ? p.split("/").slice(1).map((s) => s.replace(/~1/g, "/").replace(/~0/g, "~")) : []);
export const parentPtr = (p: string) => p.slice(0, Math.max(0, p.lastIndexOf("/")));

export const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** Assigns without tripping over a "__proto__" key. */
export function define(o: Record<string, unknown>, k: string, v: unknown) {
  Object.defineProperty(o, k, { value: v, enumerable: true, writable: true, configurable: true });
}

class Fail {
  constructor(public message: string, public start: number, public end: number) {}
}

const NUM = /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/y;
const WORD = /[A-Za-z_$][\w$]*/y;
const ESCAPES: Record<string, string> = { '"': '"', "\\": "\\", "/": "/", b: "\b", f: "\f", n: "\n", r: "\r", t: "\t" };

/**
 * Strict JSON (RFC 8259) parser. Stops at the first syntax error with a human message and the
 * exact range to underline; duplicate keys are reported as warnings. `base` shifts every offset
 * and `root` prefixes every path, so JSONL rows can be parsed one line at a time.
 */
export function parseJson(text: string, base = 0, root = ""): Parsed {
  const n = text.length;
  const warnings: Issue[] = [];
  const locs = new Map<string, Loc>();
  let i = 0;
  const fail = (message: string, start = i, end = start + 1): never => {
    throw new Fail(message, start, end);
  };
  const word = () => {
    WORD.lastIndex = i;
    return WORD.exec(text)?.[0];
  };
  const ws = () => {
    for (;;) {
      const c = text.charCodeAt(i);
      if (c === 32 || c === 9 || c === 10 || c === 13) i++;
      else if (c === 47 && (text[i + 1] === "/" || text[i + 1] === "*")) fail("Comments are not allowed in JSON", i, i + 2);
      else return;
    }
  };

  function value(path: string): unknown {
    ws();
    const start = i;
    const c = text[i];
    let v: unknown;
    if (c === "{") v = object(path);
    else if (c === "[") v = array(path);
    else if (c === '"') v = string();
    else if (c === "-" || (c >= "0" && c <= "9")) v = number();
    else if (i >= n) fail("Unexpected end of input: expected a value", n, n);
    else if (c === "'") fail("Strings must use double quotes");
    else if (c === ".") fail("Numbers must start with a digit (write 0.5, not .5)");
    else if (c === "+") fail("Numbers cannot start with '+'");
    else if (c === ",") fail("Unexpected ',': is there an extra comma?");
    else if (c === "}" || c === "]") fail(`Unexpected '${c}': expected a value`);
    else {
      const w = word();
      if (w === "true") (v = true), (i += 4);
      else if (w === "false") (v = false), (i += 5);
      else if (w === "null") (v = null), (i += 4);
      else if (w === "undefined" || w === "NaN" || w === "Infinity") fail(`${w} is not valid JSON: use null or a number`, i, i + w.length);
      else if (w) fail(`Unexpected word '${w}': strings must be in double quotes`, i, i + w.length);
      else fail(`Unexpected character '${c}'`);
    }
    const prev = locs.get(path);
    locs.set(path, { ...prev, start: start + base, end: i + base });
    return v;
  }

  function object(path: string): Record<string, unknown> {
    const open = i++;
    const obj: Record<string, unknown> = {};
    const seen = new Set<string>();
    let comma = -1;
    ws();
    if (text[i] === "}") return i++, obj;
    for (;;) {
      ws();
      if (text[i] !== '"') {
        if (i >= n) fail("Unexpected end of input: this '{' is never closed", open);
        if (text[i] === "}" && comma >= 0) fail("Trailing comma before '}'", comma);
        if (text[i] === "'") fail("Property names must use double quotes");
        const w = word();
        if (w) fail(`Property name '${w}' must be in double quotes`, i, i + w.length);
        fail("Expected a property name in double quotes");
      }
      const ks = i;
      const key = string();
      const ke = i;
      const child = ptr(path, key);
      if (seen.has(key)) warnings.push({ message: `Duplicate key "${key}": the last one wins`, severity: "warning", start: ks + base, end: ke + base, path: child });
      seen.add(key);
      ws();
      if (text[i] !== ":") fail(i >= n ? "Unexpected end of input: expected ':'" : `Expected ':' after "${key}"`);
      i++;
      locs.set(child, { start: 0, end: 0, keyStart: ks + base, keyEnd: ke + base });
      define(obj, key, value(child));
      ws();
      if (text[i] === ",") {
        comma = i++;
        continue;
      }
      if (text[i] === "}") return i++, obj;
      if (i >= n) fail("Unexpected end of input: this '{' is never closed", open);
      if (text[i] === '"') fail("Missing ',' between properties");
      fail("Expected ',' or '}' after a property value");
    }
  }

  function array(path: string): unknown[] {
    const open = i++;
    const arr: unknown[] = [];
    let comma = -1;
    ws();
    if (text[i] === "]") return i++, arr;
    for (;;) {
      ws();
      if (text[i] === "]" && comma >= 0) fail("Trailing comma before ']'", comma);
      arr.push(value(ptr(path, arr.length)));
      ws();
      if (text[i] === ",") {
        comma = i++;
        continue;
      }
      if (text[i] === "]") return i++, arr;
      if (i >= n) fail("Unexpected end of input: this '[' is never closed", open);
      fail("Expected ',' or ']' after an array item");
    }
  }

  function string(): string {
    const start = i++;
    let out = "";
    let seg = i;
    for (;;) {
      if (i >= n) fail("Unterminated string", start, n);
      const c = text.charCodeAt(i);
      if (c === 34) {
        out += text.slice(seg, i++);
        return out;
      }
      if (c === 10 || c === 13) fail("Unterminated string: a line break inside a string must be written \\n", start, i);
      if (c < 32) fail("Control character in a string: escape it (\\t, \\n, …)");
      if (c === 92) {
        out += text.slice(seg, i);
        const e = text[i + 1];
        if (e !== undefined && Object.hasOwn(ESCAPES, e)) {
          out += ESCAPES[e];
          i += 2;
        } else if (e === "u") {
          const hex = text.slice(i + 2, i + 6);
          if (!/^[0-9a-fA-F]{4}$/.test(hex)) fail("Invalid \\u escape: expected 4 hex digits", i, i + 2);
          out += String.fromCharCode(parseInt(hex, 16));
          i += 6;
        } else fail(`Invalid escape '\\${e ?? ""}'`, i, i + 2);
        seg = i;
        continue;
      }
      i++;
    }
  }

  function number(): number {
    NUM.lastIndex = i;
    const m = NUM.exec(text);
    if (!m) fail("Invalid number");
    const end = i + m![0].length;
    const next = text[end];
    if (next !== undefined && /[\d]/.test(next)) fail("Numbers cannot have leading zeros", i, end + 1);
    if (next === ".") fail("A decimal point must be followed by digits", i, end + 1);
    if (next === "e" || next === "E") fail("An exponent must be followed by digits", i, end + 1);
    i = end;
    return Number(m![0]);
  }

  try {
    const v = value(root);
    ws();
    if (i < n) fail(text[i] === "," ? "Unexpected ',' after the value" : "Unexpected content after the JSON value: only one value is allowed");
    return { value: v, warnings, locs };
  } catch (e) {
    if (!(e instanceof Fail)) throw e;
    const end = Math.min(Math.max(e.end, e.start), n + 1);
    return { value: undefined, error: { message: e.message, severity: "error", start: e.start + base, end: end + base }, warnings, locs };
  }
}

export interface ParsedLines {
  rows: unknown[];
  errors: Issue[];
  warnings: Issue[];
  locs: Map<string, Loc>;
}

/** JSON Lines: one value per non-blank line. Row k lives at path "/k". */
export function parseJsonl(text: string): ParsedLines {
  const rows: unknown[] = [];
  const errors: Issue[] = [];
  const warnings: Issue[] = [];
  const locs = new Map<string, Loc>();
  let off = 0;
  for (const line of text.split("\n")) {
    if (line.trim()) {
      const r = parseJson(line, off, ptr("", rows.length));
      if (r.error) errors.push(r.error);
      warnings.push(...r.warnings);
      for (const [k, v] of r.locs) locs.set(k, v);
      rows.push(r.value);
    }
    off += line.length + 1;
  }
  return { rows, errors, warnings, locs };
}

// ---------------------------------------------------------------------------------------------
// highlighting
// ---------------------------------------------------------------------------------------------
const TOK = /"(?:[^"\\]|\\.)*(?:"|\\?$)|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\b(?:true|false|null)\b|[{}[\],:]/g;
const KEY_AFTER = /^\s*:/;

export const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** A decoration: [startCol, endCol, className]. */
export type Deco = [number, number, string];

function tokenClass(tok: string, line: string, end: number): string {
  const c = tok[0];
  if (c === '"') return KEY_AFTER.test(line.slice(end, end + 64)) ? "j-key" : "j-str";
  if (c === "t" || c === "f") return "j-bool";
  if (c === "n") return "j-null";
  if (c === "-" || (c >= "0" && c <= "9")) return "j-num";
  return "j-p";
}

/** Highlights one line of JSON as HTML, overlaying error/warning decorations. Works on broken JSON too. */
export function highlightLine(line: string, decos: Deco[] = []): string {
  const toks: [number, number, string][] = [];
  TOK.lastIndex = 0;
  for (let m; (m = TOK.exec(line)); ) {
    if (!m[0].length) {
      TOK.lastIndex++;
      continue;
    }
    const e = m.index + m[0].length;
    toks.push([m.index, e, tokenClass(m[0], line, e)]);
  }
  const span = (cls: string, s: string) => (cls ? `<span class="${cls}">${esc(s)}</span>` : esc(s));
  let eol = "";
  const ds = decos.filter((d) => {
    if (d[0] < line.length) return true;
    eol = `<span class="${d[2]} j-eol"> </span>`;
    return false;
  });
  if (!ds.length) {
    let out = "";
    let at = 0;
    for (const [s, e, c] of toks) {
      out += esc(line.slice(at, s)) + span(c, line.slice(s, e));
      at = e;
    }
    return out + esc(line.slice(at)) + eol;
  }
  const cuts = new Set<number>([0, line.length]);
  for (const [s, e] of toks) cuts.add(s).add(e);
  for (const [s, e] of ds) cuts.add(s).add(Math.min(e, line.length));
  const points = [...cuts].sort((a, b) => a - b);
  let out = "";
  let t = 0;
  for (let k = 0; k + 1 < points.length; k++) {
    const p = points[k];
    const q = points[k + 1];
    while (t < toks.length && toks[t][1] <= p) t++;
    const cls = [t < toks.length && toks[t][0] <= p ? toks[t][2] : "", ...ds.filter((d) => d[0] <= p && d[1] > p).map((d) => d[2])].filter(Boolean).join(" ");
    out += span(cls, line.slice(p, q));
  }
  return out + eol;
}

/** Highlights a whole JSON (or JSONL) text as HTML. */
export function highlightJson(text: string): string {
  return text.split("\n").map((l) => highlightLine(l)).join("\n");
}
