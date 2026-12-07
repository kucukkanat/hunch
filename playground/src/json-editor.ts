// ---------------------------------------------------------------------------------------------
// JSON editor with two views of the same text:
//   raw:    a textarea over a syntax-highlighted layer, with line numbers, lint and Format
//   object: a collapsible tree with typed inputs, add / duplicate / remove and key renames
// Kinds: "json" (one value), "jsonl" (one value per line), "state" (plain text or JSON).
// ---------------------------------------------------------------------------------------------
import { h, type Child } from "./dom";
import { type RoleCtx, type RoleDoc, type RoleInfo, QUESTION_TYPES, allowedKeys, currentLink, hideRoleTip, highlightLink, keyRole, onLinkChange, roleLegend, showRoleTip, valueRole } from "./roles";
import { type DomainIssue, type Issue, type Loc, type Deco, define, esc, highlightLine, isObj, parentPtr, parseJson, parseJsonl, ptr, unptr } from "./json";

export type Mode = "raw" | "object";
export type Kind = "json" | "jsonl" | "state";

export interface EditorOptions {
  /** Stable id: keeps the chosen view, expanded nodes and focus across re-renders. */
  id: string;
  kind: Kind;
  text: string;
  onChange: (text: string) => void;
  label?: Child;
  defaultMode?: Mode;
  /** Domain lint run on the parsed value. */
  lint?: (value: unknown) => DomainIssue[];
  /** Short description shown when the text is valid, e.g. "640 rows". */
  summary?: (value: unknown) => string;
  /** Suggested string values for the node at `path`. */
  suggestValue?: (path: string) => string[] | undefined;
  /** Suggested keys for new members of the object at `parent`. */
  suggestKey?: (parent: string) => string[] | undefined;
  /** What "+ Add" creates inside the container at `parent` (defaults to a blank copy of a sibling). */
  newEntry?: (parent: string) => { key?: string; value: unknown } | undefined;
  onKeydown?: (e: KeyboardEvent) => void;
  maxHeight?: string;
  minHeight?: string;
  /** Field roles (fixed keyword / your name / your content): which document this editor shows. */
  roles?: RoleDoc;
  /** Context for roles: the current questions, and the question name for doc "question". */
  roleCtx?: () => RoleCtx;
}

export interface EditorHandle {
  el: HTMLElement;
  /** Re-runs lint (e.g. when something the domain lint depends on changed). */
  relint(): void;
  /** Error count, whether the text parses, and the parsed value. */
  result(): { errors: number; syntaxOk: boolean; value: unknown; textMode: boolean };
}

interface View {
  mode: Mode;
  expanded: Set<string>;
  shown: Map<string, number>;
}
const VIEWS = new Map<string, View>();
const PAGE = 100;

/** Forgets expanded nodes (e.g. when the dataset changes); the chosen views stay. */
export function resetEditorViews() {
  for (const v of VIEWS.values()) {
    v.expanded.clear();
    v.shown.clear();
  }
}

/** A read-only highlighted JSON block. */
export function jsonBlock(text: string, tag = "pre", cls = "jsonv"): HTMLElement {
  const el = h(tag, { class: cls });
  el.innerHTML = text.split("\n").map((l) => highlightLine(l)).join("\n");
  return el;
}

interface Analysis {
  textMode: boolean;
  syntaxOk: boolean;
  value: unknown;
  issues: Issue[];
  errors: number;
  warnings: number;
  summary: string;
  /** Where each value and key sits in the text (raw view only). */
  locs?: Map<string, Loc>;
}

/** A key or primitive value in the raw text with its field role. */
interface RoleSpan {
  s: number;
  e: number;
  info: RoleInfo;
  name: string;
}

const typeOf = (v: unknown) => (v === null ? "null" : Array.isArray(v) ? "array" : typeof v) as "null" | "array" | "object" | "string" | "number" | "boolean";
const TYPES = ["string", "number", "boolean", "null", "object", "array"] as const;
const NUMBER = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$/;
let uid = 0;

/** Flattens Child values into nodes for append()/replaceChildren(). */
function nodes(...c: Child[]): Node[] {
  const out: Node[] = [];
  const add = (x: Child) => {
    if (x === null || x === undefined || x === false) return;
    if (Array.isArray(x)) x.forEach(add);
    else out.push(x instanceof Node ? x : document.createTextNode(String(x)));
  };
  c.forEach(add);
  return out;
}

function blank(v: unknown): unknown {
  switch (typeOf(v)) {
    case "string": return "";
    case "number": return 0;
    case "boolean": return false;
    case "null": return null;
    case "array": return [];
    case "object": return Object.fromEntries(Object.entries(v as object).map(([k, x]) => [k, blank(x)]));
  }
  return "";
}

function convert(v: unknown, to: (typeof TYPES)[number]): unknown {
  const from = typeOf(v);
  switch (to) {
    case "string": return from === "object" || from === "array" ? JSON.stringify(v) : v === null ? "" : String(v);
    case "number": { const n = Number(v); return Number.isFinite(n) ? n : 0; }
    case "boolean": return from === "string" ? v === "true" : Boolean(v);
    case "null": return null;
    case "array": return from === "object" ? Object.values(v as object) : from === "null" || v === "" ? [] : [v];
    case "object":
      if (from === "array") return Object.fromEntries((v as unknown[]).map((x, i) => [String(i), x]));
      if (from === "string") { const r = parseJson(v as string); if (isObj(r.value)) return r.value; }
      return {};
  }
}

/** "/3/answers/slots/0/label" → "row 4 · answers.slots[0].label" (JSONL) or "answers.slots[0].label". */
function prettyPath(path: string, jsonl: boolean): string {
  const segs = unptr(path);
  let head = "";
  if (jsonl && segs.length) head = `row ${Number(segs.shift()) + 1}`;
  const rest = segs.map((s, i) => (/^\d+$/.test(s) ? `[${s}]` : `${i ? "." : ""}${/^[\w$-]+$/.test(s) ? s : JSON.stringify(s)}`)).join("");
  return [head, rest].filter(Boolean).join(" · ") || "root";
}

export function jsonEditor(o: EditorOptions): EditorHandle {
  const view = VIEWS.get(o.id) ?? { mode: o.defaultMode ?? "raw", expanded: new Set(), shown: new Map() };
  VIEWS.set(o.id, view);
  let text = o.text;
  let A = analyze(text);
  if (view.mode === "object" && (!A.syntaxOk || A.textMode)) view.mode = "raw";

  // ------------------------------------------------------------------ analysis
  function locate(locs: Map<string, Loc>, d: DomainIssue): [number, number] {
    let p = d.path;
    while (p && !locs.has(p)) p = parentPtr(p);
    const l = locs.get(p);
    if (!l) return [0, 1];
    if (p === d.path && d.on === "key" && l.keyStart !== undefined) return [l.keyStart, l.keyEnd!];
    if (d.on === "open" || p !== d.path) return [l.start, l.start + 1];
    return [l.start, l.end];
  }

  function finish(value: unknown, syntax: Issue[], locs: Map<string, Loc> | undefined, textMode: boolean): Analysis {
    const issues = [...syntax];
    const syntaxOk = !syntax.some((i) => i.severity === "error");
    if (syntaxOk && !textMode && o.lint)
      for (const d of o.lint(value)) {
        const [start, end] = locs ? locate(locs, d) : [-1, -1];
        issues.push({ message: d.message, severity: d.severity, start, end, path: d.path });
      }
    issues.sort((a, b) => (a.severity === b.severity ? a.start - b.start : a.severity === "error" ? -1 : 1));
    const errors = issues.filter((i) => i.severity === "error").length;
    return { textMode, syntaxOk, value, issues, errors, warnings: issues.length - errors, summary: syntaxOk && !textMode && o.summary ? o.summary(value) : "", locs };
  }

  function analyze(t: string): Analysis {
    if (o.kind === "state" && !/^\s*[[{]/.test(t)) return finish(t, [], undefined, true);
    if (o.kind === "jsonl") {
      const r = parseJsonl(t);
      return finish(r.rows, [...r.errors, ...r.warnings], r.locs, false);
    }
    const r = parseJson(t);
    return finish(r.value, r.error ? [r.error, ...r.warnings] : r.warnings, r.locs, false);
  }

  const serialize = (v: unknown) => (o.kind === "jsonl" ? (v as unknown[]).map((r) => JSON.stringify(r)).join("\n") : JSON.stringify(v, null, 2));

  // ------------------------------------------------------------------ chrome
  const objBtn = h("button", { type: "button", "aria-pressed": view.mode === "object", onclick: () => setMode("object") }, "Object") as HTMLButtonElement;
  const rawBtn = h("button", { type: "button", "aria-pressed": view.mode === "raw", onclick: () => setMode("raw") }, "Raw") as HTMLButtonElement;
  const formatBtn = h("button", { type: "button", class: "je-tool", title: "Format (Shift+Alt+F)", onclick: () => format() }, "Format") as HTMLButtonElement;
  const expandBtn = h("button", { type: "button", class: "je-tool", onclick: () => expandAll(true) }, "Expand all");
  const collapseBtn = h("button", { type: "button", class: "je-tool", onclick: () => expandAll(false) }, "Collapse all");
  const scroll = h("div", { class: "je-scroll", "data-sk": `${o.id}`, style: { maxHeight: o.maxHeight ?? "420px", minHeight: o.minHeight ?? "180px" } });
  const lintEl = h("div", { class: "je-lint", "aria-live": "polite" });
  const root = h(
    "div",
    { class: "je", "data-editor": o.id },
    h("div", { class: "je-bar" }, o.label && h("span", { class: "je-label" }, o.label), h("div", { class: "seg", role: "group", "aria-label": "Editor view" }, objBtn, rawBtn), h("span", { class: "je-sp" }), expandBtn, collapseBtn, formatBtn),
    o.roles ? h("div", { class: "je-legend" }, roleLegend()) : null,
    scroll,
    lintEl,
  );
  if (o.onKeydown) root.addEventListener("keydown", o.onKeydown);

  function setMode(m: Mode) {
    if (m === view.mode) return;
    if (m === "object" && (!A.syntaxOk || A.textMode)) return;
    view.mode = m;
    build();
    (scroll.querySelector(m === "raw" ? "textarea" : "input, textarea, button") as HTMLElement | null)?.focus({ preventScroll: true });
  }

  function chrome() {
    objBtn.setAttribute("aria-pressed", String(view.mode === "object"));
    rawBtn.setAttribute("aria-pressed", String(view.mode === "raw"));
    objBtn.disabled = view.mode === "raw" && (!A.syntaxOk || A.textMode);
    objBtn.title = A.textMode ? "The state is plain text: start it with { or [ to edit it as an object" : !A.syntaxOk ? "Fix the syntax errors to edit as an object" : "Edit as a tree of fields";
    rawBtn.title = "Edit the JSON text";
    formatBtn.hidden = view.mode !== "raw";
    formatBtn.disabled = A.textMode || !A.syntaxOk;
    formatBtn.title = A.textMode ? "Plain text has nothing to format" : A.syntaxOk ? "Format (Shift+Alt+F)" : "Fix the syntax errors to format";
    expandBtn.hidden = collapseBtn.hidden = view.mode !== "object";
    root.classList.toggle("text", A.textMode);
    root.dataset.mode = view.mode;
  }

  function renderLint() {
    chrome();
    const jsonl = o.kind === "jsonl";
    let icon: string, cls: string, head: string;
    if (A.textMode) [icon, cls, head] = ["¶", "info", "Plain text state. Start with { or [ to write JSON."];
    else if (A.errors) [icon, cls, head] = ["✕", "err", `${A.errors} ${A.errors === 1 ? "error" : "errors"}`];
    else [icon, cls, head] = ["✓", "ok", `Valid ${jsonl ? "JSONL" : "JSON"}${A.summary ? ` · ${A.summary}` : ""}`];
    if (!A.textMode && A.warnings) head += ` · ${A.warnings >= 500 ? "500+" : A.warnings} ${A.warnings === 1 ? "warning" : "warnings"}`;
    const shown = A.issues.slice(0, 40);
    lintEl.replaceChildren(...nodes(
      h("div", { class: `je-status ${cls}` }, h("b", {}, icon), head, view.mode === "raw" && !A.textMode ? h("span", { class: "je-hint" }, "Tab indents · Esc then Tab leaves") : null),
      ...shown.map((is) =>
        h(
          "button",
          { type: "button", class: `je-issue ${is.severity}`, onclick: () => jump(is) },
          h("span", { class: "sev" }, is.severity === "error" ? "✕" : "!"),
          h("span", { class: "pos" }, view.mode === "raw" && is.start >= 0 ? posOf(is.start) : prettyPath(is.path ?? "", jsonl)),
          h("span", {}, is.message),
        ),
      ),
      A.issues.length > shown.length ? h("div", { class: "je-more" }, `and ${A.issues.length - shown.length} more`) : null,
    ));
    if (view.mode === "object") markTree();
  }

  function posOf(offset: number) {
    const before = text.slice(0, offset);
    const line = before.split("\n").length;
    return `Ln ${line}, Col ${offset - before.lastIndexOf("\n")}`;
  }

  function jump(is: Issue) {
    if (view.mode === "raw" && is.start >= 0) revealOffset(is.start, Math.max(is.end, is.start));
    else if (is.path !== undefined) revealPath(is.path);
  }

  // ------------------------------------------------------------------ raw view
  let ta: HTMLTextAreaElement | undefined;
  let code: HTMLElement | undefined;
  let gutter: HTMLElement | undefined;
  let lineEls: HTMLElement[] = [];
  let lineKeys: string[] = [];
  let gutterKey = "";
  let escTab = false;

  function buildRaw() {
    gutter = h("pre", { class: "je-gutter", "aria-hidden": "true" });
    code = h("pre", { class: "je-code", "aria-hidden": "true" });
    ta = h("textarea", {
      class: "je-input",
      spellcheck: "false",
      autocapitalize: "off",
      autocomplete: "off",
      autocorrect: "off",
      rows: 1,
      "data-fk": `${o.id}:raw`,
      "aria-label": typeof o.label === "string" ? o.label : "JSON",
    }) as HTMLTextAreaElement;
    ta.value = text;
    lineEls = [];
    lineKeys = [];
    gutterKey = "";
    code.append(document.createTextNode(" "));
    ta.addEventListener("input", onInput);
    ta.addEventListener("keydown", onKey);
    if (o.roles) {
      ta.addEventListener("mousemove", onHover);
      ta.addEventListener("mouseleave", leaveHover);
      ta.addEventListener("wheel", leaveHover, { passive: true });
      for (const ev of ["keyup", "mouseup", "focus"]) ta.addEventListener(ev, caretLink);
    }
    scroll.replaceChildren(h("div", { class: "je-grid" }, gutter, code, ta));
    paint();
  }

  function onInput() {
    text = ta!.value;
    o.onChange(text);
    A = analyze(text);
    paint();
    renderLint();
    caretLink();
  }

  // ------------------------------------------------------------------ raw view: field roles
  let spansFor: Analysis | undefined;
  let spans: RoleSpan[] = [];
  let linkCount = new Map<string, number>();
  const roleCache = new Map<string, { info: RoleInfo; name: string } | null>();
  let roleSig = "";
  /** Role decorations by line text from the last parse that succeeded (JSON only): keeps colors steady while a keystroke breaks the syntax. */
  let lastGood = new Map<string, Deco[]>();

  /** Roles of every key and primitive value in the current text; computed once per analysis. */
  function roleSpans(): RoleSpan[] {
    if (spansFor === A) return spans;
    spansFor = A;
    spans = [];
    linkCount = new Map();
    if (!o.roles || A.textMode || !A.locs) return spans;
    const doc = o.roles;
    const ctx = o.roleCtx?.() ?? {};
    // Roles depend on the questions only through their names and types.
    const sig = `${ctx.qname ?? ""}|${Object.entries(ctx.questions ?? {}).map(([k, v]) => `${k}:${isObj(v) ? String(v.type) : "-"}`).join("\u0001")}`;
    if (sig !== roleSig || roleCache.size > 50000) {
      roleCache.clear();
      roleSig = sig;
    }
    const add = (s: number, e: number, r: { info: RoleInfo; name: string } | null) => {
      if (!r) return;
      spans.push({ s, e, info: r.info, name: r.name });
      if (r.info.link) linkCount.set(r.info.link, (linkCount.get(r.info.link) ?? 0) + 1);
    };
    for (const [path, l] of A.locs) {
      if (l.keyStart !== undefined) {
        const ck = `k${path}`;
        let r = roleCache.get(ck);
        if (r === undefined) {
          const info = keyRole(doc, path, ctx);
          roleCache.set(ck, (r = info ? { info, name: unptr(path).pop() ?? "" } : null));
        }
        add(l.keyStart, l.keyEnd!, r);
      }
      const c = text[l.start];
      if (l.end <= l.start || c === "{" || c === "[") continue;
      const raw = text.slice(l.start, l.end);
      const ck = `v${path}\u0000${raw}`;
      let r = roleCache.get(ck);
      if (r === undefined) {
        const v: unknown = JSON.parse(raw);
        const info = valueRole(doc, path, v, ctx);
        roleCache.set(ck, (r = info ? { info, name: typeof v === "string" ? v : raw } : null));
      }
      add(l.start, l.end, r);
    }
    return spans;
  }

  const spanAt = (off: number, inclusiveEnd = false) => roleSpans().find((r) => r.s <= off && (off < r.e || (inclusiveEnd && off === r.e)));

  /** Lights up every place the name under the caret appears, here and in the other views. */
  function caretLink() {
    if (!o.roles || !ta || A.textMode) return;
    linked ||= root.isConnected;
    const p = ta.selectionStart;
    highlightLink(spanAt(p, true)?.info.link ?? "");
  }

  let hoverEv: MouseEvent | undefined;
  let hoverRaf = 0;
  function onHover(e: MouseEvent) {
    hoverEv = e;
    hoverRaf ||= requestAnimationFrame(() => {
      hoverRaf = 0;
      if (hoverEv) hoverTip(hoverEv);
    });
  }
  function leaveHover() {
    hoverEv = undefined;
    hideRoleTip();
  }
  function hoverTip(e: MouseEvent) {
    const off = offsetAt(e.clientX, e.clientY);
    const r = off === undefined ? undefined : spanAt(off);
    if (!r) return hideRoleTip();
    const n = r.info.link ? linkCount.get(r.info.link) ?? 0 : 0;
    showRoleTip(r.info, e.clientX, e.clientY, r.name, r.info.link ? `Appears ${n} ${n === 1 ? "time" : "times"} in this editor` : undefined);
  }

  /** The text offset of the character under a client point (the layer is monospace, no wrapping). */
  function offsetAt(x: number, y: number): number | undefined {
    if (!code || A.textMode) return undefined;
    const m = metrics();
    const box = code.getBoundingClientRect();
    const li = Math.floor((y - box.top - m.pt) / m.lh);
    const line = paintLines[li];
    if (line === undefined) return undefined;
    const px = (x - box.left - m.pl) / m.cw;
    if (px < 0) return undefined;
    let col = 0;
    for (let i = 0; i < line.length; i++) {
      const w = line[i] === "\t" ? 2 - (col % 2) : 1;
      if (px < col + w) return paintStarts[li] + i;
      col += w;
    }
    return undefined;
  }

  // Re-paint when the linked name changes anywhere on the page; drop the listener once this editor is gone.
  let linked = false;
  if (o.roles) {
    requestAnimationFrame(() => (linked ||= root.isConnected));
    const off = onLinkChange(() => {
      if (!root.isConnected) return void (linked && off());
      linked = true;
      if (view.mode === "raw") paint();
    });
  }

  function paint() {
    if (!code || !gutter || !ta) return;
    ta.wrap = A.textMode ? "soft" : "off";
    const lines = text.split("\n");
    const starts: number[] = [];
    let off = 0;
    for (const l of lines) starts.push(off), (off += l.length + 1);
    const lineAt = (x: number) => {
      let lo = 0, hi = starts.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (starts[mid] <= x) lo = mid;
        else hi = mid - 1;
      }
      return lo;
    };
    const decos = new Map<number, Deco[]>();
    const marks = new Map<number, string>();
    if (!A.textMode)
      for (const is of A.issues.slice(0, 400)) {
        if (is.start < 0) continue;
        const li = lineAt(is.start);
        const s = is.start - starts[li];
        const len = lines[li].length;
        const e = Math.max(Math.min(is.end - starts[li], len), s < len ? s + 1 : s);
        const cls = is.severity === "error" ? "j-err" : "j-warn";
        (decos.get(li) ?? decos.set(li, []).get(li)!).push([s, e, cls]);
        if (marks.get(li) !== "e") marks.set(li, is.severity === "error" ? "e" : "w");
      }
    if (o.roles && !A.textMode) roleDecos(lines, starts, lineAt, decos);
    paintLines = lines;
    paintStarts = starts;
    const keys = lines.map((l, i) => `${A.textMode ? "t" : "j"}${decos.get(i)?.join(";") ?? ""}\u0001${l}`);
    // Replace only the lines that changed (common prefix/suffix stay).
    let a = 0;
    while (a < keys.length && a < lineKeys.length && keys[a] === lineKeys[a]) a++;
    let b = 0;
    while (b < keys.length - a && b < lineKeys.length - a && keys[keys.length - 1 - b] === lineKeys[lineKeys.length - 1 - b]) b++;
    const removed = lineEls.splice(a, lineKeys.length - a - b);
    removed.forEach((e) => e.remove());
    const added: HTMLElement[] = [];
    for (let i = a; i < keys.length - b; i++) {
      const s = document.createElement("span");
      s.innerHTML = (A.textMode ? esc(lines[i]) : highlightLine(lines[i], decos.get(i))) + "\n";
      added.push(s);
    }
    const ref = lineEls[a] ?? code.lastChild;
    added.forEach((s) => code!.insertBefore(s, ref));
    lineEls.splice(a, 0, ...added);
    lineKeys = keys;
    const gk = A.textMode ? "" : `${lines.length}|${[...marks].join(",")}`;
    if (gk !== gutterKey) {
      gutterKey = gk;
      gutter.innerHTML = A.textMode ? "" : lines.map((_, i) => (marks.has(i) ? `<span class="${marks.get(i)}">${i + 1}</span>` : String(i + 1))).join("\n") + "\n ";
    }
  }

  let paintLines: string[] = [];
  let paintStarts: number[] = [];

  function roleDecos(lines: string[], starts: number[], lineAt: (x: number) => number, decos: Map<number, Deco[]>) {
    const link = currentLink();
    const byLine = new Map<number, Deco[]>();
    for (const r of roleSpans()) {
      const li = lineAt(r.s);
      const s = r.s - starts[li];
      const e = Math.min(r.e - starts[li], lines[li].length);
      (byLine.get(li) ?? byLine.set(li, []).get(li)!).push([s, e, `r-${r.info.role}${link && r.info.link === link ? " r-link-on" : ""}`]);
    }
    if (o.kind !== "jsonl") {
      if (A.syntaxOk) lastGood = new Map([...byLine].map(([li, d]) => [lines[li], d.map((x): Deco => [x[0], x[1], x[2].replace(" r-link-on", "")])]));
      else {
        const err = A.issues.find((i) => i.severity === "error" && i.start >= 0);
        const from = err ? lineAt(err.start) + 1 : lines.length;
        for (let li = from; li < lines.length; li++) {
          const d = lastGood.get(lines[li]);
          if (d && !byLine.has(li)) byLine.set(li, d);
        }
      }
    }
    for (const [li, d] of byLine) decos.set(li, [...(decos.get(li) ?? []), ...d]);
  }

  function insert(s: string) {
    ta!.focus();
    if (!document.execCommand("insertText", false, s)) {
      ta!.setRangeText(s, ta!.selectionStart, ta!.selectionEnd, "end");
      onInput();
    }
  }

  function replaceAll(s: string) {
    if (s === ta!.value) return;
    const top = scroll.scrollTop;
    ta!.focus({ preventScroll: true });
    ta!.select();
    insert(s);
    ta!.setSelectionRange(0, 0);
    scroll.scrollTop = top;
  }

  function format() {
    if (view.mode !== "raw" || A.textMode || !A.syntaxOk) return;
    replaceAll(serialize(A.value));
  }

  function onKey(e: KeyboardEvent) {
    const t = ta!;
    if (o.roles) hideRoleTip();
    if (e.key === "Escape") return void (escTab = true);
    if (e.key === "Tab" && escTab) return void (escTab = false);
    escTab = false;
    if (e.code === "KeyF" && e.shiftKey && e.altKey) {
      e.preventDefault();
      format();
      return;
    }
    if (A.textMode || e.metaKey || e.ctrlKey || e.altKey) return;
    const v = t.value;
    const s0 = t.selectionStart, s1 = t.selectionEnd;
    if (e.key === "Tab") {
      e.preventDefault();
      if (!e.shiftKey && !v.slice(s0, s1).includes("\n")) return insert("  ");
      // Indent / outdent every selected line.
      const ls = v.lastIndexOf("\n", s0 - 1) + 1;
      const le = s1 > s0 && v[s1 - 1] === "\n" ? s1 - 1 : s1;
      const block = v.slice(ls, le);
      const next = block.split("\n").map((l) => (e.shiftKey ? l.replace(/^ {1,2}/, "") : `  ${l}`)).join("\n");
      t.setSelectionRange(ls, le);
      insert(next);
      t.setSelectionRange(ls, ls + next.length);
      return;
    }
    if (e.key === "Enter" && !e.shiftKey && s0 === s1 && o.kind !== "jsonl") {
      const ls = v.lastIndexOf("\n", s0 - 1) + 1;
      const indent = /^[ \t]*/.exec(v.slice(ls, s0))![0];
      const before = v.slice(ls, s0).trimEnd().slice(-1);
      const after = v.slice(s1).match(/^[ \t]*(.)/)?.[1];
      if (!(before === "{" || before === "[")) return; // let the browser insert a newline, then keep indent below
      e.preventDefault();
      const inner = `\n${indent}  `;
      if ((before === "{" && after === "}") || (before === "[" && after === "]")) {
        insert(inner + `\n${indent}`);
        t.setSelectionRange(s0 + inner.length, s0 + inner.length);
      } else insert(inner);
      return;
    }
    if (e.key === "Enter" && !e.shiftKey && o.kind !== "jsonl") {
      const ls = v.lastIndexOf("\n", s0 - 1) + 1;
      const indent = /^[ \t]*/.exec(v.slice(ls, s0))![0];
      if (!indent) return;
      e.preventDefault();
      insert(`\n${indent}`);
    }
  }

  let measure: CanvasRenderingContext2D | undefined;
  function metrics() {
    const cs = getComputedStyle(code!);
    const lh = parseFloat(cs.lineHeight) || 20;
    const ctx = (measure ??= document.createElement("canvas").getContext("2d")!);
    ctx.font = cs.font;
    return { lh, cw: ctx.measureText("0000000000").width / 10, pt: parseFloat(cs.paddingTop), pl: parseFloat(cs.paddingLeft) };
  }

  function revealOffset(start: number, end: number) {
    if (!ta) return;
    ta.focus({ preventScroll: true });
    ta.setSelectionRange(start, end);
    if (A.textMode) return;
    const before = text.slice(0, start);
    const line = before.split("\n").length - 1;
    const col = start - before.lastIndexOf("\n") - 1;
    const m = metrics();
    const y = m.pt + line * m.lh;
    if (y < scroll.scrollTop || y + m.lh > scroll.scrollTop + scroll.clientHeight) scroll.scrollTop = y - scroll.clientHeight / 3;
    const x = (gutter?.offsetWidth ?? 0) + m.pl + col * m.cw;
    if (x < scroll.scrollLeft + (gutter?.offsetWidth ?? 0) + 20 || x > scroll.scrollLeft + scroll.clientWidth - 20) scroll.scrollLeft = Math.max(0, x - scroll.clientWidth / 2);
  }

  // ------------------------------------------------------------------ object view
  interface Ctx { parent: Record<string | number, unknown>; key: string | number; path: string }
  const doc: Record<string, unknown> = { v: undefined };
  let tree: HTMLElement | undefined;
  let lintTimer = 0;

  function emit() {
    usage.clear();
    text = serialize(doc.v);
    o.onChange(text);
    ctxMemo = undefined;
    clearTimeout(lintTimer);
    lintTimer = window.setTimeout(() => {
      A = finish(doc.v, [], undefined, false);
      renderLint();
    }, 150);
  }

  function buildObject() {
    usage.clear();
    doc.v = structuredClone(A.value);
    A = finish(doc.v, [], undefined, false);
    tree = h("div", { class: "jt", role: "tree", "aria-label": typeof o.label === "string" ? o.label : "JSON" });
    tree.append(renderNode({ parent: doc, key: "v", path: "" }, () => buildBody()));
    scroll.replaceChildren(tree);
    autosize(tree);
  }

  function buildBody() {
    if (view.mode === "object") {
      const top = scroll.scrollTop;
      tree = h("div", { class: "jt", role: "tree" });
      tree.append(renderNode({ parent: doc, key: "v", path: "" }, () => buildBody()));
      scroll.replaceChildren(tree);
      autosize(tree);
      scroll.scrollTop = top;
      markTree();
    }
  }

  function autosize(el: HTMLElement) {
    requestAnimationFrame(() => el.querySelectorAll<HTMLTextAreaElement>("textarea.jn-str").forEach(grow));
  }
  function grow(t: HTMLTextAreaElement) {
    t.style.height = "auto";
    t.style.height = `${t.scrollHeight}px`;
  }

  function remap(keys: Iterable<string>, from: string, to: string, apply: (oldK: string, newK: string | undefined) => void) {
    for (const k of [...keys]) if (k === from || k.startsWith(`${from}/`)) apply(k, to ? to + k.slice(from.length) : undefined);
  }
  function movePrefix(from: string, to: string | undefined) {
    remap(view.expanded, from, to ?? "", (k, n) => (view.expanded.delete(k), n && view.expanded.add(n)));
    remap(view.shown.keys(), from, to ?? "", (k, n) => {
      const c = view.shown.get(k)!;
      view.shown.delete(k);
      if (n) view.shown.set(n, c);
    });
  }

  // ---- field roles in the tree (only when o.roles is set)
  // roleCtx() may parse a whole document, so one value is shared by everything rendered in the same task.
  let ctxMemo: RoleCtx | undefined;
  function rctx(): RoleCtx {
    if (!ctxMemo) {
      ctxMemo = o.roleCtx?.() ?? {};
      queueMicrotask(() => (ctxMemo = undefined));
    }
    return ctxMemo;
  }
  const keyInfo = (ctx: Ctx) => (o.roles && !Array.isArray(ctx.parent) ? keyRole(o.roles, ctx.path, rctx()) : undefined);
  const valueInfo = (ctx: Ctx) => (o.roles ? valueRole(o.roles, ctx.path, ctx.parent[ctx.key], rctx()) : undefined);

  /** How often each linked name appears in the document (cleared on every edit). */
  const usage = new Map<string, string | undefined>();
  function usageOf(link: string): string | undefined {
    if (usage.has(link)) return usage.get(link);
    const rows = new Set<string>();
    let n = 0;
    const hit = (p: string) => (n++, rows.add(unptr(p)[0]));
    const walk = (v: unknown, path: string) => {
      if (Array.isArray(v)) v.forEach((x, i) => walk(x, ptr(path, i)));
      else if (isObj(v))
        for (const [k, x] of Object.entries(v)) {
          const p = ptr(path, k);
          if (keyRole(o.roles!, p, rctx())?.link === link) hit(p);
          // a row's state is the user's own data: nothing in it is linked
          if (!(o.roles === "rows" && path.lastIndexOf("/") === 0 && k === "state")) walk(x, p);
        }
      else if (valueRole(o.roles!, path, v, rctx())?.link === link) hit(path);
    };
    walk(doc.v, "");
    const total = Array.isArray(doc.v) ? doc.v.length : 0;
    const s = o.roles === "rows" ? `Used in ${rows.size} of ${total} ${total === 1 ? "row" : "rows"}` : n > 1 ? `Appears ${n} times here` : undefined;
    usage.set(link, s);
    return s;
  }

  /** Re-applies the role class and data-link (after a rename or an edit changed what the element shows). */
  function paintRole(el: HTMLElement) {
    const of = (el as unknown as { _roleOf?: () => { info?: RoleInfo } })._roleOf;
    if (!of) return;
    const { info } = of();
    el.classList.remove("r-fixed", "r-enum", "r-name", "r-content");
    if (info) el.classList.add(`r-${info.role}`);
    if (info?.link) el.dataset.link = info.link;
    else delete el.dataset.link;
    el.classList.toggle("link-on", !!info?.link && info.link === currentLink());
  }
  const repaintRoles = (root: HTMLElement) => [root, ...root.querySelectorAll<HTMLElement>("[data-r]")].forEach(paintRole);

  /** Keeps the highlight on a focused name when the pointer leaves another one. */
  function settleLink() {
    const a = document.activeElement as HTMLElement | null;
    highlightLink(a?.dataset?.link ?? "");
  }

  /** Gives an element its role class, tooltip and linked-name highlighting. */
  function decorate<T extends HTMLElement>(el: T, of: () => { info?: RoleInfo; name: string }): T {
    if (!o.roles) return el;
    (el as unknown as { _roleOf: typeof of })._roleOf = of;
    el.setAttribute("data-r", "");
    paintRole(el);
    let linked = false;
    const show = () => {
      const { info, name } = of();
      if (!info) return;
      const r = el.getBoundingClientRect();
      showRoleTip(info, r.left, r.bottom - 14, name, info.link ? usageOf(info.link) : undefined);
      linked = !!info.link;
      if (info.link) highlightLink(info.link);
    };
    const hide = () => {
      hideRoleTip();
      if (linked) settleLink();
      linked = false;
    };
    el.addEventListener("mouseenter", show);
    el.addEventListener("focus", show);
    el.addEventListener("mouseleave", hide);
    el.addEventListener("blur", () => {
      hideRoleTip();
      if (el.dataset.link) setTimeout(settleLink);
    });
    // typing a name changes which link it belongs to
    el.addEventListener("input", () => {
      hideRoleTip();
      paintRole(el);
      if (el.dataset.link) highlightLink(el.dataset.link);
      else if (linked) highlightLink("");
      linked = !!el.dataset.link;
    });
    return el;
  }

  /** The JSON types a hunch-defined key may hold, or undefined when any type goes. */
  function fixedTypes(ctx: Ctx, info: RoleInfo | undefined): readonly string[] | undefined {
    if (info?.role !== "fixed") return undefined;
    switch (String(ctx.key)) {
      case "state": return ["string", "object"];
      case "criteria": return [(ctx.parent as Record<string, unknown>).type === "score" ? "array" : "object"];
      case "threshold": case "start": case "end": return ["number"];
      case "answers": case "probabilities": return ["object"];
      default: return ["string"];
    }
  }

  /** Why a required hunch key can't be removed. */
  function requiredWhy(ctx: Ctx): string {
    const k = String(ctx.key);
    const segs = unptr(ctx.path);
    if (o.roles === "rows") return `hunch needs "${k}" in every ${segs.length === 2 ? "row" : "span"}`;
    const type = (ctx.parent as Record<string, unknown>).type;
    return `hunch needs "${k}" in every ${k === "criteria" && typeof type === "string" ? `${type} ` : ""}question`;
  }

  /** A sensible starting value for a key hunch allows in the object at `path`. */
  function defaultFor(parent: Record<string, unknown>, path: string, key: string): unknown {
    const qs = rctx().questions ?? {};
    const segs = unptr(path);
    const crit = (q: string) => {
      const d = qs[q];
      return isObj(d) && isObj(d.criteria) ? Object.keys(d.criteria) : [];
    };
    if (o.roles === "rows" && segs.length === 2 && segs[1] === "answers") {
      // key is a question name: answer it with the shape its type wants
      const d = qs[key];
      const type = isObj(d) ? d.type : undefined;
      return type === "noul" ? true : type === "score" ? 0 : type === "spans" ? [] : crit(key)[0] ?? "";
    }
    switch (key) {
      case "type": return "choice";
      case "criteria": return parent.type === "score" ? [] : {};
      case "threshold": return 0.5;
      case "answers": return {};
      case "label": return o.roles === "rows" ? crit(segs[2])[0] ?? "" : "";
      case "start": case "end": return 0;
      default: return "";
    }
  }

  /** Switching a question's type reshapes its criteria (levels are a list, the rest an object). */
  function retype(q: Record<string, unknown>, to: string) {
    const c = q.criteria;
    if (to === "score" && isObj(c)) q.criteria = Object.values(c).map((x) => (typeof x === "string" ? x : JSON.stringify(x)));
    else if (to !== "score" && Array.isArray(c)) q.criteria = Object.fromEntries(c.map((x, i) => [`option_${i + 1}`, typeof x === "string" ? x : JSON.stringify(x)]));
  }

  function renderNode(ctx: Ctx, rerenderParent: () => void): HTMLElement {
    const v = ctx.parent[ctx.key];
    const t = typeOf(v);
    const isRoot = ctx.path === "" && ctx.parent === doc;
    const container = t === "object" || t === "array";
    const open = isRoot || view.expanded.has(ctx.path);
    const el = h("div", { class: `jn${isRoot ? " root" : ""}`, "data-path": ctx.path, role: "treeitem", "aria-expanded": container ? String(open) : undefined });
    (el as unknown as { _ctx: Ctx })._ctx = ctx;
    const rerender = () => {
      const n = renderNode(ctx, rerenderParent);
      el.replaceWith(n);
      autosize(n);
      markTree();
      return n;
    };
    const toggle = () => {
      if (open) view.expanded.delete(ctx.path);
      else view.expanded.add(ctx.path);
      rerender().querySelector<HTMLElement>(".jn-tog")?.focus();
    };
    const line = h("div", { class: "jn-line" });
    if (!isRoot) line.append(container ? h("button", { type: "button", class: "jn-tog", "aria-label": open ? "Collapse" : "Expand", onclick: toggle }, open ? "▾" : "▸") : h("span", { class: "jn-tog" }));
    if (!isRoot) {
      if (Array.isArray(ctx.parent)) line.append(h("span", { class: "jn-idx" }, String(ctx.key)));
      else line.append(...nodes(keyInput(ctx, el), h("span", { class: "j-p" }, ":")));
    }
    if (container) {
      const n = t === "array" ? (v as unknown[]).length : Object.keys(v as object).length;
      const word = o.kind === "jsonl" && isRoot ? (n === 1 ? "row" : "rows") : t === "array" ? (n === 1 ? "item" : "items") : n === 1 ? "key" : "keys";
      line.append(h("span", { class: "jn-sum", onclick: isRoot ? undefined : toggle }, t === "array" ? `[ ${n} ${word} ]` : `{ ${n} ${word} }`));
      if (!open && n) {
        const s = JSON.stringify(v);
        const prev = h("code", { class: "jn-prev", onclick: toggle });
        prev.innerHTML = highlightLine(s.length > 140 ? `${s.slice(0, 139)}…` : s);
        line.append(prev);
      }
    } else line.append(...nodes(valueEditor(ctx, t, rerender)));
    if (!isRoot) line.append(actions(ctx, t, rerender, rerenderParent));
    el.append(line);
    if (container && open) el.append(children(v as Record<string, unknown> | unknown[], ctx.path, rerender));
    return el;
  }

  function children(v: Record<string, unknown> | unknown[], path: string, rerender: () => HTMLElement): HTMLElement {
    const kids = h("div", { class: "jn-kids", role: "group" });
    const keys: (string | number)[] = Array.isArray(v) ? v.map((_, i) => i) : Object.keys(v);
    const limit = view.shown.get(path) ?? PAGE;
    for (const k of keys.slice(0, limit)) kids.append(renderNode({ parent: v as Record<string | number, unknown>, key: k, path: ptr(path, k) }, rerender));
    const row = h("div", { class: "jn-foot" });
    if (keys.length > limit)
      row.append(h("button", { type: "button", class: "jn-more", onclick: () => (view.shown.set(path, limit + PAGE), rerender()) }, `Show ${Math.min(PAGE, keys.length - limit)} more (${keys.length - limit} hidden)`));
    const allowed = o.roles && !Array.isArray(v) ? allowedKeys(o.roles, path, rctx()) : undefined;
    if (allowed) {
      const missing = allowed.filter((a) => !Object.hasOwn(v, a.key));
      // missing required keys show where they belong, one click away
      for (const a of missing.filter((a) => a.required))
        kids.append(h("button", { type: "button", class: "jn-ghost", title: `${a.detail}. Click to add it.`, onclick: () => add(v, path, rerender, a.key) }, "+ ", h("code", {}, a.key), h("small", {}, "required")));
      if (missing.length) row.append(addMenu(missing, (k) => add(v, path, rerender, k)));
    } else
      row.append(h("button", { type: "button", class: "jn-add", onclick: () => add(v, path, rerender) }, Array.isArray(v) ? (o.kind === "jsonl" && path === "" ? "+ Add row" : "+ Add item") : "+ Add field"));
    if (row.childElementCount) kids.append(row);
    return kids;
  }

  /** "+ Add field" where hunch decides the keys: a menu of the ones not there yet. */
  function addMenu(missing: { key: string; required: boolean; detail: string }[], pick: (k: string) => void): HTMLSelectElement {
    const sel = h(
      "select",
      { class: "jn-add jn-add-menu", "aria-label": "Add a field" },
      h("option", { value: "", selected: true, disabled: true, hidden: true }, "+ Add field"),
      missing.map((a) => h("option", { value: a.key }, `${a.key} · ${a.detail} · ${a.required ? "required" : "optional"}`)),
    ) as HTMLSelectElement;
    sel.addEventListener("change", () => sel.value && pick(sel.value));
    return sel;
  }

  function add(v: Record<string, unknown> | unknown[], path: string, rerender: () => HTMLElement, key?: string) {
    const custom = key === undefined ? o.newEntry?.(path) : undefined;
    let child: string;
    if (Array.isArray(v)) {
      const span = !custom && o.roles === "rows" && unptr(path).length === 3 && allowedKeys("rows", ptr(path, v.length), rctx());
      v.push(custom ? structuredClone(custom.value) : span ? { label: defaultFor({}, ptr(path, v.length), "label"), start: 0, end: 0 } : v.length ? blank(v[v.length - 1]) : "");
      child = ptr(path, v.length - 1);
      view.shown.set(path, Math.max(view.shown.get(path) ?? PAGE, v.length));
    } else if (key !== undefined) {
      define(v, key, defaultFor(v, path, key));
      child = ptr(path, key);
    } else {
      const sugg = (o.suggestKey?.(path) ?? []).filter((k) => !Object.hasOwn(v, k));
      let k = custom?.key ?? sugg[0] ?? "field";
      for (let n = 2; Object.hasOwn(v, k); n++) k = `${custom?.key ?? sugg[0] ?? "field"}_${n}`;
      define(v, k, custom ? structuredClone(custom.value) : "");
      child = ptr(path, k);
    }
    const nv = Array.isArray(v) ? v[v.length - 1] : v[unptr(child).pop()!];
    if (typeof nv === "object" && nv !== null) view.expanded.add(child);
    emit();
    const n = rerender();
    const target = n.querySelector<HTMLElement>(`[data-path="${CSS.escape(child)}"]`);
    target?.scrollIntoView({ block: "nearest" });
    // a key hunch named is done: go straight to its value
    const line = target?.firstElementChild;
    const f = key !== undefined
      ? line?.querySelector<HTMLElement>("textarea, input:not(.jn-key), select.jn-qtype, .jn-bool, .jn-tog")
      : target?.querySelector<HTMLInputElement | HTMLTextAreaElement>(Array.isArray(v) ? "textarea, input" : "input.jn-key");
    f?.focus();
    if (f instanceof HTMLInputElement) f.select();
  }

  function datalist(opts: string[] | undefined, input: HTMLInputElement): Child {
    if (!opts?.length) return null;
    const id = `je-dl-${++uid}`;
    input.setAttribute("list", id);
    return h("datalist", { id }, opts.map((x) => h("option", { value: x })));
  }

  function keyInput(ctx: Ctx, el: HTMLElement): Child {
    const key = () => String(ctx.key);
    const roleOf = () => ({ info: keyInfo(ctx), name: key() });
    if (roleOf().info?.role === "fixed")
      return decorate(
        h("span", { class: "jn-key", tabindex: 0, "aria-label": `${key()}: hunch keyword, can't be renamed` }, key(), h("span", { class: "jn-lock", "aria-hidden": "true" })),
        roleOf,
      );
    const inp = decorate(h("input", { class: "jn-key", spellcheck: "false", "aria-label": "Field name", size: Math.max(1, key().length) }) as HTMLInputElement, roleOf);
    inp.value = key();
    const dl = datalist(o.suggestKey?.(parentPtr(ctx.path)), inp);
    const taken = (k: string) => k !== key() && Object.hasOwn(ctx.parent, k);
    inp.addEventListener("input", () => {
      inp.size = Math.max(1, inp.value.length);
      inp.classList.toggle("invalid", taken(inp.value));
      inp.title = taken(inp.value) ? `"${inp.value}" already exists here` : "";
    });
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        inp.blur();
      } else if (e.key === "Escape") {
        inp.value = key();
        inp.blur();
      }
    });
    inp.addEventListener("change", () => {
      const nk = inp.value;
      if (nk === key()) return;
      if (taken(nk)) {
        inp.value = key();
        inp.size = Math.max(1, key().length);
        inp.classList.remove("invalid");
        inp.title = "";
        return;
      }
      // Rename in place, keeping key order, and re-point this subtree's paths.
      const entries = Object.entries(ctx.parent);
      for (const k of Object.keys(ctx.parent)) delete ctx.parent[k];
      for (const [k, x] of entries) define(ctx.parent as Record<string, unknown>, k === key() ? nk : k, x);
      const oldPath = ctx.path;
      const newPath = ptr(parentPtr(oldPath), nk);
      movePrefix(oldPath, newPath);
      for (const d of [el, ...el.querySelectorAll<HTMLElement>("[data-path]")]) {
        const c = (d as unknown as { _ctx: Ctx })._ctx;
        c.path = newPath + c.path.slice(oldPath.length);
        d.dataset.path = c.path;
      }
      ctx.key = nk;
      emit();
      // names below this key (e.g. a question's options) are linked through it
      if (o.roles) repaintRoles(el);
    });
    return [inp, dl];
  }

  function valueEditor(ctx: Ctx, t: ReturnType<typeof typeOf>, rerender: () => HTMLElement): Child {
    const v = ctx.parent[ctx.key];
    const set = (x: unknown) => {
      ctx.parent[ctx.key] = x;
      emit();
    };
    const roleOf = () => ({ info: valueInfo(ctx), name: String(ctx.parent[ctx.key]) });
    if (t === "string" && roleOf().info?.role === "enum") return decorate(typeSelect(ctx, v as string), roleOf);
    const el = valueInput(ctx, t, v, set, rerender);
    if (el instanceof HTMLElement) decorate(el, roleOf);
    else if (Array.isArray(el) && el[0] instanceof HTMLElement) decorate(el[0], roleOf);
    return el;
  }

  /** The question type, as a choice between the types hunch knows. */
  function typeSelect(ctx: Ctx, v: string): HTMLSelectElement {
    const opts = QUESTION_TYPES.includes(v) ? QUESTION_TYPES : [...QUESTION_TYPES, v];
    const sel = h(
      "select",
      { class: "jn-qtype", "aria-label": "Question type" },
      opts.map((x) => h("option", { value: x, selected: x === v }, QUESTION_TYPES.includes(x) ? x : `${x || "(empty)"}: not a type`)),
    ) as HTMLSelectElement;
    sel.addEventListener("change", () => {
      ctx.parent[ctx.key] = sel.value;
      retype(ctx.parent as Record<string, unknown>, sel.value);
      emit();
      // the type decides what the criteria keys are and which fields are allowed: redraw everything
      ctxMemo = undefined;
      buildBody();
      tree?.querySelector<HTMLElement>(`[data-path="${CSS.escape(ctx.path)}"] .jn-qtype`)?.focus();
    });
    return sel;
  }

  function valueInput(ctx: Ctx, t: ReturnType<typeof typeOf>, v: unknown, set: (x: unknown) => void, rerender: () => HTMLElement): Child {
    if (t === "string") {
      const sugg = o.suggestValue?.(ctx.path);
      if (sugg?.length) {
        const inp = h("input", { class: "jn-str jn-enum", spellcheck: "false", "aria-label": "Text value", size: Math.max(4, (v as string).length + 1) }) as HTMLInputElement;
        inp.value = v as string;
        inp.addEventListener("input", () => {
          inp.size = Math.max(4, inp.value.length + 1);
          inp.classList.toggle("unknown", !!inp.value && !sugg.includes(inp.value));
          set(inp.value);
        });
        inp.classList.toggle("unknown", !!inp.value && !sugg.includes(inp.value));
        return [inp, datalist(sugg, inp)];
      }
      const ta = h("textarea", { class: "jn-str", rows: 1, spellcheck: "false", "aria-label": "Text value" }) as HTMLTextAreaElement;
      ta.value = v as string;
      ta.addEventListener("input", () => {
        grow(ta);
        set(ta.value);
      });
      return ta;
    }
    if (t === "number") {
      const inp = h("input", { class: "jn-num", inputmode: "decimal", spellcheck: "false", "aria-label": "Number value", size: Math.max(3, String(v).length + 1) }) as HTMLInputElement;
      inp.value = String(v);
      inp.addEventListener("input", () => {
        const s = inp.value.trim();
        const ok = NUMBER.test(s);
        inp.size = Math.max(3, inp.value.length + 1);
        inp.classList.toggle("invalid", !ok);
        inp.title = ok ? "" : "Not a JSON number";
        if (ok) set(Number(s));
      });
      inp.addEventListener("change", () => {
        if (!NUMBER.test(inp.value.trim())) {
          inp.value = String(ctx.parent[ctx.key]);
          inp.classList.remove("invalid");
          inp.title = "";
        }
      });
      return inp;
    }
    if (t === "boolean")
      return h("button", { type: "button", class: "jn-bool", "aria-pressed": String(v), title: "Click to flip", onclick: () => (set(!ctx.parent[ctx.key]), rerender().querySelector<HTMLElement>(".jn-bool")?.focus()) }, String(v));
    return h("span", { class: "j-null" }, "null");
  }

  function actions(ctx: Ctx, t: ReturnType<typeof typeOf>, rerender: () => HTMLElement, rerenderParent: () => void): HTMLElement {
    const key = keyInfo(ctx);
    // hunch decides the type of its own keys and of the question type value
    const fixed = valueInfo(ctx)?.role === "enum" ? ["string"] : fixedTypes(ctx, key);
    // a value of the wrong type keeps the select, so it can be fixed
    const types = !fixed ? TYPES : fixed.includes(t) ? fixed : [t, ...fixed];
    const sel = h("select", { class: "jn-type", "aria-label": "Value type", title: "Change the value type", hidden: types.length < 2 }, types.map((x) => h("option", { value: x, selected: x === t }, x))) as HTMLSelectElement;
    sel.addEventListener("change", () => {
      const to = sel.value as (typeof TYPES)[number];
      ctx.parent[ctx.key] = convert(ctx.parent[ctx.key], to);
      if (to === "object" || to === "array") view.expanded.add(ctx.path);
      emit();
      rerender().querySelector<HTMLElement>(".jn-type")?.focus();
    });
    const inArray = Array.isArray(ctx.parent);
    const remove = () => {
      if (inArray) {
        const arr = ctx.parent as unknown as unknown[];
        const idx = ctx.key as number;
        arr.splice(idx, 1);
        const base = parentPtr(ctx.path);
        movePrefix(ctx.path, undefined);
        for (let j = idx + 1; j <= arr.length; j++) movePrefix(ptr(base, j), ptr(base, j - 1));
      } else {
        delete ctx.parent[ctx.key];
        movePrefix(ctx.path, undefined);
      }
      emit();
      rerenderParent();
    };
    const dup = () => {
      const arr = ctx.parent as unknown as unknown[];
      const idx = ctx.key as number;
      const base = parentPtr(ctx.path);
      for (let j = arr.length - 1; j > idx; j--) movePrefix(ptr(base, j), ptr(base, j + 1));
      arr.splice(idx + 1, 0, structuredClone(arr[idx]));
      const lim = view.shown.get(base);
      if (lim !== undefined) view.shown.set(base, lim + 1);
      emit();
      rerenderParent();
    };
    return h(
      "span",
      { class: "jn-act" },
      sel,
      inArray && h("button", { type: "button", title: "Duplicate", "aria-label": "Duplicate", onclick: dup }, "⧉"),
      key?.required
        ? h("button", { type: "button", class: "jn-del locked", title: requiredWhy(ctx), "aria-label": requiredWhy(ctx), "aria-disabled": "true" }, "×")
        : h("button", { type: "button", class: "jn-del", title: "Remove", "aria-label": "Remove", onclick: remove }, "×"),
    );
  }

  function expandAll(on: boolean) {
    if (!tree) return;
    view.expanded.clear();
    if (on) {
      // Expand everything that is not huge; big arrays stay paged.
      let budget = 3000;
      const walk = (v: unknown, path: string) => {
        if (budget-- <= 0 || typeof v !== "object" || v === null) return;
        if (path) view.expanded.add(path);
        const entries: [string | number, unknown][] = Array.isArray(v) ? v.slice(0, view.shown.get(path) ?? PAGE).map((x, i) => [i, x]) : Object.entries(v);
        for (const [k, x] of entries) walk(x, ptr(path, k));
      };
      walk(doc.v, "");
    }
    buildBody();
  }

  function markTree() {
    if (!tree) return;
    tree.querySelectorAll(".has-err, .has-warn").forEach((e) => {
      e.classList.remove("has-err", "has-warn");
      e.removeAttribute("title");
    });
    const byPath = new Map<string, HTMLElement>();
    tree.querySelectorAll<HTMLElement>("[data-path]").forEach((e) => byPath.set(e.dataset.path!, e));
    const notes = new Map<HTMLElement, string[]>();
    for (const is of A.issues.slice(0, 500)) {
      let p = is.path ?? "";
      while (p && !byPath.has(p)) p = parentPtr(p);
      const line = byPath.get(p)?.firstElementChild as HTMLElement | undefined;
      if (!line) continue;
      line.classList.add(is.severity === "error" ? "has-err" : "has-warn");
      notes.set(line, [...(notes.get(line) ?? []), (p !== is.path ? `${prettyPath(is.path ?? "", o.kind === "jsonl")}: ` : "") + is.message]);
    }
    for (const [line, ms] of notes) line.title = ms.join("\n");
  }

  function revealPath(path: string) {
    if (view.mode !== "object") return;
    const segs = unptr(path);
    let p = "";
    let v: unknown = doc.v;
    for (const s of segs) {
      if (Array.isArray(v)) {
        const i = Number(s);
        if (i >= (view.shown.get(p) ?? PAGE)) view.shown.set(p, Math.ceil((i + 1) / PAGE) * PAGE);
      }
      if (typeof v !== "object" || v === null) break;
      v = (v as Record<string, unknown>)[s];
      p = ptr(p, s);
      if (typeof v === "object" && v !== null) view.expanded.add(p);
    }
    buildBody();
    let q = path;
    let el: HTMLElement | null = null;
    while (!(el = tree!.querySelector<HTMLElement>(`[data-path="${CSS.escape(q)}"]`)) && q) q = parentPtr(q);
    if (!el) return;
    el.scrollIntoView({ block: "center" });
    el.classList.remove("flash");
    void el.offsetWidth;
    el.classList.add("flash");
    el.querySelector<HTMLElement>(".jn-line input, .jn-line textarea, .jn-line button")?.focus({ preventScroll: true });
  }

  // ------------------------------------------------------------------ assemble
  function build() {
    if (view.mode === "object") {
      ta = code = gutter = undefined;
      buildObject();
    } else {
      tree = undefined;
      A = analyze(text);
      buildRaw();
    }
    renderLint();
  }
  build();

  return {
    el: root,
    relint() {
      A = view.mode === "object" ? finish(doc.v, [], undefined, false) : analyze(text);
      if (view.mode === "raw") paint();
      renderLint();
    },
    result: () => {
      if (view.mode === "object") {
        clearTimeout(lintTimer);
        A = finish(doc.v, [], undefined, false);
        renderLint();
      }
      return { errors: A.errors, syntaxOk: A.syntaxOk, value: view.mode === "object" ? doc.v : A.value, textMode: A.textMode };
    },
  };
}
