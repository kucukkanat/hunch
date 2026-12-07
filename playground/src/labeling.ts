// ---------------------------------------------------------------------------------------------
// "Training data" tab: label one row at a time (keyboard first, model guesses as suggestions),
// scan everything in a table, see per-option readiness, and import / export data.
// ---------------------------------------------------------------------------------------------
import type { Answer, DecisionResponse, Example, Questions } from "hunch";
import { h, type Child } from "./dom";
import { isObj, parseJsonl } from "./json";
import { jsonBlock, jsonEditor } from "./json-editor";
import { lintQuestions, lintRows } from "./lint";
import { type Mismatch, findMismatches, ignoredLabels } from "./mismatch";
import { type RoleInfo, hideRoleTip, highlightLink, showRoleTip } from "./roles";
import { anatomy } from "./anatomy";

type Q = Questions[string];
type Labels = Record<string, unknown>;

export interface DataCtx {
  taskName: string;
  questions(): Questions;
  rows(): Example[];
  setQuestions(q: Questions): void;
  setRows(r: Example[]): void;
  /** Rows or questions changed in place: persist. */
  changed(): void;
  render(): void;
  canSuggest(): boolean;
  suggest(state: unknown): Promise<DecisionResponse>;
  jsonView(): HTMLElement;
  /** Train button, settings, progress and results, shown under the readiness cards. */
  trainPanel(): HTMLElement;
  restored: boolean;
  reset(): void;
}

type Filter = { kind: "all" } | { kind: "unlabeled" } | { kind: "review" } | { kind: "value"; q: string; v: string } | { kind: "rows"; ids: Set<number>; label: string };
interface Sel { path: string; start: number; end: number; text: string }
type View = "label" | "table" | "json";

const PAGE = 100;
const DV = {
  view: "label" as View,
  cursor: 0,
  filter: { kind: "all" } as Filter,
  search: "",
  page: 0,
  active: 0,
  prefill: true,
  editingState: false,
  sel: undefined as Sel | undefined,
  explain: localStorage.getItem("hunch-pg:explain") !== "hidden",
  mmAll: false,
  anatomy: false,
};
/** Model guesses per state (JSON), as label values plus a short confidence note. */
const SUGG = new Map<string, { labels: Labels; conf: Record<string, string> } | "pending" | "error">();

/** One step of undo for mismatch fixes. */
let UNDO: { questions: Questions; rows: Example[]; msg: string } | undefined;

/** Repaints only the summary panels (mismatches, readiness), leaving the views below untouched. */
let refreshSummary: (() => void) | undefined;
export function refreshDataSummary() {
  refreshSummary?.();
}

export function resetDataView() {
  UNDO = undefined;
  Object.assign(DV, { cursor: 0, filter: { kind: "all" }, search: "", page: 0, active: 0, sel: undefined, editingState: false });
  SUGG.clear();
}

/** Opens a row in the labeling card, optionally seeding the model's guesses for it. */
export function openRow(i: number, state?: unknown, res?: DecisionResponse, questions?: Questions) {
  resetDataView();
  DV.view = "label";
  DV.cursor = i;
  DV.page = Math.floor(i / PAGE);
  if (state !== undefined && res && questions) SUGG.set(skey(state), fromResponse(res, questions));
}

const hasGuess = (v: unknown) => v !== undefined && !(Array.isArray(v) && v.length === 0);
// Touch screens select text with a long-press and drag handles, which never fires mouseup:
// once the selection has settled inside a state block, tell that block to capture it.
let selTimer = 0;
document.addEventListener("selectionchange", () => {
  if (!matchMedia("(pointer: coarse)").matches) return;
  clearTimeout(selTimer);
  selTimer = window.setTimeout(() => {
    const s = getSelection();
    if (!s || s.isCollapsed || !s.anchorNode) return;
    const n = s.anchorNode;
    (n instanceof Element ? n : n.parentElement)?.closest(".lab-text")?.dispatchEvent(new Event("labsel"));
  }, 700);
});

const skey = (s: unknown) => (typeof s === "string" ? s : JSON.stringify(s));
const HL = ["var(--hl-1)", "var(--hl-2)", "var(--hl-3)", "var(--hl-4)", "var(--hl-5)", "var(--hl-6)"];
const pct = (x: number) => `${Math.round(x * 100)}%`;
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? "" : "s"}`;

/**
 * Makes `el` a linked name: hovering or focusing it lights up every place the same name appears
 * (data-link) and explains it. `extra` is computed on demand (e.g. row counts).
 */
function linked<T extends HTMLElement>(el: T, link: string, info: Omit<RoleInfo, "role" | "link">, name: string, extra?: () => string | undefined): T {
  el.dataset.link = link;
  const full: RoleInfo = { role: "name", link, ...info };
  const on = (x: number, y: number) => (showRoleTip(full, x, y, name, extra?.()), highlightLink(link));
  const off = () => (hideRoleTip(), highlightLink(""));
  el.addEventListener("mouseenter", (e) => on(e.clientX, e.clientY));
  el.addEventListener("mouseleave", off);
  el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); on(r.left, r.bottom - 10); });
  el.addEventListener("blur", off);
  return el;
}

// ---------------------------------------------------------------------------------------------
// labels <-> options
// ---------------------------------------------------------------------------------------------
/** The options a question offers, as [value key, display name, description]. */
function options(q: Q): [string, string, string][] {
  const c = q.criteria as unknown;
  switch (q.type) {
    case "noul": {
      const cr = (c ?? {}) as { true?: string; false?: string };
      return [["true", "Yes", cr.true ?? ""], ["false", "No", cr.false ?? ""]];
    }
    case "score":
      return ((c as string[]) ?? []).map((d, i) => [String(i), String(i), d]);
    default:
      return Object.entries((c ?? {}) as Record<string, string>).map(([k, d]) => [k, k, d]);
  }
}

/** A stored label as an option key ("true", "payments", "2"); spans give their labels. */
function keysOf(q: Q, v: unknown): string[] {
  if (v === undefined || v === null) return [];
  switch (q.type) {
    case "noul":
      return typeof v === "boolean" ? [String(v)] : typeof v === "number" ? [String(v >= 0.5)] : [];
    case "choice":
      if (typeof v === "string") return [v];
      if (isObj(v) && isObj(v.probabilities)) {
        const best = Object.entries(v.probabilities).sort((a, b) => Number(b[1]) - Number(a[1]))[0];
        return best ? [best[0]] : [];
      }
      return [];
    case "score":
      if (typeof v === "number") return [String(Math.round(v))];
      if (typeof v === "string") {
        const i = (q.criteria as string[]).indexOf(v);
        return [String(i >= 0 ? i : v)];
      }
      return [];
    case "spans":
      return Array.isArray(v) ? v.filter(isObj).map((s) => String(s.label)) : [];
  }
  return [];
}

function valueFor(q: Q, key: string): unknown {
  if (q.type === "noul") return key === "true";
  if (q.type === "score") return Number(key);
  return key;
}

function fromResponse(res: DecisionResponse, questions: Questions) {
  const labels: Labels = {};
  const conf: Record<string, string> = {};
  for (const [name, a] of Object.entries(res.answers) as [string, Answer][]) {
    if (!questions[name]) continue;
    if (a.type === "noul") {
      labels[name] = a.noul >= 0.5;
      conf[name] = pct(a.noul >= 0.5 ? a.noul : 1 - a.noul);
    } else if (a.type === "choice") {
      labels[name] = a.choice;
      conf[name] = pct(a.probabilities[a.choice] ?? 0);
    } else if (a.type === "score") {
      labels[name] = Math.round(a.score);
      conf[name] = pct(a.confidence);
    } else {
      labels[name] = a.spans.map((s) => ({ label: s.label, start: s.start, end: s.end, ...(s.path ? { path: s.path } : {}) }));
      conf[name] = plural(a.spans.length, "span");
    }
  }
  return { labels, conf };
}

/** Text fields a span can point at: the state itself, or every string inside an object state. */
function textFields(state: unknown): { path: string; text: string }[] {
  if (typeof state === "string") return [{ path: "", text: state }];
  const out: { path: string; text: string }[] = [];
  const walk = (v: unknown, p: string) => {
    if (typeof v === "string") out.push({ path: p, text: v });
    else if (Array.isArray(v)) v.forEach((x, i) => walk(x, `${p}[${i}]`));
    else if (isObj(v)) for (const [k, x] of Object.entries(v)) walk(x, p ? `${p}.${k}` : k);
  };
  walk(state, "");
  return out;
}

/** Resolves a stored span to offsets in its field (spans may be {label, text}). */
function resolveSpan(s: Record<string, unknown>, fields: { path: string; text: string }[]) {
  const f = fields.find((x) => x.path === (typeof s.path === "string" ? s.path : fields[0]?.path ?? ""));
  if (!f) return undefined;
  if (typeof s.start === "number" && typeof s.end === "number") return { path: f.path, start: s.start, end: s.end };
  if (typeof s.text === "string") {
    const i = f.text.indexOf(s.text);
    if (i >= 0) return { path: f.path, start: i, end: i + s.text.length };
  }
  return undefined;
}

// ---------------------------------------------------------------------------------------------
// inference (rows only -> questions)
// ---------------------------------------------------------------------------------------------
export function inferQuestions(rows: unknown[], keep: Questions = {}): Questions {
  const seen = new Map<string, { bool: number; str: Set<string>; num: number; max: number; spans: Set<string>; probs: Set<string> }>();
  for (const r of rows) {
    if (!isObj(r) || !isObj(r.answers)) continue;
    for (const [k, v] of Object.entries(r.answers)) {
      const s = seen.get(k) ?? { bool: 0, str: new Set<string>(), num: 0, max: 0, spans: new Set<string>(), probs: new Set<string>() };
      seen.set(k, s);
      if (typeof v === "boolean") s.bool++;
      else if (typeof v === "string") s.str.add(v);
      else if (typeof v === "number") (s.num++, (s.max = Math.max(s.max, Math.round(v))));
      else if (Array.isArray(v)) v.forEach((x) => isObj(x) && typeof x.label === "string" && s.spans.add(x.label));
      else if (isObj(v) && isObj(v.probabilities)) Object.keys(v.probabilities).forEach((o) => s.probs.add(o));
    }
  }
  const out: Questions = {};
  for (const [name, s] of seen) {
    const old = keep[name] as (Q & { criteria?: unknown }) | undefined;
    const merge = (opts: string[]) => {
      const prev = old && isObj(old.criteria) ? (old.criteria as Record<string, string>) : {};
      return Object.fromEntries([...new Set([...Object.keys(prev), ...opts])].map((o) => [o, prev[o] ?? ""]));
    };
    const ins = old?.instructions ?? "";
    if (s.spans.size) out[name] = { type: "spans", instructions: ins, criteria: merge([...s.spans]) };
    else if (s.str.size || s.probs.size) out[name] = { type: "choice", instructions: ins, criteria: merge([...s.str, ...s.probs]) };
    else if (s.num) {
      const prev = old?.type === "score" ? (old.criteria as string[]) : [];
      const n = Math.max(s.max + 1, prev.length, 2);
      out[name] = { type: "score", instructions: ins, criteria: Array.from({ length: n }, (_, i) => prev[i] ?? `Level ${i}`) };
    } else out[name] = old?.type === "noul" ? old : { type: "noul", instructions: ins };
  }
  return out;
}

function describe(q: Q): string {
  const n = options(q).length;
  return q.type === "noul" ? "yes / no" : q.type === "score" ? `score 0–${n - 1}` : q.type === "choice" ? `choice · ${n} options` : `spans · ${plural(n, "label")}`;
}

/** Lines of plain text or JSON become rows. */
function parseExamples(text: string): Example[] {
  const out: Example[] = [];
  for (const line of text.split("\n")) {
    const t = line.trim();
    if (!t) continue;
    if (t.startsWith("{") || t.startsWith("[")) {
      try {
        const v = JSON.parse(t);
        if (isObj(v) && "state" in v) out.push({ state: v.state as never, answers: (isObj(v.answers) ? v.answers : {}) as never });
        else out.push({ state: v, answers: {} });
        continue;
      } catch {
        /* plain text */
      }
    }
    out.push({ state: t, answers: {} });
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// the tab
// ---------------------------------------------------------------------------------------------
export function dataTab(ctx: DataCtx): HTMLElement {
  const root = h("div", { class: "dt" });
  const Qs = () => ctx.questions();
  const R = () => ctx.rows();
  const names = () => Object.keys(Qs());

  function answered(r: Example, name: string) {
    const v = (r.answers as Labels)?.[name];
    return v !== undefined && v !== null;
  }
  function status(r: Example, review: Map<number, string[]>, i: number): "done" | "part" | "none" | "review" {
    if (review.has(i)) return "review";
    const n = names().filter((k) => answered(r, k)).length;
    return n === 0 ? "none" : n === names().length ? "done" : "part";
  }

  // ------------------------------------------------------------------ linked names
  /** Question name: hover shows what it is and lights up the same name everywhere on the page. */
  function qLink<T extends HTMLElement>(el: T, name: string, hint = ""): T {
    return linked(el, `q:${name}`, { title: "Your question name", detail: "Every row's answers uses exactly this spelling." }, name, () => `Labeled in ${plural(R().filter((r) => answered(r, name)).length, "row")}. ${hint}`.trim());
  }
  /** A choice option or span label. Yes/no and score levels are defined by position, not by name. */
  function optLink<T extends HTMLElement>(el: T, name: string, key: string, hint = ""): T {
    const q = Qs()[name];
    if (!q || (q.type !== "choice" && q.type !== "spans")) return el;
    const spans = q.type === "spans";
    const known = options(q).find((o) => o[0] === key);
    el.removeAttribute("title");
    return linked(
      el,
      `${spans ? "label" : "opt"}:${name}:${key}`,
      known
        ? { title: spans ? "Your span label" : "Your option", detail: spans ? `Rows mark pieces of text with {"label": "${key}"} in "${name}", spelled exactly like this.` : `Rows answer "${name}" with exactly this spelling. Rename it in Edit question to update every row.` }
        : { title: "Not one of the options", detail: `"${name}" has no ${spans ? "label" : "option"} spelled "${key}", so these labels are ignored when you train.` },
      key,
      () => {
        const n = R().filter((r) => keysOf(q, (r.answers as Labels)?.[name]).includes(key)).length;
        return [known?.[2], `Used in ${plural(n, "row")}.`, hint].filter(Boolean).join(" · ");
      },
    );
  }

  function lintIndex() {
    const issues = lintRows(R(), Qs() as Record<string, unknown>);
    const byRow = new Map<number, string[]>();
    for (const is of issues) {
      // Unlabeled rows are a status of their own (grey), not a problem to review.
      if (is.message.startsWith("No answers")) continue;
      const m = /^\/(\d+)/.exec(is.path);
      if (!m) continue;
      const i = Number(m[1]);
      const field = is.path.split("/").slice(2).join(".");
      byRow.set(i, [...(byRow.get(i) ?? []), field ? `${field}: ${is.message}` : is.message]);
    }
    return byRow;
  }

  function filtered(review: Map<number, string[]>): number[] {
    const rows = R();
    const q = DV.search.trim().toLowerCase();
    const f = DV.filter;
    const out: number[] = [];
    rows.forEach((r, i) => {
      if (q && !skey(r.state).toLowerCase().includes(q)) return;
      if (f.kind === "unlabeled" && names().some((k) => answered(r, k))) return;
      if (f.kind === "review" && !review.has(i)) return;
      if (f.kind === "rows" && !f.ids.has(i)) return;
      if (f.kind === "value") {
        const qq = Qs()[f.q];
        if (!qq || !keysOf(qq, (r.answers as Labels)?.[f.q]).includes(f.v)) return;
      }
      out.push(i);
    });
    return out;
  }

  function paint() {
    // the hovered element is about to be replaced and will never get its mouseleave
    hideRoleTip();
    highlightLink("");
    const listScroll = root.querySelector<HTMLElement>(".lab-items")?.scrollTop ?? 0;
    const review = lintIndex();
    const mm = findMismatches(Qs(), R(), (rs) => inferQuestions(rs, Qs()));
    let mmNode: Node = mismatchPanel(mm) ?? document.createComment("mismatches");
    let readyNode: Node = readiness(review);
    refreshSummary = () => {
      if (!root.isConnected) return;
      const m = findMismatches(Qs(), R(), (rs) => inferQuestions(rs, Qs()));
      const n1 = mismatchPanel(m) ?? document.createComment("mismatches");
      mmNode.parentNode?.replaceChild(n1, mmNode);
      mmNode = n1;
      const n2 = readiness(lintIndex());
      readyNode.parentNode?.replaceChild(n2, readyNode);
      readyNode = n2;
    };
    const views: [View, string][] = [["label", "Label"], ["table", "Table"], ["json", "JSON"]];
    root.replaceChildren(
      ...nodes(
        DV.explain && explainer(),
        ctx.restored && h("div", { class: "restored" }, "Your edits to this dataset are saved in this browser.", h("button", { type: "button", class: "linkish", onclick: () => confirm("Discard your edits and go back to the sample data?") && ctx.reset() }, "Reset to the sample")),
        mmNode,
        readyNode,
        h(
          "div",
          { class: "dt-bar" },
          h("div", { class: "seg big", role: "tablist", "aria-label": "Data view" }, views.map(([v, l]) => h("button", { type: "button", role: "tab", "aria-selected": DV.view === v, "aria-pressed": DV.view === v, onclick: () => ((DV.view = v), paint()) }, l))),
          h("span", { class: "je-sp" }),
          h("button", { type: "button", class: "btn ghost sm", onclick: addExamplesDialog }, "+ Add examples"),
          h("button", { type: "button", class: "btn ghost sm", onclick: importDialog }, "Import labeled JSONL"),
          h("button", { type: "button", class: "btn ghost sm", onclick: exportDialog }, "Export"),
          !DV.explain && h("button", { type: "button", class: "linkish", onclick: () => (localStorage.removeItem("hunch-pg:explain"), (DV.explain = true), paint()) }, "How does training data work?"),
        ),
        DV.view === "label" ? labelView(review) : DV.view === "table" ? tableView(review, mm) : ctx.jsonView(),
      ),
    );
    const items = root.querySelector<HTMLElement>(".lab-items");
    if (items) {
      items.scrollTop = listScroll;
      items.querySelector<HTMLElement>(".on")?.scrollIntoView({ block: "nearest" });
    }
    if (DV.view === "label") maybeSuggest();
  }

  // ------------------------------------------------------------------ mismatches
  function code(t: string): Child[] {
    return t.split("`").map((part, k) => (k % 2 ? h("code", {}, part) : part));
  }

  function applyFix(f: { apply: (q: Questions, r: Example[]) => Questions | void; done: string }) {
    UNDO = { questions: structuredClone(Qs()), rows: structuredClone(R()), msg: f.done };
    const next = f.apply(Qs(), R());
    if (next) ctx.setQuestions(next);
    ctx.changed();
    paint();
  }

  function mismatchPanel(mm: Mismatch[]): HTMLElement | null {
    const undo = UNDO
      ? h(
          "div",
          { class: "mm-toast", role: "status" },
          h("span", {}, "✓ ", UNDO.msg),
          h("button", { type: "button", class: "linkish", onclick: () => { const u = UNDO!; UNDO = undefined; ctx.setRows(u.rows); ctx.setQuestions(u.questions); paint(); } }, "Undo"),
          h("button", { type: "button", class: "linkish muted", "aria-label": "Dismiss", onclick: () => ((UNDO = undefined), paint()) }, "×"),
        )
      : null;
    if (!mm.length) return undo;
    const lost = ignoredLabels(mm);
    const shown = DV.mmAll ? mm : mm.slice(0, 5);
    return h(
      "div",
      {},
      undo,
      h(
        "details",
        { class: `mm${lost ? "" : " soft"}`, open: true },
        h(
          "summary",
          {},
          h("b", {}, lost ? `${plural(lost, "label")} will be silently ignored when you train` : "Some questions have no labels"),
          h("span", { class: "muted" }, ` · ${mm.length} ${mm.length === 1 ? "mismatch" : "mismatches"} between the rows and the questions`),
        ),
        h("p", { class: "muted small" }, "Training doesn't fail on these, it just learns from less data. Each fix applies to every affected row and can be undone."),
        h(
          "ul",
          {},
          shown.map((m) =>
            h(
              "li",
              { class: `mm-item ${m.severity}` },
              h("div", { class: "mm-text" }, h("div", { class: "mm-title" }, code(m.title)), h("div", { class: "muted small" }, m.detail, m.lost ? ` ${plural(m.lost, "label")} ignored.` : "")),
              h(
                "div",
                { class: "mm-fixes" },
                m.fixes.map((f, k) => h("button", { type: "button", class: `btn sm${k ? " ghost" : ""}`, onclick: () => applyFix(f) }, f.label)),
                m.rows.length ? h("button", { type: "button", class: "linkish", onclick: () => { DV.filter = { kind: "rows", ids: new Set(m.rows), label: m.title.replace(/`/g, "").split(/[.:]/)[0] }; DV.view = DV.view === "json" ? "table" : DV.view; DV.page = 0; DV.cursor = m.rows[0]; paint(); } }, `Show ${plural(m.rows.length, "row")}`) : null,
              ),
            ),
          ),
        ),
        mm.length > 5 ? h("button", { type: "button", class: "linkish", onclick: () => ((DV.mmAll = !DV.mmAll), paint()) }, DV.mmAll ? "Show fewer" : `Show all ${mm.length}`) : null,
      ),
    );
  }

  // ------------------------------------------------------------------ explainer
  function explainer(): HTMLElement {
    const ex = R()[0];
    const first = names()[0];
    return h(
      "div",
      { class: "explain2" },
      h("div", { class: "ex-head" }, h("b", {}, "How training data works"), h("button", { type: "button", class: "linkish", onclick: () => (localStorage.setItem("hunch-pg:explain", "hidden"), (DV.explain = false), paint()) }, "Hide")),
      h(
        "div",
        { class: "ex-flow" },
        h("div", { class: "ex-box in" }, h("small", {}, "Input"), h("b", {}, "state"), h("span", {}, "The text or JSON the model reads, e.g. a ticket.")),
        h("div", { class: "ex-arrow" }, "→"),
        h("div", { class: "ex-box out" }, h("small", {}, "Outputs"), h("b", {}, "answers"), h("span", {}, "One per question: the correct label for this row.")),
        h("div", { class: "ex-box def" }, h("small", {}, "Defined by"), h("b", {}, "questions"), h("span", {}, "Each one's type, allowed options, and the words the model reads. You ask with them later too.")),
      ),
      ex && first
        ? h("p", { class: "muted" }, "A row is one filled-in example. Answer keys must be question names; a row may skip questions. Label below with the keyboard, or start from your own data with ", h("b", {}, "+ Add examples"), ".")
        : null,
      h(
        "div",
        { class: "ex-anat" },
        h("button", { type: "button", class: "linkish", "aria-expanded": DV.anatomy, onclick: () => ((DV.anatomy = !DV.anatomy), paint()) }, DV.anatomy ? "Hide the anatomy of a row" : "Show the anatomy of a row"),
        DV.anatomy && (R()[DV.cursor] ? anatomy(Qs(), R()[DV.cursor], DV.cursor) : anatomy(Qs(), R()[0], 0)),
      ),
    );
  }

  // ------------------------------------------------------------------ readiness
  function readiness(review: Map<number, string[]>): HTMLElement {
    const rows = R();
    const cards = Object.entries(Qs()).map(([name, q]) => {
      const opts = options(q);
      const counts = new Map<string, number>(opts.map(([k]) => [k, 0]));
      let labeled = 0;
      for (const r of rows) {
        const ks = keysOf(q, (r.answers as Labels)?.[name]);
        if (answered(r, name)) labeled++;
        for (const k of ks) counts.set(k, (counts.get(k) ?? 0) + 1);
      }
      const max = Math.max(1, ...counts.values());
      const known = new Set(opts.map(([k]) => k));
      const low = opts.filter(([k]) => (counts.get(k) ?? 0) < 20).map(([k, n]) => (q.type === "score" ? `level ${n}` : n));
      const zero = opts.filter(([k]) => !counts.get(k)).map(([k, n]) => (q.type === "score" ? `level ${n}` : n));
      const bars = [...counts.entries()].map(([k, c]) => {
        const opt = opts.find((o) => o[0] === k);
        const label = opt ? (q.type === "score" ? `${opt[1]} · ${opt[2]}` : opt[1]) : `${k} (not an option)`;
        const lvl = !known.has(k) ? "bad" : c === 0 ? "bad" : c < 20 ? "low" : c < 50 ? "ok" : "good";
        const on = DV.filter.kind === "value" && DV.filter.q === name && DV.filter.v === k;
        return optLink(
          h(
            "button",
            { type: "button", class: `rd-bar ${lvl}${on ? " on" : ""}`, title: `${c} ${c === 1 ? "row" : "rows"} · click to show them`, onclick: () => ((DV.filter = on ? { kind: "all" } : { kind: "value", q: name, v: k }), (DV.view = DV.view === "json" ? "label" : DV.view), (DV.page = 0), paint()) },
            h("span", { class: "rd-name" }, label),
            h("span", { class: "rd-track" }, h("i", { style: { width: `${(c / max) * 100}%` } })),
            h("span", { class: "rd-n" }, String(c)),
          ),
          name,
          k,
          "Click to show them.",
        );
      });
      const tip = zero.length ? `No examples of ${zero.slice(0, 3).join(", ")}${zero.length > 3 ? "…" : ""} yet: the model can't learn ${zero.length === 1 ? "it" : "them"}.` : low.length ? `Under 20 examples: ${low.slice(0, 3).join(", ")}${low.length > 3 ? "…" : ""}.` : "";
      return h(
        "div",
        { class: "rd-card" },
        h("div", { class: "rd-head" }, qLink(h("b", { tabindex: 0 }, name), name), h("span", { class: "chip" }, describe(q)), h("span", { class: "rd-cov" }, `${labeled}/${rows.length} labeled`), h("button", { type: "button", class: "linkish", onclick: () => questionDialog(name) }, "Edit")),
        h("div", { class: "rd-bars" }, bars),
        tip && h("div", { class: `rd-tip ${zero.length ? "bad" : "low"}` }, tip),
      );
    });
    return h(
      "div",
      { class: "ready" },
      h(
        "div",
        { class: "rd-top" },
        h("h3", {}, "Is it ready to train?"),
        h("span", { class: "muted" }, "Rough guide: about 20 examples per option to start, 50+ for solid accuracy. Click a bar to see those rows."),
        h("span", { class: "je-sp" }),
        review.size ? h("button", { type: "button", class: "chip warnchip", onclick: () => ((DV.filter = { kind: "review" }), (DV.view = "label"), (DV.page = 0), paint()) }, `${plural(review.size, "row")} need review`) : null,
        h("button", { type: "button", class: "btn ghost sm", onclick: () => questionDialog() }, "+ Question"),
      ),
      cards.length ? h("div", { class: "rd-grid" }, cards) : h("p", { class: "muted" }, "No questions yet. Add one, or import labeled rows and let the questions be inferred."),
      ctx.trainPanel(),
    );
  }

  // ------------------------------------------------------------------ label view
  function labelView(review: Map<number, string[]>): HTMLElement {
    const list = filtered(review);
    if (list.length && !list.includes(DV.cursor)) DV.cursor = list[0];
    const pages = Math.max(1, Math.ceil(list.length / PAGE));
    DV.page = Math.min(DV.page, pages - 1);
    const pos = list.indexOf(DV.cursor);
    if (pos >= 0) DV.page = Math.floor(pos / PAGE);
    const rows = R();
    const f = DV.filter;
    const unl = rows.filter((r) => !names().some((k) => answered(r, k))).length;
    const chip = (label: string, on: boolean, fn: () => void) => h("button", { type: "button", class: `fchip${on ? " on" : ""}`, onclick: fn }, label);
    const search = h("input", { class: "lab-search", type: "search", placeholder: "Search rows (find rare cases fast)", value: DV.search, "aria-label": "Search rows" }) as HTMLInputElement;
    search.addEventListener("input", () => {
      DV.search = search.value;
      DV.page = 0;
      const at = search.selectionStart;
      paint();
      const s = root.querySelector<HTMLInputElement>(".lab-search");
      s?.focus();
      s?.setSelectionRange(at, at);
    });
    const items = list.slice(DV.page * PAGE, DV.page * PAGE + PAGE).map((i) => {
      const r = rows[i];
      const st = status(r, review, i);
      const chips = names()
        .filter((k) => answered(r, k))
        .slice(0, 3)
        .map((k) => h("span", { class: "mini" }, keysOf(Qs()[k], (r.answers as Labels)[k]).slice(0, 2).join(", ") || "✓"));
      return h(
        "button",
        { type: "button", class: `lab-item${i === DV.cursor ? " on" : ""}`, onclick: () => go(i) },
        h("span", { class: `dot ${st}`, title: { done: "All questions labeled", part: "Some questions labeled", none: "Unlabeled", review: "Needs review" }[st] }),
        h("span", { class: "num" }, String(i + 1)),
        h("span", { class: "txt" }, preview(r.state)),
        h("span", { class: "chips" }, chips),
      );
    });
    const listEl = h(
      "div",
      { class: "lab-list" },
      search,
      h(
        "div",
        { class: "fchips" },
        chip(`All ${rows.length}`, f.kind === "all", () => setFilter({ kind: "all" })),
        chip(`Unlabeled ${unl}`, f.kind === "unlabeled", () => setFilter({ kind: "unlabeled" })),
        chip(`Needs review ${review.size}`, f.kind === "review", () => setFilter({ kind: "review" })),
        f.kind === "rows" && chip(`${f.label} ×`, true, () => setFilter({ kind: "all" })),
        f.kind === "value" && chip(`${f.q} = ${optName(f.q, f.v)} ×`, true, () => setFilter({ kind: "all" })),
      ),
      h("div", { class: "lab-items" }, items.length ? items : h("div", { class: "empty" }, rows.length ? "No rows match." : "No rows yet. Use + Add examples.")),
      h(
        "div",
        { class: "lab-foot" },
        h("span", { class: "muted" }, `${list.length} shown`),
        pages > 1 && h("span", { class: "pager" }, h("button", { type: "button", class: "linkish", disabled: DV.page === 0, onclick: () => (DV.page--, paint()) }, "‹ prev"), ` ${DV.page + 1}/${pages} `, h("button", { type: "button", class: "linkish", disabled: DV.page >= pages - 1, onclick: () => (DV.page++, paint()) }, "next ›")),
        h("button", { type: "button", class: "linkish", onclick: () => { R().push({ state: "", answers: {} }); ctx.changed(); DV.editingState = true; go(R().length - 1, true); } }, "+ Blank row"),
      ),
    );
    return h("div", { class: "lab" }, listEl, rows[DV.cursor] ? card(DV.cursor, list, review.get(DV.cursor)) : h("div", { class: "lab-card empty" }, "Pick a row on the left, or add examples."));
  }

  function optName(q: string, v: string) {
    const qq = Qs()[q];
    const o = qq && options(qq).find((x) => x[0] === v);
    return o ? o[1] : v;
  }
  function setFilter(f: Filter) {
    DV.filter = f;
    DV.page = 0;
    paint();
  }
  function preview(s: unknown) {
    const t = typeof s === "string" ? s : isObj(s) ? Object.values(s).filter((x) => typeof x === "string").join(" · ") || JSON.stringify(s) : JSON.stringify(s);
    return t.length > 110 ? `${t.slice(0, 109)}…` : t || "(empty)";
  }
  function go(i: number, keepEditing = false) {
    DV.cursor = i;
    DV.sel = undefined;
    DV.active = 0;
    if (!keepEditing) DV.editingState = false;
    paint();
    const c = root.querySelector<HTMLElement>(".lab-card");
    c?.focus({ preventScroll: true });
    // On a phone the list sits under the card: bring the card back into view.
    const top = c?.getBoundingClientRect().top ?? 0;
    if (c && (top < 0 || top > innerHeight * 0.6)) c.scrollIntoView({ block: "start", behavior: "smooth" });
  }

  // ------------------------------------------------------------------ suggestions
  function maybeSuggest() {
    const r = R()[DV.cursor];
    if (!r || !DV.prefill || !ctx.canSuggest() || r.state === "" || DV.editingState) return;
    const k = skey(r.state);
    if (SUGG.has(k)) return;
    SUGG.set(k, "pending");
    ctx
      .suggest(r.state)
      .then((res) => SUGG.set(k, fromResponse(res, Qs())))
      .catch(() => SUGG.set(k, "error"))
      .finally(() => {
        if (DV.view === "label" && skey(R()[DV.cursor]?.state) === k && root.isConnected) paint();
      });
  }
  function suggestionFor(r: Example) {
    const s = SUGG.get(skey(r.state));
    return typeof s === "object" ? s : undefined;
  }

  // ------------------------------------------------------------------ the card
  function setAnswer(r: Example, name: string, v: unknown) {
    const a = (r.answers ?? {}) as Labels;
    if (v === undefined) delete a[name];
    else a[name] = v;
    r.answers = a as never;
    ctx.changed();
  }

  function card(i: number, list: number[], issues: string[] | undefined): HTMLElement {
    const r = R()[i];
    const qs = Object.entries(Qs());
    DV.active = Math.min(DV.active, Math.max(0, qs.length - 1));
    const sugg = suggestionFor(r);
    const pending = SUGG.get(skey(r.state)) === "pending";
    const pos = list.indexOf(i);
    const prev = pos > 0 ? list[pos - 1] : undefined;
    const next = pos >= 0 && pos < list.length - 1 ? list[pos + 1] : undefined;
    const spansQ = qs.findIndex(([, q], k) => q.type === "spans" && k === DV.active) >= 0 ? DV.active : qs.findIndex(([, q]) => q.type === "spans");

    const acceptAndNext = () => {
      // An empty span guess is not accepted silently: "nothing to extract" must be a deliberate choice.
      if (sugg) for (const [name] of qs) if (!answered(r, name) && hasGuess(sugg.labels[name])) setAnswer(r, name, structuredClone(sugg.labels[name]));
      const after = filtered(lintIndex());
      const nx = after.find((x) => x > i) ?? after[0];
      if (nx !== undefined && nx !== i) go(nx);
      else paint();
    };

    const el = h("div", { class: "lab-card", tabindex: 0, "aria-label": `Row ${i + 1}` });
    el.addEventListener("keydown", (e) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, .je") || e.metaKey || e.ctrlKey || e.altKey) return;
      const [name, q] = qs[DV.active] ?? [];
      if (e.key === "ArrowRight" && next !== undefined) (e.preventDefault(), go(next));
      else if (e.key === "ArrowLeft" && prev !== undefined) (e.preventDefault(), go(prev));
      else if (e.key === "ArrowDown" || (e.key === "Tab" && !e.shiftKey && DV.active < qs.length - 1)) (e.preventDefault(), (DV.active = Math.min(qs.length - 1, DV.active + 1)), paint(), refocus());
      else if (e.key === "ArrowUp" || (e.key === "Tab" && e.shiftKey && DV.active > 0)) (e.preventDefault(), (DV.active = Math.max(0, DV.active - 1)), paint(), refocus());
      else if (e.key === "Enter") (e.preventDefault(), acceptAndNext());
      else if (e.key === "Escape" && DV.sel) (e.preventDefault(), (DV.sel = undefined), paint(), refocus());
      else if ((e.key === "Backspace" || e.key === "Delete") && name) (e.preventDefault(), setAnswer(r, name, undefined), paint(), refocus());
      else if (/^[1-9]$/.test(e.key) && q) {
        e.preventDefault();
        const o = options(q)[Number(e.key) - 1];
        if (!o) return;
        if (q.type === "spans") addSpan(r, name!, o[0]);
        else pick(r, name!, q, o[0]);
        refocus();
      }
    });
    const refocus = () => root.querySelector<HTMLElement>(".lab-card")?.focus({ preventScroll: true });

    const head = h(
      "div",
      { class: "card-head" },
      h("b", {}, `Row ${i + 1}`),
      h("span", { class: "muted" }, pos >= 0 ? `${pos + 1} of ${list.length}` : ""),
      h("span", { class: "je-sp" }),
      ctx.canSuggest()
        ? h("label", { class: "muted toggle" }, h("input", { type: "checkbox", checked: DV.prefill, onchange: (e: Event) => ((DV.prefill = (e.target as HTMLInputElement).checked), paint()) }), " Pre-fill with model guesses")
        : h("span", { class: "muted" }, "Load a model to get guesses"),
      h("button", { type: "button", class: "je-tool", disabled: prev === undefined, title: "Previous (←)", onclick: () => prev !== undefined && go(prev) }, "←"),
      h("button", { type: "button", class: "je-tool", disabled: next === undefined, title: "Next (→)", onclick: () => next !== undefined && go(next) }, "→"),
      h("button", { type: "button", class: "je-tool danger", title: "Delete this row", onclick: () => { if (!confirm("Delete this row?")) return; R().splice(i, 1); ctx.changed(); DV.cursor = Math.min(i, R().length - 1); paint(); } }, "Delete"),
    );

    const stateEl = DV.editingState
      ? h(
          "div",
          { class: "state-edit" },
          jsonEditor({ id: "row-state", kind: "state", text: typeof r.state === "string" ? r.state : JSON.stringify(r.state, null, 2), label: "State", minHeight: "120px", maxHeight: "260px", onChange: (t) => {
            const v = /^\s*[[{]/.test(t) ? (() => { try { return JSON.parse(t); } catch { return undefined; } })() : t;
            if (v !== undefined) (r.state = v), ctx.changed();
          } }).el,
          h("button", { type: "button", class: "btn sm", onclick: () => ((DV.editingState = false), SUGG.delete(skey(r.state)), paint()) }, "Done"),
        )
      : stateView(r, spansQ >= 0 ? qs[spansQ] : undefined);

    const qEls = qs.map(([name, q], k) => question(r, name, q, k, sugg));
    const hint = h(
      "div",
      { class: "keys" },
      h("span", {}, h("kbd", {}, "1"), "–", h("kbd", {}, "9"), " pick"),
      h("span", {}, h("kbd", {}, "↑"), h("kbd", {}, "↓"), " question"),
      h("span", {}, h("kbd", {}, "←"), h("kbd", {}, "→"), " row"),
      h("span", {}, h("kbd", {}, "⌫"), " clear"),
      h("span", {}, h("kbd", {}, "Enter"), sugg ? " accept guesses & next" : " next"),
    );
    el.append(
      ...nodes(
        head,
        issues?.length && h("div", { class: "card-issues" }, issues.slice(0, 4).map((m) => h("div", {}, "! ", m))),
        stateEl,
        pending && h("div", { class: "muted guessing" }, "Getting the model's guesses…"),
        h("div", { class: "qs" }, qEls),
        h("div", { class: "card-foot" }, hint, h("button", { type: "button", class: "btn sm", onclick: acceptAndNext }, sugg && qs.some(([n]) => !answered(r, n) && hasGuess(sugg.labels[n])) ? "Accept guesses & next" : "Next row")),
      ),
    );
    return el;
  }

  function pick(r: Example, name: string, q: Q, key: string) {
    const cur = keysOf(q, (r.answers as Labels)?.[name])[0];
    setAnswer(r, name, cur === key ? undefined : valueFor(q, key));
    if (cur !== key) DV.active = Math.min(DV.active + 1, names().length - 1);
    paint();
  }

  function addSpan(r: Example, name: string, label: string) {
    const s = DV.sel;
    if (!s) return;
    const span: Record<string, unknown> = { label, start: s.start, end: s.end };
    if (s.path) span.path = s.path;
    const cur = (r.answers as Labels)?.[name];
    setAnswer(r, name, [...(Array.isArray(cur) ? cur : []), span]);
    DV.sel = undefined;
    paint();
  }

  function question(r: Example, name: string, q: Q, k: number, sugg: ReturnType<typeof suggestionFor>): HTMLElement {
    const v = (r.answers as Labels)?.[name];
    const cur = keysOf(q, v);
    const guess = sugg && !answered(r, name) ? keysOf(q, sugg.labels[name]) : [];
    const active = k === DV.active;
    const opts = options(q);
    let body: Child;
    if (q.type === "spans") {
      const spans = Array.isArray(v) ? (v as Record<string, unknown>[]) : [];
      const fields = textFields(r.state);
      const guessSpans = sugg && !answered(r, name) && Array.isArray(sugg.labels[name]) ? (sugg.labels[name] as Record<string, unknown>[]) : [];
      body = h(
        "div",
        {},
        h(
          "div",
          { class: "opts-row" },
          opts.map(([key, , d], j) =>
            optLink(h("button", { type: "button", class: "opt", style: { "--c": HL[j % HL.length] }, title: d || key, disabled: !DV.sel, onclick: () => addSpan(r, name, key) }, j < 9 && h("kbd", {}, String(j + 1)), h("span", { class: "sw" }), key), name, key),
          ),
        ),
        h(
          "div",
          { class: "muted small span-help" },
          DV.sel ? `Selected “${DV.sel.text}”: pick a label.` : "Select text in the state above, then pick a label (or press its number).",
          !spans.length && h("button", { type: "button", class: `linkish${Array.isArray(v) ? " on" : ""}`, onclick: () => (setAnswer(r, name, Array.isArray(v) ? undefined : []), paint()) }, Array.isArray(v) ? "✓ Marked: nothing to extract (undo)" : "None in this text"),
        ),
        spans.length
          ? h(
              "div",
              { class: "span-list" },
              spans.map((s, j) => {
                const loc = resolveSpan(s, fields);
                const txt = loc ? fields.find((f) => f.path === loc.path)!.text.slice(loc.start, loc.end) : String(s.text ?? "?");
                return h("span", { class: "span-chip", style: { "--c": HL[Math.max(0, opts.findIndex((o) => o[0] === s.label)) % HL.length] } }, optLink(h("b", {}, String(s.label)), name, String(s.label)), ` ${txt}`, h("button", { type: "button", "aria-label": "Remove span", onclick: () => (setAnswer(r, name, spans.length > 1 ? spans.filter((_, x) => x !== j) : undefined), paint()) }, "×"));
              }),
            )
          : null,
        guessSpans.length
          ? h("div", { class: "span-list guess" }, h("span", { class: "muted small" }, "Model guess:"), guessSpans.map((s) => {
              const loc = resolveSpan(s, fields);
              return h("span", { class: "span-chip sugg" }, h("b", {}, String(s.label)), ` ${loc ? fields.find((f) => f.path === loc.path)!.text.slice(loc.start, loc.end) : ""}`);
            }))
          : null,
      );
    } else {
      body = h(
        "div",
        { class: `opts-row${q.type === "score" ? " score" : ""}` },
        opts.map(([key, label, d], j) => {
          const on = cur.includes(key);
          const g = !on && guess.includes(key);
          return optLink(
            h(
              "button",
              { type: "button", class: `opt${on ? " on" : ""}${g ? " sugg" : ""}`, title: d || label, "aria-pressed": on, onclick: () => ((DV.active = k), pick(r, name, q, key)) },
              j < 9 && h("kbd", {}, String(j + 1)),
              label,
              q.type === "score" && d ? h("small", {}, d) : null,
              g && sugg?.conf[name] ? h("em", {}, `guess ${sugg.conf[name]}`) : null,
            ),
            name,
            key,
          );
        }),
        q.type === "choice" ? newOption(r, name, q) : null,
        cur.some((c) => !opts.find((o) => o[0] === c)) ? optLink(h("span", { class: "opt on bad", title: "This label is not one of the options", tabindex: 0 }, `${cur[0]} (not an option)`), name, cur[0]) : null,
      );
    }
    return h(
      "section",
      { class: `lq${active ? " active" : ""}${cur.length ? " done" : ""}`, onclick: () => { if (DV.active !== k) { DV.active = k; paint(); root.querySelector<HTMLElement>(".lab-card")?.focus({ preventScroll: true }); } } },
      h("header", {}, qLink(h("b", { tabindex: 0 }, name), name), h("span", { class: "chip" }, describe(q)), h("span", { class: "ins" }, q.instructions || h("i", {}, "no instructions yet")), cur.length ? h("button", { type: "button", class: "linkish", onclick: (e: Event) => (e.stopPropagation(), setAnswer(r, name, undefined), paint()) }, "clear") : h("span", { class: "muted small" }, "not labeled")),
      body,
    );
  }

  function newOption(r: Example, name: string, q: Q): HTMLElement {
    const inp = h("input", { class: "new-opt", placeholder: "+ new option", "aria-label": `New option for ${name}`, size: 12 }) as HTMLInputElement;
    inp.addEventListener("keydown", (e) => {
      e.stopPropagation();
      if (e.key !== "Enter") return;
      const k = inp.value.trim();
      if (!k) return;
      const crit = { ...(q.criteria as Record<string, string>) };
      if (!(k in crit)) crit[k] = "";
      ctx.setQuestions({ ...Qs(), [name]: { ...q, criteria: crit } as Q });
      setAnswer(r, name, k);
      paint();
    });
    return inp;
  }

  // ------------------------------------------------------------------ state + span selection
  function stateView(r: Example, spansQ: [string, Q] | undefined): HTMLElement {
    const fields = textFields(r.state);
    const opts = spansQ ? options(spansQ[1]) : [];
    const color = (l: string) => HL[Math.max(0, opts.findIndex((o) => o[0] === l)) % HL.length];
    const spans = spansQ ? (((r.answers as Labels)?.[spansQ[0]] as Record<string, unknown>[] | undefined) ?? []) : [];
    const block = (f: { path: string; text: string }) => {
      const marks = spans
        .map((s, j) => ({ j, s, loc: resolveSpan(s, fields) }))
        .filter((m) => m.loc && m.loc.path === f.path)
        .map((m) => ({ start: m.loc!.start, end: m.loc!.end, label: String(m.s.label), j: m.j, pending: false }));
      if (DV.sel && DV.sel.path === f.path) marks.push({ start: DV.sel.start, end: DV.sel.end, label: "?", j: -1, pending: true });
      marks.sort((a, b) => a.start - b.start);
      const el = h("div", { class: "lab-text", "data-path": f.path });
      let at = 0;
      for (const m of marks) {
        if (m.start < at || m.end > f.text.length) continue;
        el.append(f.text.slice(at, m.start));
        const mk = h("mark", { class: m.pending ? "pending" : "", style: m.pending ? undefined : { background: color(m.label) }, "data-label": m.pending ? "pick a label" : m.label, title: m.pending ? "" : "Click to remove" }, f.text.slice(m.start, m.end));
        if (!m.pending && spansQ)
          mk.addEventListener("click", () => {
            const rest = spans.filter((_, x) => x !== m.j);
            setAnswer(r, spansQ[0], rest.length ? rest : undefined);
            paint();
          });
        el.append(mk);
        at = m.end;
      }
      el.append(f.text.slice(at) || (f.text ? "" : "​"));
      if (spansQ) {
        const capture = () => {
          const s = getSelection();
          if (!s || s.isCollapsed || !el.contains(s.anchorNode) || !el.contains(s.focusNode)) return;
          const range = s.getRangeAt(0);
          let a = offsetIn(el, range.startContainer, range.startOffset);
          let b = offsetIn(el, range.endContainer, range.endOffset);
          while (a < b && /\s/.test(f.text[a])) a++;
          while (b > a && /\s/.test(f.text[b - 1])) b--;
          // Snap to whole words, so a sloppy drag still labels "bookshelf", not "ookshelf w".
          const w = /[\p{L}\p{N}_]/u;
          while (a > 0 && w.test(f.text[a]) && w.test(f.text[a - 1])) a--;
          while (b < f.text.length && w.test(f.text[b - 1]) && w.test(f.text[b])) b++;
          if (a >= b) return;
          DV.sel = { path: f.path, start: a, end: b, text: f.text.slice(a, b) };
          DV.active = names().indexOf(spansQ[0]);
          s.removeAllRanges();
          paint();
          root.querySelector<HTMLElement>(".lab-card")?.focus({ preventScroll: true });
        };
        el.addEventListener("mouseup", capture);
        el.addEventListener("labsel", capture);
      }
      return el;
    };
    const isText = typeof r.state === "string";
    return h(
      "div",
      { class: `lab-state${spansQ ? " selectable" : ""}` },
      h("div", { class: "st-head" }, h("small", {}, "State (input)"), h("button", { type: "button", class: "linkish", onclick: () => ((DV.editingState = true), paint()) }, "Edit")),
      isText
        ? block(fields[0])
        : fields.length
          ? fields.map((f) => h("div", { class: "field-row" }, h("span", { class: "fname" }, f.path), block(f)))
          : jsonBlock(JSON.stringify(r.state, null, 2)),
    );
  }

  // ------------------------------------------------------------------ table view
  function tableView(review: Map<number, string[]>, mm: Mismatch[]): HTMLElement {
    const bad = new Map<string, string>();
    for (const m of mm) for (const [i, q] of m.cells) bad.set(`${i}\u0000${q}`, m.title.replace(/`/g, ""));
    const list = filtered(review);
    const rows = R();
    const qs = Object.entries(Qs());
    const pages = Math.max(1, Math.ceil(list.length / PAGE));
    DV.page = Math.min(DV.page, pages - 1);
    const cell = (n: string, q: Q, v: unknown) => {
      if (v === undefined || v === null) return h("span", { class: "muted" }, "—");
      const ks = keysOf(q, v);
      if (q.type === "noul") return h("span", { class: `val ${ks[0] === "true" ? "yes" : "no"}` }, ks[0] === "true" ? "yes" : "no");
      if (q.type === "spans") return h("span", { class: "val" }, ks.length ? ks.join(", ") : "none");
      const known = options(q).some((o) => o[0] === ks[0]);
      const el = h("span", { class: `val${known ? "" : " bad"}` }, ks[0] ?? JSON.stringify(v));
      return q.type === "choice" && ks[0] !== undefined ? optLink(el, n, ks[0]) : el;
    };
    return h(
      "div",
      { class: "pane tbl-pane" },
      h("div", { class: "row", style: { marginTop: 0 } }, h("span", { class: "muted" }, `${list.length} rows${DV.filter.kind !== "all" || DV.search ? " (filtered)" : ""}. Click a row to label it.`), pages > 1 && h("span", { class: "pager" }, h("button", { type: "button", class: "linkish", disabled: DV.page === 0, onclick: () => (DV.page--, paint()) }, "‹ prev"), ` ${DV.page + 1}/${pages} `, h("button", { type: "button", class: "linkish", disabled: DV.page >= pages - 1, onclick: () => (DV.page++, paint()) }, "next ›"))),
      h(
        "div",
        { class: "tbl-wrap" },
        h(
          "table",
          { class: "data lab-table" },
          h("tr", {}, h("th", {}, "#"), h("th", {}, "state ", h("small", {}, "input")), qs.map(([n, q]) => h("th", {}, qLink(h("button", { type: "button", class: "th-btn", "aria-label": `Edit question ${n}`, onclick: () => questionDialog(n) }, n), n, "Click to edit it."), h("small", {}, describe(q))))),
          list.slice(DV.page * PAGE, DV.page * PAGE + PAGE).map((i) =>
            h(
              "tr",
              { class: review.has(i) ? "rv" : "", onclick: () => { DV.view = "label"; go(i); } },
              h("td", { class: "muted" }, String(i + 1)),
              h("td", { class: "state" }, preview(rows[i].state)),
              qs.map(([n, q]) => { const why = bad.get(`${i}\u0000${n}`); return h("td", { class: why ? "cell-bad" : "", title: why }, cell(n, q, (rows[i].answers as Labels)?.[n])); }),
            ),
          ),
        ),
      ),
    );
  }

  // ------------------------------------------------------------------ dialogs
  function modal(title: string, body: Child, actions: (close: () => void) => Child): void {
    const dlg = h("dialog", { class: "dlg" }) as HTMLDialogElement;
    const close = () => (dlg.close(), dlg.remove());
    dlg.append(...nodes(h("header", {}, h("h3", {}, title), h("button", { type: "button", class: "linkish", "aria-label": "Close", onclick: close }, "×")), h("div", { class: "dlg-body" }, body), h("footer", {}, actions(close))));
    dlg.addEventListener("cancel", (e) => (e.preventDefault(), close()));
    document.body.append(dlg);
    dlg.showModal();
  }

  function questionDialog(name?: string) {
    const qs = Qs();
    const isNew = name === undefined;
    let qName = name ?? uniqueName("new_question", qs);
    let draft = JSON.stringify(isNew ? { type: "choice", instructions: "", criteria: { option_a: "", option_b: "" } } : qs[name!], null, 2);
    const nameIn = h("input", { class: "dlg-input", value: qName, "aria-label": "Question name", spellcheck: "false" }) as HTMLInputElement;
    const err = h("div", { class: "error" });
    const ed = jsonEditor({
      id: "question-dialog",
      roles: "question",
      roleCtx: () => {
        let v: unknown;
        try { v = JSON.parse(draft); } catch { v = undefined; }
        return { qname: nameIn.value.trim() || qName, questions: { [nameIn.value.trim() || qName]: v } };
      },
      kind: "json",
      text: draft,
      label: "Definition",
      defaultMode: "object",
      minHeight: "200px",
      maxHeight: "50vh",
      onChange: (t) => (draft = t),
      lint: (v) => lintQuestions({ q: v }).map((d) => ({ ...d, path: d.path.replace(/^\/q/, "") })),
      suggestValue: (p) => (p === "/type" ? ["noul", "choice", "score", "spans"] : undefined),
      suggestKey: (p) => (p === "" ? ["type", "instructions", "criteria", "threshold"] : undefined),
    });
    modal(
      isNew ? "New question" : `Edit question “${name}”`,
      [
        h("label", { class: "field" }, "Name (the key used in every row's answers)"),
        nameIn,
        h("p", { class: "muted small" }, "noul = yes/no, choice = pick one option, score = ordered levels (lowest first), spans = pieces of the text. Descriptions are what the model reads."),
        ed.el,
        err,
      ],
      (close) => [
        !isNew &&
          h("button", { type: "button", class: "btn ghost danger", onclick: () => {
            if (!confirm(`Delete question “${name}” and its labels in every row?`)) return;
            const next = { ...Qs() };
            delete next[name!];
            for (const r of R()) delete (r.answers as Labels)?.[name!];
            ctx.setQuestions(next);
            close();
            paint();
          } }, "Delete question"),
        h("span", { class: "je-sp" }),
        h("button", { type: "button", class: "btn ghost", onclick: close }, "Cancel"),
        h("button", { type: "button", class: "btn", onclick: () => {
          qName = nameIn.value.trim();
          const res = ed.result();
          if (!qName) return void (err.textContent = "Give the question a name.");
          if (qName !== name && qName in Qs()) return void (err.textContent = `A question named “${qName}” already exists.`);
          if (res.errors) return void (err.textContent = "Fix the errors above first.");
          // An option or span label renamed in the definition: offer to carry every row's labels along.
          const ren = isNew ? undefined : optionRename(Qs()[name!], res.value as Q);
          const hits = ren ? R().filter((r) => usesOption((r.answers as Labels)?.[name!], ren[0])) : [];
          const carry = ren && hits.length > 0 && confirm(`Rename “${ren[0]}” to “${ren[1]}” in ${plural(hits.length, "row")} too?`);
          if (carry) UNDO = { questions: structuredClone(Qs()), rows: structuredClone(R()), msg: `Renamed “${ren[0]}” to “${ren[1]}” in ${plural(hits.length, "row")}` };
          if (carry) for (const r of hits) (r.answers as Labels)[name!] = renameOption((r.answers as Labels)[name!], ren[0], ren[1]);
          const next: Questions = {};
          for (const [k, v] of Object.entries(Qs())) next[k === name ? qName : k] = k === name ? (res.value as Q) : v;
          if (isNew) next[qName] = res.value as Q;
          // Renaming keeps every row's label attached.
          if (!isNew && qName !== name) for (const r of R()) { const a = r.answers as Labels; if (a && name! in a) { a[qName] = a[name!]; delete a[name!]; } }
          ctx.setQuestions(next);
          ctx.changed();
          close();
          paint();
        } }, isNew ? "Add question" : "Save"),
      ],
    );
  }

  function uniqueName(base: string, taken: object) {
    let k = base;
    for (let n = 2; k in taken; n++) k = `${base}_${n}`;
    return k;
  }

  function addExamplesDialog() {
    const ta = h("textarea", { class: "code", rows: 12, placeholder: "One example per line, e.g.\nWhere is my parcel? Tracking hasn't moved.\nI was charged twice this month.\n{\"subject\": \"Login broken\", \"body\": \"Reset link expired\"}" }) as HTMLTextAreaElement;
    const info = h("div", { class: "muted small" }, "Plain text lines become text states; JSON objects become structured states. Lines with {\"state\", \"answers\"} keep their labels.");
    const replace = h("input", { type: "checkbox" }) as HTMLInputElement;
    const count = h("span", { class: "muted" }, "0 examples");
    ta.addEventListener("input", () => (count.textContent = plural(parseExamples(ta.value).length, "example")));
    modal("Add examples", [ta, info, h("label", { class: "muted check" }, replace, " Replace the current rows instead of adding")], (close) => [
      count,
      h("span", { class: "je-sp" }),
      h("button", { type: "button", class: "btn ghost", onclick: close }, "Cancel"),
      h("button", { type: "button", class: "btn", onclick: () => {
        const ex = parseExamples(ta.value);
        if (!ex.length) return;
        const start = replace.checked ? 0 : R().length;
        ctx.setRows(replace.checked ? ex : [...R(), ...ex]);
        close();
        DV.view = "label";
        DV.filter = { kind: "all" };
        go(start);
      } }, "Add"),
    ]);
    ta.focus();
  }

  function importDialog() {
    const ta = h("textarea", { class: "code", rows: 12, placeholder: '{"state": "Where is my parcel?", "answers": {"team": "shipping"}}' }) as HTMLTextAreaElement;
    const infer = h("input", { type: "checkbox", checked: true }) as HTMLInputElement;
    const replace = h("input", { type: "checkbox", checked: true }) as HTMLInputElement;
    const out = h("div", { class: "import-preview" });
    const update = () => {
      const p = parseJsonl(ta.value);
      if (!ta.value.trim()) return void out.replaceChildren();
      const qs = inferQuestions(p.rows, Qs());
      out.replaceChildren(
        ...nodes(
          h("div", {}, `${plural(p.rows.length - p.errors.length, "row")} read`, p.errors.length ? h("span", { class: "bad" }, ` · ${plural(p.errors.length, "line")} with errors (skipped)`) : null),
          infer.checked && h("div", {}, "Questions found in the labels: ", Object.entries(qs).map(([n, q], k) => [k ? ", " : "", h("b", {}, n), ` (${describe(q)})`])),
        ),
      );
    };
    ta.addEventListener("input", update);
    infer.addEventListener("change", update);
    modal(
      "Import labeled rows",
      [
        h("p", { class: "muted small" }, 'Paste JSON Lines: one {"state": …, "answers": {…}} per line. Hunch can work out the questions from the labels: true/false becomes yes/no, text values become choice options, whole numbers become score levels, and span lists become span labels. You only add the descriptions.'),
        ta,
        h("label", { class: "muted check" }, infer, " Infer the questions from the labels (keeps descriptions you already wrote)"),
        h("label", { class: "muted check" }, replace, " Replace the current rows"),
        out,
      ],
      (close) => [
        h("span", { class: "je-sp" }),
        h("button", { type: "button", class: "btn ghost", onclick: close }, "Cancel"),
        h("button", { type: "button", class: "btn", onclick: () => {
          const p = parseJsonl(ta.value);
          const rows = p.rows.filter((r) => isObj(r) && "state" in r) as Example[];
          if (!rows.length) return;
          const all = replace.checked ? rows : [...R(), ...rows];
          if (infer.checked) ctx.setQuestions({ ...(replace.checked ? {} : Qs()), ...inferQuestions(all, Qs()) });
          ctx.setRows(all);
          close();
          resetDataView();
          paint();
        } }, "Import"),
      ],
    );
    ta.focus();
  }

  function exportDialog() {
    const save = (name: string, text: string, type: string) => {
      const a = h("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name }) as HTMLAnchorElement;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    };
    const task = { name: ctx.taskName, questions: Qs() };
    const jsonl = R().map((r) => JSON.stringify(r)).join("\n") + "\n";
    modal(
      "Export training data",
      [
        h("p", {}, "Two files, the same shape as the sample datasets. Train with them from the CLI or the SDK:"),
        jsonBlock(`hunch train hunch-nano --task task.json --data data.jsonl -o ${ctx.taskName}.hunch`, "pre"),
        h("p", { class: "muted small" }, `${plural(R().length, "row")}, ${plural(names().length, "question")}.`),
      ],
      (close) => [
        h("span", { class: "je-sp" }),
        h("button", { type: "button", class: "btn ghost", onclick: () => save("task.json", JSON.stringify(task, null, 2) + "\n", "application/json") }, "Download task.json"),
        h("button", { type: "button", class: "btn", onclick: () => (save("data.jsonl", jsonl, "application/x-ndjson"), close()) }, "Download data.jsonl"),
      ],
    );
  }

  paint();
  return root;
}

// ---------------------------------------------------------------------------------------------
// option / span label renames
// ---------------------------------------------------------------------------------------------
/**
 * [old, new] when exactly one option (or span label) of a choice/spans question was renamed:
 * one key gone and one new key in the same position. Anything else (type change, several edits,
 * score levels added or removed) is not a rename.
 */
function optionRename(a: Q | undefined, b: Q): [string, string] | undefined {
  if (!a || !isObj(b) || a.type !== b.type || (a.type !== "choice" && a.type !== "spans")) return undefined;
  if (!isObj(a.criteria) || !isObj(b.criteria)) return undefined;
  const ak = Object.keys(a.criteria);
  const bk = Object.keys(b.criteria);
  const gone = ak.filter((k) => !bk.includes(k));
  const added = bk.filter((k) => !ak.includes(k));
  if (gone.length !== 1 || added.length !== 1 || ak.indexOf(gone[0]) !== bk.indexOf(added[0])) return undefined;
  return [gone[0], added[0]];
}

/** Whether a stored answer uses `opt`: a choice value, a soft label's key, or a span's label. */
function usesOption(v: unknown, opt: string): boolean {
  if (v === opt) return true;
  if (isObj(v) && isObj(v.probabilities)) return opt in v.probabilities;
  return Array.isArray(v) && v.some((s) => isObj(s) && s.label === opt);
}

function renameOption(v: unknown, from: string, to: string): unknown {
  if (v === from) return to;
  if (isObj(v) && isObj(v.probabilities)) return { ...v, probabilities: Object.fromEntries(Object.entries(v.probabilities).map(([k, p]) => [k === from ? to : k, p])) };
  if (Array.isArray(v)) return v.map((s) => (isObj(s) && s.label === from ? { ...s, label: to } : s));
  return v;
}

function offsetIn(root: HTMLElement, node: Node, off: number): number {
  if (node.nodeType === Node.TEXT_NODE) return textBefore(root, node) + off;
  // An element boundary: the text before its off-th child (or after all of it).
  const child = node.childNodes[off];
  if (child) return textBefore(root, child);
  return (node === root ? 0 : textBefore(root, node)) + (node.textContent ?? "").length;
}

function textBefore(root: HTMLElement, node: Node): number {
  const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let n = 0;
  for (let t = w.nextNode(); t; t = w.nextNode()) {
    if (t === node || node.contains(t)) return n;
    n += (t.textContent ?? "").length;
  }
  return n;
}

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
