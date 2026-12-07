// ---------------------------------------------------------------------------------------------
// Anatomy of a row: one real row and the question it answers, drawn as an annotated diagram.
// Every part is colored by role (hunch keyword / your name / your content) and the names that
// must match across the two documents are joined by connectors (side by side) or numbered
// badges (stacked, e.g. on a phone).
// ---------------------------------------------------------------------------------------------
import { h, type Child } from "./dom";
import { isObj, ptr } from "./json";
import { type Role, type RoleDoc, type RoleInfo, hideRoleTip, highlightLink, keyRole, roleLegend, showRoleTip, valueRole } from "./roles";

type Qs = Record<string, unknown>;
type QDef = Record<string, unknown>;

interface Tok {
  t: string;
  cls?: string;
  info?: RoleInfo;
  name?: string;
  badge?: number;
}
interface Call {
  role: Role | "bad";
  head: string;
  text: string;
}
interface Line {
  depth: number;
  toks: Tok[];
  calls?: Call[];
  dim?: boolean;
}

const SAMPLE_Q: QDef = { type: "choice", instructions: "Which team should handle this ticket?", criteria: { payments: "Billing, refunds, charges", shipping: "Delivery and tracking", account: "Login and settings" } };

const clip = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
const str = (v: unknown, n = 30) => (typeof v === "string" ? JSON.stringify(clip(v, n)) : clip(JSON.stringify(v) ?? "null", n));
const p = (t: string): Tok => ({ t, cls: "an-p" });
const called = (role: Call["role"], head: string, text: string): Call => ({ role, head, text });

/** The question the diagram explains: preferably a choice the row answers, then any answered one. */
function pickQuestion(qs: Qs, answers: Record<string, unknown>): string | undefined {
  const names = Object.keys(qs);
  const type = (n: string) => (isObj(qs[n]) ? qs[n].type : undefined);
  const has = (n: string) => answers[n] !== undefined && answers[n] !== null;
  return (
    names.find((n) => type(n) === "choice" && typeof answers[n] === "string") ??
    names.find((n) => type(n) === "spans" && Array.isArray(answers[n]) && answers[n].length > 0) ??
    names.find(has) ??
    names.find((n) => type(n) === "choice") ??
    names[0]
  );
}

/** A plausible answer for a question the row hasn't labeled yet (shown as a ghost line). */
function exampleAnswer(q: QDef): unknown {
  const c = q.criteria;
  if (q.type === "noul") return true;
  if (q.type === "score") return Array.isArray(c) && c.length > 1 ? 1 : 0;
  const first = isObj(c) ? Object.keys(c)[0] : undefined;
  if (q.type === "spans") return [{ label: first ?? "label", start: 0, end: 4 }];
  return first ?? "option";
}

/** The question picked last, kept across re-renders while it still exists. */
let picked: string | undefined;

/**
 * The anatomy view. `questions` and `row` are the user's own; when either is missing a small
 * sample stands in so there is always something to look at.
 */
export function anatomy(questions: Qs, row: unknown, index = 0): HTMLElement {
  const notes: string[] = [];
  let qs = questions;
  if (!Object.keys(qs).length) {
    qs = { team: SAMPLE_Q };
    notes.push("You have no questions yet, so this uses a sample question.");
  }
  let r = isObj(row) ? row : undefined;
  if (!r) {
    const q0 = Object.keys(qs)[0];
    r = { state: "Where is my parcel? Tracking hasn't moved in a week.", answers: { [q0]: exampleAnswer(qs[q0] as QDef) } };
    notes.push("You have no rows yet, so this uses a sample row.");
  }
  const answers = isObj(r.answers) ? r.answers : {};
  const qn = picked !== undefined && picked in qs ? picked : pickQuestion(qs, answers)!;
  const q = (isObj(qs[qn]) ? qs[qn] : {}) as QDef;
  const ghost = answers[qn] === undefined || answers[qn] === null;
  const ans: Record<string, unknown> = ghost ? { ...answers, [qn]: exampleAnswer(q) } : answers;
  const ctx = { questions: qs };
  const row0 = `/${index}`;

  const tok = (doc: RoleDoc, path: string, kind: "key" | "value", v: unknown, t: string, badge?: number): Tok => {
    const info = kind === "key" ? keyRole(doc, path, ctx) : valueRole(doc, path, v, ctx);
    return { t, info, name: typeof v === "string" ? v : undefined, cls: info ? `an-${info.role}` : "an-p", badge };
  };
  const rkey = (path: string, k: string, badge?: number) => tok("rows", path, "key", k, JSON.stringify(k), badge);
  const rval = (path: string, v: unknown, badge?: number) => tok("rows", path, "value", v, str(v), badge);
  const qkey = (path: string, k: string, badge?: number) => tok("questions", path, "key", k, JSON.stringify(k), badge);
  const qval = (path: string, v: unknown) => tok("questions", path, "value", v, str(v, 22));

  // ---------------------------------------------------------------- the row
  const rowLines: Line[] = [{ depth: 0, toks: [p("{")] }];
  const st = r.state;
  const stPath = ptr(row0, "state");
  if (isObj(st)) {
    const ks = Object.keys(st);
    rowLines.push({ depth: 1, toks: [rkey(stPath, "state"), p(": {")], calls: [called("fixed", "state", "hunch keyword: the input the model reads"), called("content", "{ … }", "anything inside state is your data")] });
    ks.slice(0, 4).forEach((k, i) =>
      rowLines.push({ depth: 2, toks: [rkey(ptr(stPath, k), k), p(": "), { ...rval(ptr(stPath, k), st[k]), t: str(st[k], 22) }, p(i < ks.length - 1 ? "," : "")], calls: i === 0 ? [called("content", k, "your own field names, any you like")] : undefined }),
    );
    if (ks.length > 4) rowLines.push({ depth: 2, toks: [p(`… ${ks.length - 4} more`)], dim: true });
    rowLines.push({ depth: 1, toks: [p("},")] });
  } else {
    rowLines.push({ depth: 1, toks: [rkey(stPath, "state"), p(": "), rval(stPath, st), p(",")], calls: [called("fixed", "state", "hunch keyword: the input the model reads"), called("content", typeof st === "string" ? "the text" : "the value", "your data, anything you like")] });
  }
  const aPath = ptr(row0, "answers");
  rowLines.push({ depth: 1, toks: [rkey(aPath, "answers"), p(": {")], calls: [called("fixed", "answers", "hunch keyword: the correct outputs, keyed by question name")] });
  const aks = Object.keys(ans);
  aks.forEach((k, i) => {
    const comma = i < aks.length - 1 ? "," : "";
    const path = ptr(aPath, k);
    const v = ans[k];
    if (k !== qn) {
      rowLines.push({ depth: 2, toks: [rkey(path, k), p(": "), rval(path, v), p(comma)], dim: true, calls: i === aks.findIndex((x) => x !== qn) ? [called("name", k, "answers to your other questions")] : undefined });
      return;
    }
    rowLines.push(...answerLines(path, v, comma));
  });
  rowLines.push({ depth: 1, toks: [p("}")] }, { depth: 0, toks: [p("}")] });

  function answerLines(path: string, v: unknown, comma: string): Line[] {
    const qCall = called("name", qn, ghost ? "not labeled in this row yet; a label would look like this" : "your question name: must match the question exactly");
    const opts = isObj(q.criteria) ? Object.keys(q.criteria) : [];
    if (q.type === "spans" && Array.isArray(v)) {
      const out: Line[] = [{ depth: 2, toks: [rkey(path, qn, 1), p(": [")], calls: [qCall, called("content", "[ … ]", "a list of spans: pieces of the text")] }];
      const s = v.find(isObj);
      if (s) {
        const sp = ptr(path, v.indexOf(s));
        out.push({ depth: 3, toks: [p("{")] });
        const fields = Object.keys(s).filter((f) => ["label", "start", "end", "text", "path"].includes(f));
        fields.forEach((f, i) => {
          const c = i < fields.length - 1 ? "," : "";
          const fp = ptr(sp, f);
          const known = typeof s[f] === "string" && opts.includes(s[f] as string);
          const calls =
            f === "label"
              ? [called("fixed", "label", "hunch keyword"), known ? called("name", String(s.label), "your span label: must match a key in criteria") : called("bad", String(s.label), "not one of this question's labels, so it is ignored")]
              : f === "start"
                ? [called("fixed", "start / end", `hunch keywords: character offsets${typeof st === "string" && typeof s.start === "number" && typeof s.end === "number" ? ` of “${clip(st.slice(s.start, s.end), 24)}”` : ""}`)]
                : f === "text" ? [called("fixed", "text", "hunch keyword: the span's exact text, instead of offsets")]
                  : f === "path" ? [called("fixed", "path", "hunch keyword: which field of the state the span is in")] : undefined;
          out.push({ depth: 4, toks: [rkey(fp, f), p(": "), rval(fp, s[f], f === "label" && known ? 2 : undefined), p(c)], calls });
        });
        out.push({ depth: 3, toks: [p(v.length > 1 ? "}," : "}")] });
        if (v.length > 1) out.push({ depth: 3, toks: [p(`… ${v.length - 1} more`)], dim: true });
      }
      out.push({ depth: 2, toks: [p(`]${comma}`)] });
      return out.map((l) => ({ ...l, dim: l.dim || undefined }));
    }
    const known = typeof v === "string" && opts.includes(v);
    const vCall =
      q.type === "choice" && typeof v === "string"
        ? known ? called("name", v, "your option: must match a key in criteria") : called("bad", v, "not one of this question's options, so it is ignored")
        : q.type === "noul" ? called("content", String(v), "the label: true or false")
          : q.type === "score" && typeof v === "number" ? called("content", String(v), `the label: a level number${Array.isArray(q.criteria) && typeof q.criteria[v] === "string" ? ` (${v} = “${clip(q.criteria[v] as string, 24)}”)` : ""}`)
            : called("content", "value", "the label");
    return [{ depth: 2, toks: [rkey(path, qn, 1), p(": "), rval(path, v, known ? 2 : undefined), p(comma)], calls: [qCall, vCall], dim: undefined }];
  }

  // ---------------------------------------------------------------- the question
  const qPath = ptr("", qn);
  const qLines: Line[] = [{ depth: 0, toks: [p("{")] }];
  qLines.push({ depth: 1, toks: [qkey(qPath, qn, 1), p(": {")], calls: [called("name", qn, "your question name: every row's answers uses this exact key")] });
  const qks = Object.keys(q).filter((k) => ["type", "instructions", "criteria", "threshold"].includes(k));
  qks.forEach((k, i) => {
    const comma = i < qks.length - 1 ? "," : "";
    const kp = ptr(qPath, k);
    if (k === "type") qLines.push({ depth: 2, toks: [qkey(kp, k), p(": "), qval(kp, q.type), p(comma)], calls: [called("fixed", "type", "hunch keyword"), called("enum", String(q.type), "a value hunch defines: noul, choice, score or spans")] });
    else if (k === "instructions") qLines.push({ depth: 2, toks: [qkey(kp, k), p(": "), qval(kp, q.instructions), p(comma)], calls: [called("fixed", "instructions", "hunch keyword"), called("content", "the text", "your words: the question the model reads")] });
    else if (k === "threshold") qLines.push({ depth: 2, toks: [qkey(kp, k), p(": "), qval(kp, q.threshold), p(comma)], calls: [called("fixed", "threshold", "hunch keyword: minimum span probability")] });
    else qLines.push(...criteriaLines(kp, comma));
  });
  qLines.push({ depth: 1, toks: [p("}")] }, { depth: 0, toks: [p("}")] });

  function criteriaLines(kp: string, comma: string): Line[] {
    const c = q.criteria;
    const what = q.type === "spans" ? "holds your span labels" : q.type === "score" ? "holds your levels, lowest first" : q.type === "noul" ? "optional: what true and false mean" : "holds your options";
    if (Array.isArray(c)) {
      const out: Line[] = [{ depth: 2, toks: [qkey(kp, "criteria"), p(": [")], calls: [called("fixed", "criteria", `hunch keyword: ${what}`)] }];
      const chosen = typeof ans[qn] === "number" ? Math.round(ans[qn] as number) : -1;
      const show = c.slice(0, 4);
      show.forEach((d, i) => out.push({ depth: 3, toks: [qval(ptr(kp, i), d), p(i < c.length - 1 ? "," : "")], calls: i === 0 || i === chosen ? [called("content", `level ${i}`, "your text: what this level means")] : undefined }));
      if (c.length > 4) out.push({ depth: 3, toks: [p(`… ${c.length - 4} more`)], dim: true });
      out.push({ depth: 2, toks: [p(`]${comma}`)] });
      return out;
    }
    if (!isObj(c)) return [{ depth: 2, toks: [qkey(kp, "criteria"), p(": "), p(str(c)), p(comma)] }];
    const keys = Object.keys(c);
    const v = ans[qn];
    const target = q.type === "spans" ? (Array.isArray(v) ? (v.find(isObj) as Record<string, unknown> | undefined)?.label : undefined) : v;
    const shown = keys.slice(0, 4);
    if (typeof target === "string" && keys.includes(target) && !shown.includes(target)) shown[shown.length - 1] = target;
    const out: Line[] = [{ depth: 2, toks: [qkey(kp, "criteria"), p(": {")], calls: [called("fixed", "criteria", `hunch keyword: ${what}`)] }];
    let described = false;
    shown.forEach((k, i) => {
      const op = ptr(kp, k);
      const hit = k === target;
      const calls: Call[] = [];
      if (hit) calls.push(called("name", k, q.type === "spans" ? "your span label: rows use this exact spelling" : "your option: rows answer with this exact spelling"));
      else if (q.type === "noul" && i === 0) calls.push(called("fixed", "true / false", "hunch keywords"));
      if ((hit || i === shown.length - 1) && !described) (calls.push(called("content", "description", "your text: helps the model tell them apart")), (described = true));
      out.push({ depth: 3, toks: [qkey(op, k, hit ? 2 : undefined), p(": "), qval(op, c[k]), p(i < shown.length - 1 || keys.length > shown.length ? "," : "")], calls: calls.length ? calls : undefined });
    });
    if (keys.length > shown.length) out.push({ depth: 3, toks: [p(`… ${keys.length - shown.length} more`)], dim: true });
    out.push({ depth: 2, toks: [p(`}${comma}`)] });
    return out;
  }

  // ---------------------------------------------------------------- render
  const info = new WeakMap<Element, Tok>();
  const renderTok = (t: Tok): Child => {
    const link = t.info?.link;
    const el = h("span", { class: `an-tok ${t.cls ?? ""}`, "data-link": link, tabindex: t.info ? 0 : undefined }, t.t);
    if (t.info) info.set(el, t);
    return t.badge ? [el, h("span", { class: "an-badge", "data-b": t.badge, "data-link": link, "aria-hidden": "true" }, String(t.badge))] : el;
  };
  const renderLines = (lines: Line[]) =>
    lines.map((l, i) =>
      h(
        "div",
        { class: `an-line${l.dim ? " dim" : ""}`, style: { "--d": String(l.depth) } },
        h("code", { class: "an-code", style: { gridRow: String(i + 1) } }, l.toks.map(renderTok)),
        h("div", { class: "an-calls", style: { gridRow: String(i + 1) } }, (l.calls ?? []).map((c) => h("span", { class: `an-call ${c.role}` }, h("b", {}, c.head), " ", c.text))),
      ),
    );
  const panel = (cls: string, title: string, sub: string, lines: Line[]) =>
    h("figure", { class: `an-panel ${cls}` }, h("figcaption", {}, h("b", {}, title), h("small", {}, sub)), h("div", { class: "an-lines" }, renderLines(lines)));

  const qTypeWord = typeof q.type === "string" ? q.type : "question";
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "an-svg");
  svg.setAttribute("aria-hidden", "true");
  const grid = h(
    "div",
    { class: "an-grid" },
    panel("an-row", `A row${row ? ` (row ${index + 1})` : ""}`, "one line of your JSONL, shown pretty", rowLines),
    h("div", { class: "an-gutter", "aria-hidden": "true" }),
    panel("an-q", `The question it answers`, `“${qn}”, a ${qTypeWord} question, from Questions`, qLines),
    svg,
  );
  const root = h(
    "div",
    { class: "anatomy" },
    roleLegend(),
    notes.length ? h("p", { class: "an-note" }, notes.join(" ")) : null,
    Object.keys(qs).length > 1
      ? h(
          "div",
          { class: "an-pick", role: "group", "aria-label": "Question to show" },
          h("small", {}, "Question:"),
          Object.keys(qs).map((n) =>
            h("button", { type: "button", class: `fchip${n === qn ? " on" : ""}`, "aria-pressed": n === qn, onclick: () => { picked = n; clear(); root.replaceWith(anatomy(questions, row, index)); } }, n),
          ),
        )
      : null,
    grid,
    h(
      "p",
      { class: "an-key" },
      h("span", { class: "an-badge" }, "1"),
      " the question name and ",
      h("span", { class: "an-badge" }, "2"),
      q.type === "spans" ? " the span label" : " the option",
      " are names you choose: spell them the same in both places, or the label is silently ignored. Hover any part to see what it is.",
    ),
  );

  // hover / focus: tooltip + highlight every place the same name appears
  const show = (el: Element, x: number, y: number) => {
    const t = info.get(el);
    if (!t?.info) return;
    showRoleTip(t.info, x, y, t.name ?? t.t.replace(/^"|"$/g, ""));
    highlightLink(t.info.link ?? "");
  };
  const clear = () => (hideRoleTip(), highlightLink(""));
  root.addEventListener("pointerover", (e) => {
    const el = (e.target as Element).closest(".an-tok");
    if (el) show(el, e.clientX, e.clientY);
  });
  root.addEventListener("pointerout", (e) => {
    if ((e.target as Element).closest(".an-tok")) clear();
  });
  root.addEventListener("focusin", (e) => {
    const el = (e.target as Element).closest(".an-tok");
    if (!el) return;
    const b = el.getBoundingClientRect();
    show(el, b.left, b.bottom - 10);
  });
  root.addEventListener("focusout", clear);

  // connectors: only while the panels sit side by side; stacked, the numbered badges carry the link
  const draw = () => {
    const rowP = grid.querySelector(".an-row .an-lines");
    const qP = grid.querySelector(".an-q .an-lines");
    if (!rowP || !qP) return;
    const g = grid.getBoundingClientRect();
    const a = rowP.getBoundingClientRect();
    const b = qP.getBoundingClientRect();
    const side = b.left >= a.right - 1;
    grid.classList.toggle("side", side);
    svg.replaceChildren();
    if (!side) return;
    svg.setAttribute("width", String(g.width));
    svg.setAttribute("height", String(g.height));
    for (const n of [1, 2]) {
      const from = rowP.querySelector(`.an-badge[data-b="${n}"]`);
      const to = qP.querySelector(`.an-badge[data-b="${n}"]`);
      if (!from || !to) continue;
      const f = from.getBoundingClientRect();
      const t = to.getBoundingClientRect();
      const x1 = a.right - g.left;
      const y1 = f.top + f.height / 2 - g.top;
      const x2 = b.left - g.left;
      const y2 = t.top + t.height / 2 - g.top;
      const mx = (x1 + x2) / 2;
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", `M${x1} ${y1} C${mx} ${y1} ${mx} ${y2} ${x2} ${y2}`);
      path.setAttribute("class", `an-wire w${n}`);
      path.setAttribute("data-link", from.getAttribute("data-link") ?? "");
      svg.append(path);
      for (const [x, y] of [[x1, y1], [x2, y2]]) {
        const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        dot.setAttribute("cx", String(x));
        dot.setAttribute("cy", String(y));
        dot.setAttribute("r", "3.5");
        dot.setAttribute("class", "an-dot");
        svg.append(dot);
      }
    }
  };
  let mounted = false;
  const ro = new ResizeObserver(() => {
    if (!root.isConnected) return void (mounted && ro.disconnect());
    mounted = true;
    draw();
  });
  ro.observe(grid);
  document.fonts?.ready.then(() => root.isConnected && draw());
  return root;
}
