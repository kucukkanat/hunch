import "./style.css";
import "./roles.css";
import "./roles-raw.css";
import "./roles-tree.css";
import "./anatomy.css";
import type { Answer, DecisionResponse, Metrics, Progress, Questions, TrainReport, ModelInfo, Example, Span } from "hunch";

import { h, type Child } from "./dom";
import { jsonBlock, jsonEditor, resetEditorViews } from "./json-editor";
import { lintQuestions, lintRows, suggestQuestionKey, suggestQuestionValue, suggestRowKey, suggestRowValue } from "./lint";
import { isObj, parseJson } from "./json";
import { LANGS, type Lang, highlightSnippet, snippet } from "./snippets";
import { dataTab, inferQuestions, openRow, refreshDataSummary, resetDataView } from "./labeling";
import { findMismatches, ignoredLabels } from "./mismatch";
import { inspectorOn, setInspector, startTestIds } from "./testids";

const svgNS = "http://www.w3.org/2000/svg";
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? "" : "s"}`;
const pct = (x: number) => `${Math.round(x * 100)}%`;
const fmt = (x: number | undefined, d = 2) => (x === undefined ? "–" : x.toFixed(d));

// ---------------------------------------------------------------------------------------------
// worker RPC
// ---------------------------------------------------------------------------------------------
const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
let seq = 0;
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void; onProgress?: (p: any) => void }>();
worker.onmessage = (ev) => {
  const m = ev.data;
  const p = pending.get(m.id);
  if (!p) return;
  if (m.type === "progress") p.onProgress?.(m);
  else {
    pending.delete(m.id);
    if (m.type === "error") p.reject(Object.assign(new Error(m.message), { code: m.code }));
    else p.resolve(m);
  }
};
function call<T = any>(msg: Record<string, unknown>, onProgress?: (p: any) => void): Promise<T> {
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ ...msg, id });
  });
}

// ---------------------------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------------------------
interface ModelEntry { tier: string; name: string; parts: string[]; bytes: number; source: string; layers: number; quant?: string }
interface DatasetEntry { name: string; title: string; description: string; examples: number }
interface Task { name: string; title: string; description: string; questions: Questions }

const S = {
  models: [] as ModelEntry[],
  tier: "",
  info: undefined as ModelInfo | undefined,
  loading: false,
  datasets: [] as DatasetEntry[],
  ds: "",
  task: undefined as Task | undefined,
  rows: [] as Example[],
  tab: "try" as "try" | "data",
  input: "",
  expected: undefined as Record<string, unknown> | undefined,
  response: undefined as DecisionResponse | undefined,
  askMs: 0,
  askTuned: false,
  report: undefined as TrainReport | undefined,
  trainedFor: "",
  training: false,
  curve: [] as Progress[],
  /** Run on WebGPU when the browser has it. */
  gpu: true,
  /** WebGPU with the features Hunch needs (checked at boot). */
  gpuSupported: false,
  useTuned: true,
  error: "",
  status: "",
  progress: 0,
  opts: { rows: 160, epochs: 3, lr: 0.001, batchSize: 8, validation: 0.2 },
  /** The data shown came from this browser's saved edits, not the sample files. */
  restored: false,
  /** Unapplied edits in the JSON view of "Training data". */
  snippetLang: "ts" as Lang,
  qDraft: undefined as string | undefined,
  rowsDraft: undefined as string | undefined,
};

const CUSTOM: Task = {
  name: "custom",
  title: "Your own data",
  description: "Write your own questions and paste labeled JSONL rows, then train.",
  questions: {
    sentiment: { type: "choice", instructions: "What is the sentiment of the review?", criteria: { positive: "Happy, recommends it", negative: "Unhappy, complains", neutral: "Mixed or factual" } },
    would_return: { type: "noul", instructions: "Will the customer buy again?", criteria: { true: "Says they will come back or buy again", false: "Says they will not return" } },
    products: { type: "spans", instructions: "Extract the products mentioned", criteria: { product: "A product or item that was bought" } },
  },
};
const CUSTOM_ROWS: Example[] = [
  { state: "Loved the walnut desk, sturdy and easy to assemble. Ordering the matching shelf next.", answers: { sentiment: "positive", would_return: true, products: [{ label: "product", text: "walnut desk" }, { label: "product", text: "matching shelf" }] } },
  { state: "The lamp arrived broken and support never answered. Never again.", answers: { sentiment: "negative", would_return: false, products: [{ label: "product", text: "lamp" }] } },
  { state: "Delivery took five days. The chair is as described.", answers: { sentiment: "neutral", products: [{ label: "product", text: "chair" }] } },
] as Example[];

const app = document.getElementById("app")!;

/** WebGPU with `subgroups`, which Hunch's GPU kernels need (same check as `hunch.webgpuSupported`). */
async function webgpuSupported(): Promise<boolean> {
  const gpu = (navigator as unknown as { gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> } }).gpu;
  try {
    return !!(await gpu?.requestAdapter())?.features.has("subgroups");
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------------------------------------
// data loading
// ---------------------------------------------------------------------------------------------
async function boot() {
  S.gpuSupported = await webgpuSupported();
  // WebGPU is opt-in: in the browser the CPU path is currently faster (see docs/plan/needle.md).
  S.gpu = false;
  try {
    const [models, datasets] = await Promise.all([
      fetch("./models/index.json").then((r) => (r.ok ? r.json() : [])),
      fetch("./datasets/index.json").then((r) => r.json()),
    ]);
    S.models = models;
    S.datasets = datasets;
  } catch (e) {
    S.error = `Could not load the sample index: ${(e as Error).message}`;
  }
  render();
  if (S.datasets.length) await selectDataset(S.datasets[0].name);
  const first = S.models.find((m) => m.tier === "needle-8") ?? S.models[0];
  if (first) loadModel(first.tier);
  else {
    S.status = "No models found. Run scripts/build-models.sh, then reload.";
    render();
  }
}

// Edits to a dataset (questions + rows) are kept in this browser, per dataset.
const saveKey = (name: string) => `hunch-pg:data:${name}`;
let saveTimer = 0;
function persist() {
  clearTimeout(saveTimer);
  const name = S.ds;
  saveTimer = window.setTimeout(() => {
    if (!S.task || S.ds !== name) return;
    try {
      localStorage.setItem(saveKey(name), JSON.stringify({ v: 1, questions: S.task.questions, rows: S.rows }));
      S.restored = true;
    } catch {
      /* storage full or blocked: edits stay in memory */
    }
  }, 300);
}
function loadSaved(name: string): { questions: Questions; rows: Example[] } | undefined {
  try {
    const v = JSON.parse(localStorage.getItem(saveKey(name)) ?? "null");
    return v && v.v === 1 && v.questions && Array.isArray(v.rows) ? v : undefined;
  } catch {
    return undefined;
  }
}

async function selectDataset(name: string, fresh = false) {
  S.ds = name;
  S.response = undefined;
  S.expected = undefined;
  S.error = "";
  S.qDraft = S.rowsDraft = undefined;
  resetEditorViews();
  resetDataView();
  if (fresh) localStorage.removeItem(saveKey(name));
  if (S.trainedFor && S.trainedFor !== name) {
    S.report = undefined;
    S.curve = [];
    S.trainedFor = "";
    call({ type: "reset" });
  }
  if (name === "custom") {
    S.task = structuredClone(CUSTOM);
    S.rows = structuredClone(CUSTOM_ROWS);
  } else {
    const [task, data] = await Promise.all([
      fetch(`./datasets/${name}/task.json`).then((r) => r.json()),
      fetch(`./datasets/${name}/data.jsonl`).then((r) => r.text()),
    ]);
    S.task = task;
    S.rows = data.trim().split("\n").map((l) => JSON.parse(l));
  }
  const saved = loadSaved(name);
  S.restored = !!saved;
  if (saved) {
    S.task!.questions = saved.questions;
    S.rows = saved.rows;
  }
  pickExample(0);
  render();
}

function stateToInput(s: unknown) {
  return typeof s === "string" ? s : JSON.stringify(s, null, 2);
}

function pickExample(i?: number) {
  if (!S.rows.length) return;
  const idx = i ?? Math.floor(Math.random() * S.rows.length);
  S.input = stateToInput(S.rows[idx].state);
  S.expected = S.rows[idx].answers as Record<string, unknown>;
}

function parseInput(): unknown {
  const t = S.input.trim();
  if (t.startsWith("{") || t.startsWith("[")) {
    try {
      return JSON.parse(t);
    } catch {
      /* treat as text */
    }
  }
  return S.input;
}

async function loadModel(tier: string) {
  const m = S.models.find((x) => x.tier === tier);
  if (!m || S.loading) return;
  S.tier = tier;
  S.loading = true;
  S.info = undefined;
  S.report = undefined;
  S.curve = [];
  S.trainedFor = "";
  S.response = undefined;
  S.status = `Downloading ${m.name}`;
  S.progress = 0;
  render();
  try {
    const parts = m.parts.map((u) => new URL(u, location.href).href);
    const r = await call({ type: "load", parts, bytes: m.bytes, gpu: S.gpu }, (p) => {
      if (p.phase === "download") {
        S.progress = p.done / p.total;
        S.status = `Downloading ${m.name}: ${(p.done / 1e6).toFixed(1)} of ${(p.total / 1e6).toFixed(1)} MB`;
      } else {
        S.status = `Starting ${m.name} on ${S.gpu ? "WebGPU" : "CPU"} (compiling kernels the first time)`;
      }
      renderStatus();
    });
    S.info = r.info;
    S.status = `${m.name} ready on ${r.info.device === "webgpu" ? "WebGPU" : "CPU"} (${(r.ms / 1000).toFixed(1)} s)${r.info.gpu_error ? `: WebGPU failed (${r.info.gpu_error})` : ""}`;
    S.progress = 1;
    S.loading = false;
    render();
    await ask();
  } catch (e) {
    S.loading = false;
    S.status = "";
    S.error = (e as Error).message;
    render();
  }
}

async function ask() {
  if (!S.info || !S.task) return;
  S.error = "";
  try {
    const r = await call({ type: "ask", questions: S.task.questions, state: parseInput(), useTuned: S.useTuned });
    S.response = r.res;
    S.askMs = r.ms;
    S.askTuned = r.tuned;
  } catch (e) {
    S.error = (e as Error).message;
  }
  render();
}

/** A deterministic, spread-out subset (keeps in-browser training quick). */
function sample<T>(rows: T[], n: number): T[] {
  if (!n || rows.length <= n) return rows;
  const step = rows.length / n;
  return Array.from({ length: n }, (_, i) => rows[Math.floor(i * step)]);
}

async function train() {
  if (!S.info || !S.task || S.training) return;
  S.training = true;
  S.curve = [];
  S.report = undefined;
  S.error = "";
  render();
  try {
    const r = await call(
      { type: "train", task: S.task.name, questions: S.task.questions, examples: sample(S.rows, S.opts.rows), opts: S.opts },
      (p) => {
        if (p.phase !== "train") return;
        S.curve.push(p.progress as Progress);
        renderCurves();
      },
    );
    S.report = r.report;
    S.trainedFor = S.ds;
    S.status = `Trained in ${(r.ms / 1000).toFixed(1)} s`;
  } catch (e) {
    S.error = (e as Error).message;
  }
  S.training = false;
  render();
}

async function download() {
  const r = await call({ type: "download" });
  const blob = new Blob([r.bytes], { type: "application/octet-stream" });
  const a = h("a", { href: URL.createObjectURL(blob), download: `${S.info?.name ?? "model"}-${S.task?.name ?? "task"}.hunch` }) as HTMLAnchorElement;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

// ---------------------------------------------------------------------------------------------
// rendering: answers
// ---------------------------------------------------------------------------------------------
const HL = ["var(--hl-1)", "var(--hl-2)", "var(--hl-3)", "var(--hl-4)", "var(--hl-5)", "var(--hl-6)"];

function verdict(name: string, a: Answer): HTMLElement | null {
  const exp = S.expected?.[name];
  if (exp === undefined || exp === null) return null;
  let ok: boolean | undefined;
  if (a.type === "noul" && typeof exp === "boolean") ok = a.noul >= 0.5 === exp;
  if (a.type === "choice" && typeof exp === "string") ok = a.choice === exp;
  if (a.type === "score" && typeof exp === "number") ok = Math.round(a.score) === exp;
  if (a.type === "spans" && Array.isArray(exp)) {
    const want = new Set((exp as { label: string; start?: number; end?: number; text?: string }[]).map((s) => `${s.label}:${s.text ?? `${s.start}-${s.end}`}`));
    const got = a.spans.map((s) => [`${s.label}:${s.text}`, `${s.label}:${s.start}-${s.end}`]);
    const hits = got.filter((g) => g.some((k) => want.has(k))).length;
    return h("span", { class: `verdict ${hits === want.size && got.length === want.size ? "ok" : "no"}` }, `${hits} of ${want.size} expected spans`);
  }
  if (ok === undefined) return null;
  const label = a.type === "noul" ? String(exp) : a.type === "score" ? `level ${exp}` : String(exp);
  return h("span", { class: `verdict ${ok ? "ok" : "no"}` }, ok ? `matches label (${label})` : `label is ${label}`);
}

const WARN_TEXT: Record<string, string> = { ZERO_SHOT_FALLBACK: "zero-shot fallback" };

function renderAnswer(name: string, q: Questions[string], a: Answer, warn?: string): HTMLElement {
  const head = h("header", {}, h("b", {}, name), h("span", {}, q.instructions), warn && h("span", { class: "warn" }, WARN_TEXT[warn] ?? warn), verdict(name, a));
  let body: HTMLElement;
  if (a.type === "noul") {
    const crit = (q as { criteria?: { true?: string; false?: string } }).criteria;
    body = h(
      "div",
      {},
      h("div", { class: "meter", role: "img", "aria-label": `${pct(a.noul)} yes` }, h("i", { style: { width: pct(a.noul) } }), h("span", { class: "mid" })),
      h("div", { class: "meter-labels" }, h("span", {}, crit?.false ? `no: ${crit.false}` : "no"), h("strong", {}, `${pct(a.noul)} yes`)),
    );
  } else if (a.type === "choice") {
    const entries = Object.entries(a.probabilities).sort((x, y) => y[1] - x[1]);
    body = h(
      "div",
      { class: "opts" },
      entries.map(([k, p]) => [
        h("span", { class: `lbl ${k === a.choice ? "best" : ""}` }, k),
        h("span", { class: "track" }, h("i", { class: k === a.choice ? "best" : "", style: { width: pct(p) } })),
        h("span", { class: "num" }, pct(p)),
      ]),
    );
  } else if (a.type === "score") {
    const levels = Object.keys(a.legend);
    const cols = `repeat(${levels.length}, 1fr)`;
    const best = Math.round(a.score);
    body = h(
      "div",
      { class: "scale" },
      h("div", { class: "steps", style: { gridTemplateColumns: cols } }, levels.map((k) => h("div", { class: "step" }, h("i", { style: { height: pct(a.probabilities[k] ?? 0) } })))),
      h("div", { class: "names", style: { gridTemplateColumns: cols } }, levels.map((k, i) => h("span", { class: i === best ? "on" : "" }, `${k}. ${a.legend[k]}`))),
      h("div", { class: "muted" }, `score ${a.score.toFixed(2)} of ${levels.length - 1}, confidence ${pct(a.confidence)}`),
    );
  } else {
    body = renderSpans(q as { criteria: Record<string, string> }, a.spans);
  }
  return h("section", { class: "answer" }, head, body);
}

function renderSpans(q: { criteria: Record<string, string> }, spans: Span[]): HTMLElement {
  const labels = Object.keys(q.criteria);
  const color = (l: string) => HL[labels.indexOf(l) % HL.length];
  const state = parseInput();
  const groups = new Map<string | undefined, Span[]>();
  for (const s of spans) groups.set(s.path, [...(groups.get(s.path) ?? []), s]);
  const blocks: HTMLElement[] = [];
  const mark = (text: string, ss: Span[]) => {
    const out: Child[] = [];
    let at = 0;
    for (const s of [...ss].sort((a, b) => a.start - b.start)) {
      out.push(text.slice(at, s.start));
      out.push(h("mark", { style: { background: color(s.label) }, title: `${s.label} ${pct(s.probability)}` }, text.slice(s.start, s.end), h("sub", {}, s.label)));
      at = s.end;
    }
    out.push(text.slice(at));
    return h("div", { class: "marked" }, out);
  };
  if (typeof state === "string") blocks.push(mark(state, spans));
  else {
    for (const [path, ss] of groups) {
      const v = path?.split(/\.|\[|\]/).filter(Boolean).reduce<any>((o, k) => o?.[k], state);
      if (typeof v === "string") blocks.push(h("div", {}, mark(v, ss), h("div", { class: "path" }, path)));
    }
  }
  if (!spans.length) blocks.push(h("div", { class: "muted" }, "No spans above the threshold."));
  return h("div", {}, blocks, h("div", { class: "legend" }, labels.map((l) => h("span", { style: { "--c": color(l) } as never }, l))));
}

// ---------------------------------------------------------------------------------------------
// rendering: training
// ---------------------------------------------------------------------------------------------
function sparkline(points: Progress[]): SVGElement {
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", "0 0 200 64");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "training loss per step");
  if (points.length) {
    const total = points[0].total;
    const ys = points.map((p) => Math.log10(Math.max(p.loss, 1e-5)));
    const max = Math.max(...ys);
    const min = Math.min(...ys, max - 1);
    const d = points.map((p, i) => `${i ? "L" : "M"}${((p.step - 1) / Math.max(1, total - 1)) * 196 + 2},${60 - ((ys[i] - min) / (max - min || 1)) * 56}`).join(" ");
    const path = document.createElementNS(svgNS, "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "#2c46f0");
    path.setAttribute("stroke-width", "2");
    path.setAttribute("vector-effect", "non-scaling-stroke");
    svg.append(path);
  }
  return svg;
}

function renderCurves() {
  const el = document.getElementById("curves");
  if (!el) return;
  const pts = S.curve;
  if (!pts.length) {
    el.replaceChildren(...(S.training ? [h("div", { class: "curve" }, h("b", {}, "Preparing"), h("span", { class: "muted" }, "measuring the zero-shot baseline, then training"))] : []));
    return;
  }
  const last = pts[pts.length - 1];
  el.replaceChildren(
    h(
      "div",
      { class: "curve" },
      h("b", {}, "LoRA adapter"),
      h("span", { class: "muted" }, `step ${last.step}/${last.total}, epoch ${last.epoch + 1}/${last.epochs}, loss ${last.loss.toFixed(4)}`),
      h("div", { class: "bar", style: { width: "100%", marginTop: "8px" } }, h("i", { style: { width: pct(last.step / last.total) } })),
      sparkline(pts),
    ),
  );
}

function headline(m: Metrics | undefined): [string, number | undefined] {
  if (!m) return ["", undefined];
  if (m.f1 !== undefined) return ["span F1", m.f1];
  return ["accuracy", m.accuracy];
}

function renderReport(r: TrainReport): HTMLElement {
  const rows = Object.keys(r.metrics).map((q) => {
    const [name, after] = headline(r.metrics[q]);
    const before = headline(r.zero_shot[q])[1];
    const delta = after !== undefined && before !== undefined ? after - before : undefined;
    const m = r.metrics[q];
    return h(
      "tr",
      {},
      h("td", { class: "q" }, q),
      h("td", {}, name),
      h("td", {}, before === undefined ? "n/a" : fmt(before)),
      h("td", {}, fmt(after)),
      h("td", {}, delta === undefined ? "" : h("span", { class: `delta ${delta >= 0 ? "up" : "down"}` }, `${delta >= 0 ? "+" : ""}${delta.toFixed(2)}`)),
      h("td", {}, m.ece !== undefined ? fmt(m.ece, 3) : m.precision !== undefined ? `P ${fmt(m.precision)} / R ${fmt(m.recall)}` : ""),
    );
  });
  const confs = Object.entries(r.metrics)
    .filter(([, m]) => m.confusion && m.classes)
    .map(([q, m]) => {
      const k = m.classes!.length;
      const max = Math.max(1, ...m.confusion!.flat());
      const cells: Child[] = [h("div", { class: "h" }, "")];
      m.classes!.forEach((c) => cells.push(h("div", { class: "hc" }, c)));
      m.confusion!.forEach((row, i) => {
        cells.push(h("div", { class: "h" }, m.classes![i]));
        row.forEach((v, j) => {
          const a = v / max;
          cells.push(h("div", { style: { background: i === j ? `rgba(44,70,240,${0.1 + a * 0.9})` : v ? `rgba(192,54,44,${0.15 + a * 0.7})` : "#f1f3f7", color: a > 0.55 ? "#fff" : "#18243a" }, title: `true ${m.classes![i]}, predicted ${m.classes![j]}` }, v || ""));
        });
      });
      return h("div", {}, h("h4", {}, `${q}: true (rows) vs predicted`), h("div", { class: "cm", style: { gridTemplateColumns: `auto repeat(${k}, 34px)` } }, cells));
    });
  return h(
    "div",
    { class: "pane", style: { marginTop: "18px" } },
    h("h3", {}, `Validation on ${r.validation_examples} held-out examples (trained on ${r.train_examples})`),
    h("table", { class: "metrics" }, h("tr", {}, ["question", "metric", "zero-shot", "trained", "change", "calibration / detail"].map((t) => h("th", {}, t))), rows),
    confs.length ? h("div", { class: "confs" }, confs) : null,
    h("p", { class: "muted" }, "Zero-shot is the base model before training. Probabilities come from the model scoring each option itself; ECE is expected calibration error: lower means probabilities you can trust as thresholds."),
  );
}

// ---------------------------------------------------------------------------------------------
// rendering: page
// ---------------------------------------------------------------------------------------------
function renderStatus() {
  const s = document.getElementById("status");
  if (!s) return;
  s.replaceChildren(h("span", {}, S.status), ...(S.loading ? [h("span", { class: "bar" }, h("i", { style: { width: pct(S.progress) } }))] : []));
}

function tabTry(): HTMLElement {
  const q = S.task!.questions;
  const res = S.response;
  const qWarn = new Map((res?.warnings ?? []).filter((w) => w.question).map((w) => [w.question!, w.code]));
  return h("div", {}, h(
    "div",
    { class: "split" },
    h(
      "div",
      { class: "pane" },
      jsonEditor({
        id: "state",
        kind: "state",
        text: S.input,
        label: "State: plain text, or JSON for structured input",
        minHeight: "240px",
        onChange: (t) => {
          S.input = t;
          scheduleSnippet();
        },
        onKeydown: (e) => {
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
            e.preventDefault();
            S.expected = undefined;
            ask();
          }
        },
      }).el,
      h(
        "div",
        { class: "row" },
        h("button", { class: "btn", disabled: !S.info, onclick: () => { S.expected = undefined; ask(); } }, "Ask"),
        h("button", { class: "btn ghost", disabled: !S.rows.length, onclick: () => { pickExample(); ask(); } }, "Random example"),
        S.report && h("label", { class: "muted" }, h("input", { type: "checkbox", checked: S.useTuned, onchange: (e: Event) => { S.useTuned = (e.target as HTMLInputElement).checked; ask(); } }), " use trained heads"),
      ),
      h("p", { class: "muted" }, "Cmd/Ctrl + Enter asks. Examples from the dataset show whether each answer matches its label."),
    ),
    h(
      "div",
      { class: "pane" },
      h("div", { class: "row", style: { marginTop: 0, marginBottom: "12px" } }, h("h3", { style: { margin: 0 } }, "Answers"), res && h("span", { class: `which ${S.askTuned ? "trained" : ""}` }, S.askTuned ? "trained heads" : "zero-shot"), res && h("span", { class: "muted" }, `${S.askMs.toFixed(0)} ms, ${res.usage.input_tokens} tokens`), res && h("span", { class: "je-sp" }), res && h("button", { class: "btn ghost sm", title: "Save this state as a training row; the model's answers become guesses you confirm or fix", onclick: addToTrainingData }, S.rows.some((r) => JSON.stringify(r.state) === JSON.stringify(parseInput())) ? "Open in training data" : "+ Add to training data")),
      res
        ? h("div", {}, Object.entries(res.answers).map(([k, a]) => renderAnswer(k, q[k], a, qWarn.get(k))), h("details", { class: "raw" }, h("summary", {}, "Raw response (Jev-compatible JSON)"), jsonBlock(JSON.stringify(res, null, 2))))
        : h("div", { class: "empty" }, S.info ? "Ask to see answers." : "Load a model to start."),
    ),
  ), snippetPane());
}

// ---------------------------------------------------------------------------------------------
// rendering: "use it in your code"
// ---------------------------------------------------------------------------------------------
function snippetText(lang: Lang): string {
  const name = S.info?.name ?? S.models.find((m) => m.tier === S.tier)?.name ?? "needle-8";
  const trained = !!S.report && S.useTuned;
  return snippet(lang, {
    taskName: S.task!.name,
    questions: S.task!.questions,
    state: parseInput(),
    model: trained ? `${S.info?.name ?? "model"}-${S.task!.name}.hunch` : name,
    trained,
  });
}

function paintSnippet() {
  const code = document.getElementById("snippet-code");
  if (code && S.task) code.innerHTML = highlightSnippet(S.snippetLang, snippetText(S.snippetLang));
}

let snippetTimer = 0;
function scheduleSnippet() {
  clearTimeout(snippetTimer);
  snippetTimer = window.setTimeout(paintSnippet, 120);
}

function snippetPane(): HTMLElement {
  const copy = h("button", { type: "button", class: "je-tool copy" }, "Copy") as HTMLButtonElement;
  copy.addEventListener("click", async () => {
    const text = snippetText(S.snippetLang);
    try {
      await navigator.clipboard.writeText(text);
      copy.textContent = "Copied";
    } catch {
      // Clipboard blocked (e.g. insecure context): select the code so Cmd/Ctrl+C works.
      const range = document.createRange();
      range.selectNodeContents(document.getElementById("snippet-code")!);
      getSelection()?.removeAllRanges();
      getSelection()?.addRange(range);
      if (document.execCommand("copy")) {
        getSelection()?.removeAllRanges();
        copy.textContent = "Copied";
      } else copy.textContent = "Selected: press Cmd/Ctrl+C";
    }
    setTimeout(() => (copy.textContent = "Copy"), 1600);
  });
  const trained = !!S.report && S.useTuned;
  const note: Record<Lang, Child> = {
    ts: [
      "Install with ",
      h("code", {}, "npm install https://kucukkanat.com/hunch/hunch.tgz"),
      trained ? ". It loads the model you trained here: use Download .hunch on the Data & training tab." : ". In the browser, pass the model bytes to hunch.load instead of a name.",
    ],
    http: ["Needs the ", h("a", { href: "../guide/install" }, "hunch CLI"), trained ? ", serving the .hunch you downloaded from the Data & training tab." : ". The server binds to 127.0.0.1 and has no authentication."],
    cli: ["Needs the ", h("a", { href: "../guide/install" }, "hunch CLI"), trained ? ", deciding with the .hunch you downloaded from the Data & training tab." : "."],
  };
  const code = h("pre", { id: "snippet-code", class: "snippet" });
  const pane = h(
    "div",
    { class: "pane snippet-pane" },
    h(
      "div",
      { class: "snippet-head" },
      h("h3", {}, "Use it in your code"),
      h("div", { class: "seg", role: "group", "aria-label": "Snippet language" }, (Object.keys(LANGS) as Lang[]).map((l) => h("button", { type: "button", "aria-pressed": S.snippetLang === l, onclick: () => { S.snippetLang = l; render(); } }, LANGS[l]))),
      h("span", { class: "je-sp" }),
      copy,
    ),
    h("p", { class: "muted" }, "The questions and state above, ready to paste. It updates as you edit the state. ", note[S.snippetLang]),
    code,
  );
  code.innerHTML = highlightSnippet(S.snippetLang, snippetText(S.snippetLang));
  return pane;
}

function num(key: keyof typeof S.opts, label: string, step: number) {
  return h("label", {}, label, h("input", { type: "number", step, min: 0, value: S.opts[key], onchange: (e: Event) => { S.opts[key] = Number((e.target as HTMLInputElement).value); if (key === "rows") render(); } }));
}

/** Labels that training would silently ignore, with a way to go fix them. */
function trainWarning(): HTMLElement | null {
  if (!S.task) return null;
  const mm = findMismatches(S.task.questions, S.rows, (rs) => inferQuestions(rs, S.task!.questions));
  const lost = ignoredLabels(mm);
  if (!lost) return null;
  return h(
    "div",
    { class: "train-warn" },
    h("b", {}, `${lost} ${lost === 1 ? "label" : "labels"} will be ignored`),
    ` because ${mm.filter((m) => m.lost).length === 1 ? "a row doesn't" : "rows don't"} match the questions. Training still runs on the rest. `,
    h("button", { type: "button", class: "linkish", onclick: () => document.querySelector(".mm")?.scrollIntoView({ behavior: "smooth", block: "start" }) }, "Review the mismatches"),
  );
}

let trainSettingsOpen = false;
/** Training lives next to the data it trains on: a strip at the bottom of "Is it ready to train?". */
function trainPanel(): HTMLElement {
  const n = Math.min(S.rows.length, S.opts.rows || S.rows.length);
  return h(
    "div",
    { class: "train-box" },
    h(
      "div",
      { class: "train-head" },
      h("button", { class: "btn", disabled: !S.info || S.training || !S.rows.length, onclick: train, title: S.info ? "" : "Load a model first" }, S.training ? "Training…" : `Train on ${n} ${n === 1 ? "row" : "rows"}`),
      S.report && !S.training && h("button", { class: "btn ghost", onclick: download }, "Download .hunch"),
      S.report && !S.training && h("button", { class: "btn ghost", onclick: () => { S.tab = "try"; S.useTuned = true; render(); window.scrollTo({ top: 0 }); ask(); } }, "Try the trained model →"),
      h("span", { class: "muted small train-note" }, S.info ? `${S.info.name} · a LoRA adapter trains on Needle 3 in this tab, on ${S.info.device === "webgpu" ? "WebGPU" : "CPU"}; nothing is uploaded.` : "Load a model (top bar) to train."),
    ),
    h(
      "details",
      { class: "train-settings", open: trainSettingsOpen, ontoggle: (e: Event) => (trainSettingsOpen = (e.target as HTMLDetailsElement).open) },
      h("summary", {}, "Settings"),
      h("div", { class: "settings" }, num("rows", "Rows to use", 16), num("epochs", "Epochs", 1), num("batchSize", "Batch size", 1), num("lr", "Learning rate", 0.0005), num("validation", "Held out", 0.05)),
      h("p", { class: "muted small" }, `Uses an evenly spread ${n} of ${S.rows.length} rows; "held out" rows are kept back to score the model on examples it never saw. Smaller models (fewer layers) train faster; WebGPU is several times faster than CPU.`),
    ),
    trainWarning(),
    h("div", { id: "curves", class: "curves" }),
    S.report ? renderReport(S.report) : null,
  );
}

function jsonDataView(): HTMLElement {
  const t = S.task!;
  S.qDraft ??= JSON.stringify(t.questions, null, 2);
  S.rowsDraft ??= S.rows.map((r) => JSON.stringify(r)).join("\n");
  /** The questions being edited, if they parse; otherwise the applied ones. */
  const questions = (): Record<string, unknown> => {
    const r = parseJson(S.qDraft!);
    return !r.error && isObj(r.value) ? r.value : (t.questions as Record<string, unknown>);
  };
  let onEdit = () => {};
  const rowsEd = jsonEditor({
    id: "rows",
    roles: "rows",
    roleCtx: () => ({ questions: questions() }),
    kind: "jsonl",
    text: S.rowsDraft,
    label: "Labeled rows (JSONL)",
    defaultMode: "raw",
    maxHeight: "520px",
    minHeight: "320px",
    onChange: (x) => {
      S.rowsDraft = x;
      onEdit();
    },
    lint: (v) => lintRows(v, questions()),
    summary: (v) => plural((v as unknown[]).length, "row"),
    suggestValue: (p) => suggestRowValue(p, questions()),
    suggestKey: (p) => suggestRowKey(p, questions()),
    newEntry: (p) => (p === "" ? { value: { state: "", answers: {} } } : undefined),
  });
  const qEd = jsonEditor({
    id: "questions",
    roles: "questions",
    roleCtx: () => ({ questions: questions() }),
    kind: "json",
    text: S.qDraft,
    label: "Questions",
    defaultMode: "object",
    maxHeight: "520px",
    minHeight: "320px",
    onChange: (x) => {
      S.qDraft = x;
      rowsEd.relint();
      onEdit();
    },
    lint: lintQuestions,
    summary: (v) => plural(Object.keys(v as object).length, "question"),
    suggestValue: suggestQuestionValue,
    suggestKey: suggestQuestionKey,
    newEntry: (p) => (p === "" ? { key: "new_question", value: { type: "choice", instructions: "", criteria: { yes: "", no: "" } } } : undefined),
  });
  // Edits apply as you type, whenever both documents are valid. While one has errors, the rest of
  // the page keeps using the last valid version, and the status line says why.
  const status = h("div", { class: "json-sync", role: "status" });
  let timer = 0;
  const sync = () => {
    const q = qEd.result();
    const r = rowsEd.result();
    const waiting: string[] = [];
    let changed = false;
    if (!q.errors && isObj(q.value)) {
      if (JSON.stringify(q.value) !== JSON.stringify(t.questions)) (t.questions = structuredClone(q.value) as Task["questions"]), (changed = true);
    } else waiting.push(`the questions (${plural(q.errors, "error")})`);
    if (!r.errors && Array.isArray(r.value)) {
      if (JSON.stringify(r.value) !== JSON.stringify(S.rows)) (S.rows = structuredClone(r.value) as Example[]), (changed = true);
    } else waiting.push(`the rows (${plural(r.errors, "error")})`);
    if (changed) {
      persist();
      refreshDataSummary();
    }
    status.className = `json-sync ${waiting.length ? "wait" : "ok"}`;
    status.replaceChildren(
      waiting.length
        ? h("span", {}, h("b", {}, "Not applied yet: "), `fix ${waiting.join(" and ")}. The rest of the page keeps the last valid version until then.`)
        : h("span", {}, h("b", {}, "✓ Applied. "), "Edits here apply as you type, like everywhere else in this tab."),
    );
  };
  const schedule = () => {
    clearTimeout(timer);
    timer = window.setTimeout(sync, 300);
  };
  onEdit = schedule;
  sync();
  return h(
    "div",
    {},
    h("div", { class: "split data-split" }, h("div", { class: "pane" }, qEd.el), h("div", { class: "pane" }, rowsEd.el)),
    status,
    h("p", { class: "muted small" }, 'Each row is {"state": …, "answers": {…}}; spans are {label, start, end} (JS string offsets) or {label, text}. Undo with Cmd/Ctrl+Z in the editor.'),
  );
}

function tabData(): HTMLElement {
  const t = S.task!;
  return dataTab({
    taskName: t.name,
    questions: () => S.task!.questions,
    rows: () => S.rows,
    setQuestions: (q) => {
      S.task!.questions = q;
      S.qDraft = undefined;
      persist();
    },
    setRows: (r) => {
      S.rows = r;
      S.rowsDraft = undefined;
      persist();
    },
    changed: () => {
      S.rowsDraft = undefined;
      persist();
    },
    render,
    canSuggest: () => !!S.info,
    suggest: async (state) => (await call({ type: "ask", questions: S.task!.questions, state, useTuned: S.useTuned })).res,
    jsonView: jsonDataView,
    trainPanel,
    restored: S.restored,
    reset: () => selectDataset(S.ds, true),
  });
}

/** Try it → Training data: the current state becomes a row, with the model's answers as guesses to confirm. */
function addToTrainingData() {
  if (!S.task) return;
  const state = parseInput();
  const key = JSON.stringify(state);
  let i = S.rows.findIndex((r) => JSON.stringify(r.state) === key);
  if (i < 0) {
    S.rows.push({ state: state as Example["state"], answers: {} });
    i = S.rows.length - 1;
    S.rowsDraft = undefined;
    persist();
  }
  openRow(i, state, S.response, S.task.questions);
  S.tab = "data";
  render();
  window.scrollTo({ top: 0 });
}

function render() {
  // Rebuilding the page must not steal the caret or scroll position from an editor.
  const active = document.activeElement as HTMLElement | null;
  const fk = active?.dataset?.fk;
  const sel = active instanceof HTMLTextAreaElement ? [active.selectionStart, active.selectionEnd] : undefined;
  const scrolls = [...document.querySelectorAll<HTMLElement>("[data-sk]")].map((e) => [e.dataset.sk!, e.scrollTop, e.scrollLeft] as const);
  renderPage();
  for (const [k, top, left] of scrolls) {
    const e = document.querySelector<HTMLElement>(`[data-sk="${CSS.escape(k)}"]`);
    if (e) (e.scrollTop = top), (e.scrollLeft = left);
  }
  if (fk) {
    const e = document.querySelector<HTMLTextAreaElement>(`[data-fk="${CSS.escape(fk)}"]`);
    e?.focus({ preventScroll: true });
    if (e && sel) e.setSelectionRange(sel[0], sel[1]);
  }
}

function renderPage() {
  const dsList: DatasetEntry[] = [...S.datasets, { name: "custom", title: CUSTOM.title, description: CUSTOM.description, examples: 0 }];
  const tiers = S.models.map((m) =>
    h("button", { "aria-pressed": S.tier === m.tier, disabled: S.loading, onclick: () => loadModel(m.tier), title: m.source }, m.tier, h("small", {}, `${(m.bytes / 1e6).toFixed(0)} MB, ${m.layers} layers`)),
  );
  const hasGpu = S.gpuSupported;
  const gpuToggle = h(
    "button",
    {
      type: "button",
      class: `tid-toggle${S.gpu ? " on" : ""}`,
      disabled: !hasGpu || S.loading,
      title: hasGpu ? "Experimental: run on WebGPU (reloads the model). Correct, but slower than the CPU in today's browsers." : "This browser's WebGPU lacks subgroups (or WebGPU altogether); running on CPU",
      onclick: () => {
        S.gpu = !S.gpu;
        const t = S.tier;
        S.tier = "";
        loadModel(t);
      },
    },
    S.gpu ? "WebGPU (experimental)" : "CPU",
  );
  const types = (name: string) => {
    if (name === "custom") return ["choice", "noul", "spans"];
    if (S.ds === name && S.task) return [...new Set(Object.values(S.task.questions).map((q) => q.type))];
    return [];
  };
  const t = S.task;
  app.replaceChildren(
    h(
      "header",
      { class: "top" },
      h("a", { class: "brand", href: "../" }, h("b", {}, "hunch"), h("span", {}, "playground")),
      h("div", { class: "tiers", role: "group", "aria-label": "Model tier" }, tiers, gpuToggle),
      h("div", { id: "status", class: "status", "aria-live": "polite" }),
      h("nav", {}, h("button", { type: "button", class: `tid-toggle${inspectorOn() ? " on" : ""}`, title: "Show the data-testid of every element (Alt+Shift+T). Alt+click or C copies the one under the pointer.", onclick: () => { setInspector(!inspectorOn()); render(); } }, "Test IDs"), h("a", { href: "../" }, "Docs"), h("a", { href: "https://github.com/kucukkanat/hunch" }, "GitHub")),
    ),
    h(
      "div",
      { class: "shell" },
      h(
        "aside",
        { class: "rail" },
        h("h2", {}, "Sample tasks"),
        dsList.map((d) =>
          h("button", { class: "ds", "aria-current": S.ds === d.name, onclick: () => selectDataset(d.name) }, h("strong", {}, d.title), h("p", {}, d.description), h("div", { class: "chips" }, d.examples ? h("span", { class: "chip" }, `${d.examples} rows`) : null, types(d.name).map((x) => h("span", { class: "chip" }, x)))),
        ),
      ),
      h(
        "main",
        {},
        t &&
          h(
            "div",
            {},
            h("div", { class: "head" }, h("h1", {}, t.title), h("p", {}, t.description)),
            h("div", { class: "tabs", role: "tablist" }, (["try", "data"] as const).map((k) => h("button", { role: "tab", "aria-selected": S.tab === k, onclick: () => { S.tab = k; render(); } }, { try: "Try it", data: "Data & training" }[k]))),
            S.error && h("div", { class: "error", style: { marginBottom: "12px" } }, S.error),
            S.tab === "try" ? tabTry() : tabData(),
          ),
      ),
    ),
  );
  renderStatus();
  if (S.tab === "data") renderCurves();
}

startTestIds();
boot();
