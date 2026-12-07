// ---------------------------------------------------------------------------------------------
// Copyable code generated from what is on screen in "Try it": the task's questions + the state.
// ---------------------------------------------------------------------------------------------
import type { Questions } from "hunch";
import { esc, highlightLine } from "./json";

export type Lang = "ts" | "http" | "cli";
export const LANGS: Record<Lang, string> = { ts: "TypeScript", http: "HTTP", cli: "CLI" };

export interface SnippetInput {
  taskName: string;
  questions: Questions;
  state: unknown;
  /** Model to load: a model name ("hunch-nano") or a downloaded .hunch file. */
  model: string;
  trained: boolean;
}

const str = JSON.stringify;
const IDENT = /^[A-Za-z_$][\w$]*$/;
const prop = (k: string) => (IDENT.test(k) ? k : str(k));
const pascal = (s: string) => s.replace(/(^|[^A-Za-z0-9]+)([A-Za-z0-9])/g, (_, __, c: string) => c.toUpperCase()).replace(/^[^A-Za-z_$]/, "T$&") || "MyTask";

/** A JSON value as a TS literal, indented to `pad`. */
function literal(v: unknown, pad: string): string {
  const s = JSON.stringify(v, null, 2);
  return s.replace(/\n/g, `\n${pad}`).replace(/"([A-Za-z_$][\w$]*)":/g, "$1:");
}

function record(r: Record<string, unknown>, pad: string): string {
  const inner = Object.entries(r).map(([k, v]) => `${pad}  ${prop(k)}: ${str(v)},`);
  return `{\n${inner.join("\n")}\n${pad}}`;
}

function question(q: Questions[string], pad: string): string {
  const ins = str(q.instructions ?? "");
  switch (q.type) {
    case "noul":
      return q.criteria ? `q.noul(${ins}, ${record(q.criteria, pad)})` : `q.noul(${ins})`;
    case "choice":
      return `q.choice(${ins}, ${record(q.criteria, pad)})`;
    case "score":
      return `q.score(${ins}, [\n${(q.criteria as readonly string[]).map((l) => `${pad}  ${str(l)},`).join("\n")}\n${pad}])`;
    case "spans":
      return `q.spans(${ins}, ${record(q.criteria, pad)}${q.threshold !== undefined ? `, { threshold: ${q.threshold} }` : ""})`;
    default:
      return literal(q, pad);
  }
}

function readAnswer(name: string, q: Questions[string], v: string): string {
  const a = `${v}.${IDENT.test(name) ? name : `[${str(name)}]`}`;
  switch (q.type) {
    case "noul": return `console.log(${a}.noul);         // probability of "true"`;
    case "choice": return `console.log(${a}.choice, ${a}.probabilities);`;
    case "score": return `console.log(${a}.score, ${a}.confidence); // 0 = lowest level`;
    case "spans": return `console.log(${a}.spans.map((s) => [s.label, s.text]));`;
    default: return `console.log(${a});`;
  }
}

function typescript(i: SnippetInput): string {
  const T = pascal(i.taskName);
  const qs = Object.entries(i.questions).map(([k, q]) => `  ${prop(k)}: ${question(q, "  ")},`).join("\n");
  const model = i.trained ? `./${i.model}` : i.model;
  return [
    `import { hunch, q } from "hunch";`,
    ``,
    `const ${T} = hunch.task({`,
    qs,
    `}, ${str(i.taskName)});`,
    ``,
    i.trained ? `// The model you trained and downloaded from the playground` : `// Download it once into ~/.cache/hunch (see the install guide)`,
    `const model = await hunch.load(${str(model)});`,
    ``,
    `const a = await ${T}.ask(model, ${literal(i.state, "")});`,
    ``,
    ...Object.entries(i.questions).map(([k, q]) => readAnswer(k, q, "a")),
  ].join("\n");
}

function body(i: SnippetInput) {
  return JSON.stringify({ state: i.state, questions: i.questions }, null, 2);
}

/** Single-quoted for the shell. */
const sq = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`;

function http(i: SnippetInput): string {
  const model = i.trained ? `./${i.model}` : i.model;
  return [
    `# Terminal 1: serve the model on 127.0.0.1:8787`,
    `hunch serve ${model}`,
    ``,
    `# Terminal 2`,
    `curl -s http://127.0.0.1:8787/v1/decisions \\`,
    `  -H 'content-type: application/json' \\`,
    `  -d ${sq(body(i)).replace(/\n/g, "\n  ")}`,
  ].join("\n");
}

function cli(i: SnippetInput): string {
  return [`cat > req.json <<'JSON'`, body(i), `JSON`, ``, `hunch decide ${i.trained ? `./${i.model}` : i.model} req.json`].join("\n");
}

export function snippet(lang: Lang, i: SnippetInput): string {
  return lang === "ts" ? typescript(i) : lang === "http" ? http(i) : cli(i);
}

// ---------------------------------------------------------------------------------------------
// a small highlighter for the snippets (TS and shell)
// ---------------------------------------------------------------------------------------------
const TS_TOK = /(\/\/[^\n]*)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\]|\\.)*`)|\b(import|from|const|await|true|false|null)\b|(-?\b\d+(?:\.\d+)?\b)|\b([A-Za-z_$][\w$]*)(?=\s*:)|\b(hunch|q|console)\b/g;
function paint(text: string, re: RegExp, classify: (m: RegExpExecArray) => [string, string][]): string {
  let out = "";
  let at = 0;
  re.lastIndex = 0;
  for (let m; (m = re.exec(text)); ) {
    if (!m[0].length) {
      re.lastIndex++;
      continue;
    }
    out += esc(text.slice(at, m.index));
    for (const [cls, s] of classify(m)) out += cls ? `<span class="${cls}">${esc(s)}</span>` : esc(s);
    at = m.index + m[0].length;
  }
  return out + esc(text.slice(at));
}

export function highlightSnippet(lang: Lang, text: string): string {
  if (lang === "ts")
    return paint(text, TS_TOK, (m) => [[m[1] ? "c-com" : m[2] ? "j-str" : m[3] ? "c-kw" : m[4] ? "j-num" : m[5] ? "j-key" : "c-fn", m[0]]]);
  // Shell: comments, commands and flags; the JSON body gets the JSON colors.
  return text
    .split("\n")
    .map((line) => {
      if (/^\s*#/.test(line)) return `<span class="c-com">${esc(line)}</span>`;
      const d = /^(\s*-d ')(.*)$/.exec(line);
      if (d) return `<span class="c-kw">${esc(d[1].slice(0, -1))}</span>'${highlightLine(d[2])}`;
      if (/^\s*[{}\[\]"]/.test(line)) return highlightLine(line);
      return line
        .split(/(\s+)/)
        .map((w, k) => (k === 0 && /^(hunch|curl|cat)$/.test(w) ? `<span class="c-fn">${w}</span>` : /^-{1,2}[A-Za-z]/.test(w) ? `<span class="c-kw">${esc(w)}</span>` : esc(w)))
        .join("");
    })
    .join("\n");
}
