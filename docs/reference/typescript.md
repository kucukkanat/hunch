# TypeScript API

Every example is a complete program: save it as `example.ts` and run `bun example.ts` after the one-time [install](../guide/install). Outputs shown are real, from `hunch-small` unless the example loads another tier.

```ts
import { hunch, q, HunchError } from "hunch";
```

## Questions

### `q.noul(instructions, criteria?)`

A yes/no question. The answer's `noul` is the probability of yes.

```ts
import { hunch, q } from "hunch";

const Urgent = hunch.task({
  urgent: q.noul("Does this need a reply within the hour?", {
    true: "The customer is blocked or losing money",
    false: "A question or minor issue",
  }),
});

const model = await hunch.load("hunch-small");
const a = await Urgent.ask(model, "Our checkout has been down for an hour and we are losing sales");
console.log(a.urgent);
```
```text
{ type: "noul", noul: 0.9978 }
```

Criteria are optional, but zero-shot they make the difference between a guess and an answer: see [Writing good criteria](../guide/questions#writing-good-criteria).

### `q.choice(instructions, options)`

Pick one option. Option names become a literal union type.

```ts
import { hunch, q } from "hunch";

const Route = hunch.task({
  team: q.choice("Which team owns this ticket?", {
    payments: "Charges, refunds, invoices",
    shipping: "Parcels, tracking, delivery",
    account: "Login, password, profile",
  }),
});

const model = await hunch.load("hunch-small");
const a = await Route.ask(model, "I reset my password three times and still cannot log in");

const team: "payments" | "shipping" | "account" = a.team.choice;
console.log(team);
console.log(a.team);
```
```text
account
{
  type: "choice",
  choice: "account",
  probabilities: { payments: 0.0003, shipping: 0.0001, account: 0.9996 },
  confidence: 0.9992,
}
```

### `q.score(instructions, levels)`

An ordered scale. `score` is the probability-weighted position (0 = first level), so it can fall between levels.

```ts
import { hunch, q } from "hunch";

const Severity = hunch.task({
  severity: q.score("How severe is the impact?", [
    "Cosmetic or a question",
    "Degraded with a workaround",
    "Customer is blocked",
    "Outage or data loss",
  ]),
});

const model = await hunch.load("hunch-small");
const a = await Severity.ask(model, "The whole website shows error 500 for our entire team");

console.log(a.severity.score);
console.log(a.severity.probabilities);
console.log(a.severity.legend[String(Math.round(a.severity.score))]);

// tail risk: page someone when "blocked or worse" is likely
const pBlocked = a.severity.probabilities["2"] + a.severity.probabilities["3"];
if (pBlocked > 0.5) console.log(`page on-call (P = ${pBlocked.toFixed(2)})`);
```
```text
2.7049
{ "0": 0.0042, "1": 0.1146, "2": 0.0533, "3": 0.8279 }
Outage or data loss
page on-call (P = 0.88)
```

### `q.spans(instructions, labels, { threshold? })`

Extract entities. Spans are flat (no overlaps), at most 8 words, and `start`/`end` are JS string offsets. Zero-shot extraction is experimental, so this example trains first (about a minute):

```ts
import { hunch, q } from "hunch";

const Invoice = hunch.task({
  entities: q.spans("Extract the invoice fields", {
    vendor: "The company that issued the invoice",
    customer: "The company or person being billed",
    invoice_number: "Invoice or receipt identifier",
    date: "Invoice date",
    amount: "Total amount with currency",
  }),
}, "invoices");

const url = "https://kucukkanat.com/hunch/playground/datasets/invoice-entities/data.jsonl";
const rows = (await (await fetch(url)).text()).trim().split("\n").map((l) => JSON.parse(l)).slice(0, 200);
const tuned = await hunch.train({ base: "hunch-nano", task: Invoice, data: rows });
console.log("span F1", tuned.report.metrics.entities.f1);

const text = "Invoice INV-2231 from Northwind Traders to Delta Bakery, dated 3 March 2026. Total due: €1,240.50.";
const a = await Invoice.ask(tuned, text);
for (const s of a.entities.spans) {
  console.log(s.label.padEnd(15), JSON.stringify(text.slice(s.start, s.end)), s.probability);
}
```
```text
span F1 0.9509
invoice_number  "INV-2231" 0.9912
vendor          "Northwind Traders" 0.9863
customer        "Delta Bakery" 0.9986
date            "3 March 2026" 0.9888
amount          "€1,240.50" 0.9988
```

Lower `threshold` (default 0.5) to trade precision for recall: `q.spans("…", labels, { threshold: 0.3 })`.

## Tasks

### `hunch.task(questions, name?)`

Groups questions into a `Task`. The name is what the task is stored under when trained (default `"task"`). `extra` is reserved.

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  urgent: q.noul("Does this need a reply within the hour?"),
}, "triage");

console.log(Triage.name);                     // "triage"
console.log(Object.keys(Triage.questions));   // [ "team", "urgent" ]
console.log(Triage.named("triage-v2").name);  // same questions, new name

try {
  hunch.task({ extra: q.noul("?") });
} catch (e) {
  console.log((e as { code: string }).code);  // INVALID_REQUEST
}
```

### `task.ask(model, state, { strict?, log? })`

Typed answers, plus call metadata under `extra`. The state can be a string or any JSON value.

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  urgent: q.noul("Does this need a reply within the hour?"),
}, "triage");

const model = await hunch.load("hunch-small");
const r = await Triage.ask(model, {
  subject: "Refund not received",
  body: "It has been 12 days since I returned the lamp",
});

console.log(r.team.choice, r.urgent.noul);
console.log(r.extra.id, r.extra.warnings, r.extra.usage);
console.log(Object.keys(r.extra.response)); // the raw Jev response
```
```text
payments 0.4129
dec-… [] { input_tokens: 20, output_tokens: 0, cost: 0 }
[ "id", "model", "provider", "answers", "usage" ]
```

`strict: true` turns a zero-shot fallback into an error (see [`hunch.train`](#hunch-train-config)). `log` records the call for the [feedback loop](#hunch-feedback-store).

### `task.askBatch(model, states, opts?)`

Same as `ask` over many states, with one encoder pass per batch. Much faster than a loop.

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
});

const model = await hunch.load("hunch-small");
const states = Array.from({ length: 100 }, (_, i) => (i % 2 ? `Parcel ${i} never arrived` : `Charged twice for order ${i}`));

let t = performance.now();
for (const s of states) await Triage.ask(model, s);
console.log(`loop:  ${(performance.now() - t).toFixed(0)} ms`);

t = performance.now();
const rs = await Triage.askBatch(model, states);
console.log(`batch: ${(performance.now() - t).toFixed(0)} ms`);
console.log(rs.slice(0, 4).map((r) => r.team.choice));
```

## Models

### `hunch.load(source)`

Accepts a model name, a file path, or bytes. Names resolve to `$HUNCH_HOME/<name>.hunch` (default `~/.cache/hunch`). Nothing is ever downloaded.

```ts
import { hunch } from "hunch";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";

const dir = process.env.HUNCH_HOME ?? `${homedir()}/.cache/hunch`;

const byName = await hunch.load("hunch-small");
const byPath = await hunch.load(`${dir}/hunch-small.hunch`);
const byBytes = await hunch.load(await readFile(`${dir}/hunch-small.hunch`)); // what browsers do, with fetch()
console.log(byName.name, byPath.name, byBytes.name);

try {
  await hunch.load("does-not-exist");
} catch (e) {
  console.log((e as { code: string; message: string }).code, (e as Error).message);
}
```
```text
hunch-small hunch-small hunch-small
IO_ERROR model not found at /home/you/.cache/hunch/does-not-exist.hunch (download it once, Hunch never fetches models itself)
```

### `model.info`

```ts
import { hunch } from "hunch";

const model = await hunch.load("hunch-small");
console.log(model.info);
```
```text
{
  name: "hunch-small",
  tier: "small",
  source: "BAAI/bge-small-en-v1.5",
  source_license: "MIT",
  hidden: 384,
  layers: 12,
  max_tokens: 512,
  quant: "int8",
  span_head: true,
  zero_shot: { scale: 30, noul_scale: 30 },
  tasks: {},
  base_id: "hunch-small@bbddccb7d85cc5e6",
}
```

### `model.decide(request)`

The untyped, Jev-compatible call: it takes and returns exactly what `POST /v1/decisions` does. Use it when questions come from config or a database rather than code.

```ts
import { hunch } from "hunch";

const model = await hunch.load("hunch-small");
const res = await model.decide({
  state: "Where is my parcel?",
  questions: {
    team: { type: "choice", instructions: "Which team?", criteria: { payments: "Charges", shipping: "Parcels" } },
  },
});
console.log(JSON.stringify(res, null, 2));
```
```json
{
  "id": "dec-…",
  "model": "hunch-small",
  "provider": "hunch",
  "answers": {
    "team": { "type": "choice", "choice": "shipping", "probabilities": { "payments": 0.0004, "shipping": 0.9996 }, "confidence": 0.9992 }
  },
  "usage": { "input_tokens": 7, "output_tokens": 0, "cost": 0 }
}
```

Pin a trained task with `task: "triage"`, and fail on untrained questions with `strict: true`.

### `model.decideBatch(states, request)`

```ts
import { hunch } from "hunch";

const model = await hunch.load("hunch-small");
const out = await model.decideBatch(["Charged twice", "Parcel lost"], {
  questions: {
    team: { type: "choice", instructions: "Which team?", criteria: { payments: "Charges", shipping: "Parcels" } },
  },
});
console.log(out.map((r) => (r.answers.team as { choice: string }).choice)); // [ "payments", "shipping" ]
```

### `model.evaluate(questions, rows, { zeroShot? })`

Metrics per question on labeled rows, using trained heads when the model has them. `zeroShot: true` ignores them, which gives you a baseline.

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
});
const rows = [
  { state: "Charged twice for my order", answers: { team: "payments" } },
  { state: "Parcel arrived damaged", answers: { team: "shipping" } },
  { state: "Refund still missing", answers: { team: "payments" } },
  { state: "Where is my package?", answers: { team: "shipping" } },
];

const model = await hunch.load("hunch-small");
const m = await model.evaluate(Triage.questions, rows, { zeroShot: true });
console.log(m.team);
```
```text
{
  n: 4,
  accuracy: 1,
  macro_f1: 1,
  ece: 0.0211,
  classes: [ "payments", "shipping" ],
  confusion: [ [ 2, 0 ], [ 0, 2 ] ],
}
```

Span questions report `precision`, `recall` and `f1` instead.

### `model.toBytes()`, `model.save(path)`, `model.clone()`, `model.removeTask(name)`

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
}, "triage");
const data = [
  { state: "Card declined", answers: { team: "payments" } },
  { state: "Charged twice", answers: { team: "payments" } },
  { state: "Parcel lost", answers: { team: "shipping" } },
  { state: "Box arrived crushed", answers: { team: "shipping" } },
];
const tuned = await hunch.train({ base: "hunch-nano", task: Triage, data, validation: 0 });

const bytes = tuned.toBytes();             // Uint8Array, e.g. to upload or store in a database
console.log(bytes.length, "bytes");
await tuned.save("triage.hunch");          // Bun/Node

const reloaded = await hunch.load("./triage.hunch");
console.log(Object.keys(reloaded.info.tasks)); // [ "triage" ]

const copy = await tuned.clone();
copy.removeTask("triage");
console.log(Object.keys(copy.info.tasks), Object.keys(tuned.info.tasks)); // [] [ "triage" ]
```

In a browser, offer the bytes as a download:

<!-- docs-test: skip runs in a browser -->
```ts
import { hunch } from "hunch";

const model = await hunch.load(new Uint8Array(await (await fetch("/models/hunch-nano.hunch")).arrayBuffer()));
const url = URL.createObjectURL(new Blob([model.toBytes()]));
Object.assign(document.createElement("a"), { href: url, download: "model.hunch" }).click();
```

### `hunch.init(wasm?)`

Loading the WASM core is automatic. Call `init` before anything else only when `hunch_bg.wasm` is served from somewhere unusual:

<!-- docs-test: skip runs in a browser -->
```ts
import { hunch } from "hunch";

await hunch.init("/static/wasm/hunch_bg.wasm"); // a URL, a Response, or the bytes
const model = await hunch.load(new Uint8Array(await (await fetch("/static/models/hunch-nano.hunch")).arrayBuffer()));
console.log(model.name);
```

## Training

### `hunch.train(config)`

Trains a task on a **copy** of `base` and returns it with a `report`. Rows may label any subset of the questions.

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  urgent: q.noul("Does this need a reply within the hour?"),
}, "triage");

const data = [
  ["My card was declined at checkout", "payments", true], ["I was charged twice", "payments", false],
  ["Refund not received after 3 weeks", "payments", false], ["Invoice shows the wrong amount", "payments", false],
  ["Subscription renewed after I cancelled", "payments", true], ["Payment stuck on pending, cannot order", "payments", true],
  ["Package never arrived", "shipping", true], ["Wrong item in the box", "shipping", false],
  ["Tracking not updating", "shipping", false], ["Can I change my delivery address?", "shipping", false],
  ["Parcel arrived crushed", "shipping", false], ["Courier lost my order, I need it today", "shipping", true],
].map(([state, team, urgent]) => ({ state: state as string, answers: { team: team as string, urgent: urgent as boolean } }));

const tuned = await hunch.train({
  base: "hunch-nano",  // name, path, bytes or Model (never modified)
  task: Triage,
  data,
  epochs: 30,
  validation: 0.25,
  seed: 7,
  onProgress: (p) => p.question !== "(encoding)" && p.epoch % 10 === 0 && console.log(p.question, p.epoch, p.loss.toFixed(4)),
});
console.log(tuned.report.train_examples, "train /", tuned.report.validation_examples, "validation");
console.log("urgent", tuned.report.zero_shot.urgent.accuracy, "->", tuned.report.metrics.urgent.accuracy);

// questions outside the trained task still work, with a warning
const Wider = hunch.task({ ...Triage.questions, mood: q.choice("Mood?", { calm: "Neutral tone", angry: "Upset" }) });
console.log((await Wider.ask(tuned, "Charged twice!!")).extra.warnings);

// or throw with strict
try {
  await Wider.ask(tuned, "Charged twice!!", { strict: true });
} catch (e) {
  console.log((e as { code: string }).code); // ZERO_SHOT_FALLBACK
}
```

Options: `base`, `task`, `name`, `data`, `teacher`, `unlabeled`, `teacherOptions`, `epochs` (30), `lr` (0.005), `batchSize` (32), `validation` (0.2), `seed` (42), `spanEpochs` (12), `onProgress`. Label formats: [Training › Labels](../guide/training#labels).

## Teachers

### `hunch.teacher.openai(config)` / `hunch.teacher.anthropic(config)`

Config: `baseURL`, `model`, `apiKey?`, `allowNetwork?`, `headers?`, `fetch?`. Non-localhost URLs need `allowNetwork: true`.

```ts
import { hunch } from "hunch";

const local = [
  hunch.teacher.openai({ baseURL: "http://localhost:11434/v1", model: "qwen3:14b" }),           // Ollama
  hunch.teacher.openai({ baseURL: "http://127.0.0.1:8080/v1", model: "local" }),                // llama.cpp server
  hunch.teacher.openai({ baseURL: "http://localhost:1234/v1", model: "qwen2.5-7b-instruct" }),  // LM Studio
];
console.log(local.map((t) => t.name));

try {
  hunch.teacher.anthropic({ baseURL: "https://api.anthropic.com", model: "claude-sonnet-5-5" });
} catch (e) {
  console.log((e as { code: string }).code); // NETWORK_DISABLED
}

const remote = hunch.teacher.anthropic({
  baseURL: "https://api.anthropic.com",
  model: "claude-sonnet-5-5",
  apiKey: process.env.ANTHROPIC_API_KEY,
  allowNetwork: true,
});
console.log(remote.name);
```

`fetch` lets you test teacher code without any LLM. This fake answers "payments" 80% of the time:

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({ team: q.choice("Which team?", { payments: "Charges", shipping: "Parcels" }) });

let calls = 0;
const fake = hunch.teacher.openai({
  baseURL: "http://localhost:11434/v1",
  model: "fake",
  fetch: (async () => {
    const team = calls++ % 5 === 4 ? "shipping" : "payments";
    return new Response(JSON.stringify({ choices: [{ message: { content: JSON.stringify({ team }) } }] }));
  }) as unknown as typeof fetch,
});

const rows = await hunch.distill(fake, Triage.questions, ["Refund missing"], { samples: 5, concurrency: 1 });
console.log(JSON.stringify(rows[0].answers)); // {"team":{"probabilities":{"payments":0.8,"shipping":0.2}}}
```

### `hunch.distill(teacher, questions, states, options?)`

Labels states with a teacher and returns training rows. Needs a running teacher; this uses [Ollama](../guide/teachers#distilling-from-an-llm).

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  urgent: q.noul("Does this need a reply within the hour?"),
});
const teacher = hunch.teacher.openai({ baseURL: "http://localhost:11434/v1", model: "qwen3:14b" });

const rows = await hunch.distill(teacher, Triage.questions, ["Refund missing", "Charged twice"], {
  samples: 5,                       // soft labels from 5 samples each
  concurrency: 4,
  cache: "./labels.jsonl",          // or a Map
  onLabel: (done, total) => console.log(`${done}/${total}`),
});
console.log(JSON.stringify(rows, null, 2));
```

## Feedback

### `hunch.feedback(store)`

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  urgent: q.noul("Does this need a reply within the hour?"),
}, "triage");

const model = await hunch.load("hunch-small");
const log = hunch.feedback(hunch.stores.memory());

const r = await Triage.ask(model, "Tracking says delivered but nothing is here", { log });
await log.correct(r.extra.id, { urgent: true }); // a human fixed it

console.log(await log.records());                   // every logged call, with corrections
console.log(await log.dataset());                   // corrected calls only, corrections as labels
console.log(await log.dataset({ include: "all" })); // plus uncorrected calls, labeled with the model's answers

const retrained = await hunch.train({ base: model, task: Triage, data: await log.dataset(), validation: 0 });
console.log(Object.keys(retrained.info.tasks));     // [ "triage" ]
```

### `hunch.stores.*`

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({ team: q.choice("Which team?", { payments: "Charges", shipping: "Parcels" }) }, "triage");
const model = await hunch.load("hunch-nano");

const stores = {
  memory: hunch.stores.memory(),                   // in-process, for tests
  file: hunch.stores.file("./feedback.jsonl"),     // append-only JSONL (Bun/Node)
  sqlite: await hunch.stores.sqlite("./feedback.db"), // bun:sqlite (Bun only)
};

for (const [name, store] of Object.entries(stores)) {
  const log = hunch.feedback(store);
  const r = await Triage.ask(model, "Charged twice", { log });
  await log.correct(r.extra.id, { team: "payments" });
  console.log(name, (await log.dataset()).length, "corrected rows");
}
```

For your own backend, implement `FeedbackStore` (`put`, `get`, `all`): see [Feedback loop](../guide/teachers#feedback-loop).

## Schema bridge

### `hunch.schema.fromQuestions(questions)` / `hunch.schema.toQuestions(schema)`

The compilation teachers use, exposed so you can call any structured-output API yourself.

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  urgent: q.noul("Does this need a reply within the hour?"),
});

const schema = await hunch.schema.fromQuestions(Triage.questions);
console.log(JSON.stringify(schema, null, 2));

const questions = await hunch.schema.toQuestions(schema);
console.log(JSON.stringify(questions, null, 2));
```
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["team", "urgent"],
  "properties": {
    "team": { "type": "string", "enum": ["payments", "shipping"],
              "description": "Which team owns it?\n- payments: Charges and refunds\n- shipping: Parcels and delivery" },
    "urgent": { "type": "boolean", "description": "Does this need a reply within the hour?" }
  }
}
```

## Errors

Every failure is a `HunchError` with a stable `code`:

```ts
import { hunch, HunchError } from "hunch";

const model = await hunch.load("hunch-small");
try {
  await model.decide({
    state: "x",
    questions: { t: { type: "choice", instructions: "?", criteria: { only: "one" } } },
  });
} catch (e) {
  if (e instanceof HunchError) {
    console.log(e.code);    // INVALID_CRITERIA
    console.log(e.message); // invalid criteria for question `t`: choice needs at least two options
  }
}
```

All codes are listed in [Errors and warnings](./errors).
