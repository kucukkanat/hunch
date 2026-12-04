# TypeScript API

```ts
import { hunch, q, HunchError } from "hunch";
```

Outputs on this page are real, from `hunch-small` unless noted. Numbers will differ slightly between tiers.

## Questions

### `q.noul(instructions, criteria?)`

A yes/no question. The answer's `noul` is the probability of yes.

```ts
const Urgent = hunch.task({
  urgent: q.noul("Does this need a reply within the hour?", {
    true: "The customer is blocked or losing money",
    false: "A question or minor issue",
  }),
});

const a = await Urgent.ask(model, "Our checkout has been down for an hour and we are losing sales");
a.urgent; // { type: "noul", noul: 0.9978 }
```

Criteria are optional, but they make a large difference zero-shot. Without them the model only has the instructions to go on:

```ts
const Refund = hunch.task({ refund: q.noul("Is the customer asking for a refund?") });
(await Refund.ask(model, "I want my money back for the broken chair")).refund;
// { type: "noul", noul: 0.4756 }   torn: add criteria, or train
```

### `q.choice(instructions, options)`

Pick one option. Option names become a literal union type.

```ts
const Route = hunch.task({
  team: q.choice("Which team owns this ticket?", {
    payments: "Charges, refunds, invoices",
    shipping: "Parcels, tracking, delivery",
    account: "Login, password, profile",
  }),
});

const a = await Route.ask(model, "I reset my password three times and still cannot log in");
a.team.choice; // "account"  (type: "payments" | "shipping" | "account")
a.team;
// {
//   type: "choice",
//   choice: "account",
//   probabilities: { payments: 0.0003, shipping: 0.0001, account: 0.9996 },
//   confidence: 0.9992
// }
```

### `q.score(instructions, levels)`

An ordered scale. `score` is the probability-weighted position (0 = first level), so it can fall between levels.

```ts
const Severity = hunch.task({
  severity: q.score("How severe is the impact?", [
    "Cosmetic or a question",
    "Degraded with a workaround",
    "Customer is blocked",
    "Outage or data loss",
  ]),
});

const a = await Severity.ask(model, "The whole website shows error 500 for our entire team");
a.severity.score;         // 2.7049
a.severity.probabilities; // { "0": 0.0042, "1": 0.1146, "2": 0.0533, "3": 0.8279 }
a.severity.legend["3"];   // "Outage or data loss"
```

Branch on `Math.round(score)` for the most likely level, or on `probabilities` when you care about tail risk (for example "page someone if P(level ≥ 2) > 0.5").

### `q.spans(instructions, labels, { threshold? })`

Extract entities. Spans are flat (no overlaps), at most 8 words, and `start`/`end` are JS string offsets.

```ts
const Invoice = hunch.task({
  entities: q.spans("Extract the invoice fields", {
    vendor: "The company that issued the invoice",
    customer: "The company or person being billed",
    invoice_number: "Invoice or receipt identifier",
    date: "Invoice date",
    amount: "Total amount with currency",
  }),
}, "invoices");

// spans need training: zero-shot extraction is experimental
const tuned = await hunch.train({ base: model, task: Invoice, data: invoiceRows });

const text = "Invoice INV-2231 from Northwind Traders to Delta Bakery, dated 3 March 2026. Total due: €1,240.50.";
const a = await Invoice.ask(tuned, text);
a.entities.spans;
// [
//   { label: "invoice_number", text: "INV-2231",          start: 8,  end: 16, probability: 0.9996 },
//   { label: "vendor",         text: "Northwind Traders", start: 22, end: 39, probability: 0.99 },
//   { label: "customer",       text: "Delta Bakery",      start: 43, end: 55, probability: 0.9987 },
//   { label: "amount",         text: "€1,240.50",         start: 88, end: 97, probability: 0.992 }
// ]
text.slice(8, 16); // "INV-2231"
```

(nano, trained on 200 rows: span F1 0.96. It missed the date here: a real miss, kept in on purpose.)

With a JSON state, each span carries the `path` of the string it was found in, and offsets index into that string:

```ts
const a = await Invoice.ask(tuned, {
  email: { subject: "Invoice INV-7731", body: "Hello Studio Moss, please find attached invoice INV-7731 ..." },
});
a.entities.spans[0];
// { label: "customer", text: "Studio Moss", start: 6, end: 17, probability: 0.9987, path: "email.body" }
```

Lower `threshold` (default 0.5) to trade precision for recall: `q.spans("...", labels, { threshold: 0.3 })`.

## Tasks

### `hunch.task(questions, name?)`

Groups questions into a `Task`. The name is what the task is stored under when trained (default `"task"`). `extra` is reserved.

```ts
const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  urgent: q.noul("Does this need a reply within the hour?"),
}, "triage");

Triage.name;      // "triage"
Triage.questions; // the Jev question objects, ready for model.decide()
Triage.named("triage-v2"); // same questions, new name
```

### `task.ask(model, state, { strict?, log? })`

Typed answers, plus call metadata under `extra`. The state can be a string or any JSON value.

```ts
const r = await Triage.ask(model, {
  subject: "Refund not received",
  body: "It has been 12 days since I returned the lamp",
});
r.team.choice;  // "payments"
r.urgent.noul;  // 0.4129
r.extra;
// {
//   id: "dec-9af12e32b7a90006",
//   model: "hunch-small",
//   warnings: [],
//   usage: { input_tokens: 20, output_tokens: 0, cost: 0 },
//   response: { ... }   // the raw Jev response
// }
```

`strict: true` turns a zero-shot fallback into an error (see [train](#hunch-train-config)). `log` records the call for the [feedback loop](#hunch-feedback-store).

### `task.askBatch(model, states, opts?)`

Same as `ask` over many states, with one encoder pass per batch. Much faster than a loop.

```ts
const rs = await Triage.askBatch(model, [
  "Card declined twice",
  "Tracking has not updated in a week",
  "Charged twice for one order",
]);
rs.map((r) => r.team.choice); // ["payments", "shipping", "payments"]
```

## Models

### `hunch.load(source)`

Accepts bytes, a file path, or a model name. Names resolve to `$HUNCH_HOME/<name>.hunch` (default `~/.cache/hunch`). Nothing is ever downloaded.

```ts
const a = await hunch.load("hunch-small");                    // ~/.cache/hunch/hunch-small.hunch
const b = await hunch.load("./models/triage.hunch");          // a path (Bun/Node)
const c = await hunch.load(new Uint8Array(await (await fetch("/models/hunch-nano.hunch")).arrayBuffer())); // browser

await hunch.load("does-not-exist");
// HunchError IO_ERROR: model not found at /root/.cache/hunch/does-not-exist.hunch
// (download it once, Hunch never fetches models itself)
```

### `model.info`

```ts
model.info;
// {
//   name: "hunch-small", tier: "small",
//   source: "BAAI/bge-small-en-v1.5", source_license: "MIT",
//   hidden: 384, layers: 12, max_tokens: 512, quant: "int8",
//   span_head: true,
//   tasks: { triage: { questions: {...}, metrics: {...}, examples: 240, method: "head" } },
//   base_id: "hunch-small@bbddccb7d85cc5e6"
// }
Object.keys(model.info.tasks); // ["triage"]
```

### `model.decide(request)`

The untyped, Jev-compatible call. Takes and returns exactly what `POST /v1/decisions` does.

```ts
const res = await model.decide({
  state: "Where is my parcel?",
  questions: {
    team: { type: "choice", instructions: "Which team?", criteria: { payments: "Charges", shipping: "Parcels" } },
  },
});
// {
//   id: "dec-66d1803112840010",
//   model: "hunch-small",
//   provider: "hunch",
//   answers: {
//     team: { type: "choice", choice: "shipping", probabilities: { payments: 0.0004, shipping: 0.9996 }, confidence: 0.9992 }
//   },
//   usage: { input_tokens: 7, output_tokens: 0, cost: 0 }
// }
```

Use it when questions come from config or a database rather than code. Pin a trained task with `task: "triage"`, and fail on untrained questions with `strict: true`.

### `model.decideBatch(states, request)`

```ts
const out = await model.decideBatch(["Charged twice", "Parcel lost"], {
  questions: { team: { type: "choice", instructions: "Which team?", criteria: { payments: "Charges", shipping: "Parcels" } } },
});
out.map((r) => r.answers.team.choice); // ["payments", "shipping"]
```

### `model.evaluate(questions, rows, { zeroShot? })`

Metrics per question on labeled rows, using trained heads when the model has them. `zeroShot: true` ignores them, which gives you a baseline.

```ts
const rows = [
  { state: "Charged twice for my order", answers: { team: "payments" } },
  { state: "Parcel arrived damaged", answers: { team: "shipping" } },
  { state: "Refund still missing", answers: { team: "payments" } },
  { state: "Where is my package?", answers: { team: "shipping" } },
];
const m = await model.evaluate({ team: Triage.questions.team }, rows, { zeroShot: true });
m.team;
// { n: 4, accuracy: 1, macro_f1: 1, ece: 0.0211, classes: ["payments", "shipping"], confusion: [[2, 0], [0, 2]] }
```

Span questions report `precision`, `recall` and `f1` instead.

### `model.toBytes()`, `model.save(path)`

```ts
const bytes = tuned.toBytes();   // Uint8Array, 35007588 bytes for small + one task
await tuned.save("triage.hunch"); // Bun/Node
```

In the browser, offer the bytes as a download:

```ts
const url = URL.createObjectURL(new Blob([tuned.toBytes()]));
Object.assign(document.createElement("a"), { href: url, download: "triage.hunch" }).click();
```

### `model.clone()`, `model.removeTask(name)`

```ts
const copy = await tuned.clone();
copy.removeTask("triage"); // true
Object.keys(copy.info.tasks);  // []
Object.keys(tuned.info.tasks); // ["triage"]  untouched
```

### `hunch.init(wasm?)`

Loading the WASM core is automatic. Call `init` first only when `hunch_bg.wasm` is served from somewhere unusual:

```ts
await hunch.init("/static/wasm/hunch_bg.wasm"); // URL, Response, or bytes
```

## Training

### `hunch.train(config)`

Trains a task on a **copy** of `base` and returns it with a `report`.

```ts
const rows = [
  { state: "My card was declined at checkout", answers: { team: "payments", urgent: true } },
  { state: "I was charged twice", answers: { team: "payments", urgent: false } },
  { state: "Package never arrived", answers: { team: "shipping", urgent: true } },
  { state: "Can I change my delivery address?", answers: { team: "shipping", urgent: false } },
  // ...
];

const tuned = await hunch.train({
  base: model,           // Model, path, name or bytes
  task: Triage,
  data: rows,
  epochs: 30,
  validation: 0.2,
  onProgress: (p) => p.question !== "(encoding)" && console.log(p.question, p.epoch, p.loss.toFixed(4)),
});

tuned.report.zero_shot.urgent.accuracy; // 0.75
tuned.report.metrics.urgent.accuracy;   // 0.9667
```

(Ticket-triage sample, 300 rows on small: `urgent` 0.75 → 0.97, `team` 0.95 → 1.00, `severity` 0.42 → 0.87.)

Rows may label any subset of the questions, and label formats are flexible:

```ts
{ state: "...", answers: { urgent: 0.8 } }                                     // soft noul
{ state: "...", answers: { team: { probabilities: { payments: 0.7, shipping: 0.3 } } } } // soft choice
{ state: "...", answers: { severity: 2 } }                                     // score level
{ state: "...", answers: { severity: 1.5 } }                                   // between levels 1 and 2
{ state: "...", answers: { entities: [{ label: "vendor", text: "Northwind Traders" }] } } // spans by text
{ state: "...", answers: { entities: [{ label: "vendor", start: 22, end: 39 }] } }       // spans by offset
```

Once a task is trained, questions that are not part of it still work but carry a warning, or throw with `strict`:

```ts
const Wider = hunch.task({ ...Triage.questions, mood: q.choice("Mood?", { calm: "", angry: "" }) });

(await Wider.ask(tuned, "Charged twice!!")).extra.warnings;
// [{ code: "ZERO_SHOT_FALLBACK", question: "mood", message: "`mood` is not part of a trained task; answered zero-shot" }]

await Wider.ask(tuned, "Charged twice!!", { strict: true });
// throws HunchError ZERO_SHOT_FALLBACK: question `mood` is not part of any trained task (strict mode)
```

Options: `epochs` (30), `lr` (0.005), `batchSize` (32), `validation` (0.2), `seed` (42), `spanEpochs` (12), `name`, `onProgress`.

## Teachers

### `hunch.teacher.openai(config)` / `hunch.teacher.anthropic(config)`

```ts
// local runtimes speak the OpenAI dialect
const ollama = hunch.teacher.openai({ baseURL: "http://localhost:11434/v1", model: "qwen3:14b" });
const llamacpp = hunch.teacher.openai({ baseURL: "http://127.0.0.1:8080/v1", model: "local" });
const lmstudio = hunch.teacher.openai({ baseURL: "http://localhost:1234/v1", model: "qwen2.5-7b-instruct" });

// remote APIs need an explicit opt-in
const claude = hunch.teacher.anthropic({
  baseURL: "https://api.anthropic.com",
  model: "claude-sonnet-5-5",
  apiKey: process.env.ANTHROPIC_API_KEY,
  allowNetwork: true,
});

hunch.teacher.anthropic({ baseURL: "https://api.anthropic.com", model: "x" });
// throws HunchError NETWORK_DISABLED
```

Config: `baseURL`, `model`, `apiKey?`, `allowNetwork?`, `headers?`, and `fetch?` (custom fetch, handy in tests).

### `hunch.distill(teacher, questions, states, options?)`

Labels states with a teacher and returns training rows. With `samples > 1` the answers become soft labels:

```ts
const rows = await hunch.distill(ollama, Triage.questions, ["Refund missing", "Charged twice"], {
  samples: 5,
  concurrency: 4,
  cache: "./.hunch/labels.jsonl",
  onLabel: (done, total) => console.log(`${done}/${total}`),
});
rows[0];
// { state: "Refund missing", answers: { team: { probabilities: { payments: 0.8, shipping: 0.2 } }, urgent: 0 } }
```

Or let `train` call it for you, with human labels taking priority for the same state:

```ts
const tuned = await hunch.train({
  base: "hunch-small", task: Triage,
  teacher: ollama, unlabeled: states, teacherOptions: { samples: 3 },
  data: handLabeled,
});
```

## Feedback

### `hunch.feedback(store)`

```ts
const log = hunch.feedback(hunch.stores.memory());

const r = await Triage.ask(tuned, "Tracking says delivered but nothing is here", { log });
await log.correct(r.extra.id, { urgent: true }); // a human fixed it

await log.records();
// [{ id: "dec-9ef12e32be750002", task: "triage", at: "...", state: "...", answers: {...}, corrections: { urgent: true } }]

await log.dataset();
// [{ state: "Tracking says delivered but nothing is here", answers: { urgent: true } }]

await log.dataset({ include: "all" }); // also uncorrected calls, labeled with the model's own answers
await log.dataset({ task: "triage" }); // one task only

const retrained = await hunch.train({ base: tuned, task: Triage, data: await log.dataset() });
```

### `hunch.stores.*`

```ts
hunch.stores.memory();                     // in-process, for tests
hunch.stores.file("./feedback.jsonl");     // append-only JSONL (Bun/Node)
await hunch.stores.sqlite("./feedback.db"); // bun:sqlite (Bun only)

// or bring your own
const redisStore: FeedbackStore = {
  put: (r) => redis.set(`hunch:${r.id}`, JSON.stringify(r)),
  get: async (id) => JSON.parse((await redis.get(`hunch:${id}`)) ?? "null") ?? undefined,
  all: async () => /* ... */ [],
};
```

## Schema bridge

### `hunch.schema.fromQuestions(questions)` / `hunch.schema.toQuestions(schema)`

The same compilation teachers use, exposed so you can call any structured-output API yourself.

```ts
const schema = await hunch.schema.fromQuestions(Triage.questions);
// {
//   type: "object", additionalProperties: false, required: ["team", "urgent"],
//   properties: {
//     team: { type: "string", enum: ["payments", "shipping"],
//             description: "Which team owns it?\n- payments: Charges and refunds\n- shipping: Parcels and delivery" },
//     urgent: { type: "boolean", description: "Does this need a reply within the hour?" }
//   }
// }

await hunch.schema.toQuestions(schema);
// { team: { type: "choice", instructions: "Which team owns it?", criteria: { payments: "Charges and refunds", shipping: "Parcels and delivery" } },
//   urgent: { type: "noul", instructions: "Does this need a reply within the hour?" } }
```

## Errors

Every failure is a `HunchError` with a stable `code`:

```ts
try {
  await model.decide({ state: "x", questions: { t: { type: "choice", instructions: "?", criteria: { only: "one" } } } });
} catch (e) {
  if (e instanceof HunchError) {
    e.code;    // "INVALID_CRITERIA"
    e.message; // "invalid criteria for question `t`: choice needs at least two options"
  }
}
```

All codes are listed in [Errors and warnings](./errors).
