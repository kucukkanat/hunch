# Teachers and feedback

## Distilling from an LLM

No labels? Let an LLM label unlabeled states, then train on its answers. Teachers speak the two common HTTP dialects, so any local runtime works.

The examples below use [Ollama](https://ollama.com) on its default port. Start it once:

<!-- docs-test: skip needs Ollama installed -->
```sh
ollama pull qwen3:14b
ollama serve   # skip if the Ollama app is already running
```

This program has the LLM label ten unlabeled tickets, then trains `needle-4` on the result:

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns this ticket?", {
    payments: "Charges, refunds, invoices, cards and subscriptions",
    shipping: "Deliveries, parcels, tracking and addresses",
    account: "Login, passwords, profile and account settings",
  }),
  urgent: q.noul("Does this ticket need a response within the hour?", {
    true: "The customer is blocked, losing money, or a production system is down",
    false: "A question, feedback or minor issue that can wait",
  }),
}, "triage");

// Unlabeled states: in practice, a few hundred real tickets.
const states = [
  "My card was declined three times at checkout",
  "I was charged twice for order 4821",
  "The refund for my returned lamp never arrived",
  "Tracking has not updated in nine days",
  "The parcel arrived but the table top is cracked",
  "Can I still change the delivery address?",
  "I reset my password and still cannot log in",
  "Please delete my account and all my data",
  "Two-factor codes never arrive by SMS",
  "Our whole team is locked out before a client demo",
];

const teacher = hunch.teacher.openai({
  baseURL: "http://localhost:11434/v1", // Ollama's OpenAI-compatible endpoint
  model: "qwen3:14b",
});

const tuned = await hunch.train({
  base: "needle-4",
  task: Triage,
  teacher,
  unlabeled: states,
  teacherOptions: {
    samples: 3,                          // 3 answers per state, averaged into soft labels
    concurrency: 2,
    cache: "./labels.jsonl",             // reruns reuse labels instead of asking again
    onLabel: (done, total) => console.log(`labeled ${done}/${total}`),
  },
  validation: 0,
  steps: 20, // a quick demo; the default is 300
});

const a = await Triage.ask(tuned, "I paid but the order still says payment pending");
console.log(a.team.choice, a.urgent.noul);
await tuned.save("triage-distilled.hunch");
```

To look at the labels before training, call `hunch.distill` yourself. It returns ordinary training rows:

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns this ticket?", {
    payments: "Charges, refunds and invoices",
    shipping: "Parcels, tracking and delivery",
  }),
}, "triage");

const teacher = hunch.teacher.openai({ baseURL: "http://localhost:11434/v1", model: "qwen3:14b" });

const rows = await hunch.distill(teacher, Triage.questions, [
  "Refund missing for two weeks",
  "Courier left my parcel at the wrong house",
], { samples: 5 });

console.log(JSON.stringify(rows, null, 2));
// [{ "state": "Refund missing for two weeks",
//    "answers": { "team": { "probabilities": { "payments": 1, "shipping": 0 } } } }, ...]
```

## Generating data from scratch

No states either? `hunch.generate` has the teacher invent realistic, varied inputs for your questions (in batches, avoiding repeats), then labels them like `distill`:

<!-- docs-test: skip needs Ollama installed -->
```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns this ticket?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
}, "triage");

const teacher = hunch.teacher.openai({ baseURL: "http://localhost:11434/v1", model: "qwen3:14b" });
const rows = await hunch.generate(teacher, Triage.questions, {
  count: 200,
  description: "Support tickets for an online furniture shop",
  onInvent: (n, total) => console.log(`invented ${n}/${total}`),
});
const tuned = await hunch.train({ base: "needle-8", task: Triage, data: rows });
console.log(tuned.report.metrics);
```

The CLI does the same: `hunch generate --task task.json --count 200 --model qwen3:14b -o data.jsonl`. Synthetic rows get a model started; mix in real, corrected examples as they arrive.

Other OpenAI-compatible local runtimes only need a different `baseURL`: llama.cpp's `llama-server` on `http://127.0.0.1:8080/v1`, LM Studio on `http://localhost:1234/v1`, vLLM on `http://localhost:8000/v1`.

### Remote teachers

Hunch is offline by default: a teacher whose `baseURL` is not localhost throws `NETWORK_DISABLED` unless you pass `allowNetwork: true`.

```ts
import { hunch } from "hunch";

try {
  hunch.teacher.anthropic({ baseURL: "https://api.anthropic.com", model: "claude-sonnet-5-5" });
} catch (e) {
  console.log((e as { code: string }).code); // NETWORK_DISABLED
}
```

With the opt-in and an API key (`ANTHROPIC_API_KEY=... bun example.ts`):

<!-- docs-test: skip needs an Anthropic API key -->
```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns this ticket?", {
    payments: "Charges, refunds and invoices",
    shipping: "Parcels, tracking and delivery",
  }),
}, "triage");

const teacher = hunch.teacher.anthropic({
  baseURL: "https://api.anthropic.com",
  model: "claude-sonnet-5-5",
  apiKey: process.env.ANTHROPIC_API_KEY,
  allowNetwork: true,
});

const rows = await hunch.distill(teacher, Triage.questions, ["Refund missing for two weeks", "Parcel left at the wrong house"]);
console.log(JSON.stringify(rows, null, 2));
```

### How distillation works

1. The task compiles to **one strict JSON Schema** (booleans for noul, enums for choice and score, `{label, text}` arrays for spans), so each state costs one call. OpenAI-style teachers get `response_format: json_schema`; Anthropic-style teachers get a forced tool call.
2. With `samples > 1` the teacher is sampled at temperature 1 and the answers are averaged into **soft labels** (for example `{ payments: 0.8, shipping: 0.2 }`), which keeps the student calibrated.
3. Span answers come back as text; Hunch locates each in the state and drops the ones it cannot find.
4. `cache` keeps labels across runs (a `Map`, or a JSONL path on Bun/Node).

Human labels passed in `data` win over teacher labels for the same state:

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns this ticket?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
}, "triage");

const tuned = await hunch.train({
  base: "needle-4",
  task: Triage,
  teacher: hunch.teacher.openai({ baseURL: "http://localhost:11434/v1", model: "qwen3:14b" }),
  unlabeled: ["Invoice is wrong", "Box arrived crushed", "Where is my refund?"],
  data: [{ state: "Where is my refund?", answers: { team: "payments" } }], // overrides the teacher for this state
  validation: 0,
  steps: 20, // a quick demo; the default is 300
});
console.log(tuned.report.train_examples); // 3: the human label replaced the teacher's
```

### From the CLI

```sh
cat > task.json <<'JSON'
{ "name": "triage", "questions": {
  "team": { "type": "choice", "instructions": "Which team owns this ticket?",
            "criteria": { "payments": "Charges, refunds and invoices", "shipping": "Parcels, tracking and delivery" } } } }
JSON
printf '%s\n' '"My card was declined"' '"Parcel never arrived"' '{"subject":"Refund","body":"Still waiting for my money"}' > states.jsonl

hunch distill --task task.json --unlabeled states.jsonl \
  --teacher openai --base-url http://localhost:11434/v1 --model qwen3:14b --samples 3 -o labeled.jsonl
hunch train needle-4 --task task.json --data labeled.jsonl --validation 0 --steps 20 -o triage.hunch   # quick demo; default 300 steps
```

You can also point a teacher at another `hunch serve`: its OpenAI and Anthropic routes accept exactly the schema teachers send (see [Hunch as a teacher](../reference/http#hunch-as-a-teacher)).

## Feedback loop

Log production calls, correct the wrong ones, retrain on the corrections. Everything stays local.

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns this ticket?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  urgent: q.noul("Does this need a reply within the hour?"),
}, "triage");

const model = await hunch.load("needle-4");
const log = hunch.feedback(await hunch.stores.sqlite("feedback.db")); // Bun; use hunch.stores.file("feedback.jsonl") on Node

// 1. production: every call is logged with its id
const incoming = ["Tracking says delivered but nothing is here", "I was charged twice", "Box arrived crushed"];
const results = await Triage.askBatch(model, incoming, { log });
for (const r of results) console.log(r.extra.id, r.team.choice, r.urgent.noul);

// 2. a reviewer corrects what the model got wrong
await log.correct(results[0].extra.id, { team: "shipping", urgent: true });
await log.correct(results[2].extra.id, { team: "shipping" });

// 3. retrain on the corrections (corrections override model answers and teacher labels)
const data = await log.dataset({ task: "triage" });
console.log(data);
const retrained = await hunch.train({ base: model, task: Triage, data, validation: 0, steps: 20 }); // quick demo; default 300
await retrained.save("triage-v2.hunch");
```

`dataset()` returns only corrected calls by default, with the corrections as labels. `dataset({ include: "all" })` also returns uncorrected calls, labeled with the model's own answers (useful for self-training, risky for drift).

Stores are local: `hunch.stores.memory()`, `hunch.stores.file(path)` (JSONL) or `hunch.stores.sqlite(path)` (Bun). For anything else, implement the three-method `FeedbackStore` interface:

```ts
import { hunch, q, type FeedbackRecord, type FeedbackStore } from "hunch";

// A store backed by a Map that also counts writes; swap the Map for Redis, Postgres, ...
const records = new Map<string, FeedbackRecord>();
let writes = 0;
const store: FeedbackStore = {
  put: (r) => { records.set(r.id, r); writes++; },
  get: (id) => records.get(id),
  all: () => [...records.values()],
};

const Triage = hunch.task({ team: q.choice("Which team?", { payments: "Charges", shipping: "Parcels" }) }, "triage");
const log = hunch.feedback(store);
const r = await Triage.ask(await hunch.load("needle-4"), "Charged twice", { log });
await log.correct(r.extra.id, { team: "payments" });
console.log(writes, await log.dataset());
```
