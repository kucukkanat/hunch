# TypeScript API

Every example is a complete program: save it as `example.ts` and run `bun example.ts` after the one-time [install](../guide/install).

```ts
import { hunch, q, HunchError } from "hunch";
```

## Questions

| builder | answer |
|---|---|
| `q.noul(instructions, { true?, false? }?)` | `{ type: "noul", noul }` (probability of yes) |
| `q.choice(instructions, { option: description, ... })` | `{ type: "choice", choice, probabilities, confidence }`; `choice` is typed as the union of option names |
| `q.score(instructions, [level, ...])` | `{ type: "score", score, legend, probabilities, confidence }`; `score` is the expected level, 0-based |
| `q.spans(instructions, { label: description }, { threshold? })` | `{ type: "spans", spans: [{ label, text, start, end, probability, path? }] }` |

See [questions and answers](../guide/questions) for how answers and probabilities are produced.

## Tasks

- `hunch.task(questions, name?)`: a typed task (`name` is what training stores it under, default `"task"`). `task.named(name)` renames.
- `task.ask(model, state, { strict?, log? })`: typed answers plus `extra` (`id`, `model`, `warnings`, `usage`, `response`). `log` records the call in a [feedback log](#feedback).
- `task.askBatch(model, states, opts?)`: the same for many states.

```ts
import { hunch, q } from "hunch";

const Route = hunch.task({
  team: q.choice("Which team owns this ticket?", { payments: "Charges", shipping: "Parcels", account: "Login" }),
});
const model = await hunch.load("needle-8");
const [a, b] = await Route.askBatch(model, ["I cannot log in", "Refund missing"]);
const team: "payments" | "shipping" | "account" = a.team.choice;
console.log(team, b.team.probabilities);
```

## Models

- `hunch.load(source, { gpu? })`: load bytes, an `ArrayBuffer`, a path or a name (Bun/Node). In the browser pass bytes; it runs on WebGPU where `hunch.webgpuSupported()` (default `gpu: true`), else on the CPU. Never touches the network.
- `hunch.webgpuSupported()`: whether this browser can run Hunch on WebGPU (needs the `subgroups` feature).
- `model.info`: `{ name, architecture, layers, depth, tasks, adapter, decode, bytes, device }`.
- `model.gpu`: running on WebGPU.
- `model.setDecode({ depth?, think? })`: answer with fewer layers, or let the model reason first.
- `model.decide(request)` / `model.decideBatch(states, request)`: raw Jev calls.
- `model.call(query, tools, { system?, think?, maxCalls?, requireCall? })`: [tool calling](../guide/tools); returns `{ calls, reasoning, confidence, choices, usage }`.
- `model.embed(texts)`: 3072-dimensional unit vectors.
- `model.evaluate(questions, rows)`: metrics per question with the model as it is.
- `model.toBytes()`, `model.save(path)`, `model.clone()`.
- `hunch.init(wasm?)`: initialise the WebAssembly engine from a custom location (called automatically).

```ts
import { hunch } from "hunch";

const model = await hunch.load("needle-4");
console.log(model.info.layers, model.info.device);
model.setDecode({ depth: 2 });
const r = await model.decide({ state: "Card declined", questions: { team: { type: "choice", instructions: "Which team?", criteria: { payments: "Money", shipping: "Parcels" } } } });
console.log(r.answers.team, r.usage);
```

## Training

`hunch.train({ base, task, data?, teacher?, unlabeled?, teacherOptions?, name?, ...options })` copies `base` (a model, path, name or bytes), labels `unlabeled` with `teacher` if given (human labels in `data` win), and trains a LoRA adapter. Returns the trained model with a `report`: `{ task, train_examples, validation_examples, skipped, metrics, zero_shot, epoch_loss, history, seconds }`.

Options: `steps` (300 optimizer steps), `epochs` (default: enough passes for `steps`), `lr` (2e-3), `batchSize` (8), `validation` (0.2), `seed`, `rank` (16), `depth`, `skipBaseline`, `onProgress(p)` with `p = { step, total, epoch, epochs, loss }` (return `false` to stop). See [training](../guide/training).

## Teachers

- `hunch.teacher.openai({ baseURL, model, apiKey?, allowNetwork?, headers?, fetch? })` and `hunch.teacher.anthropic(...)`: LLM teachers over the two common HTTP dialects. Non-localhost URLs need `allowNetwork: true`.
- `hunch.distill(teacher, questions, states, { samples?, concurrency?, cache?, onLabel? })`: label states; `samples > 1` gives soft labels.
- `hunch.generate(teacher, questions, { count?, batch?, description?, onInvent?, ...distillOptions })`: invent inputs, then label them.

See [teachers and feedback](../guide/teachers).

## Feedback

### `hunch.feedback(store)`

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  urgent: q.noul("Does this need a reply within the hour?"),
}, "triage");

const model = await hunch.load("needle-8");
const log = hunch.feedback(hunch.stores.memory());

const r = await Triage.ask(model, "Tracking says delivered but nothing is here", { log });
await log.correct(r.extra.id, { urgent: true }); // a human fixed it

console.log(await log.records());                   // every logged call, with corrections
console.log(await log.dataset());                   // corrected calls only, corrections as labels
console.log(await log.dataset({ include: "all" })); // plus uncorrected calls, labeled with the model's answers

const retrained = await hunch.train({ base: model, task: Triage, data: await log.dataset(), validation: 0, steps: 20 }); // quick demo; default 300
console.log(Object.keys(retrained.info.tasks));     // [ "triage" ]
```

### `hunch.stores.*`

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({ team: q.choice("Which team?", { payments: "Charges", shipping: "Parcels" }) }, "triage");
const model = await hunch.load("needle-4");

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

const model = await hunch.load("needle-8");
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
