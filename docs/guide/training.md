# Training

Training never touches the encoder. Hunch runs each example through the frozen encoder once, then trains small heads on the cached features. That keeps training fast enough for a browser tab, and each task you add to a bundle stays small (tens of KB per question).

This program trains all three ticket-triage questions on 300 sample rows and compares them with zero-shot:

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  urgent: q.noul("Does this ticket need a response within the hour?", {
    true: "The customer is blocked, losing money, or a production system is down",
    false: "A question, feedback or minor issue that can wait",
  }),
  team: q.choice("Which team owns this ticket?", {
    payments: "Charges, refunds, invoices, cards and subscriptions",
    shipping: "Deliveries, parcels, tracking and addresses",
    account: "Login, passwords, profile and account settings",
    technical: "Bugs, crashes, errors, outages and the API",
  }),
  severity: q.score("How severe is the impact on the customer?", [
    "Cosmetic issue or a question",
    "Degraded experience with a workaround",
    "Customer is blocked",
    "Outage or data loss",
  ]),
}, "triage");

const url = "https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl";
const rows = (await (await fetch(url)).text()).trim().split("\n").map((l) => JSON.parse(l)).slice(0, 300);

const tuned = await hunch.train({
  base: "hunch-nano",   // a model name, a path, bytes, or a loaded Model (never modified)
  task: Triage,         // stored in the bundle under the task's name, "triage"
  data: rows,           // [{ state, answers }]
  epochs: 30,
  validation: 0.2,      // held out for the report
  onProgress: (p) => {
    if (p.question !== "(encoding)" && p.epoch === p.epochs) console.log(`${p.question}: final loss ${p.loss.toFixed(4)}`);
  },
});

for (const name of ["urgent", "team", "severity"] as const) {
  console.log(name, "zero-shot", tuned.report.zero_shot[name].accuracy, "-> trained", tuned.report.metrics[name].accuracy);
}
await tuned.save("triage.hunch");
```

```text
urgent: final loss 0.0194
team: final loss 0.0002
severity: final loss 0.0006
urgent zero-shot 0.7333 -> trained 0.9
team zero-shot 0.9667 -> trained 1
severity zero-shot 0.4333 -> trained 0.9333
```

(nano, 240 training and 60 validation rows. Takes about 40 seconds.)

## Labels

Each row is `{ "state": ..., "answers": { question: label } }`. Rows may label only some questions.

| type | label |
|---|---|
| `noul` | `true` / `false`, or a probability `0.8` |
| `choice` | the option name, or `{ "probabilities": { ... } }` |
| `score` | the level index, a fractional index (`1.5` splits between levels) or `{ "probabilities": { ... } }` |
| `spans` | `[{ "label", "start", "end", "path"? }]` with JS string offsets, or `[{ "label", "text" }]` |

Jev-shaped answers (from logs or a teacher) are accepted too, so you can feed responses back as labels. This program uses every format in one training set:

```ts
import { hunch, q } from "hunch";

const Ticket = hunch.task({
  urgent: q.noul("Does this need a reply within the hour?"),
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  severity: q.score("How severe is it?", ["minor", "annoying", "blocking"]),
  people: q.spans("Extract people", { person: "A person's name" }),
}, "ticket");

const text = "Ana de Vries says the courier lost her parcel";
const data = [
  // plain labels
  { state: "My card was declined twice", answers: { urgent: true, team: "payments", severity: 2 } },
  // soft labels: a probability, a distribution, a level between 0 and 1
  { state: "Refund is taking a while", answers: { urgent: 0.2, team: { probabilities: { payments: 0.9, shipping: 0.1 } }, severity: 0.5 } },
  // a score label by level name
  { state: "Where is my parcel?", answers: { team: "shipping", severity: "annoying" } },
  // spans by text, and by JS offsets
  { state: text, answers: { team: "shipping", people: [{ label: "person", text: "Ana de Vries" }] } },
  { state: "Liam Jansen cannot pay", answers: { team: "payments", people: [{ label: "person", start: 0, end: 11 }] } },
  // a Jev-shaped answer, e.g. a logged response a human approved
  { state: "Parcel arrived crushed", answers: { team: { type: "choice", choice: "shipping", probabilities: { payments: 0.05, shipping: 0.95 } } } },
];

const tuned = await hunch.train({ base: "hunch-nano", task: Ticket, data, epochs: 20, validation: 0 });
console.log(Object.keys(tuned.info.tasks), tuned.report.train_examples, "rows");
```

## What gets trained

- **noul, choice, score**: a prototype classifier per question. It starts as the zero-shot head (prototypes = embedded criteria) and learns a residual projection, the prototypes, per-class biases and a temperature. Soft labels train with cross-entropy against the distribution.
- **spans**: a label-conditioned span scorer over word-level candidates (start word, end word, width), starting from the tier's generic span head when it has one. Loss is weighted binary cross-entropy.

The only `method` today is `"head"`. Encoder fine-tuning (LoRA or full) is not implemented.

## Metrics

The report evaluates the held-out split twice: zero-shot (before) and with the trained heads (after). This program prints every metric for one question, then evaluates on rows the model never saw:

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns this ticket?", {
    payments: "Charges, refunds, invoices, cards and subscriptions",
    shipping: "Deliveries, parcels, tracking and addresses",
    account: "Login, passwords, profile and account settings",
    technical: "Bugs, crashes, errors, outages and the API",
  }),
}, "triage");

const url = "https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl";
const all = (await (await fetch(url)).text()).trim().split("\n").map((l) => JSON.parse(l));
const train = all.slice(0, 300);
const holdout = all.slice(500);

const tuned = await hunch.train({ base: "hunch-nano", task: Triage, data: train });
console.log("validation", tuned.report.metrics.team);

const metrics = await tuned.evaluate(Triage.questions, holdout);
console.log("holdout accuracy", metrics.team.accuracy, "ece", metrics.team.ece);
console.log("confusion (rows = true, columns = predicted)", metrics.team.classes);
for (const row of metrics.team.confusion!) console.log(row.join("\t"));
```

| metric | questions | meaning |
|---|---|---|
| `accuracy` | noul, choice, score | top answer equals the label |
| `macro_f1` | noul, choice, score | F1 averaged over classes, so rare classes count |
| `ece` | noul, choice, score | expected calibration error (10 bins). Lower means a 0.8 really is right ~80% of the time |
| `mae` | score | mean distance between expected and labeled level |
| `precision`, `recall`, `f1` | spans | exact match on label and word boundaries |
| `confusion` | choice-like | rows are true classes, columns predicted |

On the four synthetic sample datasets (small tier, 80/20 split):

| dataset | question | zero-shot | trained |
|---|---|---|---|
| ticket triage | urgent (accuracy) | 0.67 | 0.97 |
| | team | 0.95 | 1.00 |
| | severity | 0.42 | 0.92 |
| moderation | category | 0.56 | 1.00 |
| smart-home | intent | 0.91 | 1.00 |
| | slots (span F1) | – | 1.00 |
| invoices | entities (span F1) | – | 0.98 |

The data is synthetic and template-based, so trained numbers are optimistic. Your own data will be messier.

## Using trained tasks

A bundle can hold several tasks. Each question in a request is matched to a trained head by **name and signature** (type plus option or label names). Change an option's description and the head still applies. Add or rename an option and it no longer matches: the question falls back to zero-shot with a `ZERO_SHOT_FALLBACK` warning, or an error with `strict: true`.

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
}, "triage");

const data = [
  ["Card declined at checkout", "payments"], ["Charged twice for one order", "payments"],
  ["Refund still missing after two weeks", "payments"], ["Invoice shows the wrong amount", "payments"],
  ["Subscription renewed after I cancelled", "payments"], ["Payment stuck on pending", "payments"],
  ["Parcel never arrived", "shipping"], ["Tracking stuck for a week", "shipping"],
  ["Box arrived crushed", "shipping"], ["Wrong item in my package", "shipping"],
  ["Courier lost my order", "shipping"], ["Can I change the delivery address?", "shipping"],
].map(([state, team]) => ({ state, answers: { team } }));
const tuned = await hunch.train({ base: "hunch-nano", task: Triage, data, validation: 0 });

// a question the bundle was not trained on
const Wider = hunch.task({ ...Triage.questions, mood: q.choice("How does the customer feel?", { calm: "Neutral", angry: "Upset" }) });

const a = await Wider.ask(tuned, "Charged twice!!");
console.log(a.team.choice, a.mood.choice, a.extra.warnings);

try {
  await Wider.ask(tuned, "Charged twice!!", { strict: true });
} catch (e) {
  console.log("strict:", (e as { code: string }).code);
}

// pin the task when two tasks share question names
const pinned = await tuned.decide({ task: "triage", state: "My package was never delivered", questions: Triage.questions });
console.log(pinned.answers.team);
```

## CLI

The same training from a shell, with the [CLI](./install#_3-the-cli-optional):

```sh
curl -fsSO https://kucukkanat.com/hunch/playground/datasets/ticket-triage/task.json
curl -fsS https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl > all.jsonl
head -n 300 all.jsonl > train.jsonl
tail -n 100 all.jsonl > holdout.jsonl

hunch train hunch-nano --task task.json --data train.jsonl -o triage.hunch
hunch eval triage.hunch --task task.json --data holdout.jsonl > metrics.json
hunch eval hunch-nano --task task.json --data holdout.jsonl --zero-shot > baseline.json
```

`task.json` is `{ "name": "ticket-triage", "questions": { ... } }`, the shape every sample dataset uses.
