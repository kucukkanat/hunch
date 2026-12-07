# Questions and answers

A task is a named set of questions. Each question has a `type`, `instructions` and `criteria`; the wire format is [Jev's](https://jev.dev), plus `spans`.

| type | criteria | answer |
|---|---|---|
| `noul` | optional `{true, false}` descriptions | `noul`: probability of yes |
| `choice` | `{option: description}`, at least two | `choice`, `probabilities`, `confidence` |
| `score` | ordered list of levels, at least two | `score` (expected level, 0-based), `probabilities`, `legend`, `confidence` |
| `spans` | `{label: description}` | `spans`: `[{label, text, start, end, probability, path}]` |

```ts
import { hunch, q } from "hunch";

const Ticket = hunch.task({
  urgent: q.noul("Does this need a reply within the hour?", { true: "Customer is blocked", false: "Can wait" }),
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels" }),
  severity: q.score("How severe?", ["cosmetic", "degraded", "blocked", "outage"]),
  people: q.spans("Who is mentioned?", { person: "A person's name" }, { threshold: 0.3 }),
});

const model = await hunch.load("needle-8");
const a = await Ticket.ask(model, { subject: "Charged twice", body: "Ana Lima here, my card was charged twice." });
console.log(a.urgent.noul, a.team.probabilities, a.severity.score, a.people.spans);
```

## State

`state` is any JSON. Strings are used as they are; objects are rendered as `path: value` lines (`ticket.subject: Charged twice`). Span offsets refer to the string at `path` (or to the state itself when it is a string).

## How answers are produced

The questions become one tool, `answer`, with one argument per question:

- `noul` is a boolean, `choice` an enum of the option names, `score` an enum of the levels (or of `"0".."n-1"` when levels are long sentences), and `spans` an array of `{label, text}`.
- The descriptions you write go into the tool schema the model reads.
- Decoding is constrained by a grammar compiled from that schema: keys in order, values of the right type, span texts that must be substrings of the input. The output always parses.
- At every closed choice (a boolean, an enum value, a span's label) each option is decoded and scored by its likelihood under the model; the normalised scores are the probabilities. They are the model's own, so they stay meaningful after training.

`confidence` is the sum of squared probabilities: 1 when the model is sure, `1/k` when it is evenly split. Spans below `threshold` (default 0.5) are dropped.

## Thinking

Needle can write a short derivation before answering. It helps hard questions and refusals, but the answer then follows the argument and the probabilities collapse towards 0 or 1. Typed questions skip it by default; turn it on per model:

```ts
import { hunch } from "hunch";

const model = await hunch.load("needle-8");
model.setDecode({ think: true });
const r = await model.decide({
  state: "My parcel has not moved in a week",
  questions: { team: { type: "choice", instructions: "Which team?", criteria: { payments: "Money", shipping: "Parcels" } } },
});
console.log(r.answers.team);
```

## Depth

`setDecode({ depth })` uses fewer of the bundle's layers: faster, less accurate. A bundle trained at a depth answers at that depth.

## Warnings

A model trained on a task answers other questions too, but warns `ZERO_SHOT_FALLBACK` for each question that was not part of the training. Pass `strict: true` to get an error instead.
