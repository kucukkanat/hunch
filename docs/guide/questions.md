# Questions and answers

A request is a `state` plus named `questions`. Questions are answered independently and in parallel: one question never sees another's answer.

This program sends one request with all four question types and prints the response:

```ts
import { hunch } from "hunch";

const model = await hunch.load("hunch-small");

const response = await model.decide({
  state: {
    subject: "Card declined",
    body: "Hi, this is Ana de Vries. My card keeps failing at checkout and I need the order today.",
  },
  questions: {
    urgent: {
      type: "noul",
      instructions: "Does this need a reply within the hour?",
      criteria: { true: "The customer is blocked or losing money", false: "A question or a minor issue" },
    },
    team: {
      type: "choice",
      instructions: "Which team owns it?",
      criteria: { payments: "Charges, cards and refunds", shipping: "Parcels and delivery" },
    },
    severity: {
      type: "score",
      instructions: "How severe is it?",
      criteria: ["cosmetic", "degraded", "blocked", "outage"],
    },
    people: {
      type: "spans",
      instructions: "Extract people",
      criteria: { person: "A person's full name" },
      threshold: 0.3,
    },
  },
});

console.log(JSON.stringify(response, null, 2));
```

The same request over HTTP, with `hunch serve hunch-small` running:

```sh
curl -s http://127.0.0.1:8787/v1/decisions -H 'content-type: application/json' -d '{
  "state": { "subject": "Card declined", "body": "Hi, this is Ana de Vries. My card keeps failing at checkout and I need the order today." },
  "questions": {
    "urgent":   { "type": "noul",   "instructions": "Does this need a reply within the hour?",
                  "criteria": { "true": "The customer is blocked or losing money", "false": "A question or a minor issue" } },
    "team":     { "type": "choice", "instructions": "Which team owns it?",
                  "criteria": { "payments": "Charges, cards and refunds", "shipping": "Parcels and delivery" } },
    "severity": { "type": "score",  "instructions": "How severe is it?",
                  "criteria": ["cosmetic", "degraded", "blocked", "outage"] },
    "people":   { "type": "spans",  "instructions": "Extract people",
                  "criteria": { "person": "A person'"'"'s full name" }, "threshold": 0.3 }
  }
}'
```

## Question types

| type | criteria | answer |
|---|---|---|
| `noul` | optional `{ "true": ..., "false": ... }` | `noul`: probability of yes, 0 to 1 |
| `choice` | `{ option: description }`, two or more | `choice`, `probabilities`, `confidence` |
| `score` | ordered array, index 0 first | `score` (probability-weighted index), `legend`, `probabilities`, `confidence` |
| `spans` | `{ label: description }` | `spans`: `[{ label, text, start, end, probability, path? }]` |

`noul`, `choice` and `score` match Jev's Decisions API. `spans` is Hunch's addition, and `box` (image regions) is not supported because Hunch is text-only.

**Confidence** is the sum of squared probabilities: 1 when all mass is on one option, `1/k` when it is spread evenly over `k`. It tells you how concentrated the answer is, not whether it is right. Set automation thresholds from validation metrics and the cost of each kind of error.

A `noul` of 0.5 means the model is torn, not that the issue is "medium".

## Writing good criteria

Zero-shot answers compare the state with each option's description, so describe what each option *looks like in the text*, not what it means to you. Compare a bare question with one that has criteria:

```ts
import { hunch, q } from "hunch";

const model = await hunch.load("hunch-small");
const text = "I want my money back for the broken chair";

const Bare = hunch.task({ refund: q.noul("Is the customer asking for a refund?") });
const Described = hunch.task({
  refund: q.noul("Is the customer asking for a refund?", {
    true: "Asks for their money back, a refund or a reimbursement",
    false: "Asks about something else, such as delivery, login or product details",
  }),
});

console.log("bare     ", (await Bare.ask(model, text)).refund.noul);
console.log("described", (await Described.ask(model, text)).refund.noul);
```

```text
bare      0.4756
described 0.9976
```

## State

- A **string** is used as-is.
- **JSON** is flattened into `path: value` lines (`ticket.body: ...`). Spans found in a string value carry its `path`, and `start`/`end` index into that value.

Offsets are **JavaScript string offsets** (UTF-16 code units), so `value.slice(start, end) === text` holds in JS:

```ts
import { hunch, q } from "hunch";

const Invoice = hunch.task({
  fields: q.spans("Extract the invoice fields", {
    vendor: "The company that issued the invoice",
    amount: "Total amount with currency",
  }),
}, "invoices");

// Spans need training; this uses 200 rows of the invoice sample data (about a minute).
const url = "https://kucukkanat.com/hunch/playground/datasets/invoice-entities/data.jsonl";
const rows = (await (await fetch(url)).text()).trim().split("\n").map((l) => JSON.parse(l)).slice(0, 200)
  .map((r) => ({ state: r.state, answers: { fields: r.answers.entities.filter((s: { label: string }) => s.label === "vendor" || s.label === "amount") } }));
const model = await hunch.train({ base: "hunch-nano", task: Invoice, data: rows });

const state = { email: { subject: "Your invoice", body: "Hello, Lumen Cloud GmbH sends invoice INV-7731 for $2,310.00." } };
const a = await Invoice.ask(model, state);

for (const s of a.fields.spans) {
  const value = s.path === "email.body" ? state.email.body : state.email.subject;
  console.log(s.label, s.path, JSON.stringify(value.slice(s.start, s.end)), s.text === value.slice(s.start, s.end));
}
```

```text
vendor email.body "Lumen Cloud GmbH" true
amount email.body "$2,310.00" true
```

States longer than the tier's 512-token window are truncated, and the response carries a `TRUNCATED` warning.

## Spans

Spans are word-aligned, at most 8 words long and **flat**: overlapping candidates are resolved greedily, highest probability first. `threshold` (default 0.5) sets the minimum probability.

::: warning Zero-shot spans are experimental
Generic span heads are trained on open NER data on top of a frozen sentence encoder. They find obvious entities but miss most. Train spans on your own labels: on the sample datasets, a few hundred rows reach F1 ≈ 0.97.
:::

## Response

```json
{
  "id": "dec-6f1c2a9e44b10001",
  "model": "hunch-small",
  "provider": "hunch",
  "answers": {
    "team": { "type": "choice", "choice": "payments",
              "probabilities": { "payments": 0.93, "shipping": 0.07 }, "confidence": 0.87 }
  },
  "usage": { "input_tokens": 35, "output_tokens": 0, "cost": 0 },
  "warnings": []
}
```

`warnings` is a Hunch extension; Jev clients ignore it. See [Errors and warnings](../reference/errors).
