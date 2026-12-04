# Questions and answers

A request is a `state` plus named `questions`. Questions are answered independently and in parallel: one question never sees another's answer.

```json
{
  "state": { "subject": "Card declined", "body": "Ana here, my card keeps failing" },
  "questions": {
    "urgent":   { "type": "noul",   "instructions": "Does this need a reply within the hour?",
                  "criteria": { "true": "Customer is blocked", "false": "Can wait" } },
    "team":     { "type": "choice", "instructions": "Which team owns it?",
                  "criteria": { "payments": "Charges and refunds", "shipping": "Parcels and delivery" } },
    "severity": { "type": "score",  "instructions": "How severe?",
                  "criteria": ["cosmetic", "degraded", "blocked", "outage"] },
    "people":   { "type": "spans",  "instructions": "Extract people",
                  "criteria": { "person": "A person's name" }, "threshold": 0.5 }
  }
}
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

## State

- A **string** is used as-is.
- **JSON** is flattened into `path: value` lines (`ticket.body: ...`). Spans found in a string value carry its `path`, and `start`/`end` index into that value.

Offsets are **JavaScript string offsets** (UTF-16 code units), so `value.slice(start, end) === text` holds in JS.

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
