# Training

Training never touches the encoder. Hunch runs each example through the frozen encoder once, then trains small heads on the cached features. That keeps training fast enough for a browser tab and keeps every task you add to a bundle small (tens of KB per question).

```ts
const tuned = await hunch.train({
  base: "hunch-small",      // or a Model (copied, never modified) or bytes
  task: Triage,             // stored under the task's name, or `name`
  data: rows,               // [{ state, answers }]
  epochs: 30,
  validation: 0.2,          // held out for the report
  onProgress: (p) => console.log(p.question, p.epoch, p.loss),
});

tuned.report.zero_shot.team.accuracy; // before
tuned.report.metrics.team.accuracy;   // after
await tuned.save("triage.hunch");
```

## Labels

Each row is `{ "state": ..., "answers": { question: label } }`. Rows may label only some questions.

| type | label |
|---|---|
| `noul` | `true` / `false`, or a probability `0.8` |
| `choice` | the option name, or `{ "probabilities": { ... } }` |
| `score` | the level index, a fractional index (`1.5` splits between levels) or `{ "probabilities": { ... } }` |
| `spans` | `[{ "label", "start", "end", "path"? }]` with JS string offsets, or `[{ "label", "text" }]` |

Jev-shaped answers (from logs or a teacher) are accepted too, so you can feed responses back as labels.

## What gets trained

- **noul, choice, score**: a prototype classifier per question. It starts as the zero-shot head (prototypes = embedded criteria) and learns a residual projection, the prototypes, per-class biases and a temperature. Soft labels train with cross-entropy against the distribution.
- **spans**: a label-conditioned span scorer over word-level candidates (start word, end word, width), starting from the tier's generic span head when it has one. Loss is weighted binary cross-entropy.

The only `method` today is `"head"`. Encoder fine-tuning (LoRA or full) is not implemented.

## Metrics

The report evaluates the held-out split twice: zero-shot (before) and with the trained heads (after).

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

A bundle can hold several tasks. When a request comes in, each question is matched to a trained head by **name and signature** (type plus option or label names). Change an option's description and the head still applies. Add or rename an option and it no longer matches: the question falls back to zero-shot with a `ZERO_SHOT_FALLBACK` warning (or an error with `strict: true`).

Pin a task with `task: "triage"` in the request when two tasks share question names.

## CLI

```sh
hunch train models/hunch-small.hunch --task task.json --data rows.jsonl -o triage.hunch
hunch eval triage.hunch --task task.json --data holdout.jsonl
hunch eval models/hunch-small.hunch --task task.json --data holdout.jsonl --zero-shot
```

`task.json` is `{ "name": "triage", "questions": { ... } }`, the same shape as the sample datasets in `datasets/`.
