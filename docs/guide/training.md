# Training

Training post-trains Needle on your task: labeled rows become `answer` tool calls, and a LoRA adapter learns them. It runs in the browser on WebGPU, in Bun and Node, or natively on the GPU or CPU.

```ts
import { hunch } from "hunch";

// The sample dataset (also in the repository under datasets/ticket-triage)
const url = "https://kucukkanat.com/hunch/playground/datasets/ticket-triage";
const task = await (await fetch(`${url}/task.json`)).json();
const rows = (await (await fetch(`${url}/data.jsonl`)).text()).trim().split("\n").map((l) => JSON.parse(l));

const Triage = hunch.task(task.questions, "ticket-triage");
const tuned = await hunch.train({
  base: "needle-4",
  task: Triage,
  data: rows.slice(0, 64),
  epochs: 2,
  onProgress: (p) => console.log(`step ${p.step}/${p.total} loss ${p.loss.toFixed(3)}`),
});
console.log(tuned.report.zero_shot.team, tuned.report.metrics.team);
await tuned.save("triage.hunch");
```

## Rows

Each row is `{"state": ..., "answers": {...}}` with an answer for every question:

| question | label |
|---|---|
| `noul` | `true` / `false` (or a probability) |
| `choice` | the option name, or `{"probabilities": {...}}` |
| `score` | the level index (0-based) or the level text |
| `spans` | `[{"label", "start", "end", "path"?}]` (JS string offsets) or `[{"label", "text"}]` |

Rows missing a question are skipped (`report.skipped`). Soft labels train on their most likely option.

## What happens

1. 20% of rows are held out (`validation`), and the base model is scored on them (`report.zero_shot`) unless `skipBaseline`.
2. Each training row becomes a prompt (the `answer` tool plus the rendered state) and a target (the call with the labels); the loss is on the target tokens only.
3. A rank-16 LoRA adapter on every layer's q, k, v, gate and output projections trains with AdamW, warmup and cosine decay: Cactus's own recipe.
4. The adapter is merged for fast answers and kept separately for saving; the held-out rows are scored again (`report.metrics`).

| option | default | |
|---|---|---|
| `steps` | 300 | optimizer steps to aim for; the number of passes follows from the row count |
| `epochs` | from `steps` | passes over the data; overrides `steps` |
| `lr` | 2e-3 | peak learning rate |
| `batchSize` | 8 | rows per optimizer step |
| `validation` | 0.2 | held-out fraction |
| `rank` | 16 | LoRA rank (alpha is twice the rank) |
| `depth` | the model's | train and answer at this depth |
| `skipBaseline` | false | skip the zero-shot pass |
| `onProgress` | | called after each step; return `false` to stop |

## How much data, how long

What matters most is the number of optimizer steps, not the number of rows. On the sample ticket-triage task, scored on 160 held-out rows:

| model | training | urgent | team | severity | time (Apple-silicon GPU) |
|---|---|---|---|---|---|
| depth 4 | 240 rows, 150 steps | 0.82 | 1.00 | 0.57 | 2.2 min |
| depth 4 | 240 rows, 300 steps | 0.98 | 1.00 | 0.99 | 4 min |
| depth 8 | 240 rows, 150 steps | 0.98 | 1.00 | 1.00 | 4.5 min |
| depth 8 | 80 rows, 150 steps | 0.98 | 0.98 | 0.99 | 3.9 min |

Zero-shot, depth 8 scores 0.44, 0.60 and 0.26: train before you rely on it. A few dozen labeled rows are enough when the model gets its steps, so the default aims for 300 steps whatever the row count. In Chrome on WebGPU, a step of 4 rows at depth 4 takes about 0.7 s (about 12 s on the browser's CPU path), and a step of 8 rows at depth 8 about 2.9 s.

A model holds one trained task: training again replaces the adapter. Train on all your questions at once.

## CLI

```sh
hunch import --depth 4 -o base.hunch
curl -sO https://kucukkanat.com/hunch/playground/datasets/ticket-triage/task.json
curl -sO https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl
hunch train base.hunch --task task.json --data data.jsonl --limit 40 --epochs 1 -o triage.hunch
hunch eval triage.hunch --task task.json --data data.jsonl --limit 10
```

Add `--gpu` to train on the GPU.
