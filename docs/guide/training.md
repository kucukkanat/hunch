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
| `epochs` | 5 | passes over the data |
| `lr` | 2e-3 | peak learning rate |
| `batchSize` | 8 | rows per optimizer step |
| `validation` | 0.2 | held-out fraction |
| `rank` | 16 | LoRA rank (alpha is twice the rank) |
| `depth` | the model's | train and answer at this depth |
| `skipBaseline` | false | skip the zero-shot pass |
| `onProgress` | | called after each step; return `false` to stop |

## How much data, how long

On the sample ticket-triage task at depth 8, 160 rows (128 trained, 32 held out) for 6 epochs at lr 2e-3 reach 0.97 accuracy on the team, 0.94 on severity and 0.91 on urgency, from roughly 0.6, 0.4 and 0.5 zero-shot. That takes about 3.5 minutes on an Apple-silicon GPU through the CLI (`hunch --gpu train`), about 4 times longer on its CPU. With few rows the learning rate matters most: at 1e-3 the same data barely moves. In Chrome on WebGPU, a step of 4 rows at depth 4 takes about 0.7 s (about 12 s on the browser's CPU path), and the playground trains needle-8 on 160 rows (about 2.9 s per step of 8 rows) in a few minutes.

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
