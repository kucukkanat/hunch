# Getting started

Hunch answers **typed questions** about a piece of state (text or JSON) with a tiny encoder model. Every answer is a probability distribution your code can branch on, never generated text.

## Install

Hunch is not published to a registry yet. Build it from the repository:

```sh
git clone https://github.com/kucukkanat/hunch && cd hunch
bash scripts/build-wasm.sh           # Rust core -> WASM (needs wasm-bindgen-cli)
cargo build --release -p hunch-cli   # the `hunch` CLI and server
bun scripts/build-models.ts models   # nano/small/base .hunch files (downloads the encoders once)
```

Then depend on `packages/hunch` from your project (for example `"hunch": "file:../hunch/packages/hunch"`).

`hunch.load("hunch-small")` looks for `~/.cache/hunch/hunch-small.hunch` (override with `HUNCH_HOME`). Copy the built files there, or pass a path or bytes. Hunch never downloads models at runtime.

## Ask questions

```ts
import { hunch, q } from "hunch";

const Review = hunch.task({
  sentiment: q.choice("What is the sentiment?", { positive: "Happy", negative: "Unhappy", neutral: "Mixed" }),
  products: q.spans("Products mentioned", { product: "An item that was bought" }),
}, "reviews");

const model = await hunch.load("hunch-small");
const a = await Review.ask(model, "The walnut desk is great, the lamp arrived broken.");

a.sentiment.probabilities; // { positive: 0.41, negative: 0.37, neutral: 0.22 }
a.extra.warnings;          // e.g. ZERO_SHOT_FALLBACK, TRUNCATED
```

`ask` returns typed answers: `a.sentiment.choice` is `"positive" | "negative" | "neutral"`. Call metadata lives under `a.extra` (`id`, `warnings`, `usage`, the raw `response`).

For many states at once use `askBatch(model, states)`: one encoder pass per batch.

## In the browser

```ts
const bytes = new Uint8Array(await (await fetch("/models/hunch-nano.hunch")).arrayBuffer());
const model = await hunch.load(bytes);
```

The WASM core runs on the calling thread. For training, run Hunch in a Web Worker the way the [playground](https://kucukkanat.github.io/hunch/playground/) does.

## Train

Zero-shot answers come from comparing the state with each option's criteria. To make them good, train on labeled rows:

```ts
const tuned = await hunch.train({ base: model, task: Review, data: rows, epochs: 30 });
tuned.report.metrics.sentiment; // { accuracy, macro_f1, ece, confusion, ... }
await tuned.save("reviews.hunch");
```

See [Training](./training) for label formats and what the metrics mean.

## From the command line

```sh
hunch decide models/hunch-small.hunch request.json
hunch train models/hunch-small.hunch --task task.json --data rows.jsonl -o reviews.hunch
hunch serve reviews.hunch     # http://127.0.0.1:8787/v1/decisions
```
