# Models and tiers

| tier | size | encoder | layers × width | quantization | in the browser (WASM) |
|---|---|---|---|---|---|
| nano | 10 MB | [TaylorAI/bge-micro-v2](https://huggingface.co/TaylorAI/bge-micro-v2) | 3 × 384 | int4, groups of 32 | ~110 ms per state |
| small | 35 MB | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 12 × 384 | int8, groups of 64 | ~4× nano |
| base | 113 MB | [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 12 × 768 | int8, groups of 64 | ~4× small |

All three encoders are MIT-licensed BERT models, English only, with a **512-token** window. Natively the CPU backend is 5–10× faster than WASM (nano encodes a short text in about 8 ms on two cores).

Bundles keep quantized weights on disk and dequantize to f32 when loading, so memory use is roughly four times the file size.

## Zero-shot heads

- **noul, choice, score** compare the state's embedding with each option's embedded criteria, scaled by a fixed temperature. Good criteria matter: describe what each option *looks like* in the text.
- **spans** use a generic span head trained on [Pile-NER (urchade/pile-mistral-v0.1, Apache-2.0)](https://huggingface.co/datasets/urchade/pile-mistral-v0.1). It is experimental and misses most entities; train spans on your own labels. The base tier ships without one and answers zero-shot span questions with an empty list and a `NO_SPAN_HEAD` warning.

## Building the tiers

From a clone of the repository (needs Rust, `wasm-bindgen-cli` 0.2.130 and Bun):

<!-- docs-test: skip builds the whole project from source -->
```sh
git clone https://github.com/kucukkanat/hunch && cd hunch
cargo build --release -p hunch-cli
bun scripts/build-models.ts models   # downloads the three encoders once into .cache/hf
ls -lh models
```

Under the hood that is `hunch convert` plus the generic heads in `assets/heads/`. Converting one tier by hand:

```sh
base=https://huggingface.co/TaylorAI/bge-micro-v2/resolve/main
mkdir -p bge-micro-v2
for f in config.json vocab.txt model.safetensors; do curl -fsSL -o bge-micro-v2/$f $base/$f; done
curl -fsSL -o nano.heads https://github.com/kucukkanat/hunch/raw/main/assets/heads/hunch-nano.heads

hunch convert --hf bge-micro-v2 --pooling mean --quant int4 \
  --name my-nano --tier nano --source TaylorAI/bge-micro-v2 --license MIT \
  --heads nano.heads -o my-nano.hunch
hunch inspect my-nano.hunch
```

Any BERT-architecture checkpoint with `model.safetensors`, `config.json` and `vocab.txt` converts. Use the pooling the encoder was trained with (`cls` for BGE small/base, `mean` for most sentence-transformers models). Re-train generic span heads with [`hunch pretrain-spans`](../reference/cli#pretrain-spans) and export them with [`hunch heads`](../reference/cli#heads).

## Runtimes

- **Browser**: WASM (pure-Rust CPU backend, SIMD128). Run training in a Web Worker.
- **Bun / Node**: the same WASM build through the TypeScript SDK.
- **Rust and CLI**: native, multi-threaded CPU via [Burn](https://burn.dev)'s Flex backend.

This program loads all three tiers you have installed and compares answer and speed:

```ts
import { hunch, q } from "hunch";
import { existsSync } from "node:fs";
import { homedir } from "node:os";

const Route = hunch.task({
  team: q.choice("Which team owns this ticket?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
});
const dir = process.env.HUNCH_HOME ?? `${homedir()}/.cache/hunch`;

for (const name of ["hunch-nano", "hunch-small", "hunch-base"]) {
  if (!existsSync(`${dir}/${name}.hunch`)) {
    console.log(`${name}: not installed`);
    continue;
  }
  const model = await hunch.load(name);
  await Route.ask(model, "warm up");
  const t = performance.now();
  const a = await Route.ask(model, "The courier left my parcel at the wrong house");
  console.log(`${name}: ${a.team.choice} ${a.team.probabilities.shipping}  ${(performance.now() - t).toFixed(0)} ms`);
}
```
