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

```sh
cargo build --release -p hunch-cli
bun scripts/build-models.ts models            # downloads encoders once into .cache/hf
```

Under the hood that is `hunch convert` plus the generic heads in `assets/heads/`:

```sh
hunch convert --hf path/to/bge-small-en-v1.5 --pooling cls --quant int8 \
  --name hunch-small --tier small --heads assets/heads/hunch-small.heads -o hunch-small.hunch
```

Any BERT-architecture checkpoint with `model.safetensors`, `config.json` and `vocab.txt` converts. Re-train generic span heads with `hunch pretrain-spans` and export them with `hunch heads`.

## Runtimes

- **Browser**: WASM (pure-Rust CPU backend, SIMD128). Run training in a Web Worker.
- **Bun / Node**: the same WASM build through the TypeScript SDK.
- **Rust and CLI**: native, multi-threaded CPU via [Burn](https://burn.dev)'s Flex backend.
