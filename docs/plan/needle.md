# Plan: Hunch on Needle 3

Status: Phases 0 to 5 done 2026-12-07 (see "Where it landed" at the end).

## What Hunch becomes

A WebGPU engine and toolkit for post-training stock [Needle 3](https://cactuscompute.com/needle) (Cactus Compute) on your own tasks, in the browser or natively, and running the result anywhere.

- **Base model:** stock Needle 3, 121M parameters, sliceable to 2/4/8/16/20 layers, 8k context, schema-constrained decoding. We don't ship our own base checkpoints. Users post-train their own.
- **API surface:** typed questions (`noul`, `choice`, `score`, `spans`, Jev-compatible), tool calling, and embeddings.
- **Engine:** our own port in Rust on Burn, using WebGPU in the browser and CUDA/Metal natively. We do not depend on Cactus's runtime or its Python training.
- **Training:** LoRA in the browser on WebGPU. LoRA or full fine-tuning natively on GPUs we or users control. Never the Cactus Platform.
- **Removed:** the BGE encoders, the heads, and the old model tiers.

## Why port instead of wrapping `cactus.h` / `cactus.wasm`

WebGPU inference and in-browser training are Hunch's crown jewel. Cactus's WASM build runs on the CPU and its fine-tuning is JAX/Python. Running the model ourselves also gives us per-option probabilities at the `enum`/`bool` positions, which Cactus's API only reduces to one confidence number per call.

## How typed questions map to Needle

| Hunch | Needle schema |
|---|---|
| `q.noul` | `bool` field |
| `q.choice` | `enum` |
| `q.score` | ordered `enum` (or integer with `ge`/`le`) |
| `q.spans` | extraction (values must be quoted from the passage) |
| `hunch.task({...})` | one tool, so one constrained call answers the whole task |

Probabilities come from the model's scores for each allowed option at each enum or bool position.

## Needle 3 facts we rely on

From [cactuscompute.com/needle](https://cactuscompute.com/needle) and the [fine-tuning post](https://cactuscompute.com/blog/finetuning-needle). Verify against the checkpoint.

- **Size:** 20 layers, d_model 768, 121M parameters, of which 70.8M are in the Engram hash tables.
- **Tokenizer:** SentencePiece BPE with an 8,192-piece vocabulary. Embeddings are tied to the output layer.
- **Attention:** GQA with 12 query heads and 2 KV heads, RoPE, QK-norm, gated output. Local window of 1024 tokens, with global attention at layers 4, 9, 14 and 19. Each channel also has a 3-tap causal convolution.
- **Engram:** hashed 2- and 3-gram memory with 18,432 slots, fused in at layers 3, 7, 11, 15 and 19.
- **Residual stream:** 4 lanes (mHC) with Sinkhorn-normalized write maps.
- **Feed-forward:** a structured Monarch/Hadamard FFN with 32×32 blocks.
- **Extra heads:** a confidence head, and an extra token-prediction head used only in training.
- **Sliceable depths:** 2/4/8/16/20 layers, giving 25M/29M/52M/98M/121M parameters.
- **Cactus's local fine-tune:** LoRA rank 16, alpha 32, on the attention projections, lr 1e-4 with cosine decay, batch 16, max length 1024.
- **Fine-tune data format (JSONL):** each line has `query`, `tools`, `answers` (`[{name, arguments}]`, or `[]` when no tool applies), and optionally `reasoning` and `system`.

## Phases

### Phase 0: De-risk (about 2 weeks)
- [x] Confirm the license of the Needle 3 weights. **Apache-2.0**: the `Cactus-Compute/needle3` Hugging Face repo ships the LICENSE file.
- [x] Download `needle3.safetensors` and list its tensors. It is a 242 MB F16 Flax checkpoint with 64 tensors, stacked per layer. Its metadata includes the full training config.
- [x] Dump golden outputs from the reference with `scripts/needle-ref/dump.py`. The reference is `cactus-compute[train]` 4.3.1, `cactus/model/architecture.py`. Run it with `CACTUS_TELEMETRY=0`, because the package sends telemetry by default.
- [x] Port the forward pass: `crates/hunch-needle`. It matches the reference to about 1e-6 relative error at every layer on both CPU (Flex) and WebGPU (wgpu/Metal), and greedy predictions agree on every token.
- [ ] **Go/no-go:** accuracy passes. Speed does not pass yet (see the findings below).

#### Phase 0 findings (2026-12-07)
- **Risk 4 is gone.** The reference code spells out every detail: the Engram hash (FNV-style, seed `0x9E3779B9`, prime `0x01000193`), 20 Sinkhorn iterations, the subnetwork layer order (bisection), the lane offsets, and the prompt template. The template is ChatML-style with `<tools>`, `<think>` and `<tool_call>` markers, BOS = 2, EOS = 1.
- **The Hadamard MLP permutations** come from numpy `RandomState(11/13)`. We dump them once into a constants file instead of reimplementing numpy's random generator.
- **End to end works.** The tool prompt produces `<think>…</think><tool_call>[{"name":"get_weather","arguments":{"city":"Lagos"}}]</tool_call>` at depths 4, 8 and 20.
- **Speed baseline** (M-series Mac, 59-token prompt, full sequence, no KV cache, no fusion):

  | Depth | CPU (Flex) prefill | WebGPU (wgpu) prefill |
  |---|---|---|
  | 4 | 1,682 tok/s | 1,675 tok/s |
  | 8 | 1,137 tok/s | 679 tok/s |
  | 20 | 568 tok/s | 270 tok/s |

  WebGPU is slower than CPU because the pass launches many tiny kernels: Sinkhorn alone is 80 small reductions per layer, and the 4×4 lane mixes and 32×32 Kronecker matmuls are also small. Next steps: turn on Burn fusion, write custom WGSL kernels for Sinkhorn and the lane mixer, and add a KV cache.
#### WebGPU speed work (2026-12-07)
Benchmark: `cargo run -p hunch-needle --release --features wgpu --example bench -- wgpu`. Prefill tok/s at depth 20 (M-series Mac). Every step keeps parity with the reference.

| Change | 1 token | 64 | 256 | 1024 |
|---|---|---|---|---|
| Baseline (no fusion) | 16 (63 ms) | 293 | 901 | 1,866 |
| + Burn `fusion` and `autotune` | 20 (50 ms) | 1,506 | 2,941 | 4,442 |
| + Sinkhorn computed in linear space, not log space (same math, about 4× fewer ops) | 29 (35 ms) | 1,887 | – | 4,734 |
| + `mhc_mix` CubeCL kernel (Sinkhorn and lane write-back in one launch) | 45 (22 ms) | 2,211 | 3,431 | 5,118 |
| + merged projections, one-pad conv, GQA without copying k/v | 49 (21 ms) | 2,510 | 3,950 | 4,741 |
| + `hadamard_mlp` CubeCL kernel (whole MLP, one workgroup per token) | **72 (14 ms)** | **2,617** | **3,921** | **4,649** |
| *CPU (Flex), for reference* | *207 (4.8 ms)* | *597* | *605* | *417* |

- **The kernels** are in `crates/hunch-needle/src/kernels.rs`, built on Burn's `#[backend_extension(Cube, Fusion)]`. They are used on any non-CPU device when built with the `wgpu` feature. CPU and autodiff keep the composed path, which stays the reference implementation for training.
- **Sinkhorn needs all 20 iterations.** At 10 iterations the logits are already 5% off, so we can't trade accuracy for speed there.
- **Where the time goes now** (1 token, depth 20): attention about 7.6 ms, the remaining MLP glue and mHC about 4 ms. At 256 tokens, attention is more than half the time.
- **New finding: kernels recompile for every new sequence length.** Fusion and autotune are compiled per shape, so naive generation compiles new kernels at every step (about 0.45 s each the first time). The KV cache must use a fixed-capacity buffer with masking, or lengths padded to fixed sizes.
- **At 1 token, CPU still beats WebGPU** (4.8 ms vs 14 ms). Decode on the GPU needs a fused attention-with-KV-cache kernel and fused norm/RoPE before it wins.

#### KV cache (2026-12-07)
The full forward pass and a decode step are now the same operation: `Needle::extend(state, tokens, bucket, output)` runs a chunk of new tokens at an offset. The `State` carries:

- **Attention cache:** a fixed-capacity K/V buffer per layer. Keys are stored after RoPE. Writes go through a one-hot placement matrix, so the offset is data, not shape.
- **Convolution tails:** the last 2 positions of q/k/v before the convolution, per layer, and the last 9 Engram values before the convolution, per site.
- **Token history** for the n-gram hashes.

Chunks are padded to a bucket size, and tails and output rows are picked out with one-hot matrices. Every decode step therefore has the same shapes, and prefill compiles once per bucket. **Parity:** token-by-token decoding and padded mixed-size chunks both reproduce the reference logits at all 59 positions, with about 2e-6 relative error on CPU and on WebGPU.

Greedy generation, 59-token prompt (prefill bucket 64), cache capacity 256, warm:

| Depth | CPU prefill | CPU decode | WebGPU prefill | WebGPU decode |
|---|---|---|---|---|
| 4 | 30 ms | 539 tok/s (1.9 ms) | 8 ms | 241 tok/s (4.2 ms) |
| 8 | 49 ms | 356 tok/s (2.8 ms) | 13 ms | 143 tok/s (7.0 ms) |
| 20 | 110 ms | 174 tok/s (5.7 ms) | 29 ms | 63 tok/s (15.8 ms) |

- **No more per-step recompiles.** Only the first decode step after loading is slow on WebGPU (0.8 s, compiling the shapes for 1 token). After that, every step costs the same. End-to-end generation at depth 20 on WebGPU went from about 10 s (no cache) to 0.7 s.
- **Cold start:** the first prefill on WebGPU takes about 4.6 s because of kernel compilation and autotune. In the browser this needs a warm-up pass and, ideally, a persistent autotune cache.
- **The split for now:** WebGPU for prefill (about 4× faster than CPU), CPU for single-token decode (about 3× faster than WebGPU).

**Next:**
1. ~~KV cache with a fixed-capacity buffer (no per-step recompiles).~~ Done.
2. A fused decode-attention kernel (q/k norm, RoPE, attention over the cache, gate).
3. Pick CPU or GPU per call by size until GPU decode wins.
4. Run the same benchmarks in a real browser on WebGPU through `hunch-wasm`.

- **Not covered yet:** the confidence head, the embedding path (Needle 3 has no embedding head, so embeddings come from the confidence probe pool), and a native SentencePiece tokenizer. Golden token ids currently come from the reference.

### Phase 1: Inference port (`hunch-core` rewrite)
- [ ] Tokenizer, the full model, slicing by depth, KV cache, confidence head. Each checked against the golden files.
- [ ] Schema-constrained decoding, with a byte-level grammar compiled from the JSON schema.
- [ ] Per-option probabilities read at enum and bool positions.
- [ ] Bundle format: base reference, LoRA adapter, task schema and metadata. 4-bit quantization.

### Phase 2: Training port
- [ ] LoRA with Burn autodiff, on WebGPU in the browser and on CUDA/Metal natively.
- [ ] Full fine-tuning natively, and training the confidence head.
- [ ] Parity check: fine-tune on `ticket-triage` and compare learning curves with `cactus finetune`.

### Phase 3: API surface
- [ ] Schema compiler that turns `hunch.task` / `q.*` into a Needle tool and returns Jev-shaped answers.
- [ ] `hunch.tools(...)` for tool calling, and `model.embed()`.
- [ ] Server: keep `/v1/decisions` and add a tool-calling endpoint.

### Phase 4: Data and the playground
- [ ] Generate synthetic training data from a typed task, using a local LLM or any OpenAI-compatible endpoint.
- [ ] Playground: label, generate, train on WebGPU, eval at each depth, export.

### Phase 5: Cleanup
- [ ] Delete the BGE encoders, heads and old models.
- [ ] Rewrite the README, docs and datasets.

## Risks

1. **Schema-constrained decoding on WebGPU.** We need the mask applied to the model's scores to stay cheap at every token.
2. **Burn's WebGPU speed on the unusual layers.** Engram lookups, Sinkhorn normalization and the Hadamard FFN may need hand-written WGSL kernels.
3. **Weights license.** Not stated on the pages we read.
4. **Missing detail.** Cactus does not publish the exact hash functions, the Sinkhorn iteration count, or the chat or prompt template. We may have to recover them from their reference code or engine.


## Where it landed (2026-12-07)

All phases are implemented on `needle-port`; every step is parity-tested against Cactus's reference where one exists.

| Phase | Result |
|---|---|
| 0 De-risk | Forward pass matches the JAX reference at ~1e-6 per layer (CPU and WebGPU); weights Apache-2.0 |
| 1 Inference | KV cache with fixed shapes; native SentencePiece tokenizer (300/300 golden encodings); prompt template and tool canonicalisation match Cactus's engine; probe-pool embeddings exact (depths 20 and 8); schema-constrained decoding with option scoring; `.hunch` bundles with depth slicing and Cactus Quants (cq4 63 MB at depth 20, 15 MB at depth 4) |
| 2 Training | LoRA on q/k/v/gate/out (Cactus's recipe) with Burn autodiff; gradients match finite differences; identical curves on CPU and WebGPU; adapters merge exactly |
| 3 API | Typed questions as one `answer` tool (Jev answers with model-scored probabilities); tool calling; embeddings; server with Jev, tools, embeddings, OpenAI chat completions (tools / json_schema) and Anthropic messages |
| 4 Data and playground | `hunch generate` / `hunch.generate` (teacher invents, then labels rows); playground on needle-4/8/20 with in-tab LoRA training |
| 5 Cleanup | BGE encoder, heads, converter, WordPiece tokenizer and span-head assets removed; README and docs rewritten |

Measured:

- ticket-triage, depth 8, 320 rows x 4 epochs at lr 1e-3 on Apple-silicon GPU (`hunch --gpu train`, ~5 min): validation accuracy team 1.00, severity 0.84, urgent 0.81. With 160 rows, lr 1e-3 barely moves (team 0.55); lr 2e-3 x 6 epochs reaches team 0.97, severity 0.94, urgent 0.91 in 3.4 min, so the defaults are now lr 2e-3, 5 epochs.
- In Chrome on WebGPU, the playground's full flow (needle-8, 160 rows: baseline, 48 steps, evaluation) runs in 5 minutes, ~2.9 s per step of 8 rows.
- One ticket-triage answer at depth 4: native GPU 0.30 s, native CPU 0.48 s, browser CPU (WASM) 1.67 s, browser WebGPU 2.5 s. One training step (4 rows): browser WebGPU 0.7 s, browser CPU 11.9 s.

Decisions made on the way:

- **Confidence:** Needle's confidence head is not used. The engine's position rule is unpublished and local fine-tunes leave it untrained, so probabilities come from scoring each closed option with the language model.
- **Typed answers skip `<think>`** by default (the reasoning decides the answer first, collapsing the probabilities); tool calls think by default (better refusals).
- **One adapter per bundle:** training a task replaces the previous one.
- **Shapes are bucketed to powers of two** (prompts, KV capacity, training sequences) so GPU kernels compile once per shape.
- **Autotune is native-only** (browsers cannot time kernels); **WebGPU needs `subgroups`** (CubeCL's kernels use them).

### Browser WebGPU speed (fixed)

Browser WebGPU first came out slower than the browser's CPU path (~185 ms per decode step against ~4 ms natively). Profiling with the JS Self-Profiling API showed why:

1. **Static constructors re-ran on every export call.** CubeCL registers its IR through `inventory`, so the module has static constructors; the linker then wrapped every export (3,930 `command_export` wrappers) to re-run *all* of them, and wgpu calls an exported table allocator several times per bind group. Fix: export `__wasm_call_ctors` (`.cargo/config.toml`) so nothing is wrapped, and call it once from `#[wasm_bindgen(start)]`. Readback went from 22 ms to 0.4 ms; a `[1,768]x[768,768]` matmul from 13 ms to 0.6 ms.
2. **Burn's untuned matmul.** Browsers cannot autotune, and Burn's fallback is slow for Needle's shapes. `matmul.rs` adds a GEMV (few rows) and 16x16 tiled kernel with an autodiff backward; it is used for every matmul on browser GPUs (`HUNCH_MATMUL=custom` forces it natively for testing; parity and training tests pass with it).
3. **Fusion bookkeeping** dominated after that, so the browser build runs without fusion (35 ms vs 42 ms per step).

Chrome, Apple-silicon Mac, depth 4: one ticket-triage answer 2.5 s on WebGPU (1.7 s on the browser CPU); one training step of 4 rows 0.7 s on WebGPU against 11.9 s on the browser CPU, with identical losses. WebGPU is the browser default again.

Next for speed: generation is now dispatch-bound (~35 ms per token, dozens of small kernels per layer). Whole-layer decode kernels would cut that several-fold; batching rows into one padded batch would cut training dispatches by the batch size.

### Needle against v0.1.0 (2026-12-07)

Ticket-triage, fixed split (seed-0 shuffle: 240 training rows, 160 held out), accuracy on urgent / team / severity:

| model | training | urgent | team | severity | train time |
|---|---|---|---|---|---|
| v0.1.0 nano (BGE micro, 10 MB) | 240 rows, 30 epochs of heads | 0.975 | 1.000 | 0.831 | 2 s |
| v0.1.0 nano | 80 rows | 0.775 | 1.000 | 0.525 | <1 s |
| Needle-4 (15 MB) | 240 rows, 150 steps | 0.819 | 1.000 | 0.569 | 132 s |
| Needle-4 | 240 rows, 300 steps | 0.975 | 1.000 | 0.994 | 243 s |
| Needle-8 (28 MB) | 240 rows, 60 steps | 0.700 | 0.900 | 0.506 | 108 s |
| Needle-8 | 240 rows, 150 steps | 0.981 | 1.000 | 1.000 | 272 s |
| Needle-8 | 80 rows, 150 steps | 0.981 | 0.975 | 0.994 | 233 s |

- Accuracy tracks optimizer steps. The old default (5 epochs) gave 100 steps on 160 rows, which explains the earlier "worse than v0.1.0" impression. Training now aims for 300 steps (`steps`); `epochs` follows from the row count.
- With enough steps Needle-4 matches Needle-8, so it is the default model.
- Needle learns from far less data (80 rows) than v0.1.0's heads did. v0.1.0 still wins on training speed and zero-shot accuracy: untrained Needle-8 scores 0.44 / 0.60 / 0.26.
- Loss on answer-value tokens only (skipping JSON scaffolding) gave no consistent gain: AdamW normalizes gradient scale. Not adopted.
- Moderation is saturated for both (1.00), so it is not a useful benchmark.
