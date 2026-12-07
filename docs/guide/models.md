# Models

Hunch runs **Needle 3** by [Cactus Compute](https://cactuscompute.com/needle), released under Apache-2.0: a 121M-parameter model built for tool calling, structured extraction and embeddings on small devices. Hunch reimplements it in Rust on [Burn](https://burn.dev) and trains it with LoRA.

## Architecture

| | |
|---|---|
| layers | 20 (use any 2 to 20) |
| width | 768, 12 query heads and 2 key/value heads |
| attention | local window 1024, global at layers 4, 9, 14, 19; RoPE, QK-norm, gated output, 3-tap causal convolution on q, k, v |
| memory | Engram: hashed 2- and 3-gram tables (70.8M of the parameters) at 5 layers |
| feed-forward | Hadamard MLP (32×32 Kronecker factors) |
| residual | 4 lanes mixed by Sinkhorn-normalised maps |
| vocabulary | 8,192 SentencePiece pieces |
| context | 8,192 tokens |

The port matches Cactus's JAX reference to about 1e-6 relative error at every layer, on CPU and WebGPU, and reproduces its tokenizer, prompt template and embeddings exactly.

## Depth

Needle is trained so that subsets of its layers work on their own: depth 2 keeps the first and last layer, and each larger depth adds the layers in the middle of the largest gaps, so smaller depths nest inside larger ones.

| depth | parameters | bundle (cq4) | notes |
|---|---|---|---|
| 4 | 29M | 15 MB | the default: after training, as accurate as depth 8 on narrow tasks |
| 8 | 52M | 27 MB | more headroom for harder tasks |
| 20 | 121M | 63 MB | best zero-shot and tool calling |

`hunch import --depth N` writes a bundle with only those layers. A model can also answer with fewer of its layers (`setDecode({ depth })`).

## Quantization

| `--quant` | what | depth-20 size |
|---|---|---|
| `f16` | half precision | 242 MB |
| `q8` | 8-bit, groups of 64 | 129 MB |
| `cq4` (default) | Cactus Quants at 4 bits: Hadamard-rotated groups of 128, Lloyd-Max codebooks | 63 MB |
| `cq2` | Cactus Quants in Needle's deployment mix: projections and Engram tables at 2 bits | 35 MB |

Needle was post-trained with quantization in the loop for Cactus Quants, so `cq4` and `cq2` hold up far better than plain 4-bit. Weights are dequantized to float32 on load; the Engram tables stay on the host in f16 and only the rows a step needs go to the GPU.

## Speed

On an Apple-silicon Mac, natively:

| | CPU | GPU (Metal via wgpu) |
|---|---|---|
| prompt, depth 20 | ~600 tokens/s | ~2,600 tokens/s |
| generation, depth 20 | ~170 tokens/s | ~90 tokens/s |
| generation, depth 4 | ~540 tokens/s | ~320 tokens/s |

A typed answer is one prompt plus a few dozen tokens, plus a few extra tokens per closed choice for scoring. Natively the GPU wins on prompts and training (a ticket-triage answer at depth 4 takes 0.3 s on the GPU, 0.5 s on the CPU); single-token generation is still launch-bound on the GPU.

In Chrome on the same Mac, depth 4:

| | browser CPU (WASM) | browser WebGPU |
|---|---|---|
| one ticket-triage answer | 1.7 s | 2.5 s |
| one training step (4 rows of ~350 tokens) | 11.9 s | 0.7 s |

WebGPU makes training about 17 times faster in the browser, and loads in about a second. Short answers are generation-bound and cost about the same on either: each generated token is dozens of small GPU dispatches, and in the browser each dispatch goes through the JavaScript WebGPU API.

## Bundles

A `.hunch` file is a safetensors file: the weights under the reference's names, the tokenizer, an optional LoRA adapter, and JSON metadata (name, trained task, report). See the [bundle format](../reference/bundle).
