# Bundle format

A `.hunch` file is a [safetensors](https://github.com/huggingface/safetensors) file.

- **Weights** keep the reference checkpoint's names (`stack/layers/block/self_attn/q_proj/kernel`, `engrams_0/embedding`, …), sliced to the bundle's depth and re-numbered.
- **Quantized** tensors are stored as `name#c` (packed codebook indices) and `name#n` (f16 group norms) for Cactus Quants, or `name#q`, `name#s`, `name#z` (codes, scales, minima) for affine q8/q4; small tensors stay f16.
- **`tokenizer.model`** is the SentencePiece model, as bytes.
- **`adapter/layers.{l}.{target}.{a|b}`** hold the LoRA adapter (f16), when trained.
- **Metadata** (`__metadata__`): `config` (the model geometry) and `hunch` (JSON): `format: "hunch-needle/1"`, `name`, `depth`, `base`, `quant` (per-tensor quantization), `adapter` (`rank`, `alpha`), `tasks` (questions and training report), `decode` (default depth and thinking).

Saving a trained model copies the original weights byte for byte and only rewrites the metadata and adapter.
