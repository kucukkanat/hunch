# Bundle format

A `.hunch` file is a plain [safetensors](https://github.com/huggingface/safetensors) file, so any safetensors tool can open it.

- `__metadata__.hunch` holds a JSON header: format version, tier, source encoder and license, encoder config, tokenizer casing, zero-shot temperatures, span head config, trained tasks (their question definitions, metrics, example count) and quantization info.
- `tokenizer.vocab` is the WordPiece vocabulary as UTF-8 bytes.
- Encoder weights: `embeddings.*`, `encoder.layer.{i}.{q,k,v,attn_out,inter,out}.{weight,bias}`, LayerNorms as `*.gamma` / `*.beta`. Linear weights are stored `[in, out]`.
- Quantized tensors are packed `U8` (int8, or two int4 values per byte) with a `<name>::scale` F16 tensor: symmetric group-wise quantization, groups of 64 (int8) or 32 (int4).
- `span_head.*`: the generic zero-shot span head.
- `task.<task>.<question>.*`: trained heads. Choice-like heads have `proj`, `protos`, `bias`, `log_scale`; span heads also store `labels`, the embedded label descriptions.

Re-serializing keeps the original quantization; quantizing already-quantized values is lossless.
