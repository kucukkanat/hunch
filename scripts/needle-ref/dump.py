"""Dump golden Needle 3 activations from Cactus's JAX reference, for parity tests of our port.

Not shipped. Run inside a venv that has `cactus-compute[train]` installed:

    CACTUS_TELEMETRY=0 DO_NOT_TRACK=1 python scripts/needle-ref/dump.py \
        ~/.cache/hunch/needle3/checkpoints/needle3.safetensors crates/hunch-core/tests/golden/needle3

Runs the model in float32 without fake quantization. Writes one safetensors file per prompt
(tokens, engram indices, per-layer lane stream, final hidden, logits), plus `consts.safetensors`
(the Hadamard permutations, which come from numpy's RandomState and are easier to ship than reproduce).
"""
import json
import os
import sys

os.environ.setdefault("CACTUS_TELEMETRY", "0")
os.environ.setdefault("DO_NOT_TRACK", "1")

import numpy as np
import jax
import jax.numpy as jnp
from safetensors.numpy import save_file

from cactus.model import architecture as A
from cactus.model.config import TransformerConfig, engram_geometry, ladder_layer_indices
from cactus.model.run import load_checkpoint
from cactus.model.finetune import render_example
from cactus.model.tokenizer import get_tokenizer, encode_pieces, BOS_ID

TOOLS = [{"name": "get_weather", "description": "Get the current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                         "required": ["city"]}}]

PROMPTS = {
    "plain": ("The most surprising thing about",),
    "tool": render_example({"query": "What's the weather in Lagos?", "tools": TOOLS})[0],
}


def main(ckpt_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    params, saved = load_checkpoint(ckpt_path)
    cfg = TransformerConfig(**{**saved.__dict__, "dtype": "float32", "flash": False, "remat": False})
    params = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), params)
    model = A.SimpleAttentionNetwork(cfg)
    tok = get_tokenizer(cfg.vocab_size)

    n = 1 << (cfg.d_model - 1).bit_length()
    p1, p2 = A._hada_perms(n)
    orders, heads, sub_dim = engram_geometry(cfg)
    save_file({"hada_perm1": np.asarray(p1, np.int32), "hada_perm2": np.asarray(p2, np.int32)},
              os.path.join(out_dir, "consts.safetensors"))

    meta = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
            "engram": {"orders": list(orders), "heads": heads, "sub_dim": sub_dim},
            "ladder": {str(d): list(ladder_layer_indices(cfg, d)) for d in (2, 4, 8, 16, 20)},
            "prompts": {}}

    for name, pieces in PROMPTS.items():
        ids = [BOS_ID] + encode_pieces(tok, pieces)
        tokens = jnp.asarray([ids], jnp.int32)
        mask = A.make_causal_mask(len(ids))
        def fwd(m, tokens, mask):
            x = m._input_embeddings(tokens)
            ek, ev = m._engram_kv(tokens, mask, False)
            final, hidden = m.stack(x, mask=mask, rope=m._rope(tokens.shape[1]),
                                    engram_kv=(ek, ev), collect_hidden=True)
            logits = final.astype(jnp.float32) @ m.embedding.embedding.T
            return x, ek, ev, hidden, final, logits

        x, ek, ev, hidden, final, logits = model.apply({"params": params}, tokens, mask, method=fwd)
        out = {
            "tokens": np.asarray(tokens, np.int32),
            "engram_indices": np.asarray(A.engram_indices(tokens, orders, heads, cfg.engram_slots), np.int32),
            "input_embeddings": np.asarray(x, np.float32),
            "engram_k": np.asarray(ek, np.float32),   # [sites, B, T, d]
            "engram_v": np.asarray(ev, np.float32),
            "layer_hidden": np.asarray(hidden, np.float32),  # [L, B, T, d], lane mean after each layer
            "final_hidden": np.asarray(final, np.float32),
            "logits": np.asarray(logits, np.float32),
        }
        full = model.apply({"params": params}, tokens, mask=mask)
        assert np.allclose(np.asarray(full), out["logits"], atol=1e-3), "fwd() diverged from __call__"
        save_file(out, os.path.join(out_dir, f"{name}.safetensors"))
        meta["prompts"][name] = {"text": "".join(pieces), "ids": ids,
                                 "argmax_next": int(np.argmax(out["logits"][0, -1]))}
        print(f"{name}: {len(ids)} tokens, next={tok.decode([meta['prompts'][name]['argmax_next']])!r}")

    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]), sys.argv[2])
