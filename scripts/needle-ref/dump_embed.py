"""Golden Needle 3 embeddings (float32 JAX reference): the confidence head's probe pool over the
embedding row and every block's lane-mean hidden state, for `[BOS] + text`, L2-normalised.
This matches Cactus's engine `embed()` to cosine ~0.99 (it runs 2-bit weights).

    CACTUS_TELEMETRY=0 python scripts/needle-ref/dump_embed.py ~/.cache/hunch/needle3/golden/embed.json
"""
import json
import os
import sys

os.environ.setdefault("CACTUS_TELEMETRY", "0")
import jax
import jax.numpy as jnp
import numpy as np

from cactus.model import architecture as A
from cactus.model.config import TransformerConfig, ladder_config, ladder_slice
from cactus.model.run import load_checkpoint
from cactus.model.tokenizer import get_tokenizer, BOS_ID

params, saved = load_checkpoint(os.path.expanduser("~/.cache/hunch/needle3/checkpoints/needle3.safetensors"))
base = TransformerConfig(**{**saved.__dict__, "dtype": "float32", "flash": False, "remat": False})
params = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), params)
tok = get_tokenizer(base.vocab_size)


def embed(cfg, p, ids):
    model = A.SimpleAttentionNetwork(cfg)
    tokens = jnp.asarray([ids], jnp.int32)
    mask = A.make_causal_mask(len(ids))

    def f(m, tokens, mask):
        x = m._input_embeddings(tokens)
        kv = m._engram_kv(tokens, mask, False)
        _, hidden = m.stack(x, mask=mask, rope=m._rope(tokens.shape[1]), engram_kv=kv, collect_hidden=True)
        return x, hidden

    x, hidden = model.apply({"params": p}, tokens, mask, method=f)
    cells = jnp.concatenate([x[:, :, None], jnp.transpose(hidden, (1, 2, 0, 3))], axis=2)
    h = p["confidence_head"]
    r = A.probe_pool(cells, jnp.ones((1, len(ids))), h["probes"], h["gain"], h["query"], h["row_bias"], None, jnp.float32)[0]
    return np.asarray(r / jnp.linalg.norm(r)).tolist()


out = []
for depth in (20, 8):
    cfg, p = base, params
    if depth < base.num_layers:
        cfg, p = ladder_config(base, depth), ladder_slice(params, base, depth)
    for text in ["hello world", "weather in Paris"]:
        ids = [BOS_ID] + tok.encode(text)
        out.append({"text": text, "depth": depth, "ids": ids, "embedding": embed(cfg, p, ids)})
with open(sys.argv[1], "w") as f:
    json.dump(out, f)
print(len(out), "embeddings")
