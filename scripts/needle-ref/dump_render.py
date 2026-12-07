"""Golden tool-schema canonicalisation from Cactus's engine (`runtime.render`), for the Rust
prompt renderer's parity test.

    CACTUS_TELEMETRY=0 python scripts/needle-ref/dump_render.py ~/.cache/hunch/needle3/golden/render.json
"""
import json
import os
import sys

os.environ.setdefault("CACTUS_TELEMETRY", "0")
from cactus.agent import runtime

P = lambda props, req=None: {"type": "object", "properties": props, **({"required": req} if req else {})}
tools = [
    [{"name": "get_weather", "description": "Get the current weather for a city.", "parameters": P({"city": {"type": "string"}}, ["city"])}],
    [{"name": "f", "parameters": P({"a": {"type": "string"}})}],
    [{"type": "function", "function": {"name": "f", "description": "d", "parameters": P({"a": {"type": "string", "enum": ["x", "y"]}}, ["a"])}}],
    [{"name": "set", "parameters": P({
        "a": {"type": "integer", "minimum": 1},
        "b": {"type": "number", "maximum": 5.5, "description": "Rate."},
        "c": {"type": "integer", "minimum": 0, "maximum": 10, "description": "How many"},
        "d": {"type": "string", "format": "date", "default": "ab"},
        "e": {"type": "array", "items": {"type": "string", "enum": ["x", "y"]}, "minItems": 1, "maxItems": 3},
        "f": {"type": "object", "properties": {"g": {"type": "string"}}, "required": ["g"]},
        "h": {"type": "string", "const": "k"},
        "i": {"type": ["string", "null"]},
        "j": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "multipleOf": 0.5},
        "k": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        "m": {"type": "number", "minimum": -2.5, "maximum": 2.5},
        "n": {"type": "string", "minLength": 3},
        "n2": {"type": "string", "maxLength": 9},
        "n3": {"type": "string", "minLength": 2, "maxLength": 9},
        "o": {"type": "array", "items": {"type": "integer", "minimum": 0}},
        "o2": {"type": "array", "items": {"type": "string"}, "minItems": 2},
        "o3": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "p": {"type": "integer", "enum": [1, 2, 3]},
        "q": {"type": "object"},
        "r": {"type": "number", "exclusiveMinimum": 0},
        "s": {"type": "number", "exclusiveMaximum": 9},
        "t": {"type": "string", "format": "date-time"},
        "u": {"type": "string", "format": "email"},
        "v": {"type": "string", "format": "time"},
        "w": {"type": "string", "description": "Name", "enum": ["a"], "default": "a"},
        "x": {"type": "boolean", "description": "Flag?"},
    }, ["a", "zz"])}],
    [{"name": "a", "description": " spaced ", "parameters": P({})}, {"name": "b", "description": "two"}],
]
out = [{"tools": t, "rendered": runtime.render("", json.dumps(t), "[]")["tools"]} for t in tools]
with open(sys.argv[1], "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
for o in out:
    print(o["rendered"][:3000])
