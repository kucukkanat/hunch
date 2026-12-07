"""Golden SentencePiece encodings for the Rust tokenizer's parity test.

    python scripts/needle-ref/dump_tokenizer.py ~/.cache/hunch/needle3/golden/tokenizer.json
"""
import glob
import json
import os
import sys

import sentencepiece as spm

sp = spm.SentencePieceProcessor()
sp.Load(os.path.expanduser("~/.cache/hunch/needle3/tokenizer/tokenizer.model"))

texts = [
    "", " ", "  ", "a", "hello world", "  leading and trailing  ", "tabs\tand\nnewlines\r\n",
    "<|im_start|>user\nWhat's the weather in Lagos?<|im_end|>\n<|im_start|>assistant\n",
    "<tools>[{\"name\":\"get_weather\",\"parameters\":{\"city\":\"string\"}}]</tools>",
    "<think>\nx\n</think>\n<tool_call>[]</tool_call>", "<|im_start|><|im_end|>", "<|im_startx",
    "Ünïcödé — “quotes” and emoji 🎉🚀, 中文字符, العربية, हिन्दी, 日本語のテキスト",
    "numbers 12345 3.14159 -7 1e10 0x1F", "CamelCaseIdentifiers snake_case_names kebab-case",
    "a\u0000b", " nbsp", "zero​width", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 math", "é combining",
]
for path in sorted(glob.glob("datasets/*/data.jsonl")):
    with open(path) as f:
        for i, line in enumerate(f):
            if i >= 40:
                break
            texts.append(line.strip())
            for v in json.loads(line).values():
                if isinstance(v, str):
                    texts.append(v)

out = [{"text": t, "ids": sp.Encode(t, out_type=int)} for t in texts]
pieces = [sp.IdToPiece(i) for i in range(sp.GetPieceSize())]
with open(sys.argv[1], "w") as f:
    json.dump({"cases": out, "decode_check": [sp.Decode(c["ids"]) for c in out]}, f, ensure_ascii=False)
print(len(out), "cases")
