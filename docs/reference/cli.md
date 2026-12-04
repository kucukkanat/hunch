# CLI

```
hunch <command>
```

| command | what it does |
|---|---|
| `convert --hf DIR --name N --tier T [--quant int8] [--pooling cls] [--heads FILE] -o OUT` | Hugging Face BERT checkpoint → `.hunch` |
| `inspect MODEL` | metadata, trained tasks and their metrics as JSON |
| `decide MODEL [REQUEST.json or -]` | answer one Jev request |
| `train MODEL --task task.json --data rows.jsonl -o OUT [--name] [--epochs 30] [--lr 0.005] [--validation 0.2]` | train a task's heads and save the bundle |
| `eval MODEL --task task.json --data rows.jsonl [--zero-shot] [--limit N]` | metrics per question |
| `distill --task task.json --unlabeled states.jsonl --teacher openai\|anthropic --base-url URL --model M [--samples N] [--allow-network] -o OUT` | label states with an LLM |
| `pretrain-spans MODEL --data ner.jsonl -o OUT` | train the generic zero-shot span head |
| `heads MODEL -o FILE` | export generic heads for `convert --heads` |
| `calibrate MODEL --sets task.json:rows.jsonl ... -o OUT` | fit zero-shot temperatures on labeled data |
| `serve MODEL [--port 8787]` | localhost HTTP server, see [HTTP server](./http) |

`--quant` accepts `f32`, `f16`, `int8`, `int4`. Teacher API keys come from `--api-key` or `HUNCH_TEACHER_API_KEY`.
