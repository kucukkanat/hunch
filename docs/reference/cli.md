# CLI

```
hunch [--gpu] <command>
```

`--gpu` runs on the GPU (Metal, Vulkan or DirectX through wgpu). Models are paths or names (`needle-8` → `$HUNCH_HOME/needle-8.hunch`, default `~/.cache/hunch`).

| command | what |
|---|---|
| `download [--dir D]` | fetch Needle 3's checkpoint and tokenizer from Hugging Face (Apache-2.0) into `~/.cache/hunch/needle3` |
| `import [--dir D] [--depth 20] [--quant cq4] [--name N] -o F` | build a bundle: `--depth` 2 to 20 layers, `--quant` `f16`, `q8`, `q4`, `cq4` or `cq2` |
| `inspect MODEL` | print model info |
| `decide MODEL [REQUEST\|-] [--think]` | answer a Jev request (file or stdin) |
| `call MODEL --tools tools.json QUERY [--system S] [--no-think]` | call tools |
| `embed MODEL TEXT...` | print embeddings |
| `train MODEL --task task.json --data rows.jsonl -o F` | post-train a LoRA adapter |
| `eval MODEL --task task.json --data rows.jsonl [--limit N]` | metrics per question |
| `distill --task task.json --unlabeled states.jsonl --model M -o F` | label states with an LLM teacher |
| `generate --task task.json --count N --model M -o F` | invent and label rows with an LLM teacher |
| `serve MODEL [--port 8787]` | [HTTP server](./http) |

`train` options: `--name`, `--steps 300` (or `--epochs N`), `--lr 2e-3`, `--batch 8`, `--validation 0.2`, `--rank 16`, `--depth`, `--limit`, `--seed 42`, `--skip-baseline`. It prints the zero-shot and trained validation metrics and writes the bundle with the adapter.

Teacher options (`distill`, `generate`): `--teacher openai|anthropic`, `--base-url` (default Ollama's `http://localhost:11434/v1`), `--model`, `--api-key` (or `HUNCH_TEACHER_API_KEY`), `--allow-network` (required for non-localhost URLs). `distill` also takes `--samples N` for soft labels; `generate` takes `--batch` (inputs per call).

```sh
hunch import --depth 4 -o tiny.hunch
echo '[{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]' > tools.json
hunch call tiny.hunch --tools tools.json "Weather in Oslo?"
hunch embed tiny.hunch "hello" | head -c 80
```
