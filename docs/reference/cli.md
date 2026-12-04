# CLI

```
hunch <command> [options]
```

Every command runs offline. Outputs below are real, with long JSON trimmed.

## `convert`

Turn a Hugging Face BERT checkpoint (`model.safetensors`, `config.json`, `vocab.txt`) into a `.hunch` bundle.

```sh
hunch convert --hf ./bge-micro-v2 --pooling mean --quant int4 \
  --name hunch-nano --tier nano --source TaylorAI/bge-micro-v2 --license MIT \
  --heads assets/heads/hunch-nano.heads -o hunch-nano.hunch
```
```
wrote hunch-nano.hunch (10.3 MB)
```

| option | default | |
|---|---|---|
| `--hf DIR` | | checkpoint directory |
| `--pooling` | `cls` | `cls` or `mean`; use what the encoder was trained with |
| `--quant` | `int8` | `f32`, `f16`, `int8`, `int4` |
| `--max-len` | `512` | token window |
| `--heads FILE` | | attach a generic span head and zero-shot calibration |

## `inspect`

```sh
hunch inspect triage.hunch
```
```json
{
  "name": "hunch-small",
  "tier": "small",
  "source": "BAAI/bge-small-en-v1.5",
  "source_license": "MIT",
  "hidden": 384,
  "layers": 12,
  "max_tokens": 512,
  "quant": "int8",
  "span_head": true,
  "zero_shot": { "scale": 30.0, "noul_scale": 30.0 },
  "tasks": {
    "ticket-triage": {
      "questions": { "…": "…" },
      "metrics": { "urgent": { "accuracy": 0.9667 }, "team": { "accuracy": 1.0 }, "severity": { "accuracy": 0.8667 } },
      "examples": 240,
      "method": "head"
    }
  },
  "base_id": "hunch-small@bbddccb7d85cc5e6",
  "file_bytes": 35170424
}
```

## `decide`

Answer one Jev request from a file, or from stdin with `-`. Warnings and timing go to stderr, so stdout stays pipeable.

```sh
hunch decide triage.hunch req.json
```

```json
// req.json
{
  "state": { "subject": "Charged twice", "body": "Hi, this is Ana. I was charged €49.00 twice for order #482113. I cannot continue until this is fixed." },
  "questions": {
    "team": { "type": "choice", "instructions": "Which team owns this ticket?",
              "criteria": { "payments": "Charges, refunds, invoices", "shipping": "Deliveries and parcels", "account": "Login and profile", "technical": "Bugs and outages" } },
    "urgent": { "type": "noul", "instructions": "Does this ticket need a response within the hour?",
                "criteria": { "true": "The customer is blocked, losing money, or a production system is down", "false": "A question, feedback or minor issue that can wait" } },
    "sentiment": { "type": "choice", "instructions": "How does the customer feel?", "criteria": { "calm": "Neutral tone", "upset": "Frustrated or angry" } }
  }
}
```

```
warning [ZERO_SHOT_FALLBACK]: `sentiment` is not part of a trained task; answered zero-shot
(145.479161ms)
```
```json
{
  "id": "dec-9bf12e32b95c0001",
  "model": "hunch-small",
  "provider": "hunch",
  "answers": {
    "team": { "type": "choice", "choice": "payments",
              "probabilities": { "payments": 1.0, "shipping": 0.0, "account": 0.0, "technical": 0.0 }, "confidence": 1.0 },
    "urgent": { "type": "noul", "noul": 0.6369 },
    "sentiment": { "type": "choice", "choice": "upset", "probabilities": { "calm": 0.0638, "upset": 0.9362 }, "confidence": 0.8806 }
  },
  "usage": { "input_tokens": 37, "output_tokens": 0, "cost": 0.0 },
  "warnings": [{ "code": "ZERO_SHOT_FALLBACK", "question": "sentiment", "message": "`sentiment` is not part of a trained task; answered zero-shot" }]
}
```

Pipe from other tools (this prints each extracted field as one line):

```sh
jq -n --arg t "$(cat email.txt)" '{state: $t, questions: $q}' --argjson q "$(jq .questions task.json)" \
  | hunch decide invoices.hunch - 2>/dev/null | jq -c '.answers.entities.spans[] | {label, text}'
```
```
{"label":"customer","text":"Studio Moss"}
{"label":"invoice_number","text":"INV-7731"}
{"label":"date","text":"2026-03-14"}
{"label":"amount","text":"$2,310.00"}
{"label":"vendor","text":"Lumen Cloud GmbH"}
```

Spans in a JSON state come back with the `path` they were found in:

```json
// state: { "email": { "subject": "Invoice INV-7731", "body": "Hello Studio Moss, please find attached invoice INV-7731 dated 2026-03-14 for $2,310.00. Kind regards, Lumen Cloud GmbH" } }
"spans": [
  { "label": "customer",       "text": "Studio Moss",      "start": 6,   "end": 17,  "probability": 0.9987, "path": "email.body" },
  { "label": "invoice_number", "text": "INV-7731",         "start": 48,  "end": 56,  "probability": 1.0,    "path": "email.body" },
  { "label": "date",           "text": "2026-03-14",       "start": 63,  "end": 73,  "probability": 0.9998, "path": "email.body" },
  { "label": "amount",         "text": "$2,310.00",        "start": 78,  "end": 87,  "probability": 1.0,    "path": "email.body" },
  { "label": "vendor",         "text": "Lumen Cloud GmbH", "start": 103, "end": 119, "probability": 0.9969, "path": "email.body" },
  { "label": "invoice_number", "text": "INV-7731",         "start": 8,   "end": 16,  "probability": 0.9997, "path": "email.subject" }
]
```

## `train`

Train every question in `task.json` on JSONL rows and write a new bundle. The input bundle is not modified.

```sh
hunch train models/hunch-small.hunch --task datasets/ticket-triage/task.json --data triage.jsonl -o triage.hunch
```
```
  encoded 300 examples
  urgent               epoch  30/30 loss 0.0005
  team                 epoch  30/30 loss 0.0001
  severity             epoch  30/30 loss 0.0723
trained on 240 examples, validated on 60 (12.6s)
zero-shot:
  urgent               accuracy=0.75  macro_f1=0.6975  ece=0.1205  n=60
  team                 accuracy=0.95  macro_f1=0.9514  ece=0.1075  n=60
  severity             accuracy=0.4167  macro_f1=0.3537  ece=0.2328  mae=0.9522  n=60
trained:
  urgent               accuracy=0.9667  macro_f1=0.9647  ece=0.0217  n=60
  team                 accuracy=1.0  macro_f1=1.0  ece=0.0003  n=60
  severity             accuracy=0.8667  macro_f1=0.8784  ece=0.1166  mae=0.2188  n=60
wrote triage.hunch (35.2 MB)
```

With spans (nano, invoice sample):

```sh
hunch train models/hunch-nano.hunch --task datasets/invoice-entities/task.json --data invoices.jsonl -o invoices.hunch
```
```
  encoded 300 examples
  entities             epoch  12/12 loss 0.0002
  currency             epoch  30/30 loss 0.0004
trained on 240 examples, validated on 60 (21.8s)
zero-shot:
  entities             precision=0.0  recall=0.0  f1=0.0  n=60
  currency             accuracy=0.8167  macro_f1=0.7908  ece=0.1605  n=60
trained:
  entities             precision=1.0  recall=0.9733  f1=0.9865  n=60
  currency             accuracy=0.9667  macro_f1=0.9652  ece=0.0283  n=60
wrote invoices.hunch (10.6 MB)
```

Several tasks can live in one bundle: train again on the output with another `--task` and `--name`.

```sh
hunch train triage.hunch --task moderation/task.json --data moderation.jsonl --name moderation -o support.hunch
hunch inspect support.hunch | jq -c '.tasks | keys'
```
```
["moderation","ticket-triage"]
```

| option | default | |
|---|---|---|
| `--task FILE` | | `{ "name", "questions" }` |
| `--data FILE` | | JSONL rows `{ "state", "answers" }` |
| `--name` | task.json `name` | stored task name |
| `--epochs` | `30` | |
| `--lr` | `0.005` | |
| `--validation` | `0.2` | held-out fraction for the report |
| `--seed` | `42` | split and shuffle seed |

## `eval`

```sh
hunch eval triage.hunch --task task.json --data holdout.jsonl
```
```
100 examples (4.1s):
  urgent               accuracy=0.96  macro_f1=0.9576  ece=0.036  n=100
  team                 accuracy=1.0  macro_f1=1.0  ece=0.0001  n=100
  severity             accuracy=0.86  macro_f1=0.8427  ece=0.1018  mae=0.259  n=100
```

Compare with the untrained baseline using `--zero-shot`:

```sh
hunch eval models/hunch-small.hunch --task task.json --data holdout.jsonl --zero-shot
```
```
100 examples (4.2s):
  urgent               accuracy=0.62  macro_f1=0.5476  ece=0.1528  n=100
  team                 accuracy=0.96  macro_f1=0.9554  ece=0.1085  n=100
  severity             accuracy=0.39  macro_f1=0.3307  ece=0.2295  mae=0.8717  n=100
```

The full metrics (including confusion matrices) are printed to stdout as JSON: `hunch eval ... | jq .team.confusion`.

## `distill`

Label unlabeled states with an LLM. Input rows are raw states or `{ "state": ... }`.

```sh
printf '"Card declined at checkout"\n{"subject":"Lost parcel","body":"Never arrived"}\n' > states.jsonl

hunch distill --task task.json --unlabeled states.jsonl \
  --teacher openai --base-url http://localhost:11434/v1 --model qwen3:14b --samples 3 -o labeled.jsonl
```
```
wrote 2 labeled rows to labeled.jsonl
```
```json
{
  "state": "Card declined at checkout",
  "answers": {
    "urgent": 0.0,
    "team": { "probabilities": { "payments": 1.0, "shipping": 0.0, "account": 0.0, "technical": 0.0 } },
    "severity": { "probabilities": { "0": 1.0, "1": 0.0, "2": 0.0, "3": 0.0 } }
  }
}
```

Anthropic-style APIs, and remote URLs, need the dialect and an explicit opt-in:

```sh
hunch distill --task task.json --unlabeled states.jsonl --teacher anthropic \
  --base-url https://api.anthropic.com --model claude-sonnet-5-5 -o labeled.jsonl
```
```
error: [NETWORK_DISABLED] https://api.anthropic.com is not localhost; pass --allow-network to use a remote teacher
```
```sh
HUNCH_TEACHER_API_KEY=sk-ant-... hunch distill ... --teacher anthropic \
  --base-url https://api.anthropic.com --model claude-sonnet-5-5 --allow-network -o labeled.jsonl
```

Then train on the output like any other rows: `hunch train base.hunch --task task.json --data labeled.jsonl -o tuned.hunch`.

## `serve`

```sh
hunch serve triage.hunch --port 8787
```
```
hunch serving on http://127.0.0.1:8787  (POST /v1/decisions, /v1/chat/completions, /v1/messages)
```

Routes and examples: [HTTP server](./http).

## `pretrain-spans`

Train the generic span head used for zero-shot extraction. Rows hold a text, its spans, and the label set to score against (positives plus negatives):

```json
{"state": "Ada Lovelace worked with Charles Babbage in London", "answers": {"spans": [{"label": "person", "start": 0, "end": 12}, {"label": "person", "start": 25, "end": 40}, {"label": "location", "start": 44, "end": 50}], "labels": ["person", "location", "organization", "date"]}}
```

```sh
bun scripts/prepare-ner.ts pile-mistral.json ner.jsonl 4000 96   # GLiNER-format data -> rows
hunch pretrain-spans models/raw-small.hunch --data ner.jsonl --lr 0.001 -o spans-small.hunch
```
```
  epoch 1/12 loss 0.0243 (533.8s)
  ...
validation: {"n":400,"precision":0.3205,"recall":0.0614,"f1":0.103,"gold":2852,"predicted":546}
```

## `heads`

Export the generic heads of a bundle (about 1.7 MB) so they can be attached to a freshly converted encoder with `convert --heads`.

```sh
hunch heads spans-small.hunch -o assets/heads/hunch-small.heads
```
```
wrote assets/heads/hunch-small.heads (1.7 MB)
```

## `calibrate`

Fit the zero-shot temperatures (`zero_shot.scale`, `zero_shot.noul_scale`) on labeled data from any number of tasks. Use data that is *not* your evaluation set.

```sh
hunch calibrate models/hunch-small.hunch \
  --sets moderation/task.json:moderation.jsonl smart-home/task.json:smart-home.jsonl -o hunch-small.hunch
```
```
zero-shot scale=23.0 noul_scale=23.0
```
