# CLI

```
hunch <command> [options]
```

Every block below runs as-is in an empty directory once the [CLI is installed](../guide/install#_3-the-cli-optional) and `hunch-nano` and `hunch-small` are in `~/.cache/hunch`. Commands accept a model name (`hunch-small`) or a path to a `.hunch` file. Everything runs offline except the lines that download sample data. Some blocks use [`jq`](https://jqlang.github.io/jq/) to pick fields out of the JSON.

## `inspect`

Metadata, trained tasks and their metrics, as JSON.

```sh
hunch inspect hunch-small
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
  "tasks": {},
  "base_id": "hunch-small@bbddccb7d85cc5e6",
  "file_bytes": 35170424
}
```

## `decide`

Answer one Jev request from a file, or from stdin with `-`. Warnings and timing go to stderr, so stdout stays pipeable.

```sh
cat > req.json <<'JSON'
{
  "state": { "subject": "Charged twice", "body": "Hi, this is Ana. I was charged €49.00 twice for order #482113. I cannot continue until this is fixed." },
  "questions": {
    "team": { "type": "choice", "instructions": "Which team owns this ticket?",
              "criteria": { "payments": "Charges, refunds, invoices", "shipping": "Deliveries and parcels",
                            "account": "Login and profile", "technical": "Bugs and outages" } },
    "urgent": { "type": "noul", "instructions": "Does this ticket need a response within the hour?",
                "criteria": { "true": "The customer is blocked, losing money, or a production system is down",
                              "false": "A question, feedback or minor issue that can wait" } }
  }
}
JSON
hunch decide hunch-small req.json
```

From stdin, building the request with `jq`:

```sh
echo "My parcel was left at the wrong house" > ticket.txt
jq -n --rawfile text ticket.txt '{
  state: $text,
  questions: { team: { type: "choice", instructions: "Which team?",
                       criteria: { payments: "Charges and refunds", shipping: "Parcels and delivery" } } }
}' | hunch decide hunch-small - 2>/dev/null | jq -r '.answers.team.choice'
```
```text
shipping
```

## `train`

Train every question in a task file on JSONL rows and write a new bundle. The input bundle is not modified.

```sh
curl -fsSO https://kucukkanat.com/hunch/playground/datasets/ticket-triage/task.json
curl -fsS https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl -o all-rows.jsonl && head -n 300 all-rows.jsonl > rows.jsonl

hunch train hunch-small --task task.json --data rows.jsonl -o triage.hunch
```
```text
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

With spans (nano, invoice sample), then extracting from a JSON state:

```sh
curl -fsSO https://kucukkanat.com/hunch/playground/datasets/invoice-entities/task.json
curl -fsS https://kucukkanat.com/hunch/playground/datasets/invoice-entities/data.jsonl -o all-rows.jsonl && head -n 300 all-rows.jsonl > rows.jsonl
hunch train hunch-nano --task task.json --data rows.jsonl -o invoices.hunch

cat > req.json <<'JSON'
{
  "state": { "email": { "subject": "Invoice INV-7731",
                        "body": "Hello Studio Moss, please find attached invoice INV-7731 dated 2026-03-14 for $2,310.00. Kind regards, Lumen Cloud GmbH" } },
  "questions": { "entities": { "type": "spans", "instructions": "Extract the invoice fields",
    "criteria": { "vendor": "The company that issued the invoice", "customer": "The company or person being billed",
                  "invoice_number": "Invoice or receipt identifier", "date": "Invoice date", "amount": "Total amount with currency" } } }
}
JSON
hunch decide invoices.hunch req.json 2>/dev/null | jq -c '.answers.entities.spans[] | {label, text, path}'
```
```text
{"label":"customer","text":"Studio Moss","path":"email.body"}
{"label":"invoice_number","text":"INV-7731","path":"email.body"}
{"label":"date","text":"2026-03-14","path":"email.body"}
{"label":"amount","text":"$2,310.00","path":"email.body"}
{"label":"vendor","text":"Lumen Cloud GmbH","path":"email.body"}
{"label":"invoice_number","text":"INV-7731","path":"email.subject"}
```

Several tasks can live in one bundle: train again on the output with another task and `--name`.

```sh
base=https://kucukkanat.com/hunch/playground/datasets
curl -fsS $base/ticket-triage/task.json -o triage-task.json
curl -fsS $base/ticket-triage/data.jsonl -o all-triage.jsonl && head -n 200 all-triage.jsonl > triage.jsonl
curl -fsS $base/moderation/task.json -o moderation-task.json
curl -fsS $base/moderation/data.jsonl -o all-moderation.jsonl && head -n 200 all-moderation.jsonl > moderation.jsonl

hunch train hunch-nano --task triage-task.json --data triage.jsonl -o support.hunch
hunch train support.hunch --task moderation-task.json --data moderation.jsonl --name moderation -o support.hunch
hunch inspect support.hunch | jq -c '.tasks | keys'
```
```text
["moderation","ticket-triage"]
```

| option | default | |
|---|---|---|
| `--task FILE` | | `{ "name", "questions" }` |
| `--data FILE` | | JSONL rows `{ "state", "answers" }` |
| `--name` | task file `name` | stored task name |
| `--epochs` | `30` | |
| `--lr` | `0.005` | |
| `--validation` | `0.2` | held-out fraction for the report |
| `--seed` | `42` | split and shuffle seed |
| `-o, --out FILE` | | output bundle (may be the input) |

## `eval`

Metrics per question. The summary goes to stderr and the full metrics (with confusion matrices) to stdout as JSON. `--zero-shot` ignores trained heads, for a baseline.

```sh
curl -fsSO https://kucukkanat.com/hunch/playground/datasets/ticket-triage/task.json
curl -fsS https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl > all.jsonl
head -n 300 all.jsonl > train.jsonl
tail -n 100 all.jsonl > holdout.jsonl

hunch train hunch-nano --task task.json --data train.jsonl -o triage.hunch 2>/dev/null
hunch eval hunch-nano --task task.json --data holdout.jsonl --zero-shot > baseline.json
hunch eval triage.hunch --task task.json --data holdout.jsonl > trained.json
jq -c '.team.confusion' trained.json
```

## `distill`

Label unlabeled states with an LLM. Input rows are raw states or `{ "state": ... }`. This uses [Ollama](../guide/teachers#distilling-from-an-llm) on its default port:

```sh
cat > task.json <<'JSON'
{ "name": "triage", "questions": {
  "team": { "type": "choice", "instructions": "Which team owns this ticket?",
            "criteria": { "payments": "Charges, refunds and invoices", "shipping": "Parcels, tracking and delivery" } },
  "urgent": { "type": "noul", "instructions": "Does this need a reply within the hour?" } } }
JSON
printf '%s\n' '"Card declined at checkout"' '{"subject":"Lost parcel","body":"Never arrived"}' > states.jsonl

hunch distill --task task.json --unlabeled states.jsonl \
  --teacher openai --base-url http://localhost:11434/v1 --model qwen3:14b --samples 3 -o labeled.jsonl
head -n 1 labeled.jsonl
```

Remote URLs need an explicit opt-in. Without it:

```sh
echo '{"name":"t","questions":{"team":{"type":"choice","criteria":{"a":"","b":""}}}}' > task.json
echo '"hello"' > states.jsonl
hunch distill --task task.json --unlabeled states.jsonl --teacher anthropic \
  --base-url https://api.anthropic.com --model claude-sonnet-5-5 -o labeled.jsonl || true
```
```text
error: [NETWORK_DISABLED] https://api.anthropic.com is not localhost; pass --allow-network to use a remote teacher
```

With it (keys come from `--api-key` or `HUNCH_TEACHER_API_KEY`):

<!-- docs-test: skip needs an Anthropic API key -->
```sh
echo '{"name":"t","questions":{"team":{"type":"choice","criteria":{"payments":"Charges","shipping":"Parcels"}}}}' > task.json
echo '"Where is my refund?"' > states.jsonl
HUNCH_TEACHER_API_KEY="$ANTHROPIC_API_KEY" hunch distill --task task.json --unlabeled states.jsonl \
  --teacher anthropic --base-url https://api.anthropic.com --model claude-sonnet-5-5 --allow-network -o labeled.jsonl
```

## `serve`

<!-- docs-test: skip starts a long-running server -->
```sh
hunch serve hunch-small --port 8787
```
```text
hunch serving on http://127.0.0.1:8787  (POST /v1/decisions, /v1/chat/completions, /v1/messages)
```

Routes and examples: [HTTP server](./http).

## `convert`

Turn a Hugging Face BERT checkpoint (`model.safetensors`, `config.json`, `vocab.txt`) into a `.hunch` bundle.

```sh
base=https://huggingface.co/TaylorAI/bge-micro-v2/resolve/main
mkdir -p bge-micro-v2
for f in config.json vocab.txt model.safetensors; do curl -fsSL -o bge-micro-v2/$f $base/$f; done

hunch convert --hf bge-micro-v2 --pooling mean --quant int4 \
  --name my-nano --tier nano --source TaylorAI/bge-micro-v2 --license MIT -o my-nano.hunch
```
```text
wrote my-nano.hunch (10.3 MB)
```

| option | default | |
|---|---|---|
| `--hf DIR` | | checkpoint directory |
| `--pooling` | `cls` | `cls` or `mean`; use what the encoder was trained with |
| `--quant` | `int8` | `f32`, `f16`, `int8`, `int4` |
| `--max-len` | `512` | token window |
| `--heads FILE` | | attach a generic span head and zero-shot calibration |

## `heads`

Export the generic heads of a bundle (about 1.7 MB), to attach them to a freshly converted encoder with `convert --heads`.

```sh
hunch heads hunch-nano -o nano.heads

base=https://huggingface.co/TaylorAI/bge-micro-v2/resolve/main
mkdir -p bge-micro-v2
for f in config.json vocab.txt model.safetensors; do curl -fsSL -o bge-micro-v2/$f $base/$f; done
hunch convert --hf bge-micro-v2 --pooling mean --quant int4 --name my-nano --tier nano --heads nano.heads -o my-nano.hunch
hunch inspect my-nano.hunch | jq .span_head
```
```text
wrote nano.heads (1.7 MB)
wrote my-nano.hunch (10.3 MB)
true
```

## `pretrain-spans`

Train the generic span head used for zero-shot extraction. Each row holds a text, its spans, and the label set to score against (positives plus negatives). A toy run:

```sh
cat > ner.jsonl <<'JSONL'
{"state":"Ada Lovelace worked with Charles Babbage in London","answers":{"spans":[{"label":"person","text":"Ada Lovelace"},{"label":"person","text":"Charles Babbage"},{"label":"location","text":"London"}],"labels":["person","location","organization","date"]}}
{"state":"Acme Corp opened an office in Berlin in March 2024","answers":{"spans":[{"label":"organization","text":"Acme Corp"},{"label":"location","text":"Berlin"},{"label":"date","text":"March 2024"}],"labels":["person","location","organization","date"]}}
{"state":"Grace Hopper joined the Navy in 1943","answers":{"spans":[{"label":"person","text":"Grace Hopper"},{"label":"organization","text":"the Navy"},{"label":"date","text":"1943"}],"labels":["person","location","organization","date"]}}
JSONL
hunch pretrain-spans hunch-nano --data ner.jsonl --epochs 3 -o spans-nano.hunch
```

The published heads were trained on 4,000 rows of [Pile-NER](https://huggingface.co/datasets/urchade/pile-mistral-v0.1), converted with `scripts/prepare-ner.ts` from the repository, which took about two hours on two CPU cores.

## `calibrate`

Fit the zero-shot temperatures (`zero_shot.scale`, `zero_shot.noul_scale`) on labeled data from any number of tasks. Use data that is *not* your evaluation set.

```sh
base=https://kucukkanat.com/hunch/playground/datasets
for d in moderation smart-home; do
  curl -fsS $base/$d/task.json -o $d-task.json
  curl -fsS $base/$d/data.jsonl -o all-$d.jsonl && head -n 200 all-$d.jsonl > $d.jsonl
done
hunch calibrate hunch-small --sets moderation-task.json:moderation.jsonl smart-home-task.json:smart-home.jsonl -o calibrated.hunch
```
```text
zero-shot scale=23.0 noul_scale=23.0
```
