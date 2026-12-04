# HTTP server

The server binds to **127.0.0.1 only**, has no authentication and serves one model. Start it in one terminal (with the [CLI installed](../guide/install#_3-the-cli-optional)):

<!-- docs-test: skip starts a long-running server -->
```sh
hunch serve hunch-small --port 8787
```

Every example below is complete while that server runs. Outputs are real, from `hunch-small`.

| route | compatible with |
|---|---|
| `POST /v1/decisions` | Jev Decisions API |
| `POST /api/alpha/decisions` | OpenRouter's Jev route (alias) |
| `POST /v1/chat/completions` | OpenAI Chat Completions with `response_format: json_schema` |
| `POST /v1/messages` | Anthropic Messages with a tool `input_schema` |
| `GET /v1/models` | OpenAI model list |
| `GET /` | model info (same as `hunch inspect`) |

## `POST /v1/decisions`

```sh
curl -s http://127.0.0.1:8787/v1/decisions -H 'content-type: application/json' -d '{
  "state": { "subject": "Parcel lost", "body": "Tracking says delivered but nothing is here" },
  "questions": {
    "team": { "type": "choice", "instructions": "Which team owns this ticket?",
              "criteria": { "payments": "Charges, refunds, invoices", "shipping": "Deliveries and parcels",
                            "account": "Login and profile", "technical": "Bugs and outages" } }
  }
}'
```
```json
{
  "id": "dec-…",
  "model": "hunch-small",
  "provider": "hunch",
  "answers": {
    "team": { "type": "choice", "choice": "shipping",
              "probabilities": { "payments": 0.0022, "shipping": 0.9949, "account": 0.0012, "technical": 0.0017 }, "confidence": 0.9898 }
  },
  "usage": { "input_tokens": 15, "output_tokens": 0, "cost": 0.0 }
}
```

The same call from TypeScript with plain `fetch` (no SDK):

```ts
const res = await fetch("http://127.0.0.1:8787/v1/decisions", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({
    state: "The app crashes every time I open the settings page",
    questions: {
      team: {
        type: "choice",
        instructions: "Which team owns this ticket?",
        criteria: { payments: "Charges and refunds", shipping: "Parcels and delivery", technical: "Bugs, crashes and errors" },
      },
      urgent: { type: "noul", instructions: "Does this need a reply within the hour?" },
    },
  }),
});
const decision = await res.json();
console.log(decision.answers.team.choice, decision.answers.urgent.noul);
```

Hunch extensions in the request: `strict` (error instead of a `ZERO_SHOT_FALLBACK` warning) and `task` (only use heads from that trained task). An untrained base model has no tasks, so `strict` never triggers there, while pinning an unknown task is an error:

```sh
curl -s http://127.0.0.1:8787/v1/decisions -H 'content-type: application/json' -d '{
  "task": "triage", "strict": true,
  "state": "My card was declined",
  "questions": { "team": { "type": "choice", "instructions": "Which team?",
                           "criteria": { "payments": "Charges", "shipping": "Parcels" } } }
}'
```
```json
{ "error": { "code": "INVALID_REQUEST", "message": "invalid request: unknown task `triage`", "type": "INVALID_REQUEST" } }
```

## `POST /api/alpha/decisions`

The same handler under OpenRouter's path, so code written against Jev on OpenRouter only needs a new base URL. The `model` field is echoed back.

```sh
curl -s http://127.0.0.1:8787/api/alpha/decisions -H 'content-type: application/json' -d '{
  "model": "typesafe/jev-1.13",
  "state": "The app crashes on startup",
  "questions": { "bug": { "type": "noul", "instructions": "Is this a bug report?",
                          "criteria": { "true": "Describes a crash, error or broken feature", "false": "Something else" } } }
}'
```
```json
{
  "id": "dec-…",
  "model": "typesafe/jev-1.13",
  "provider": "hunch",
  "answers": { "bug": { "type": "noul", "noul": 0.9999 } },
  "usage": { "input_tokens": 7, "output_tokens": 0, "cost": 0.0 }
}
```

## `POST /v1/chat/completions`

For tools built on OpenAI structured outputs. The JSON Schema becomes questions, the user messages become the state, and the reply's `content` is the answers as JSON.

| schema property | question |
|---|---|
| `boolean` | noul (`true = …` / `false = …` description lines become criteria) |
| `string` with `enum` | choice (`- option: description` lines become criteria) |
| `integer` with `enum` or `maximum` | score (`0 = …` lines become levels) |
| `array` of `{ label (enum), text }` | spans |

```sh
curl -s http://127.0.0.1:8787/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "hunch",
  "messages": [{ "role": "user", "content": "The whole website shows error 500 for our team" }],
  "response_format": { "type": "json_schema", "json_schema": { "name": "triage", "schema": {
    "type": "object",
    "properties": {
      "team": { "type": "string", "enum": ["payments", "shipping", "account", "technical"],
                "description": "Which team owns this ticket?\n- payments: Charges, refunds, invoices\n- shipping: Deliveries and parcels\n- account: Login and profile\n- technical: Bugs and outages" },
      "severity": { "type": "integer", "enum": [0, 1, 2, 3],
                    "description": "How severe is the impact on the customer?\n0 = Cosmetic issue or a question\n1 = Degraded experience with a workaround\n2 = Customer is blocked\n3 = Outage or data loss" }
    }
  } } }
}' | jq '{content: .choices[0].message.content, usage}'
```
```json
{
  "content": "{\"team\":\"technical\",\"severity\":3}",
  "usage": { "prompt_tokens": 11, "completion_tokens": 0, "total_tokens": 11 }
}
```

The full decision, with probabilities, is in the response's `hunch` field.

With the official OpenAI SDK (`bun add openai`):

```ts
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8787/v1", apiKey: "unused" });

const schema = {
  type: "object",
  additionalProperties: false,
  required: ["team", "urgent"],
  properties: {
    team: {
      type: "string",
      enum: ["payments", "shipping", "technical"],
      description: "Which team owns this ticket?\n- payments: Charges and refunds\n- shipping: Parcels and delivery\n- technical: Bugs and outages",
    },
    urgent: { type: "boolean", description: "Does this need a reply within the hour?" },
  },
};

const r = await client.chat.completions.create({
  model: "hunch",
  messages: [{ role: "user", content: "Checkout throws an error and nobody can pay" }],
  response_format: { type: "json_schema", json_schema: { name: "triage", schema } },
});
console.log(JSON.parse(r.choices[0].message.content!));
```

Requests without a schema are rejected:

```sh
curl -s http://127.0.0.1:8787/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "hunch", "messages": [{"role": "user", "content": "Hello"}]}'
```
```json
{ "error": { "code": "INVALID_REQUEST", "message": "Hunch answers structured questions only: send response_format {type: json_schema, json_schema: {schema}}", "type": "INVALID_REQUEST" } }
```

## `POST /v1/messages`

For tools built on Anthropic tool use. The tool named by `tool_choice` (or the first tool) supplies the schema, and the answers come back as a `tool_use` block.

```sh
curl -s http://127.0.0.1:8787/v1/messages -H 'content-type: application/json' -d '{
  "model": "hunch",
  "max_tokens": 256,
  "messages": [{ "role": "user", "content": "I was charged twice for order 4821" }],
  "tools": [{ "name": "route", "input_schema": { "type": "object", "properties": {
    "team": { "type": "string", "enum": ["payments", "shipping"],
              "description": "Which team owns it?\n- payments: Charges and refunds\n- shipping: Parcels and delivery" },
    "urgent": { "type": "boolean", "description": "Does this need a reply within the hour?" }
  } } }],
  "tool_choice": { "type": "tool", "name": "route" }
}'
```
```json
{
  "id": "msg_dec-…",
  "type": "message",
  "role": "assistant",
  "model": "hunch",
  "content": [{ "type": "tool_use", "id": "toolu_dec-…", "name": "route",
                "input": { "team": "payments", "urgent": false } }],
  "stop_reason": "tool_use",
  "usage": { "input_tokens": 10, "output_tokens": 0 }
}
```

With the official Anthropic SDK (`bun add @anthropic-ai/sdk`):

```ts
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({ baseURL: "http://127.0.0.1:8787", apiKey: "unused" });

const msg = await client.messages.create({
  model: "hunch",
  max_tokens: 256,
  messages: [{ role: "user", content: "The courier left my parcel at the wrong house" }],
  tools: [{
    name: "route",
    input_schema: {
      type: "object",
      properties: {
        team: {
          type: "string",
          enum: ["payments", "shipping"],
          description: "Which team owns it?\n- payments: Charges and refunds\n- shipping: Parcels and delivery",
        },
      },
    },
  }],
  tool_choice: { type: "tool", name: "route" },
});

const block = msg.content.find((b) => b.type === "tool_use");
console.log(block?.type === "tool_use" ? block.input : msg.content);
```

## Hunch as a teacher

These routes accept exactly what Hunch's teachers send, so one Hunch can label data for another: for example a big trained model labeling rows for a nano model you ship to the browser. This script starts its own teacher server on port 8788, distills, trains, and shuts the server down:

```sh
cat > task.json <<'JSON'
{ "name": "triage", "questions": {
  "team": { "type": "choice", "instructions": "Which team owns this ticket?",
            "criteria": { "payments": "Charges, refunds and invoices", "shipping": "Parcels, tracking and delivery" } } } }
JSON
printf '%s\n' '"Card declined twice"' '"Refund still missing"' '"Parcel never arrived"' '"Box arrived crushed"' > states.jsonl

hunch serve hunch-small --port 8788 2>/dev/null &
teacher=$!
trap 'kill $teacher' EXIT
sleep 2

hunch distill --task task.json --unlabeled states.jsonl --teacher openai \
  --base-url http://127.0.0.1:8788/v1 --model hunch --samples 3 -o labeled.jsonl
hunch train hunch-nano --task task.json --data labeled.jsonl --validation 0 -o nano-triage.hunch
hunch inspect nano-triage.hunch | jq -c '.tasks | keys'
```
```text
wrote 4 labeled rows to labeled.jsonl
["triage"]
```

## `GET /v1/models` and `GET /`

```sh
curl -s http://127.0.0.1:8787/v1/models
curl -s http://127.0.0.1:8787/ | jq '{name, tier, max_tokens, tasks: (.tasks | keys)}'
```
```json
{ "object": "list", "data": [{ "id": "hunch-small", "object": "model", "owned_by": "hunch" }] }
{ "name": "hunch-small", "tier": "small", "max_tokens": 512, "tasks": [] }
```

## Errors

Errors are JSON with a stable code: status 400 for bad requests, 501 for unsupported features.

```sh
curl -s -w '\nHTTP %{http_code}\n' http://127.0.0.1:8787/v1/decisions -H 'content-type: application/json' \
  -d '{"state": "x", "questions": {"t": {"type": "score", "criteria": ["only one"]}}}'
```
```text
{"error":{"code":"INVALID_CRITERIA","message":"invalid criteria for question `t`: score needs at least two levels","type":"INVALID_CRITERIA"}}
HTTP 400
```
