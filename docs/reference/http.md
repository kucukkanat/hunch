# HTTP server

```sh
hunch serve triage.hunch --port 8787
```

The server binds to **127.0.0.1 only**, has no authentication and serves one model. Responses below are real, from a small-tier model trained on the ticket-triage sample.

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
curl -s localhost:8787/v1/decisions -H 'content-type: application/json' -d '{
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
  "id": "dec-9bf12e32b95c0001",
  "model": "hunch-small",
  "provider": "hunch",
  "answers": {
    "team": { "type": "choice", "choice": "shipping",
              "probabilities": { "payments": 0.0, "shipping": 1.0, "account": 0.0, "technical": 0.0 }, "confidence": 1.0 }
  },
  "usage": { "input_tokens": 15, "output_tokens": 0, "cost": 0.0 }
}
```

Hunch extensions in the request: `strict` (error instead of `ZERO_SHOT_FALLBACK`) and `task` (only use heads from that trained task).

```sh
curl -s localhost:8787/v1/decisions -H 'content-type: application/json' \
  -d '{"task": "ticket-triage", "strict": true, "state": "My card was declined", "questions": { ... }}'
```

From TypeScript, without the SDK:

```ts
const res = await fetch("http://127.0.0.1:8787/v1/decisions", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({ state, questions }),
}).then((r) => r.json());
```

## `POST /api/alpha/decisions`

The same handler under OpenRouter's path, so code written against Jev on OpenRouter only needs a new base URL. The `model` field is echoed back.

```sh
curl -s localhost:8787/api/alpha/decisions -H 'content-type: application/json' -d '{
  "model": "typesafe/jev-1.13",
  "state": "The app crashes on startup",
  "questions": { "bug": { "type": "noul", "instructions": "Is this a bug report?" } }
}'
```
```json
{
  "id": "dec-9ef12e32be750002",
  "model": "typesafe/jev-1.13",
  "provider": "hunch",
  "answers": { "bug": { "type": "noul", "noul": 0.6359 } },
  "usage": { "input_tokens": 7, "output_tokens": 0, "cost": 0.0 },
  "warnings": [{ "code": "ZERO_SHOT_FALLBACK", "question": "bug", "message": "`bug` is not part of a trained task; answered zero-shot" }]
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
curl -s localhost:8787/v1/chat/completions -H 'content-type: application/json' -d '{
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
}'
```
```json
{
  "id": "chatcmpl-dec-9df12e32bcc20003",
  "object": "chat.completion",
  "created": 1796373353,
  "model": "hunch",
  "choices": [{
    "index": 0,
    "message": { "role": "assistant", "content": "{\"team\":\"technical\",\"severity\":1}" },
    "finish_reason": "stop"
  }],
  "usage": { "prompt_tokens": 11, "completion_tokens": 0, "total_tokens": 11 },
  "hunch": { "…": "the full decision response, with probabilities" }
}
```

With the OpenAI SDK:

```ts
import OpenAI from "openai";
const client = new OpenAI({ baseURL: "http://127.0.0.1:8787/v1", apiKey: "unused" });
const r = await client.chat.completions.create({
  model: "hunch",
  messages: [{ role: "user", content: ticketText }],
  response_format: { type: "json_schema", json_schema: { name: "triage", schema } },
});
JSON.parse(r.choices[0].message.content!); // { team: "technical", severity: 1 }
```

Requests without a schema are rejected:

```json
{ "error": { "code": "INVALID_REQUEST", "message": "Hunch answers structured questions only: send response_format {type: json_schema, json_schema: {schema}}", "type": "INVALID_REQUEST" } }
```

## `POST /v1/messages`

For tools built on Anthropic tool use. The tool named by `tool_choice` (or the first tool) supplies the schema, and the answers come back as a `tool_use` block.

```sh
curl -s localhost:8787/v1/messages -H 'content-type: application/json' -d '{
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
  "id": "msg_dec-98f12e32b4430004",
  "type": "message",
  "role": "assistant",
  "model": "hunch",
  "content": [{ "type": "tool_use", "id": "toolu_dec-98f12e32b4430004", "name": "route",
                "input": { "team": "payments", "urgent": true } }],
  "stop_reason": "tool_use",
  "usage": { "input_tokens": 10, "output_tokens": 0 }
}
```

With the Anthropic SDK:

```ts
import Anthropic from "@anthropic-ai/sdk";
const client = new Anthropic({ baseURL: "http://127.0.0.1:8787", apiKey: "unused" });
const msg = await client.messages.create({ model: "hunch", max_tokens: 256, messages, tools, tool_choice: { type: "tool", name: "route" } });
const input = msg.content.find((b) => b.type === "tool_use")!.input; // { team: "payments", urgent: true }
```

## Hunch as a teacher

Because these routes accept exactly what Hunch's teachers send, one Hunch can label data for another, for example a trained base-tier model labeling rows for a nano model you ship to the browser:

```sh
hunch serve big-triage.hunch --port 8787 &
hunch distill --task task.json --unlabeled states.jsonl --teacher openai \
  --base-url http://localhost:8787/v1 --model hunch --samples 3 -o labeled.jsonl
hunch train models/hunch-nano.hunch --task task.json --data labeled.jsonl -o nano-triage.hunch
```

## `GET /v1/models`

```sh
curl -s localhost:8787/v1/models
```
```json
{ "object": "list", "data": [{ "id": "hunch-small", "object": "model", "owned_by": "hunch" }] }
```

## Errors

Errors are JSON with a stable code: status 400 for bad requests, 501 for unsupported features.

```sh
curl -s localhost:8787/v1/decisions -H 'content-type: application/json' \
  -d '{"state":"x","questions":{"t":{"type":"score","criteria":["only one"]}}}'
```
```json
{ "error": { "code": "INVALID_CRITERIA", "message": "invalid criteria for question `t`: score needs at least two levels", "type": "INVALID_CRITERIA" } }
```
