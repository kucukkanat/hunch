# HTTP server

```sh
hunch serve triage.hunch --port 8787
```

The server binds to **127.0.0.1 only** and has no authentication. It serves one model.

| route | compatible with |
|---|---|
| `POST /v1/decisions` | Jev Decisions API |
| `POST /api/alpha/decisions` | OpenRouter's Jev route (alias) |
| `POST /v1/chat/completions` | OpenAI Chat Completions with `response_format: json_schema` |
| `POST /v1/messages` | Anthropic Messages with a tool `input_schema` |
| `GET /v1/models` | OpenAI model list |
| `GET /` | model info |

## Decisions

Request and response bodies are described in [Questions and answers](../guide/questions). Hunch extensions: `strict`, `task` in the request, `warnings` in the response.

```sh
curl -s localhost:8787/v1/decisions -H 'content-type: application/json' -d '{
  "state": "Ana here, my card was charged twice",
  "questions": { "team": { "type": "choice", "instructions": "Which team?",
                 "criteria": { "payments": "Charges", "shipping": "Parcels" } } }
}'
```

Existing Jev SDK code can target Hunch by changing its base URL.

## OpenAI and Anthropic shims

Hunch is not a chat model. These routes exist so tools built for structured outputs (including Hunch's own teachers) can call it:

- The **schema** becomes questions: `boolean` → noul, string `enum` → choice, integer `enum` → score, and an array of `{label (enum), text}` objects → spans. Descriptions become instructions; lines like `- option: description` or `0 = level` become criteria.
- The concatenated **user messages** become the state.
- The reply is the plain answers object: as the message `content` (OpenAI, plus the full decision under `hunch`) or as a `tool_use` block's `input` (Anthropic).

```sh
curl -s localhost:8787/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "hunch",
  "messages": [{ "role": "user", "content": "My parcel never arrived" }],
  "response_format": { "type": "json_schema", "json_schema": { "name": "t", "schema": {
    "type": "object",
    "properties": { "team": { "type": "string", "enum": ["payments", "shipping"], "description": "Which team?" } }
  } } }
}'
```

Requests without a schema or tool get `400 INVALID_REQUEST`.
