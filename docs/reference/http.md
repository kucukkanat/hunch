# HTTP server

<!-- docs-test: skip long-running server -->
```sh
hunch serve needle-8 --port 8787          # add --gpu to run on the GPU
```

The server binds to `127.0.0.1` only. Every route takes and returns JSON; errors are `{"error": {"code", "message", "type"}}` with a stable [code](./errors).

| route | what |
|---|---|
| `GET /` | model info |
| `GET /v1/models` | OpenAI-style model list |
| `POST /v1/decisions` (also `/api/alpha/decisions`) | Jev-compatible typed questions |
| `POST /v1/tools` | Hunch tool calling |
| `POST /v1/embeddings` | OpenAI-compatible embeddings |
| `POST /v1/chat/completions` | OpenAI-compatible: `tools` or `response_format.json_schema` |
| `POST /v1/messages` | Anthropic-compatible tool use |

## `POST /v1/decisions`

```sh
hunch serve needle-8 --port 8788 &
sleep 3
curl -s localhost:8788/v1/decisions -d '{
  "state": {"subject": "Charged twice", "body": "Ana here, my card was charged twice"},
  "questions": {
    "urgent": {"type": "noul", "instructions": "Does this need a reply within the hour?"},
    "team": {"type": "choice", "instructions": "Which team?", "criteria": {"payments": "Money", "shipping": "Parcels"}},
    "people": {"type": "spans", "instructions": "Who is mentioned?", "criteria": {"person": "A name"}, "threshold": 0.3}
  }
}'
kill %1
```

Request fields: `state` (any JSON), `questions` ([format](../guide/questions)), optional `model`, `strict` (error instead of `ZERO_SHOT_FALLBACK`), `task`. Response: `id`, `model`, `provider: "hunch"`, `answers`, `usage` (`input_tokens`, `output_tokens`, `cost: 0`), `warnings`.

## `POST /v1/tools`

```sh
hunch serve needle-8 --port 8788 &
sleep 3
curl -s localhost:8788/v1/tools -d '{
  "query": "Weather in Lagos?",
  "tools": [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
}'
kill %1
```

Request: `query`, `tools` (OpenAI-style definitions), optional `system`, `think` (default true), `max_calls` (default 4), `require_call`. Response: `calls` (`[{name, arguments}]`, empty when no tool fits), `reasoning`, `confidence`, `choices` (scored closed choices with their option probabilities), `usage`.

## `POST /v1/chat/completions`

- With `tools`: the model calls them; `tool_choice: {"type": "function", "function": {"name": ...}}` or `"required"` forces a call. The response has `message.tool_calls` and `finish_reason: "tool_calls"`, or the model's reasoning as `content` when no tool fits.
- With `response_format: {"type": "json_schema", "json_schema": {"name", "schema"}}`: the schema becomes one required call and its arguments come back as `message.content`.

```sh
hunch serve needle-8 --port 8788 &
sleep 3
curl -s localhost:8788/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Lumen Cloud GmbH billed us 40 EUR"}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "invoice", "schema": {
    "type": "object", "properties": {"vendor": {"type": "string"}, "currency": {"type": "string", "enum": ["EUR", "USD"]}},
    "required": ["vendor", "currency"]}}}
}'
kill %1
```

System and developer messages become the system text; user messages are the query. Each response carries a `hunch` object with `confidence`, `choices` and `reasoning`.

## `POST /v1/messages`

Anthropic tool use: `tools` with `input_schema`; `tool_choice: {"type": "tool", "name"}` or `{"type": "any"}` forces a call. The response content holds `tool_use` blocks (`stop_reason: "tool_use"`), or a text block when no tool fits.

## `POST /v1/embeddings`

`{"input": "text" | ["text", ...]}` → `{"data": [{"embedding": [3072 floats], "index"}], ...}`.
