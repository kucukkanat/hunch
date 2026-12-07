# Tools and embeddings

Needle is a tool-calling model first. Hunch exposes that directly, and its text embeddings.

## Tool calling

```ts
import { hunch } from "hunch";

const model = await hunch.load("needle-8");
const tools = [
  {
    name: "get_weather",
    description: "Get the current weather for a city.",
    parameters: {
      type: "object",
      properties: { city: { type: "string" }, unit: { type: "string", enum: ["celsius", "fahrenheit"] } },
      required: ["city"],
    },
  },
  {
    name: "set_timer",
    description: "Start a timer.",
    parameters: { type: "object", properties: { minutes: { type: "integer", minimum: 1, maximum: 120 } }, required: ["minutes"] },
  },
];

const r = await model.call("How hot is Cairo in fahrenheit?", tools);
console.log(r.calls);      // [{ name: "get_weather", arguments: { city: "Cairo", unit: "fahrenheit" } }]
console.log(r.reasoning);  // the model's one-line derivation
console.log(r.choices);    // scored closed choices: tool names, enums, booleans
console.log(r.confidence); // geometric-mean probability of the answer tokens

const none = await model.call("Tell me a joke", tools);
console.log(none.calls);   // [] when no tool fits
```

- Tools are OpenAI-style function definitions. Hunch rewrites them into the form Needle was trained on (constraints like `minimum` become description sentences, nested objects become `dict`).
- Decoding is constrained: tool names, keys, types, enums and array sizes always fit the schemas.
- `think` (default on) lets the model write its reasoning first; it is trained to, and refuses better with it.
- `requireCall: true` forbids the empty answer; `maxCalls` caps the calls (default 4).

## Structured extraction

Extraction is tool calling with one required tool: its parameters are the record you want.

```ts
import { hunch } from "hunch";

const model = await hunch.load("needle-8");
const invoice = {
  name: "invoice",
  description: "Record the invoice fields.",
  parameters: {
    type: "object",
    properties: { vendor: { type: "string" }, total: { type: "number" }, currency: { type: "string", enum: ["EUR", "USD", "GBP"] } },
    required: ["vendor", "total", "currency"],
  },
};
const r = await model.call("Lumen Cloud GmbH billed us 2,546.11 USD for November.", [invoice], { requireCall: true });
console.log(r.calls[0].arguments);
```

For extraction with per-field probabilities and grounded spans, use [typed questions](./questions) instead.

## Embeddings

```ts
import { hunch } from "hunch";

const model = await hunch.load("needle-8");
const [a, b, c] = await model.embed(["refund my order", "I want my money back", "the weather is nice"]);
const dot = (x: number[], y: number[]) => x.reduce((s, v, i) => s + v * y[i], 0);
console.log(dot(a, b), dot(a, c)); // unit vectors: dot product is cosine similarity
```

Embeddings are 3072-dimensional and L2-normalised: Needle's probe-pooling head over every layer, the same vectors Cactus's engine returns.
