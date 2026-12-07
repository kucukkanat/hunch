# Getting started

Hunch answers **typed questions** about a piece of state (text or JSON) with Needle 3, a small tool-calling model you post-train on your own data. Answers are probability distributions your code can branch on, never free text.

Every example in these docs is a complete program. Do the one-time [install](./install) first: the SDK, and `needle-8` plus `needle-4` in `~/.cache/hunch`.

## Ask questions

```ts
import { hunch, q } from "hunch";

const Review = hunch.task({
  sentiment: q.choice("What is the sentiment of the review?", {
    positive: "Happy with the purchase, recommends it",
    negative: "Unhappy, complains about the product or service",
    neutral: "Mixed or purely factual",
  }),
  will_return: q.noul("Will the customer buy again?", {
    true: "Says they will come back or order more",
    false: "Says they will not order again",
  }),
});

const model = await hunch.load("needle-8");
const a = await Review.ask(model, "The lamp arrived broken and nobody answered my emails. Never again.");

console.log(a.sentiment.choice);        // "positive" | "negative" | "neutral"
console.log(a.sentiment.probabilities);
console.log(a.will_return.noul);
console.log(a.extra.warnings);
```

`ask` returns typed answers: `a.sentiment.choice` is the union of the option names. Call metadata lives under `a.extra` (`id`, `warnings`, `usage`, the raw `response`).

Under the hood the questions become one tool, `answer`, that the model fills in. Decoding is constrained to that tool's schema and every closed choice is scored by the model, which is where the probabilities come from. See [questions and answers](./questions).

## Extract entities

```ts
import { hunch, q } from "hunch";

const Invoice = hunch.task({
  fields: q.spans("Extract the invoice fields", {
    vendor: "The company that issued the invoice",
    amount: "The total amount with currency",
  }, { threshold: 0.3 }),
});

const model = await hunch.load("needle-8");
const a = await Invoice.ask(model, "Invoice F-1029 from Lumen Cloud GmbH, total 2,546.11 USD.");
for (const s of a.fields.spans) console.log(s.label, s.text, s.start, s.end);
```

Span texts are always quoted from the input: decoding cannot produce text that is not there. Offsets are JavaScript string offsets.

## Train it

The base model knows how to call tools and extract fields; it does not know your labels. A few hundred labeled rows fix that:

```ts
import { hunch, q } from "hunch";

const Mood = hunch.task({
  mood: q.choice("How does the customer feel?", { happy: "Pleased", angry: "Upset" }),
}, "mood");

const data = [
  { state: "Love it, thanks!", answers: { mood: "happy" } },
  { state: "This is the third time it broke.", answers: { mood: "angry" } },
  { state: "Great service, quick reply.", answers: { mood: "happy" } },
  { state: "Refund me now.", answers: { mood: "angry" } },
  { state: "Works perfectly.", answers: { mood: "happy" } },
  { state: "Worst purchase ever.", answers: { mood: "angry" } },
];

const tuned = await hunch.train({ base: "needle-4", task: Mood, data, epochs: 2, validation: 0 });
console.log((await Mood.ask(tuned, "Absolutely delighted")).mood.choice);
await tuned.save("mood.hunch");
```

Training copies the base model and fits a LoRA adapter; `save` writes the base weights unchanged plus the adapter (a few MB). Real tasks want more rows: see [training](./training).

## Call tools

```ts
import { hunch } from "hunch";

const model = await hunch.load("needle-8");
const tools = [{
  name: "get_weather",
  description: "Get the current weather for a city.",
  parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
}];
const r = await model.call("Is it raining in Lagos?", tools);
console.log(r.calls, r.reasoning);
```

See [tools and embeddings](./tools).

## Serve it

```sh
hunch serve needle-8 --port 8788 &
sleep 3
curl -s localhost:8788/v1/decisions -d '{"state":"Charged twice","questions":{"team":{"type":"choice","instructions":"Which team?","criteria":{"payments":"Money","shipping":"Parcels"}}}}'
kill %1
```

The server speaks Jev, Hunch's tool calling, OpenAI chat completions, Anthropic messages and OpenAI embeddings: see the [HTTP reference](../reference/http).
