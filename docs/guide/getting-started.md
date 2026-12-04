# Getting started

Hunch answers **typed questions** about a piece of state (text or JSON) with a tiny encoder model. Every answer is a probability distribution your code can branch on, never generated text.

Every example in these docs is a complete program. Do the one-time [install](./install) first: the SDK, and `hunch-nano` plus `hunch-small` in `~/.cache/hunch`.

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

const model = await hunch.load("hunch-small");
const a = await Review.ask(model, "The lamp arrived broken and nobody answered my emails. Never again.");

console.log(a.sentiment.choice);        // "positive" | "negative" | "neutral"
console.log(a.sentiment.probabilities);
console.log(a.will_return.noul);
console.log(a.extra.warnings);          // e.g. ZERO_SHOT_FALLBACK, TRUNCATED
```

`ask` returns typed answers: `a.sentiment.choice` is the union of the option names. Call metadata lives under `a.extra` (`id`, `warnings`, `usage`, the raw `response`).

For many states at once use `askBatch`, which runs one encoder pass per batch:

```ts
import { hunch, q } from "hunch";

const Review = hunch.task({
  sentiment: q.choice("What is the sentiment of the review?", {
    positive: "Happy with the purchase",
    negative: "Unhappy with the purchase",
  }),
});

const model = await hunch.load("hunch-small");
const results = await Review.askBatch(model, [
  "Sturdy desk, easy to assemble. Love it.",
  "The chair wobbles and one screw was missing.",
  "Great lamp, already ordered a second one.",
]);

console.log(results.map((r) => r.sentiment.choice)); // [ "positive", "negative", "positive" ]
```

## Train

Zero-shot answers come from comparing the state with each option's criteria. Training on labeled rows makes them much better. This trains on 300 rows of the ticket-triage sample data:

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  team: q.choice("Which team owns this ticket?", {
    payments: "Charges, refunds, invoices, cards and subscriptions",
    shipping: "Deliveries, parcels, tracking and addresses",
    account: "Login, passwords, profile and account settings",
    technical: "Bugs, crashes, errors, outages and the API",
  }),
}, "triage");

const url = "https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl";
const rows = (await (await fetch(url)).text()).trim().split("\n").map((l) => JSON.parse(l)).slice(0, 300);

const tuned = await hunch.train({ base: "hunch-nano", task: Triage, data: rows });

console.log("zero-shot accuracy", tuned.report.zero_shot.team.accuracy);
console.log("trained accuracy  ", tuned.report.metrics.team.accuracy);
await tuned.save("triage.hunch");

const a = await Triage.ask(tuned, { subject: "Refund", body: "I returned the table two weeks ago and still have no refund" });
console.log(a.team.choice);
```

See [Training](./training) for label formats and what the metrics mean.

## In the browser

The same package runs in the browser through WebAssembly. A complete page, bundled with Vite:

<!-- docs-test: skip installs from the live site -->
```sh
npm create vite@latest hunch-web -- --template vanilla-ts
cd hunch-web
npm install https://kucukkanat.com/hunch/hunch.tgz
mkdir -p public/models
curl -fL -o public/models/hunch-nano.hunch https://kucukkanat.com/hunch/playground/models/hunch-nano.hunch
```

Replace `src/main.ts` with:

<!-- docs-test: skip runs in a browser -->
```ts
import { hunch, q } from "hunch";

const Review = hunch.task({
  sentiment: q.choice("What is the sentiment?", { positive: "Happy", negative: "Unhappy", neutral: "Mixed" }),
});

const bytes = new Uint8Array(await (await fetch("/models/hunch-nano.hunch")).arrayBuffer());
const model = await hunch.load(bytes);

document.querySelector<HTMLDivElement>("#app")!.innerHTML = `
  <textarea id="text" rows="4" cols="60">Lovely desk, arrived early.</textarea>
  <button id="ask">Ask</button>
  <pre id="out"></pre>`;

document.querySelector("#ask")!.addEventListener("click", async () => {
  const text = document.querySelector<HTMLTextAreaElement>("#text")!.value;
  const a = await Review.ask(model, text);
  document.querySelector("#out")!.textContent = JSON.stringify(a.sentiment, null, 2);
});
```

Then `npm run dev`. The WASM core runs on the calling thread; for training, run Hunch in a Web Worker the way the [playground](https://kucukkanat.com/hunch/playground/) does.

## From the command line

With the [CLI installed](./install#_3-the-cli-optional):

```sh
cat > req.json <<'JSON'
{
  "state": "Where is my parcel? Tracking has not moved in a week.",
  "questions": {
    "team": { "type": "choice", "instructions": "Which team owns this ticket?",
              "criteria": { "payments": "Charges and refunds", "shipping": "Parcels and delivery" } }
  }
}
JSON
hunch decide hunch-small req.json
```

Train from the shell with the sample data, then serve the result on localhost:

<!-- docs-test: skip starts a long-running server -->
```sh
curl -fsSO https://kucukkanat.com/hunch/playground/datasets/ticket-triage/task.json
curl -fsS https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl -o all-rows.jsonl && head -n 300 all-rows.jsonl > rows.jsonl
hunch train hunch-nano --task task.json --data rows.jsonl -o triage.hunch
hunch serve triage.hunch     # http://127.0.0.1:8787/v1/decisions
```
