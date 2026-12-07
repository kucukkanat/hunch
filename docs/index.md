---
layout: home
hero:
  name: hunch
  text: Your own post-trained Needle, everywhere.
  tagline: Post-train Cactus Compute's Needle 3 on your tasks, in the browser or natively on the GPU, and get typed answers with probabilities, tool calls and embeddings. Jev-compatible JSON, offline by design.
  actions:
    - theme: brand
      text: Get started
      link: /guide/getting-started
    - theme: alt
      text: Open the playground
      link: https://kucukkanat.com/hunch/playground/
      target: _self
features:
  - title: Needle 3, ported
    details: Cactus Compute's 121M-parameter tool-calling model (Apache-2.0), reimplemented in Rust on Burn and checked against the reference to 1e-6 at every layer. Use 2 to 20 of its layers; 15 MB at depth 4.
  - title: Train in the tab
    details: LoRA post-training runs in the browser (WebAssembly, WebGPU experimental), or on Metal, Vulkan, CUDA or CPU natively. A few hundred labeled rows (or rows an LLM writes for you) turn the base model into your model.
  - title: Answers you can branch on
    details: Decoding is constrained to your schema, so output always parses. Every closed choice is scored by the model itself, so you get calibrated probabilities, not prose.
  - title: Offline by design
    details: No telemetry, no downloads at runtime, the server binds to 127.0.0.1, and remote LLM teachers need an explicit opt-in.
---

## Thirty seconds

After the one-time [install](/guide/install), save this as `example.ts` and run `bun example.ts`:

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  urgent: q.noul("Does this need a reply within the hour?", {
    true: "The customer is blocked or losing money",
    false: "A question or a minor issue",
  }),
  team: q.choice("Which team owns it?", {
    payments: "Charges, refunds and invoices",
    shipping: "Parcels, tracking and delivery",
  }),
  severity: q.score("How severe is it?", ["cosmetic", "degraded", "blocked", "outage"]),
});

const model = await hunch.load("needle-8");
const a = await Triage.ask(model, {
  subject: "Charged twice",
  body: "Ana here. My card was charged twice and now checkout fails every time.",
});

console.log(a.team.choice);     // typed as "payments" | "shipping"
console.log(a.urgent.noul);     // probability of yes
console.log(a.severity.score);  // probability-weighted position on the scale
```

Then [train it on your data](/guide/training): the base model is a starting point, not the product.
