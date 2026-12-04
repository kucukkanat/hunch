---
layout: home
hero:
  name: hunch
  text: Tiny models that answer typed questions.
  tagline: Yes/no, pick-one, rate-on-a-scale and extract-the-entities, with probabilities instead of prose. Jev-compatible JSON, trains in seconds, runs offline in the browser, Bun, Node or Rust.
  actions:
    - theme: brand
      text: Get started
      link: /guide/getting-started
    - theme: alt
      text: Open the playground
      link: https://kucukkanat.com/hunch/playground/
      target: _self
features:
  - title: Jev wire format
    details: Same request and response JSON as TypeSafe's Jev (noul, choice, score), plus a spans question for entity extraction. Point an existing Jev client at hunch serve.
  - title: Zero-shot, then trained
    details: Questions work from their criteria alone. Add a few hundred labeled rows, or let a local LLM label them, and small heads train on a frozen encoder in seconds.
  - title: Three tiers under 200 MB
    details: nano (10 MB), small (35 MB) and base (113 MB), converted from MIT-licensed BGE encoders. One .hunch file holds weights, tokenizer and your trained tasks.
  - title: Offline by design
    details: No telemetry, no model downloads at runtime, the server binds to 127.0.0.1, and remote LLM teachers need an explicit opt-in.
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

const model = await hunch.load("hunch-small");
const a = await Triage.ask(model, {
  subject: "Charged twice",
  body: "Ana here. My card was charged twice and now checkout fails every time.",
});

console.log(a.team.choice);     // typed as "payments" | "shipping"
console.log(a.urgent.noul);     // probability of yes
console.log(a.severity.score);  // probability-weighted position on the scale
```
