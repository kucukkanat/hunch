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
      link: https://kucukkanat.github.io/hunch/playground/
      target: _self
features:
  - title: Jev wire format
    details: Same request and response JSON as TypeSafe's Jev (noul, choice, score), plus a spans question for entity extraction. Point an existing Jev client at `hunch serve`.
  - title: Zero-shot, then trained
    details: Questions work from their criteria alone. Add a few hundred labeled rows, or let a local LLM label them, and small heads train on a frozen encoder in seconds.
  - title: Three tiers under 200 MB
    details: nano (10 MB), small (35 MB) and base (113 MB), converted from MIT-licensed BGE encoders. One .hunch file holds weights, tokenizer and your trained tasks.
  - title: Offline by design
    details: No telemetry, no model downloads at runtime, the server binds to 127.0.0.1, and remote LLM teachers need an explicit opt-in.
---

## Thirty seconds

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  urgent: q.noul("Does this need a reply within the hour?", { true: "Customer is blocked", false: "Can wait" }),
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  severity: q.score("How severe?", ["cosmetic", "degraded", "blocked", "outage"]),
  people: q.spans("Extract people", { person: "A person's name" }),
});

const model = await hunch.load("hunch-small");
const a = await Triage.ask(model, { subject: "Charged twice", body: "Ana here, my card was charged twice" });

a.team.choice;   // "payments"   (typed as "payments" | "shipping")
a.urgent.noul;   // 0.71         probability of yes
a.severity.score // 1.4          probability-weighted position on the scale
```
