# Hunch

Tiny models that answer typed questions. Ask yes/no (`noul`), pick-one (`choice`), rate-on-a-scale (`score`) and extract-the-entities (`spans`) questions about text or JSON, and get probabilities back instead of prose.

- **Jev-compatible.** Same request/response JSON as TypeSafe's Jev decision model, plus `spans` for entity extraction.
- **Zero-shot, then trained.** Questions work from their criteria alone; a few hundred labeled rows (or labels from a local LLM) train small heads in seconds.
- **Three tiers under 200 MB.** nano 10 MB, small 35 MB, base 113 MB, converted from MIT-licensed BGE encoders.
- **Runs anywhere, offline.** Browser and Bun/Node through WASM, native Rust and CLI, a localhost server. No telemetry, no runtime downloads.

**Docs:** https://kucukkanat.com/hunch/ · **Playground:** https://kucukkanat.com/hunch/playground/

Install the SDK and a model once:

```sh
bun add https://kucukkanat.com/hunch/hunch.tgz
mkdir -p ~/.cache/hunch
curl -fL -o ~/.cache/hunch/hunch-small.hunch https://kucukkanat.com/hunch/playground/models/hunch-small.hunch
```

Then this runs as-is (`bun example.ts`):

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  urgent: q.noul("Does this need a reply within the hour?", { true: "The customer is blocked", false: "Can wait" }),
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  severity: q.score("How severe is it?", ["cosmetic", "degraded", "blocked", "outage"]),
}, "triage");

const model = await hunch.load("hunch-small");
const a = await Triage.ask(model, { subject: "Charged twice", body: "Ana here, my card was charged twice" });
console.log(a.team.choice, a.urgent.noul, a.severity.score);

// train on labeled rows, here 300 from the ticket-triage sample
const url = "https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl";
const rows = (await (await fetch(url)).text()).trim().split("\n").map((l) => JSON.parse(l)).slice(0, 300);
const tuned = await hunch.train({ base: model, task: Triage, data: rows });
console.log(tuned.report.metrics.team.accuracy);
await tuned.save("triage.hunch");
```

```sh
cargo install --git https://github.com/kucukkanat/hunch hunch-cli
hunch serve triage.hunch   # http://127.0.0.1:8787/v1/decisions, /v1/chat/completions, /v1/messages
```

Every code block in the docs is a complete program. Run them all locally with `bun scripts/test-docs.ts` (about 10 minutes).

## Repository

| path | what |
|---|---|
| `crates/hunch-core` | Rust engine: tokenizer, BERT encoder on [Burn](https://burn.dev), heads, training, bundle format |
| `crates/hunch-derive` | `#[derive(Task)]` / `#[derive(Choice)]` for typed Rust tasks |
| `crates/hunch-cli` | `hunch` CLI: convert, train, eval, distill, serve |
| `crates/hunch-wasm` | WASM bindings |
| `packages/hunch` | TypeScript SDK (browser, Bun, Node) |
| `playground` | browser playground: try, train, compare zero-shot vs trained |
| `datasets` | four synthetic sample datasets and their generator |
| `docs` | documentation site |
| `assets/heads` | generic zero-shot span heads for nano and small |

## Build

```sh
cargo build --release -p hunch-cli
bash scripts/build-wasm.sh                 # needs wasm-bindgen-cli 0.2.130
bun scripts/build-models.ts models         # downloads the encoders once
cd playground && bun install && bun run dev
```

## Status

Early. Known limits: English only, 512-token window, training method `head` only (no encoder fine-tuning), zero-shot spans are experimental (train spans on your own labels instead), WASM runs on one CPU thread (no WebGPU yet).
