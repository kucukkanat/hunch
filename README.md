# Hunch

Post-train your own version of [Needle 3](https://cactuscompute.com/needle), Cactus Compute's small tool-calling model, on your tasks, in the browser on WebGPU or natively, and run it anywhere.

- **Typed answers with probabilities.** Ask yes/no (`noul`), pick-one (`choice`), rate-on-a-scale (`score`) and extract-the-entities (`spans`) questions about text or JSON. Decoding is constrained to your schema and every closed choice is scored by the model, so answers always parse and come with calibrated probabilities. Same JSON as TypeSafe's Jev.
- **Tool calls and embeddings.** Needle's native tool calling (OpenAI- and Anthropic-compatible) and 3072-d text embeddings.
- **Train in the tab.** LoRA post-training on WebGPU in the browser (about 17x faster than the browser's CPU path), or on Metal / Vulkan / CUDA / CPU natively. Tens to hundreds of labeled rows, or rows an LLM writes for you.
- **Small.** Use 2 to 20 of Needle's layers: 15 MB at depth 4, 63 MB at depth 20 (Cactus Quants, 4-bit). Trained for ~300 steps, depth 4 matches depth 8 on narrow tasks, and a few dozen labeled rows go a long way.
- **A faithful port.** Needle 3 reimplemented in Rust on [Burn](https://burn.dev), matching Cactus's JAX reference to ~1e-6 at every layer, with custom CubeCL kernels for the GPU.
- **Offline by design.** No telemetry, no downloads at runtime, localhost-only server.

**Docs:** https://kucukkanat.com/hunch/ · **Playground:** https://kucukkanat.com/hunch/playground/

```sh
cargo install --git https://github.com/kucukkanat/hunch hunch-cli
hunch download                                      # Needle 3 checkpoint (Apache-2.0), once
hunch import --depth 4 -o ~/.cache/hunch/needle-4.hunch
bun add https://kucukkanat.com/hunch/hunch.tgz
```

```ts
import { hunch, q } from "hunch";

const Triage = hunch.task({
  urgent: q.noul("Does this need a reply within the hour?", { true: "The customer is blocked", false: "Can wait" }),
  team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
  severity: q.score("How severe is it?", ["cosmetic", "degraded", "blocked", "outage"]),
}, "triage");

const model = await hunch.load("needle-4");
const a = await Triage.ask(model, { subject: "Charged twice", body: "Ana here, my card was charged twice" });
console.log(a.team.choice, a.urgent.noul, a.severity.score);

// post-train on labeled rows (here from the ticket-triage sample)
const url = "https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl";
const rows = (await (await fetch(url)).text()).trim().split("\n").map((l) => JSON.parse(l)).slice(0, 300);
const tuned = await hunch.train({ base: model, task: Triage, data: rows });
console.log(tuned.report.metrics.team.accuracy);
await tuned.save("triage.hunch");

// tool calling
const r = await model.call("Weather in Lagos?", [{ name: "get_weather", parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } }]);
console.log(r.calls);
```

```sh
hunch serve triage.hunch   # http://127.0.0.1:8787: /v1/decisions, /v1/tools, /v1/embeddings, /v1/chat/completions, /v1/messages
```

## Repository

| path | what |
|---|---|
| `crates/hunch-needle` | the engine: Needle 3 on Burn (CPU and WebGPU), CubeCL kernels, KV cache, SentencePiece tokenizer, prompt template, constrained decoding with option scoring, LoRA training, `.hunch` bundles with Cactus Quants |
| `crates/hunch-core` | typed questions (Jev), tool calling, embeddings and task training on top of the engine |
| `crates/hunch-derive` | `#[derive(Task)]` / `#[derive(Choice)]` for typed Rust tasks |
| `crates/hunch-cli` | `hunch` CLI: download, import, decide, call, embed, train, eval, distill, generate, serve |
| `crates/hunch-wasm` | WebAssembly bindings (async, WebGPU) |
| `packages/hunch` | TypeScript SDK (browser, Bun, Node) |
| `playground` | browser playground: try, label, train on WebGPU in the tab, compare zero-shot vs trained |
| `datasets` | four synthetic sample datasets and their generator |
| `docs` | documentation site; `docs/plan/needle.md` records the port |
| `scripts/needle-ref` | golden-file generators from Cactus's reference (parity tests) |

## Build and test

```sh
cargo build --release -p hunch-cli
cargo test -p hunch-needle --release --features wgpu   # parity tests need: hunch download, plus scripts/needle-ref goldens
bash scripts/build-wasm.sh                              # needs wasm-bindgen-cli 0.2.130
bun scripts/build-models.ts playground/public/models    # needle-4/8/20 bundles
cd packages/hunch && bun test
cd playground && bun install && bun run dev
```

## Status and limits

- English-centric (Needle's tokenizer and data); 8k-token context.
- Browser WebGPU needs the `subgroups` feature (Chrome and Edge 128+); other browsers fall back to the CPU. Generation is dispatch-bound in the browser: short answers cost about the same on WebGPU as on the CPU.
- On the GPU, single-token generation is still launch-bound: natively the CPU generates faster, the GPU wins on prompts and training.
- One trained task (adapter) per model; training again replaces it.
- Needle's own confidence head is not used: Hunch's probabilities come from scoring options with the language model, which stays valid after fine-tuning.

Needle 3 is © Cactus Compute, Apache-2.0. Hunch downloads it from Hugging Face on `hunch download`; it does not redistribute modified weights unless you ship a bundle.
