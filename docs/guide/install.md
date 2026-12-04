# Install

Every example in these docs is a complete program. They assume these one-time steps.

## 1. The SDK (TypeScript, Bun or Node)

Hunch is not on npm yet. Each docs deploy publishes the package as a tarball:

<!-- docs-test: skip installs from the live site -->
```sh
mkdir hunch-demo && cd hunch-demo
bun init -y
bun add https://kucukkanat.com/hunch/hunch.tgz
```

or with npm (`"type": "module"` is needed for top-level `await`):

<!-- docs-test: skip installs from the live site -->
```sh
mkdir hunch-demo && cd hunch-demo
npm init -y && npm pkg set type=module
npm install https://kucukkanat.com/hunch/hunch.tgz
```

Save an example as `example.ts` and run it with `bun example.ts` (or as `example.mjs`, stripping the type annotations, with `node example.mjs`).

## 2. A model

Hunch never downloads models at runtime. Put them in `~/.cache/hunch` (or `$HUNCH_HOME`) once, and `hunch.load("hunch-small")` finds them by name:

<!-- docs-test: skip writes to ~/.cache -->
```sh
mkdir -p ~/.cache/hunch
curl -fL -o ~/.cache/hunch/hunch-nano.hunch  https://kucukkanat.com/hunch/playground/models/hunch-nano.hunch
curl -fL -o ~/.cache/hunch/hunch-small.hunch https://kucukkanat.com/hunch/playground/models/hunch-small.hunch
```

The examples use `hunch-small` (35 MB) for answering and `hunch-nano` (10 MB) where they train, because nano trains about four times faster. The base tier (113 MB) is published in three parts:

<!-- docs-test: skip writes to ~/.cache -->
```sh
for i in 0 1 2; do
  curl -fL https://kucukkanat.com/hunch/playground/models/hunch-base.hunch.part$i
done > ~/.cache/hunch/hunch-base.hunch
```

## 3. The CLI (optional)

Needs a [Rust toolchain](https://rustup.rs):

<!-- docs-test: skip compiles the CLI from git -->
```sh
cargo install --git https://github.com/kucukkanat/hunch hunch-cli
hunch inspect hunch-small
```

The CLI resolves model names the same way, so `hunch decide hunch-small req.json` works after step 2.

## Rust

```toml
# Cargo.toml
[dependencies]
hunch-core = { git = "https://github.com/kucukkanat/hunch" }
```

`hunch_core::Model::load("hunch-small")` resolves names the same way too.

## Sample data

Several examples train on the four synthetic sample datasets. They are served next to the models, so the examples fetch them directly:

| dataset | rows | URL |
|---|---|---|
| ticket triage | 640 | `https://kucukkanat.com/hunch/playground/datasets/ticket-triage/data.jsonl` |
| moderation | 600 | `https://kucukkanat.com/hunch/playground/datasets/moderation/data.jsonl` |
| invoice entities | 520 | `https://kucukkanat.com/hunch/playground/datasets/invoice-entities/data.jsonl` |
| smart-home | 640 | `https://kucukkanat.com/hunch/playground/datasets/smart-home/data.jsonl` |

Each folder also has a `task.json` with the questions.
