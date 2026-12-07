# Install

Hunch has three parts: the `hunch` CLI (Rust), the TypeScript SDK (browser, Bun, Node) and a model bundle. Nothing downloads at runtime: you fetch the base model once.

## CLI

```sh
cargo install --git https://github.com/kucukkanat/hunch hunch-cli
```

The CLI runs on the CPU by default and on the GPU (Metal, Vulkan, DirectX, through wgpu) with `--gpu`.

## The base model

Hunch runs [Needle 3](https://huggingface.co/Cactus-Compute/needle3) by Cactus Compute, released under Apache-2.0. Download the checkpoint once (242 MB), then build bundles at the depths you want:

```sh
hunch download
mkdir -p ~/.cache/hunch
hunch import --depth 8 -o ~/.cache/hunch/needle-8.hunch
hunch import --depth 4 -o ~/.cache/hunch/needle-4.hunch
```

A bundle keeps `--depth` of Needle's 20 layers (2 to 20) and quantizes the weights (`--quant cq4` by default). Fewer layers answer faster and train faster; more layers are more accurate. See [models](./models).

| bundle | layers | size (cq4) |
|---|---|---|
| `needle-4` | 4 | 15 MB |
| `needle-8` | 8 | 27 MB |
| `needle-20` | 20 | 63 MB |

Names like `needle-8` resolve to `$HUNCH_HOME/needle-8.hunch` (default `~/.cache/hunch`).

## TypeScript SDK

<!-- docs-test: skip installs from the live site -->
```sh
bun add https://kucukkanat.com/hunch/hunch.tgz
```

The package carries the WebAssembly engine and runs on the CPU in the browser, Bun and Node. WebGPU is available as an experimental opt-in (`hunch.load(bytes, { gpu: true })`, Chrome and Edge with the `subgroups` feature): it is correct, but in today's browsers the CPU path is faster (see [models](./models#speed)).

## Rust

```toml
[dependencies]
hunch-core = { git = "https://github.com/kucukkanat/hunch", features = ["wgpu"] }
```

Drop `features = ["wgpu"]` for a CPU-only build.
