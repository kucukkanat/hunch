#!/usr/bin/env bash
# Build the WASM core and generate JS bindings into packages/hunch/wasm.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build -p hunch-wasm --target wasm32-unknown-unknown --profile release-wasm
wasm-bindgen --target web --out-dir packages/hunch/wasm --out-name hunch \
  target/wasm32-unknown-unknown/release-wasm/hunch_wasm.wasm
if command -v wasm-opt >/dev/null; then
  wasm-opt -Os --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
    packages/hunch/wasm/hunch_bg.wasm -o packages/hunch/wasm/hunch_bg.wasm
fi
ls -la packages/hunch/wasm
