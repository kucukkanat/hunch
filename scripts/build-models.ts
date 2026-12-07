#!/usr/bin/env bun
/**
 * Build the playground's Needle 3 bundles (Cactus Compute, Apache-2.0) at three depths:
 *
 *   needle-4   4 layers   cq4  ~15 MB   fastest
 *   needle-8   8 layers   cq4  ~27 MB
 *   needle-20  20 layers  cq4  ~63 MB   most accurate
 *
 * Downloads the checkpoint once (`hunch download`), then `hunch import`s each depth. Bundles
 * larger than 45 MB are split into parts (static hosts cap file sizes).
 *
 *   bun scripts/build-models.ts <out-dir> [--depths 4,8,20] [--quant cq4] [--hunch ./target/release/hunch]
 */
import { mkdirSync, readFileSync, writeFileSync, unlinkSync } from "node:fs";
import { join, resolve } from "node:path";

const args = process.argv.slice(2);
const out = resolve(args.find((a) => !a.startsWith("--")) ?? "playground/public/models");
const opt = (k: string, d: string) => {
  const i = args.indexOf(`--${k}`);
  return i >= 0 ? args[i + 1] : d;
};
const depths = opt("depths", "4,8,20").split(",").map(Number);
const quant = opt("quant", "cq4");
const bin = resolve(opt("hunch", "target/release/hunch"));
const PART = 45 * 1024 * 1024;

function run(cmd: string[]) {
  const p = Bun.spawnSync(cmd, { stdout: "inherit", stderr: "inherit" });
  if (p.exitCode !== 0) throw new Error(`${cmd.join(" ")} failed`);
}

mkdirSync(out, { recursive: true });
run([bin, "download"]);
const index = [];
for (const depth of depths) {
  const name = `needle-${depth}`;
  const file = join(out, `${name}.hunch`);
  run([bin, "import", "--depth", String(depth), "--quant", quant, "--name", name, "-o", file]);
  const bytes = readFileSync(file);
  const parts: string[] = [];
  if (bytes.length > PART) {
    for (let i = 0, k = 0; i < bytes.length; i += PART, k++) {
      const part = `${name}.hunch.part${k}`;
      writeFileSync(join(out, part), bytes.subarray(i, i + PART));
      parts.push(`./models/${part}`);
    }
    unlinkSync(file);
  } else {
    parts.push(`./models/${name}.hunch`);
  }
  index.push({ tier: name, name, parts, bytes: bytes.length, source: "Cactus-Compute/needle3 (Apache-2.0)", layers: depth, quant });
}
writeFileSync(join(out, "index.json"), JSON.stringify(index, null, 2) + "\n");
console.log(`wrote ${index.length} bundles to ${out}`);
