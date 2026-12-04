#!/usr/bin/env bun
/**
 * Build the three Hunch tiers from open encoders on Hugging Face:
 *
 *   nano  ← TaylorAI/bge-micro-v2     (MIT)  int4
 *   small ← BAAI/bge-small-en-v1.5    (MIT)  int8
 *   base  ← BAAI/bge-base-en-v1.5     (MIT)  int8
 *
 * Generic heads (zero-shot span head + calibration) are attached from assets/heads/.
 * Bundles larger than 45 MB are split into parts (static hosts cap file sizes).
 *
 *   bun scripts/build-models.ts <out-dir> [--tiers nano,small,base] [--hunch ./target/release/hunch]
 */
import { mkdirSync, existsSync, writeFileSync, readFileSync, statSync, unlinkSync } from "node:fs";
import { join, resolve } from "node:path";

const args = process.argv.slice(2);
const out = resolve(args.find((a) => !a.startsWith("--")) ?? "playground/public/models");
const opt = (k: string, d: string) => {
  const i = args.indexOf(`--${k}`);
  return i >= 0 ? args[i + 1] : d;
};
const tiers = opt("tiers", "nano,small,base").split(",");
const bin = resolve(opt("hunch", "target/release/hunch"));
const cache = resolve(process.env.HF_CACHE ?? ".cache/hf");
const root = resolve(import.meta.dir, "..");

const TIERS = {
  nano: { repo: "TaylorAI/bge-micro-v2", pooling: "mean", quant: "int4" },
  small: { repo: "BAAI/bge-small-en-v1.5", pooling: "cls", quant: "int8" },
  base: { repo: "BAAI/bge-base-en-v1.5", pooling: "cls", quant: "int8" },
} as const;
const PART = 45 * 1024 * 1024;

async function fetchRepo(repo: string): Promise<string> {
  const dir = join(cache, repo.replace("/", "__"));
  mkdirSync(dir, { recursive: true });
  for (const f of ["config.json", "vocab.txt", "model.safetensors"]) {
    const p = join(dir, f);
    if (existsSync(p) && statSync(p).size > 0) continue;
    console.log(`  downloading ${repo}/${f}`);
    const res = await fetch(`https://huggingface.co/${repo}/resolve/main/${f}`);
    if (!res.ok) throw new Error(`${repo}/${f}: HTTP ${res.status}`);
    await Bun.write(p, res);
  }
  return dir;
}

mkdirSync(out, { recursive: true });
const index = [];
for (const tier of tiers) {
  const t = TIERS[tier as keyof typeof TIERS];
  if (!t) throw new Error(`unknown tier ${tier}`);
  console.log(`== hunch-${tier}`);
  const dir = await fetchRepo(t.repo);
  const file = join(out, `hunch-${tier}.hunch`);
  const heads = join(root, "assets/heads", `hunch-${tier}.heads`);
  const cmd = [bin, "convert", "--hf", dir, "--pooling", t.pooling, "--name", `hunch-${tier}`, "--tier", tier, "--quant", t.quant, "--source", t.repo, "--license", "MIT", "-o", file];
  if (existsSync(heads)) cmd.push("--heads", heads);
  else console.warn(`  no ${heads}; zero-shot spans disabled for ${tier}`);
  const p = Bun.spawnSync(cmd, { stdout: "inherit", stderr: "inherit" });
  if (p.exitCode !== 0) throw new Error(`convert failed for ${tier}`);
  const info = JSON.parse(new TextDecoder().decode(Bun.spawnSync([bin, "inspect", file]).stdout));
  const bytes = readFileSync(file);
  const parts: string[] = [];
  if (bytes.length > PART) {
    for (let i = 0, k = 0; i < bytes.length; i += PART, k++) {
      const name = `hunch-${tier}.hunch.part${k}`;
      writeFileSync(join(out, name), bytes.subarray(i, i + PART));
      parts.push(`./models/${name}`);
    }
    unlinkSync(file);
  } else parts.push(`./models/hunch-${tier}.hunch`);
  index.push({ tier, name: `hunch-${tier}`, parts, bytes: bytes.length, source: t.repo, dim: info.hidden, layers: info.layers, span_head: info.span_head });
}
writeFileSync(join(out, "index.json"), JSON.stringify(index, null, 2) + "\n");
console.log(`wrote ${join(out, "index.json")}`);
