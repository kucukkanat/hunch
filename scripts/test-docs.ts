#!/usr/bin/env bun
/**
 * Run every code block in docs/ as a complete program.
 *
 *   bun scripts/test-docs.ts [--only guide/teachers.md] [--show] [--tgz path] [--models dir]
 *
 * - ```ts blocks run with Bun in a project that has the `hunch` tarball, `openai` and
 *   `@anthropic-ai/sdk` installed.
 * - ```sh blocks run with bash in a fresh empty directory, with `hunch` on PATH.
 * - ```rust blocks compile and run as `src/main.rs` of a crate depending on hunch-core.
 * - HUNCH_HOME holds needle-4 and needle-8 (build them with scripts/build-models.ts).
 * - A `hunch serve needle-8` runs on :8787 (HTTP examples) and on :11434 (standing in for
 *   Ollama in teacher examples).
 *
 * Put `<!-- docs-test: skip <reason> -->` right before a block that cannot run here
 * (installing from the live site, remote APIs with keys, long-running servers).
 */
import { readdirSync, readFileSync, mkdirSync, writeFileSync, mkdtempSync, copyFileSync, existsSync } from "node:fs";
import { join, resolve, relative, dirname } from "node:path";
import { tmpdir } from "node:os";

const root = resolve(import.meta.dir, "..");
const args = process.argv.slice(2);
const opt = (k: string) => {
  const i = args.indexOf(`--${k}`);
  return i >= 0 ? args[i + 1] : undefined;
};
const only = opt("only");
const show = args.includes("--show");
const modelsDir = resolve(opt("models") ?? join(root, "playground/public/models"));
const bin = resolve(opt("hunch") ?? join(root, "target/release/hunch"));

type Block = { file: string; line: number; lang: string; code: string; skip?: string };

function blocks(file: string): Block[] {
  const lines = readFileSync(file, "utf8").split("\n");
  const out: Block[] = [];
  for (let i = 0; i < lines.length; i++) {
    const m = /^```(\w+)/.exec(lines[i]);
    if (!m) continue;
    const start = i;
    const body: string[] = [];
    for (i++; i < lines.length && !lines[i].startsWith("```"); i++) body.push(lines[i]);
    const lang = { typescript: "ts", bash: "sh", shell: "sh", rs: "rust" }[m[1]] ?? m[1];
    if (!["ts", "sh", "rust"].includes(lang)) continue;
    let j = start - 1;
    while (j >= 0 && !lines[j].trim()) j--;
    const skip = /<!--\s*docs-test:\s*skip\s*(.*?)\s*-->/.exec(lines[j] ?? "")?.[1];
    out.push({ file, line: start + 1, lang, code: body.join("\n"), skip: skip ?? undefined });
  }
  return out;
}

function walk(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    if (e.name === "node_modules" || e.name.startsWith(".")) return [];
    const p = join(dir, e.name);
    return e.isDirectory() ? walk(p) : e.name.endsWith(".md") ? [p] : [];
  });
}

const docs = join(root, "docs");
let all = walk(docs).sort().flatMap(blocks);
if (only) all = all.filter((b) => relative(docs, b.file) === only);

// ---------------------------------------------------------------------------------------------
// environment
// ---------------------------------------------------------------------------------------------
const work = mkdtempSync(join(tmpdir(), "hunch-docs-"));
const home = join(work, "models");
mkdirSync(home);
for (const m of ["needle-4", "needle-8"]) copyFileSync(join(modelsDir, `${m}.hunch`), join(home, `${m}.hunch`));

let tgz = opt("tgz");
if (!tgz) {
  const p = Bun.spawnSync(["npm", "pack", "--pack-destination", work], { cwd: join(root, "packages/hunch") });
  tgz = join(work, new TextDecoder().decode(p.stdout).trim().split("\n").pop()!);
}
const proj = join(work, "project");
mkdirSync(proj);
writeFileSync(join(proj, "package.json"), JSON.stringify({ name: "docs-test", type: "module", private: true }));
const inst = Bun.spawnSync(["bun", "add", resolve(tgz), "openai", "@anthropic-ai/sdk"], { cwd: proj, stderr: "pipe" });
if (inst.exitCode !== 0) throw new Error(new TextDecoder().decode(inst.stderr));

const crate = join(work, "crate");
mkdirSync(join(crate, "src"), { recursive: true });
writeFileSync(
  join(crate, "Cargo.toml"),
  `[package]\nname = "docs-example"\nversion = "0.0.0"\nedition = "2021"\n\n[dependencies]\nhunch-core = { path = "${join(root, "crates/hunch-core")}" }\n\n[workspace]\n`,
);

const env = { ...process.env, HUNCH_HOME: home, PATH: `${dirname(bin)}:${process.env.PATH}`, CARGO_TARGET_DIR: join(root, "target/docs") };
// Teacher examples talk to Ollama's port. If something (a real Ollama) already holds it, serve the
// stand-in on another port and point the examples there.
const busy = async (port: number) => {
  try {
    await fetch(`http://localhost:${port}/`);
    return true;
  } catch {
    return false;
  }
};
const teacherPort = (await busy(11434)) ? 11499 : 11434;
if (teacherPort !== 11434) {
  console.log(`port 11434 is taken: teacher examples use a stand-in on ${teacherPort}`);
  for (const b of all) b.code = b.code.replaceAll("localhost:11434", `localhost:${teacherPort}`);
}
const servers = [8787, teacherPort].map((port) =>
  Bun.spawn([bin, "serve", "needle-8", "--port", String(port)], { env, stdout: "ignore", stderr: "ignore" }),
);
await Bun.sleep(2500);

// ---------------------------------------------------------------------------------------------
// run
// ---------------------------------------------------------------------------------------------
const dec = new TextDecoder();
let failed = 0;
let ran = 0;
let skipped = 0;
for (const [n, b] of all.entries()) {
  const where = `${relative(root, b.file)}:${b.line}`;
  if (b.skip !== undefined) {
    skipped++;
    console.log(`skip  ${where}  (${b.skip})`);
    continue;
  }
  let cmd: string[];
  let cwd: string;
  if (b.lang === "ts") {
    const f = join(proj, `block${n}.ts`);
    writeFileSync(f, b.code);
    cmd = ["bun", f];
    cwd = proj;
  } else if (b.lang === "sh") {
    cwd = join(work, `sh${n}`);
    mkdirSync(cwd);
    cmd = ["bash", "-euo", "pipefail", "-c", b.code];
  } else {
    writeFileSync(join(crate, "src/main.rs"), b.code);
    cmd = ["cargo", "run", "-q", "--release"];
    cwd = crate;
  }
  const t = performance.now();
  const p = Bun.spawnSync(cmd, { cwd, env, stdout: "pipe", stderr: "pipe", timeout: 900_000 });
  ran++;
  const secs = ((performance.now() - t) / 1000).toFixed(1);
  const out = dec.decode(p.stdout);
  if (p.exitCode === 0) {
    console.log(`ok    ${where}  ${secs}s`);
    if (show && out.trim()) console.log(out.replace(/^/gm, "      | "));
  } else {
    failed++;
    console.log(`FAIL  ${where}  ${secs}s (exit ${p.exitCode})`);
    console.log((out + dec.decode(p.stderr)).trim().split("\n").slice(-25).join("\n").replace(/^/gm, "      | "));
  }
}
for (const s of servers) s.kill();
console.log(`\n${ran} ran, ${failed} failed, ${skipped} skipped`);
process.exit(failed ? 1 : 0);
