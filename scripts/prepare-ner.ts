#!/usr/bin/env bun
/**
 * Convert GLiNER-format NER data (e.g. urchade/pile-mistral-v0.1, Apache-2.0) into Hunch
 * span pre-training JSONL:
 *
 *   {"state": "<text>", "answers": {"spans": [{label,start,end}], "labels": [...positives, ...negatives]}}
 *
 *   bun scripts/prepare-ner.ts data.json out.jsonl [limit=6000] [maxTokens=128]
 */
import { readFileSync, writeFileSync } from "node:fs";

const [input, output, limitArg, maxArg] = process.argv.slice(2);
if (!input || !output) {
  console.error("usage: bun scripts/prepare-ner.ts <gliner.json> <out.jsonl> [limit] [maxTokens]");
  process.exit(1);
}
const limit = Number(limitArg ?? 6000);
const maxTokens = Number(maxArg ?? 128);

let seed = 7;
const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);

type Row = { tokenized_text: string[]; ner: [number, number, string][] };
const rows: Row[] = JSON.parse(readFileSync(input, "utf8"));
const allLabels = new Map<string, number>();
for (const r of rows) for (const [, , l] of r.ner) allLabels.set(l.toLowerCase(), (allLabels.get(l.toLowerCase()) ?? 0) + 1);
// negatives are drawn from common labels, weighted by frequency (hard negatives like
// "person" vs "organization" matter more than random rare types)
const common = [...allLabels.entries()].filter(([, c]) => c >= 20);
const pool: string[] = [];
for (const [l, c] of common) for (let i = 0; i < Math.ceil(Math.sqrt(c)); i++) pool.push(l);

const out: string[] = [];
for (const r of rows) {
  if (out.length >= limit) break;
  const toks = r.tokenized_text.slice(0, maxTokens);
  const starts: number[] = [];
  let text = "";
  for (const t of toks) {
    if (text.length) text += " ";
    starts.push(text.length);
    text += t;
  }
  const spans = r.ner
    .filter(([s, e]) => e < toks.length && e - s < 8)
    .map(([s, e, l]) => ({ label: l.toLowerCase(), start: starts[s], end: starts[e] + toks[e].length }));
  if (!spans.length) continue;
  const pos = [...new Set(spans.map((s) => s.label))];
  const neg = new Set<string>();
  while (neg.size < Math.min(5, common.length)) {
    const l = pool[Math.floor(rnd() * pool.length)];
    if (!pos.includes(l)) neg.add(l);
  }
  const labels = [...pos, ...neg];
  out.push(JSON.stringify({ state: text, answers: { spans, labels } }));
}
writeFileSync(output, out.join("\n") + "\n");
console.log(`wrote ${out.length} rows, ${allLabels.size} distinct labels (${common.length} used as negatives)`);
