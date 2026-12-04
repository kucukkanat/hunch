/**
 * LLM teachers: label unlabeled states through any OpenAI- or Anthropic-compatible endpoint.
 * Localhost only unless `allowNetwork: true` — Hunch stays offline by default.
 */
import { init_, questionsToSchema, aggregateSamples } from "./runtime.js";
import { HunchError, type JsonValue, type Questions } from "./types.js";

export interface Teacher {
  readonly name: string;
  /** Plain answers for one sample, matching the task's JSON schema. */
  sample(questions: Questions, schema: unknown, state: JsonValue, temperature: number): Promise<Record<string, unknown>>;
}

export interface TeacherConfig {
  baseURL: string;
  model: string;
  apiKey?: string;
  /** Required for any non-localhost `baseURL`. */
  allowNetwork?: boolean;
  headers?: Record<string, string>;
  /** Custom fetch (tests, proxies). */
  fetch?: typeof fetch;
}

export const PROMPT_PREFIX =
  "Answer every question about the state below. Use only the information in the state.\n\nSTATE:\n";
const SYSTEM = "You label data for a classifier. Answer strictly in the requested structure.";

function assertLocal(cfg: TeacherConfig) {
  const host = new URL(cfg.baseURL).hostname;
  const local = ["localhost", "127.0.0.1", "[::1]", "::1", "0.0.0.0"].includes(host);
  if (!local && !cfg.allowNetwork) {
    throw new HunchError("NETWORK_DISABLED", `${cfg.baseURL} is not localhost; pass allowNetwork: true to use a remote teacher`);
  }
}

const stateText = (s: JsonValue) => (typeof s === "string" ? s : JSON.stringify(s, null, 2));

async function post(cfg: TeacherConfig, url: string, headers: Record<string, string>, body: unknown) {
  const res = await (cfg.fetch ?? fetch)(url, {
    method: "POST",
    headers: { "content-type": "application/json", ...headers, ...cfg.headers },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new HunchError("TEACHER_ERROR", `${res.status} ${await res.text()}`);
  return res.json() as Promise<any>;
}

/** OpenAI-compatible chat completions with `response_format: json_schema` (Ollama, llama.cpp, LM Studio, vLLM, OpenAI…). */
export function openai(cfg: TeacherConfig): Teacher {
  assertLocal(cfg);
  const url = `${cfg.baseURL.replace(/\/$/, "")}/chat/completions`;
  return {
    name: `openai:${cfg.model}`,
    async sample(_q, schema, state, temperature) {
      const j = await post(cfg, url, cfg.apiKey ? { authorization: `Bearer ${cfg.apiKey}` } : {}, {
        model: cfg.model,
        temperature,
        messages: [
          { role: "system", content: SYSTEM },
          { role: "user", content: PROMPT_PREFIX + stateText(state) },
        ],
        response_format: { type: "json_schema", json_schema: { name: "hunch_task", strict: true, schema } },
      });
      const content = j?.choices?.[0]?.message?.content;
      if (typeof content !== "string") throw new HunchError("TEACHER_ERROR", "no message content");
      return JSON.parse(content);
    },
  };
}

/** Anthropic-compatible Messages API, answering through a forced tool call. */
export function anthropic(cfg: TeacherConfig): Teacher {
  assertLocal(cfg);
  const base = cfg.baseURL.replace(/\/$/, "");
  const url = base.endsWith("/v1") ? `${base}/messages` : `${base}/v1/messages`;
  return {
    name: `anthropic:${cfg.model}`,
    async sample(_q, schema, state, temperature) {
      const headers: Record<string, string> = { "anthropic-version": "2023-06-01" };
      if (cfg.apiKey) headers["x-api-key"] = cfg.apiKey;
      const j = await post(cfg, url, headers, {
        model: cfg.model,
        max_tokens: 2048,
        temperature,
        system: SYSTEM,
        messages: [{ role: "user", content: PROMPT_PREFIX + stateText(state) }],
        tools: [{ name: "answer", description: "Submit the answers", input_schema: schema }],
        tool_choice: { type: "tool", name: "answer" },
      });
      const block = (j?.content ?? []).find((b: any) => b.type === "tool_use");
      if (!block) throw new HunchError("TEACHER_ERROR", "no tool_use block");
      return block.input;
    },
  };
}

export interface TeacherOptions {
  /** Samples per state. >1 samples at temperature 1 and yields soft labels (default 1). */
  samples?: number;
  /** Parallel requests (default 4). */
  concurrency?: number;
  /** Cache labels across runs: a Map, or a JSONL file path (Bun/Node). */
  cache?: Map<string, Record<string, unknown>> | string;
  onLabel?: (done: number, total: number) => void;
}

/** Label states with a teacher. Returns training examples. */
export async function distill(
  teacher: Teacher,
  questions: Questions,
  states: JsonValue[],
  opts: TeacherOptions = {},
): Promise<{ state: JsonValue; answers: Record<string, unknown> }[]> {
  await init_();
  const schema = JSON.parse(questionsToSchema(JSON.stringify(questions)));
  const samples = Math.max(1, opts.samples ?? 1);
  const temperature = samples > 1 ? 1 : 0;
  const cache = await openCache(opts.cache);
  const key = (s: JsonValue) => `${teacher.name}|${samples}|${JSON.stringify(questions)}|${JSON.stringify(s)}`;
  const out: { state: JsonValue; answers: Record<string, unknown> }[] = new Array(states.length);
  let next = 0;
  let done = 0;
  const worker = async () => {
    while (next < states.length) {
      const i = next++;
      const k = key(states[i]);
      let answers = cache.get(k);
      if (!answers) {
        const draws = [];
        for (let s = 0; s < samples; s++) draws.push(await teacher.sample(questions, schema, states[i], temperature));
        answers = JSON.parse(aggregateSamples(JSON.stringify(questions), JSON.stringify(draws))) as Record<string, unknown>;
        await cache.set(k, answers);
      }
      out[i] = { state: states[i], answers };
      opts.onLabel?.(++done, states.length);
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, opts.concurrency ?? 4) }, worker));
  return out;
}

async function openCache(c: TeacherOptions["cache"]) {
  if (!c) {
    const m = new Map<string, Record<string, unknown>>();
    return { get: (k: string) => m.get(k), set: async (k: string, v: Record<string, unknown>) => void m.set(k, v) };
  }
  if (c instanceof Map) return { get: (k: string) => c.get(k), set: async (k: string, v: Record<string, unknown>) => void c.set(k, v) };
  const { readFile, appendFile } = await import("node:fs/promises");
  const m = new Map<string, Record<string, unknown>>();
  try {
    for (const line of (await readFile(c, "utf8")).split("\n")) {
      if (!line.trim()) continue;
      const { k, v } = JSON.parse(line);
      m.set(k, v);
    }
  } catch {
    /* no cache yet */
  }
  return {
    get: (k: string) => m.get(k),
    set: async (k: string, v: Record<string, unknown>) => {
      m.set(k, v);
      await appendFile(c, JSON.stringify({ k, v }) + "\n");
    },
  };
}

export const teacher = { openai, anthropic };
