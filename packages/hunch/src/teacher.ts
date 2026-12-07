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
  /** Any structured completion: a JSON object matching `schema`. */
  complete(system: string, user: string, schema: unknown, temperature: number): Promise<Record<string, unknown>>;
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
  const t: Teacher = {
    name: `openai:${cfg.model}`,
    async complete(system, user, schema, temperature) {
      const j = await post(cfg, url, cfg.apiKey ? { authorization: `Bearer ${cfg.apiKey}` } : {}, {
        model: cfg.model,
        temperature,
        messages: [
          { role: "system", content: system },
          { role: "user", content: user },
        ],
        response_format: { type: "json_schema", json_schema: { name: "hunch_task", strict: true, schema } },
      });
      const content = j?.choices?.[0]?.message?.content;
      if (typeof content !== "string") throw new HunchError("TEACHER_ERROR", "no message content");
      return JSON.parse(content);
    },
    sample: (_q, schema, state, temperature) => t.complete(SYSTEM, PROMPT_PREFIX + stateText(state), schema, temperature),
  };
  return t;
}

/** Anthropic-compatible Messages API, answering through a forced tool call. */
export function anthropic(cfg: TeacherConfig): Teacher {
  assertLocal(cfg);
  const base = cfg.baseURL.replace(/\/$/, "");
  const url = base.endsWith("/v1") ? `${base}/messages` : `${base}/v1/messages`;
  const t: Teacher = {
    name: `anthropic:${cfg.model}`,
    async complete(system, user, schema, temperature) {
      const headers: Record<string, string> = { "anthropic-version": "2023-06-01" };
      if (cfg.apiKey) headers["x-api-key"] = cfg.apiKey;
      const j = await post(cfg, url, headers, {
        model: cfg.model,
        max_tokens: 4096,
        temperature,
        system,
        messages: [{ role: "user", content: user }],
        tools: [{ name: "answer", description: "Submit the answer", input_schema: schema }],
        tool_choice: { type: "tool", name: "answer" },
      });
      const block = (j?.content ?? []).find((b: any) => b.type === "tool_use");
      if (!block) throw new HunchError("TEACHER_ERROR", "no tool_use block");
      return block.input;
    },
    sample: (_q, schema, state, temperature) => t.complete(SYSTEM, PROMPT_PREFIX + stateText(state), schema, temperature),
  };
  return t;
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

export interface GenerateOptions extends TeacherOptions {
  /** Rows to produce (default 200). */
  count?: number;
  /** Inputs requested per teacher call (default 20). */
  batch?: number;
  /** What the task is about; steers the invented inputs. */
  description?: string;
  onInvent?: (done: number, total: number) => void;
}

/**
 * Generate labeled training rows from scratch: the teacher invents realistic, varied inputs for
 * the questions, then labels them like `distill`.
 */
export async function generate(
  teacher: Teacher,
  questions: Questions,
  opts: GenerateOptions = {},
): Promise<{ state: JsonValue; answers: Record<string, unknown> }[]> {
  const count = opts.count ?? 200;
  const batch = Math.max(1, opts.batch ?? 20);
  const schema = { type: "object", properties: { inputs: { type: "array", items: { type: "string" } } }, required: ["inputs"], additionalProperties: false };
  const inputs: string[] = [];
  for (let tries = 0; inputs.length < count && tries < Math.ceil(count / batch) * 3; tries++) {
    const avoid = inputs.length ? `\n\nDo not repeat these earlier examples:\n${inputs.slice(-20).map((s) => `- ${s.slice(0, 120)}`).join("\n")}` : "";
    const user = `Task: ${opts.description ?? "Answer the questions about each input."}\n\nA small model will answer these questions about each input:\n${JSON.stringify(questions, null, 2)}\n\nWrite ${Math.min(batch, count - inputs.length)} realistic, varied inputs this model will see in production. Cover every option of every question, including hard and ambiguous cases, different lengths, tones and phrasings. Inputs only, no answers.${avoid}`;
    const out = await teacher.complete("You write realistic, diverse example inputs for training a classifier.", user, schema, 1);
    for (const s of (out.inputs as unknown[]) ?? []) if (typeof s === "string" && s.trim() && !inputs.includes(s)) inputs.push(s);
    opts.onInvent?.(Math.min(inputs.length, count), count);
  }
  return distill(teacher, questions, inputs.slice(0, count), opts);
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
