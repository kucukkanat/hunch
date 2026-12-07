import { init_, WasmModel, hasWebGpu } from "./runtime.js";
import {
  toHunchError,
  type DecisionRequest,
  type DecisionResponse,
  type Example,
  type JsonValue,
  type Metrics,
  type ModelInfo,
  type Progress,
  type Questions,
  type Tool,
  type ToolResponse,
  type TrainReport,
} from "./types.js";

export interface TrainOptions {
  /** `lora` (default and only): train a LoRA adapter on Needle's attention projections. */
  method?: "lora";
  /** Passes over the data (default: enough passes for `steps` optimizer steps). */
  epochs?: number;
  /** Optimizer steps to aim for when `epochs` is not set (default 300). Needle needs a few hundred steps to learn a task, however many rows you have. */
  steps?: number;
  /** Peak learning rate (default 2e-3), with warmup and cosine decay. */
  lr?: number;
  /** Examples per optimizer step (default 8). */
  batchSize?: number;
  /** Held-out fraction for validation metrics (default 0.2). */
  validation?: number;
  seed?: number;
  /** LoRA rank (default 16; alpha is twice the rank). */
  rank?: number;
  /** Train (and then answer) at this subnetwork depth (default: the model's). */
  depth?: number;
  /** Skip the zero-shot baseline evaluation before training. */
  skipBaseline?: boolean;
  /** Called after every optimizer step; return `false` to stop early. */
  onProgress?: (p: Progress) => void | boolean;
}

export interface DecodeOptions {
  /** Subnetwork depth (2 to the bundle's layers). Fewer layers: faster, less accurate. */
  depth?: number;
  /** Let the model write its reasoning line before typed answers. */
  think?: boolean;
}

export interface CallOptions {
  system?: string;
  /** Reason first (default true; the model is trained to, and refuses better). */
  think?: boolean;
  /** At most this many calls (default 4). */
  maxCalls?: number;
  /** Require at least one call (no refusal). */
  requireCall?: boolean;
}

export interface LoadOptions {
  /**
   * Run on WebGPU when the browser supports it (default true; Bun/Node use the CPU). Training is
   * about 17x faster than the browser's CPU path; short answers are about as fast.
   */
  gpu?: boolean;
}

async function run<T>(p: Promise<string>): Promise<T> {
  try {
    return JSON.parse(await p);
  } catch (e) {
    throw toHunchError(e);
  }
}

/** A loaded model: Needle 3, optionally with a trained adapter. */
export class Model {
  /** @internal */
  constructor(private inner: WasmModel) {}

  /** Metadata: layers, depth, trained task and its metrics, device. */
  get info(): ModelInfo {
    return JSON.parse(this.inner.info());
  }

  get name(): string {
    return this.info.name;
  }

  /** True when running on WebGPU. */
  get gpu(): boolean {
    return this.inner.gpu;
  }

  /** Change decoding depth or reasoning. */
  setDecode(opts: DecodeOptions): void {
    try {
      this.inner.setDecode(JSON.stringify({ depth: opts.depth ?? null, think: !!opts.think }));
    } catch (e) {
      throw toHunchError(e);
    }
  }

  /** Raw Jev-compatible call (untyped escape hatch). */
  async decide(req: DecisionRequest): Promise<DecisionResponse> {
    return run(this.inner.decide(JSON.stringify(req)));
  }

  /** Same questions over many states. */
  async decideBatch(states: JsonValue[], req: Omit<DecisionRequest, "state">): Promise<DecisionResponse[]> {
    return run(this.inner.decideBatch(JSON.stringify(states), JSON.stringify({ ...req, state: null })));
  }

  /** Tool calling: zero or more calls that fit the tools' JSON schemas. */
  async call(query: string, tools: Tool[], opts: CallOptions = {}): Promise<ToolResponse> {
    const req = { query, tools, system: opts.system, think: opts.think, max_calls: opts.maxCalls, require_call: !!opts.requireCall };
    return run(this.inner.callTools(JSON.stringify(req)));
  }

  /** Text embeddings (3072 floats, L2-normalised). */
  async embed(texts: string[]): Promise<number[][]> {
    return run(this.inner.embed(JSON.stringify(texts)));
  }

  /** Metrics per question on labeled examples, with the model as it is now. */
  async evaluate(questions: Questions, examples: Example[]): Promise<Record<string, Metrics>> {
    return run(this.inner.evaluate(JSON.stringify(questions), JSON.stringify(examples)));
  }

  /**
   * Train a task in place (replaces any previously trained task: one adapter per model).
   * Prefer `hunch.train()`, which copies the base model first.
   * @internal
   */
  async trainInPlace(task: string, questions: Questions, examples: Example[], opts: TrainOptions = {}): Promise<TrainReport> {
    const o = {
      method: opts.method ?? "lora",
      epochs: opts.epochs ?? null,
      steps: opts.steps ?? 300,
      lr: opts.lr ?? 2e-3,
      batch_size: opts.batchSize ?? 8,
      validation: opts.validation ?? 0.2,
      seed: opts.seed ?? 42,
      rank: opts.rank ?? 16,
      alpha: 2 * (opts.rank ?? 16),
      depth: opts.depth ?? null,
      skip_baseline: !!opts.skipBaseline,
    };
    const cb = (s: string) => opts.onProgress?.(JSON.parse(s)) !== false;
    return run(this.inner.train(task, JSON.stringify(questions), JSON.stringify(examples), JSON.stringify(o), cb));
  }

  /** Serialize to `.hunch` bytes (base weights unchanged, plus the trained task and adapter). */
  toBytes(): Uint8Array {
    try {
      return this.inner.toBytes();
    } catch (e) {
      throw toHunchError(e);
    }
  }

  /** Write the bundle to disk (Bun/Node). */
  async save(path: string): Promise<void> {
    const { writeFile } = await import("node:fs/promises");
    await writeFile(path, this.toBytes());
  }

  /** An independent copy (training one does not touch the other). */
  async clone(): Promise<Model> {
    return load(this.toBytes(), { gpu: this.gpu });
  }
}

export type ModelSource = Uint8Array | ArrayBuffer | string;

function cacheDir(): string {
  const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
  return env.HUNCH_HOME ?? `${env.HOME ?? env.USERPROFILE ?? "."}/.cache/hunch`;
}

const isServer = typeof process !== "undefined" && !!process.versions?.node;

/**
 * Whether this browser can run Hunch on WebGPU. The GPU kernels need the `subgroups` feature
 * (Chrome and Edge 128+ on most GPUs); elsewhere Hunch runs on the CPU.
 */
export async function webgpuSupported(): Promise<boolean> {
  if (isServer || !hasWebGpu()) return false;
  try {
    const gpu = (navigator as unknown as { gpu: { requestAdapter(): Promise<{ features: Set<string> } | null> } }).gpu;
    const adapter = await gpu.requestAdapter();
    return !!adapter?.features.has("subgroups");
  } catch {
    return false;
  }
}

/**
 * Load a model from bytes, a file path, or a model name (Bun/Node: resolved to
 * `$HUNCH_HOME/<name>.hunch`, default `~/.cache/hunch`). Never touches the network.
 */
export async function load(source: ModelSource, opts: LoadOptions = {}): Promise<Model> {
  await init_();
  let bytes: Uint8Array;
  if (typeof source === "string") {
    if (!isServer) {
      throw toHunchError(new Error("[INVALID_REQUEST] in the browser, pass the model bytes: hunch.load(new Uint8Array(await (await fetch(url)).arrayBuffer()))"));
    }
    const { readFile, access } = await import("node:fs/promises");
    let path = source;
    const looksLikeName = !source.includes("/") && !source.includes("\\") && !source.endsWith(".hunch");
    if (looksLikeName) path = `${cacheDir()}/${source}.hunch`;
    try {
      await access(path);
    } catch {
      throw toHunchError(new Error(`[IO_ERROR] model not found at ${path}${looksLikeName ? " (build one with `hunch import`; Hunch never fetches models itself)" : ""}`));
    }
    bytes = new Uint8Array(await readFile(path));
  } else {
    bytes = source instanceof Uint8Array ? source : new Uint8Array(source);
  }
  const gpu = (opts.gpu ?? true) && (await webgpuSupported());
  try {
    return new Model(await WasmModel.load(bytes, gpu));
  } catch (e) {
    throw toHunchError(e);
  }
}
