import { init_, WasmModel } from "./runtime.js";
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
  type TrainReport,
} from "./types.js";

export interface TrainOptions {
  /** `head` (default): train question heads on the frozen encoder. */
  method?: "head";
  epochs?: number;
  lr?: number;
  batchSize?: number;
  /** Held-out fraction for validation metrics (default 0.2). */
  validation?: number;
  seed?: number;
  /** Epochs for span heads (default 12). */
  spanEpochs?: number;
  onProgress?: (p: Progress) => void;
}

/** A loaded model. Methods are async so heavier backends can slot in later. */
export class Model {
  /** @internal */
  constructor(private inner: WasmModel) {}

  /** Metadata: tier, source encoder, trained tasks and their metrics. */
  get info(): ModelInfo {
    return JSON.parse(this.inner.info());
  }

  get name(): string {
    return this.info.name;
  }

  /** Raw Jev-compatible call (untyped escape hatch). */
  async decide(req: DecisionRequest): Promise<DecisionResponse> {
    try {
      return JSON.parse(this.inner.decide(JSON.stringify(req)));
    } catch (e) {
      throw toHunchError(e);
    }
  }

  /** Same questions over many states, in one encoder pass per batch. */
  async decideBatch(states: JsonValue[], req: Omit<DecisionRequest, "state">): Promise<DecisionResponse[]> {
    try {
      return JSON.parse(this.inner.decideBatch(JSON.stringify(states), JSON.stringify({ ...req, state: null })));
    } catch (e) {
      throw toHunchError(e);
    }
  }

  /** Metrics per question on labeled examples (trained heads, or zero-shot). */
  async evaluate(questions: Questions, examples: Example[], opts: { zeroShot?: boolean } = {}): Promise<Record<string, Metrics>> {
    try {
      return JSON.parse(this.inner.evaluate(JSON.stringify(questions), JSON.stringify(examples), !!opts.zeroShot));
    } catch (e) {
      throw toHunchError(e);
    }
  }

  /**
   * Train a task in place. Prefer `hunch.train()`, which copies the base model first.
   * @internal
   */
  async trainInPlace(task: string, questions: Questions, examples: Example[], opts: TrainOptions = {}): Promise<TrainReport> {
    const o = {
      method: opts.method ?? "head",
      epochs: opts.epochs ?? 30,
      lr: opts.lr ?? 5e-3,
      batch_size: opts.batchSize ?? 32,
      validation: opts.validation ?? 0.2,
      seed: opts.seed ?? 42,
      span_epochs: opts.spanEpochs ?? 12,
    };
    const cb = (s: string) => opts.onProgress?.(JSON.parse(s));
    try {
      return JSON.parse(this.inner.train(task, JSON.stringify(questions), JSON.stringify(examples), JSON.stringify(o), cb));
    } catch (e) {
      throw toHunchError(e);
    }
  }

  removeTask(name: string): boolean {
    return this.inner.removeTask(name);
  }

  /** Serialize to `.hunch` bytes (base weights + trained tasks). */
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
    return load(this.toBytes());
  }
}

export type ModelSource = Uint8Array | ArrayBuffer | string;

function cacheDir(): string {
  const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
  return env.HUNCH_HOME ?? `${env.HOME ?? env.USERPROFILE ?? "."}/.cache/hunch`;
}

/**
 * Load a model from bytes, a file path, or a model name (Bun/Node: resolved to
 * `$HUNCH_HOME/<name>.hunch`, default `~/.cache/hunch`). Never touches the network.
 */
export async function load(source: ModelSource): Promise<Model> {
  await init_();
  let bytes: Uint8Array;
  if (typeof source === "string") {
    const isServer = typeof process !== "undefined" && !!process.versions?.node;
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
      throw toHunchError(new Error(`[IO_ERROR] model not found at ${path}${looksLikeName ? " (download it once, Hunch never fetches models itself)" : ""}`));
    }
    bytes = new Uint8Array(await readFile(path));
  } else {
    bytes = source instanceof Uint8Array ? source : new Uint8Array(source);
  }
  try {
    return new Model(new WasmModel(bytes));
  } catch (e) {
    throw toHunchError(e);
  }
}
