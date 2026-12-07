/// <reference lib="webworker" />
// Runs the Hunch SDK off the main thread: loading, asking, training, evaluating.
import { hunch, type Model, type Questions, type Example } from "hunch";

let base: Model | undefined;
let tuned: Model | undefined;

type Msg =
  | { id: number; type: "load"; parts: string[]; bytes: number; gpu: boolean }
  | { id: number; type: "ask"; questions: Questions; state: unknown; useTuned: boolean }
  | { id: number; type: "train"; task: string; questions: Questions; examples: Example[]; opts: Record<string, number> }
  | { id: number; type: "eval"; questions: Questions; examples: Example[]; zeroShot: boolean }
  | { id: number; type: "download" }
  | { id: number; type: "reset" };

const post = (m: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

async function fetchParts(id: number, parts: string[], total: number): Promise<Uint8Array> {
  const out = new Uint8Array(total);
  let off = 0;
  for (const url of parts) {
    const res = await fetch(url);
    if (!res.ok || !res.body) throw new Error(`[IO_ERROR] could not fetch ${url} (${res.status})`);
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      out.set(value, off);
      off += value.length;
      post({ id, type: "progress", phase: "download", done: off, total });
    }
  }
  return out.subarray(0, off);
}

self.onmessage = async (ev: MessageEvent<Msg>) => {
  const m = ev.data;
  try {
    switch (m.type) {
      case "load": {
        tuned = undefined;
        base = undefined;
        const bytes = await fetchParts(m.id, m.parts, m.bytes);
        post({ id: m.id, type: "progress", phase: "init" });
        const t = performance.now();
        base = await hunch.load(bytes, { gpu: m.gpu });
        // Warm up: the first decode compiles GPU kernels.
        await base.decide({ state: "warm up", questions: { ok: { type: "noul", instructions: "Is this a test?" } } }).catch(() => undefined);
        post({ id: m.id, type: "done", info: base.info, ms: performance.now() - t });
        break;
      }
      case "ask": {
        const model = m.useTuned && tuned ? tuned : base;
        if (!model) throw new Error("[INVALID_REQUEST] load a model first");
        const t = performance.now();
        const res = await model.decide({ state: m.state as never, questions: m.questions });
        post({ id: m.id, type: "done", res, ms: performance.now() - t, tuned: model === tuned });
        break;
      }
      case "train": {
        if (!base) throw new Error("[INVALID_REQUEST] load a model first");
        const t = performance.now();
        const model = await base.clone();
        const report = await model.trainInPlace(m.task, m.questions, m.examples, {
          epochs: m.opts.epochs,
          lr: m.opts.lr,
          batchSize: m.opts.batchSize,
          validation: m.opts.validation,
          onProgress: (p) => void post({ id: m.id, type: "progress", phase: "train", progress: p }),
        });
        tuned = model;
        post({ id: m.id, type: "done", report, ms: performance.now() - t });
        break;
      }
      case "eval": {
        const model = m.zeroShot ? base : (tuned ?? base);
        if (!model) throw new Error("[INVALID_REQUEST] load a model first");
        const metrics = await model.evaluate(m.questions, m.examples);
        post({ id: m.id, type: "done", metrics });
        break;
      }
      case "download": {
        const model = tuned ?? base;
        if (!model) throw new Error("[INVALID_REQUEST] nothing to download");
        const bytes = model.toBytes();
        post({ id: m.id, type: "done", bytes }, [bytes.buffer]);
        break;
      }
      case "reset":
        tuned = undefined;
        post({ id: m.id, type: "done" });
        break;
    }
  } catch (e) {
    const err = e as { code?: string; message?: string };
    post({ id: m.id, type: "error", code: err.code ?? "INTERNAL", message: err.message ?? String(e) });
  }
};
