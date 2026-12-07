/** Loads the WASM core once, in browsers, Bun and Node. */
import init, { initSync, WasmModel, questionsToSchema, schemaToQuestions, aggregateSamples, readHeader, hasWebGpu } from "../wasm/hunch.js";

export { WasmModel, questionsToSchema, schemaToQuestions, aggregateSamples, readHeader, hasWebGpu };

let ready: Promise<void> | undefined;

const isServer = typeof process !== "undefined" && !!process.versions?.node;

/**
 * Initialize the WASM runtime. Called automatically by `load()`; call it yourself only to pass
 * a custom location for `hunch_bg.wasm` (URL, Response or bytes).
 */
export function init_(wasm?: string | URL | Response | BufferSource): Promise<void> {
  if (!ready) {
    ready = (async () => {
      if (wasm !== undefined) {
        if (wasm instanceof ArrayBuffer || ArrayBuffer.isView(wasm)) initSync({ module: wasm });
        else await init({ module_or_path: wasm as string | URL | Response });
        return;
      }
      if (isServer) {
        const { readFile } = await import("node:fs/promises");
        const bytes = await readFile(new URL("../wasm/hunch_bg.wasm", import.meta.url));
        initSync({ module: bytes });
      } else {
        await init({ module_or_path: new URL("../wasm/hunch_bg.wasm", import.meta.url) });
      }
    })();
  }
  return ready;
}
