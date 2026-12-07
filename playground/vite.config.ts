import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";

export default defineConfig({
  base: "./",
  resolve: { alias: { hunch: fileURLToPath(new URL("../packages/hunch/src/index.ts", import.meta.url)) } },
  worker: { format: "es" },
  build: { target: "es2022", outDir: "dist" },
  server: { fs: { allow: [".."] }, headers: { "Document-Policy": "js-profiling" } },
});
