import { resolve } from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  // Relative asset paths, so the built site works under any path: a GitHub Pages project site
  // lives at https://<account>.github.io/<repository>/.
  base: "./",
  build: {
    // WebLLM and ONNX Runtime ship as single multi-MB modules; splitting them gains nothing.
    chunkSizeWarningLimit: 7000,
    rolldownOptions: {
      input: {
        main: resolve(import.meta.dirname, "index.html"),
        chat: resolve(import.meta.dirname, "chat/index.html"),
        whisper: resolve(import.meta.dirname, "whisper/index.html"),
        depth: resolve(import.meta.dirname, "depth/index.html"),
        search: resolve(import.meta.dirname, "search/index.html"),
      },
    },
  },
  worker: { format: "es" },
  // Pre-bundling breaks onnxruntime-web's lazy loading of its .wasm/.mjs files.
  optimizeDeps: { exclude: ["@huggingface/transformers"] },
});
