import { readFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import { defineConfig, loadEnv, type Plugin } from "vite";

// The search page's local voices: voice files on this computer that the dev server offers the
// page (search/local-voices/), and that no build contains. SEARCH_VOICES lists them, comma
// separated, in .env.local (not in git) or the environment: a voice of a real person is as good
// as their recording for cloning it, so it must not end up on the public site. Served to this
// computer only, even when the dev server listens on the network (--host).
function localVoices(files: string[]): Plugin {
  const voices = new Map(files.map((f) => [basename(f).replace(/\.voice\.json$/, ""), f]));
  return {
    name: "search-local-voices",
    apply: "serve", // the dev server only
    configureServer(server) {
      server.middlewares.use("/search/local-voices/", (req, res, next) => {
        const ip = req.socket.remoteAddress ?? "";
        if (!["127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(ip)) return next();
        const name = (req.url ?? "").split("?")[0].replace(/^\//, "");
        const key = name.replace(/\.voice\.json$/, "");
        let body: string | null = null;
        if (name === "index.json") body = JSON.stringify([...voices.keys()].map((k) => ({ key: k })));
        else if (name.endsWith(".voice.json") && voices.has(key)) body = readFileSync(voices.get(key)!, "utf8");
        if (body === null) return next();
        res.setHeader("Content-Type", "application/json");
        res.setHeader("Cache-Control", "no-store");
        res.end(body);
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "SEARCH_");
  const voiceFiles = (env.SEARCH_VOICES ?? "").split(",").map((s) => s.trim()).filter(Boolean);
  return {
    // Relative asset paths, so the built site works under any path: a GitHub Pages project site
    // lives at https://<account>.github.io/<repository>/.
    base: "./",
    plugins: [localVoices(voiceFiles)],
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
  };
});
