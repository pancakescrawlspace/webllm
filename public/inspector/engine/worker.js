// Demo 27: the Web Worker the engine runs in, so that the page stays responsive while the model
// computes. It downloads the model's files from Hugging Face (by a fixed revision), keeps them in
// the browser's Cache Storage for the next visit, converts the weights to 32-bit floats and
// answers the page's requests (engine.js), the way demo 25's server answers its page.
//
// Messages from the page:  {type: "load"}
//                          {type: "req", id, method, path, body}     one request (see engine.js)
//                          {type: "cancel", id}                      stop a generation
// Messages to the page:    {type: "progress", file, loaded, total, cached}
//                          {type: "ready", seconds, cached}  or  {type: "failed", message}
//                          {type: "event", id, kind, data}           generation events
//                          {type: "result", id, data}  or  {type: "error", id, message}
// The page cancels a download by ending the worker.

import { Tokenizer } from "./tokenizer.js";
import { parseHeader, tensorF32 } from "./safetensors.js";
import { cpu } from "./cpu.js";
import { Model } from "./model.js";
import { Engine } from "./engine.js";

export const MODEL = {
  id: "smollm2-135m",
  repo: "HuggingFaceTB/SmolLM2-135M-Instruct",
  revision: "12fd25f77366fa6b3b4b768ec3050bf629380bac",
  files: ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"],
};
const CACHE = "llm-inspector-models-v1";
const url = (f) => `https://huggingface.co/${MODEL.repo}/resolve/${MODEL.revision}/${f}`;

let engine = null;
const running = new Map();          // request id -> {cancelled}

/** One file's bytes: from Cache Storage if an earlier visit kept it, else downloaded (with
 *  progress) and then kept. */
async function getFile(name) {
  const u = url(name);
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* no Cache Storage (a private window): download each time */ }
  let r = cache ? await cache.match(u) : null;
  const cached = !!r;
  if (!r) {
    r = await fetch(u);
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status} from Hugging Face`);
  }
  const total = Number(r.headers.get("content-length")) || 0;
  const reader = r.body.getReader(), parts = [];
  let loaded = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    if (loaded - last > 2e6 || loaded === total) { postMessage({ type: "progress", file: name, loaded, total, cached }); last = loaded; }
  }
  const buf = new Uint8Array(loaded);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  if (cache && !cached) {
    try { await cache.put(u, new Response(buf, { headers: { "content-type": "application/octet-stream", "content-length": String(loaded) } })); }
    catch { /* the browser's storage is full or refused: the page still works, the next visit downloads again */ }
  }
  postMessage({ type: "progress", file: name, loaded, total: loaded, cached });
  return { buf: buf.buffer, bytes: loaded, cached };
}

async function load() {
  const t0 = performance.now();
  const got = {};
  for (const f of MODEL.files) got[f] = await getFile(f);
  const json = (f) => JSON.parse(new TextDecoder().decode(got[f].buf));
  const cfg = json("config.json");
  const tok = new Tokenizer(json("tokenizer.json"), json("tokenizer_config.json"));
  postMessage({ type: "progress", file: "converting the weights to 32-bit floats", loaded: 0, total: 0, cached: true });
  const buf = got["model.safetensors"].buf;
  const { header, start } = parseHeader(buf);
  const weights = new Map();
  for (const [name, info] of Object.entries(header)) if (name !== "__metadata__") weights.set(name, tensorF32(buf, start, info));
  delete got["model.safetensors"].buf;          // the 16-bit file is no longer needed: only the converted weights are kept
  const model = new Model(cfg, weights, cpu);
  engine = new Engine({
    id: MODEL.id, repo: MODEL.repo, model, tok, cfg, header,
    files: MODEL.files.map((f) => ({ name: f, bytes: got[f].bytes })),
    source: `huggingface.co/${MODEL.repo}, revision ${MODEL.revision.slice(0, 7)}`,
    // its generation_config.json recommends no sampling settings; these are the model card's example
    generationConfig: { temperature: 0.2, top_p: 0.9 },
  });
  return { seconds: (performance.now() - t0) / 1000, cached: MODEL.files.every((f) => got[f].cached) };
}

onmessage = async ({ data: m }) => {
  if (m.type === "load") {
    try { postMessage({ type: "ready", ...(await load()) }); }
    catch (e) { postMessage({ type: "failed", message: e.message || String(e) }); }
  } else if (m.type === "cancel") {
    const r = running.get(m.id);
    if (r) r.cancelled = true;
  } else if (m.type === "req") {
    if (!engine) { postMessage({ type: "error", id: m.id, message: "the model is not loaded yet" }); return; }
    const state = { cancelled: false };
    running.set(m.id, state);
    try {
      const data = await engine.request(m.method, m.path, m.body || {},
        (kind, d) => postMessage({ type: "event", id: m.id, kind, data: d }), () => state.cancelled);
      postMessage({ type: "result", id: m.id, data: data ?? null });
    } catch (e) {
      postMessage({ type: "error", id: m.id, message: e.message || String(e) });
    } finally {
      running.delete(m.id);
    }
  }
};
