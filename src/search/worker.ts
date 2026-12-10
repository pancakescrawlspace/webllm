// Holds the passages, their vectors and the embedding model, and answers searches: the question
// is embedded here, in the browser, and compared with every passage's vector.
//
// The passage vectors were computed in advance with the same model, library, version and
// settings (Transformers.js, EmbeddingGemma's ONNX version with 4-bit weights, each text
// embedded alone): meta.json names the model, its revision and the prompt questions need.
import { AutoModel, AutoTokenizer, env } from "@huggingface/transformers";
import type { FromWorker, Hit, ToWorker } from "./protocol";

interface Meta {
  model: { repo: string; revision: string; dtype: string; file?: string }; // file: the ONNX file's base name
  query_prompt: string;
  count: number;
  dims: number;
}
interface Passage {
  id: string;
  label: string;
  text: string;
}
type Tokenizer = Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
type Model = Awaited<ReturnType<typeof AutoModel.from_pretrained>>;

env.allowLocalModels = false;
const post = (msg: FromWorker) => self.postMessage(msg);

let meta: Meta | null = null;
let passages: Passage[] = [];
let vectors: Float32Array = new Float32Array(0);
let tokenizer: Tokenizer | null = null;
let model: Model | null = null;

// Several files download at once; report their combined bytes.
const files = new Map<string, { loaded: number; total: number }>();
function report(file: string, loaded: number, total: number) {
  files.set(file, { loaded, total: Math.max(total, loaded) });
  let l = 0;
  let t = 0;
  for (const f of files.values()) {
    l += f.loaded;
    t += f.total;
  }
  post({ type: "progress", loaded: l, total: t, file });
}

async function download(url: string, name: string): Promise<Uint8Array> {
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`${name}: HTTP ${r.status}`);
  // with compression, content-length is the compressed size: only an estimate of the total
  const total = Number(r.headers.get("content-length")) || 0;
  const reader = r.body.getReader();
  const parts: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    report(name, loaded, total);
  }
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

/** The text's vector, scaled to length 1. */
async function embed(text: string): Promise<Float32Array> {
  if (!tokenizer || !model) throw new Error("Model not loaded");
  const inputs = await tokenizer([text], { padding: true, truncation: true });
  const out = (await model(inputs)) as { sentence_embedding: { data: Float32Array } };
  const v = Float32Array.from(out.sentence_embedding.data);
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n);
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}

async function load(base: string) {
  const t0 = performance.now();
  const dec = new TextDecoder();
  meta = JSON.parse(dec.decode(await download(base + "meta.json", "meta.json"))) as Meta;
  const m = meta;
  const progress_callback = (p: { status: string; file?: string; loaded?: number; total?: number }) => {
    if (p.status === "progress" && p.file) report(p.file, p.loaded ?? 0, p.total ?? 0);
  };
  const [vec, pas, tok, mod] = await Promise.all([
    download(base + "vectors.f32", "vectors.f32"),
    download(base + "passages.json", "passages.json"),
    AutoTokenizer.from_pretrained(m.model.repo, { revision: m.model.revision, progress_callback }),
    AutoModel.from_pretrained(m.model.repo, {
      revision: m.model.revision,
      dtype: m.model.dtype as never,
      model_file_name: m.model.file ?? "model",
      device: "wasm",
      progress_callback,
    }),
  ]);
  vectors = new Float32Array(vec.buffer, vec.byteOffset, vec.byteLength / 4);
  passages = JSON.parse(dec.decode(pas)) as Passage[];
  if (passages.length !== m.count || vectors.length !== m.count * m.dims)
    throw new Error(`data do not match: ${passages.length} passages, ${vectors.length} numbers for ${m.count} × ${m.dims}`);
  tokenizer = tok;
  model = mod;
  post({ type: "status", text: "Warming up…" });
  await embed(m.query_prompt + "warm-up");
  post({ type: "ready", ms: performance.now() - t0, passages: passages.length });
}

async function search({ id, query, k }: Extract<ToWorker, { type: "search" }>) {
  if (!meta) throw new Error("Not loaded");
  const t0 = performance.now();
  const q = await embed(meta.query_prompt + query);
  const t1 = performance.now();
  const { count: N, dims: D } = meta;
  const scores = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0;
    const o = i * D;
    for (let j = 0; j < D; j++) s += vectors[o + j] * q[j];
    scores[i] = s;
  }
  const top = Array.from(scores.keys())
    .sort((a, b) => scores[b] - scores[a])
    .slice(0, k);
  const hits: Hit[] = top.map((i, r) => ({ rank: r + 1, ...passages[i], score: scores[i] }));
  post({ type: "results", id, hits, embedMs: t1 - t0, compareMs: performance.now() - t1 });
}

self.onmessage = async ({ data }: MessageEvent<ToWorker>) => {
  try {
    if (data.type === "load") await load(data.base);
    else await search(data);
  } catch (err) {
    post({ type: "error", id: data.type === "search" ? data.id : undefined, message: (err as Error).message });
  }
};
