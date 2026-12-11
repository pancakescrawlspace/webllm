// Holds one collection's passage vectors and one model, and answers searches: the question is
// embedded here, in the browser, and compared with every passage's vector; the texts of the
// passages found are fetched as needed, 256 passages a file.
//
// The passage vectors were computed in advance with the same model file, the same library
// versions and the same pooling, on WebAssembly, and stored in 8 bits: a passage's vector
// (length 1) is its int8 codes times its scale. meta.json names the model, its revision and
// file, the pooling and the prefix a question needs. WebGPU gives practically the same vectors
// as WebAssembly (cosine above 0.9999995 for the files offered on it), so either backend fits.
import { AutoModel, AutoTokenizer, env } from "@huggingface/transformers";
import type { Device, FromWorker, Hit, ToWorker } from "./protocol";

interface Meta {
  key: string;
  model: { repo: string; revision: string; dtype: string; file: string };
  pooling: "sentence_embedding" | "mean" | "cls";
  query_prefix: string;
  max_tokens: number | null; // inputs are cut there (EmbeddingGemma's ONNX file takes at most 1024 tokens)
  count: number;
  dims: number;
}
interface Passage {
  id: string;
  label: string;
  text: string;
}
interface OutTensor {
  data: Float32Array;
  dims: number[];
}
type Tokenizer = Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
type Model = Awaited<ReturnType<typeof AutoModel.from_pretrained>>;

env.allowLocalModels = false;
const post = (msg: FromWorker) => self.postMessage(msg);

let meta: Meta | null = null;
let base = "";
let chunk = 256;
let codes: Int8Array = new Int8Array(0);
let scales: Float32Array = new Float32Array(0);
const texts = new Map<number, Promise<Passage[]>>(); // text files fetched, by number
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

/** One vector from the model's outputs, scaled to length 1, exactly as the preparation
 *  (prepare.mjs, pool) made the passages' vectors: change both together.
 *  sentence_embedding: the model's own; mean: the mean of the last hidden states over the
 *  tokens; cls: the first token's. */
function pool(kind: Meta["pooling"], out: Record<string, OutTensor>, mask: { data: ArrayLike<bigint | number> }): Float32Array {
  let v: Float32Array;
  if (kind === "sentence_embedding") {
    v = Float32Array.from(out.sentence_embedding.data);
  } else {
    const h = out.last_hidden_state;
    const T = h.dims[1];
    const D = h.dims[2];
    const x = h.data;
    v = new Float32Array(D);
    if (kind === "cls") {
      v.set(x.subarray(0, D));
    } else if (kind === "mean") {
      const keep = mask.data;
      const acc = new Float64Array(D);
      let n = 0;
      for (let t = 0; t < T; t++) {
        if (!Number(keep[t])) continue;
        n++;
        for (let j = 0; j < D; j++) acc[j] += x[t * D + j];
      }
      for (let j = 0; j < D; j++) v[j] = acc[j] / n;
    } else {
      throw new Error(`unknown pooling ${kind}`);
    }
  }
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n);
  for (let j = 0; j < v.length; j++) v[j] /= n;
  return v;
}

/** The text's vector, of length 1. */
async function embed(text: string): Promise<Float32Array> {
  if (!tokenizer || !model || !meta) throw new Error("Model not loaded");
  const inputs = await tokenizer([text], { padding: true, truncation: true, ...(meta.max_tokens ? { max_length: meta.max_tokens } : {}) });
  const out = (await model(inputs)) as Record<string, OutTensor>;
  return pool(meta.pooling, out, inputs.attention_mask as { data: ArrayLike<bigint> });
}

async function load(collection: string, key: string, device: Device, perFile: number) {
  const t0 = performance.now();
  const dec = new TextDecoder();
  base = collection;
  chunk = perFile;
  meta = JSON.parse(dec.decode(await download(`${base}${key}/meta.json`, "meta.json"))) as Meta;
  const m = meta;
  const progress_callback = (p: { status: string; file?: string; loaded?: number; total?: number }) => {
    if (p.status === "progress" && p.file) report(p.file, p.loaded ?? 0, p.total ?? 0);
  };
  const [vec, sca, tok, mod] = await Promise.all([
    download(`${base}${key}/vectors.i8`, "vectors.i8"),
    download(`${base}${key}/scales.f32`, "scales.f32"),
    AutoTokenizer.from_pretrained(m.model.repo, { revision: m.model.revision, progress_callback }),
    AutoModel.from_pretrained(m.model.repo, {
      revision: m.model.revision,
      dtype: m.model.dtype as never,
      model_file_name: m.model.file,
      device,
      progress_callback,
    }),
  ]);
  codes = new Int8Array(vec.buffer, vec.byteOffset, vec.byteLength);
  scales = new Float32Array(sca.slice().buffer);
  if (codes.length !== m.count * m.dims || scales.length !== m.count)
    throw new Error(`data do not match: ${codes.length} codes and ${scales.length} scales for ${m.count} × ${m.dims}`);
  tokenizer = tok;
  model = mod;
  // the first run on WebGPU compiles its shaders: do it now, not on the first question
  post({ type: "status", text: "Warming up…" });
  await embed(m.query_prefix + "warm-up");
  post({ type: "ready", ms: performance.now() - t0, passages: m.count });
}

/** Passage i's id, label and text, from its text file (fetched once). */
async function passage(i: number): Promise<Passage> {
  const f = Math.floor(i / chunk);
  if (!texts.has(f)) {
    const p = fetch(`${base}text/${f}.json`).then((r) => {
      if (!r.ok) throw new Error(`text file ${f}: HTTP ${r.status}`);
      return r.json() as Promise<Passage[]>;
    });
    p.catch(() => texts.delete(f)); // try again next time
    texts.set(f, p);
  }
  return (await texts.get(f)!)[i - f * chunk];
}

async function search({ id, query, k }: Extract<ToWorker, { type: "search" }>) {
  if (!meta) throw new Error("Not loaded");
  const t0 = performance.now();
  const q = await embed(meta.query_prefix + query);
  const t1 = performance.now();
  const { count: N, dims: D } = meta;
  // exactly as the preparation scores (prepare.mjs, scoreAll): change both together
  const scores = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0;
    const o = i * D;
    for (let j = 0; j < D; j++) s += codes[o + j] * q[j];
    scores[i] = s * scales[i];
  }
  const top = Array.from(scores.keys())
    .sort((a, b) => scores[b] - scores[a])
    .slice(0, k);
  const t2 = performance.now();
  const found = await Promise.all(top.map(passage));
  const hits: Hit[] = top.map((i, r) => ({ rank: r + 1, ...found[r], score: scores[i] }));
  post({ type: "results", id, hits, embedMs: t1 - t0, compareMs: t2 - t1 });
}

self.onmessage = async ({ data }: MessageEvent<ToWorker>) => {
  try {
    if (data.type === "load") await load(data.base, data.model, data.device, data.chunk);
    else await search(data);
  } catch (err) {
    post({ type: "error", id: data.type === "search" ? data.id : undefined, message: (err as Error).message });
  }
};
