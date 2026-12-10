// Demo 27: the inspector's engine, in the browser. A port of demo 25's engine.py and server.py:
// each request the page makes gets the answer, in the same form, that demo 25's server gives,
// so that demo 25's page works on it nearly unchanged. Runs in a Web Worker (worker.js) and in
// Node (the tests).
//
//   overview()                      the model: settings, files, tensors, tokenizer
//   tensorDetail(name)              one tensor: values, distribution, picture, bf16 bits
//   tokenize(text), render(msgs)    text to tokens; the chat template
//   tokenDetail(id)                 a token's row of the embedding and its nearest tokens
//   generate(msgs, settings, emit)  the answer, token by token, with sampling and activity
//   inspect(ids, settings, target)  one position recomputed with everything recorded
//   blockDetail(key, b)             one block of the last inspection
//   steerInfo(layer, pos, neg)      a steering vector and what it reads as

import { N_BINS } from "./model.js";

const TOP = 20;                     // tokens listed in a distribution

// ---- numbers to the page's formats ---------------------------------------------------------------

/** float32 -> IEEE half (round to nearest even), as 16 bits. */
export function toHalf(v) {
  const f = new Float32Array([v]), u = new Uint32Array(f.buffer)[0];
  const sign = (u >>> 16) & 0x8000, e = (u >>> 23) & 0xff, m = u & 0x7fffff;
  if (e === 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
  let ex = e - 127 + 15;
  if (ex >= 31) return sign | 0x7c00;
  if (ex <= 0) {
    if (ex < -10) return sign;
    const mm = m | 0x800000, shift = 14 - ex;
    let h = mm >> shift;
    const rem = mm & ((1 << shift) - 1), halfway = 1 << (shift - 1);
    if (rem > halfway || (rem === halfway && (h & 1))) h++;
    return sign | h;
  }
  let h = sign | (ex << 10) | (m >> 13);
  const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
  return h;
}

export function b64(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

/** An array of numbers as base64 of float16 bytes (the page decodes them itself). */
export function b64f16(a) {
  const u = new Uint16Array(a.length);
  for (let i = 0; i < a.length; i++) u[i] = toHalf(a[i]);
  return b64(new Uint8Array(u.buffer));
}

const norm = (a, o = 0, n = a.length - o) => { let s = 0; for (let i = 0; i < n; i++) s += a[o + i] ** 2; return Math.sqrt(s); };
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const r5 = (x, d) => Math.round(x * 10 ** d) / 10 ** d;
const argsortDesc = (a, n = a.length) => Int32Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j] - a[i] || i - j);
/** The indices of the k largest values, largest first (ties: lower index first), without
 *  sorting everything. */
function topK(a, k) {
  const idx = [];
  for (let i = 0; i < a.length; i++) {
    if (idx.length === k && a[i] <= a[idx[k - 1]]) continue;
    let j = idx.length < k ? idx.length : k - 1;
    while (j > 0 && a[i] > a[idx[j - 1]]) { if (j < k) idx[j] = idx[j - 1]; j--; }
    idx[j] = i;
    if (idx.length > k) idx.length = k;
  }
  return idx;
}

/** A small seeded random number generator (sfc32): same seed, same draws. Not numpy's: the
 *  draws differ from demo 25's for the same seed. */
function rng(seed) {
  let a = 0x9e3779b9, b = 0x243f6a88, c = 0xb7e15162, d = seed >>> 0;
  const next = () => {
    a >>>= 0; b >>>= 0; c >>>= 0; d >>>= 0;
    const t = (a + b) | 0; a = b ^ (b >>> 9); b = (c + (c << 3)) | 0; c = (c << 21) | (c >>> 11); d = (d + 1) | 0;
    const r = (t + d) | 0; c = (c + r) | 0;
    return (r >>> 0) / 4294967296;
  };
  for (let i = 0; i < 12; i++) next();
  return { random: next };
}

// ---- the settings of one request, checked ------------------------------------------------------

class Controls {
  constructor(eng, s = {}) {
    s = s || {};
    const f = (k, d, lo, hi) => Math.min(Math.max(Number(s[k] ?? d), lo), hi);
    this.temperature = f("temperature", 0.7, 0, 5);
    this.top_k = Math.trunc(f("top_k", 20, 0, eng.V));
    this.top_p = f("top_p", 0.8, 0, 1);
    this.min_p = f("min_p", 0, 0, 1);
    this.repeat_penalty = f("repeat_penalty", 1, 0.5, 3);
    this.repeat_last_n = Math.trunc(f("repeat_last_n", 64, 0, 4096));
    this.seed = Math.trunc(f("seed", 0, 0, 2 ** 31));
    this.max_tokens = Math.trunc(f("max_tokens", 300, 1, 16384));
    this.logit_bias = new Map();
    for (const [k, v] of Object.entries(s.logit_bias || {})) if (k >= 0 && k < eng.V) this.logit_bias.set(Number(k), Math.min(Math.max(Number(v), -100), 100));
    this.skip = new Set((s.skip_blocks || []).map(Number).filter((b) => b >= 0 && b < eng.nLayers));
    this.heads = new Map();
    for (const [b, h] of s.ablate_heads || []) {
      if (b >= 0 && b < eng.nLayers && h >= 0 && h < eng.H) { if (!this.heads.has(+b)) this.heads.set(+b, new Set()); this.heads.get(+b).add(+h); }
    }
    this.headMask = new Map([...this.heads].map(([b, hs]) => [b, Float32Array.from({ length: eng.H }, (_, h) => (hs.has(h) ? 0 : 1))]));
    this.steer = null;
    const st = s.steer || {};
    // what changes the keys and values the cache holds (sampling and recording do not)
    this.key = JSON.stringify([[...this.skip].sort((a, b) => a - b), [...this.heads].map(([b, hs]) => [b, [...hs].sort()]).sort(),
                               st.positive && st.negative && Number(st.strength || 0) ? [st.layer, Number(st.strength), st.positive, st.negative] : null]);
    if (st.positive && st.negative && Number(st.strength || 0)) {
      const layer = Math.min(Math.max(Math.trunc(st.layer ?? eng.nLayers / 2), 0), eng.nLayers - 1);
      const { vec } = eng.steerVector(layer, String(st.positive).slice(0, 2000), String(st.negative).slice(0, 2000));
      this.steer = { layer, vec: vec.map((x) => x * Number(st.strength)) };
    }
    this.activity = s.activity ?? true;
  }

  describe() {
    return { temperature: this.temperature, top_k: this.top_k, top_p: this.top_p, min_p: this.min_p, repeat_penalty: this.repeat_penalty,
             lora: false, skip_blocks: [...this.skip].sort((a, b) => a - b),
             ablate_heads: [...this.heads].flatMap(([b, hs]) => [...hs].map((h) => [b, h])).sort((x, y) => x[0] - y[0] || x[1] - y[1]),
             steer_layer: this.steer ? this.steer.layer : null };
  }
}

// ---- the engine -------------------------------------------------------------------------------

export class Engine {
  /** model: model.js's Model; tok: tokenizer.js's Tokenizer; header: the safetensors header;
   *  files: [{name, bytes}] as fetched; source: where the files came from (shown on the page). */
  constructor({ id, repo, model, tok, cfg, header, files, source, generationConfig = {} }) {
    Object.assign(this, { id, repo, model, tok, cfg, header, files, source, generationConfig });
    this.be = model.be;
    this.V = model.V; this.D = model.D; this.H = model.H; this.KV = model.KV; this.hd = model.hd;
    this.nLayers = model.nLayers; this.ff = model.ff;
    this.eos = new Set([cfg.eos_token_id].flat());
    this._norms = null;
    this._steer = new Map();
    this.inspections = new Map();
    this.sessions = [];             // recent generations: {ids, cache, key, act}, to reuse their caches
  }

  // ---- reusing the key/value cache of a recent generation ----
  // Reading a prompt costs a full forward pass per token (in JavaScript about 11 tokens a
  // second). The keys and values of a position depend only on the tokens up to it and on the
  // interventions, so a new request that starts with the same tokens, under the same
  // interventions, can take them from an earlier generation: a conversation's next turn reads
  // only the new text, and inspecting a position computes that position alone.

  _findSession(ids, key, needAct) {
    let best = null;
    for (const s of this.sessions) {
      if (s.key !== key || (needAct && !s.act)) continue;
      let n = 0;
      const lim = Math.min(ids.length, s.ids.length);
      while (n < lim && ids[n] === s.ids[n]) n++;
      if (!best || n > best.n) best = { s, n };
    }
    return best && best.n > 0 ? best : null;
  }

  /** A new cache holding copies of the first n positions of a session's cache (a skipped
   *  block's cache was never filled and stays empty). */
  _cacheUpTo(s, n) {
    const row = this.KV * this.hd;
    return { offset: n, layers: s.cache.layers.map((c) => {
      const m = Math.min(n, c.n);
      return { n: m, keys: c.keys.slice(0, Math.max(m, 1) * row), values: c.values.slice(0, Math.max(m, 1) * row) };
    }) };
  }

  _store(ids, cache, key, act) {
    this.sessions = this.sessions.filter((s) => !(s.key === key && s.ids.length <= ids.length && s.ids.every((t, i) => t === ids[i])));
    this.sessions.push({ ids, cache, key, act });
    while (this.sessions.length > 4) this.sessions.shift();
  }

  // ---- weights ----

  tensorRows() {
    return Object.entries(this.header).filter(([k]) => k !== "__metadata__").map(([name, t]) => {
      const count = t.shape.reduce((a, b) => a * b, 1);
      return { name, dtype: t.dtype, shape: t.shape, bytes: t.data_offsets[1] - t.data_offsets[0], file: "model.safetensors",
               role: "weights", logical_shape: t.shape, count, offset: t.data_offsets[0] };
    }).sort((a, b) => a.offset - b.offset).map(({ offset, ...t }) => t);
  }

  overview() {
    const tensors = this.tensorRows(), kinds = {};
    for (const t of tensors) {
      const k = kinds[t.dtype] ||= { tensors: 0, bytes: 0, weights: 0 };
      k.tensors++; k.bytes += t.bytes; k.weights += t.count;
    }
    const m = this.model;
    return {
      model: this.repo, path: this.source, architecture: this.cfg.model_type, config: this.cfg, moe: false,
      dims: { blocks: m.nLayers, width: m.D, heads: m.H, kv_heads: m.KV, head_dim: m.hd, vocab: m.V, ff: m.ff, experts: 0,
              experts_per_token: 0, tied_embeddings: m.tied, bins: N_BINS },
      files: this.files, tensors, total_weights: tensors.reduce((a, t) => a + t.count, 0), kinds,
      chat_template: this.tok.chatTemplate, special_tokens: this.tok.added.filter((a) => a.special).map((a) => ({ id: a.id, text: a.content })).slice(0, 40),
      eos: [...this.eos], adapter: null,
      kv_bytes_per_token: m.nLayers * 2 * m.KV * m.hd * 4, kv_bytes_per_number: 4,
      id: this.id, generation_config: this.generationConfig, think: null, backend: this.be.name,
      weights_bytes_in_memory: tensors.reduce((a, t) => a + t.count, 0) * 4,
    };
  }

  /** One tensor: its first values, distribution, a picture, and how bf16 stores a number. */
  tensorDetail(name) {
    const info = this.header[name];
    if (!info) throw new Error(`no tensor ${name}`);
    const vals = this.model.weights.get(name);
    const shape = info.shape.length === 1 ? [1, info.shape[0]] : info.shape;
    const [r, c] = shape, n = vals.length;
    const out = { name, shape: info.shape, dtype: info.dtype === "BF16" ? "bfloat16" : info.dtype.toLowerCase() };
    out.first = [];
    for (let i = 0; i < Math.min(4, r); i++) out.first.push(Array.from(vals.subarray(i * c, i * c + Math.min(16, c)), (v) => r5(v, 5)));
    let mn = Infinity, mx = -Infinity, sum = 0, zeros = 0;
    for (let i = 0; i < n; i++) { const v = vals[i]; if (v < mn) mn = v; if (v > mx) mx = v; sum += v; if (v === 0) zeros++; }
    const mean = sum / n;
    let ss = 0;
    for (let i = 0; i < n; i++) ss += (vals[i] - mean) ** 2;
    const counts = new Array(60).fill(0), w = (mx - mn) / 60 || 1;
    for (let i = 0; i < n; i++) counts[Math.min(59, Math.floor((vals[i] - mn) / w))]++;
    out.hist = { counts, lo: mn, hi: mx };
    out.stats = { mean, std: Math.sqrt(ss / n), min: mn, max: mx, zeros: zeros / n };
    // a picture: |value| averaged over blocks, at most 256 x 256
    const br = Math.max(1, Math.floor(r / 256)), bc = Math.max(1, Math.floor(c / 256));
    const ir = Math.floor(r / br), ic = Math.floor(c / bc), img = new Float32Array(ir * ic);
    for (let i = 0; i < ir * br; i++) for (let j = 0; j < ic * bc; j++) img[Math.floor(i / br) * ic + Math.floor(j / bc)] += Math.abs(vals[i * c + j]);
    for (let k = 0; k < img.length; k++) img[k] /= br * bc;
    const sorted = Float32Array.from(img).sort(), pos = 0.99 * (sorted.length - 1), lo = Math.floor(pos);
    const hi = (sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (pos - lo)) || 1;
    out.image = { rows: ir, cols: ic, block: [br, bc], data: b64(Uint8Array.from(img, (v) => Math.trunc(Math.min(255, Math.max(0, (v / hi) * 255))))) };
    if (info.dtype === "BF16") {
      // the first numbers as stored: bf16 is the top 16 bits of a float32
      const u = new Uint32Array(vals.buffer, vals.byteOffset, Math.min(4, n));
      out.bf16 = Array.from(u, (x, i) => {
        const h = x >>> 16, e = (h >> 7) & 0xff, f = h & 0x7f;
        return { value: vals[i], hex: h.toString(16).padStart(4, "0"), bits: h.toString(2).padStart(16, "0"), sign: h >> 15, exponent: e, fraction: f };
      });
    }
    return out;
  }

  // ---- tokens ----

  tokenize(text) { return { tokens: this.tok.tokenList(this.tok.encode(String(text).slice(0, 20000))) }; }

  render(messages) { const { text, ids } = this.tok.render(messages); return { text, tokens: this.tok.tokenList(ids) }; }

  embedNorms() {
    if (!this._norms) {
      const E = this.model.embedW, D = this.D;
      this._norms = Float32Array.from({ length: this.V }, (_, i) => norm(E, i * D, D));
    }
    return this._norms;
  }

  tokenDetail(t) {
    t = ((Number(t) % this.V) + this.V) % this.V;
    const D = this.D, row = this.model.embedW.slice(t * D, (t + 1) * D);
    const sims = this.be.read(this.be.linear(row, 1, this.model.embedW, this.V, D));
    const nr = norm(row), ns = this.embedNorms();
    for (let i = 0; i < this.V; i++) sims[i] /= ns[i] * nr + 1e-9;
    const order = topK(sims, 16);
    return { token: this.tok.tokenList([t])[0], row: b64f16(row), norm: nr,
             neighbours: Array.from(order, (j) => ({ ...this.tok.tokenList([j])[0], similarity: r5(sims[j], 4) })) };
  }

  // ---- sampling ----

  /** Choose the next token, the way llama.cpp and mlx-lm order it: logit bias and repetition
   *  penalty, then top-k, top-p and min-p on the probabilities at temperature 1, then the
   *  temperature on what is left, then a random draw (rand null: no draw). */
  sample(logits, ctl, context, rand) {
    const V = this.V, raw = Float64Array.from(logits), z = Float64Array.from(logits);
    for (const [t, b] of ctl.logit_bias) z[t] += b;
    if (ctl.repeat_penalty !== 1 && ctl.repeat_last_n) {
      for (const t of new Set(context.slice(-ctl.repeat_last_n))) z[t] = z[t] > 0 ? z[t] / ctl.repeat_penalty : z[t] * ctl.repeat_penalty;
    }
    let zmax = -Infinity;
    for (let i = 0; i < V; i++) if (z[i] > zmax) zmax = z[i];
    const p1 = new Float64Array(V);
    let s = 0;
    for (let i = 0; i < V; i++) { p1[i] = Math.exp(z[i] - zmax); s += p1[i]; }
    for (let i = 0; i < V; i++) p1[i] /= s;
    const order = argsortDesc(z), rankOf = new Int32Array(V);
    order.forEach((t, r) => { rankOf[t] = r; });
    const keep = new Uint8Array(V).fill(1), kept = {};
    if (ctl.top_k) for (let r = ctl.top_k; r < V; r++) keep[order[r]] = 0;
    const count = () => keep.reduce((a, b) => a + b, 0);
    kept.top_k = count();
    if (ctl.top_p < 1) {
      let cum = 0, cut = V;
      for (let r = 0; r < V; r++) { cum += keep[order[r]] ? p1[order[r]] : 0; if (cum >= ctl.top_p) { cut = r + 1; break; } }
      for (let r = cut; r < V; r++) keep[order[r]] = 0;
    }
    kept.top_p = count();
    if (ctl.min_p > 0) { const pm = p1[order[0]]; for (let i = 0; i < V; i++) if (p1[i] < ctl.min_p * pm) keep[i] = 0; }
    kept.min_p = count();
    const q = new Float64Array(V);
    if (ctl.temperature <= 0) q[order[0]] = 1;
    else {
      let m = -Infinity, qs = 0;
      for (let i = 0; i < V; i++) if (keep[i] && z[i] / ctl.temperature > m) m = z[i] / ctl.temperature;
      for (let i = 0; i < V; i++) { q[i] = keep[i] ? Math.exp(z[i] / ctl.temperature - m) : 0; qs += q[i]; }
      for (let i = 0; i < V; i++) q[i] /= qs;
    }
    let u = null, chosen = order[0];
    if (rand && ctl.temperature > 0) {
      u = rand.random();
      let cum = 0;
      chosen = order[V - 1];
      for (let r = 0; r < V; r++) { cum += q[order[r]]; if (cum >= u) { chosen = order[r]; break; } }
    }
    const show = Array.from(order.subarray(0, TOP));
    if (!show.includes(chosen)) show.push(chosen);
    const toks = this.tok.tokenList(show);
    const rows = toks.map((tk, k) => { const t = show[k]; return { ...tk, logit: r5(raw[t], 3), adjusted: r5(z[t], 3), p1: p1[t], kept: !!keep[t], q: q[t], rank: rankOf[t] + 1 }; });
    let ent = 0;
    for (let i = 0; i < V; i++) if (p1[i] > 0) ent -= p1[i] * Math.log2(p1[i]);
    return { chosen, samp: { rows, kept, u, chosen, rank: rankOf[chosen] + 1, entropy_bits: r5(ent, 3), greedy: ctl.temperature <= 0 } };
  }

  // ---- generation ----

  _act(act) {
    return Object.fromEntries(Object.entries(act).map(([k, v]) => [k, { shape: v.shape, data: b64f16(v.data) }]));
  }

  /** Write the answer to the messages, token by token: emit(kind, data) for "prompt", each
   *  "token" and "done". prefix: text the answer starts with, given instead of drawn. Between
   *  tokens it gives the worker a moment, so that a cancel message can arrive. */
  async generate(messages, settings, emit, cancelled = () => false, prefix = null) {
    const ctl = new Controls(this, settings), m = this.model;
    let { text, ids } = this.tok.render(messages);
    const givenFrom = ids.length;
    if (prefix) { ids = ids.concat(this.tok.encode(prefix)); text += prefix; }
    const recMode = ctl.activity ? "activity" : null;
    // the start of the prompt from a recent generation's cache (not the given text: its scores need a pass)
    const hit = this._findSession(ids, ctl.key, ctl.activity);
    const reuse = hit ? Math.min(hit.n, givenFrom - 1) : 0;
    const cache = reuse ? this._cacheUpTo(hit.s, reuse) : m.newCache();
    let t0 = performance.now();
    const scores = {};
    let { logits, rec } = m.forward(ids.slice(reuse), cache, ctl, recMode, null, scores, givenFrom - reuse);
    const prefill = (performance.now() - t0) / 1000;
    const ev = { text, tokens: this.tok.tokenList(ids), prefill_s: prefill, reused: reuse, controls: ctl.describe(), steer: null, given_from: givenFrom };
    if (ctl.steer) ev.steer = { layer: ctl.steer.layer, norm: norm(ctl.steer.vec) };
    const acts = [];                // the activity of every position run, to keep with the cache
    if (rec) {
      if (reuse) for (const k of ["heads", "bins", "parts"]) {
        const n = rec[k].data.length / rec[k].shape[0], old = hit.s.act[k].subarray(0, reuse * n), all = new Float32Array(old.length + rec[k].data.length);
        all.set(old); all.set(rec[k].data, old.length);
        rec[k] = { shape: [ids.length, ...rec[k].shape.slice(1)], data: all };
      }
      acts.push(rec);
      ev.activity = this._act(rec);
    }
    if (ids.length > givenFrom) {
      const gids = ids.slice(givenFrom);
      let shown = "";
      ev.given = (scores.given || []).map((g, k) => {
        const full = this.tok.decode(gids.slice(0, k + 1));
        const delta = full.endsWith("�") ? "" : full.slice(shown.length);
        if (delta) shown = full;
        return { p: g.p, rank: g.rank, top: this.tok.tokenList([g.top])[0], delta };
      });
    }
    emit("prompt", ev);
    const rand = rng(ctl.seed), context = ids.slice(), out = [], times = [];
    let shown = "", ended = "max_tokens";
    for (let i = 0; i < ctl.max_tokens; i++) {
      const t1 = performance.now();
      const { chosen: tok, samp } = this.sample(logits, ctl, context, rand);
      const tSample = performance.now() - t1;
      out.push(tok); context.push(tok);
      const full = this.tok.decode(out.filter((t) => !this.eos.has(t)));
      const delta = full.endsWith("�") ? "" : full.slice(shown.length);
      if (delta) shown = full;
      const tev = { i, position: context.length - 1, token: this.tok.tokenList([tok])[0], delta, sampling: samp, sample_ms: tSample };
      if (this.eos.has(tok)) { tev.eos = true; emit("token", tev); ended = "eos"; break; }
      if (cancelled()) { emit("token", tev); ended = "stopped"; break; }
      const t2 = performance.now();
      ({ logits, rec } = m.forward([tok], cache, ctl, recMode));
      const step = performance.now() - t2;
      times.push(step);
      tev.forward_ms = step;
      if (rec) { tev.activity = this._act(rec); acts.push(rec); }
      emit("token", tev);
      await new Promise((r) => setTimeout(r, 0));
      if (cancelled()) { ended = "stopped"; break; }
    }
    let act = null;
    if (ctl.activity && acts.length) {
      act = {};
      for (const k of ["heads", "bins", "parts"]) {
        const all = new Float32Array(acts.reduce((a, r) => a + r[k].data.length, 0));
        let o = 0;
        for (const r of acts) { all.set(r[k].data, o); o += r[k].data.length; }
        act[k] = all;
      }
    }
    this._store(context.slice(0, cache.offset), cache, ctl.key, act);
    const used = cache.layers.reduce((a, c) => a + c.n, 0) * 2 * this.KV * this.hd * 4;
    const alloc = cache.layers.reduce((a, c) => a + c.keys.length + c.values.length, 0) * 4;
    t0 = times.reduce((a, b) => a + b, 0);
    emit("done", { prompt_tokens: ids.length, generated: out.length, ended, prefill_s: prefill,
                   prefill_tok_s: prefill ? (ids.length - reuse) / prefill : null, reused: reuse, decode_tok_s: times.length ? times.length / (t0 / 1000) : null,
                   kv_used_bytes: used, kv_allocated_bytes: alloc, weights_bytes: this.overview().weights_bytes_in_memory, ids: context });
  }

  // ---- inspection ----

  /** Recompute the prediction after `ids` with everything recorded for the last position. */
  inspect(ids, settings, target = null) {
    const ctl = new Controls(this, settings), m = this.model, be = this.be, D = this.D, V = this.V, B = this.nLayers;
    const t0 = performance.now();
    const hit = ids.length > 1 ? this._findSession(ids.slice(0, -1), ctl.key, false) : null;
    const reuse = hit && hit.n === ids.length - 1 ? hit.n : 0;
    const { logits, rec } = reuse ? m.forward(ids.slice(-1), this._cacheUpTo(hit.s, reuse), ctl, "full")
                                  : m.forward(ids, m.newCache(), ctl, "full");
    let t = target;
    if (t === null || t === undefined) { t = 0; for (let i = 1; i < V; i++) if (logits[i] > logits[t]) t = i; }
    t = ((Number(t) % V) + V) % V;
    const xs = rec.x, xFinal = xs[xs.length - 1];
    const rms = Math.sqrt(xFinal.reduce((a, v) => a + v * v, 0) / D + m.eps);
    const row = m.headW.subarray(t * D, (t + 1) * D);
    const d = Float32Array.from({ length: D }, (_, i) => (m.normW[i] * row[i]) / rms);
    const dla = (v) => dot(v, d);
    // the logit lens: x after the embedding and after each block, through the final norm and the unembedding
    const stacked = new Float32Array(xs.length * D);
    xs.forEach((x, i) => stacked.set(x, i * D));
    const lensLogits = be.read(m.unembed(m.norm(stacked, xs.length), xs.length));
    const lens = xs.map((_, i) => {
      const r = lensLogits.subarray(i * V, (i + 1) * V);
      let mx = -Infinity;
      for (let j = 0; j < V; j++) if (r[j] > mx) mx = r[j];
      let z = 0, rank = 1;
      for (let j = 0; j < V; j++) { z += Math.exp(r[j] - mx); if (r[j] > r[t]) rank++; }
      const top = topK(r, 5);
      return { top: Array.from(top, (j) => ({ ...this.tok.tokenList([j])[0], p: Math.exp(r[j] - mx) / z })), p: Math.exp(r[t] - mx) / z, rank };
    });
    const attDla = rec.att.map(dla), mlpDla = rec.mlp.map(dla), embDla = dla(xs[0]);
    const steerDla = ctl.steer ? dla(ctl.steer.vec) : 0;
    const T = ids.length, blocks = [], detail = [], attnMean = new Float32Array(B * T);
    rec.blocks.forEach((blk, b) => {
      const row = { block: b, skipped: !!blk.skipped, resid: norm(xs[b + 1]), att: norm(rec.att[b]), mlp: norm(rec.mlp[b]),
                    att_dla: attDla[b], mlp_dla: mlpDla[b], lens: lens[b + 1].top.slice(0, 3), target_p: lens[b + 1].p, target_rank: lens[b + 1].rank };
      const det = { block: b, skipped: row.skipped };
      if (!row.skipped) {
        const w = blk.attn, H = this.H, meanW = new Float32Array(T);
        for (let h = 0; h < H; h++) for (let q = 0; q < T; q++) meanW[q] += w[h * T + q] / H;
        row.sink = meanW[0];
        const topPos = T > 1 ? topK(meanW.subarray(1), Math.min(3, T - 1)).map((q) => q + 1) : [0];
        row.attends = topPos.map((q) => ({ position: q, weight: meanW[q] }));
        attnMean.set(meanW, b * T);
        const headDla = Array.from({ length: H }, (_, h) => dla(blk.headOut.subarray(h * D, (h + 1) * D)));
        let th = 0;
        headDla.forEach((v, h) => { if (Math.abs(v) > Math.abs(headDla[th])) th = h; });
        row.top_head = th;
        Object.assign(det, { attn: b64f16(w), attn_shape: [H, T], head_dla: headDla.map((v) => r5(v, 4)), head_size: Array.from(blk.headSize, (v) => r5(v, 3)) });
        // each feed-forward unit's contribution: its value times d . (its column of down_proj)
        const ff = this.ff, Wd = m.layers[b].down, back = new Float64Array(ff);
        for (let i = 0; i < D; i++) { const di = d[i], o = i * ff; for (let j = 0; j < ff; j++) back[j] += di * Wd[o + j]; }
        const a = blk.inner, contrib = Float64Array.from(a, (v, j) => v * back[j]);
        const absA = Float64Array.from(a, Math.abs), negC = contrib.map((v) => -v);
        const unit = (j) => ({ neuron: j, value: a[j], dla: contrib[j] });
        det.neurons = { count: ff, mean_abs: absA.reduce((x, y) => x + y, 0) / ff,
                        largest: topK(absA, 12).map(unit), for: topK(contrib, 8).map(unit), against: topK(negC, 8).map(unit) };
      }
      blocks.push(row); detail.push(det);
    });
    const { samp } = this.sample(logits, ctl, ids, null);
    const key = (Date.now() * 1000 + Math.floor(Math.random() * 1000)).toString(16);
    this.inspections.set(key, detail);
    while (this.inspections.size > 6) this.inspections.delete(this.inspections.keys().next().value);
    const emb = xs[0];
    return {
      key, position: ids.length, seconds: (performance.now() - t0) / 1000, reused: reuse,
      input: this.tok.tokenList([ids[ids.length - 1]])[0], target: this.tok.tokenList([t])[0],
      embedding: { row: b64f16(emb), norm: norm(emb), dla: embDla, lens: lens[0].top.slice(0, 3), target_p: lens[0].p, target_rank: lens[0].rank },
      blocks, steer_dla: steerDla, attn_mean: b64f16(attnMean), attn_mean_shape: [B, T],
      final: { rms, logit: logits[t], dla_sum: embDla + attDla.reduce((x, y) => x + y, 0) + mlpDla.reduce((x, y) => x + y, 0) + steerDla },
      sampling: samp, controls: ctl.describe(),
    };
  }

  blockDetail(key, b) {
    const d = this.inspections.get(key);
    if (!d) throw new Error("that inspection is no longer kept; click the token again");
    return d[Number(b)];
  }

  // ---- steering ----

  /** Mean of x after `layer` over the positions of one text, minus the same for the other text
   *  (the first position left out: its x is far larger than any other's). Kept for reuse. */
  steerVector(layer, positive, negative) {
    const k = JSON.stringify([layer, positive, negative]);
    if (this._steer.has(k)) return this._steer.get(k);
    const m = this.model, D = this.D, means = [], sizes = [];
    for (const text of [positive, negative]) {
      const ids = this.tok.encode(text);
      const { rec: r } = m.forward(ids, m.newCache(), {}, null, layer);
      const L = ids.length, from = L > 1 ? 1 : 0, mean = new Float32Array(D);
      let size = 0;
      for (let l = from; l < L; l++) { for (let i = 0; i < D; i++) mean[i] += r[l * D + i] / (L - from); size += norm(r, l * D, D) / (L - from); }
      means.push(mean); sizes.push(size);
    }
    const vec = means[0].map((v, i) => v - means[1][i]);
    const sc = this.be.read(m.unembed(m.norm(vec, 1), 1)), neg = sc.map((v) => -v);
    const info = { layer, norm: norm(vec), resid_norm: (sizes[0] + sizes[1]) / 2,
                   reads_as: this.tok.tokenList(topK(sc, 8)), reads_against: this.tok.tokenList(topK(neg, 8)) };
    const v = { vec, info };
    this._steer.set(k, v);
    while (this._steer.size > 8) this._steer.delete(this._steer.keys().next().value);
    return v;
  }

  steerInfo(layer, positive, negative) {
    layer = Math.min(Math.max(Math.trunc(layer ?? this.nLayers / 2), 0), this.nLayers - 1);
    positive = String(positive).slice(0, 2000); negative = String(negative).slice(0, 2000);
    if (!positive.trim() || !negative.trim()) throw new Error("both texts are needed");
    return this.steerVector(layer, positive, negative).info;
  }

  // ---- the requests demo 25's page makes, by path ----

  async request(method, path, body, emit, cancelled) {
    const u = new URL(path, "http://page/"), q = Object.fromEntries(u.searchParams);
    switch (`${method} ${u.pathname}`) {
      case "GET /api/models": return { models: [{ id: this.id, repo: this.repo, size_gb: 0.27, use: "the model this page runs", here: true, loaded: true }] };
      case "GET /api/overview": return this.overview();
      case "GET /api/tensor": return this.tensorDetail(q.name);
      case "GET /api/block": return this.blockDetail(q.key, q.b);
      case "POST /api/tokenize": return this.tokenize(body.text);
      case "POST /api/token": return this.tokenDetail(body.id);
      case "POST /api/render": return this.render(body.messages);
      case "POST /api/inspect": return this.inspect(body.ids.map(Number), body.settings || {}, body.target ?? null);
      case "POST /api/steer": return this.steerInfo(body.layer, body.positive, body.negative);
      case "POST /api/generate": return this.generate(body.messages, body.settings || {}, emit, cancelled, body.prefix || null);
      default: throw new Error(`not found: ${method} ${u.pathname}`);
    }
  }
}
