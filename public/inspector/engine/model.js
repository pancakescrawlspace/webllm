// Demo 27: SmolLM2's forward pass (the Llama architecture), written out so that every
// intermediate result can be recorded and changed. A port of demo 25's Engine.forward.
//
//     tokens -> embed_tokens (one row per token)                    x: [tokens, D]
//     for each block:
//         attention:  input_layernorm -> q_proj, k_proj, v_proj -> RoPE
//                     -> softmax(q.k / sqrt(head_dim)) . v per head -> o_proj   -> added to x
//         feed-forward: post_attention_layernorm -> gate_proj, up_proj -> silu(gate) * up
//                     -> down_proj                                              -> added to x
//     norm -> unembedding (embed_tokens as a matrix: tied) -> one score per vocabulary token
//
// Recording (record = ...):
//   "activity"  every position: each head's output size, the feed-forward's middle values in 64
//               groups, and the sizes of what attention and feed-forward add and of x
//   "full"      the last position: what inspect() shows (attention weights, each head's output
//               through o_proj, the feed-forward's middle values, x after every block)
//   residAt     x after one given block, every position (for steering vectors)
// Interventions (ctl): skip (blocks left out), headMask (block -> H factors on the heads'
// outputs), steer ({layer, vec}: added to x after that block).
// All arithmetic goes through the backend (cpu.js); numbers are read back with be.read().

export const N_BINS = 64;

export class Model {
  constructor(cfg, weights, backend) {
    this.cfg = cfg;
    this.be = backend;
    this.weights = weights;        // name -> Float32Array, as in the file
    this.D = cfg.hidden_size;
    this.H = cfg.num_attention_heads;
    this.KV = cfg.num_key_value_heads;
    this.hd = cfg.head_dim || this.D / this.H;
    this.ff = cfg.intermediate_size;
    this.V = cfg.vocab_size;
    this.nLayers = cfg.num_hidden_layers;
    this.eps = cfg.rms_norm_eps;
    this.theta = cfg.rope_theta;
    this.tied = !!cfg.tie_word_embeddings;
    const w = (n) => { const t = weights.get(n); if (!t) throw new Error(`missing tensor ${n}`); return t; };
    this.embedW = w("model.embed_tokens.weight");
    this.headW = this.tied ? this.embedW : w("lm_head.weight");
    this.normW = w("model.norm.weight");
    this.layers = [];
    for (let b = 0; b < this.nLayers; b++) {
      const p = `model.layers.${b}.`;
      this.layers.push({
        ln1: w(p + "input_layernorm.weight"), ln2: w(p + "post_attention_layernorm.weight"),
        q: w(p + "self_attn.q_proj.weight"), k: w(p + "self_attn.k_proj.weight"),
        v: w(p + "self_attn.v_proj.weight"), o: w(p + "self_attn.o_proj.weight"),
        gate: w(p + "mlp.gate_proj.weight"), up: w(p + "mlp.up_proj.weight"), down: w(p + "mlp.down_proj.weight"),
      });
    }
  }

  /** An empty key/value cache: per block the keys and values of every position read so far. */
  newCache() {
    return { offset: 0, layers: this.layers.map(() => ({ n: 0, keys: new Float32Array(0), values: new Float32Array(0) })) };
  }

  _append(c, k, v, L) {
    const row = this.KV * this.hd, need = (c.n + L) * row;
    if (c.keys.length < need) {
      const cap = Math.max(need, c.keys.length * 2, 64 * row);
      const nk = new Float32Array(cap), nv = new Float32Array(cap);
      nk.set(c.keys.subarray(0, c.n * row)); nv.set(c.values.subarray(0, c.n * row));
      c.keys = nk; c.values = nv;
    }
    c.keys.set(k, c.n * row); c.values.set(v, c.n * row);
    c.n += L;
  }

  /** Scores for each row of h [L, D] (after the final norm). */
  unembed(h, L) { return this.be.linear(h, L, this.headW, this.V, this.D); }

  norm(x, L) { return this.be.rmsnorm(x, L, this.D, this.normW, this.eps); }

  /** Run tokens through the model, continuing `cache`. Returns {logits (the last position's
   *  scores), rec}. scoresOut/scoreFrom: for given tokens ids[scoreFrom..], each one's
   *  probability, rank and the model's own top token there (scoresOut.given). */
  forward(ids, cache, ctl = {}, record = null, residAt = null, scoresOut = null, scoreFrom = null) {
    const { be, D, H, KV, hd, ff } = this;
    const L = ids.length, B = this.nLayers, offset = cache.offset;
    const skip = ctl.skip || new Set(), masks = ctl.headMask || new Map(), steer = ctl.steer || null;
    const full = record === "full", act = record === "activity";
    let x = be.embed(this.embedW, D, ids);
    const rec = full ? { x: [be.read(be.rows(x, D, L - 1, L))], att: [], mlp: [], blocks: [] } : null;
    const nb = Math.ceil(ff / N_BINS);
    const activity = act ? { heads: new Float32Array(L * B * H), bins: new Float32Array(L * B * N_BINS), parts: new Float32Array(L * B * 3) } : null;
    const norm2 = (a, o, n) => { let s = 0; for (let i = 0; i < n; i++) s += a[o + i] ** 2; return Math.sqrt(s); };
    let resid = null;
    for (let b = 0; b < B; b++) {
      const c = cache.layers[b];
      if (skip.has(b)) {
        if (act) {
          const xs = be.read(x);
          for (let l = 0; l < L; l++) activity.parts[(l * B + b) * 3 + 2] = norm2(xs, l * D, D);
        }
        if (full) {
          rec.x.push(be.read(be.rows(x, D, L - 1, L)));
          rec.att.push(new Float32Array(D)); rec.mlp.push(new Float32Array(D));
          rec.blocks.push({ skipped: true });
        }
        if (residAt === b) resid = x;
        continue;
      }
      const ly = this.layers[b];
      const aIn = be.rmsnorm(x, L, D, ly.ln1, this.eps);
      const q = be.rope(be.linear(aIn, L, ly.q, H * hd, D), L, H, hd, offset, this.theta);
      const k = be.rope(be.linear(aIn, L, ly.k, KV * hd, D), L, KV, hd, offset, this.theta);
      const v = be.linear(aIn, L, ly.v, KV * hd, D);
      this._append(c, k, v, L);
      const { o, weights } = be.attention(q, L, H, KV, hd, c.keys, c.values, offset, masks.get(b) || null, full);
      const attOut = be.linear(o, L, ly.o, D, H * hd);
      x = be.add(x, attOut);
      const mIn = be.rmsnorm(x, L, D, ly.ln2, this.eps);
      const inner = be.siluMul(be.linear(mIn, L, ly.gate, ff, D), be.linear(mIn, L, ly.up, ff, D));
      const mlpOut = be.linear(inner, L, ly.down, D, ff);
      x = be.add(x, mlpOut);
      if (steer && steer.layer === b) x = be.addRow(x, L, D, steer.vec);
      if (residAt === b) resid = x;
      if (act) {
        const [oo, ii, aa, mm, xx] = [o, inner, attOut, mlpOut, x].map((t) => be.read(t));
        for (let l = 0; l < L; l++) {
          const r = l * B + b;
          for (let h = 0; h < H; h++) activity.heads[r * H + h] = norm2(oo, (l * H + h) * hd, hd);
          for (let g = 0; g < N_BINS; g++) {     // mean |value| per group; a short last group counts its missing places as 0
            let s = 0;
            for (let j = g * nb; j < Math.min((g + 1) * nb, ff); j++) s += Math.abs(ii[l * ff + j]);
            activity.bins[r * N_BINS + g] = s / nb;
          }
          activity.parts[r * 3] = norm2(aa, l * D, D);
          activity.parts[r * 3 + 1] = norm2(mm, l * D, D);
          activity.parts[r * 3 + 2] = norm2(xx, l * D, D);
        }
      }
      if (full) {
        const oLast = be.read(be.rows(o, H * hd, L - 1, L));
        // each head's output alone through o_proj: row h holds head h's part, zeros elsewhere
        const perHead = new Float32Array(H * H * hd);
        for (let h = 0; h < H; h++) perHead.set(oLast.subarray(h * hd, (h + 1) * hd), h * H * hd + h * hd);
        rec.blocks.push({
          attn: be.read(weights), headOut: be.read(be.linear(perHead, H, ly.o, D, H * hd)),
          headSize: Float32Array.from({ length: H }, (_, h) => norm2(oLast, h * hd, hd)),
          inner: be.read(be.rows(inner, ff, L - 1, L)),
        });
        rec.x.push(be.read(be.rows(x, D, L - 1, L)));
        rec.att.push(be.read(be.rows(attOut, D, L - 1, L)));
        rec.mlp.push(be.read(be.rows(mlpOut, D, L - 1, L)));
      }
    }
    cache.offset += L;
    if (scoresOut && scoreFrom !== null && scoreFrom > 0 && scoreFrom < L) {
      scoresOut.given = this.givenScores(x, ids, scoreFrom);
    }
    const logits = be.read(this.unembed(this.norm(be.rows(x, D, L - 1, L), 1), 1));
    let out = rec;
    if (act) out = { heads: { shape: [L, B, H], data: activity.heads }, bins: { shape: [L, B, N_BINS], data: activity.bins },
                     parts: { shape: [L, B, 3], data: activity.parts } };
    if (residAt !== null) out = be.read(resid);
    return { logits, rec: out };
  }

  /** For each token ids[start..]: the probability and rank the model gave it, and its own top
   *  token there. x: the last block's output for all of ids. */
  givenScores(x, ids, start) {
    const out = [], L = ids.length, V = this.V;
    for (let s0 = start; s0 < L; s0 += 64) {
      const s1 = Math.min(s0 + 64, L), n = s1 - s0;
      const lg = this.be.read(this.unembed(this.norm(this.be.rows(x, this.D, s0 - 1, s1 - 1), n), n));
      for (let r = 0; r < n; r++) {
        const row = lg.subarray(r * V, (r + 1) * V), t = ids[s0 + r], lt = row[t];
        let mx = -Infinity, top = 0, rank = 1;
        for (let j = 0; j < V; j++) { if (row[j] > mx) { mx = row[j]; top = j; } if (row[j] > lt) rank++; }
        let z = 0;
        for (let j = 0; j < V; j++) z += Math.exp(row[j] - mx);
        out.push({ p: Math.exp(lt - mx) / z, rank, top });
      }
    }
    return out;
  }
}
