// Demo 27: the operations a forward pass needs, on the CPU, in plain JavaScript on
// Float32Arrays (row-major: a [rows, cols] matrix is rows one after the other).
//
// The model (model.js) computes only through these functions, so that another backend (WebGPU
// compute shaders) can replace them; the model reads numbers back only through read().
// Sums are taken in JavaScript's 64-bit numbers and stored as 32-bit floats.

export const cpu = {
  name: "cpu (JavaScript)",

  /** The rows of `table` [V, D] for the given ids: [ids.length, D]. */
  embed(table, D, ids) {
    const out = new Float32Array(ids.length * D);
    ids.forEach((id, l) => out.set(table.subarray(id * D, (id + 1) * D), l * D));
    return out;
  },

  /** y[L, out] = x[L, in] . W[out, in]^T: a linear layer without bias (W as stored). */
  linear(x, L, W, outDim, inDim) {
    const y = new Float32Array(L * outDim);
    for (let o = 0; o < outDim; o++) {
      const w = o * inDim;
      for (let l = 0; l < L; l++) {
        const xo = l * inDim;
        let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
        for (; i + 3 < inDim; i += 4) {
          s0 += x[xo + i] * W[w + i];
          s1 += x[xo + i + 1] * W[w + i + 1];
          s2 += x[xo + i + 2] * W[w + i + 2];
          s3 += x[xo + i + 3] * W[w + i + 3];
        }
        for (; i < inDim; i++) s0 += x[xo + i] * W[w + i];
        y[l * outDim + o] = s0 + s1 + s2 + s3;
      }
    }
    return y;
  },

  /** RMSNorm per row: x / sqrt(mean(x^2) + eps) * weight. */
  rmsnorm(x, L, D, weight, eps) {
    const y = new Float32Array(L * D);
    for (let l = 0; l < L; l++) {
      let ss = 0;
      for (let i = 0; i < D; i++) ss += x[l * D + i] ** 2;
      const r = 1 / Math.sqrt(ss / D + eps);
      for (let i = 0; i < D; i++) y[l * D + i] = x[l * D + i] * r * weight[i];
    }
    return y;
  },

  /** RoPE, in place, Llama's layout: dimension i is rotated together with i + hd/2, by the
   *  angle position * theta^(-2i/hd). t: [L, heads, hd]; positions offset, offset+1, ... */
  rope(t, L, heads, hd, offset, theta) {
    const half = hd / 2;
    for (let l = 0; l < L; l++) {
      const pos = offset + l;
      for (let i = 0; i < half; i++) {
        const ang = pos * theta ** (-2 * i / hd), c = Math.cos(ang), s = Math.sin(ang);
        for (let h = 0; h < heads; h++) {
          const o = (l * heads + h) * hd;
          const a = t[o + i], b = t[o + i + half];
          t[o + i] = a * c - b * s;
          t[o + i + half] = b * c + a * s;
        }
      }
    }
    return t;
  },

  /** Causal attention with shared key/value heads (H query heads, KV key/value heads).
   *  q: [L, H, hd] for positions offset .. offset+L-1; keys, values: [T, KV, hd], T = offset + L.
   *  headMask: null or H numbers multiplied into each head's output (0 switches it off).
   *  Returns o [L, H, hd] and, if lastWeights, the attention weights of the last position
   *  [H, T]. */
  attention(q, L, H, KV, hd, keys, values, offset, headMask, lastWeights) {
    const T = offset + L, group = H / KV, scale = 1 / Math.sqrt(hd);
    const o = new Float32Array(L * H * hd);
    const w = new Float64Array(T);
    const last = lastWeights ? new Float32Array(H * T) : null;
    for (let l = 0; l < L; l++) {
      const n = offset + l + 1;                 // positions this one may read: itself and before
      for (let h = 0; h < H; h++) {
        const g = Math.floor(h / group), qo = (l * H + h) * hd;
        let mx = -Infinity;
        for (let t = 0; t < n; t++) {
          const ko = (t * KV + g) * hd;
          let s = 0;
          for (let i = 0; i < hd; i++) s += q[qo + i] * keys[ko + i];
          w[t] = s * scale;
          if (w[t] > mx) mx = w[t];
        }
        let z = 0;
        for (let t = 0; t < n; t++) { w[t] = Math.exp(w[t] - mx); z += w[t]; }
        const m = headMask ? headMask[h] : 1;
        const oo = (l * H + h) * hd;
        for (let t = 0; t < n; t++) {
          const p = w[t] / z, vo = (t * KV + g) * hd;
          if (last && l === L - 1) last[h * T + t] = p;
          if (m === 0) continue;
          for (let i = 0; i < hd; i++) o[oo + i] += p * values[vo + i];
        }
        if (m !== 1 && m !== 0) for (let i = 0; i < hd; i++) o[oo + i] *= m;
      }
    }
    return { o, weights: last };
  },

  /** silu(gate) * up, elementwise (SwiGLU's middle). */
  siluMul(gate, up) {
    const y = new Float32Array(gate.length);
    for (let i = 0; i < gate.length; i++) { const g = gate[i]; y[i] = (g / (1 + Math.exp(-g))) * up[i]; }
    return y;
  },

  /** a + b, elementwise, into a new array. */
  add(a, b) {
    const y = new Float32Array(a.length);
    for (let i = 0; i < a.length; i++) y[i] = a[i] + b[i];
    return y;
  },

  /** a + v for each row of a [L, D] (a vector added at every position). */
  addRow(a, L, D, v) {
    const y = new Float32Array(a.length);
    for (let l = 0; l < L; l++) for (let i = 0; i < D; i++) y[l * D + i] = a[l * D + i] + v[i];
    return y;
  },

  /** Rows l0..l1-1 of a [L, D] matrix. */
  rows(a, D, l0, l1) { return a.slice(l0 * D, l1 * D); },

  /** The numbers of a tensor, for JavaScript to look at (on a GPU backend: a copy back). */
  read(a) { return a; },
};
