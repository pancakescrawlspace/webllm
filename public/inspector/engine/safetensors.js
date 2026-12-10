// Demo 27: reading a .safetensors file: 8 bytes giving the length of a JSON header (each
// tensor's name, number type, shape and byte range), the header, then the raw numbers.

export function parseHeader(buf) {
  const n = Number(new DataView(buf, 0, 8).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  return { header, start: 8 + n };
}

/** The tensors listed in a header: name, dtype, shape, bytes, in file order. */
export function tensorList(header) {
  return Object.entries(header).filter(([k]) => k !== "__metadata__")
    .map(([name, t]) => ({ name, dtype: t.dtype, shape: t.shape, bytes: t.data_offsets[1] - t.data_offsets[0], offset: t.data_offsets[0] }))
    .sort((a, b) => a.offset - b.offset);
}

/** IEEE half precision to a float. */
export function f16ToF32(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

/** One tensor's numbers as 32-bit floats. bf16 is the top half of a float32, so its conversion
 *  is exact: the 16 bits are shifted into place. */
export function tensorF32(buf, start, info) {
  const [a, b] = info.data_offsets;
  const bytes = new Uint8Array(buf, start + a, b - a);
  const n = info.shape.reduce((x, y) => x * y, 1);
  const out = new Float32Array(n);
  if (info.dtype === "F32") {
    out.set(new Float32Array(bytes.slice().buffer));
  } else if (info.dtype === "BF16" || info.dtype === "F16") {
    const u16 = (start + a) % 2 === 0 ? new Uint16Array(buf, start + a, n) : new Uint16Array(bytes.slice().buffer);
    if (info.dtype === "BF16") {
      const u32 = new Uint32Array(out.buffer);
      for (let i = 0; i < n; i++) u32[i] = u16[i] << 16;
    } else {
      for (let i = 0; i < n; i++) out[i] = f16ToF32(u16[i]);
    }
  } else {
    throw new Error(`number type ${info.dtype} is not supported`);
  }
  return out;
}
