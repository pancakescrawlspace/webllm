// Turbo colormap (Google, Apache-2.0) as a polynomial approximation, baked into a 256-entry LUT.
function turbo(t: number): [number, number, number] {
  const r = 0.1357 + t * (4.5974 - t * (42.3277 - t * (130.5887 - t * (150.5666 - t * 58.1375))));
  const g = 0.0914 + t * (2.1856 + t * (4.8052 - t * (14.0195 - t * (4.2109 + t * 2.7747))));
  const b = 0.1067 + t * (12.5925 - t * (60.1097 - t * (109.0745 - t * (88.5066 - t * 26.8183))));
  const c = (v: number) => Math.round(255 * Math.min(1, Math.max(0, v)));
  return [c(r), c(g), c(b)];
}

const LUT = new Uint8ClampedArray(256 * 4);
for (let i = 0; i < 256; i++) {
  const [r, g, b] = turbo(i / 255);
  LUT.set([r, g, b, 255], i * 4);
}

export function paintDepth(ctx: CanvasRenderingContext2D, depth: Float32Array, width: number, height: number) {
  const img = ctx.createImageData(width, height);
  for (let i = 0; i < depth.length; i++) {
    const j = Math.min(255, Math.max(0, Math.round(depth[i] * 255))) * 4;
    img.data[i * 4] = LUT[j];
    img.data[i * 4 + 1] = LUT[j + 1];
    img.data[i * 4 + 2] = LUT[j + 2];
    img.data[i * 4 + 3] = 255;
  }
  ctx.canvas.width = width;
  ctx.canvas.height = height;
  ctx.putImageData(img, 0, 0);
}
