// Runs Depth Anything off the main thread. Preprocessing is done here by hand (canvas resize +
// ImageNet normalization) because the generic image processor is too slow for video frame rates.
import { AutoModel, Tensor, type PreTrainedModel } from "@huggingface/transformers";
import type { FromWorker, ToWorker } from "./protocol";

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let model: PreTrainedModel | null = null;
let inputType: "float32" | "float16" = "float32";
const canvas = new OffscreenCanvas(1, 1);
const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
const post = (msg: FromWorker, transfer: Transferable[] = []) => self.postMessage(msg, { transfer });

async function load({ model: id, device, dtype }: Extract<ToWorker, { type: "load" }>) {
  const t0 = performance.now();
  await model?.dispose();
  model = null;

  const files = new Map<string, { loaded: number; total: number }>();
  model = await AutoModel.from_pretrained(id, {
    device,
    dtype: dtype as never,
    progress_callback: (p: { status: string; file?: string; loaded?: number; total?: number }) => {
      if (p.status !== "progress" || !p.file) return;
      files.set(p.file, { loaded: p.loaded ?? 0, total: p.total ?? 0 });
      const all = [...files.values()];
      post({ type: "progress", loaded: all.reduce((n, f) => n + f.loaded, 0), total: all.reduce((n, f) => n + f.total, 0) });
    },
  });
  // fp16 exports may expect half-precision input.
  const meta = (model.sessions.model as unknown as { inputMetadata?: { name: string; type?: string }[] }).inputMetadata;
  inputType = meta?.find((m) => m.name === "pixel_values")?.type === "float16" ? "float16" : "float32";

  post({ type: "status", text: "Warming up…" });
  await infer(new OffscreenCanvas(336, 252), 336);
  post({ type: "ready", ms: performance.now() - t0 });
}

async function infer(source: ImageBitmap | OffscreenCanvas, size: number) {
  const t0 = performance.now();
  const { width: srcW, height: srcH } = source;
  const scale = size / Math.max(srcW, srcH);
  const w = Math.max(14, Math.round((srcW * scale) / 14) * 14);
  const h = Math.max(14, Math.round((srcH * scale) / 14) * 14);
  canvas.width = w;
  canvas.height = h;
  ctx.drawImage(source, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);

  const plane = w * h;
  const pixels = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    pixels[i] = (data[i * 4] / 255 - MEAN[0]) / STD[0];
    pixels[plane + i] = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    pixels[2 * plane + i] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }
  let input = new Tensor("float32", pixels, [1, 3, h, w]);
  if (inputType === "float16") input = input.to("float16");

  const t1 = performance.now();
  const { predicted_depth } = await model!({ pixel_values: input });
  const t2 = performance.now();
  const raw = (await (predicted_depth as Tensor).to("float32")).data as Float32Array;
  const [outH, outW] = (predicted_depth as Tensor).dims.slice(-2);

  let min = Infinity;
  let max = -Infinity;
  for (const v of raw) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const range = max - min || 1;
  const depth = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) depth[i] = (raw[i] - min) / range;
  const timings = { pre: t1 - t0, model: t2 - t1, post: performance.now() - t2 };
  return { depth, width: outW, height: outH, timings };
}

self.onmessage = async ({ data }: MessageEvent<ToWorker>) => {
  try {
    if (data.type === "load") return await load(data);
    const t0 = performance.now();
    const out = await infer(data.bitmap, data.size);
    data.bitmap.close();
    post({ type: "depth", id: data.id, ...out, ms: performance.now() - t0 }, [out.depth.buffer]);
  } catch (err) {
    post({ type: "error", id: data.type === "frame" ? data.id : undefined, message: (err as Error).message });
  }
};
