// Hosts the Whisper pipeline so audio capture and the UI stay smooth during inference.
import {
  pipeline,
  WhisperTextStreamer,
  type AutomaticSpeechRecognitionPipeline,
} from "@huggingface/transformers";
import type { FromWorker, Segment, ToWorker } from "./protocol";

let asr: AutomaticSpeechRecognitionPipeline | null = null;
const post = (msg: FromWorker) => self.postMessage(msg);

async function load({ model, device, dtype }: Extract<ToWorker, { type: "load" }>) {
  const t0 = performance.now();
  await asr?.dispose();
  asr = null;

  // Several files download in parallel; report their combined byte progress.
  const files = new Map<string, { loaded: number; total: number }>();
  asr = (await pipeline("automatic-speech-recognition", model, {
    device,
    dtype: dtype as never,
    progress_callback: (p: { status: string; file?: string; loaded?: number; total?: number }) => {
      if (p.status !== "progress" || !p.file) return;
      files.set(p.file, { loaded: p.loaded ?? 0, total: p.total ?? 0 });
      let loaded = 0;
      let total = 0;
      for (const f of files.values()) {
        loaded += f.loaded;
        total += f.total;
      }
      post({ type: "progress", loaded, total, file: p.file });
    },
  })) as AutomaticSpeechRecognitionPipeline;

  // The first WebGPU run compiles shaders; do it now so the first real transcription is fast.
  post({ type: "status", text: "Warming up…" });
  await asr(new Float32Array(16_000), { language: "en" });
  post({ type: "ready", ms: performance.now() - t0 });
}

async function transcribe({ id, audio, language, task, longForm }: Extract<ToWorker, { type: "transcribe" }>) {
  if (!asr) throw new Error("Model not loaded");
  const t0 = performance.now();
  let text = "";
  const streamer = new WhisperTextStreamer(asr.tokenizer as ConstructorParameters<typeof WhisperTextStreamer>[0], {
    skip_prompt: true,
    callback_function: (piece: string) => {
      text += piece;
      post({ type: "partial", id, text });
    },
  });
  const out = await asr(audio, {
    language: language ?? undefined,
    task,
    ...(longForm ? { chunk_length_s: 30, stride_length_s: 5, return_timestamps: true } : {}),
    streamer,
  });
  const result = Array.isArray(out) ? out[0] : out;
  post({
    type: "result",
    id,
    text: result.text,
    segments: ((result as { chunks?: Segment[] }).chunks ?? []).map(({ text, timestamp }) => ({ text, timestamp })),
    ms: performance.now() - t0,
  });
}

self.onmessage = async ({ data }: MessageEvent<ToWorker>) => {
  try {
    if (data.type === "load") await load(data);
    else await transcribe(data);
  } catch (err) {
    post({ type: "error", id: data.type === "transcribe" ? data.id : undefined, message: (err as Error).message });
  }
};
