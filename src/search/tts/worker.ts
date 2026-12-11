// Reads passages aloud: OmniVoice on VocoLoco's WebGPU engine (npm @vocoloco/engine), in its
// own worker, next to the search's. Sentences are made one at a time, in the order asked for;
// "stop" ends the one being made after its current step, and every one still queued.
import { OmniVoiceEngine } from "@vocoloco/engine/omnivoice";
import { AudioDecoder } from "@vocoloco/engine/audio-decoder";
import { Qwen2Tokenizer } from "@vocoloco/engine/qwen2-tokenizer";
import { DOWNLOAD_BYTES, SMALL, WEIGHTS, small, stored, weights } from "./files";
import { Cancelled, speak, type Model } from "./generate";
import type { FromTts, ToTts } from "./protocol";

// (typed as a page's postMessage by the DOM types; in a worker the second argument is the transfer list)
const post = (msg: FromTts, transfer: Transferable[] = []) => self.postMessage(msg, { transfer });
let model: Model | null = null;
let stopEpoch = 0; // bumped by "stop": a sentence asked for before it is not made
let queue: Promise<void> = Promise.resolve(); // one GPU job at a time

async function load() {
  const t0 = performance.now();
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter?.features.has("shader-f16")) throw new Error("reading aloud needs WebGPU with 16-bit floats (shader-f16)");
  const cached = await stored();
  let loaded = 0;
  const onBytes = (n: number) => {
    loaded += n;
    post({ type: "progress", loaded, total: DOWNLOAD_BYTES, text: cached ? "Loading the voice model…" : "Downloading the voice model" });
  };
  const [cfgBuf, tokBuf, mainMan, decMan] = await Promise.all(SMALL.map((f) => small(f)));
  const json = (b: ArrayBuffer) => JSON.parse(new TextDecoder().decode(b));
  onBytes(cfgBuf.byteLength + tokBuf.byteLength + mainMan.byteLength + decMan.byteLength);
  const mainSrc = await weights(WEIGHTS.main, onBytes);
  const decSrc = await weights(WEIGHTS.decoder, onBytes);
  const lim = adapter.limits;
  const device = await adapter.requestDevice({
    requiredFeatures: (["shader-f16", "timestamp-query"] as GPUFeatureName[]).filter((f) => adapter.features.has(f)),
    requiredLimits: {
      maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize, maxBufferSize: lim.maxBufferSize,
      maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: lim.maxComputeInvocationsPerWorkgroup,
    },
  });
  device.lost.then((info) => {
    if (info.reason !== "destroyed") post({ type: "error", message: `the GPU stopped (${info.message})` });
  });
  post({ type: "progress", loaded: DOWNLOAD_BYTES, total: DOWNLOAD_BYTES, text: "Preparing the voice model on the GPU…" });
  // VocoLoco's settings: 16-bit activations, each step in 8 command buffers (one long one stalls the page)
  const engine = await OmniVoiceEngine.load(device, json(mainMan), mainSrc, { act: "f16", segments: 8 });
  const decoder = await AudioDecoder.load(device, json(decMan), decSrc);
  model = { engine, decoder, tok: new Qwen2Tokenizer(json(tokBuf)), cfg: json(cfgBuf) };
  post({ type: "ready", ms: performance.now() - t0, cached });
}

async function say(msg: Extract<ToTts, { type: "speak" }>, epoch: number) {
  const isCancelled = () => epoch !== stopEpoch;
  if (!model || isCancelled()) return post({ type: "cancelled", id: msg.id });
  const t0 = performance.now();
  try {
    const pcm = await speak(model, msg.text, msg.voice, isCancelled);
    post({ type: "audio", id: msg.id, pcm, sampleRate: model.cfg.sampling_rate, ms: performance.now() - t0 }, [pcm.buffer]);
  } catch (e) {
    if (e instanceof Cancelled) post({ type: "cancelled", id: msg.id });
    else post({ type: "error", id: msg.id, message: (e as Error).message });
  }
}

self.onmessage = ({ data }: MessageEvent<ToTts>) => {
  if (data.type === "stop") {
    stopEpoch++; // at once, not behind the queue
  } else if (data.type === "check") {
    void stored().then((s) => post({ type: "stored", stored: s }), () => post({ type: "stored", stored: false }));
  } else if (data.type === "load") {
    queue = queue.then(load).catch((e: Error) => post({ type: "error", message: e.message }));
  } else {
    const epoch = stopEpoch; // the stop count when asked, not when its turn comes
    queue = queue.then(() => say(data, epoch));
  }
};
