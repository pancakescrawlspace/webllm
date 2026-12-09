import { paintDepth } from "./colormap";
import type { Device, FromWorker, ToWorker } from "./protocol";
import { ReliefView } from "./relief";
import "../style.css";
import "./depth.css";

const MODELS = [
  {
    id: "onnx-community/depth-anything-v2-small",
    label: "Depth Anything V2 Small (25M)",
    mb: { fp16: 50, fp32: 99, q8: 27 },
  },
  {
    id: "onnx-community/depth-anything-v2-base",
    label: "Depth Anything V2 Base (98M)",
    mb: { fp16: 195, fp32: 389, q8: 102 },
  },
];
const SAMPLE_BASE = "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/";
const SAMPLES = [
  { label: "Street", file: "city-streets.jpg" },
  { label: "Cats", file: "cats.jpg" },
  { label: "Corgi", file: "corgi.jpg" },
];
const MAX_FRAME = 720; // longest side of the frame kept for display and 3D texture

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const gpuInfo = $("#gpu-info");
const modelSelect = $<HTMLSelectElement>("#model");
const deviceSelect = $<HTMLSelectElement>("#device");
const loadBtn = $<HTMLButtonElement>("#load");
const progress = $("#progress");
const progressBar = $<HTMLDivElement>("#progress-bar");
const progressText = $("#progress-text");
const cameraBtn = $<HTMLButtonElement>("#camera");
const fileBtn = $<HTMLButtonElement>("#file-btn");
const fileInput = $<HTMLInputElement>("#file");
const samplesEl = $("#samples");
const resolutionSelect = $<HTMLSelectElement>("#resolution");
const smoothInput = $<HTMLInputElement>("#smooth");
const strengthInput = $<HTMLInputElement>("#strength");
const swayInput = $<HTMLInputElement>("#sway");
const viewButtons = document.querySelectorAll<HTMLButtonElement>("[data-view]");
const stage = $("#stage");
const frameCanvas = $<HTMLCanvasElement>("#frame");
const depthCanvas = $<HTMLCanvasElement>("#depth");
const reliefCanvas = $<HTMLCanvasElement>("#relief");
const stats = $("#stats");

const frameCtx = frameCanvas.getContext("2d")!;
const depthCtx = depthCanvas.getContext("2d")!;
const capture = document.createElement("canvas");
const captureCtx = capture.getContext("2d")!;
const video = document.createElement("video");
video.muted = true;
video.playsInline = true;

const relief = new ReliefView(reliefCanvas, frameCanvas);
let view: "split" | "3d" = "split";

let hasF16 = false;
let loadedKey = "";
let loading = false;
let source: "camera" | "image" | null = null;
let stream: MediaStream | null = null;
let inFlight = false;
let rerun = false; // a setting changed while a still image was being processed
let nextId = 1;
let prevDepth: Float32Array | null = null;
const frameTimes: number[] = [];

// ---- worker ----------------------------------------------------------------------------------------

let onLoadMessage: ((msg: FromWorker) => void) | null = null;
const send = (msg: ToWorker, transfer: Transferable[] = []) => worker.postMessage(msg, transfer);

const handleMessage = ({ data }: MessageEvent<FromWorker>) => {
  if (data.type === "depth") return showDepth(data);
  if (data.type === "error" && data.id !== undefined) {
    inFlight = false;
    stats.textContent = `Error: ${data.message}`;
    return;
  }
  onLoadMessage?.(data);
};

// A worker that Cancel can stop (which aborts its downloads) and replace with a fresh one.
function makeWorker(): Worker {
  const w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  w.onmessage = handleMessage;
  return w;
}
let worker = makeWorker();
let cancelLoad: (() => void) | null = null;
const cancelBtn = $<HTMLButtonElement>("#cancel");

const selectedModel = () => MODELS.find((m) => m.id === modelSelect.value)!;
const selectedDevice = () => deviceSelect.value as Device;
const selectionKey = () => `${modelSelect.value}|${selectedDevice()}`;
const dtypeFor = (device: Device) => (device === "wasm" ? "q8" : hasF16 ? "fp16" : "fp32");

function populateModels() {
  const prev = modelSelect.value || MODELS[0].id;
  const dtype = dtypeFor(selectedDevice());
  modelSelect.replaceChildren(...MODELS.map((m) => new Option(`${m.label} · ${m.mb[dtype]} MB (${dtype})`, m.id)));
  modelSelect.value = prev;
  refreshControls();
}

async function loadModel() {
  if (loading) return;
  const m = selectedModel();
  const device = selectedDevice();
  loading = true;
  loadedKey = "";
  refreshControls();
  progress.hidden = false;
  progressBar.style.width = "0%";
  progressText.textContent = `Loading ${m.label} on ${device === "webgpu" ? "WebGPU" : "WASM"}…`;
  cancelBtn.hidden = false;
  // Wait for any frame still being processed by the previous model.
  while (inFlight) await new Promise((r) => setTimeout(r, 20));
  try {
    const ms = await new Promise<number>((resolve, reject) => {
      cancelLoad = () => reject(new Error("cancelled"));
      onLoadMessage = (msg) => {
        if (msg.type === "progress" && msg.total) {
          progressBar.style.width = `${((msg.loaded / msg.total) * 100).toFixed(1)}%`;
          progressText.textContent = `Downloading ${(msg.loaded / 1e6).toFixed(0)} / ${(msg.total / 1e6).toFixed(0)} MB`;
        } else if (msg.type === "status") progressText.textContent = msg.text;
        else if (msg.type === "ready") resolve(msg.ms);
        else if (msg.type === "error") reject(new Error(msg.message));
      };
      send({ type: "load", model: m.id, device, dtype: dtypeFor(device) });
    });
    loadedKey = selectionKey();
    progressBar.style.width = "100%";
    progressText.textContent = `Ready: ${m.label} on ${device === "webgpu" ? "WebGPU" : "WASM"}, loaded in ${(ms / 1000).toFixed(1)} s`;
    frameTimes.length = 0;
    prevDepth = null;
    if (source === "image") processFrame();
    else if (!source) loadSample(SAMPLES[0]);
  } catch (err) {
    progressText.textContent = (err as Error).message === "cancelled"
      ? "Cancelled. What was fully downloaded stays in the browser's cache, so a later load continues from there."
      : `Failed to load: ${(err as Error).message}`;
  } finally {
    cancelLoad = null;
    cancelBtn.hidden = true;
    onLoadMessage = null;
    loading = false;
    refreshControls();
  }
}

// ---- frames ------------------------------------------------------------------------------------------

// Sends whatever is in `capture` to the worker. `capture` isn't touched again until the result is back,
// so the displayed frame always matches its depth map.
async function processFrame() {
  if (inFlight || !loadedKey || loading) {
    if (source === "image") rerun = true;
    return;
  }
  inFlight = true;
  const bitmap = await createImageBitmap(capture);
  send({ type: "frame", id: nextId++, bitmap, size: Number(resolutionSelect.value) }, [bitmap]);
}

function showDepth({ depth, width, height, ms, timings }: Extract<FromWorker, { type: "depth" }>) {
  inFlight = false;
  if (smoothInput.checked && source === "camera" && prevDepth?.length === depth.length) {
    for (let i = 0; i < depth.length; i++) depth[i] = prevDepth[i] * 0.5 + depth[i] * 0.5;
  }
  prevDepth = depth;

  frameCanvas.width = capture.width;
  frameCanvas.height = capture.height;
  frameCtx.drawImage(capture, 0, 0);
  paintDepth(depthCtx, depth, width, height);
  relief.update(depth, width, height);

  const now = performance.now();
  frameTimes.push(now);
  while (frameTimes.length && now - frameTimes[0] > 1000) frameTimes.shift();
  const backend = loadedKey.endsWith("webgpu") ? "WebGPU" : "WASM";
  stats.textContent =
    (source === "camera" ? `${frameTimes.length} fps · ` : "") +
    `${ms.toFixed(0)} ms per frame (prep ${timings.pre.toFixed(0)} · model ${timings.model.toFixed(0)} · ` +
    `post ${timings.post.toFixed(0)}) · ${width}×${height} model input · ${backend}`;

  if (rerun) {
    rerun = false;
    processFrame();
  }
}

function fitCapture(w: number, h: number) {
  const scale = Math.min(1, MAX_FRAME / Math.max(w, h));
  capture.width = Math.round(w * scale);
  capture.height = Math.round(h * scale);
}

function cameraLoop() {
  if (source !== "camera") return;
  if (!inFlight && loadedKey && !loading && video.readyState >= 2) {
    fitCapture(video.videoWidth, video.videoHeight);
    // Mirror, so moving left moves left on screen.
    captureCtx.setTransform(-1, 0, 0, 1, capture.width, 0);
    captureCtx.drawImage(video, 0, 0, capture.width, capture.height);
    captureCtx.setTransform(1, 0, 0, 1, 0, 0);
    processFrame();
  }
  requestAnimationFrame(cameraLoop);
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } } });
  } catch (err) {
    stats.textContent = `Camera unavailable: ${(err as Error).message}`;
    return;
  }
  video.srcObject = stream;
  await video.play();
  source = "camera";
  prevDepth = null;
  frameTimes.length = 0;
  refreshControls();
  cameraLoop();
}

function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  source = null;
  refreshControls();
}

async function showImage(blob: Blob) {
  if (source === "camera") stopCamera();
  const img = await createImageBitmap(blob);
  fitCapture(img.width, img.height);
  captureCtx.drawImage(img, 0, 0, capture.width, capture.height);
  img.close();
  source = "image";
  prevDepth = null;
  refreshControls();
  processFrame();
}

async function loadSample(s: (typeof SAMPLES)[number]) {
  stats.textContent = `Fetching ${s.label.toLowerCase()} sample…`;
  try {
    const res = await fetch(SAMPLE_BASE + s.file);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await showImage(await res.blob());
  } catch (err) {
    stats.textContent = `Couldn't load sample: ${(err as Error).message}`;
  }
}

// ---- controls -----------------------------------------------------------------------------------------

function setView(v: typeof view) {
  view = v;
  stage.dataset.view = v;
  viewButtons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === v)));
  if (v === "3d") relief.start();
  else relief.stop();
}

function refreshControls() {
  const ready = !!loadedKey && !loading;
  loadBtn.disabled = loading || loadedKey === selectionKey();
  loadBtn.textContent = loadedKey === selectionKey() ? "Loaded" : loadedKey ? "Switch model" : "Load model";
  modelSelect.disabled = deviceSelect.disabled = loading;
  cameraBtn.disabled = !ready && source !== "camera";
  cameraBtn.textContent = source === "camera" ? "■ Stop camera" : "● Start camera";
  cameraBtn.classList.toggle("recording", source === "camera");
  fileBtn.disabled = !ready;
  samplesEl.querySelectorAll("button").forEach((b) => (b.disabled = !ready));
}

for (const s of SAMPLES) {
  const b = Object.assign(document.createElement("button"), { type: "button", className: "secondary", textContent: s.label });
  b.onclick = () => loadSample(s);
  samplesEl.append(b);
}

deviceSelect.addEventListener("change", populateModels);
modelSelect.addEventListener("change", refreshControls);
loadBtn.addEventListener("click", loadModel);
cancelBtn.addEventListener("click", () => {
  worker.terminate();
  worker = makeWorker();
  inFlight = false;
  cancelLoad?.();
});
cameraBtn.addEventListener("click", () => (source === "camera" ? stopCamera() : startCamera()));
fileBtn.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const f = fileInput.files?.[0];
  if (f) showImage(f).catch((err) => (stats.textContent = `Couldn't open ${f.name}: ${err.message}`));
  fileInput.value = "";
});
resolutionSelect.addEventListener("change", () => {
  prevDepth = null;
  if (source === "image") processFrame();
});
strengthInput.addEventListener("input", () => {
  relief.strength = Number(strengthInput.value);
  if (prevDepth) relief.update(prevDepth, depthCanvas.width, depthCanvas.height);
});
swayInput.addEventListener("change", () => (relief.sway = swayInput.checked));
viewButtons.forEach((b) => b.addEventListener("click", () => setView(b.dataset.view as typeof view)));

stage.addEventListener("dragover", (e) => e.preventDefault());
stage.addEventListener("drop", (e) => {
  e.preventDefault();
  const f = e.dataTransfer?.files[0];
  if (f && loadedKey) showImage(f).catch((err) => (stats.textContent = `Couldn't open ${f.name}: ${err.message}`));
});

(async () => {
  const adapter = "gpu" in navigator ? await navigator.gpu.requestAdapter().catch(() => null) : null;
  if (adapter) {
    hasF16 = adapter.features.has("shader-f16");
    const name = [adapter.info?.vendor, adapter.info?.architecture].filter(Boolean).join(" · ");
    gpuInfo.textContent = `WebGPU ✓ ${name || "adapter found"} · shader-f16 ${hasF16 ? "✓" : "✗"}`;
    gpuInfo.dataset.state = "ok";
  } else {
    deviceSelect.value = "wasm";
    deviceSelect.querySelector<HTMLOptionElement>('option[value="webgpu"]')!.disabled = true;
    gpuInfo.textContent = "WebGPU is not available here, so this runs on the CPU (WASM). Expect a few frames per second at most.";
    gpuInfo.dataset.state = "error";
  }
  relief.strength = Number(strengthInput.value);
  setView("split");
  populateModels();
})();
