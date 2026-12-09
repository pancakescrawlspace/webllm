import { concat, decodeToMono16k, MicRecorder, rms, SAMPLE_RATE } from "./audio";
import { LANGUAGES, MODELS, variantFor, type Device } from "./models";
import type { FromWorker, Segment, ToWorker } from "./protocol";
import "../style.css";
import "./whisper.css";

const SAMPLES = [
  { label: "JFK, 11 s", url: "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav" },
  { label: "TED talk, 60 s", url: "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/ted_60.wav" },
];
// Live mode: commit a segment at a pause once it's this long, or unconditionally at MAX (Whisper sees 30 s max).
const MIN_COMMIT_S = 6;
const MAX_SEGMENT_S = 24;
const PAUSE_S = 0.8;
const SILENCE_RMS = 0.012;

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const gpuInfo = $("#gpu-info");
const modelSelect = $<HTMLSelectElement>("#model");
const deviceSelect = $<HTMLSelectElement>("#device");
const loadBtn = $<HTMLButtonElement>("#load");
const modelNote = $("#model-note");
const progress = $("#progress");
const progressBar = $<HTMLDivElement>("#progress-bar");
const progressText = $("#progress-text");
const languageSelect = $<HTMLSelectElement>("#language");
const taskSelect = $<HTMLSelectElement>("#task");
const recordBtn = $<HTMLButtonElement>("#record");
const level = $<HTMLDivElement>("#level");
const fileInput = $<HTMLInputElement>("#file");
const fileBtn = $<HTMLButtonElement>("#file-btn");
const samplesEl = $("#samples");
const player = $<HTMLAudioElement>("#player");
const transcript = $("#transcript");
const copyBtn = $<HTMLButtonElement>("#copy");
const stats = $("#stats");

let hasF16 = false;
let loadedKey = "";
let busy = false;
let recording = false;

// ---- worker plumbing -------------------------------------------------------------------------

let nextId = 1;
const jobs = new Map<
  number,
  { resolve: (r: { text: string; segments: Segment[]; ms: number }) => void; reject: (e: Error) => void; onPartial?: (t: string) => void }
>();
let onLoadMessage: ((msg: FromWorker) => void) | null = null;

const handleMessage = ({ data }: MessageEvent<FromWorker>) => {
  if (data.type === "partial") jobs.get(data.id)?.onPartial?.(data.text);
  else if (data.type === "result") {
    jobs.get(data.id)?.resolve(data);
    jobs.delete(data.id);
  } else if (data.type === "error" && data.id !== undefined) {
    jobs.get(data.id)?.reject(new Error(data.message));
    jobs.delete(data.id);
  } else onLoadMessage?.(data);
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

const send = (msg: ToWorker, transfer: Transferable[] = []) => worker.postMessage(msg, transfer);

function transcribe(audio: Float32Array, longForm: boolean, onPartial?: (t: string) => void) {
  const id = nextId++;
  const language = languageSelect.value || null;
  const task = taskSelect.value as "transcribe" | "translate";
  return new Promise<{ text: string; segments: Segment[]; ms: number }>((resolve, reject) => {
    jobs.set(id, { resolve, reject, onPartial });
    send({ type: "transcribe", id, audio, language, task, longForm }, [audio.buffer]);
  });
}

// ---- model loading ---------------------------------------------------------------------------

const selectedModel = () => MODELS.find((m) => m.id === modelSelect.value)!;
const selectedDevice = () => deviceSelect.value as Device;
const selectionKey = () => `${modelSelect.value}|${selectedDevice()}`;

function populateModels() {
  const prev = modelSelect.value;
  modelSelect.innerHTML = "";
  for (const m of MODELS) {
    const v = variantFor(m, selectedDevice(), hasF16);
    const opt = new Option(`${m.label} (${m.params})${v ? ` · ${v.mb} MB` : " · WebGPU + f16 only"}`, m.id);
    opt.disabled = !v;
    modelSelect.append(opt);
  }
  const keep = MODELS.find((m) => m.id === prev && variantFor(m, selectedDevice(), hasF16));
  modelSelect.value = keep ? prev : "onnx-community/whisper-base";
  updateSelection();
}

function updateSelection() {
  const m = selectedModel();
  modelNote.textContent = m.note;
  const translate = taskSelect.querySelector<HTMLOptionElement>('option[value="translate"]')!;
  translate.disabled = !m.canTranslate;
  if (!m.canTranslate) taskSelect.value = "transcribe";
  loadBtn.textContent = loadedKey === selectionKey() ? "Loaded" : loadedKey ? "Switch model" : "Load model";
  refreshControls();
}

async function loadModel() {
  const m = selectedModel();
  const device = selectedDevice();
  const v = variantFor(m, device, hasF16);
  if (!v || busy || recording) return;
  busy = true;
  loadedKey = "";
  refreshControls();
  progress.hidden = false;
  progressBar.style.width = "0%";
  progressText.textContent = `Loading ${m.label} on ${device === "webgpu" ? "WebGPU" : "WASM"}…`;
  cancelBtn.hidden = false;

  try {
    const ms = await new Promise<number>((resolve, reject) => {
      cancelLoad = () => reject(new Error("cancelled"));
      onLoadMessage = (msg) => {
        if (msg.type === "progress" && msg.total) {
          const pct = (msg.loaded / msg.total) * 100;
          progressBar.style.width = `${pct.toFixed(1)}%`;
          progressText.textContent = `Downloading ${(msg.loaded / 1e6).toFixed(0)} / ${(msg.total / 1e6).toFixed(0)} MB`;
        } else if (msg.type === "status") progressText.textContent = msg.text;
        else if (msg.type === "ready") resolve(msg.ms);
        else if (msg.type === "error") reject(new Error(msg.message));
      };
      send({ type: "load", model: m.id, device, dtype: v.dtype });
    });
    loadedKey = selectionKey();
    progressBar.style.width = "100%";
    progressText.textContent = `Ready: ${m.label} on ${device === "webgpu" ? "WebGPU" : "WASM"}, loaded in ${(ms / 1000).toFixed(1)} s`;
  } catch (err) {
    progressText.textContent = (err as Error).message === "cancelled"
      ? "Cancelled. What was fully downloaded stays in the browser's cache, so a later load continues from there."
      : `Failed to load: ${(err as Error).message}`;
  } finally {
    cancelLoad = null;
    cancelBtn.hidden = true;
    onLoadMessage = null;
    busy = false;
    updateSelection();
  }
}

// ---- live microphone transcription -------------------------------------------------------------

const recorder = new MicRecorder();
let segment: Float32Array[] = [];
let segmentLen = 0;
let committed: string[] = [];
let recordStart = 0;

// Whisper emits these on silence or noise; they're never useful in a live transcript.
const clean = (t: string) => t.replace(/\[[^\]]*\]|\([^)]*\)|\*[^*]*\*/g, "").replace(/\s+/g, " ").trim();

function hasSpeech(audio: Float32Array) {
  const frame = SAMPLE_RATE / 10;
  let voiced = 0;
  for (let i = 0; i + frame <= audio.length; i += frame) if (rms(audio, i, i + frame) > SILENCE_RMS) voiced++;
  return voiced >= 3;
}

function dropFromSegment(n: number) {
  const all = concat(segment, segmentLen);
  segment = [all.slice(n)];
  segmentLen = all.length - n;
}

function renderLive(partial: string) {
  transcript.replaceChildren(
    ...committed.map((t) => Object.assign(document.createElement("p"), { textContent: t })),
    Object.assign(document.createElement("p"), { className: "partial", textContent: partial }),
  );
  transcript.scrollTop = transcript.scrollHeight;
}

async function liveLoop() {
  let shown = "";
  while (recording || segmentLen > 0) {
    if (segmentLen < SAMPLE_RATE / 2) {
      if (!recording) break;
      await new Promise((r) => setTimeout(r, 100));
      continue;
    }
    const snapLen = segmentLen;
    const audio = concat(segment, snapLen);
    const secs = snapLen / SAMPLE_RATE;
    const pause = rms(audio, snapLen - PAUSE_S * SAMPLE_RATE) < SILENCE_RMS;
    const commit = !recording || secs >= MAX_SEGMENT_S || (secs >= MIN_COMMIT_S && pause);

    if (!hasSpeech(audio)) {
      // Nothing said yet: keep only the last second so a phrase's start isn't clipped.
      if (secs > 1.5) dropFromSegment(snapLen - SAMPLE_RATE);
      if (!recording) break;
      await new Promise((r) => setTimeout(r, 150));
      continue;
    }

    const r = await transcribe(audio, false, (p) => {
      const c = clean(p);
      if (c.length >= shown.length) renderLive((shown = c));
    }).catch((err: Error) => ({ text: "", segments: [], ms: 0, err }));
    if ("err" in r) {
      stats.textContent = `Error: ${r.err.message}`;
      break;
    }
    const text = clean(r.text);
    stats.textContent =
      `${secs.toFixed(1)} s of audio in ${(r.ms / 1000).toFixed(2)} s · ${(secs / (r.ms / 1000)).toFixed(1)}× real-time`;
    if (commit) {
      if (text) committed.push(text);
      dropFromSegment(snapLen);
      shown = "";
    } else shown = text;
    renderLive(shown);
  }
  renderLive("");
}

async function toggleRecording() {
  if (recording) {
    recording = false;
    await recorder.stop();
    level.style.transform = "scaleX(0)";
    recordBtn.textContent = "Finishing…";
    recordBtn.disabled = true;
    return;
  }
  try {
    recorder.onAudio = (chunk) => {
      segment.push(chunk);
      segmentLen += chunk.length;
      const t = Math.floor((performance.now() - recordStart) / 1000);
      recordBtn.textContent = `■ Stop ${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
    };
    recorder.onLevel = (l) => (level.style.transform = `scaleX(${Math.min(1, l * 8)})`);
    await recorder.start();
  } catch (err) {
    stats.textContent = `Microphone unavailable: ${(err as Error).message}`;
    return;
  }
  recording = true;
  recordStart = performance.now();
  segment = [];
  segmentLen = 0;
  committed = [];
  player.hidden = true;
  recordBtn.classList.add("recording");
  recordBtn.textContent = "■ Stop 0:00";
  refreshControls();
  renderLive("");
  stats.textContent = "Listening…";

  await liveLoop();
  recordBtn.classList.remove("recording");
  recordBtn.textContent = "● Record";
  refreshControls();
}

// ---- files and samples -------------------------------------------------------------------------

const fmt = (s: number | null) =>
  s === null ? "…" : `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

async function transcribeFile(data: ArrayBuffer, blob: Blob, name: string) {
  if (busy || recording || !loadedKey) return;
  busy = true;
  refreshControls();
  try {
    stats.textContent = `Decoding ${name}…`;
    const audio = await decodeToMono16k(data.slice(0));
    const secs = audio.length / SAMPLE_RATE;
    if (player.src) URL.revokeObjectURL(player.src);
    player.src = URL.createObjectURL(blob);
    player.hidden = false;

    stats.textContent = `Transcribing ${name} (${secs.toFixed(1)} s)…`;
    const partial = Object.assign(document.createElement("p"), { className: "partial" });
    transcript.replaceChildren(partial);
    const r = await transcribe(audio, true, (t) => {
      partial.textContent = t;
      transcript.scrollTop = transcript.scrollHeight;
    });

    transcript.replaceChildren(
      ...(r.segments.length ? r.segments : [{ text: r.text, timestamp: [0, secs] as [number, number] }]).map((s) => {
        const row = document.createElement("p");
        row.className = "segment";
        const time = document.createElement("button");
        time.className = "time";
        time.textContent = fmt(s.timestamp[0]);
        time.title = `${fmt(s.timestamp[0])} → ${fmt(s.timestamp[1])}`;
        time.onclick = () => {
          player.currentTime = s.timestamp[0];
          player.play();
        };
        row.append(time, document.createTextNode(s.text.trim()));
        return row;
      }),
    );
    stats.textContent =
      `${name}: ${secs.toFixed(1)} s of audio in ${(r.ms / 1000).toFixed(2)} s · ` +
      `${(secs / (r.ms / 1000)).toFixed(1)}× real-time`;
  } catch (err) {
    stats.textContent = `Couldn't transcribe ${name}: ${(err as Error).message}`;
  } finally {
    busy = false;
    refreshControls();
  }
}

async function transcribeBlob(blob: Blob, name: string) {
  await transcribeFile(await blob.arrayBuffer(), blob, name);
}

async function transcribeSample(url: string, label: string) {
  if (busy) return;
  stats.textContent = `Fetching sample…`;
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await transcribeBlob(await res.blob(), label);
  } catch (err) {
    stats.textContent = `Couldn't fetch sample: ${(err as Error).message}`;
  }
}

// ---- controls ------------------------------------------------------------------------------------

function refreshControls() {
  const ready = !!loadedKey && !busy;
  loadBtn.disabled = busy || recording || loadedKey === selectionKey();
  modelSelect.disabled = deviceSelect.disabled = busy || recording;
  languageSelect.disabled = taskSelect.disabled = recording;
  recordBtn.disabled = !ready && !recording;
  fileBtn.disabled = !ready || recording;
  samplesEl.querySelectorAll("button").forEach((b) => (b.disabled = !ready || recording));
  copyBtn.disabled = !transcript.textContent?.trim();
}

function transcriptText() {
  return [...transcript.querySelectorAll("p")]
    .map((p) => (p.classList.contains("segment") ? `[${p.firstChild!.textContent}] ${p.lastChild!.textContent}` : p.textContent!))
    .filter((t) => t.trim())
    .join("\n");
}

for (const [code, name] of LANGUAGES) languageSelect.append(new Option(name, code));
for (const s of SAMPLES) {
  const b = Object.assign(document.createElement("button"), { type: "button", className: "secondary", textContent: s.label });
  b.onclick = () => transcribeSample(s.url, s.label);
  samplesEl.append(b);
}

modelSelect.addEventListener("change", updateSelection);
deviceSelect.addEventListener("change", populateModels);
loadBtn.addEventListener("click", loadModel);
cancelBtn.addEventListener("click", () => {
  worker.terminate();
  worker = makeWorker();
  for (const job of jobs.values()) job.reject(new Error("cancelled"));
  jobs.clear();
  cancelLoad?.();
});
recordBtn.addEventListener("click", toggleRecording);
fileBtn.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const f = fileInput.files?.[0];
  if (f) transcribeBlob(f, f.name);
  fileInput.value = "";
});
copyBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(transcriptText());
  copyBtn.textContent = "Copied";
  setTimeout(() => (copyBtn.textContent = "Copy"), 1200);
});
new MutationObserver(refreshControls).observe(transcript, { childList: true, subtree: true, characterData: true });

for (const ev of ["dragenter", "dragover"]) {
  transcript.addEventListener(ev, (e) => {
    e.preventDefault();
    transcript.classList.add("drop");
  });
}
for (const ev of ["dragleave", "drop"]) transcript.addEventListener(ev, () => transcript.classList.remove("drop"));
transcript.addEventListener("drop", (e) => {
  e.preventDefault();
  const f = e.dataTransfer?.files[0];
  if (f) transcribeBlob(f, f.name);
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
    gpuInfo.textContent = "WebGPU is not available here, so this runs on the CPU (WASM). Expect it to be much slower.";
    gpuInfo.dataset.state = "error";
  }
  populateModels();
})();
