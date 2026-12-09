import {
  CreateWebWorkerMLCEngine,
  hasModelInCache,
  type ChatCompletionMessageParam,
  type WebWorkerMLCEngine,
} from "@mlc-ai/web-llm";
import { availableModels, type ModelChoice } from "./models";
import "../style.css";

const SYSTEM_PROMPT =
  "You are a helpful assistant running entirely inside the user's web browser via WebGPU. Keep answers concise.";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const gpuInfo = $("#gpu-info");
const modelSelect = $<HTMLSelectElement>("#model");
const modelNote = $("#model-note");
const loadBtn = $<HTMLButtonElement>("#load");
const progress = $("#progress");
const progressBar = $<HTMLDivElement>("#progress-bar");
const progressText = $("#progress-text");
const log = $("#log");
const form = $<HTMLFormElement>("#composer");
const input = $<HTMLTextAreaElement>("#input");
const sendBtn = $<HTMLButtonElement>("#send");
const stopBtn = $<HTMLButtonElement>("#stop");
const resetBtn = $<HTMLButtonElement>("#reset");
const stats = $("#stats");

let engine: WebWorkerMLCEngine | null = null;
let engineWorker: Worker | null = null;          // the worker the engine runs in (stopped by Cancel)
let cancelLoad: (() => void) | null = null;
const cancelBtn = $<HTMLButtonElement>("#cancel");
let models: ModelChoice[] = [];
let loaded: ModelChoice | null = null;
let history: ChatCompletionMessageParam[] = [];
let generating = false;

const IS_FIREFOX = /firefox/i.test(navigator.userAgent);
const BROWSER_HINT = "WebGPU in some browsers is still incomplete (Firefox outside Windows in particular); this page works in Chrome, Edge and Safari 26+.";

// Whatever was thrown, as readable text: WebLLM and WebGPU sometimes throw values that are not
// Error objects (an event, a GPUError, a string), whose `.message` is then undefined.
function errorText(err: unknown): string {
  if (err instanceof Error) return err.message || err.name;
  if (typeof err === "string") return err;
  if (err && typeof err === "object") {
    const o = err as { message?: unknown; reason?: unknown; type?: unknown };
    if (typeof o.message === "string" && o.message) return o.message;
    if (o.reason) return errorText(o.reason);
    if (typeof o.type === "string") return `${o.type} event`;
    try { return JSON.stringify(err); } catch { /* not serialisable */ }
  }
  return String(err);
}

async function detectWebGPU(): Promise<boolean | null> {
  if (!("gpu" in navigator)) return null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return null;
  const info = adapter.info;
  const name = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" · ");
  const f16 = adapter.features.has("shader-f16");
  gpuInfo.textContent = `WebGPU ✓ ${name || "adapter found"} · shader-f16 ${f16 ? "✓" : "✗ (using f32 weights)"}`
    + (IS_FIREFOX ? ` · Caution: ${BROWSER_HINT}` : "");
  gpuInfo.dataset.state = IS_FIREFOX ? "warn" : "ok";
  return f16;
}

async function populateModels(hasF16: boolean) {
  models = availableModels(hasF16);
  const cached = await Promise.all(models.map((m) => hasModelInCache(m.id).catch(() => false)));
  modelSelect.innerHTML = "";
  models.forEach((m, i) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    const vram = m.vramMB ? ` · ~${(m.vramMB / 1024).toFixed(1)} GB VRAM` : "";
    opt.textContent = `${m.label}${vram}${cached[i] ? " · cached" : ""}`;
    modelSelect.append(opt);
  });
  modelSelect.value = models.find((m) => m.label.startsWith("Qwen2.5 0.5B"))?.id ?? models[0].id;
  updateNote();
}

function updateNote() {
  const m = models.find((m) => m.id === modelSelect.value);
  modelNote.textContent = m ? `${m.note} — ${m.id}` : "";
}

async function loadModel() {
  const choice = models.find((m) => m.id === modelSelect.value);
  if (!choice || generating) return;
  setBusy(true);
  progress.hidden = false;
  const onProgress = ({ progress: p, text }: { progress: number; text: string }) => {
    progressBar.style.width = `${Math.round(p * 100)}%`;
    progressText.textContent = text;
  };
  const t0 = performance.now();
  const cancelled = new Promise<never>((_, reject) => { cancelLoad = () => reject(new Error("cancelled")); });
  cancelBtn.hidden = false;
  try {
    if (!engine) {
      const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
      engineWorker = worker;
      engine = await Promise.race([CreateWebWorkerMLCEngine(worker, choice.id, { initProgressCallback: onProgress }), cancelled]);
    } else {
      engine.setInitProgressCallback(onProgress);
      await Promise.race([engine.reload(choice.id), cancelled]);
    }
    loaded = choice;
    input.placeholder = `Message ${choice.label}… (Enter to send, Shift+Enter for a new line)`;
    resetChat();
    stats.textContent = `Loaded ${choice.label} in ${((performance.now() - t0) / 1000).toFixed(1)}s`;
    progressText.textContent = "Ready";
    await populateModels(choice.id.includes("q4f16"));
    modelSelect.value = choice.id;
    updateNote();
    input.focus();
  } catch (err) {
    loaded = null;
    if (err instanceof Error && err.message === "cancelled") {
      progressText.textContent = "Cancelled. What was fully downloaded stays in the browser's cache, so a later load continues from there.";
    } else {
      console.error("Model load failed:", err);
      progressText.textContent = `Failed to load: ${errorText(err)}. ${BROWSER_HINT}`;
    }
  } finally {
    cancelLoad = null;
    cancelBtn.hidden = true;
    setBusy(false);
  }
}

function addMessage(role: "user" | "assistant" | "system", text: string) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.textContent = text;
  log.append(el);
  log.scrollTop = log.scrollHeight;
  return el;
}

// Qwen3 may still emit an (empty) think block even with thinking disabled.
const stripThinking = (s: string) => s.replace(/<think>[\s\S]*?(<\/think>\s*|$)/, "");

async function send(text: string) {
  if (!engine || !loaded || generating) return;
  history.push({ role: "user", content: text });
  addMessage("user", text);
  const out = addMessage("assistant", "");
  out.classList.add("streaming");
  setGenerating(true);

  let reply = "";
  let tokens = 0;
  let firstTokenAt = 0;
  const start = performance.now();
  try {
    const chunks = await engine.chat.completions.create({
      messages: history,
      stream: true,
      stream_options: { include_usage: true },
      ...(loaded.thinking ? { extra_body: { enable_thinking: false } } : {}),
    });
    for await (const chunk of chunks) {
      const delta = chunk.choices[0]?.delta?.content ?? "";
      if (delta) {
        if (!firstTokenAt) firstTokenAt = performance.now();
        tokens++;
        reply += delta;
        out.textContent = stripThinking(reply);
        log.scrollTop = log.scrollHeight;
        const secs = (performance.now() - firstTokenAt) / 1000;
        if (secs > 0.2) stats.textContent = `${(tokens / secs).toFixed(1)} tok/s (live)`;
      }
      if (chunk.usage) {
        const x = chunk.usage.extra;
        stats.textContent =
          `decode ${x.decode_tokens_per_s.toFixed(1)} tok/s · prefill ${x.prefill_tokens_per_s.toFixed(0)} tok/s · ` +
          `first token ${(x.time_to_first_token_s * 1000).toFixed(0)} ms · ${chunk.usage.completion_tokens} tokens`;
      }
    }
  } catch (err) {
    out.classList.add("error");
    reply ||= `Error: ${(err as Error).message}`;
    stats.textContent = `Stopped after ${((performance.now() - start) / 1000).toFixed(1)}s`;
  } finally {
    const clean = stripThinking(reply).trim();
    out.textContent = clean || "(no output)";
    out.classList.remove("streaming");
    history.push({ role: "assistant", content: clean });
    setGenerating(false);
    input.focus();
  }
}

function resetChat() {
  history = [{ role: "system", content: SYSTEM_PROMPT }];
  log.innerHTML = "";
  if (loaded) {
    addMessage("system", `${loaded.label} is running locally on your GPU. Nothing you type leaves this tab.`);
    engine?.resetChat();
  }
}

function setBusy(busy: boolean) {
  loadBtn.disabled = busy;
  modelSelect.disabled = busy;
  sendBtn.disabled = busy || !loaded;
  input.disabled = busy || !loaded;
  resetBtn.disabled = busy || !loaded;
}

function setGenerating(on: boolean) {
  generating = on;
  setBusy(on);
  stopBtn.hidden = !on;
  sendBtn.hidden = on;
}

modelSelect.addEventListener("change", updateNote);
loadBtn.addEventListener("click", loadModel);
// Cancel a load: stopping the worker aborts its downloads; the next load starts a fresh engine.
cancelBtn.addEventListener("click", () => {
  engineWorker?.terminate();
  engineWorker = null;
  engine = null;
  cancelLoad?.();
});
stopBtn.addEventListener("click", () => engine?.interruptGenerate());
resetBtn.addEventListener("click", resetChat);
form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  send(text);
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

(async () => {
  setBusy(true);
  const f16 = await detectWebGPU().catch(() => null);
  if (f16 === null) {
    gpuInfo.textContent =
      "WebGPU is not available in this browser. Try a recent Chrome, Edge, or Safari 26+, or Firefox 141+ on Windows.";
    gpuInfo.dataset.state = "error";
    return;
  }
  await populateModels(f16);
  loadBtn.disabled = false;
  modelSelect.disabled = false;
})();
