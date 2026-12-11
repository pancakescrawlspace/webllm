import type { CorpusInfo, Device, FromWorker, Hit, ModelInfo, ToWorker } from "./protocol";
import "../style.css";
import "./search.css";

const K = 10; // results shown
const SHORT = 420; // characters of a passage shown before "Show the whole passage"
const DATA = new URL("data/", location.href).href;
const STORE = "mommsen-search"; // localStorage: the last collection, model and backend chosen

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const gpuInfo = $("#gpu-info");
const corpusSelect = $<HTMLSelectElement>("#corpus");
const corpusInfo = $("#corpus-info");
const modelSelect = $<HTMLSelectElement>("#model");
const deviceSelect = $<HTMLSelectElement>("#device");
const modelInfo = $("#model-info");
const loadBtn = $<HTMLButtonElement>("#load");
const cancelBtn = $<HTMLButtonElement>("#cancel");
const progress = $("#progress");
const progressBar = $<HTMLDivElement>("#progress-bar");
const progressText = $("#progress-text");
const queryInput = $<HTMLInputElement>("#query");
const searchBtn = $<HTMLButtonElement>("#search");
const examplesEl = $("#examples");
const results = $("#results");
const stats = $("#stats");
const credit = $("#corpus-credit");
const credits = $("#model-credits");

let corpora: CorpusInfo[] = [];
let gpuOK = false; // WebGPU in this browser
let preferred: Device = "webgpu"; // the backend last chosen, used whenever the model allows it
let loadedKey = ""; // "collection|model|device" of what is loaded
let loading = false;
let nextId = 1;
let current = 0; // the search whose results are wanted

const corpus = () => corpora.find((c) => c.key === corpusSelect.value)!;
const selected = (): ModelInfo | undefined => corpus()?.models.find((m) => m.key === modelSelect.value);
const selectedDevice = () => deviceSelect.value as Device;
const selectionKey = () => `${corpusSelect.value}|${modelSelect.value}|${selectedDevice()}`;
const backendName = (d: Device) => (d === "webgpu" ? "WebGPU" : "WebAssembly (CPU)");
const mb = (n: number) => `${(n / 1e6).toFixed(0)} MB`;

// ---- worker ----------------------------------------------------------------------------------------

let onLoadMessage: ((msg: FromWorker) => void) | null = null;
const send = (msg: ToWorker) => worker.postMessage(msg);

const handleMessage = ({ data }: MessageEvent<FromWorker>) => {
  if (data.type === "results") return showResults(data.id, data.hits, data.embedMs, data.compareMs);
  if (data.type === "error" && data.id !== undefined) {
    if (data.id === current) stats.textContent = `Error: ${data.message}`;
    return;
  }
  onLoadMessage?.(data);
};

// One worker per loaded model: a new load, or Cancel (which aborts its downloads), ends the old
// one, so that its memory (and on WebGPU, its GPU buffers) is freed.
function makeWorker(): Worker {
  const w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  w.onmessage = handleMessage;
  return w;
}
let worker = makeWorker();
let cancelLoad: (() => void) | null = null;

async function loadModel() {
  const m = selected();
  if (loading || !m || loadedKey === selectionKey()) return;
  const c = corpus();
  const device = selectedDevice();
  const key = selectionKey();
  loading = true;
  loadedKey = "";
  worker.terminate();
  worker = makeWorker();
  refreshControls();
  progress.hidden = false;
  progressBar.style.width = "0%";
  progressText.textContent = `Loading ${m.label} on ${backendName(device)}…`;
  cancelBtn.hidden = false;
  try {
    await new Promise<void>((resolve, reject) => {
      cancelLoad = () => reject(new Error("cancelled"));
      onLoadMessage = (msg) => {
        if (msg.type === "progress") {
          // the files start one after another (the data from this site first), so their sum
          // grows; until it reaches the known total, the bar uses that
          const total = Math.max(msg.total, m.download_bytes);
          progressBar.style.width = `${((100 * msg.loaded) / total).toFixed(1)}%`;
          progressText.textContent = `Downloading: ${mb(msg.loaded)} of ${mb(total)} (${msg.file})`;
        } else if (msg.type === "status") {
          progressText.textContent = msg.text;
        } else if (msg.type === "ready") {
          loadedKey = key;
          stats.textContent = `${c.label}, ${m.label} on ${backendName(device)}: ready in ${(msg.ms / 1000).toFixed(1)} s, ${msg.passages.toLocaleString("en")} passages.`;
          resolve();
        } else if (msg.type === "error") {
          reject(new Error(msg.message));
        }
      };
      send({ type: "load", base: `${DATA}${c.key}/`, model: m.key, device, chunk: c.chunk });
    });
    progress.hidden = true;
    if (queryInput.value.trim()) runSearch();
    else queryInput.focus();
  } catch (err) {
    const message = (err as Error).message;
    progressText.textContent = message === "cancelled"
      ? "Cancelled. What was fully downloaded stays in the browser's cache, so a later load continues from there."
      : `Could not load: ${message}`;
  } finally {
    loading = false;
    cancelLoad = null;
    onLoadMessage = null;
    cancelBtn.hidden = true;
    refreshControls();
  }
}

cancelBtn.onclick = () => {
  worker.terminate();
  worker = makeWorker();
  cancelLoad?.();
};

// ---- search ----------------------------------------------------------------------------------------

function runSearch() {
  const query = queryInput.value.trim();
  if (!query) return;
  if (loadedKey !== selectionKey()) return void loadModel();
  current = nextId++;
  stats.textContent = "Searching…";
  send({ type: "search", id: current, query, k: K });
}

function showResults(id: number, hits: Hit[], embedMs: number, compareMs: number) {
  if (id !== current) return;
  const [ck, mk, device] = loadedKey.split("|");
  const c = corpora.find((x) => x.key === ck)!;
  const m = c.models.find((x) => x.key === mk)!;
  stats.textContent = `The ${K} closest passages of ${c.label} by ${m.label} on ${backendName(device as Device)}: the question embedded in ${embedMs.toFixed(0)} ms, compared with every passage in ${compareMs.toFixed(0)} ms.`;
  results.replaceChildren(...hits.map(renderHit));
}

function renderHit(h: Hit): HTMLElement {
  const art = document.createElement("article");
  art.className = "hit";
  art.dataset.id = h.id;
  const head = document.createElement("div");
  head.className = "where";
  const rank = document.createElement("span");
  rank.className = "rank";
  rank.textContent = String(h.rank);
  const label = document.createElement("span");
  label.className = "label";
  label.textContent = h.label.replace(/^Mommsen, History of Rome, /, "");
  const score = document.createElement("span");
  score.className = "score";
  score.title = "cosine similarity between the question's vector and the passage's";
  score.textContent = h.score.toFixed(3);
  head.append(rank, label, score);
  const text = document.createElement("p");
  text.className = "text";
  art.append(head, text);
  if (h.text.length <= SHORT) {
    text.textContent = h.text;
  } else {
    const cut = h.text.lastIndexOf(" ", SHORT);
    const short = h.text.slice(0, cut > 0 ? cut : SHORT) + " …";
    const more = document.createElement("button");
    more.type = "button";
    more.className = "secondary more";
    let whole = false;
    const show = () => {
      text.textContent = whole ? h.text : short;
      more.textContent = whole ? "Show less" : "Show the whole passage";
      more.setAttribute("aria-expanded", String(whole));
    };
    more.onclick = () => {
      whole = !whole;
      show();
      // collapsing a long passage read to its end can leave the result above the window
      if (!whole && art.getBoundingClientRect().top < 0) art.scrollIntoView({ block: "start" });
    };
    show();
    art.append(more);
  }
  return art;
}

// ---- controls --------------------------------------------------------------------------------------

function refreshControls() {
  const m = selected();
  const ready = loadedKey === selectionKey();
  loadBtn.hidden = ready;
  loadBtn.disabled = loading || !m;
  loadBtn.textContent = m ? `Load ${m.label} (${mb(m.download_bytes)}, once)` : "Load";
  searchBtn.textContent = ready ? "Search" : "Load and search";
  searchBtn.disabled = loading || !m;
  corpusSelect.disabled = modelSelect.disabled = deviceSelect.disabled = loading;
  if (m) {
    const s = m.scores;
    modelInfo.replaceChildren(
      `${m.about}. On the ${s.n} test questions about this collection a passage that answers came first for ${s.hit1} and was in the top 10 for ${s.hit10} (MRR ${s.mrr.toFixed(2)}). ${m.devices_note}`,
    );
  }
}

/** The backends the selected model may run on here; the preferred one if it is among them. */
function applyDevice() {
  const m = selected();
  const webgpu = gpuOK && !!m?.devices.includes("webgpu");
  deviceSelect.querySelector<HTMLOptionElement>('option[value="webgpu"]')!.disabled = !webgpu;
  deviceSelect.value = preferred === "webgpu" && webgpu ? "webgpu" : "wasm";
}

/** The selected collection's models, examples, description and credits. */
function showCorpus(model?: string) {
  const c = corpus();
  const prev = model ?? modelSelect.value;
  modelSelect.replaceChildren(...c.models.map((m) => new Option(`${m.label} · ${mb(m.download_bytes)}`, m.key)));
  if (c.models.some((m) => m.key === prev)) modelSelect.value = prev;
  corpusInfo.textContent = `${c.about}.`;
  queryInput.placeholder = c.placeholder;
  credit.innerHTML = c.credit_html; // our own text, written with the data
  examplesEl.replaceChildren(
    ...c.examples.map((q) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "secondary example";
      b.textContent = q;
      b.onclick = () => {
        queryInput.value = q;
        runSearch();
      };
      return b;
    }),
  );
  credits.replaceChildren(
    ...c.models.map((m) => {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = m.card_url;
      a.textContent = m.label;
      const lic = document.createElement("a");
      lic.href = m.licence_url;
      lic.textContent = m.licence;
      const s = m.scores;
      li.append(a, ` (${m.about}): ${s.hit1} first, ${s.hit10} in the top 10 of ${s.n}; `, lic, ".");
      return li;
    }),
  );
}

function onSelectionChange(e: Event) {
  if (e.target === corpusSelect) {
    showCorpus();
    results.replaceChildren();
  }
  if (e.target === deviceSelect) preferred = selectedDevice();
  applyDevice();
  localStorage.setItem(STORE, JSON.stringify({ corpus: corpusSelect.value, model: modelSelect.value, device: preferred }));
  refreshControls();
}

/** Whether the browser's cache holds the selected model's ONNX files (then load at once). */
async function cached(m: ModelInfo): Promise<boolean> {
  try {
    const keys = (await (await caches.open("transformers-cache")).keys()).map((r) => r.url);
    return m.onnx_files.every((f) => keys.some((u) => u.includes(`${m.repo}/resolve/${m.revision}/${f}`)));
  } catch {
    return false; // no Cache Storage (a private window)
  }
}

async function detectWebGPU(): Promise<boolean> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<{ info?: { vendor?: string; architecture?: string } } | null> } }).gpu;
  const adapter = gpu ? await gpu.requestAdapter().catch(() => null) : null;
  if (!adapter) {
    gpuInfo.dataset.state = "warn";
    gpuInfo.textContent = "No WebGPU in this browser: the model runs on the CPU (WebAssembly).";
    return false;
  }
  const what = [adapter.info?.vendor, adapter.info?.architecture].filter(Boolean).join(" ");
  gpuInfo.dataset.state = "ok";
  gpuInfo.textContent = `WebGPU available${what ? ` (${what})` : ""}.`;
  return true;
}

async function init() {
  const [index, gpu] = await Promise.all([fetch(`${DATA}index.json`).then((r) => r.json() as Promise<CorpusInfo[]>), detectWebGPU()]);
  corpora = index;
  gpuOK = gpu;
  corpusSelect.replaceChildren(...corpora.map((c) => new Option(`${c.label} · ${c.count.toLocaleString("en")} passages`, c.key)));
  const saved = JSON.parse(localStorage.getItem(STORE) ?? "{}") as { corpus?: string; model?: string; device?: Device };
  if (saved.corpus && corpora.some((c) => c.key === saved.corpus)) corpusSelect.value = saved.corpus;
  if (saved.device === "wasm" || saved.device === "webgpu") preferred = saved.device;
  showCorpus(saved.model);
  applyDevice();
  refreshControls();
  const m = selected();
  if (m && (await cached(m))) void loadModel();
}

loadBtn.onclick = () => void loadModel();
searchBtn.onclick = runSearch;
corpusSelect.onchange = modelSelect.onchange = deviceSelect.onchange = onSelectionChange;
queryInput.onkeydown = (e) => {
  if (e.key === "Enter") runSearch();
};
init().catch((err) => {
  stats.textContent = `Could not start: ${(err as Error).message}`;
});
