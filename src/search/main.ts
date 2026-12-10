import type { FromWorker, Hit, ToWorker } from "./protocol";
import "../style.css";
import "./search.css";

// Questions from the test set the search was scored on; the model ranks a passage that
// answers each of these first.
const EXAMPLES = [
  "How does Mommsen judge Cicero as a statesman?",
  "By which pass, according to Mommsen, did Hannibal cross the Alps?",
  "How many men did Hannibal lose at Cannae?",
  "On what did Caesar base his reform of the calendar?",
  "How did Marius change the way Roman soldiers were recruited?",
];
const K = 10; // results shown
const SHORT = 420; // characters of a passage shown before "Show the whole passage"
const MODEL_FILE = "embeddinggemma-300m-ONNX"; // to recognise the model in the browser's cache
// What a first load downloads: the model (217 MB) and the data (24 MB). The files start one after
// another (the data from this site first), so their sum grows; the bar uses this until it is reached.
const EXPECTED_BYTES = 241e6;

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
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

let ready = false;
let loading = false;
let nextId = 1;
let current = 0; // the search whose results are wanted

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

// A worker that Cancel can stop (which aborts its downloads) and replace with a fresh one.
function makeWorker(): Worker {
  const w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  w.onmessage = handleMessage;
  return w;
}
let worker = makeWorker();
let cancelLoad: (() => void) | null = null;

const mb = (n: number) => `${(n / 1e6).toFixed(0)} MB`;

async function loadModel() {
  if (loading || ready) return;
  loading = true;
  refreshControls();
  progress.hidden = false;
  progressBar.style.width = "0%";
  progressText.textContent = "Starting…";
  cancelBtn.hidden = false;
  try {
    await new Promise<void>((resolve, reject) => {
      cancelLoad = () => reject(new Error("cancelled"));
      onLoadMessage = (msg) => {
        if (msg.type === "progress") {
          const total = Math.max(msg.total, EXPECTED_BYTES);
          progressBar.style.width = `${((100 * msg.loaded) / total).toFixed(1)}%`;
          progressText.textContent = `Downloading: ${mb(msg.loaded)} of ${mb(total)} (${msg.file})`;
        } else if (msg.type === "status") {
          progressText.textContent = msg.text;
        } else if (msg.type === "ready") {
          ready = true;
          stats.textContent = `Ready in ${(msg.ms / 1000).toFixed(1)} s: ${msg.passages.toLocaleString("en")} passages.`;
          resolve();
        } else if (msg.type === "error") {
          reject(new Error(msg.message));
        }
      };
      send({ type: "load", base: new URL("data/", location.href).href });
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
  if (!ready) return void loadModel();
  current = nextId++;
  stats.textContent = "Searching…";
  send({ type: "search", id: current, query, k: K });
}

function showResults(id: number, hits: Hit[], embedMs: number, compareMs: number) {
  if (id !== current) return;
  stats.textContent = `The ${K} closest passages: the question embedded in ${embedMs.toFixed(0)} ms, compared with every passage in ${compareMs.toFixed(0)} ms.`;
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
    text.textContent = h.text.slice(0, cut > 0 ? cut : SHORT) + " …";
    const more = document.createElement("button");
    more.type = "button";
    more.className = "secondary more";
    more.textContent = "Show the whole passage";
    more.onclick = () => {
      text.textContent = h.text;
      more.remove();
    };
    art.append(more);
  }
  return art;
}

function refreshControls() {
  loadBtn.hidden = ready;
  loadBtn.disabled = loading;
  searchBtn.textContent = ready ? "Search" : "Load and search";
  searchBtn.disabled = loading;
}

loadBtn.onclick = () => void loadModel();
searchBtn.onclick = runSearch;
queryInput.onkeydown = (e) => {
  if (e.key === "Enter") runSearch();
};
examplesEl.replaceChildren(
  ...EXAMPLES.map((q) => {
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
refreshControls();

// A model kept in the browser's cache by an earlier visit loads at once.
(async () => {
  try {
    const cache = await caches.open("transformers-cache");
    if ((await cache.keys()).some((r) => r.url.includes(MODEL_FILE) && r.url.endsWith(".onnx_data"))) void loadModel();
  } catch {
    // no Cache Storage (a private window): wait for the button
  }
})();
