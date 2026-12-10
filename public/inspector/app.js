"use strict";
// Demo 27: demo 25's LLM inspector page, in the browser. The requests demo 25 sends to its
// server (/api/...) go to a Web Worker instead (engine/worker.js), which runs the model in this
// page and answers in the same form; the rest of the page is demo 25's, with a few changes for a
// Llama model in 32-bit floats (no LoRA adapter, no thinking, no 4-bit weights).

const $ = (s) => document.querySelector(s);
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) e.append(k instanceof Node ? k : String(k));
  return e;
}
// ---------- the engine, in a Web Worker ----------
let WORKER = null, NEXT_ID = 1;
const PENDING = new Map();          // request id -> {resolve, reject, onEvent}
function startWorker() {
  WORKER = new Worker(new URL("engine/worker.js", document.baseURI), { type: "module" });
  WORKER.onmessage = ({ data: m }) => {
    if (m.type === "progress" || m.type === "ready" || m.type === "failed") return onLoadMessage(m);
    const r = PENDING.get(m.id); if (!r) return;
    if (m.type === "event") r.onEvent?.(m.kind, m.data);
    else { PENDING.delete(m.id); m.type === "result" ? r.resolve(m.data) : r.reject(new Error(m.message)); }
  };
  WORKER.onerror = (e) => onLoadMessage({ type: "failed", message: e.message || "the worker could not start (an old browser?)" });
}
function request(method, path, body, onEvent) {
  const id = NEXT_ID++;
  return { id, done: new Promise((resolve, reject) => { PENDING.set(id, { resolve, reject, onEvent }); WORKER.postMessage({ type: "req", id, method, path, body }); }) };
}
const get = (p) => request("GET", p).done;
const post = (p, body) => request("POST", p, body).done;

// ---------- numbers and bytes ----------
function half(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}
function bytesOf(b64) { const bin = atob(b64); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; }
function f16(b64) { const u = bytesOf(b64); const out = new Float32Array(u.length / 2); for (let i = 0; i < out.length; i++) out[i] = half(u[2 * i] | (u[2 * i + 1] << 8)); return out; }
const fmt = (x, d = 2) => (x == null || isNaN(x)) ? "–" : Number(x).toFixed(d);
const fmtInt = (x) => Number(x).toLocaleString("en-US");
function fmtBytes(n) { const u = ["B", "KB", "MB", "GB"]; let i = 0; while (n >= 1024 && i < 3) { n /= 1024; i++; } return `${n.toFixed(i ? 1 : 0)} ${u[i]}`; }
const pct = (p) => p >= 0.0995 ? `${(100 * p).toFixed(1)}%` : p >= 0.000995 ? `${(100 * p).toFixed(2)}%` : `${(100 * p).toExponential(1)}%`;
const vis = (s) => (s ?? "").replace(/ /g, "·").replace(/\n/g, "⏎").replace(/\t/g, "⇥");
const tok = (t) => el("span", { class: "tok", title: `id ${t.id}  piece ${t.piece}  bytes ${t.bytes}` }, vis(t.special ? t.piece : t.text));
function seqRGB(v) { v = Math.max(0, Math.min(1, v || 0)); return [255 - v * 244, 255 - v * 194, 255 - v * 145].map(Math.round); }
function divRGB(v) {
  v = Math.max(-1, Math.min(1, v || 0));
  return (v >= 0 ? [255, 255 - v * 190, 255 - v * 243] : [255 + v * 226, 255 + v * 177, 255]).map(Math.round);
}
const seqColor = (v) => `rgb(${seqRGB(v).join(",")})`, divColor = (v) => `rgb(${divRGB(v).join(",")})`;
function probColor(p) { return `hsl(${Math.round(120 * Math.min(1, p))},70%,86%)`; }
const bar = (v, max, cls = "", w = 90) => el("span", { class: `bar ${cls}`, style: `width:${Math.max(1, Math.round(w * Math.min(1, Math.abs(v) / (max || 1))))}px` });
function sbar(v, max) {
  const w = Math.min(50, 50 * Math.abs(v) / (max || 1));
  return el("span", { class: "sbar", title: fmt(v, 3) },
    el("span", { style: `left:${v >= 0 ? 50 : 50 - w}%;width:${w}%;background:${v >= 0 ? "var(--pos)" : "var(--neg)"}` }));
}

// ---------- state ----------
const BASE_DEFAULTS = {
  system: "", temperature: 0.7, top_k: 20, top_p: 0.8, min_p: 0, repeat_penalty: 1.0, seed: 0, max_tokens: 300,
  activity: true, lora: false, steer_layer: 8, steer_strength: 0,   // block 8, strength ±3: readable text either way (SmolLM2-135M)
  steer_positive: "I love this. It is wonderful, delightful and makes me happy.",
  steer_negative: "I hate this. It is awful, miserable and makes me sad.",
  ablate: "", skip: "", bias: "",
};
let OV = null;
const S = {
  turns: [],                  // {role, content, gen?}
  settings: null,             // per model, set once the model is known
  sel: null,                  // {gen, p}
  actGen: null,               // the answer whose activity the Network tab shows
  busy: false, abort: null,
};

// the defaults for the loaded model: the sampling its makers recommend (generation_config.json),
// and room for the thinking of a thinking model
function defaults() {
  const d = { ...BASE_DEFAULTS }, g = OV.generation_config || {};
  for (const k of ["temperature", "top_k", "top_p", "min_p"]) if (g[k] != null) d[k] = g[k];
  if (g.repetition_penalty != null) d.repeat_penalty = g.repetition_penalty;
  if (OV.think?.prompt_opens) d.max_tokens = 4096;
  d.steer_layer = Math.min(d.steer_layer, OV.dims.blocks - 1);
  return d;
}
const settingsKey = () => `llm-inspector:${OV.id}`;
function loadSettings() { try { return { ...defaults(), ...JSON.parse(localStorage.getItem(settingsKey()) || "{}") }; } catch { return defaults(); } }
function saveSettings() { localStorage.setItem(settingsKey(), JSON.stringify(S.settings)); }

// ---------- tabs ----------
for (const b of document.querySelectorAll("#tabs button")) {
  b.onclick = () => showTab(b.dataset.tab);
}
function showTab(name) {
  for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("on", b.dataset.tab === name);
  for (const t of document.querySelectorAll(".tab")) t.classList.toggle("on", t.id === `tab-${name}`);
  if (name === "network") drawActivity();
}

// ---------- start: load the model in the worker ----------
const LOAD = { files: {}, t0: 0 };
function onLoadMessage(m) {
  if (m.type === "progress") {
    LOAD.files[m.file] = m;
    const big = LOAD.files["model.safetensors"];
    if (m.file === "model.safetensors" || !big) {
      const f = big || m, done = f.total ? f.loaded / f.total : 0;
      $("#load-bar > div").style.width = `${(100 * done).toFixed(1)}%`;
      const secs = (performance.now() - LOAD.t0) / 1000, rate = f.loaded / Math.max(secs, 0.1);
      $("#load-status").textContent = f.cached ? `${f.file}: from the browser's cache` :
        `${f.file}: ${fmtBytes(f.loaded)} of ${f.total ? fmtBytes(f.total) : "?"}` + (f.total && rate > 0 ? `, about ${Math.ceil((f.total - f.loaded) / rate)} s left` : "");
    } else $("#load-status").textContent = m.file;
  } else if (m.type === "ready") {
    $("#load-cancel").hidden = true;
    $("#load-status").textContent = `ready in ${fmt(m.seconds, 1)} s`;
    start();
  } else if (m.type === "failed") {
    $("#load-cancel").hidden = true; $("#load").disabled = false; $("#load").hidden = false;
    $("#load-status").textContent = `could not load the model: ${m.message}`;
  }
}
function loadModel() {
  if (!WORKER) startWorker();
  LOAD.t0 = performance.now(); LOAD.files = {};
  $("#load").hidden = true; $("#load-cancel").hidden = false; $("#load-bar").hidden = false;
  $("#load-status").textContent = "starting…";
  WORKER.postMessage({ type: "load" });
}
$("#load").onclick = loadModel;
// cancel a download: end the worker (which aborts its downloads); what was fully downloaded and
// kept in the cache stays there
$("#load-cancel").onclick = () => {
  WORKER?.terminate(); WORKER = null;
  $("#load-cancel").hidden = true; $("#load").hidden = false; $("#load-bar").hidden = true;
  $("#load-status").textContent = "cancelled";
};
// a model kept by an earlier visit loads at once
(async () => {
  try {
    const c = await caches.open("llm-inspector-models-v1");
    if ((await c.keys()).some((r) => r.url.endsWith("/model.safetensors"))) loadModel();
  } catch { /* no Cache Storage: wait for the button */ }
})();

async function start() {
  try { OV = await get("/api/overview"); } catch (e) { $("#model-line").textContent = `error: ${e.message}`; return; }
  document.body.classList.remove("not-loaded");
  buildModelSelect();
  S.settings = loadSettings();
  const d = OV.dims;
  $("#model-line").textContent = `${OV.model} · architecture ${OV.architecture} · ${d.blocks} blocks · width ${d.width} · ` +
    `${d.heads} query heads, ${d.kv_heads} key/value heads · ${(OV.total_weights / 1e9).toFixed(2)} billion weights` +
    (OV.moe ? ` · ${d.experts} experts, ${d.experts_per_token} per token` : "");
  S.settings.steer_layer = Math.min(S.settings.steer_layer, d.blocks - 1);
  if (OV.think?.prompt_opens) $("#model-line").textContent += " · thinks before answering";
  buildSettings(); renderConversation(); buildWeights(); buildTokenizer(); buildArch();
  $("#activity-hint").textContent = activityHint();
}

// ---------- the model ----------
async function buildModelSelect() {
  const sel = $("#model-select");
  let L; try { L = (await get("/api/models")).models; } catch { return; }
  sel.title = "the model this page runs: " + L.map((m) => `${m.repo}, ${m.size_gb} GB`).join("; ");
  sel.replaceChildren(...L.map((m) => el("option", { value: m.id, selected: m.loaded, disabled: !m.here, title: m.use },
    `${m.id}${m.here ? "" : " (not here)"}`)));
  sel.onchange = async () => {
    if (S.busy) S.abort?.abort();
    $("#model-line").textContent = `loading ${sel.value}…`; sel.disabled = true;
    try { await post("/api/model", { id: sel.value }); location.reload(); }
    catch (e) { $("#model-line").textContent = `error: ${e.message}`; sel.disabled = false; }
  };
}

// ---------- settings ----------
function buildSettings() {
  const s = S.settings, box = $("#settings");
  const num = (k, step, min, max, label, help) => [el("label", { title: help }, label),
    el("input", { type: "number", step, min, max, value: s[k], oninput: (e) => { s[k] = Number(e.target.value); saveSettings(); } })];
  const chk = (k, label, help, disabled) => [el("label", { title: help }, label),
    el("input", { type: "checkbox", checked: s[k] && !disabled, disabled, onchange: (e) => { s[k] = e.target.checked; saveSettings(); } })];
  const txt = (k, label, help, rows = 1) => [el("label", { title: help }, label),
    rows > 1 ? el("textarea", { rows, oninput: (e) => { s[k] = e.target.value; saveSettings(); } }, s[k])
      : el("input", { type: "text", value: s[k], oninput: (e) => { s[k] = e.target.value; saveSettings(); } })];
  box.replaceChildren(
    el("h3", {}, "The conversation"),
    el("div", { class: "grid" }, ...txt("system", "System message", "Sent as the first message, role 'system'", 2)),
    el("h3", {}, "Sampling (how the next token is chosen from the scores)"),
    el("div", { class: "grid" },
      ...num("temperature", 0.05, 0, 5, "Temperature", "0 = always the highest score; higher = flatter distribution"),
      ...num("top_k", 1, 0, 200000, "Top-k", "keep only the k most likely tokens (0 = off)"),
      ...num("top_p", 0.05, 0, 1, "Top-p", "keep the most likely tokens until their probabilities add up to p (1 = off)"),
      ...num("min_p", 0.01, 0, 1, "Min-p", "drop tokens less likely than min-p times the most likely one (0 = off)"),
      ...num("repeat_penalty", 0.05, 0.5, 3, "Repeat penalty", "scores of tokens among the last 64 are divided by this (1 = off)"),
      ...num("seed", 1, 0, 2147483647, "Seed", "the random numbers for the draws; same seed + same settings = same answer"),
      ...num("max_tokens", 10, 1, 16384, "Max tokens", "stop after this many tokens (a thinking model needs thousands: its thinking counts)")),
    el("h3", {}, "Recording"),
    el("div", { class: "grid" }, ...chk("activity", "Record activity", "per token and block: head outputs, feed-forward groups, sizes (Network tab); costs some speed")),
    el("h3", {}, "Interventions (change the computation, not the weight file)"),
    el("div", { class: "grid" },
      ...txt("ablate", "Switch off heads", "attention heads whose output is set to zero, as block.head, e.g. 10.3, 20.17"),
      ...txt("skip", "Skip blocks", "blocks left out entirely, e.g. 5, 6"),
      ...txt("bias", "Logit bias", "one per line: word = number (or word number), added to the score of the word's first token (with and without a leading space), e.g. Paris = -10", 2)),
    el("div", {}, el("b", { class: "small" }, "Steering vector"),
      el("p", { class: "hint" }, "The mean of x after the chosen block over the first text, minus the same over the second, times the strength, is added to x after that block for every token (as llama.cpp's control vectors). Strength 0 = off; about 1 to 3 (either sign) changes the mood of an answer, 8 breaks the model (the vector then outweighs x).")),
    el("div", { class: "grid" },
      ...num("steer_layer", 1, 0, OV.dims.blocks - 1, "After block", ""),
      ...num("steer_strength", 0.5, -20, 20, "Strength", "0 = off; negative pushes the other way. At block 8, about ±3 changes the mood and keeps the text readable; much more breaks it"),
      ...txt("steer_positive", "Towards", "", 2), ...txt("steer_negative", "Away from", "", 2)),
    el("div", { class: "row" }, el("button", { class: "quiet", onclick: showSteer }, "Compute the vector"), el("span", { id: "steer-info", class: "small muted" })),
    el("div", { class: "row" }, el("button", { class: "quiet", onclick: () => { S.settings = defaults(); saveSettings(); buildSettings(); } }, "Back to the defaults"),
      el("span", { class: "small muted" }, OV.generation_config && Object.keys(OV.generation_config).length ? `temperature and top-p default to the model card's example (${OV.generation_config.temperature}, ${OV.generation_config.top_p}): the model's generation_config.json recommends none` : "")),
  );
}
async function showSteer() {
  const s = S.settings, out = $("#steer-info");
  out.textContent = "computing…";
  try {
    const r = await post("/api/steer", { layer: s.steer_layer, positive: s.steer_positive, negative: s.steer_negative });
    out.replaceChildren(`size ${fmt(r.norm, 1)}, against a typical size of x of ${fmt(r.resid_norm, 1)} after block ${r.layer}. ` +
      "Read as scores, it favours ", ...r.reads_as.slice(0, 6).map(tok), " and disfavours ", ...r.reads_against.slice(0, 6).map(tok));
  } catch (e) { out.textContent = e.message; }
}
async function resolvedSettings() {
  const s = S.settings, out = {
    temperature: s.temperature, top_k: s.top_k, top_p: s.top_p, min_p: s.min_p, repeat_penalty: s.repeat_penalty,
    seed: s.seed, max_tokens: s.max_tokens, activity: s.activity, lora: s.lora,
    ablate_heads: (s.ablate.match(/\d+\s*\.\s*\d+/g) || []).map((x) => x.split(".").map(Number)),
    skip_blocks: (s.skip.match(/\d+/g) || []).map(Number), logit_bias: {}, bias_note: [],
  };
  if (s.steer_strength) out.steer = { layer: s.steer_layer, strength: s.steer_strength, positive: s.steer_positive, negative: s.steer_negative };
  for (const line of s.bias.split("\n")) {
    if (!line.trim()) continue;
    const m = line.match(/^\s*(.+?)\s*(?:=\s*|\s+)([-+]?\d*\.?\d+)\s*$/);     // "word = -10" or "word -10"
    if (!m) { out.bias_note.push(`not understood: ${JSON.stringify(line)}`); continue; }
    for (const v of [m[1], " " + m[1]]) {
      const t = (await post("/api/tokenize", { text: v })).tokens[0];
      out.logit_bias[t.id] = Number(m[2]); out.bias_note.push(`${vis(t.text)} (${t.id}) ${m[2]}`);
    }
  }
  return out;
}

// ---------- conversation ----------
function messages() {
  const m = [];
  if (S.settings.system.trim()) m.push({ role: "system", content: S.settings.system });
  for (const t of S.turns) if (!t.replaced) m.push({ role: t.role, content: t.content });
  return m;
}
function renderConversation() {
  const box = $("#conversation"); box.replaceChildren();
  S.turns.forEach((t, idx) => {
    const m = el("div", { class: `msg ${t.role}` }, el("span", { class: "who" }, t.role === "user" ? "you" : t.gen?.prefix ? "model, continuing your edit" : "model"));
    if (t.gen) {
      t.gen.spans = []; t.gen.givenSpans = [];
      (t.gen.given || []).forEach((_, k) => placeSpan(t.gen, m, givenSpan(t.gen, k), t.gen.givenRegion[k]));
      t.gen.tokens.forEach((_, i) => appendTok(t.gen, m, i));
      if (t.gen.error) m.append(el("div", { class: "err" }, t.gen.error));
      if (!t.replaced) m.append(el("div", { class: "row edit-row" }, el("button", { class: "quiet small-btn", onclick: () => editTurn(idx, m) }, "Edit and continue"),
        el("span", { class: "hint" }, "change the model's text and let it write on from there")));
    } else m.append(t.content);
    box.append(t.replaced ? el("details", { class: "replaced" }, el("summary", {}, "the model's answer before your edit (no longer part of the conversation)"), m) : m);
  });
  box.scrollTop = box.scrollHeight;
}
// which part of the text position p belongs to: "first" (position 0), "prompt", "thinking" or "answer"
function regionAt(gen, p) {
  if (p === 0) return "first";
  if (p < (gen.givenFrom ?? gen.promptLen)) return "prompt";
  return p < gen.promptLen ? gen.givenRegion[p - gen.givenFrom] : gen.region[p - gen.promptLen];
}
const isGiven = (gen, p) => p >= (gen.givenFrom ?? gen.promptLen) && p < gen.promptLen;
// a generated token's part: thinking from <think> (or a prompt that ends inside one) up to and
// including </think>; answer otherwise
function nextRegion(gen, id) {
  const th = OV.think;
  if (th && id === th.open) gen.inThink = true;
  const r = gen.inThink ? "thinking" : "answer";
  if (th && id === th.close) gen.inThink = false;
  return r;
}
function appendTok(gen, box, i) { placeSpan(gen, box, tokenSpan(gen, i), gen.region[i]); }
function placeSpan(gen, box, sp, region) {
  const row = box.querySelector(":scope > .edit-row");
  if (region !== "thinking") { row ? row.before(sp) : box.append(sp); return; }
  let d = box.querySelector(":scope > details.thinking");
  if (!d) { d = el("details", { class: "thinking", open: true }, el("summary", {}), el("div", { class: "think-body" })); row ? row.before(d) : box.append(d); }
  const body = d.querySelector(".think-body"); body.append(sp); body.scrollTop = body.scrollHeight;
  const n = gen.region.filter((r) => r === "thinking").length, g = (gen.givenRegion || []).filter((r) => r === "thinking").length;
  d.querySelector("summary").textContent = `thinking: ${n + g} tokens` + (g ? ` (${g} given by your edit, ${n} written by the model)` : " (written like the answer, one token per forward pass)");
}
// a token of the given text: not drawn, so coloured by the probability the model would have given it
function givenSpan(gen, k) {
  const g = gen.given[k], p = gen.givenFrom + k, t = gen.promptTokens[p];
  const sp = el("span", { class: "tk given", style: `background:${probColor(g.p)}`, onclick: () => select(gen, p),
    title: `given by your edit, not drawn: ${vis(t.text)} (id ${t.id}). The model would have given it probability ${pct(g.p)} (rank ${g.rank}); its own top token there: ${vis(g.top.text)}` },
    g.delta || (t.special ? el("span", { class: "muted small" }, t.piece) : ""));
  gen.givenSpans[k] = sp; return sp;
}
// replace the text of answer idx by an edited version, and let the model continue from its end
function editTurn(idx, box) {
  if (S.busy) return;
  const t = S.turns[idx];
  const ta = el("textarea", { rows: 12, class: "edit-box" }, t.content);
  box.replaceChildren(el("span", { class: "who" }, "edit the model's text"),
    el("p", { class: "hint" }, "The model reads the question and this text as if it had written it, and writes on from its end: cut it off where it should continue. In a thinking model's text, </think> ends the thinking; without it the model goes on thinking. Your text is shown with a dotted underline, coloured by the probability the model would have given each token."),
    ta, el("div", { class: "row" },
      el("button", { onclick: () => { t.replaced = true; S.turns = S.turns.slice(0, idx + 1); generateTurn(ta.value); } }, "Continue from here"),
      el("button", { class: "quiet", onclick: () => renderConversation() }, "Cancel")));
  ta.focus();
}
function tokenSpan(gen, i) {
  const s = gen.sampling[i], row = s.rows.find((r) => r.id === s.chosen);
  const p = gen.promptLen + i;
  const sp = el("span", { class: "tk", style: `background:${probColor(row.p1)}`, title: `token ${vis(gen.tokens[i].text)} (id ${gen.tokens[i].id}): probability ${pct(row.p1)}, rank ${s.rank}`, onclick: () => select(gen, p) },
    gen.deltas[i] || (gen.tokens[i].special ? el("span", { class: "muted small" }, gen.tokens[i].piece) : ""));
  gen.spans[i] = sp; return sp;
}
$("#input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
$("#send").onclick = send;
$("#stop").onclick = () => {
  if (!S.abort) return;
  S.abort.abort();
  // the worker stops between two forward passes: a long prompt is read to the end first
  if (/reading the prompt/.test($("#status").textContent)) $("#status").textContent = "stopping once the prompt is read…";
};
$("#reset").onclick = () => { if (S.busy) return; S.turns = []; S.sel = null; renderConversation(); $("#sequence").replaceChildren(); };

async function send() {
  const text = $("#input").value.trim();
  if (!text || S.busy) return;
  $("#input").value = "";
  S.turns.push({ role: "user", content: text });
  await generateTurn(null);
}
async function generateTurn(prefix) {
  let settings;
  try { settings = await resolvedSettings(); } catch (e) { $("#status").textContent = e.message; return; }
  const gen = { tokens: [], deltas: [], sampling: [], steps: [], ids: [], region: [], inThink: false, promptLen: 0, settings, spans: [], stats: null,
                prefix: prefix || "", given: [], givenRegion: [], givenSpans: [] };
  const turn = { role: "assistant", content: prefix || "", gen };
  const msgs = messages();
  S.turns.push(turn); renderConversation();
  const box = $("#conversation").lastChild;
  S.busy = true; $("#send").disabled = true; $("#stop").disabled = false; $("#status").textContent = "reading the prompt…";
  const req = request("POST", "/api/generate", { messages: msgs, settings, prefix: prefix || undefined }, (ev, data) => onEvent(gen, turn, box, ev, data));
  S.abort = { abort: () => WORKER.postMessage({ type: "cancel", id: req.id }) };
  try { await req.done; } catch (e) { gen.error = e.message; }
  S.busy = false; $("#send").disabled = false; $("#stop").disabled = true;
  if (gen.error) { box.append(el("div", { class: "err" }, gen.error)); $("#status").textContent = ""; }
  S.actGen = gen; renderSequence(gen); renderStats(gen); renderConversation();
  if ((!S.sel || prefix) && gen.tokens.length) select(gen, gen.promptLen);
}
function onEvent(gen, turn, box, ev, d) {
  if (ev === "prompt") {
    gen.promptTokens = d.tokens; gen.ids = d.tokens.map((t) => t.id); gen.promptLen = d.tokens.length; gen.text = d.text;
    gen.prefill_s = d.prefill_s; gen.controls = d.controls; gen.steer = d.steer;
    gen.givenFrom = d.given_from ?? gen.promptLen; gen.given = d.given || [];
    gen.ids.forEach((id, p) => { const r = nextRegion(gen, id); if (p >= gen.givenFrom) gen.givenRegion.push(r); });   // inside <think>?
    gen.given.forEach((_, k) => placeSpan(gen, box, givenSpan(gen, k), gen.givenRegion[k]));
    if (d.activity) gen.promptAct = decodeAct(d.activity);
    $("#status").textContent = `prompt read: ${d.tokens.length} tokens` + (d.reused ? ` (${d.reused} of them from a recent answer's cache)` : "") + ` in ${fmt(d.prefill_s, 2)} s; writing…`;
    gen.reused = d.reused || 0;
  } else if (ev === "token") {
    gen.tokens.push(d.token); gen.deltas.push(d.delta); gen.sampling.push(d.sampling); gen.ids.push(d.token.id);
    gen.region.push(nextRegion(gen, d.token.id));
    if (d.activity) gen.steps[d.i] = decodeAct(d.activity);
    turn.content += d.delta;
    appendTok(gen, box, d.i);
    $("#conversation").scrollTop = $("#conversation").scrollHeight;
  } else if (ev === "done") {
    gen.stats = d; $("#status").textContent = `${d.generated} tokens, ${fmt(d.decode_tok_s, 1)} tokens/s`;
  } else if (ev === "error") { gen.error = d.error; }
}
function decodeAct(a) { const o = {}; for (const [k, v] of Object.entries(a)) o[k] = { shape: v.shape, data: f16(v.data) }; return o; }
// activity of the network while it reads position p (and computes the scores for p + 1)
function actAt(gen, p) {
  const B = OV.dims.blocks, pick = (a, row) => { const n = a.shape[1] * a.shape[2]; return a.data.subarray(row * n, row * n + n); };
  let a, row;
  if (gen.promptAct && p < gen.promptLen) { a = gen.promptAct; row = p; }
  else if (gen.steps[p - gen.promptLen]) { a = gen.steps[p - gen.promptLen]; row = 0; }
  else return null;
  return { heads: pick(a.heads, row), bins: pick(a.bins, row), parts: pick(a.parts, row), B, H: a.heads.shape[2], NB: a.bins.shape[2] };
}
function renderSequence(gen) {
  const box = $("#sequence"); box.replaceChildren();
  gen.ids.forEach((id, p) => {
    const t = p < gen.promptLen ? gen.promptTokens[p] : gen.tokens[p - gen.promptLen];
    box.append(el("span", { class: `chip ${t.special ? "special" : ""} ${p >= gen.promptLen ? "gen" : ""} ${regionAt(gen, p) === "thinking" ? "think" : ""} ${isGiven(gen, p) ? "given" : ""}`, "data-p": p, title: `position ${p}, id ${t.id}`, onclick: () => select(gen, p) }, vis(t.special ? t.piece : t.text)));
  });
}
function renderStats(gen) {
  const d = gen.stats; if (!d) return;
  $("#stats").replaceChildren(el("div", { class: "kv" },
    el("div", {}, "prompt"), el("div", {}, gen.reused ? `${d.prompt_tokens} tokens, of which ${gen.reused} were taken from the cache of a recent answer that starts the same way (with the same interventions) and ${d.prompt_tokens - gen.reused} read in ${fmt(d.prefill_s, 2)} s`
      : `${d.prompt_tokens} tokens read in ${fmt(d.prefill_s, 2)} s (${fmt(d.prefill_tok_s, 1)} tokens/s: all positions in one pass)`),
    el("div", {}, "answer"), el("div", {}, `${d.generated} tokens, ${fmt(d.decode_tok_s, 1)} tokens/s (one forward pass per token)`),
    el("div", {}, "KV cache"), el("div", {}, `${fmtBytes(d.kv_used_bytes)} for the tokens read = ${fmtBytes(OV.kv_bytes_per_token)} per token (${OV.dims.blocks} blocks × keys and values × ${OV.dims.kv_heads} heads × ${OV.dims.head_dim} numbers × ${OV.kv_bytes_per_number} bytes); allocated ${fmtBytes(d.kv_allocated_bytes)} (doubled whenever it is full)`),
    el("div", {}, "compute"), el("div", {}, `${OV.backend}, one thread, in a Web Worker; the weights take ${fmtBytes(d.weights_bytes)} as 32-bit floats`),
    el("div", {}, "settings"), el("div", {}, settingsText(gen))));
}
function settingsText(gen) {
  const c = gen.controls || {}, s = gen.settings;
  const parts = [c.temperature === 0 ? "greedy (temperature 0)" : `temperature ${c.temperature}, top-k ${c.top_k}, top-p ${c.top_p}, min-p ${c.min_p}, seed ${s.seed}`];
  if (c.repeat_penalty !== 1) parts.push(`repeat penalty ${c.repeat_penalty}`);
  if (c.lora) parts.push("LoRA on");
  if (c.skip_blocks?.length) parts.push(`blocks skipped: ${c.skip_blocks.join(", ")}`);
  if (c.ablate_heads?.length) parts.push(`heads off: ${c.ablate_heads.map((x) => x.join(".")).join(", ")}`);
  if (gen.steer) parts.push(`steering after block ${gen.steer.layer}, size ${fmt(gen.steer.norm, 1)}`);
  if (s.bias_note?.length) parts.push(`logit bias: ${s.bias_note.join("; ")}`);
  return parts.join(" · ");
}

// ---------- the inspector ----------
async function select(gen, p, target) {
  if (p < 1) return;
  S.sel = { gen, p };
  document.querySelectorAll(".tk.sel, .chip.sel").forEach((e) => e.classList.remove("sel"));
  (isGiven(gen, p) ? gen.givenSpans?.[p - gen.givenFrom] : gen.spans[p - gen.promptLen])?.classList.add("sel");
  document.querySelector(`#sequence .chip[data-p="${p}"]`)?.classList.add("sel");
  const box = $("#inspector");
  box.replaceChildren(el("h2", {}, "Inspector"), el("p", { class: "muted" }, `recomputing position ${p}…`));
  let R;
  try { R = await post("/api/inspect", { ids: gen.ids.slice(0, p), settings: gen.settings, target: target ?? gen.ids[p] }); }
  catch (e) { box.append(el("p", { class: "err" }, e.message)); return; }
  S.actGen = gen; actSelect(p);
  renderInspector(gen, p, R);
}
function stage(n, title, ...kids) { return el("div", { class: "stage" }, el("div", { class: "title" }, el("span", { class: "n" }, n), title), ...kids); }
function renderInspector(gen, p, R) {
  const d = OV.dims, generated = p >= gen.promptLen, actual = generated ? gen.tokens[p - gen.promptLen] : gen.promptTokens[p];
  const box = $("#inspector");
  const tgt = R.target, isActual = tgt.id === actual.id;
  box.replaceChildren(el("h2", {}, `Inspector: position ${p}, `, tok(actual)),
    el("p", { class: "hint" }, R.reused ? `Recomputed in ${fmt(R.seconds, 2)} s: the keys and values of the first ${R.reused} tokens from the cache of a recent answer, then one forward pass for the last of the ${p} tokens before this one, recording everything there. `
      : `Recomputed in ${fmt(R.seconds, 2)} s: one forward pass over the ${p} tokens before this one, recording everything at the last of them. `,
      isActual ? "The contributions below are to the score of the token that came next." : ["The contributions below are to the score of ", tok(tgt), " (chosen in stage 5), not of the token that came next."]));

  box.append(stage(1, "Input",
    el("p", {}, `The model has read ${p} tokens; the last one is `, tok(R.input), `. From them it computes a score for each of the ${fmtInt(d.vocab)} tokens of the vocabulary, for position ${p}. `,
      generated ? ["There, ", tok(actual), " was chosen by sampling (stage 7)", regionAt(gen, p) === "thinking" ? ", as part of the thinking." : "."]
        : isGiven(gen, p) ? (() => { const g = gen.given[p - gen.givenFrom]; return ["There, your edit has ", tok(actual), `: given, not drawn. The model would have given it probability ${pct(g.p)} (rank ${g.rank}); its own top token there is `, tok(g.top), "."]; })()
        : ["There, the prompt has ", tok(actual), ": given, not chosen."]),
    regionLine(gen, p),
    el("p", { class: "hint" }, `The keys and values of the ${p} tokens read are kept in the KV cache: ${fmtBytes(p * OV.kv_bytes_per_token)} at this point (${fmtBytes(OV.kv_bytes_per_token)} per token).`)));

  const emb = f16(R.embedding.row);
  box.append(stage(2, "Embedding",
    el("p", {}, "The row of ", el("code", {}, "embed_tokens"), ` for `, tok(R.input), `: ${d.width} numbers (size ${fmt(R.embedding.norm, 2)}). This is x, the token's state, as the first block receives it.`),
    strip(emb), lensLine("Read directly as scores (logit lens):", R.embedding.lens, R.embedding.target_p, R.embedding.target_rank, tgt)));

  const maxNorm = Math.max(...R.blocks.map((b) => Math.max(b.att, b.mlp)));
  const maxRes = Math.max(...R.blocks.map((b) => b.resid));
  const maxD = Math.max(...R.blocks.map((b) => Math.max(Math.abs(b.att_dla), Math.abs(b.mlp_dla))), 0.01);
  const tb = el("tbody");
  const table = el("table", { class: "blocks" },
    el("thead", {}, el("tr", {}, el("th", {}, "block"), el("th", { title: "size (length) of x after the block" }, "size of x"),
      el("th", { title: "size of what the attention part added to x" }, "attention adds"), el("th", { title: "size of what the feed-forward part added to x" }, "feed-forward adds"),
      el("th", { title: "how much each part raised (red) or lowered (blue) the final score of the target token" }, ["→ score of ", tok(tgt), " (attn, ff)"]),
      el("th", { title: "x after this block, put through the final norm and the unembedding: what the model would predict if it stopped here" }, "logit lens: top token"),
      el("th", { class: "num", title: "rank of the target token in the logit lens" }, "rank"),
      el("th", { title: "the share of attention (mean over heads) on the first token, which in most models collects attention whatever the text" }, "first token"),
      el("th", { title: "besides the first token: the earlier token this block's heads attend to most (mean over heads)" }, "attends most to"))), tb);
  for (const b of R.blocks) {
    const tr = el("tr", { class: "click", onclick: () => toggleBlock(tr, gen, R, b.block, tgt) },
      el("td", {}, b.block, b.skipped ? " (skipped)" : ""), el("td", {}, sqbar(b.resid, maxRes, 70)),
      el("td", {}, sqbar(b.att, maxNorm, 50)), el("td", {}, sqbar(b.mlp, maxNorm, 50)),
      el("td", { style: "white-space:nowrap" }, sbar(b.att_dla, maxD), " ", sbar(b.mlp_dla, maxD)),
      el("td", {}, b.lens[0] ? [tok(b.lens[0]), " ", el("span", { class: "muted small" }, pct(b.lens[0].p))] : ""),
      el("td", { class: "num" }, b.target_rank),
      el("td", { class: "num muted" }, b.sink != null ? pct(b.sink) : ""),
      el("td", {}, b.attends ? posToken(gen, b.attends[0].position) : "", b.attends ? el("span", { class: "muted small" }, ` ${pct(b.attends[0].weight)}`) : ""));
    tb.append(tr);
  }
  box.append(stage(3, `${d.blocks} blocks`, el("p", { class: "hint" },
    `Each block reads x, adds what its attention part computes (from this token and all earlier ones) and then what its feed-forward part computes (from this token alone). Sizes are lengths of vectors (bars on a square-root scale); the red/blue bars: contribution to the final score of `, tok(tgt),
    ` (direct logit attribution). Click a block for its ${d.heads} heads${OV.moe ? " and the experts its router chose" : " and its feed-forward units"}.`), table));

  box.append(stage(4, "Which earlier tokens this position reads", attentionView(gen, p, R)));

  const s = R.sampling, maxP = Math.max(...s.rows.map((r) => r.p1));
  box.append(stage(5, "Output: scores and probabilities",
    el("p", { class: "hint" }, `x after the last block is normalised (`, el("code", {}, "model.norm"), `) and multiplied by the unembedding (`,
      el("code", {}, OV.dims.tied_embeddings ? "embed_tokens, used as a matrix" : "lm_head"), `): ${fmtInt(d.vocab)} scores. Softmax turns them into probabilities. Click a token to trace its score instead.`),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", { class: "num" }, "#"), el("th", {}, "token"), el("th", { class: "num" }, "score"), el("th", {}, "probability"))),
      el("tbody", {}, ...s.rows.slice(0, 20).map((r) => el("tr", { class: `click ${r.id === tgt.id ? "sel" : ""}`, onclick: () => select(gen, p, r.id) },
        el("td", { class: "num" }, r.rank), el("td", {}, tok(r)), el("td", { class: "num" }, fmt(r.logit, 2)), el("td", {}, bar(r.p1, maxP), " ", pct(r.p1))))))));

  box.append(stage(6, ["How the score of ", tok(tgt), " was built"], buildUp(R, tgt)));
  box.append(stage(7, "Sampling", samplingView(gen, p, generated && isActual)));
}
const REGION = { first: ["first token", "#b9b9b4"], prompt: ["prompt", "#6b8fb5"], thinking: ["thinking", "#b07cc6"], answer: ["answer so far", "#5fa36b"] };
function regionLine(gen, p) {
  const n = { prompt: 0, thinking: 0, answer: 0 };
  for (let q = 1; q < p; q++) n[regionAt(gen, q)]++;
  let given = 0; for (let q = gen.givenFrom ?? p; q < Math.min(p, gen.promptLen); q++) given++;
  if (!n.thinking && !given) return null;
  return el("p", {}, `Of the ${p} tokens read: the first token, ${n.prompt} of the prompt (the chat template's text included)` +
    (n.thinking ? `, ${n.thinking} of the thinking` : "") + (n.answer ? `, ${n.answer} of the answer so far` : "") +
    (given ? `; ${given} of these were given by your edit, the rest written by the model.` : ".") +
    " To the network these are all the same kind of input: tokens in the context. Stage 4 shows how much each block reads from each part.");
}
// the attention of the last position read, per block (mean over heads), over everything it can read
function attentionView(gen, p, R) {
  const [B, T] = R.attn_mean_shape, w = f16(R.attn_mean);
  const reg = Array.from({ length: T }, (_, q) => regionAt(gen, q));
  const names = Object.keys(REGION).filter((k) => reg.includes(k));
  const share = [], live = [];
  for (let b = 0; b < B; b++) {
    const sh = Object.fromEntries(names.map((k) => [k, 0]));
    for (let q = 0; q < T; q++) sh[reg[q]] += w[b * T + q];
    share.push(sh); if (!R.blocks[b].skipped) live.push(b);
  }
  const mean = Object.fromEntries(names.map((k) => [k, live.reduce((a, b) => a + share[b][k], 0) / (live.length || 1)]));
  const per = new Float32Array(T); for (const b of live) for (let q = 0; q < T; q++) per[q] += w[b * T + q] / live.length;
  const top = Array.from(per.keys()).filter((q) => q > 0).sort((a, b) => per[b] - per[a]).slice(0, 10);
  // the picture: per block a bar split by part, then one cell per position read
  const barW = 150, gap = 14, rh = 9, band = 8, cw = T <= 800 ? Math.max(1, Math.min(14, Math.floor(800 / T))) : 1;
  const c = el("canvas", { width: barW + gap + T * cw, height: band + 2 + B * rh }), ctx = c.getContext("2d");
  for (let q = 0; q < T; q++) { ctx.fillStyle = REGION[reg[q]][1]; ctx.fillRect(barW + gap + q * cw, 0, cw, band); }
  for (let b = 0; b < B; b++) {
    const y = band + 2 + b * rh;
    let x = 0; for (const k of names) { const ww = barW * share[b][k]; ctx.fillStyle = REGION[k][1]; ctx.fillRect(x, y, ww, rh - 1); x += ww; }
    let m = 0; for (let q = 1; q < T; q++) m = Math.max(m, w[b * T + q]);
    for (let q = 0; q < T; q++) {
      const v = w[b * T + q];
      ctx.fillStyle = q === 0 ? `rgb(${[0, 0, 0].map(() => Math.round(240 - 150 * v)).join(",")})` : seqColor(v / (m || 1));
      ctx.fillRect(barW + gap + q * cw, y, cw, rh - 1);
    }
  }
  const tip = $("#act-tip");
  c.onmousemove = (e) => {
    const r = c.getBoundingClientRect(), x = (e.clientX - r.left) * c.width / r.width, y = e.clientY - r.top, b = Math.floor((y - band - 2) / rh);
    if (b < 0 || b >= B) { tip.style.display = "none"; return; }
    if (x < barW) return showTip(tip, e, `block ${b}: ` + names.map((k) => `${REGION[k][0]} ${pct(share[b][k])}`).join(", "));
    const q = Math.floor((x - barW - gap) / cw); if (q < 0 || q >= T) { tip.style.display = "none"; return; }
    const t = q < gen.promptLen ? gen.promptTokens[q] : gen.tokens[q - gen.promptLen];
    showTip(tip, e, `block ${b} → position ${q} ${t ? JSON.stringify(t.special ? t.piece : t.text) : ""} (${REGION[reg[q]][0]})\nweight ${pct(w[b * T + q])} (mean over the heads)`);
  };
  c.onmouseleave = () => (tip.style.display = "none");
  return el("div", {},
    el("p", { class: "hint" }, `Each attention head gives every position it can read (the ${T} tokens before this one, the last of them included) a weight; a block's weights add up to 100% per head. ` +
      `Here: the mean over the ${OV.dims.heads} heads, per block. A weight says how much of that position's value vector goes into the head's output, not how large that vector is. ` +
      `Left: each block's weight split by part of the text; right: one cell per position (coloured band on top: the part), each row scaled to its largest weight apart from the first token, which is drawn in grey. Hover for the token.`),
    el("p", { class: "small" }, "Mean over the blocks: ", ...names.map((k) => el("span", { style: "white-space:nowrap;margin-right:10px" },
      el("span", { class: "swatch", style: `background:${REGION[k][1]}` }), ` ${REGION[k][0]} ${pct(mean[k])}`))),
    el("div", { class: "activity-wrap" }, c),
    el("p", { class: "small" }, "Read most (mean over blocks and heads, the first token left out): ",
      ...top.map((q) => el("span", { style: "margin-right:8px", title: REGION[reg[q]][0] }, el("span", { class: "swatch", style: `background:${REGION[reg[q]][1]}` }), " ", posToken(gen, q), el("span", { class: "muted small" }, ` ${pct(per[q])}`)))));
}
// a size: the bar's length grows with the square root (the last blocks are far larger than the first)
const sqbar = (v, max, w) => el("span", { style: "white-space:nowrap" }, bar(Math.sqrt(v), Math.sqrt(max), "", w), el("span", { class: "small muted" }, ` ${fmt(v, v < 10 ? 1 : 0)}`));
function lensLine(label, lens, tp, rank, tgt) {
  return el("p", { class: "small" }, label, " ", ...lens.map((t) => [tok(t), el("span", { class: "muted" }, ` ${pct(t.p)}  `)]), "; ", tok(tgt), ` has ${pct(tp)}, rank ${rank}.`);
}
function posToken(gen, q) { const t = q < gen.promptLen ? gen.promptTokens[q] : gen.tokens[q - gen.promptLen]; return t ? el("span", { title: `position ${q}`, style: "white-space:nowrap" }, tok(t), el("span", { class: "muted small" }, ` @${q}`)) : `#${q}`; }
function strip(vals) {
  const c = el("canvas", { class: "strip", width: vals.length, height: 1, title: "each pixel is one number: red positive, blue negative" });
  const ctx = c.getContext("2d"), img = ctx.createImageData(vals.length, 1);
  let m = 0; for (const v of vals) m = Math.max(m, Math.abs(v));
  vals.forEach((v, i) => img.data.set([...divRGB(v / (m || 1)), 255], 4 * i));
  ctx.putImageData(img, 0, 0); return c;
}
function buildUp(R, tgt) {
  const B = R.blocks.length, W = 640, Hh = 170, pad = 34;
  let cum = R.embedding.dla; const pts = [[0, cum]];
  R.blocks.forEach((b, i) => { cum += b.att_dla + b.mlp_dla + (R.steer_dla && i === S.sel?.gen?.steer?.layer ? R.steer_dla : 0); pts.push([i + 1, cum]); });
  const lo = Math.min(0, ...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1]), 1);
  const X = (i) => pad + (W - 2 * pad) * i / B, Y = (v) => Hh - 20 - (Hh - 40) * (v - lo) / (hi - lo), Yp = (p) => Hh - 20 - (Hh - 40) * p;
  const probs = [R.embedding.target_p, ...R.blocks.map((b) => b.target_p)];
  const svg = `<svg viewBox="0 0 ${W} ${Hh}" width="100%" style="max-width:${W}px">
    <line x1="${pad}" x2="${W - pad}" y1="${Y(0)}" y2="${Y(0)}" stroke="#ccc"/>
    <polyline fill="none" stroke="#c2410c" stroke-width="2" points="${pts.map(([i, v]) => `${X(i)},${Y(v)}`).join(" ")}"/>
    <polyline fill="none" stroke="#2f5d8a" stroke-width="2" stroke-dasharray="4 3" points="${probs.map((p, i) => `${X(i)},${Yp(p)}`).join(" ")}"/>
    <text x="${pad}" y="12" font-size="11" fill="#c2410c">score of the target, added up block by block (left: ${fmt(lo, 1)} to ${fmt(hi, 1)})</text>
    <text x="${pad}" y="${Hh - 4}" font-size="11" fill="#2f5d8a">dashed: its probability in the logit lens (0 to 100%)</text>
    <text x="${W - pad}" y="${Hh - 4}" font-size="11" text-anchor="end" fill="#888">embedding → block ${B - 1}</text></svg>`;
  const sumAtt = R.blocks.reduce((a, b) => a + b.att_dla, 0), sumMlp = R.blocks.reduce((a, b) => a + b.mlp_dla, 0);
  return el("div", {}, el("p", { class: "small" },
    `The final score is a sum: x after the last block is the embedding plus everything each block added, and the score is linear in x once the final norm's scale (1 / ${fmt(R.final.rms, 2)}) is fixed. `,
    `Embedding ${fmt(R.embedding.dla, 2)} + attention ${fmt(sumAtt, 2)} + feed-forward ${fmt(sumMlp, 2)}`, R.steer_dla ? ` + steering ${fmt(R.steer_dla, 2)}` : "",
    ` = ${fmt(R.final.dla_sum, 2)}; the model's score: ${fmt(R.final.logit, 2)} (they differ only by rounding: this page computes in 32-bit floats).`), el("div", { html: svg }));
}
function samplingView(gen, p, useActual) {
  const s = useActual ? gen.sampling[p - gen.promptLen] : null;
  const src = s || null, c = gen.controls || {};
  if (!src) return el("p", { class: "small" }, isGiven(gen, p) ? "This token was given by your edit: nothing was drawn here. Stage 5 shows what the model expected instead."
    : p < gen.promptLen ? "This token came from the prompt: nothing was sampled here. Stage 5 shows what the model expected." : "Shown for the token that came next only.");
  const tbody = el("tbody");
  let cum = 0;
  for (const r of src.rows) {
    if (r.kept) cum += r.q;
    tbody.append(el("tr", { class: r.id === src.chosen ? "sel" : "" }, el("td", { class: "num" }, r.rank), el("td", {}, tok(r)),
      el("td", { class: "num" }, fmt(r.logit, 2)), el("td", { class: "num" }, r.adjusted !== r.logit ? fmt(r.adjusted, 2) : ""),
      el("td", { class: "num" }, pct(r.p1)), el("td", {}, r.kept ? "kept" : el("span", { class: "muted" }, "cut")),
      el("td", { class: "num" }, r.kept ? pct(r.q) : ""), el("td", { class: "num" }, r.kept ? fmt(cum, 3) : ""),
      el("td", {}, r.id === src.chosen ? "◀ chosen" : "")));
  }
  const k = src.kept;
  return el("div", {},
    el("p", { class: "small" }, src.greedy ? "Temperature 0: the token with the highest score is taken; nothing is drawn." :
      [`In the order llama.cpp and mlx-lm use: top-k kept ${fmtInt(k.top_k)} tokens, top-p (${c.top_p}) kept ${fmtInt(k.top_p)}, min-p (${c.min_p}) kept ${fmtInt(k.min_p)}; `,
        `then temperature ${c.temperature} on what was kept, and a random number u = ${fmt(src.u, 4)} (seed ${gen.settings.seed}): the chosen token is the first whose cumulative probability reaches u. `,
        `Uncertainty before sampling: ${fmt(src.entropy_bits, 2)} bits (0 = certain).`]),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", { class: "num" }, "#"), el("th", {}, "token"), el("th", { class: "num" }, "score"),
      el("th", { class: "num", title: "after logit bias and repeat penalty" }, "adjusted"), el("th", { class: "num" }, "p (T = 1)"), el("th", {}, "filters"),
      el("th", { class: "num" }, "p (sampling)"), el("th", { class: "num" }, "cumulative"), el("th", {}, ""))), tbody));
}
async function toggleBlock(tr, gen, R, b, tgt) {
  const next = tr.nextSibling;
  if (next && next.classList.contains("detail-row")) { next.remove(); tr.classList.remove("sel"); return; }
  tr.classList.add("sel");
  const td = el("td", { colspan: 9 }, "loading…"), row = el("tr", { class: "detail-row" }, td);
  tr.after(row);
  let D; try { D = await get(`/api/block?key=${R.key}&b=${b}`); } catch (e) { td.textContent = e.message; return; }
  if (D.skipped) { td.textContent = "This block was skipped."; return; }
  td.replaceChildren(blockDetail(gen, R, D, tgt));
}
function blockDetail(gen, R, D, tgt) {
  const d = OV.dims, [H, T] = D.attn_shape, w = f16(D.attn), out = el("div");
  const g = d.heads / d.kv_heads;
  out.append(el("h3", {}, `Attention of block ${D.block}: where each head looks`),
    el("p", { class: "hint" }, `One row per query head, one column per token read so far (the last column is the token itself); darker = more weight, each row scaled to its own largest weight apart from the first column (grey: the first token, which collects attention whatever the text). Heads ${g}k to ${g}k+${g - 1} share key/value head k. Hover for the token.`));
  const cw = Math.max(2, Math.min(14, Math.floor(900 / T))), ch = 7;
  const c = el("canvas", { width: T * cw, height: H * ch, style: `width:${T * cw}px;height:${H * ch}px` }), ctx = c.getContext("2d");
  // each head scaled by its largest weight apart from the first token, which would otherwise darken
  // everything else; the first column is drawn in grey
  for (let h = 0; h < H; h++) {
    let m = 0; for (let t = T > 1 ? 1 : 0; t < T; t++) m = Math.max(m, w[h * T + t]);
    for (let t = 0; t < T; t++) { const v = Math.min(1, w[h * T + t] / (m || 1)); ctx.fillStyle = t === 0 && T > 1 ? `rgb(${Math.round(240 - 150 * w[h * T])},${Math.round(240 - 150 * w[h * T])},${Math.round(240 - 150 * w[h * T])})` : seqColor(v); ctx.fillRect(t * cw, h * ch, cw, ch); }
  }
  const tip = $("#act-tip");
  c.onmousemove = (e) => { const r = c.getBoundingClientRect(), t = Math.floor((e.clientX - r.left) / cw), h = Math.floor((e.clientY - r.top) / ch); if (t < 0 || t >= T || h < 0 || h >= H) return;
    const tk = t < gen.promptLen ? gen.promptTokens[t] : gen.tokens[t - gen.promptLen];
    showTip(tip, e, `head ${h} → position ${t} ${tk ? JSON.stringify(tk.special ? tk.piece : tk.text) : ""}\nweight ${pct(w[h * T + t])}`); };
  c.onmouseleave = () => (tip.style.display = "none");
  out.append(el("div", { class: "activity-wrap" }, c));
  const maxH = Math.max(...D.head_dla.map(Math.abs), 0.01), maxS = Math.max(...D.head_size);
  out.append(el("h3", {}, ["Each head's contribution to the score of ", tok(tgt)]),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "head"), el("th", {}, "output size"), el("th", {}, "→ score"), el("th", {}, "looks most at (besides the first token)"))),
      el("tbody", {}, ...D.head_dla.map((v, h) => [v, h]).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 8).map(([v, h]) => {
        let best = 0; for (let t = 1; t < T; t++) if (w[h * T + t] > w[h * T + best]) best = t;
        return el("tr", {}, el("td", {}, `${D.block}.${h}`), el("td", {}, bar(D.head_size[h], maxS, "", 60), " ", fmt(D.head_size[h], 1)),
          el("td", {}, sbar(v, maxH), " ", fmt(v, 3)), el("td", {}, posToken(gen, best), el("span", { class: "muted small" }, ` ${pct(w[h * T + best])}`)));
      }))),
    el("p", { class: "hint" }, `The 8 heads with the largest contribution, of ${H}. To switch one off, add ${D.block}.h to "Switch off heads" in the settings and ask again.`));
  if (D.neurons) {
    const n = D.neurons, rows = (list) => el("tbody", {}, ...list.map((r) => el("tr", {}, el("td", { class: "num" }, r.neuron), el("td", { class: "num" }, fmt(r.value, 3)), el("td", { class: "num" }, fmt(r.dla, 3)))));
    const head = () => el("thead", {}, el("tr", {}, el("th", { class: "num" }, "unit"), el("th", { class: "num" }, "value"), el("th", { class: "num" }, "→ score")));
    out.append(el("h3", {}, `Feed-forward units (${fmtInt(n.count)} intermediate values, silu(gate) × up, before down_proj)`),
      el("p", { class: "hint" }, `Mean |value| ${fmt(n.mean_abs, 3)}. A unit's contribution to the score is its value times the column of down_proj it is multiplied by, projected on the target's direction.`),
      el("div", { class: "row", style: "align-items:flex-start;gap:18px" },
        el("div", {}, el("b", { class: "small" }, "largest |value|"), el("table", {}, head(), rows(n.largest))),
        el("div", {}, el("b", { class: "small" }, ["most for ", tok(tgt)]), el("table", {}, head(), rows(n.for))),
        el("div", {}, el("b", { class: "small" }, "most against"), el("table", {}, head(), rows(n.against)))));
  }
  if (D.router) {
    const m = Math.max(...D.router), chosen = new Set(D.experts.map((e) => e.expert));
    const c2 = el("canvas", { width: D.router.length * 5, height: 60 }), x = c2.getContext("2d");
    D.router.forEach((v, i) => { x.fillStyle = chosen.has(i) ? "#c2410c" : "#9db3cc"; const h = 58 * v / m; x.fillRect(i * 5, 60 - h, 4, h); });
    out.append(el("h3", {}, `Router: the probability of each of the ${D.router.length} experts (red: the ${D.experts.length} chosen)`), c2,
      el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "expert"), el("th", { class: "num" }, "weight"), el("th", { class: "num" }, "→ score"))),
        el("tbody", {}, ...D.experts.map((e) => el("tr", {}, el("td", {}, e.expert), el("td", { class: "num" }, fmt(e.score, 3)), el("td", { class: "num" }, fmt(e.dla, 3)))))));
  }
  return out;
}
function showTip(tip, e, text) { tip.textContent = text; tip.style.display = "block"; tip.style.left = `${e.clientX + 14}px`; tip.style.top = `${e.clientY + 10}px`; }

// ---------- network activity ----------
function activityHint() {
  const d = OV.dims;
  return `For the selected token: one column per block (0 to ${d.blocks - 1}). Top: the size of each of the ${d.heads} attention heads' output. ` +
    `Middle: the size of what the attention part and the feed-forward part added to x, and the size of x after the block. ` +
    (OV.moe ? `Bottom: the router's probability for each of the ${d.experts} experts.` : `Bottom: the mean size of the ${fmtInt(d.ff)} feed-forward intermediate values, in ${d.bins} groups of ${Math.ceil(d.ff / d.bins)}.`) +
    ` Recorded during generation, for every token (switch it off in the settings to compare the speed). ` +
    `The first token is left out of the colour scale and drawn clipped: from block 11 on, its x is about 140 times larger than any other token's (still about 40 times at block 27), whatever the token: a "massive activation", which lets the first token serve as the place where heads put the attention they do not need. With it in the scale everything else would look pale.`;
}
let actTimer = null;
function actPositions(gen) { const n = []; for (let p = 1; p < gen.ids.length; p++) if (actAt(gen, p - 1)) n.push(p); return n; }
function actSelect(p) {
  const gen = S.actGen; if (!gen) return;
  const ps = actPositions(gen), i = ps.indexOf(p);
  const sl = $("#act-slider"); sl.max = Math.max(0, ps.length - 1); if (i >= 0) sl.value = i;
  if ($("#tab-network").classList.contains("on")) drawActivity();
}
$("#act-slider").oninput = () => drawActivity();
$("#act-scale").onchange = () => drawActivity();
$("#time-metric").onchange = () => drawActivity();
$("#act-play").onclick = () => {
  if (actTimer) { clearInterval(actTimer); actTimer = null; $("#act-play").textContent = "Play"; return; }
  $("#act-play").textContent = "Pause";
  actTimer = setInterval(() => { const sl = $("#act-slider"); if (+sl.value >= +sl.max) sl.value = 0; else sl.value = +sl.value + 1; drawActivity(); }, 180);
};
function groupMax(gen, key, perBlock) {
  const ps = actPositions(gen), A0 = actAt(gen, ps[0] - 1), B = A0.B, n = A0[key].length / B, m = new Float32Array(B).fill(0);
  let g = 0;
  for (const p of ps) { if (p === 1 && ps.length > 1) continue; const a = actAt(gen, p - 1)[key]; for (let b = 0; b < B; b++) for (let j = 0; j < n; j++) { const v = Math.abs(a[b * n + j]); if (v > m[b]) m[b] = v; if (v > g) g = v; } }
  return perBlock ? m : m.fill(g);
}
function drawActivity() {
  const gen = S.actGen, cv = $("#act-map"), tv = $("#time-map");
  if (!gen || !actPositions(gen).length) { $("#act-label").textContent = "No recorded activity yet: ask something (with Record activity on)."; return; }
  const ps = actPositions(gen), i = Math.min(+$("#act-slider").value, ps.length - 1), p = ps[i];
  $("#act-slider").max = ps.length - 1;
  const A = actAt(gen, p - 1), B = A.B, H = A.H, NB = A.NB, perBlock = $("#act-scale").value === "block";
  const read = p - 1 < gen.promptLen ? gen.promptTokens[p - 1] : gen.tokens[p - 1 - gen.promptLen];
  const next = p < gen.promptLen ? gen.promptTokens[p] : gen.tokens[p - gen.promptLen];
  $("#act-label").textContent = `position ${p - 1}: reading ${JSON.stringify(read.special ? read.piece : read.text)}, computing the scores from which ${JSON.stringify(next.special ? next.piece : next.text)} came`;
  const scaled = ps.filter((q) => q !== 1 || ps.length === 1);        // the first token is left out of the scale
  const mh = groupMax(gen, "heads", perBlock), mb = groupMax(gen, "bins", perBlock), mp = [0, 1, 2].map((k) => { const m = new Float32Array(B); for (const q of scaled) { const a = actAt(gen, q - 1).parts; for (let b = 0; b < B; b++) m[b] = Math.max(m[b], perBlock ? a[b * 3 + k] : 0); } if (!perBlock) { let g = 0; for (const q of scaled) { const a = actAt(gen, q - 1).parts; for (let b = 0; b < B; b++) g = Math.max(g, a[b * 3 + k]); } m.fill(g); } return m; });
  const cw = 20, left = 130, top = 16, hh = 7, ph = 12, bh = OV.moe ? 3 : 5, gap = 10;
  const rowsH = H * hh, rowsP = 3 * ph, rowsB = NB * bh;
  cv.width = left + B * cw + 10; cv.height = top + rowsH + gap + rowsP + gap + rowsB + 6;
  const ctx = cv.getContext("2d"); ctx.clearRect(0, 0, cv.width, cv.height); ctx.font = "11px -apple-system, sans-serif"; ctx.fillStyle = "#6b6b66";
  for (let b = 0; b < B; b += (B > 40 ? 4 : 2)) ctx.fillText(String(b), left + b * cw + 3, 11);
  ctx.fillText(`${H} attention heads`, 4, top + rowsH / 2);
  ["attention adds", "feed-forward adds", "size of x"].forEach((s, k) => ctx.fillText(s, 4, top + rowsH + gap + k * ph + 10));
  ctx.fillText(OV.moe ? `router: ${NB} experts` : `feed-forward, ${NB} groups`, 4, top + rowsH + gap + rowsP + gap + rowsB / 2);
  for (let b = 0; b < B; b++) {
    const x = left + b * cw;
    for (let h = 0; h < H; h++) { ctx.fillStyle = seqColor(A.heads[b * H + h] / (mh[b] || 1)); ctx.fillRect(x, top + h * hh, cw - 1, hh - 1); }
    for (let k = 0; k < 3; k++) { ctx.fillStyle = seqColor(A.parts[b * 3 + k] / (mp[k][b] || 1)); ctx.fillRect(x, top + rowsH + gap + k * ph, cw - 1, ph - 1); }
    for (let j = 0; j < NB; j++) { ctx.fillStyle = seqColor(A.bins[b * NB + j] / (mb[b] || 1)); ctx.fillRect(x, top + rowsH + gap + rowsP + gap + j * bh, cw - 1, bh - 1); }
  }
  const tip = $("#act-tip");
  cv.onmousemove = (e) => {
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, b = Math.floor((x - left) / cw);
    if (b < 0 || b >= B) { tip.style.display = "none"; return; }
    let t = null;
    if (y >= top && y < top + rowsH) { const h = Math.floor((y - top) / hh); t = `block ${b}, head ${h}: output size ${fmt(A.heads[b * H + h], 3)}`; }
    else if (y >= top + rowsH + gap && y < top + rowsH + gap + rowsP) { const k = Math.floor((y - top - rowsH - gap) / ph); t = `block ${b}: ${["attention adds", "feed-forward adds", "size of x"][k]} ${fmt(A.parts[b * 3 + k], 2)}`; }
    else if (y >= top + rowsH + gap + rowsP + gap) { const j = Math.floor((y - top - rowsH - gap - rowsP - gap) / bh); if (j < NB) t = OV.moe ? `block ${b}, expert ${j}: router probability ${pct(A.bins[b * NB + j])}` : `block ${b}, units ${j * Math.ceil(OV.dims.ff / NB)}–${(j + 1) * Math.ceil(OV.dims.ff / NB) - 1}: mean |value| ${fmt(A.bins[b * NB + j], 4)}`; }
    if (t) showTip(tip, e, t); else tip.style.display = "none";
  };
  cv.onmouseleave = () => (tip.style.display = "none");
  // over time
  const k = +$("#time-metric").value, n = ps.length, tw = Math.max(1, Math.min(10, Math.floor(1100 / n))), th = 7;
  tv.width = left + n * tw + 50; tv.height = B * th + 34;
  const t2 = tv.getContext("2d"); t2.clearRect(0, 0, tv.width, tv.height); t2.font = "11px -apple-system, sans-serif"; t2.fillStyle = "#6b6b66";
  t2.fillText("block 0", 4, 10); t2.fillText(`block ${B - 1}`, 4, B * th);
  const rowMax = new Float32Array(B); for (const q of scaled) { const a = actAt(gen, q - 1).parts; for (let b = 0; b < B; b++) rowMax[b] = Math.max(rowMax[b], a[b * 3 + k]); }
  ps.forEach((q, j) => { const a = actAt(gen, q - 1).parts; for (let b = 0; b < B; b++) { t2.fillStyle = seqColor(a[b * 3 + k] / (rowMax[b] || 1)); t2.fillRect(left + j * tw, b * th, tw - (tw > 3 ? 1 : 0), th - 1); } });
  // the part of the text each column reads (position q - 1), and where each part starts
  let prev = null;
  ps.forEach((q, j) => { const r = regionAt(gen, q - 1); t2.fillStyle = REGION[r][1]; t2.fillRect(left + j * tw, B * th + 2, tw, 5);
    if (r !== prev && r !== "first") { t2.fillStyle = "#6b6b66"; t2.fillRect(left + j * tw, 0, 1, B * th); t2.fillText(r === "answer" ? "answer" : REGION[r][0], left + j * tw + 2, B * th + 30); }
    prev = r; });
  t2.fillStyle = "#c2410c"; t2.fillRect(left + i * tw, B * th + 9, Math.max(tw, 3), 6);
  const tt = $("#time-tip");
  tv.onmousemove = (e) => { const r = tv.getBoundingClientRect(), j = Math.floor((e.clientX - r.left - left) / tw), b = Math.floor((e.clientY - r.top) / th);
    if (j < 0 || j >= n || b >= B) { tt.style.display = "none"; return; }
    const q = ps[j], rd = q - 1 < gen.promptLen ? gen.promptTokens[q - 1] : gen.tokens[q - 1 - gen.promptLen];
    showTip(tt, e, `position ${q - 1} ${JSON.stringify(rd.special ? rd.piece : rd.text)} (${REGION[regionAt(gen, q - 1)][0]}), block ${b}: ${fmt(actAt(gen, q - 1).parts[b * 3 + k], 2)}`); };
  tv.onmouseleave = () => (tt.style.display = "none");
  tv.onclick = (e) => { const r = tv.getBoundingClientRect(), j = Math.floor((e.clientX - r.left - left) / tw); if (j >= 0 && j < n) { $("#act-slider").value = j; drawActivity(); } };
}

// ---------- architecture diagram ----------
function buildArch() {
  const T = Object.fromEntries(OV.tensors.map((t) => [t.name, t])), d = OV.dims;
  const short = (n) => n.replace(/^model\.(language_model\.)?/, "");
  const desc = (n) => { const t = T[n]; if (!t) return ""; return `${(t.logical_shape || t.shape).join(" × ")}  ${t.bits ? `${t.bits}-bit` : t.dtype}`; };
  let svg = [], W = 1180;
  const box = (x, y, w, h, title, sub, name, dashed) => svg.push(`<g class="box"${name ? ` data-name="${name}"` : ""}><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="5" fill="${name ? "#fff" : "#f6f6f3"}" stroke="#9aa" ${dashed ? 'stroke-dasharray="4 3"' : ""}/>` +
    `<text x="${x + w / 2}" y="${y + 16}" text-anchor="middle" font-size="12" font-weight="600">${title}</text>` +
    (sub ? `<text x="${x + w / 2}" y="${y + 31}" text-anchor="middle" font-size="11" fill="#555">${sub}</text>` : "") + `</g>`);
  const arrow = (x1, y1, x2, y2) => svg.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#888" marker-end="url(#ah)"/>`);
  svg.push(`<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#888"/></marker></defs>`);
  // the whole model
  const emb = OV.tensors.find((t) => t.name.endsWith("embed_tokens.weight")).name, nrm = OV.tensors.find((t) => /(^|\.)norm\.weight$/.test(t.name) && !t.name.includes("layers.")).name;
  const head = OV.tensors.find((t) => t.name.startsWith("lm_head"))?.name;
  const y0 = 20, bw = 150, bh = 40;
  box(10, y0, 90, bh, "tokens", "ids", null, true); arrow(100, y0 + 20, 120, y0 + 20);
  box(120, y0, 190, bh, short(emb), desc(emb), emb); arrow(310, y0 + 20, 330, y0 + 20);
  box(330, y0, 200, bh, `${d.blocks} blocks`, "the same structure, own weights", null); arrow(530, y0 + 20, 550, y0 + 20);
  box(550, y0, 140, bh, short(nrm), desc(nrm), nrm); arrow(690, y0 + 20, 710, y0 + 20);
  box(710, y0, 200, bh, head ? short(head) : "unembedding", head ? desc(head) : "embed_tokens again (tied)", head || emb); arrow(910, y0 + 20, 930, y0 + 20);
  box(930, y0, 110, bh, "scores", `${fmtInt(d.vocab)}`, null, true); arrow(1040, y0 + 20, 1060, y0 + 20);
  box(1060, y0, 110, bh, "sampling", "next token", null, true);
  // one block
  const L = OV.tensors.filter((t) => /layers\.0\./.test(t.name) && t.role === "weights"), byEnd = (s) => L.find((t) => t.name.endsWith(s))?.name;
  const y1 = 110;
  svg.push(`<text x="10" y="${y1 - 12}" font-size="13" font-weight="600">Inside block 0 (all ${d.blocks} have these tensors, with their own values)</text>`);
  svg.push(`<rect x="5" y="${y1 - 4}" width="${W - 10}" height="250" rx="8" fill="none" stroke="#ccd"/>`);
  const ya = y1 + 10, yf = y1 + 150;
  box(15, ya + 30, 130, bh, "input_layernorm", desc(byEnd("input_layernorm.weight")), byEnd("input_layernorm.weight")); arrow(145, ya + 50, 165, ya + 50);
  ["q_proj", "k_proj", "v_proj"].forEach((n, i) => { const nm = byEnd(`self_attn.${n}.weight`); box(165, ya + i * 42, 160, 38, n, desc(nm), nm); arrow(325, ya + i * 42 + 19, 345, ya + 50); });
  // Qwen3 normalizes queries and keys (q_norm, k_norm); Llama models have no such tensors: a line instead
  const qk = ["q_norm", "k_norm"].map((n) => byEnd(`self_attn.${n}.weight`));
  if (qk.every(Boolean)) { ["q_norm", "k_norm"].forEach((n, i) => box(345, ya + i * 42 + 8, 110, 38, n, desc(qk[i]), qk[i])); arrow(455, ya + 50, 475, ya + 50); }
  else arrow(345, ya + 50, 475, ya + 50);
  box(475, ya + 15, 230, 70, "RoPE, then attention", `${d.heads} heads × ${d.head_dim}; ${d.kv_heads} key/value heads`, null, true);
  svg.push(`<text x="590" y="${ya + 78}" text-anchor="middle" font-size="10.5" fill="#555">softmax(q·k / √${d.head_dim}) · v, no weights</text>`);
  arrow(705, ya + 50, 725, ya + 50);
  box(725, ya + 30, 160, bh, "o_proj", desc(byEnd("self_attn.o_proj.weight")), byEnd("self_attn.o_proj.weight")); arrow(885, ya + 50, 905, ya + 50);
  box(905, ya + 30, 120, bh, "+ x", "attention adds", null, true);
  svg.push(`<polyline fill="none" stroke="#888" points="965,${ya + 70} 965,${yf - 8} 95,${yf - 8}"/>`); arrow(95, yf - 8, 95, yf + 15);
  box(15, yf + 15, 160, bh, "post_attention_layernorm", desc(byEnd("post_attention_layernorm.weight")), byEnd("post_attention_layernorm.weight")); arrow(175, yf + 35, 195, yf + 35);
  if (!OV.moe) {
    ["gate_proj", "up_proj"].forEach((n, i) => { const nm = byEnd(`mlp.${n}.weight`); box(195, yf + i * 44, 170, 40, n, desc(nm), nm); arrow(365, yf + i * 44 + 20, 385, yf + 35); });
    box(385, yf + 15, 170, bh, "silu(gate) × up", `${fmtInt(d.ff)} values`, null, true); arrow(555, yf + 35, 575, yf + 35);
    box(575, yf + 15, 170, bh, "down_proj", desc(byEnd("mlp.down_proj.weight")), byEnd("mlp.down_proj.weight")); arrow(745, yf + 35, 765, yf + 35);
  } else {
    const g = byEnd("mlp.gate.weight"); box(195, yf + 15, 150, bh, "router (mlp.gate)", desc(g), g); arrow(345, yf + 35, 365, yf + 35);
    ["gate_proj", "up_proj", "down_proj"].forEach((n, i) => { const nm = byEnd(`switch_mlp.${n}.weight`); box(365 + i * 130, yf + 15, 125, bh, `experts ${n}`, desc(nm), nm); });
    arrow(755, yf + 35, 765, yf + 35);
  }
  box(765, yf + 15, 140, bh, "+ x", "feed-forward adds", null, true); arrow(905, yf + 35, 925, yf + 35);
  box(925, yf + 15, 140, bh, "to the next block", "", null, true);
  $("#arch").innerHTML = `<svg viewBox="0 0 ${W} 380" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, sans-serif">${svg.join("")}</svg>`;
  $("#arch").querySelectorAll(".box[data-name]").forEach((g) => g.addEventListener("click", () => { showTab("weights"); showTensor(g.dataset.name); }));
}

// ---------- weights ----------
const FILE_NOTES = {
  "config.json": "the architecture's name and settings", "model.safetensors": "the weights", "model.safetensors.index.json": "which tensor is in which file",
  "tokenizer.json": "the tokenizer: vocabulary and merge rules", "tokenizer_config.json": "tokenizer settings and the chat template", "vocab.json": "vocabulary (token text → id)",
  "merges.txt": "BPE merge rules", "chat_template.jinja": "the chat template", "generation_config.json": "recommended sampling settings", "special_tokens_map.json": "which tokens are special",
  "added_tokens.json": "tokens added to the vocabulary", "README.md": "the model card",
};
function buildWeights() {
  $("#files").replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "file"), el("th", { class: "num" }, "size"), el("th", {}, "content"))),
    el("tbody", {}, ...OV.files.map((f) => el("tr", {}, el("td", { class: "mono" }, f.name), el("td", { class: "num" }, fmtBytes(f.bytes)), el("td", {}, FILE_NOTES[f.name] || (f.name.endsWith(".safetensors") ? "weights" : "")))))),
    el("p", { class: "hint" }, `Downloaded from ${OV.path}, kept in the browser's cache.`));
  const bytes = OV.tensors.reduce((a, t) => a + t.bytes, 0), q = OV.config.quantization;
  $("#totals").replaceChildren(el("div", { class: "kv" },
    el("div", {}, "weights"), el("div", {}, `${fmtInt(OV.total_weights)} in ${OV.tensors.length} stored tensors`),
    el("div", {}, "stored"), el("div", {}, `${fmtBytes(bytes)} = ${fmt(bytes * 8 / OV.total_weights, 2)} bits per weight on average`),
    el("div", {}, "quantization"), el("div", {}, q ? `${q.bits}-bit codes, groups of ${q.group_size} weights sharing one scale and one bias (${q.mode || "affine"})` : "none"),
    el("div", {}, "tied embeddings"), el("div", {}, OV.dims.tied_embeddings ? "yes: embed_tokens is also the unembedding" : "no: separate lm_head")),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "kind"), el("th", { class: "num" }, "tensors"), el("th", { class: "num" }, "bytes"), el("th", { class: "num" }, "weights"))),
      el("tbody", {}, ...Object.entries(OV.kinds).map(([k, v]) => el("tr", {}, el("td", {}, k), el("td", { class: "num" }, v.tensors), el("td", { class: "num" }, fmtBytes(v.bytes)), el("td", { class: "num" }, fmtInt(v.weights)))))));
  const A = OV.adapter;
  $("#adapter")?.replaceChildren(A ? el("div", {},
    el("p", { class: "small" }, `${A.path}: trained by demo 19 on ${A.config.model}. Rank ${A.config.lora_parameters.rank}, scale ${A.config.lora_parameters.scale}, in the last ${A.config.num_layers} blocks: ${A.tensors.length} tensors, ${fmtInt(A.weights)} weights (${pct(A.weights / OV.total_weights)} of the model). Switch it on in the settings.`),
    el("table", {}, el("tbody", {}, ...A.tensors.filter((t) => t.name.includes(`layers.${OV.dims.blocks - 1}.`)).map((t) => el("tr", {}, el("td", { class: "mono" }, t.name), el("td", {}, `${t.shape.join(" × ")} ${t.dtype}`))))),
    el("p", { class: "hint" }, "For each adapted matrix W [out, in]: lora_a [in, r] and lora_b [r, out]; the layer computes x·Wᵀ + scale · (x·lora_a)·lora_b.")) : el("p", { class: "muted" }, "No adapter for this model."));
  const sel = $("#tensor-group");
  sel.append(el("option", { value: "outside" }, "outside the blocks"), ...Array.from({ length: OV.dims.blocks }, (_, b) => el("option", { value: b }, `block ${b}`)), el("option", { value: "all" }, "all tensors"));
  sel.value = "0"; sel.onchange = renderTensors; renderTensors();
  for (const b of document.querySelectorAll("#weights-view button")) b.onclick = () => weightsView(b.dataset.v);
  renderLayers();
}
function weightsView(v) {
  for (const b of document.querySelectorAll("#weights-view button")) b.classList.toggle("on", b.dataset.v === v);
  $("#layers-view").style.display = v === "layers" ? "" : "none";
  $("#tensors-view").style.display = v === "tensors" ? "" : "none";
}
// the tensors added up per layer: the embedding, each block, the final norm (and lm_head if the
// model has its own); within a block, what attention, the feed-forward part and the norms take
const PARTS = [["attention", "#2f5d8a"], ["feed-forward", "#c2410c"], ["norms", "#9a9a94"]];
function layerRows() {
  const re = /^model\.layers\.(\d+)\.(.+)$/, rows = new Map();
  const row = (key, name) => { if (!rows.has(key)) rows.set(key, { key, name, tensors: 0, weights: 0, bytes: 0, parts: { attention: 0, "feed-forward": 0, norms: 0 }, lora: 0 }); return rows.get(key); };
  for (const t of OV.tensors) {
    const m = re.exec(t.name);
    let r;
    if (m) {
      r = row(`b${m[1]}`, `block ${m[1]}`); r.block = +m[1];
      r.parts[m[2].startsWith("self_attn") ? "attention" : m[2].startsWith("mlp") ? "feed-forward" : "norms"] += t.bytes;
    } else { const base = t.name.replace(/\.(weight|scales|biases)$/, ""); r = row(base, base.replace(/^model\./, "")); }
    r.tensors++; r.weights += t.count; r.bytes += t.bytes;
  }
  for (const t of OV.adapter?.tensors || []) { const m = /layers\.(\d+)\./.exec(t.name); const r = m && rows.get(`b${m[1]}`); if (r) r.lora += t.shape.reduce((a, b) => a * b, 1); }
  const all = [...rows.values()], first = all.filter((r) => r.block == null && /embed/.test(r.key));
  return [...first, ...all.filter((r) => r.block != null).sort((a, b) => a.block - b.block), ...all.filter((r) => r.block == null && !first.includes(r))];
}
function renderLayers() {
  const rows = layerRows(), total = rows.reduce((a, r) => a + r.bytes, 0), maxB = Math.max(...rows.map((r) => r.bytes));
  const tw = rows.reduce((a, r) => a + r.weights, 0), lora = !!OV.adapter;
  const blk = rows.filter((r) => r.block != null), emb = rows.find((r) => /embed/.test(r.key));
  const b0 = blk[0], same = blk.every((r) => r.bytes === b0.bytes);
  const stack = (r) => { const sum = PARTS.reduce((a, [k]) => a + r.parts[k], 0); return sum ? el("span", { class: "stack", title: PARTS.map(([k]) => `${k} ${pct(r.parts[k] / sum)} (${fmtBytes(r.parts[k])})`).join(", ") },
    ...PARTS.map(([k, c]) => el("span", { style: `width:${100 * r.parts[k] / sum}%;background:${c}` }))) : ""; };
  const open = (r) => { $("#tensor-group").value = r.block != null ? String(r.block) : "outside"; renderTensors(); weightsView("tensors"); };
  const ffShare = b0 ? b0.parts["feed-forward"] / b0.bytes : 0, attShare = b0 ? b0.parts.attention / b0.bytes : 0;
  $("#layers").replaceChildren(
    el("p", { class: "hint" }, `What the ${OV.tensors.length} stored tensors add up to per layer (a quantized matrix counts with its scales and biases). Click a layer for its tensors.`),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "layer"), el("th", { class: "num" }, "tensors"), el("th", { class: "num" }, "weights"), el("th", { class: "num" }, "stored"),
      el("th", {}, "share of the weights"), el("th", { title: "attention (blue), feed-forward (red), norms (grey), by bytes" }, "inside the block: % attention / feed-forward"), lora ? el("th", { class: "num", title: "weights demo 19's LoRA adapter adds (lora_a and lora_b)" }, "LoRA adds") : null)),
      el("tbody", {}, ...rows.map((r) => el("tr", { class: "click", onclick: () => open(r) },
        el("td", { class: "mono" }, r.name), el("td", { class: "num" }, r.tensors), el("td", { class: "num" }, fmtInt(r.weights)), el("td", { class: "num" }, fmtBytes(r.bytes)),
        el("td", { style: "white-space:nowrap" }, bar(r.bytes, maxB, "", 110), " ", el("span", { class: "small muted" }, pct(r.bytes / total))),
        el("td", { style: "white-space:nowrap" }, r.block != null ? [stack(r), " ", el("span", { class: "small muted" }, `${Math.round(100 * r.parts.attention / r.bytes)} / ${Math.round(100 * r.parts["feed-forward"] / r.bytes)}`)] : ""),
        lora ? el("td", { class: "num" }, r.lora ? fmtInt(r.lora) : "") : null)),
        el("tr", { class: "total" }, el("td", {}, "total"), el("td", { class: "num" }, OV.tensors.length), el("td", { class: "num" }, fmtInt(tw)), el("td", { class: "num" }, fmtBytes(total)), el("td", {}, ""), el("td", {}, ""), lora ? el("td", { class: "num" }, fmtInt(OV.adapter.weights)) : null))),
    el("p", { class: "hint" }, (same ? `All ${blk.length} blocks have the same tensors with the same shapes, so they are the same size (${fmtBytes(b0.bytes)}, ${pct(b0.bytes / total)} of the weights each); what differs between them is the values. ` : "") +
      (b0 ? `In a block, the feed-forward part takes ${pct(ffShare)} and attention ${pct(attShare)}${OV.moe ? ` (the feed-forward part is ${OV.dims.experts} experts, of which ${OV.dims.experts_per_token} are used per token)` : ""}. ` : "") +
      (emb && b0 ? `The embedding (${OV.dims.vocab.toLocaleString("en-US")} rows of ${OV.dims.width}) is as large as ${fmt(emb.bytes / b0.bytes, 1)} blocks${OV.dims.tied_embeddings ? "; it is also the unembedding, so the file stores it once" : ""}.` : "")));
}
function renderTensors() {
  const g = $("#tensor-group").value, re = /layers\.(\d+)\./;
  const list = OV.tensors.filter((t) => { const m = re.exec(t.name); return g === "all" || (g === "outside" ? !m : m && m[1] === g); });
  $("#tensors").replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "name"), el("th", {}, "stored as"), el("th", {}, "weights matrix"), el("th", { class: "num" }, "weights"), el("th", { class: "num" }, "bytes"))),
    el("tbody", {}, ...list.slice(0, 400).map((t) => el("tr", { class: "click", onclick: () => showTensor(t.name) },
      el("td", { class: "mono" }, t.name), el("td", {}, `${t.dtype} [${t.shape.join(", ")}]`), el("td", {}, t.role === "weights" ? `[${t.logical_shape.join(", ")}]${t.bits ? ` × ${t.bits} bits` : ""}` : el("span", { class: "muted" }, t.role)),
      el("td", { class: "num" }, t.count ? fmtInt(t.count) : ""), el("td", { class: "num" }, fmtBytes(t.bytes)))))));
}
async function showTensor(name) {
  const box = $("#tensor-detail"); box.replaceChildren(el("p", { class: "muted" }, `loading ${name}…`));
  const base = name.replace(/\.(scales|biases)$/, ".weight");
  let D; try { D = await get(`/api/tensor?name=${encodeURIComponent(base)}`); } catch (e) { box.replaceChildren(el("p", { class: "err" }, e.message)); return; }
  const kids = [el("h2", { class: "mono" }, base)];
  if (D.note) kids.push(el("p", { class: "hint" }, D.note));
  if (D.quant) {
    const q = D.quant, st = q.stored, dec = D.decode;
    kids.push(el("p", { class: "small" }, `A ${q.bits}-bit quantized matrix of ${D.shape[0]} × ${fmtInt(D.shape[1])} weights, stored as three tensors:`),
      el("table", {}, el("tbody", {},
        el("tr", {}, el("td", { class: "mono" }, "weight"), el("td", {}, `${st.weight[1]} [${st.weight[0].join(", ")}]`), el("td", {}, `each 32-bit word packs ${q.per_word} codes of ${q.bits} bits (numbers 0–${(1 << q.bits) - 1})`)),
        el("tr", {}, el("td", { class: "mono" }, "scales"), el("td", {}, `${st.scales[1]} [${st.scales[0].join(", ")}]`), el("td", {}, `one per group of ${q.group_size} weights`)),
        st.biases ? el("tr", {}, el("td", { class: "mono" }, "biases"), el("td", {}, `${st.biases[1]} [${st.biases[0].join(", ")}]`), el("td", {}, "one per group")) : null)),
      el("h3", {}, "Decoding the first word by hand"),
      el("p", { class: "small" }, `Word 0 of row 0 is `, el("code", {}, `0x${dec.word_hex}`), `. Its ${q.per_word} codes, lowest bits first: `, el("code", {}, dec.codes.join(", ")),
        `. The group's scale is ${fmt(dec.scale, 5)} and its bias ${fmt(dec.bias, 5)}; weight = scale × code + bias:`),
      el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "code"), ...dec.codes.map((c) => el("th", { class: "num" }, c)))),
        el("tbody", {}, el("tr", {}, el("td", {}, "by hand"), ...dec.by_hand.map((v) => el("td", { class: "num" }, fmt(v, 4)))),
          el("tr", {}, el("td", {}, "mx.dequantize"), ...dec.mlx_dequantize.map((v) => el("td", { class: "num" }, fmt(v, 4)))))),
      el("p", { class: "hint" }, `So a weight can take only ${1 << q.bits} different values within its group of ${q.group_size}: that is the loss of precision quantization accepts.`),
      el("h3", {}, "How often each code is used"), codeBars(D.code_counts));
  } else kids.push(el("p", { class: "small" }, `${D.dtype} [${D.shape.join(", ")}]: stored as plain numbers.`));
  if (D.bf16) kids.push(el("h3", {}, "How bfloat16 stores a number"),
    el("p", { class: "small" }, "16 bits: a sign bit (red), 8 exponent bits (blue) and 7 fraction bits (green); value = ±2^(exponent − 127) × (1 + fraction/128). " +
      "It is the top half of a 32-bit float, which keeps the float's range but only 2 to 3 significant digits; this page turns each weight back into a 32-bit float by appending 16 zero bits."),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "value"), el("th", {}, "hex"), el("th", {}, "bits"), el("th", {}, "sign"), el("th", { class: "num" }, "exponent"), el("th", { class: "num" }, "fraction"), el("th", {}, "by hand"))),
      el("tbody", {}, ...D.bf16.map((b) => el("tr", {}, el("td", { class: "num" }, fmt(b.value, 6)), el("td", { class: "mono" }, b.hex),
        el("td", { class: "bits" }, el("span", { class: "s" }, b.bits[0]), " ", el("span", { class: "e" }, b.bits.slice(1, 9)), " ", el("span", { class: "f" }, b.bits.slice(9))),
        el("td", {}, b.sign ? "−" : "+"), el("td", { class: "num" }, `${b.exponent} (2^${b.exponent - 127})`), el("td", { class: "num" }, `${b.fraction}/128`),
        el("td", { class: "num" }, b.exponent === 0 ? "0 (or tiny)" : fmt((b.sign ? -1 : 1) * 2 ** (b.exponent - 127) * (1 + b.fraction / 128), 6)))))));
  kids.push(el("h3", {}, "First values"), el("table", {}, el("tbody", {}, ...D.first.map((r, i) => el("tr", {}, el("td", { class: "muted" }, `row ${i}`), ...r.map((v) => el("td", { class: "num" }, fmt(v, 4))))))),
    el("h3", {}, "Distribution of the values"), histogram(D.hist),
    el("p", { class: "hint" }, `mean ${fmt(D.stats.mean, 5)}, standard deviation ${fmt(D.stats.std, 5)}, from ${fmt(D.stats.min, 3)} to ${fmt(D.stats.max, 3)}` + (D.sampled_rows ? ` (from ${D.sampled_rows} evenly spaced rows)` : "")),
    el("h3", {}, "The matrix as a picture (|value|, darker = larger)"), matrixImage(D.image),
    el("p", { class: "hint" }, `Each pixel is the mean |value| of a block of ${D.image.block[0]} × ${D.image.block[1]} weights; rows top to bottom, columns left to right.`));
  box.replaceChildren(...kids);
}
function histogram(h) {
  const W = 420, H = 90, m = Math.max(...h.counts), bw = W / h.counts.length;
  return el("div", { html: `<svg viewBox="0 0 ${W} ${H + 14}" width="100%" style="max-width:${W}px">${h.counts.map((c, i) => `<rect x="${i * bw}" y="${H - H * c / m}" width="${bw - 1}" height="${H * c / m}" fill="#2f5d8a"/>`).join("")}` +
    `<text x="0" y="${H + 12}" font-size="10">${fmt(h.lo, 3)}</text><text x="${W}" y="${H + 12}" font-size="10" text-anchor="end">${fmt(h.hi, 3)}</text></svg>` });
}
function codeBars(c) {
  const W = 320, H = 60, m = Math.max(...c), bw = W / c.length;
  return el("div", { html: `<svg viewBox="0 0 ${W} ${H + 14}" width="100%" style="max-width:${W}px">${c.map((v, i) => `<rect x="${i * bw}" y="${H - H * v / m}" width="${bw - 2}" height="${H * v / m}" fill="#c2410c"/><text x="${i * bw + bw / 2}" y="${H + 12}" font-size="9" text-anchor="middle">${i}</text>`).join("")}</svg>` });
}
function matrixImage(im) {
  const u = bytesOf(im.data), c = el("canvas", { width: im.cols, height: im.rows, style: `width:${Math.min(512, im.cols * 2)}px;border:1px solid #ddd` });
  const ctx = c.getContext("2d"), img = ctx.createImageData(im.cols, im.rows);
  for (let i = 0; i < u.length; i++) { const v = 255 - u[i]; img.data.set([v, v, Math.min(255, v + 20), 255], 4 * i); }
  ctx.putImageData(img, 0, 0); return c;
}

// ---------- tokenizer ----------
function buildTokenizer() {
  $("#specials").replaceChildren(...OV.special_tokens.map((t) => el("span", { class: "chip special", title: `id ${t.id}` }, t.text, el("small", {}, t.id))));
  $("#template").textContent = OV.chat_template || "(none)";
  let timer = null;
  const run = async () => {
    const text = $("#tok-input").value;
    if (!text) { $("#tok-out").replaceChildren(); return; }
    const r = await post("/api/tokenize", { text });
    $("#tok-out").replaceChildren(...r.tokens.map((t) => el("span", { class: `chip ${t.special ? "special" : ""}`, title: `id ${t.id}\npiece ${t.piece}\nbytes ${t.bytes}`, onclick: () => showToken(t.id) }, vis(t.text), el("small", {}, t.id))));
    $("#tok-count").textContent = `${r.tokens.length} tokens for ${text.length} characters (${fmt(text.length / r.tokens.length, 2)} characters per token). A dot is a space: most tokens carry the space before a word.`;
  };
  $("#tok-input").oninput = () => { clearTimeout(timer); timer = setTimeout(run, 250); };
  run();
}
async function showToken(id) {
  const box = $("#token-detail"); box.replaceChildren(el("p", { class: "muted" }, "loading…"));
  const r = await post("/api/token", { id });
  const t = r.token;
  box.replaceChildren(el("h2", {}, "Token ", tok(t)),
    el("div", { class: "kv" }, el("div", {}, "id"), el("div", {}, t.id), el("div", {}, "piece"), el("div", { class: "mono" }, t.piece),
      el("div", {}, "bytes"), el("div", { class: "mono" }, t.bytes), el("div", {}, "text"), el("div", {}, JSON.stringify(t.text))),
    el("p", { class: "hint" }, "The piece is how the tokenizer writes it: byte-level BPE shows a space as Ġ and a newline as Ċ."),
    el("h3", {}, `Its row of embed_tokens: ${OV.dims.width} numbers, size ${fmt(r.norm, 3)}`), strip(f16(r.row)),
    el("h3", {}, "The tokens whose rows point in the most similar direction (cosine similarity)"),
    el("table", {}, el("tbody", {}, ...r.neighbours.map((n) => el("tr", { class: "click", onclick: () => showToken(n.id) }, el("td", {}, tok(n)), el("td", { class: "num" }, n.id), el("td", { class: "num" }, fmt(n.similarity, 3)))))));
}
