// Reading a passage aloud, on the page's side: the voices, the passage cut into sentences, the
// queue and the playback. The speech is made in ./worker.ts, one sentence at a time, while the
// sentences before it play.
import type { FromTts, ToTts, Voice } from "./protocol";

export interface VoiceInfo {
  key: string;
  label: string;
  local: boolean; // served by the dev server from this computer, never part of the site
  voice: Voice;
}

/** A voice file: { label, text, T, codes } with codes [8][T] as little-endian int16 in base64. */
function parseVoice(j: { label: string; text: string; T: number; codes: string }): Voice & { label: string } {
  const bytes = Uint8Array.from(atob(j.codes), (c) => c.charCodeAt(0));
  const codes = Int32Array.from(new Int16Array(bytes.buffer));
  if (codes.length !== 8 * j.T) throw new Error("voice file: codes do not match T");
  return { label: j.label, text: j.text, T: j.T, codes };
}

/** The site's voices (voices/index.json: the narrators, voices the model invented), and the dev
 *  server's local ones if it has any (see vite.config.ts). */
export async function loadVoices(base: string): Promise<VoiceInfo[]> {
  const get = async (u: string) => {
    const r = await fetch(u);
    return r.ok && r.headers.get("content-type")?.includes("json") ? r.json() : null;
  };
  const out: VoiceInfo[] = [];
  const site = ((await get(`${base}voices/index.json`)) ?? []) as { key: string; label: string; file: string }[];
  for (const s of site) {
    const v = await get(`${base}voices/${s.file}`);
    if (v) out.push({ key: s.key, label: `${s.label} (invented voice)`, local: false, voice: parseVoice(v) });
  }
  const local = ((await get(`${base}local-voices/index.json`).catch(() => null)) ?? []) as { key: string }[];
  for (const { key } of local) {
    const v = await get(`${base}local-voices/${key}.voice.json`);
    if (v) out.push({ key: `local:${key}`, label: `${v.label} (this computer only)`, local: true, voice: parseVoice(v) });
  }
  return out;
}

// ---- numbers as words (OmniVoice misreads digits: "538" came out as "508") -------------------

const ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
  "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
function below1000(n: number): string {
  const h = Math.floor(n / 100), r = n % 100;
  const rest = r < 20 ? ONES[r] : TENS[Math.floor(r / 10)] + (r % 10 ? `-${ONES[r % 10]}` : "");
  return h ? `${ONES[h]} hundred${r ? ` and ${rest}` : ""}` : rest;
}
export function numberWords(n: number): string {
  if (n >= 1e9) return String(n);
  const parts: string[] = [];
  for (const [size, name] of [[1e6, "million"], [1e3, "thousand"]] as const) {
    if (n >= size) {
      parts.push(`${below1000(Math.floor(n / size))} ${name}`);
      n %= size;
    }
  }
  if (n || !parts.length) parts.push(parts.length && n < 100 ? `and ${below1000(n)}` : below1000(n));
  return parts.join(" ");
}
// A year from 1100 to 1999 after "in" or "year" as a year ("in 1453": fourteen fifty-three); every other whole
// number as a number. Not references: "23:4", "3.14", "iv. 12.3" stay as they are.
function spokenNumbers(text: string): string {
  return text.replace(/(\bin |\byear )?(?<![\d][.:])\b(\d{1,3}(?:,\d{3})+|\d+)\b(?![.,:]\d)/gi, (_all, pre: string | undefined, num: string) => {
    const n = Number(num.replace(/,/g, ""));
    if (pre && !num.includes(",") && n >= 1100 && n <= 1999 && n % 100) return `${pre}${below1000(Math.floor(n / 100))} ${below1000(n % 100)}`;
    return `${pre ?? ""}${numberWords(n)}`;
  });
}

// ---- what is not read as written ----------------------------------------------------------------

// A Bible reference in brackets, as citations in the texts give them: "(St. Matt. xviii. 2)", "(2 Cor. vi. 16;
// vii. 1)", "(John 3:16)". Spoken, they are noise ("Matt. xviii. two"); the passage on screen still has them.
const BOOK = String.raw`(?:St\. )?(?:[1-3] )?[A-Z][a-z]{1,11}\.?`;
const PLACE = String.raw`(?:[ivxlc]+\. \d+|\d+:\d+)(?:[,–-] ?\d+)*`;
const REFERENCE = new RegExp(String.raw` ?\((?:(?:see|cf\.|comp\.) )?${BOOK} ${PLACE}(?:[;,] (?:${BOOK} )?${PLACE})*\.?\)`, "g");

/** The text as it should be spoken: no bracketed references; "30–100" as "30 to 100"; then numbers as words. */
function spoken(text: string): string {
  // square brackets (the translators' added words, the editor's dates) are not said; left in, an
  // opening one made the model drop or garble the words after it ("[a.d. 260.")
  // "a.d." and "b.c." in capitals: in lower case, after a full stop, it was read as the article "a"
  const s = text.replace(REFERENCE, "").replace(/[[\]]/g, "").replace(/\b([ab])\.([dc])\./g, (_m, a: string, b: string) => `${a.toUpperCase()}.${b.toUpperCase()}.`)
    .replace(/(\d)\s?[–-]\s?(?=\d)/g, "$1 to ");
  return spokenNumbers(s);
}

// ---- sentences --------------------------------------------------------------------------------

// A full stop after these is not a sentence end: "B. C.", "cf.", "Mr.", "ch. 12"
const ABBREV = /(?:\b[A-Z]|\b(?:cf|viz|vol|ch|chap|pp?|ver|vs|etc|i\.e|e\.g|Mr|Mrs|Dr|St|Ps|Lib|Ep|Hom|Or|Jn|Mt|Mk|Lk|Gen|Ex|Rom|Cor|Matt|Isa))\.$/;
const MAX_SECONDS = 14; // a piece's estimated speech: longer clips lost the voice (likeness 0.65-0.71 at 21-24 s)
const FIRST_SECONDS = 6; // the first piece is short, so that the first sound comes sooner
const MIN_CHARS = 30; // shorter pieces join the next one

/** The voice's pace in characters a second, from its own text and length (25 tokens a second). */
export const pace = (v: Voice) => v.text.length / (v.T / 25);

// The clause breaks (", " "; " ": " "— ") in s up to `limit`, at least 25 characters from either end
function clauseBreaks(s: string, limit: number): number[] {
  return [...s.matchAll(/[,;:—] /g)].map((m) => m.index!).filter((i) => i >= 25 && s.length - i >= 25 && i <= limit);
}
const nearest = (xs: number[], at: number) => xs.reduce((b, i) => (b < 0 || Math.abs(i - at) < Math.abs(b - at) ? i : b), -1);

/** The passage as pieces to speak: sentences, long ones cut at a clause, short ones joined;
 *  numbers written out. `charsPerSecond`: the voice's pace, which sets how long a piece may be. */
export function sentences(text: string, charsPerSecond = 15): string[] {
  const maxChars = Math.max(80, Math.min(260, Math.round(charsPerSecond * MAX_SECONDS)));
  const firstChars = Math.max(60, Math.round(charsPerSecond * FIRST_SECONDS));
  const words = spoken(text.replace(/\s+/g, " ").trim()).split(" ");
  const out: string[] = [];
  let cur = "";
  for (let i = 0; i < words.length; i++) {
    cur = cur ? `${cur} ${words[i]}` : words[i];
    const next = words[i + 1];
    const ends = /[.!?]["'’”)\]]*$/.test(words[i]) && !ABBREV.test(words[i].replace(/["'’”)\]]+$/, ""));
    if (!next || (ends && /^["'‘“(\[]?[A-Z0-9]/.test(next))) {
      out.push(cur);
      cur = "";
    }
  }
  const cut: string[] = [];
  for (const [k, s] of out.entries()) {
    let rest = s;
    if (k === 0 && rest.length > firstChars) {
      // the first piece: up to the last clause break within firstChars, else the first one
      const near = clauseBreaks(rest, firstChars), all = clauseBreaks(rest, maxChars);
      const at = near.length ? near[near.length - 1] : all.length ? all[0] : -1;
      if (at > 0) {
        cut.push(rest.slice(0, at + 1).trim());
        rest = rest.slice(at + 1).trim();
      }
    }
    while (rest.length > maxChars) {
      // the clause break nearest the middle (within maxChars), else the last space before both
      const mid = rest.length / 2;
      let at = nearest(clauseBreaks(rest, maxChars), mid);
      if (at < 0) at = rest.lastIndexOf(" ", Math.min(maxChars, Math.round(mid)));
      if (at <= 0) break;
      cut.push(rest.slice(0, at + 1).trim());
      rest = rest.slice(at + 1).trim();
    }
    cut.push(rest);
  }
  const joined: string[] = [];
  for (const s of cut) {
    const last = joined.length - 1;
    // a short piece joins the next, unless that makes the first piece long again
    if (last >= 0 && joined[last].length < MIN_CHARS && (last > 0 || joined[last].length + s.length <= firstChars)) joined[last] += ` ${s}`;
    else joined.push(s);
  }
  if (joined.length > 1 && joined[joined.length - 1].length < MIN_CHARS) joined[joined.length - 2] += ` ${joined.pop()}`;
  return joined;
}

// ---- reading ----------------------------------------------------------------------------------

export interface Piece {
  text: string;
  askedAt: number;
  readyAt?: number; // performance.now() when its audio arrived
  playsAt?: number; // performance.now() when it starts to play
  seconds?: number;
  ms?: number; // time to make it
  pcm?: Float32Array; // kept only with ?test
}

type Listener = (state: { reading: string | null; error?: string }) => void;
const GAP = 0.25; // seconds between sentences
const KEEP_AUDIO = typeof location !== "undefined" && new URLSearchParams(location.search).has("test");

export class Reader {
  private worker: Worker | null = null;
  private loaded: Promise<void> | null = null;
  private ctx: AudioContext | null = null;
  private sources: AudioBufferSourceNode[] = [];
  private playEnd = 0;
  private nextId = 1;
  private pieces = new Map<number, Piece>();
  private remaining = 0;
  reading: string | null = null; // the passage being read
  last: Piece[] = []; // the pieces of the passage read last, for the timings (and the tests)
  onState: Listener = () => {};
  onProgress: (loaded: number, total: number, text: string) => void = () => {};

  private start(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
      this.worker.onmessage = ({ data }: MessageEvent<FromTts>) => this.handle(data);
    }
    return this.worker;
  }
  private send(msg: ToTts) {
    this.start().postMessage(msg);
  }

  /** Whether the voice model is stored in this browser (then loading downloads nothing). */
  isStored(): Promise<boolean> {
    return new Promise((resolve) => {
      this.onStored = resolve;
      this.send({ type: "check" });
    });
  }
  private onStored: (s: boolean) => void = () => {};

  /** Download (if needed) and load the voice model. */
  load(): Promise<void> {
    this.loaded ??= new Promise<void>((resolve, reject) => {
      this.onLoaded = (err) => (err ? reject(new Error(err)) : resolve());
      this.send({ type: "load" });
    }).catch((e: Error) => {
      this.loaded = null;
      this.worker?.terminate(); // its half-done download is kept on disk and continued next time
      this.worker = null;
      throw e;
    });
    return this.loaded;
  }
  private onLoaded: (err?: string) => void = () => {};

  /** Ends a download in progress; what was downloaded is kept. */
  cancelLoad() {
    this.onLoaded("cancelled");
  }

  /** The audio context, created on a click (browsers allow sound after one). */
  unlock() {
    this.ctx ??= new AudioContext({ sampleRate: 24000 });
    if (this.ctx.state === "suspended") void this.ctx.resume();
  }

  async read(passage: string, text: string, voice: Voice) {
    this.stop();
    this.unlock();
    await this.load();
    this.reading = passage;
    this.onState({ reading: passage });
    const list = sentences(text, pace(voice));
    this.last = [];
    this.remaining = list.length;
    for (const s of list) {
      const id = this.nextId++;
      const p: Piece = { text: s, askedAt: performance.now() };
      this.pieces.set(id, p);
      this.last.push(p);
      this.send({ type: "speak", id, text: s, voice: { ...voice, codes: voice.codes.slice() } });
    }
  }

  stop() {
    if (this.worker) this.send({ type: "stop" });
    for (const s of this.sources) {
      s.onended = null;
      try {
        s.stop();
      } catch {
        /* not started */
      }
    }
    this.sources = [];
    this.pieces.clear();
    this.playEnd = 0;
    if (this.reading) {
      this.reading = null;
      this.onState({ reading: null });
    }
  }

  private handle(d: FromTts) {
    if (d.type === "stored") this.onStored(d.stored);
    else if (d.type === "progress") this.onProgress(d.loaded, d.total, d.text);
    else if (d.type === "ready") this.onLoaded();
    else if (d.type === "error" && d.id === undefined) this.onLoaded(d.message);
    else if (d.type === "error") {
      this.stop();
      this.onState({ reading: null, error: d.message });
    } else if (d.type === "audio") this.play(d.id, d.pcm, d.sampleRate, d.ms);
  }

  private play(id: number, pcm: Float32Array, sampleRate: number, ms: number) {
    const p = this.pieces.get(id);
    if (!p || !this.ctx) return; // stopped
    this.pieces.delete(id);
    const ctx = this.ctx;
    const buf = ctx.createBuffer(1, pcm.length, sampleRate);
    buf.copyToChannel(pcm as Float32Array<ArrayBuffer>, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const at = Math.max(ctx.currentTime + 0.05, this.playEnd);
    src.start(at);
    this.playEnd = at + buf.duration + GAP;
    this.sources.push(src);
    const now = performance.now();
    Object.assign(p, { readyAt: now, playsAt: now + (at - ctx.currentTime) * 1000, seconds: buf.duration, ms });
    if (KEEP_AUDIO) p.pcm = pcm;
    src.onended = () => {
      this.sources = this.sources.filter((s) => s !== src);
      if (--this.remaining === 0 && this.reading) {
        this.reading = null;
        this.onState({ reading: null });
      }
    };
  }
}
