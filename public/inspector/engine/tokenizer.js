// Demo 27: the tokenizer, written out: GPT-2's byte-level BPE, as SmolLM2's tokenizer.json
// describes it. Runs in the browser and in Node (no dependencies).
//
// Text -> tokens:
//   1. special tokens written in the text (<|im_start|> ...) become their own ids;
//   2. the rest is split into pieces: every digit on its own (the "Digits" pre-tokenizer), then
//      GPT-2's pattern (words with their leading space, numbers, punctuation, runs of spaces);
//   3. each piece is turned into UTF-8 bytes, each byte written as one printable character
//      (a space is "Ġ", a newline "Ċ"), and pairs of symbols are merged in the order of the
//      merge list (merges.txt) until no listed pair is left; the symbols are the tokens.

const GPT2_PATTERN = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const DIGIT = /\p{N}/u;

// GPT-2's table: every byte as a printable character; bytes that print already keep their own
export const BYTE_TO_CHAR = (() => {
  const bs = [];
  for (let b = 0x21; b <= 0x7e; b++) bs.push(b);
  for (let b = 0xa1; b <= 0xac; b++) bs.push(b);
  for (let b = 0xae; b <= 0xff; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  const out = new Array(256);
  bs.forEach((b, i) => { out[b] = String.fromCodePoint(cs[i]); });
  return out;
})();
export const CHAR_TO_BYTE = new Map(BYTE_TO_CHAR.map((c, b) => [c, b]));

const utf8 = new TextEncoder();
const fromUtf8 = new TextDecoder("utf-8");     // invalid sequences become U+FFFD, as in Rust's from_utf8_lossy

const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export class Tokenizer {
  /** tj: tokenizer.json; cfg: tokenizer_config.json */
  constructor(tj, cfg = {}) {
    const m = tj.model;
    if (m.type !== "BPE") throw new Error(`not a BPE tokenizer: ${m.type}`);
    this.vocab = new Map(Object.entries(m.vocab));
    this.pieces = [];
    for (const [p, id] of this.vocab) this.pieces[id] = p;
    this.ranks = new Map();
    m.merges.forEach((mg, r) => this.ranks.set(Array.isArray(mg) ? mg.join(" ") : mg, r));
    this.added = (tj.added_tokens || []).map((a) => ({ id: a.id, content: a.content, special: !!a.special }));
    for (const a of this.added) this.pieces[a.id] = a.content;
    this.addedId = new Map(this.added.map((a) => [a.content, a.id]));
    this.special = new Set(this.added.filter((a) => a.special).map((a) => a.id));
    const sorted = this.added.map((a) => a.content).sort((a, b) => b.length - a.length);
    this.addedRe = sorted.length ? new RegExp(sorted.map(escapeRe).join("|"), "g") : null;
    this.chatTemplate = cfg.chat_template || null;
    this.eosToken = cfg.eos_token || null;
    this.cache = new Map();
    this.size = this.pieces.length;
  }

  /** Text to token ids; special tokens written in the text count as those tokens. */
  encode(text) {
    const ids = [];
    if (!this.addedRe) return this.encodeOrdinary(text, ids);
    let last = 0;
    for (const m of text.matchAll(this.addedRe)) {
      if (m.index > last) this.encodeOrdinary(text.slice(last, m.index), ids);
      ids.push(this.addedId.get(m[0]));
      last = m.index + m[0].length;
    }
    if (last < text.length) this.encodeOrdinary(text.slice(last), ids);
    return ids;
  }

  /** The pieces before BPE: digits one by one, the rest by GPT-2's pattern. */
  pretokenize(text) {
    const out = [];
    let run = "";
    const flush = () => { if (run) { for (const m of run.matchAll(GPT2_PATTERN)) out.push(m[0]); run = ""; } };
    for (const ch of text) {
      if (DIGIT.test(ch)) { flush(); out.push(ch); } else run += ch;
    }
    flush();
    return out;
  }

  encodeOrdinary(text, ids = []) {
    for (const piece of this.pretokenize(text)) {
      let word = "";
      for (const b of utf8.encode(piece)) word += BYTE_TO_CHAR[b];
      for (const sym of this.bpe(word)) {
        const id = this.vocab.get(sym);
        if (id === undefined) throw new Error(`no token for ${JSON.stringify(sym)}`);
        ids.push(id);
      }
    }
    return ids;
  }

  /** Merge pairs of symbols, the pair listed earliest first, until none is listed. */
  bpe(word) {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let syms = Array.from(word);
    while (syms.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = this.ranks.get(syms[i] + " " + syms[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = syms[best], b = syms[best + 1], merged = [];
      for (let i = 0; i < syms.length; i++) {      // every occurrence of the pair, left to right
        if (i < syms.length - 1 && syms[i] === a && syms[i + 1] === b) { merged.push(a + b); i++; } else merged.push(syms[i]);
      }
      syms = merged;
    }
    if (this.cache.size < 50000) this.cache.set(word, syms);
    return syms;
  }

  /** The bytes a token stands for (a special token: its text). */
  tokenBytes(id) {
    const p = this.pieces[id];
    if (p === undefined) return new Uint8Array();
    if (this.addedId.has(p)) return utf8.encode(p);
    const out = new Uint8Array(p.length);
    let n = 0;
    for (const ch of p) {
      const b = CHAR_TO_BYTE.get(ch);
      if (b === undefined) return utf8.encode(p);
      out[n++] = b;
    }
    return out.subarray(0, n);
  }

  decode(ids) {
    const parts = ids.map((i) => this.tokenBytes(i));
    const all = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
    let o = 0;
    for (const p of parts) { all.set(p, o); o += p.length; }
    return fromUtf8.decode(all);
  }

  /** What the page shows per token: id, the vocabulary's piece, its bytes, its text. */
  tokenList(ids) {
    return ids.map((id) => {
      const sp = this.special.has(id);
      const raw = this.tokenBytes(id);
      return {
        id, piece: this.pieces[id] ?? `[${id}]`, special: sp,
        bytes: Array.from(raw, (b) => b.toString(16).padStart(2, "0")).join(" "),
        text: sp ? this.pieces[id] : fromUtf8.decode(raw),
      };
    });
  }

  /** The chat template, written out for SmolLM2's (ChatML, with a default system message when
   *  the first message is not one); add_generation_prompt is always on. */
  render(messages) {
    let text = "";
    messages.forEach((m, i) => {
      if (i === 0 && messages[0].role !== "system") {
        text += "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n";
      }
      text += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
    });
    text += "<|im_start|>assistant\n";
    return { text, ids: this.encode(text) };
  }
}
