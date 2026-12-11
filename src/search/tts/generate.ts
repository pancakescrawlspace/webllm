// OmniVoice text-to-speech on VocoLoco's WebGPU engine: one sentence in a given voice.
//
// How OmniVoice makes speech: it decides the length of the audio first (T positions of audio
// tokens, 25 a second, 8 codebooks each), starts with all of them masked and fills them in over
// a fixed number of steps; each step is one pass of the model over the whole prompt
// [style | text | the voice's tokens | T masked positions], and commits the masked positions it
// is most sure of. The text is the voice's own transcript followed by the new sentence.
//
// The prompt layout, the unmasking loop, the length estimate, the schedule and the trimming are
// adapted from VocoLoco (https://github.com/Magkino/vocoloco_tts, commit 7fa8601, Apache License
// 2.0: workers/tts-worker.js, duration-estimator.js, workers/unmask-schedule.js,
// audio-postprocess.js), which ports them from OmniVoice (Copyright 2026 Xiaomi Corp., Apache
// License 2.0).
import type { OmniVoiceEngine } from "@vocoloco/engine/omnivoice";
import type { AudioDecoder } from "@vocoloco/engine/audio-decoder";
import type { Qwen2Tokenizer } from "@vocoloco/engine/qwen2-tokenizer";
import type { Voice } from "./protocol";

export interface Model {
  engine: OmniVoiceEngine;
  decoder: AudioDecoder;
  tok: Qwen2Tokenizer;
  cfg: { num_audio_codebook: number; audio_mask_id: number; sampling_rate: number };
}

// OmniVoice's settings, but 16 steps instead of 32: as good in tests of this page's voices, at
// half the time (8 steps garbled words)
const NUM_STEP = 16;
const GUIDANCE = 2.0;
const T_SHIFT = 0.1;
const LAYER_PENALTY = 5.0;
const POS_TEMP = 5.0;
const SHORT_TEXT_TOKENS = 100; // ~4 s: shorter texts get headroom (VocoLoco: they ran out of time mid-word)
const HEADROOM_TOKENS = 12; // ~0.5 s
const MAX_TOKENS = 700; // 28 s

export class Cancelled extends Error {}

// ---- the length: OmniVoice's estimate from the voice's speaking rate (weights per character) ----

const W = { latin: 1.0, punctuation: 0.5, space: 0.2, digit: 3.5, mark: 0.0, cjk: 3.0, other: 1.0 };
function charWeight(ch: string): number {
  const c = ch.codePointAt(0)!;
  if ((c >= 65 && c <= 90) || (c >= 97 && c <= 122)) return W.latin;
  if (c === 32) return W.space;
  if (/\p{M}/u.test(ch)) return W.mark;
  if (/[\p{P}\p{S}]/u.test(ch)) return W.punctuation;
  if (/\p{Z}/u.test(ch)) return W.space;
  if (/\p{N}/u.test(ch)) return W.digit;
  if (c >= 0x2e80 && c <= 0x9fff) return W.cjk;
  return W.other; // Latin with accents, Greek, Cyrillic: 1.0 in OmniVoice's table too
}
const weight = (s: string) => [...s].reduce((sum, ch) => sum + charWeight(ch), 0);

function estimateTokens(text: string, refText: string, refTokens: number): number {
  const est = weight(text) / (weight(refText) / refTokens);
  // OmniVoice: short texts are lengthened (below 50 tokens, towards 50)
  const boosted = est < 50 ? 50 * Math.pow(est / 50, 1 / 3) : est;
  return Math.max(1, Math.floor(boosted));
}

// OmniVoice's add_punctuation: a transcript must end in punctuation, or the model runs it into the new text
const END_PUNCTUATION = new Set(';:,.!?…)]}"\'“”‘’');
const endPunctuation = (t: string) => (t && !END_PUNCTUATION.has(t[t.length - 1]) ? t + "." : t);

// ---- the unmasking schedule: how many positions each step commits ----

function schedule(total: number, steps: number, shift: number): number[] {
  const t = Array.from({ length: steps + 1 }, (_, i) => (shift * (i / steps)) / (1 + (shift - 1) * (i / steps)));
  let rem = total;
  return Array.from({ length: steps }, (_, s) => {
    const n = s === steps - 1 ? rem : Math.min(Math.ceil(total * (t[s + 1] - t[s])), rem);
    rem -= n;
    return n;
  });
}

// ---- trimming: edge silence cut to 100 ms, faded (raised cosine), peak at -6 dB ----

function trim(pcm: Float32Array, sr: number): Float32Array {
  const frame = Math.round(sr / 100); // 10 ms
  const loud = (f: number) => {
    let s = 0;
    const a = f * frame, b = Math.min(pcm.length, a + frame);
    for (let i = a; i < b; i++) s += pcm[i] * pcm[i];
    return 10 * Math.log10(s / Math.max(1, b - a) + 1e-20) >= -50;
  };
  const n = Math.ceil(pcm.length / frame);
  let first = 0, last = n - 1;
  while (first < n && !loud(first)) first++;
  while (last > first && !loud(last)) last--;
  if (first >= n) return pcm;
  const keep = Math.round(sr / 10);
  const start = Math.max(0, first * frame - keep), end = Math.min(pcm.length, (last + 1) * frame + keep);
  const out = pcm.slice(start, end);
  const fin = Math.min(out.length >> 1, Math.max(sr / 100, first * frame - start));
  const fout = Math.min(out.length >> 1, Math.max(sr / 100, end - (last + 1) * frame));
  const gain = (i: number, m: number) => 0.5 - 0.5 * Math.cos((Math.PI * i) / m);
  for (let i = 0; i < fin; i++) out[i] *= gain(i, fin);
  for (let i = 0; i < fout; i++) out[out.length - 1 - i] *= gain(i, fout);
  let peak = 0;
  for (const x of out) peak = Math.max(peak, Math.abs(x));
  if (peak > 1e-6) for (let i = 0; i < out.length; i++) out[i] *= 0.5 / peak;
  return out;
}

// Gumbel noise picks which masked positions to commit
const gumbel = () => -Math.log(-Math.log(Math.random() + 1e-10) + 1e-10);

/** One sentence in a voice: 24 kHz audio. isCancelled() is asked between steps. */
export async function speak(m: Model, text: string, voice: Voice, isCancelled: () => boolean): Promise<Float32Array> {
  const C = m.cfg.num_audio_codebook, maskId = m.cfg.audio_mask_id;
  const refText = endPunctuation(voice.text.trim());
  const est = estimateTokens(text, refText, voice.T);
  const T = Math.min(est + (est < SHORT_TEXT_TOKENS ? HEADROOM_TOKENS : 0), MAX_TOKENS);

  // the prompt; <|denoise|> with a voice, as OmniVoice does; no language: the model reads it from the text
  const style = m.tok.encode("<|denoise|><|lang_start|>None<|lang_end|><|instruct_start|>None<|instruct_end|>");
  const words = m.tok.encode(`<|text_start|>${`${refText} ${text.trim()}`.replace(/\s+/g, " ")}<|text_end|>`);
  const R = voice.T, refOff = style.length + words.length, L = refOff + R + T;
  const ids = new Int32Array(C * L);
  for (let c = 0; c < C; c++) {
    ids.set(style, c * L);
    ids.set(words, c * L + style.length);
    ids.set(voice.codes.subarray(c * R, (c + 1) * R), c * L + refOff);
    ids.fill(maskId, c * L + refOff + R, (c + 1) * L);
  }

  await m.engine.tuneFor(L, T); // the first time for a shape: this GPU's fastest tiles
  const plan = m.engine.plan(L, T);
  const n = C * T;
  const tokens = new Int32Array(n).fill(maskId), pred = new Int32Array(n), scores = new Float32Array(n);
  try {
    await plan.setInputs(ids, refOff);
    const sched = schedule(n, NUM_STEP, T_SHIFT);
    for (let s = 0; s < NUM_STEP; s++) {
      if (isCancelled()) throw new Cancelled();
      if (sched[s] <= 0) continue;
      plan.setTargets(tokens);
      await plan.step(pred, scores, { guidanceScale: GUIDANCE, layerPenalty: LAYER_PENALTY });
      const order: number[] = [];
      for (let i = 0; i < n; i++) {
        if (tokens[i] !== maskId) continue;
        scores[i] = scores[i] / POS_TEMP + gumbel();
        order.push(i);
      }
      order.sort((a, b) => scores[b] - scores[a]);
      for (let j = 0; j < Math.min(sched[s], order.length); j++) tokens[order[j]] = pred[order[j]];
    }
  } finally {
    plan.destroy();
  }
  if (isCancelled()) throw new Cancelled();
  try {
    return trim(await m.decoder.decode(tokens, T), m.cfg.sampling_rate);
  } finally {
    m.decoder.releasePlans(); // its working buffers grow with the clip
  }
}
