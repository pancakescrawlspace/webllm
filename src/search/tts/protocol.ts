/** A voice: audio tokens ([8 codebooks][T], 25 a second) and the exact text they say. */
export interface Voice {
  text: string;
  T: number;
  codes: Int32Array;
}

export type ToTts =
  | { type: "check" } // is the model stored? (then loading downloads nothing)
  | { type: "load" }
  | { type: "speak"; id: number; text: string; voice: Voice }
  | { type: "stop" }; // ends the sentence being made (after its current step) and every queued one

export type FromTts =
  | { type: "stored"; stored: boolean }
  | { type: "progress"; loaded: number; total: number; text: string }
  | { type: "ready"; ms: number; cached: boolean }
  | { type: "audio"; id: number; pcm: Float32Array; sampleRate: number; ms: number }
  | { type: "cancelled"; id: number }
  | { type: "error"; id?: number; message: string };
