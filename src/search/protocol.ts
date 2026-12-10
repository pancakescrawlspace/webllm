export type Device = "webgpu" | "wasm";

/** One model the page offers, from data/models.json (written with the data). */
export interface ModelInfo {
  key: string; // the folder with its meta.json and vectors.f32
  label: string;
  about: string;
  repo: string;
  revision: string;
  onnx_files: string[]; // what the browser downloads from the repository besides the tokenizer, e.g. "onnx/model_q4.onnx"
  download_bytes: number; // model files and data, for the progress bar
  dims: number;
  devices: Device[]; // the backends it may run on
  devices_note: string; // why not on both, if so
  licence: string;
  licence_url: string;
  card_url: string;
  scores: { hit1: number; hit5: number; hit10: number; mrr: number; n: number }; // on the 22 test questions
}

/** One passage found: its place in the book, its text, and its cosine similarity to the question. */
export interface Hit {
  rank: number;
  id: string; // e.g. "IV.12.3b": book, chapter, passage
  label: string; // "Mommsen, History of Rome, Book IV, Chapter 12: ..."
  text: string;
  score: number;
}

export type ToWorker =
  // base: the URL of the data folder (passages.json, and KEY/meta.json, KEY/vectors.f32)
  | { type: "load"; base: string; key: string; device: Device }
  | { type: "search"; id: number; query: string; k: number };

export type FromWorker =
  | { type: "progress"; loaded: number; total: number; file: string }
  | { type: "status"; text: string }
  | { type: "ready"; ms: number; passages: number }
  | { type: "results"; id: number; hits: Hit[]; embedMs: number; compareMs: number }
  | { type: "error"; id?: number; message: string };
