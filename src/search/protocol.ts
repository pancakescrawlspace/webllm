export type Device = "webgpu" | "wasm";

/** One model of a collection, from data/index.json (written with the data). */
export interface ModelInfo {
  key: string; // the folder with its meta.json, vectors.i8 and scales.f32
  label: string;
  about: string;
  repo: string;
  revision: string;
  onnx_files: string[]; // what the browser downloads from the repository besides the tokenizer, e.g. "onnx/model_q4.onnx"
  download_bytes: number; // model files and the collection's vectors, for the progress bar
  dims: number;
  devices: Device[]; // the backends it may run on
  devices_note: string; // why not on both, if so
  licence: string;
  licence_url: string;
  card_url: string;
  scores: { hit1: number; hit5: number; hit10: number; mrr: number; n: number }; // on the collection's test questions
}

/** One collection of texts (corpus), from data/index.json. */
export interface CorpusInfo {
  key: string; // its folder: text/K.json and a folder per model
  label: string;
  about: string;
  credit_html: string; // where the text comes from, for the footer (written with the data, not by visitors)
  examples: string[];
  placeholder: string;
  count: number; // passages
  chunk: number; // passages per text file
  models: ModelInfo[];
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
  // base: the URL of the collection's folder (text/K.json; MODEL/meta.json, vectors.i8, scales.f32)
  | { type: "load"; base: string; model: string; device: Device; chunk: number }
  | { type: "search"; id: number; query: string; k: number };

export type FromWorker =
  | { type: "progress"; loaded: number; total: number; file: string }
  | { type: "status"; text: string }
  | { type: "ready"; ms: number; passages: number }
  | { type: "results"; id: number; hits: Hit[]; embedMs: number; compareMs: number }
  | { type: "error"; id?: number; message: string };
