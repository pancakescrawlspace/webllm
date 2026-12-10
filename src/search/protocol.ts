/** One passage found: its place in the book, its text, and its cosine similarity to the question. */
export interface Hit {
  rank: number;
  id: string; // e.g. "IV.12.3b": book, chapter, passage
  label: string; // "Mommsen, History of Rome, Book IV, Chapter 12: ..."
  text: string;
  score: number;
}

export type ToWorker =
  | { type: "load"; base: string } // base: the URL of the folder with meta.json, vectors.f32, passages.json
  | { type: "search"; id: number; query: string; k: number };

export type FromWorker =
  | { type: "progress"; loaded: number; total: number; file: string }
  | { type: "status"; text: string }
  | { type: "ready"; ms: number; passages: number }
  | { type: "results"; id: number; hits: Hit[]; embedMs: number; compareMs: number }
  | { type: "error"; id?: number; message: string };
