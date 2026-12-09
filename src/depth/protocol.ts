export type Device = "webgpu" | "wasm";

export type ToWorker =
  | { type: "load"; model: string; device: Device; dtype: string }
  // `size` is the model input's longer side in pixels (a multiple of 14).
  | { type: "frame"; id: number; bitmap: ImageBitmap; size: number };

export type FromWorker =
  | { type: "progress"; loaded: number; total: number }
  | { type: "status"; text: string }
  | { type: "ready"; ms: number }
  // Depth is relative inverse depth (larger = closer), normalized to 0..1.
  | {
      type: "depth";
      id: number;
      depth: Float32Array;
      width: number;
      height: number;
      ms: number;
      timings: { pre: number; model: number; post: number };
    }
  | { type: "error"; id?: number; message: string };
