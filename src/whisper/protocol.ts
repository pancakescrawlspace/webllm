import type { Device } from "./models";

export interface Segment {
  text: string;
  timestamp: [number, number | null];
}

export type ToWorker =
  | { type: "load"; model: string; device: Device; dtype: Record<string, string> }
  | {
      type: "transcribe";
      id: number;
      audio: Float32Array;
      language: string | null;
      task: "transcribe" | "translate";
      longForm: boolean; // chunked 30 s windows with timestamps, for files
    };

export type FromWorker =
  | { type: "progress"; loaded: number; total: number; file: string }
  | { type: "status"; text: string }
  | { type: "ready"; ms: number }
  | { type: "partial"; id: number; text: string }
  | { type: "result"; id: number; text: string; segments: Segment[]; ms: number }
  | { type: "error"; id?: number; message: string };
