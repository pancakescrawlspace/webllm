// The parts of @vocoloco/engine (plain ES modules, no types of their own) that the reader uses.
declare module "@vocoloco/engine/omnivoice" {
  export interface WeightsSource {
    read(offset: number, bytes: number): Promise<ArrayBuffer>;
  }
  export function httpSource(url: string): WeightsSource;
  export interface Plan {
    setInputs(condIds: Int32Array, audioStart: number): Promise<void>;
    setTargets(tokens: Int32Array): void;
    step(pred: Int32Array, scores: Float32Array, opts: { guidanceScale: number; layerPenalty: number }): Promise<void>;
    destroy(): void;
  }
  export class OmniVoiceEngine {
    static load(device: GPUDevice, manifest: unknown, source: WeightsSource,
      opts?: { act?: "f16" | "f32"; segments?: number; onProgress?: (fraction: number) => void }): Promise<OmniVoiceEngine>;
    tuneFor(L: number, T: number): Promise<void>;
    plan(L: number, T: number): Plan;
    destroy(): void;
  }
}
declare module "@vocoloco/engine/audio-decoder" {
  import type { WeightsSource } from "@vocoloco/engine/omnivoice";
  export class AudioDecoder {
    static load(device: GPUDevice, manifest: unknown, source: WeightsSource): Promise<AudioDecoder>;
    decode(codes: Int32Array, T: number): Promise<Float32Array>;
    releasePlans(): void;
    destroy(): void;
  }
}
declare module "@vocoloco/engine/qwen2-tokenizer" {
  export class Qwen2Tokenizer {
    constructor(tokenizerJson: unknown);
    encode(text: string): number[];
  }
}
