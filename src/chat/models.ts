import { prebuiltAppConfig } from "@mlc-ai/web-llm";

export interface ModelChoice {
  id: string;
  label: string;
  note: string;
  vramMB?: number;
  thinking?: boolean; // Qwen3 has a thinking mode we switch off for snappy chat
}

// Curated from WebLLM's prebuilt list, smallest first. `q4f16` variants need the
// WebGPU `shader-f16` feature; we fall back to `q4f32` when it's missing.
const CURATED: { base: string; label: string; note: string; thinking?: boolean }[] = [
  { base: "SmolLM2-360M-Instruct-{q}-MLC", label: "SmolLM2 360M", note: "Tiny, near-instant load; quality is basic" },
  { base: "Qwen2.5-0.5B-Instruct-{q}-MLC", label: "Qwen2.5 0.5B", note: "Good default for a quick demo" },
  { base: "Qwen3-0.6B-{q}-MLC", label: "Qwen3 0.6B", note: "Newer, small", thinking: true },
  { base: "Llama-3.2-1B-Instruct-{q}-MLC", label: "Llama 3.2 1B", note: "Solid all-rounder" },
  { base: "Qwen2.5-1.5B-Instruct-{q}-MLC", label: "Qwen2.5 1.5B", note: "Noticeably smarter, ~1 GB" },
  { base: "Qwen3-1.7B-{q}-MLC", label: "Qwen3 1.7B", note: "Best quality under 2B", thinking: true },
  { base: "gemma-2-2b-it-{q}-MLC", label: "Gemma 2 2B", note: "Strong writing, needs a decent GPU" },
  { base: "Phi-3.5-mini-instruct-{q}-MLC", label: "Phi-3.5 mini 3.8B", note: "Largest; desktop GPUs only" },
];

export function availableModels(hasF16: boolean): ModelChoice[] {
  const q = hasF16 ? "q4f16_1" : "q4f32_1";
  const known = new Map(prebuiltAppConfig.model_list.map((m) => [m.model_id, m]));
  return CURATED.flatMap(({ base, label, note, thinking }) => {
    const id = base.replace("{q}", q);
    const record = known.get(id);
    if (!record) return [];
    return [{ id, label, note, thinking, vramMB: record.vram_required_MB }];
  });
}
