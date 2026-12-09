export type Device = "webgpu" | "wasm";
type Dtype = Record<"encoder_model" | "decoder_model_merged", string>;

export interface WhisperModel {
  id: string;
  label: string;
  params: string;
  note: string;
  canTranslate: boolean;
  // Weight variants per backend; sizes (MB) are the ONNX files actually downloaded.
  variants: {
    webgpuF16?: { dtype: Dtype; mb: number };
    webgpu?: { dtype: Dtype; mb: number };
    wasm?: { dtype: Dtype; mb: number };
  };
}

const q8: Dtype = { encoder_model: "q8", decoder_model_merged: "q8" };
// fp32 encoder + 4-bit decoder is what the Transformers.js WebGPU examples use: the encoder is
// sensitive to quantization, the decoder isn't and dominates the download.
const fp32q4: Dtype = { encoder_model: "fp32", decoder_model_merged: "q4" };

export const MODELS: WhisperModel[] = [
  {
    id: "onnx-community/whisper-tiny",
    label: "Whisper tiny",
    params: "39M",
    note: "Fastest; fine for clear English, rough on other languages",
    canTranslate: true,
    variants: { webgpu: { dtype: fp32q4, mb: 120 }, wasm: { dtype: q8, mb: 41 } },
  },
  {
    id: "onnx-community/whisper-base",
    label: "Whisper base",
    params: "74M",
    note: "Good default for live transcription",
    canTranslate: true,
    variants: { webgpu: { dtype: fp32q4, mb: 206 }, wasm: { dtype: q8, mb: 77 } },
  },
  {
    id: "onnx-community/whisper-small",
    label: "Whisper small",
    params: "244M",
    note: "Much better on non-English speech",
    canTranslate: true,
    variants: {
      webgpuF16: { dtype: { encoder_model: "fp16", decoder_model_merged: "q4" }, mb: 410 },
      webgpu: { dtype: fp32q4, mb: 586 },
      wasm: { dtype: q8, mb: 249 },
    },
  },
  {
    id: "onnx-community/whisper-large-v3-turbo",
    label: "Whisper large-v3 turbo",
    params: "809M",
    note: "Near state-of-the-art accuracy; needs a strong GPU. Transcribe only (no translation)",
    canTranslate: false,
    variants: {
      webgpuF16: { dtype: { encoder_model: "q4f16", decoder_model_merged: "q4f16" }, mb: 564 },
    },
  },
];

export function variantFor(model: WhisperModel, device: Device, hasF16: boolean) {
  if (device === "wasm") return model.variants.wasm;
  return (hasF16 && model.variants.webgpuF16) || model.variants.webgpu;
}

export const LANGUAGES: [code: string, name: string][] = [
  ["", "Auto-detect"],
  ["en", "English"],
  ["nl", "Dutch"],
  ["de", "German"],
  ["fr", "French"],
  ["es", "Spanish"],
  ["it", "Italian"],
  ["pt", "Portuguese"],
  ["pl", "Polish"],
  ["sv", "Swedish"],
  ["tr", "Turkish"],
  ["uk", "Ukrainian"],
  ["ru", "Russian"],
  ["ar", "Arabic"],
  ["hi", "Hindi"],
  ["zh", "Chinese"],
  ["ja", "Japanese"],
  ["ko", "Korean"],
];
