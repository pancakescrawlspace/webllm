export const SAMPLE_RATE = 16_000; // Whisper's expected input rate

// Decodes any browser-supported audio/video file to 16 kHz mono.
export async function decodeToMono16k(data: ArrayBuffer): Promise<Float32Array> {
  const ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
  try {
    const buf = await ctx.decodeAudioData(data);
    // Copy, so the result owns its buffer and can be transferred to the worker.
    if (buf.numberOfChannels === 1) return buf.getChannelData(0).slice();
    const out = new Float32Array(buf.length);
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const ch = buf.getChannelData(c);
      for (let i = 0; i < ch.length; i++) out[i] += ch[i] / buf.numberOfChannels;
    }
    return out;
  } finally {
    ctx.close();
  }
}

// Downsamples by averaging each output sample's source window (a crude low-pass).
export function resample(input: Float32Array, fromRate: number): Float32Array {
  if (fromRate === SAMPLE_RATE) return input;
  const ratio = fromRate / SAMPLE_RATE;
  const out = new Float32Array(Math.floor(input.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
    let sum = 0;
    for (let j = start; j < end; j++) sum += input[j];
    out[i] = sum / (end - start);
  }
  return out;
}

export function rms(samples: Float32Array, from = 0, to = samples.length): number {
  let sum = 0;
  for (let i = from; i < to; i++) sum += samples[i] * samples[i];
  return Math.sqrt(sum / Math.max(1, to - from));
}

const TAP_WORKLET = `
class Tap extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor("tap", Tap);
`;

// Captures microphone PCM at the device's native rate and hands it over as 16 kHz chunks.
export class MicRecorder {
  private ctx?: AudioContext;
  private stream?: MediaStream;
  onAudio: (chunk16k: Float32Array) => void = () => {};
  onLevel: (level: number) => void = () => {};

  async start() {
    // Create the context before awaiting the permission prompt: autoplay policy only lets it run
    // while the click's user activation is still fresh.
    this.ctx = new AudioContext();
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (err) {
      await this.stop();
      throw err;
    }
    await this.ctx.resume();
    const url = URL.createObjectURL(new Blob([TAP_WORKLET], { type: "text/javascript" }));
    await this.ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);

    const source = this.ctx.createMediaStreamSource(this.stream);
    const tap = new AudioWorkletNode(this.ctx, "tap", { numberOfOutputs: 0 });
    const rate = this.ctx.sampleRate;
    // Worklet blocks are 128 samples; batch ~100 ms before resampling to keep boundaries rare.
    let pending: Float32Array[] = [];
    let pendingLen = 0;
    tap.port.onmessage = ({ data }: MessageEvent<Float32Array>) => {
      pending.push(data);
      pendingLen += data.length;
      if (pendingLen < rate / 10) return;
      const joined = concat(pending, pendingLen);
      pending = [];
      pendingLen = 0;
      this.onLevel(rms(joined));
      this.onAudio(resample(joined, rate));
    };
    source.connect(tap);
  }

  async stop() {
    this.stream?.getTracks().forEach((t) => t.stop());
    await this.ctx?.close();
    this.ctx = undefined;
    this.stream = undefined;
  }
}

export function concat(parts: Float32Array[], length = parts.reduce((n, p) => n + p.length, 0)) {
  const out = new Float32Array(length);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length;
  }
  return out;
}
