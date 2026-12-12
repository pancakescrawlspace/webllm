# webllm

Experiments with running machine learning models in the browser.

## Running the demos

```sh
nvm use          # Node 24 LTS, pinned in .nvmrc
npm install
npm run dev      # http://localhost:5173 (landing page linking to each demo)
npm run build    # static multi-page site in dist/
```

**Requirements:** a WebGPU-capable browser, such as recent Chrome or Edge, Safari 26+, or Firefox 141+ on
Windows (the LLM inspector runs on the CPU and needs no WebGPU; the search page uses WebGPU when there is one). The dev tooling uses Vite 8 and TypeScript on Node 24 LTS (`.nvmrc`).

Every demo downloads its weights once. They are cached in the browser (Cache Storage), so later loads take
seconds. `src/style.css` holds the shared light/dark styling; each demo lives in its own folder.

## Demo 1: LLM chat (`/chat/`)

A chat app where a small language model runs entirely in the browser tab. It uses
[WebLLM](https://github.com/mlc-ai/web-llm) (MLC) to run the model on the GPU through WebGPU. There is no
server-side inference and no API key, and prompts never leave the device.

**Features:**

- Chooses from eight curated models, from SmolLM2 360M up to Phi-3.5 mini (3.8B), each with its estimated VRAM
  requirement. Models already in the browser cache are marked.
- Detects WebGPU and shows the GPU adapter. Uses `q4f16` weights when the GPU supports `shader-f16` and falls
  back to `q4f32` otherwise.
- Streams tokens with a live tokens-per-second readout, then shows decode and prefill speed and
  time-to-first-token after each reply.
- Runs the engine in a Web Worker so the UI stays responsive. Has Stop and Clear buttons.

| File | Purpose |
|---|---|
| `chat/index.html` | Page shell |
| `src/chat/main.ts` | UI, WebGPU detection, model loading, streaming chat |
| `src/chat/models.ts` | Curated model list (IDs from WebLLM's `prebuiltAppConfig`) |
| `src/chat/worker.ts` | Web Worker hosting the MLC engine |

**Picking a model:** Qwen2.5 0.5B (about 0.9 GB of VRAM) is the default because it loads fast and chats
reasonably well. For better answers, try Qwen2.5 1.5B or Qwen3 1.7B on a laptop with a decent GPU. Qwen3's
thinking mode is switched off to keep replies snappy.

## Demo 2: Speech to text with Whisper (`/whisper/`)

OpenAI's Whisper running locally through [Transformers.js](https://huggingface.co/docs/transformers.js)
(ONNX Runtime Web) on WebGPU, with a WASM (CPU) backend for comparison. Audio never leaves the tab.

**Features:**

- **Live microphone transcription.** Audio is captured with an AudioWorklet and resampled to 16 kHz. The
  current phrase is re-transcribed about once a second, so text appears while you speak. A phrase is committed
  at a natural pause (after at least 6 s) or at 24 s, because Whisper sees at most 30 s at a time. Silence is
  skipped rather than transcribed, which avoids Whisper's habit of inventing "Thank you." on empty audio.
- **File transcription.** Upload or drag and drop any audio or video file the browser can decode. Long files
  are processed in 30 s windows with overlap. The result has clickable timestamps that seek the audio player.
  Two samples (JFK, 11 s; a TED talk, 60 s) let you try it without a microphone.
- Four models: tiny, base, small, and large-v3 turbo (WebGPU with `shader-f16` only). Language can be set or
  auto-detected, and the task can be "Translate to English" (not available for turbo, which wasn't trained
  for it).
- A WebGPU/WASM switch, with a real-time factor shown after each run, makes the GPU speedup visible.
- Inference runs in a Web Worker. The model is warmed up during loading so WebGPU shader compilation doesn't
  delay the first transcription.

| Model | WebGPU download | WASM download | Notes |
|---|---|---|---|
| tiny (39M) | 120 MB | 41 MB | Fastest; weak outside English |
| base (74M) | 206 MB | 77 MB | Default; good for live transcription |
| small (244M) | 410 MB (f16) / 586 MB | 249 MB | Much better for Dutch and other non-English speech |
| large-v3 turbo (809M) | 564 MB (f16 only) | not offered | Best accuracy; needs a strong GPU |

Weight formats: on WebGPU, an fp32 encoder (fp16 for small when supported) with a 4-bit decoder; the encoder is
sensitive to quantization, the decoder is not. On WASM, 8-bit for both.

**Measured on an Apple Silicon Mac (Chrome, whisper-base):**

| Test | WebGPU | WASM |
|---|---|---|
| JFK sample, 11 s | 1.1 s (10× real-time) | 3.0 s (3.7× real-time) |
| TED sample, 60 s | 10 s (6× real-time) | not measured |
| Live mode, one pass over a 1–11 s phrase | 0.3–0.85 s | not measured |

| File | Purpose |
|---|---|
| `whisper/index.html` | Page shell |
| `src/whisper/main.ts` | UI, live-mode segmentation, file and sample handling |
| `src/whisper/audio.ts` | Microphone capture (AudioWorklet), resampling, file decoding |
| `src/whisper/models.ts` | Model table with per-backend weight formats; language list |
| `src/whisper/worker.ts` | Web Worker hosting the Transformers.js pipeline |
| `src/whisper/protocol.ts` | Message types between page and worker |

## Demo 3: Real-time depth estimation (`/depth/`)

[Depth Anything V2](https://huggingface.co/onnx-community/depth-anything-v2-small) turns each webcam frame
into a depth map, running through Transformers.js on WebGPU (WASM for comparison). The result can be shown as
a colored heatmap next to the camera frame, or as a Three.js 3D relief: the camera image draped over a mesh
displaced by depth, which you can orbit and zoom.

**Features:**

- Webcam input (mirrored), image upload or drag and drop, and three sample photos.
- Model input size from 196 px (fastest) to 518 px (native). Frames are never queued: a new frame is taken
  only when the previous one is done, so the frame rate shows true throughput and latency stays low.
- Each depth map is shown with the exact frame it was computed from, so the video and depth never drift apart.
- Optional temporal smoothing reduces flicker between frames. In 3D view you can set relief strength and
  switch on a gentle sway that makes the depth visible without dragging.
- Stats per frame: total time broken down into preprocessing, model and postprocessing.
- Preprocessing (resize, ImageNet normalization) is done by hand in the worker on an OffscreenCanvas, because
  the generic image processor is too slow for video.

| Model | WebGPU download | WASM download |
|---|---|---|
| Small (25M), default | 50 MB (fp16) / 99 MB (fp32 without `shader-f16`) | 27 MB (8-bit) |
| Base (98M) | 195 MB (fp16) / 389 MB (fp32) | 102 MB (8-bit) |

**Measured on an Apple Silicon Mac (Chrome, Small model):**

| Input size | WebGPU (fp16) | WASM (8-bit) |
|---|---|---|
| 196 px | ~57 ms per frame, 16 fps from the webcam | ~330 ms (3 fps) |
| 336 px | ~70 ms, 13 fps | not measured |
| 518 px | ~100–115 ms, 10 fps | ~3.5 s |

WebGPU is 6× faster than WASM at small inputs and about 30× faster at full resolution. The fp32 and q4f16
weights were no faster than fp16. At small inputs WebGPU has a floor of about 50 ms per run, from ONNX
Runtime's per-run dispatch and GPU-to-CPU readback rather than compute. Keeping the output on the GPU (ONNX
Runtime GPU-buffer outputs, or graph capture) is the next step for higher frame rates.

| File | Purpose |
|---|---|
| `depth/index.html` | Page shell |
| `src/depth/main.ts` | UI, camera and image input, frame scheduling, stats |
| `src/depth/worker.ts` | Web Worker: model loading, manual preprocessing, inference, normalization |
| `src/depth/relief.ts` | Three.js 3D relief view (displacement shader, orbit controls) |
| `src/depth/colormap.ts` | Turbo colormap for the heatmap |
| `src/depth/protocol.ts` | Message types between page and worker |

## Demo 4: LLM inspector (`/inspector/`)

A chat with [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
(Hugging Face, Apache 2.0: 135 million weights, 269 MB) in which every token of an answer can be opened
to see how it was computed. Unlike the other demos it uses no ML library: the page downloads the
model's `.safetensors` file and tokenizer from Hugging Face (at a fixed revision) and computes the forward
pass itself, in plain JavaScript on the CPU, so that every intermediate result can be recorded and
changed. The tokens, the hidden states after each block and the greedy answers were checked against
PyTorch's.

It is a copy of a standalone demo, kept here to publish it; it is not developed in this repository.
Don't edit `public/inspector/` here: changes are made in the original and copied over. Its files are plain JavaScript modules in `public/inspector/`, which Vite copies to the site
unchanged (no TypeScript, no bundling).

**What it shows:**

- **Chat & inspect:** each answer token coloured by its probability; clicking one shows the input
  tokens, the embedding, each of the 30 blocks' contribution to the token's score (direct logit
  attribution) and its logit lens, the earlier tokens each head reads, the scores and the sampling.
- **Interventions:** switch attention heads off, skip blocks, bias tokens, add a steering vector (the
  difference of two texts' hidden states) after a block; edit the model's answer and let it continue.
- **Network:** the size of every head's output and feed-forward part per token and block, played back
  over the answer; the architecture drawn from the weight file.
- **Weights:** files, tensors and sizes per layer; how bfloat16 stores a number, bit by bit.
- **Tokenizer:** text to tokens with their bytes, the special tokens, the chat template.

**Speed (M3 Max, Chrome, one thread):** a 38-token prompt was read at 11.1 tokens/s and an answer of 187
tokens written at 8.5 tokens/s, as fast as the same code in Node. The key/value cache of recent answers is reused, so a
conversation's next turn reads only the new text and opening a token takes about 1 s. In Chrome on macOS,
a window behind another app ran about 5 times slower: macOS then runs the tab's process at background
priority, on the efficiency cores. The weights are held as 32-bit floats (513 MB), so it needs a desktop
browser.

| File | Purpose |
|---|---|
| `public/inspector/index.html`, `app.js`, `style.css` | The page: chat, inspector, network, weights and tokenizer views |
| `public/inspector/engine/worker.js` | Web Worker: downloads and caches the model, answers the page's requests |
| `public/inspector/engine/engine.js` | Generation with sampling, inspection (logit lens, attribution), steering, the reused caches |
| `public/inspector/engine/model.js` | The forward pass, with recording and interventions |
| `public/inspector/engine/cpu.js` | The tensor operations (matrix product, RMSNorm, RoPE, attention, SwiGLU) |
| `public/inspector/engine/tokenizer.js` | Byte-level BPE and the chat template |
| `public/inspector/engine/safetensors.js` | Reads a `.safetensors` header; bfloat16 to float32 |

## Demo 5: Searching Mommsen and the Church Fathers (`/search/`)

Ask a question in your own words and get the passages that answer it best, found by meaning rather than by
matching words, in one of three collections:

- **Mommsen**: Theodor Mommsen's *History of Rome* in W. P. Dickson's English translation, 865,000 words
  in 5,924 passages, from [Project Gutenberg](https://www.gutenberg.org/ebooks/10706).
- **The Ante-Nicene Fathers**: *The Ante-Nicene Fathers*, edited by Alexander Roberts and James
  Donaldson, revised by A. Cleveland Coxe (1885-1887), with Allan Menzies' additional volume (1896): the
  Christian writers before the Council of Nicaea, from Clement of Rome and Ignatius to Lactantius, with
  apocrypha and early liturgies, 9 volumes, 4.3 million words in 21,530 passages, from the same library's
  edition, likewise without the footnotes. A collection of its own, not merged with the next.
- **The Nicene and Post-Nicene Fathers**: *A Select Library of the Nicene and Post-Nicene Fathers*, edited by Philip
  Schaff and Henry Wace (1886-1900), series 1 and 2, 28 volumes, 11.7 million words in 59,646 passages,
  from the edition of the [Christian Classics Ethereal Library](https://ccel.org/fathers): the
  translations and the editors' introductions as plain text, without the footnotes.

An embedding model runs in the page through Transformers.js and turns the question into a vector; the
worker compares it with the passages' vectors (cosine similarity) and shows the 10 closest. The question
never leaves the page. Search only: it does not write answers.

**Three models, two backends.** Each model on WebGPU or on the CPU (WebAssembly, 4 threads); the page
remembers the collection, model and backend, and loads a model by itself when it is in the browser's cache.

| Model | File | Download: Mommsen; Ante-Nicene; Nicene | Backends | Test questions, answer first / in top 10: Mommsen; Ante-Nicene; Nicene |
|---|---|---|---|---|
| [EmbeddingGemma 300M](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX) (Gemma Terms of Use) | 4-bit, without block-quantized gather | 221; 233; 263 MB | WebGPU, WASM | 12 / 19; 16 / 22; 17 / 22 of 22 |
| [nomic-embed-text v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) (Apache 2.0) | 8-bit | 143; 155; 184 MB | WASM only | 9 / 16; 10 / 14; 12 / 19 |
| [Snowflake Arctic Embed XS](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs) (Apache 2.0) | 32-bit | 93; 99; 114 MB | WebGPU, WASM | 7 / 14; 7 / 11; 9 / 17 |

Downloads include the model and the collection's passage vectors from this site; the passages' text comes
from the site as a result needs it. EmbeddingGemma's plain 4-bit file does not load on WebAssembly
(onnxruntime-web has no `GatherBlockQuantized`); the variant used reads the vocabulary table by a one-hot
multiplication, slower but fine. Its ONNX files handle at most 1,024 tokens, so longer passages are cut
there, in the preparation as on the page. nomic's 8-bit file rounds the activations to integers in every
layer, so on WebGPU tiny differences in arithmetic grow and its results differ (13 of Mommsen's 22 test
questions got another top 10); its 4-bit file agrees across backends but ranks worse (first for only 4 of
22), so nomic runs on WebAssembly only.

**The passages' vectors** were computed in advance, per collection and model, with the same model file
and the same ONNX Runtime version on WebAssembly, so that they and the page's question vectors come from
the same arithmetic: the native runtime's vectors differ slightly (cosine about 0.997), enough to reorder
close passages. WebGPU agrees with WebAssembly for the files with float activations. Checked in Chrome:
for all three collections and every model on every backend offered, all 22 test questions give the same 10
passages with the same scores as the preparation. The vectors are stored in 8 bits, a scale per passage
(on Mommsen the same ranks as full precision for EmbeddingGemma, at most one question's difference for the
others). They are served by the site itself: `public/search/data/` holds `index.json` (the collections
and models the page offers, with their scores) and per collection `text/` (the passages in files of 256)
and per model `meta.json` (repository, revision, file, pooling, the prefix before a question),
`vectors.i8` and `scales.f32`. They are made by a separate preparation project, which also scores each
model on 22 test questions per collection with known answers; don't edit them here. For both Fathers'
collections the answer lists were completed by pooling: every passage in the three models' top 10s was
judged by one rule.

**Measured (M3 Max, Chrome):** a question embedded by EmbeddingGemma in 66-101 ms on WebGPU and 0.24-0.26 s
on WebAssembly (once 1.5 s with the window behind another app: such a window may run on the efficiency
cores, see Demo 4); by nomic in 33-37 ms; by Arctic in 10 ms on WebGPU and 5 ms on WebAssembly, where the
small model gains nothing from the graphics chip. Comparing with all passages: 6-53 ms for Mommsen, 17-36
ms for the Ante-Nicene Fathers, 50-96 ms for the Nicene. The first load of EmbeddingGemma (241 MB then) took 11.3 s; from the cache 0.2-4 s.

**Reading passages aloud.** Each result has a "Read aloud" button, where the browser has WebGPU with 16-bit
floats (`shader-f16`). The speech is made in the page by [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice)
(Xiaomi, k2-fsa; 0.6B; weights CC BY-NC, non-commercial) on [VocoLoco](https://github.com/Magkino/vocoloco_tts)'s
WebGPU engine (npm `@vocoloco/engine` 0.1.0, Apache 2.0), from the weights in
[Gigsu/vocoloco-onnx](https://huggingface.co/Gigsu/vocoloco-onnx) at a fixed revision: 1.33 GB, downloaded
once after the page asks, into the browser's private file system (OPFS) in 32 MB parts over six
connections, so that an interrupted download continues where it stopped.

- **The voice** is a pair: the audio tokens of a short recording (8 codebooks, 25 positions a second) and the
  exact text they say. The model reads `[style | that text, then the new sentence | those tokens | the new
  speech, masked]` and fills in the masked part in 16 steps (OmniVoice's default is 32; 16 was as good in
  tests, at half the time); an audio decoder turns the tokens into 24 kHz sound. The site's voices, the
  narrators in `public/search/voices/` (listed in `index.json`), imitate no one: OmniVoice made each one up
  from a description alone ("male" or "female", and a pitch), with no recording, and its tokens and the
  sentence they say are kept as the voice. There are three: male (median pitch 169 Hz), male with a deeper
  voice (151 Hz) and female (214 Hz).
- **A passage** is cut into pieces: sentences, long ones at a comma or semicolon (at most about 14 seconds of
  speech each, by the voice's own pace), the first one short so that the sound starts sooner, and numbers
  written out as words (the model misread digits). Bible references in brackets are left out, ranges read
  with "to", square brackets dropped (after an opening one the model dropped or garbled words) and "a.d."
  written "A.D." (in lower case it was read as "a"). Greek words are read in Greek. Each piece is made while
  the ones before it play; Stop
  ends the sound and the piece being made, after its current step.
- **Local voices** (the dev server only): a voice made from a real person's recording is as good as the
  recording for cloning that voice, so it must not be published. `SEARCH_VOICES` in `.env.local` (not in
  git) lists voice files on this computer, comma separated; `npm run dev` then offers them on the search
  page, served to this computer only. No build contains them. A voice file is JSON: `label`, `text`, `T`
  and `codes`, the `[8][T]` tokens as little-endian 16-bit integers in base64.
- **Speed and words** (M3 Max, Chrome 158, nothing else on the GPU; a Mommsen passage of 6 pieces, 61 s of
  speech): each narrator made it 5.4-5.8 times faster than it plays, every piece ready before its turn. With
  the model already stored, the first passage on a page starts to sound 2 s after the click (0.8 s to load
  the model from storage, 1.2 s for the first piece), later passages after 1.1 s. A speech recogniser
  (Parakeet TDT 0.6B v3) heard 98-99% of the words as written; the misses were names ("Rediculus" as
  "ridiculous"). The first download and load took about 4 minutes here.

| File | Purpose |
|---|---|
| `search/index.html` | Page shell, with the credits for the texts and the models |
| `src/search/main.ts` | UI: collection, model and backend, loading, examples, search, results, reading aloud |
| `src/search/worker.ts` | Web Worker: downloads the vectors and the model, embeds the question (pooling as in the preparation), ranks the passages, fetches their text |
| `src/search/protocol.ts` | Message types between page and worker; the collection and model entries |
| `src/search/tts/reader.ts` | Reading aloud on the page: the voices, a passage cut into pieces, the queue, playback |
| `src/search/tts/worker.ts`, `generate.ts`, `files.ts` | Its worker: the model's files (download, OPFS), the engine, one piece of speech |
| `public/search/data/` | The collections' passages and each model's vectors (made elsewhere; see above) |
| `public/search/voices/` | The site's voices for reading aloud, the narrators, and their list `index.json` (made elsewhere) |

All three texts are in the public domain. Project Gutenberg's licence asks that a republished text carry no
reference to Project Gutenberg, and allows crediting it as the source: Mommsen's passages contain none,
and the page credits it. Both editions of the Fathers are published as their own text, without CCEL's
markup or additions, and the page credits CCEL's editions.

## Publishing on GitHub Pages

The site is static: `npm run build` writes it to `dist/`, and every page downloads its model
from Hugging Face in the visitor's browser (allowed from any site), so no server is needed. (The
search page also loads its passage vectors from the site itself, 2-5 MB per model for Mommsen, 8-17
MB for the Ante-Nicene Fathers and 23-46 MB for the Nicene, and the passages' text as results need it;
277 MB in all.)
`.github/workflows/deploy.yml` builds and publishes it on every push to `main`; switch it on once
under the repository's Settings → Pages → Source: GitHub Actions. The site then appears at
`https://<account>.github.io/<repository>/`; `base: "./"` in `vite.config.ts` makes it work
under any such path.

**Cross-origin isolation.** WebAssembly can use several CPU threads only on a page that is
*cross-origin isolated*, which takes two response headers (`Cross-Origin-Opener-Policy:
same-origin`, `Cross-Origin-Embedder-Policy: require-corp`). GitHub Pages cannot send headers, so
every page loads `public/coi-serviceworker.js` ([coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker)
0.1.7, MIT): it registers itself as a service worker that adds the two headers to the site's
responses, and reloads the page once on the first visit. It matters for ONNX Runtime's CPU
fallback (WASM), not for WebGPU. Measured on an M3 Max in Chrome, depth estimation on WASM at
336 px: about 975 ms a frame on one thread, about 350 ms isolated (2.8 times faster). The models
still load from Hugging Face, which allows it.

**Cancel.** Each page has a Cancel button while a model loads: it stops the page's worker, which
aborts the downloads, and starts a fresh one. What was fully downloaded stays in the browser's
cache (WebLLM caches its models in parts), so a later load continues from there.

## Notes: when does ML in the browser make sense?

Running a model in the browser makes sense when **the data should stay on the device**, when **you need a
response faster than a network round trip allows**, or when **you don't want to pay for server-side
inference**.

### Good use cases

**Privacy-sensitive input.** The data never leaves the user's machine.

- Face or ID detection before upload, such as blurring faces or checking that a document photo is readable
- Redacting personal data (names, emails, account numbers) from text before it's sent to a server
- Medical, legal or HR documents that users or compliance rules won't allow you to send to a server
- Voice transcription (Whisper-class models) for notes or dictation

**Real-time and interactive.** Latency matters more than model size.

- Webcam effects: background blur or replacement, pose and hand tracking, gesture control (MediaPipe-style)
- Live audio: noise suppression, voice activity detection, keyword spotting
- Autocomplete, grammar hints and smart compose as the user types
- AR try-on, fitness form feedback, games

**Cost and scale.** You offload compute to the client.

- High-volume, low-value inference, like classifying every uploaded image or scoring every keystroke, where
  server GPUs would be expensive
- Free tiers of SaaS products, where server inference per user doesn't pay off
- Semantic search over a user's own content, with small embedding models (MiniLM, BGE-small) and a local
  vector index

**Offline and edge.**

- PWAs for field work, poor connectivity or air-gapped environments
- Kiosks and embedded displays
- Browser extensions that classify or summarize the pages the user visits

**Pre- and post-processing around a server model.**

- Cheap filtering on the client (is this image blurry? is this text spam or empty?) before calling an
  expensive API
- Compressing or cropping images and trimming audio before upload
- A small local model as a draft or fallback, with escalation to a large server model

**Demos, education and distribution.**

- Interactive model demos with zero install (Hugging Face Spaces-style)
- Teaching ML concepts in the browser
- Shipping a tool as one URL instead of a Python environment

### Where it's a poor fit

- **Large models.** Anything beyond roughly 1–4B parameters (quantized) means gigabyte downloads, memory
  pressure and bad performance on mobile. Small LLMs work in the browser, but frontier-quality generation
  doesn't.
- **Models you need to protect.** The weights get shipped to the client, so assume they can be extracted.
- **Consistent results across devices.** Speed varies widely from device to device, and numerical results can
  differ slightly between backends.
- **Frequently updated models.** Every update means users download the weights again, though caching helps.

### Practical notes

- **WASM vs. WebGPU:** WASM (with SIMD and threads) is the reliable baseline and fine for small models and
  CPU-bound work. WebGPU is often 5–20× faster for transformers and vision models and is now widely supported,
  so use it when available and fall back to WASM.
- **Runtimes:** ONNX Runtime Web, Transformers.js, TensorFlow.js, MediaPipe, WebLLM/MLC (for LLMs), and the
  emerging WebNN API.
- **Threads:** multi-threaded WASM needs `SharedArrayBuffer`, which requires COOP/COEP headers (cross-origin
  isolation). This trips a lot of people up.
- **Size:** quantize the model (int8 or int4) to cut download size and memory.
- **Caching:** cache weights with the Cache API or OPFS so users download them only once.
- **Responsiveness:** run inference in a Web Worker so the UI doesn't freeze.

In short: small models with private or real-time input fit well in the browser. Large models or proprietary
weights belong on a server.

## Showcase model options

Which model makes a good WebGPU showcase?

**First recommendation: real-time webcam depth estimation with Depth Anything V2 Small (built as Demo 3).**

- **The GPU speedup is easy to see.** With WebGPU it runs at interactive frame rates on a decent laptop; with
  WASM it drops to a few frames per second. A backend toggle and an FPS counter show the difference directly.
- **It looks good.** The depth map can be shown as a colored heatmap or rendered as a live 3D relief or point
  cloud you can rotate.
- **The download is small.** About 25M parameters, roughly 50 MB in fp16, cached after the first load.
- **The tooling is mature.** It runs in Transformers.js with `device: 'webgpu'` and has ONNX weights on
  Hugging Face.
- **It's private by design.** The camera feed never leaves the device.

**Alternatives:**

| Model | Showcase | Download | Notes |
|---|---|---|---|
| **Small LLM chat** (Qwen2.5 0.5–1.5B, Llama 3.2 1B via WebLLM) | Tokens per second, "ChatGPT in a tab" | 0.5–1 GB | Very impressive, but a slow first load. **Built as Demo 1.** |
| **Whisper (base/small)** | Live speech-to-text | 80–250 MB | Great for a privacy story; less visual. **Built as Demo 2.** |
| **SlimSAM / Segment Anything** | Click an object to cut it out | about 50 MB | Interactive and fun; works on images, not live video |
| **Background removal (RMBG / MODNet)** | Live webcam background swap | 5–45 MB | Familiar from video calls, so less of a surprise |
| **SD-Turbo** | Text-to-image in the browser | about 2 GB | The biggest wow factor, but heavy and needs a strong GPU |
