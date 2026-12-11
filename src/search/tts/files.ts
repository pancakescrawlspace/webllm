// The voice model's files: from Hugging Face at a fixed revision, kept in the browser.
//
// The two weight files (1.23 GB and 89 MB) go to the origin private file system (OPFS) as they
// arrive, in 32 MB parts fetched over several connections (Hugging Face's CDN gives one
// connection a few MB/s); a part is marked done once it is on disk, so an interrupted download
// continues where it stopped. The engine then reads the weights from the file. The small files
// (tokenizer, configuration, the weights' manifests) go to Cache Storage. Adapted from
// VocoLoco's workers/model-files.js (Apache License 2.0).
import { httpSource, type WeightsSource } from "@vocoloco/engine/omnivoice";

export const REPO = "Gigsu/vocoloco-onnx";
export const REVISION = "2c301ff95a826f76ec9ff3d93233318f91362bf5";
export const url = (file: string) => `https://huggingface.co/${REPO}/resolve/${REVISION}/${file}`;

export const WEIGHTS = {
  main: { file: "engine/omnivoice-f16.bin", size: 1225531648 },
  decoder: { file: "engine/decoder-f32.bin", size: 89344256 },
};
export const SMALL = ["omnivoice-config.json", "tokenizer.json", "engine/omnivoice-f16.json", "engine/decoder-f32.json"];
export const DOWNLOAD_BYTES = WEIGHTS.main.size + WEIGHTS.decoder.size + 11423986 + 26994 + 13204 + 218;

const CACHE = "omnivoice-cache";
const DIR = "omnivoice";
const PART = 32 << 20;
const CONNECTIONS = 6;
const ATTEMPTS = 4;

// OPFS's synchronous file access, in dedicated workers only (not in TypeScript's DOM types)
interface SyncHandle {
  read(buf: Uint8Array, opts: { at: number }): number;
  write(buf: Uint8Array, opts: { at: number }): number;
  truncate(size: number): void;
  getSize(): number;
  flush(): void;
  close(): void;
}
type SyncFileHandle = FileSystemFileHandle & { createSyncAccessHandle(): Promise<SyncHandle> };

const nameOf = (file: string) => `${file.split("/").pop()}-${REVISION.slice(0, 8)}`;
const parts = (size: number) => Math.ceil(size / PART);

async function dir(): Promise<FileSystemDirectoryHandle | null> {
  try {
    if (!("createSyncAccessHandle" in FileSystemFileHandle.prototype)) return null;
    return await (await navigator.storage.getDirectory()).getDirectoryHandle(DIR, { create: true });
  } catch {
    return null; // no OPFS here (some private windows)
  }
}

/** Whether both weight files are complete on disk (then loading asks nothing and downloads nothing). */
export async function stored(): Promise<boolean> {
  const d = await dir();
  if (!d) return false;
  for (const w of Object.values(WEIGHTS)) {
    try {
      const marks = new Uint8Array(await (await (await d.getFileHandle(`${nameOf(w.file)}.parts`)).getFile()).arrayBuffer());
      if (marks.length !== parts(w.size) || !marks.every(Boolean)) return false;
    } catch {
      return false;
    }
  }
  return true;
}

/** A small file, from Cache Storage or downloaded into it. */
export async function small(file: string): Promise<ArrayBuffer> {
  const cache = await caches.open(CACHE).catch(() => null);
  const hit = await cache?.match(url(file));
  if (hit) return hit.arrayBuffer();
  const r = await fetch(url(file));
  if (!r.ok) throw new Error(`${file}: HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  await cache?.put(url(file), new Response(buf)).catch(() => {});
  return buf;
}

// One part, written to the file as it arrives
async function fetchPart(src: string, at: number, len: number, data: SyncHandle, onBytes: (n: number) => void) {
  for (let attempt = 1; ; attempt++) {
    let got = 0;
    try {
      const r = await fetch(src, { headers: { Range: `bytes=${at}-${at + len - 1}` } });
      if (r.status !== 206) throw new Error(`HTTP ${r.status} for a range of ${src}`);
      const reader = r.body!.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (got + value.byteLength > len) throw new Error("more bytes than asked for");
        data.write(value, { at: at + got });
        got += value.byteLength;
        onBytes(value.byteLength);
      }
      if (got !== len) throw new Error(`${got} of ${len} bytes`);
      return;
    } catch (e) {
      onBytes(-got); // counted again on the next attempt
      if (attempt >= ATTEMPTS) throw e;
      await new Promise((r) => setTimeout(r, 1000 * attempt));
    }
  }
}

/** A weight file as the engine's source: on disk (downloading what is missing), else straight from Hugging Face. */
export async function weights(w: { file: string; size: number }, onBytes: (n: number) => void): Promise<WeightsSource> {
  const d = await dir();
  if (!d) return httpSource(url(w.file)); // read over the network every time
  const name = nameOf(w.file), n = parts(w.size);
  const dataFile = (await d.getFileHandle(name, { create: true })) as SyncFileHandle;
  const marksFile = (await d.getFileHandle(`${name}.parts`, { create: true })) as SyncFileHandle;
  const data = await dataFile.createSyncAccessHandle();
  const marks = await marksFile.createSyncAccessHandle();
  try {
    if (marks.getSize() !== n || data.getSize() !== w.size) {
      marks.truncate(0);
      marks.truncate(n);
      data.truncate(w.size);
    }
    const done = new Uint8Array(n);
    marks.read(done, { at: 0 });
    for (let i = 0; i < n; i++) if (done[i]) onBytes(Math.min(PART, w.size - i * PART)); // already here
    const missing = [...done.keys()].filter((i) => !done[i]);
    let next = 0;
    await Promise.all(Array.from({ length: Math.min(CONNECTIONS, missing.length) }, async () => {
      while (next < missing.length) {
        const i = missing[next++];
        await fetchPart(url(w.file), i * PART, Math.min(PART, w.size - i * PART), data, onBytes);
        data.flush();
        marks.write(Uint8Array.of(1), { at: i });
        marks.flush();
      }
    }));
  } finally {
    data.close();
    marks.close();
  }
  const file = await dataFile.getFile();
  return {
    read: async (offset, bytes) => {
      const buf = await file.slice(offset, offset + bytes).arrayBuffer();
      if (buf.byteLength !== bytes) throw new Error("short read from the stored model file");
      return buf;
    },
  };
}
