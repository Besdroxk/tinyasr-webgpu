/** Files from URLs or memory: progress, cache, integrity check, gunzip. */
import { TinyAsrError, message } from '../errors.js';
import type { AssetName, ProgressInfo } from '../types.js';

export interface FileRef {
  asset: AssetName;
  source: string | ArrayBuffer | Uint8Array | Blob;
  size?: number;
  sha256?: string;
}

export interface LoadContext {
  cache: boolean;
  signal: AbortSignal;
  progress(p: ProgressInfo): void;
}

const CACHE = 'tinyasr-files-v1';

async function openCache(): Promise<Cache | undefined> {
  // Cache Storage can be missing (insecure context) or refuse (private windows, quota): then without it
  try { return typeof caches === 'undefined' ? undefined : await caches.open(CACHE); } catch { return undefined; }
}

async function read(res: Response, total: number, on: (n: number) => void): Promise<Uint8Array<ArrayBuffer>> {
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  let buf = new Uint8Array(total || 1 << 20), n = 0;
  const r = res.body.getReader();
  for (;;) {
    const { done, value } = await r.read();
    if (done) break;
    if (n + value.length > buf.length) { const b = new Uint8Array(Math.max(buf.length * 2, n + value.length)); b.set(buf.subarray(0, n)); buf = b; }
    buf.set(value, n);
    n += value.length;
    on(n);
  }
  return n === buf.length ? buf : buf.slice(0, n);
}

async function gunzip(b: Uint8Array<ArrayBuffer>): Promise<Uint8Array<ArrayBuffer>> {
  if (b[0] !== 0x1f || b[1] !== 0x8b) return b; // plain, or already decoded by the browser (Content-Encoding)
  const size = new DataView(b.buffer, b.byteOffset + b.length - 4).getUint32(0, true);
  return read(new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))), size < b.length * 20 ? size : 0, () => {});
}

export async function loadFile(f: FileRef, c: LoadContext): Promise<Uint8Array<ArrayBuffer>> {
  const { source, asset } = f;
  let bytes: Uint8Array<ArrayBuffer>;
  const report = (phase: ProgressInfo['phase'], loaded: number, total: number, cached = false) => c.progress({ phase, asset, loaded, total, cached });
  if (typeof source === 'string') {
    const cache = c.cache ? await openCache() : undefined;
    const hit = await cache?.match(source).catch(() => undefined);
    c.signal.throwIfAborted();
    let res = hit;
    if (!res) {
      try {
        res = await fetch(source, { signal: c.signal });
      } catch (e) {
        c.signal.throwIfAborted();
        throw new TinyAsrError('MODEL_DOWNLOAD', `could not download ${source}: ${message(e)}`, { cause: e });
      }
      if (!res.ok) throw new TinyAsrError('MODEL_DOWNLOAD', `could not download ${source}: HTTP ${res.status}`);
    }
    // Content-Length counts the encoded bytes: no use for the size if the browser decodes them
    const total = res.headers.get('content-encoding') ? f.size ?? 0 : Number(res.headers.get('content-length')) || f.size || 0;
    try {
      report('download', 0, total, !!hit);
      let last = 0;
      bytes = await read(res, total, (n) => { const now = performance.now(); if (now - last > 50) { last = now; report('download', n, Math.max(total, n), !!hit); } });
    } catch (e) {
      c.signal.throwIfAborted();
      throw new TinyAsrError('MODEL_DOWNLOAD', `the download of ${source} broke off: ${message(e)}`, { cause: e });
    }
    if (!hit) {
      if (f.sha256 && globalThis.crypto?.subtle && bytes[0] === 0x1f) {
        const h = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), (v) => v.toString(16).padStart(2, '0')).join('');
        if (h !== f.sha256) throw new TinyAsrError('MODEL_INTEGRITY', `${source} is not the expected file (SHA-256 ${h})`);
      }
      // a full disk must not stop recognition
      await cache?.put(source, new Response(bytes, { headers: { 'content-length': String(bytes.length), 'content-type': 'application/octet-stream' } })).catch(() => {});
    }
    report('download', bytes.length, bytes.length, !!hit);
  } else {
    bytes = source instanceof Blob ? new Uint8Array(await source.arrayBuffer()) : source instanceof ArrayBuffer ? new Uint8Array(source) : new Uint8Array(source);
  }
  c.signal.throwIfAborted();
  report('load', bytes.length, bytes.length);
  try {
    return await gunzip(bytes);
  } catch (e) {
    throw new TinyAsrError('MODEL_FORMAT', `the ${asset} file is damaged: ${message(e)}`, { cause: e });
  }
}

export async function clearFiles(): Promise<boolean> {
  return typeof caches === 'undefined' ? false : caches.delete(CACHE);
}
