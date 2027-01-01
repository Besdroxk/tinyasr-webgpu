// Shared by the Node tests and benchmarks: sources bundled on the fly, WebGPU from Dawn (npm `webgpu`), FLEURS audio.
import fs from 'node:fs'; import path from 'node:path'; import zlib from 'node:zlib'; import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
export const root = path.resolve(import.meta.dirname, '..');
const at = (...p) => path.join(root, ...p);
fs.mkdirSync(at('.cache'), { recursive: true });

/** The library's internals as one module (src/ needs no build before a test). */
export async function internals() {
  const out = at('.cache', `internals-${process.pid}.mjs`);
  await build({ stdin: { contents: ['webgpu/encoder', 'webgpu/runtime', 'webgpu/tzf', 'core/module', 'core/tasks'].map((f) => `export * from './src/${f}.ts';`).join('\n'), resolveDir: root }, bundle: true, format: 'esm', outfile: out, target: 'es2022', logLevel: 'error' });
  const m = await import(pathToFileURL(out)); fs.unlinkSync(out);
  return m;
}
let gpuObj;
export async function device(features = []) {
  const { create, globals } = await import('webgpu'); Object.assign(globalThis, globals);
  gpuObj ??= create([]); // must outlive the device
  const a = await gpuObj.requestAdapter({ powerPreference: 'high-performance' });
  const d = await a.requestDevice({ requiredFeatures: features.filter((f) => a.features.has(f)), requiredLimits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize, maxStorageBuffersPerShaderStage: 8 } });
  d.addEventListener('uncapturederror', (e) => { console.error('WebGPU error:', e.error.message.slice(0, 1500)); process.exitCode = 1; });
  return d;
}
export const modelDir = process.env.TINYASR_MODELS ?? (fs.existsSync(at('.upstream/tinyasr/models')) ? at('.upstream/tinyasr/models') : at('models'));
export const model = (f) => new Uint8Array(zlib.gunzipSync(fs.readFileSync(path.join(modelDir, f + '.gz'))));
export function wav(file) {
  const b = fs.readFileSync(file); let p = 12, fmt;
  while (p + 8 <= b.length) {
    const id = b.toString('latin1', p, p + 4), n = b.readUInt32LE(p + 4); p += 8;
    if (id === 'fmt ') fmt = { tag: b.readUInt16LE(p), ch: b.readUInt16LE(p + 2), rate: b.readUInt32LE(p + 4), bits: b.readUInt16LE(p + 14) };
    if (id === 'data') {
      if (p + n > b.length) return null; // cut off (partial download)
      if (fmt.rate !== 16000 || fmt.ch !== 1) throw new Error('16 kHz mono expected');
      return fmt.bits === 32 ? new Float32Array(b.buffer.slice(b.byteOffset + p, b.byteOffset + p + n)) : Float32Array.from(new Int16Array(b.buffer.slice(b.byteOffset + p, b.byteOffset + p + n)), (v) => v / 32768);
    }
    p += n + (n & 1);
  }
  return null;
}
/** FLEURS test samples in .cache/audio (scripts/get-audio.sh): [{ file, pcm, text }]. */
export function fleurs(lang, max = Infinity) {
  const d = at('.cache/audio', lang), out = [];
  for (const l of fs.readFileSync(path.join(d, 'test.tsv'), 'utf8').split('\n')) {
    const [, file, , norm] = l.split('\t');
    if (out.length >= max) break;
    if (!file || !fs.existsSync(path.join(d, file))) continue;
    const pcm = wav(path.join(d, file));
    if (pcm) out.push({ file, pcm, text: norm });
  }
  return out;
}
export async function wasm(file) {
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(at(file)), { env: { now: () => performance.now() / 1000 } });
  return instance.exports;
}
/** One f32 array out of several, with `gap` s of silence between. */
export function join(xs, gap = 0.8) {
  const g = Math.round(gap * 16000), out = new Float32Array(xs.reduce((a, x) => a + x.length + g, 0)); let o = 0;
  for (const x of xs) { out.set(x, o); o += x.length + g; }
  return out;
}

/** The same model with every integer tensor written out as f32: the original CPU code then computes with float activations. */
export function dequantized(I, file) {
  const m = I.parseTzf(file), te = new TextEncoder(), parts = []; let at = 0;
  const raw = (b) => { parts.push(b); at += b.length; };
  const u32 = (v) => raw(new Uint8Array(Uint32Array.of(v).buffer)), str = (s) => { const b = te.encode(s); raw(new Uint8Array(Uint16Array.of(b.length).buffer)); raw(b); };
  raw(te.encode('TZF' + m.version)); u32(m.cfg.size); for (const [k, v] of m.cfg) { str(k); u32(v >>> 0); }
  if (m.version >= 3) { u32(m.text.size); for (const [k, v] of m.text) { str(k); str(v); } }
  u32(m.tensors.size);
  for (const t of m.tensors.values()) { str(t.name); raw(Uint8Array.of(0, t.dims.length)); t.dims.forEach(u32); raw(new Uint8Array((4 - (at & 3)) & 3)); raw(new Uint8Array(I.toF32(t).buffer)); }
  raw(m.pieces);
  const out = new Uint8Array(at); let o = 0; for (const b of parts) { out.set(b, o); o += b.length; } return out;
}
/** Word error rate in percent (characters for text without spaces). */
export function wer(refs, texts, chars = false) {
  const words = (s) => { s = s.normalize('NFC').toLowerCase().replace(/[’ʼ`]/g, "'").replace(/[^\p{L}\p{M}\p{N}']+/gu, ' ').trim(); return chars ? [...s.replaceAll(' ', '')] : s.split(' ').filter(Boolean); };
  let errors = 0, n = 0;
  refs.forEach((ref, i) => {
    const a = words(ref), b = words(texts[i]); let p = Array.from({ length: b.length + 1 }, (_, j) => j);
    a.forEach((w, k) => { const q = [k + 1]; b.forEach((v, j) => q.push(Math.min(p[j + 1] + 1, q[j] + 1, p[j] + (w !== v)))); p = q; });
    errors += p[b.length]; n += a.length;
  });
  return (100 * errors) / n;
}
