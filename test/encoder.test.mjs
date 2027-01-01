// The WebGPU encoder against the original CPU encoder (same features):
// node test/encoder.test.mjs [model] [lang] [fleurs] [--float]   --float: the CPU with float instead of int8 activations
import { internals, device, model, fleurs, wasm, join, dequantized, wer } from './lib.mjs';
const [name = 'en-ru-uk', lang = 'uk', set = 'uk_ua'] = process.argv.slice(2).filter((a) => a !== '--float'), float = process.argv.includes('--float');
const I = await internals(), dev = await device();
const x = await wasm(float ? '.cache/core-debug-relaxed.wasm' : '.cache/core-debug.wasm'), m = new I.Mod(x), vad = model('silero_vad.onnx');
const file = model(name + '.tzf'), tzf = I.parseTzf(file), gpu = new I.Gpu(dev);
let t0 = performance.now();
const enc = new I.Encoder(gpu, tzf); await enc.warmUp();
console.log(name, enc.kind, 'dim', enc.dim, 'load + warm-up', (performance.now() - t0).toFixed(0), 'ms, GPU', (gpu.bytes / 2 ** 20).toFixed(0), 'MiB');
const cpu = x.dbg_cpu_new(m.loadModels(float ? dequantized(I, file) : file, vad)), ext = m.loadModels(I.withoutEncoder(tzf, enc.d0, enc.dim), vad);
const KIND = ['full', 'window', 'chunk'], st = KIND.map(() => ({ n: 0, worst: 0, sum: 0, cpu: 0, gpu: 0 }));
const encode = async (kind, id, feats, t, lg) => {
  let a = performance.now();
  const g = await (kind === I.FULL ? enc.full(feats, t, lg) : kind === I.WINDOW ? enc.window(feats, t, lg) : enc.chunk(id, feats, t, lg));
  let b = performance.now(); const s = st[kind]; s.gpu += b - a;
  const te = m.with([feats], (p) => x.dbg_cpu_encode(cpu, kind, id, p, t, lg)); s.cpu += performance.now() - b;
  if (te !== g.frames) throw new Error(`frames ${g.frames}, expected ${te}`);
  const c = new Float32Array(x.memory.buffer, x.dbg_cpu_out(cpu), te * enc.dim);
  let d = 0, e = 0; for (let i = 0; i < c.length; i++) { d += (c[i] - g.data[i]) ** 2; e += c[i] ** 2; }
  const rel = Math.sqrt(d / e); s.n++; s.sum += rel; if (!(rel <= s.worst)) s.worst = rel;
  return g;
};
const newOne = (f) => m.with([lang], (l) => m.check('new', (e, n) => f(l, e, n)));
const pcm = join(fleurs(set, 2).map((s) => s.pcm));
const f = newOne((l, e, n) => x.tinyasr_file_new(ext, l, 4, e, n));
m.with([pcm], (p) => x.tinyasr_file_push(f, p, pcm.length)); x.tinyasr_file_finish(f);
for (let r; (r = await I.runTask(m, x.tinyasr_file_next_task(f), enc.dim, encode));) console.log('file:', JSON.parse(r).map((w) => w.text).join(' '));
const s = newOne((l, e, n) => x.tinyasr_session_new(ext, l, 0, 1, 0, e, n)); // no clock: the schedule is the same every time
const live = pcm.subarray(0, 16000 * 10); let text = [];
for (let o = 0; o <= live.length; o += 5120) {
  const c = live.subarray(o, o + 5120), last = o + 5120 >= live.length;
  const r = JSON.parse(await I.runTask(m, m.with([c], (p) => x.tinyasr_session_push_task(s, p, c.length)), enc.dim, encode));
  if (last) r.push(...JSON.parse(await I.runTask(m, x.tinyasr_session_finish_task(s), enc.dim, encode)));
  for (const e of r) if (e.type === 'commit') text.push(...e.words.map((w) => w.text));
  if (last) break;
}
console.log('live:', text.join(' '));
// the newest words of live captions: the streaming pass alone, on the GPU's chunks or windows
const langId = [...Array(x.tinyasr_lang_count(ext)).keys()].find((i) => m.str(x.tinyasr_lang(ext, i)) === lang), us = fleurs(set, 4), first = [];
for (const u of us) first.push(await I.runTask(m, m.with([u.pcm], (p) => x.dbg_stream_task(ext, langId, p, u.pcm.length)), enc.dim, encode));
const e1 = wer(us.map((u) => u.text), first); console.log('first pass:', first[0], `\n  WER ${e1.toFixed(1)} %`);
// The mean finds mistakes in the arithmetic; single blocks (mostly at pauses) amplify any rounding, in both implementations.
let ok = e1 < 35;
st.forEach((s, k) => { if (s.n) { console.log(`${KIND[k]}: ${s.n} runs, relative difference mean ${(s.sum / s.n).toExponential(2)} worst ${s.worst.toExponential(2)}; per run GPU ${(s.gpu / s.n).toFixed(1)} ms, CPU (1 thread) ${(s.cpu / s.n).toFixed(1)} ms`); ok &&= s.sum / s.n < (float ? 1e-3 : 0.1) && s.worst < (float ? 2e-2 : 0.5); } });
console.log('GPU peak', (gpu.peakBytes / 2 ** 20).toFixed(0), 'MiB', ok ? 'PASS' : 'FAIL'); process.exit(ok && !process.exitCode ? 0 : 1);
