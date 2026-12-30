// Every length class, up to the longest segment the recognizer asks for (33 s), on a device with only WebGPU's default limits and no features. node test/limits.test.mjs [model...]
import { internals, model } from './lib.mjs'; import { create, globals } from 'webgpu';
Object.assign(globalThis, globals); const I = await internals(), g = create([]); let bad = 0;
for (const name of process.argv.length > 2 ? process.argv.slice(2) : ['en-ru-uk', 'bn']) {
  const d = await (await g.requestAdapter()).requestDevice(); d.addEventListener('uncapturederror', (e) => { bad++; console.log('ERROR', e.error.message.slice(0, 400)); });
  const gpu = new I.Gpu(d), enc = new I.Encoder(gpu, I.parseTzf(model(name + '.tzf'))); await enc.warmUp();
  for (const frames of [30, 700, 1500, 3320]) { const f = new Float32Array(frames * 80).map((_, i) => Math.sin(i * 0.37) * 3 - 8), t = performance.now(), r = await enc.full(f, frames, 0); const ok = r.data.length === r.frames * enc.dim && r.data.every(Number.isFinite) && r.data.some((v) => v !== 0); bad += !ok; console.log(name, frames, 'frames ->', r.frames, ok ? 'ok' : 'BAD', (performance.now() - t).toFixed(0), 'ms, GPU', (gpu.bytes / 2 ** 20).toFixed(0), 'MiB'); }
  await d.queue.onSubmittedWorkDone();
}
console.log(bad ? 'FAILED' : 'passed'); process.exit(bad ? 1 : 0);
