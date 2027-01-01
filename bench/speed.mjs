// Speed and memory: both backends, the last version's WebGPU and the original WebAssembly build (relaxed SIMD), each with 1 and 4 CPU threads. Run it alone on the machine.
// node bench/speed.mjs [model] [lang] [fleurs set]   writes bench/results/speed-*.json
import fs from 'node:fs'; import os from 'node:os'; import { open, b64, helpers } from '../test/browser.mjs'; import { fleurs, join, root } from '../test/lib.mjs'; import { NOW, ORIGINAL } from './original.mjs';
const [model = 'en-ru-uk', lang = 'uk', set = 'uk_ua'] = process.argv.slice(2);
const us = fleurs(set, 12).map((u) => u.pcm), pcm = join(us.slice(0, 8)).subarray(0, 60 * 16000), warm = join(us.slice(10)).subarray(0, 20 * 16000), out = { model, audioSeconds: pcm.length / 16000, cpu: os.cpus()[0].model.trim(), os: os.version(), configurations: {} };
const KINDS = [['webgpu', NOW, 'webgpu'], ['wasm', NOW, 'wasm'], ['webgpu 0.1.1', ORIGINAL, 'webgpu'], ['original', ORIGINAL, 'wasm']];
for (const [name, library, o] of KINDS.flatMap(([kind, library, backend]) => [1, 4].map((threads) => [`${kind}, ${threads} thread${threads > 1 ? 's' : ''}`, library, { backend, threads }]))) {
  const b = await open({ isolated: true }); out.browser = b.version;
  await b.page.evaluate(helpers + `globalThis.X = pcm(${JSON.stringify(b64(pcm))}); globalThis.W = pcm(${JSON.stringify(b64(warm))}); (async () => { globalThis.L = await import('${library}'); })()`);
  const r = await b.page.evaluate(async ([model, language, o]) => {
    const now = () => performance.now(), c = { modelBaseUrl: '/models/', model, ...o }, load = [];
    // Every measurement has a recognizer of its own, warmed up with other speech: it must not know the text already.
    let a; const fresh = async (first) => { if (!first) await a.dispose(); const t = now(); a = await L.TinyAsr.create(c); load.push({ total: Math.round(now() - t), files: Math.round(a.info.timing.download), prepare: Math.round(a.info.timing.load) }); await a.transcribe(W, { language }); const w = a.stream({ language, adaptive: false }); await w.push(W.subarray(0, 80000)); await w.finish(); };
    const med = (v) => v.sort((x, y) => x - y)[v.length >> 1], file = {}; await fresh(true);
    for (const beam of [4, 1]) { const ts = []; for (let i = 0; i < 3; i++) { await fresh(); ts.push((await a.transcribe(X, { language, beam })).elapsed); } file['beam' + beam] = med(ts); }
    // streaming as fast as it goes: the cost of each 100 ms of audio
    let ts, all; { const runs = []; for (let i = 0; i < 3; i++) { await fresh(); const s = a.stream({ language, adaptive: false }), ts = [], t0 = now(), n = 30 * 16000; for (let p = 0; p < n; p += 1600) { const t = now(); await s.push(X.subarray(p, p + 1600)); ts.push(now() - t); } await s.finish(); runs.push([now() - t0, ts.sort((x, y) => x - y)]); } [all, ts] = runs.sort((x, y) => x[0] - y[0])[1]; }
    await fresh();
    // in real time: how far the results are behind the audio
    const q = a.stream({ language }), lag = [], T0 = now(); let pend = []; for (let p = 0; p < 12 * 16000; p += 1600) { const due = T0 + (p + 1600) / 16; const w = due - now(); if (w > 0) await new Promise((r) => setTimeout(r, w)); pend.push(q.push(X.subarray(p, p + 1600)).then(() => lag.push(now() - due))); } await Promise.all(pend); const tf = now(); await q.finish(); const fin = now() - tf; lag.sort((x, y) => x - y);
    const at = (v, p) => +v[Math.min(v.length - 1, Math.floor(v.length * p))].toFixed(1);
    const memory = await a.memory(); const info = a.info; await a.dispose();
    return { info, load, file60s: { beam4s: +file.beam4.toFixed(3), beam1s: +file.beam1.toFixed(3), rtfBeam4: +(file.beam4 / (X.length / 16000)).toFixed(4) }, stream: { rtf: +(all / 30000).toFixed(4), per100ms: { p50: at(ts, .5), p95: at(ts, .95), max: at(ts, 1) } }, live: { lagMs: { p50: at(lag, .5), p95: at(lag, .95), max: at(lag, 1) }, finishMs: +fin.toFixed(1) }, memoryMiB: Object.fromEntries(Object.entries(memory).map(([k, v]) => [k, +(v / 2 ** 20).toFixed(1)])) };
  }, [model, lang, o]);
  await b.close(); out.configurations[name] = r; const { info, ...rest } = r; console.log(name, `(${info.backend}, ${info.threads} threads)`, JSON.stringify(rest));
}
fs.mkdirSync(root + '/bench/results', { recursive: true }); fs.writeFileSync(`${root}/bench/results/speed-${model}.json`, JSON.stringify(out, null, 1) + '\n');
