// Accuracy on FLEURS test recordings: the WebGPU backend against the original WebAssembly build, same audio, model and parameters.
// node bench/accuracy.mjs <model> <lang> <fleurs set> [file|stream] [max]   writes bench/results/accuracy-*.json
import fs from 'node:fs'; import { open, b64, helpers } from '../test/browser.mjs'; import { fleurs, root } from '../test/lib.mjs';
const [model, lang, set, mode = 'file', max = '1000'] = process.argv.slice(2), data = fleurs(set, +max);
const norm = (s) => s.normalize('NFC').toLowerCase().replace(/[’ʼ`]/g, "'").replace(/[^\p{L}\p{M}\p{N}']+/gu, ' ').replace(/(^|\s)'+|'+(\s|$)/g, ' ').replace(/\s+/g, ' ').trim();
/** Levenshtein: distance and the aligned pairs of equal items. */
export function align(a, b) {
  const D = Array.from({ length: a.length + 1 }, (_, i) => { const r = new Uint32Array(b.length + 1); r[0] = i; return r; }); for (let j = 0; j <= b.length; j++) D[0][j] = j;
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] !== b[j - 1]));
  const pairs = []; let i = a.length, j = b.length; while (i && j) { if (a[i - 1] === b[j - 1] && D[i][j] === D[i - 1][j - 1]) { pairs.push([--i, --j]); } else if (D[i][j] === D[i - 1][j - 1] + 1) { i--; j--; } else if (D[i][j] === D[i - 1][j] + 1) i--; else j--; }
  return { d: D[a.length][b.length], pairs };
}
const b = await open(), out = {};
await b.page.evaluate(`${helpers} (async () => { globalThis.L = await import('/dist/index.js'); globalThis.A = {}; for (const backend of ['webgpu', 'wasm']) A[backend] = await L.TinyAsr.create({ modelBaseUrl: '/models/', model: ${JSON.stringify(model)}, backend }); })()`);
await Promise.all(['webgpu', 'wasm'].map(async (backend) => {
  out[backend] = [];
  for (const u of data) out[backend].push(await b.page.evaluate(async ([backend, s, language, mode]) => {
    const x = pcm(s), a = A[backend];
    if (a.info.backend !== backend) throw new Error('wrong backend');
    if (mode === 'file') { const r = await a.transcribe(x, { language }); return { text: r.text, words: r.words }; }
    const st = a.stream({ language, adaptive: false }); for (let o = 0; o < x.length; o += 1600) st.push(x.subarray(o, o + 1600)); const r = await st.finish(); return { text: r.text, words: r.words };
  }, [backend, b64(u.pcm), lang, mode]));
}));
await b.close();
const score = (xs) => { let we = 0, wn = 0, ce = 0, cn = 0; xs.forEach((x, i) => { const r = norm(data[i].text), h = norm(x.text), a = r.split(' '); we += align(a, h.split(' ')).d; wn += a.length; ce += align([...r], [...h]).d; cn += [...r].length; }); return { wer: +(100 * we / wn).toFixed(2), cer: +(100 * ce / cn).toFixed(2), errors: we, words: wn }; };
const dt = []; let same = 0, diff = 0, words = 0;
out.webgpu.forEach((g, i) => { const c = out.wasm[i], gw = g.words.map((w) => norm(w.text)), cw = c.words.map((w) => norm(w.text)); same += g.text === c.text; const al = align(cw, gw); diff += al.d; words += cw.length; for (const [p, q] of al.pairs) dt.push(Math.abs(c.words[p].start - g.words[q].start), Math.abs(c.words[p].end - g.words[q].end)); });
dt.sort((x, y) => x - y);
const r = { model, lang, mode, recordings: data.length, minutes: +(data.reduce((a, u) => a + u.pcm.length, 0) / 960000).toFixed(1), browser: b.version, webgpu: score(out.webgpu), wasm: score(out.wasm), identicalTexts: same, differentWordsPercent: +(100 * diff / words).toFixed(2), wordTimes: { compared: dt.length, equalPercent: +(100 * dt.filter((x) => x < 0.005).length / dt.length).toFixed(1), within40msPercent: +(100 * dt.filter((x) => x <= 0.0401).length / dt.length).toFixed(1), meanMs: +(1000 * dt.reduce((a, x) => a + x, 0) / dt.length).toFixed(1), maxMs: Math.round(1000 * dt.at(-1)) } };
fs.mkdirSync(root + '/bench/results', { recursive: true }); fs.writeFileSync(`${root}/bench/results/accuracy-${lang}-${mode}.json`, JSON.stringify(r, null, 1) + '\n');
fs.writeFileSync(`${root}/.cache/logs/texts-${lang}-${mode}.txt`, data.map((u, i) => `REF ${u.text}\nGPU ${out.webgpu[i].text}\nCPU ${out.wasm[i].text}\n`).join('\n'));
console.log(JSON.stringify(r));
