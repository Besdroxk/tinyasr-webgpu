// Accuracy on FLEURS test recordings: both backends against the original WebAssembly build, same audio, model and parameters.
// node bench/accuracy.mjs <model> <lang> <fleurs set> [file|stream] [max]   writes bench/results/accuracy-*.json
import fs from 'node:fs'; import { open, b64, helpers } from '../test/browser.mjs'; import { fleurs, root } from '../test/lib.mjs'; import { NOW, ORIGINAL } from './original.mjs';
const [model, lang, set, mode = 'file', max = '1000'] = process.argv.slice(2), data = fleurs(set, +max);
const norm = (s) => s.normalize('NFC').toLowerCase().replace(/[’ʼ`]/g, "'").replace(/[^\p{L}\p{M}\p{N}']+/gu, ' ').replace(/(^|\s)'+|'+(\s|$)/g, ' ').replace(/\s+/g, ' ').trim(), words = (s) => (/^(zh|ja)/.test(lang) ? [...norm(s).replaceAll(' ', '')] : norm(s).split(' '));
/** Levenshtein: distance and the aligned pairs of equal items. */
export function align(a, b) {
  const D = Array.from({ length: a.length + 1 }, (_, i) => { const r = new Uint32Array(b.length + 1); r[0] = i; return r; }); for (let j = 0; j <= b.length; j++) D[0][j] = j;
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] !== b[j - 1]));
  const pairs = []; let i = a.length, j = b.length; while (i && j) { if (a[i - 1] === b[j - 1] && D[i][j] === D[i - 1][j - 1]) { pairs.push([--i, --j]); } else if (D[i][j] === D[i - 1][j - 1] + 1) { i--; j--; } else if (D[i][j] === D[i - 1][j] + 1) i--; else j--; }
  return { d: D[a.length][b.length], pairs };
}
const b = await open(), out = {}, KINDS = { webgpu: [NOW, 'webgpu'], wasm: [NOW, 'wasm'], original: [ORIGINAL, 'wasm'] };
await b.page.evaluate(`${helpers} (async () => { globalThis.A = {}; for (const [kind, [library, backend]] of Object.entries(${JSON.stringify(KINDS)})) A[kind] = await (await import(library)).TinyAsr.create({ modelBaseUrl: '/models/', model: ${JSON.stringify(model)}, backend }); })()`);
await Promise.all(Object.entries(KINDS).map(async ([kind, [, backend]]) => {
  out[kind] = [];
  for (const u of data) out[kind].push(await b.page.evaluate(async ([kind, backend, s, language, mode]) => {
    const x = pcm(s), a = A[kind];
    if (a.info.backend !== backend) throw new Error('wrong backend');
    if (mode === 'file') { const r = await a.transcribe(x, { language }); return { text: r.text, words: r.words }; }
    const st = a.stream({ language, adaptive: false }); for (let o = 0; o < x.length; o += 1600) st.push(x.subarray(o, o + 1600)); const r = await st.finish(); return { text: r.text, words: r.words };
  }, [kind, backend, b64(u.pcm), lang, mode]));
}));
await b.close();
const chars = (s) => [...(/^(zh|ja)/.test(lang) ? s.replaceAll(' ', '') : s)];
const score = (xs) => { let we = 0, wn = 0, ce = 0, cn = 0; xs.forEach((x, i) => { const r = norm(data[i].text), h = norm(x.text), a = words(data[i].text); we += align(a, words(x.text)).d; wn += a.length; ce += align(chars(r), chars(h)).d; cn += chars(r).length; }); return { wer: +(100 * we / wn).toFixed(2), cer: +(100 * ce / cn).toFixed(2), errors: we, words: wn }; };
const dt = []; let same = 0, diff = 0, total = 0;
out.webgpu.forEach((g, i) => { const c = out.original[i], gw = g.words.map((w) => norm(w.text)), cw = c.words.map((w) => norm(w.text)); same += g.text === c.text; const al = align(cw, gw); diff += al.d; total += cw.length; for (const [p, q] of al.pairs) dt.push(Math.abs(c.words[p].start - g.words[q].start), Math.abs(c.words[p].end - g.words[q].end)); });
dt.sort((x, y) => x - y);
const r = { model, lang, mode, recordings: data.length, minutes: +(data.reduce((a, u) => a + u.pcm.length, 0) / 960000).toFixed(1), browser: b.version, webgpu: score(out.webgpu), wasm: score(out.wasm), original: score(out.original), identicalTexts: same, differentWordsPercent: +(100 * diff / total).toFixed(2), wordTimes: { compared: dt.length, equalPercent: +(100 * dt.filter((x) => x < 0.005).length / dt.length).toFixed(1), within40msPercent: +(100 * dt.filter((x) => x <= 0.0401).length / dt.length).toFixed(1), meanMs: +(1000 * dt.reduce((a, x) => a + x, 0) / dt.length).toFixed(1), maxMs: Math.round(1000 * dt.at(-1)) } };
fs.mkdirSync(root + '/bench/results', { recursive: true }); fs.writeFileSync(`${root}/bench/results/accuracy-${lang}-${mode}.json`, JSON.stringify(r, null, 1) + '\n');
fs.writeFileSync(`${root}/.cache/logs/texts-${lang}-${mode}.txt`, data.map((u, i) => `REF ${u.text}\nGPU ${out.webgpu[i].text}\nCPU ${out.wasm[i].text}\nORIGINAL ${out.original[i].text}\n`).join('\n'));
console.log(JSON.stringify(r));
