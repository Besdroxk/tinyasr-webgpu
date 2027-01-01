// Long and difficult live sessions with a simulated clock: node test/live.test.mjs [uk] [zh]
import assert from 'node:assert/strict'; import fs from 'node:fs'; import path from 'node:path';
import { internals, device, wasm, model, modelDir, fleurs, join, wer } from './lib.mjs';
const I = await internals(), S = 16000, want = process.argv.slice(2); let failed = 0, seed = 7;
const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x40000000 - 1, sound = (s, f) => Float32Array.from({ length: s * S }, (_, i) => f(i));
const LIMIT = 27; // s: a re-decode covers at most the 20 s after which a region is cut, what arrives until then, and its context
for (const [name, lang, set] of [['en-ru-uk', 'uk', 'uk_ua'], ['zh', 'zh', 'cmn_hans_cn']]) {
  if (want.length ? !want.includes(lang) : lang !== 'uk' && !fs.existsSync(path.join(modelDir, name + '.tzf.gz'))) continue;
  let clock = 0;
  const x = (await WebAssembly.instantiate(fs.readFileSync(path.join(import.meta.dirname, '../wasm/tinyasr-core.wasm')), { env: { now: () => clock } })).instance.exports, m = new I.Mod(x);
  const tzf = I.parseTzf(model(name + '.tzf')), enc = new I.Encoder(new I.Gpu(await device()), tzf); await enc.warmUp();
  const models = m.loadModels(I.withoutEncoder(tzf, enc.d0, enc.dim), model('silero_vad.onnx'));
  /** `slow`: seconds a full pass takes per second of its audio. */
  const live = async (pcm, slow = 0) => {
    clock = 0; let longest = 0; const words = [], before = m.bytes;
    const encode = (k, id, f, t, l) => { if (k === I.FULL) { longest = Math.max(longest, t / 100); clock += (slow * t) / 100; } return k === I.FULL ? enc.full(f, t, l) : k === I.WINDOW ? enc.window(f, t, l) : enc.chunk(id, f, t, l); };
    const s = m.recognizer(lang, (l, e, n) => x.tinyasr_session_new(models, l, slow ? x.tinyasr_clock() : 0, 4, 0, e, n)), take = (r) => { for (const e of JSON.parse(r)) if (e.type === 'commit') words.push(...e.words); };
    for (let o = 0; o < pcm.length; o += 5120) { const c = pcm.subarray(o, o + 5120); take(await I.runTask(m, m.with([c], (p) => x.tinyasr_session_push_task(s, p, c.length)), enc.dim, encode)); }
    take(await I.runTask(m, x.tinyasr_session_finish_task(s), enc.dim, encode)); x.tinyasr_session_free(s);
    return { words, text: words.map((w) => (w.join ? '' : ' ') + w.text).join('').trim(), longest, grown: m.bytes - before };
  };
  const test = async (what, f) => { try { console.log(`ok   ${lang}: ${what}`, (await f()) ?? ''); } catch (e) { failed++; console.log(`FAIL ${lang}: ${what}\n  ${e.message.slice(0, 1000)}`); } };
  const us = fleurs(set, 18), trim = (d) => { let a = 0, b = d.length; while (a < b && Math.abs(d[a]) < 0.02) a++; while (b > a && Math.abs(d[b - 1]) < 0.02) b--; return d.subarray(a, b); };
  await live(us[0].pcm); // memory the recognizer needs in any case
  await test('five minutes of silence take no memory', async () => { const r = await live(sound(300, () => rnd() * 1e-4)); assert.equal(r.text, ''); assert.ok(r.grown < 2 ** 21, `${r.grown} bytes`); });
  await test('noises give no words', async () => { for (const f of [() => rnd() * 0.1, (i) => (i % 9000 < 60 ? rnd() * 0.6 : 0), (i) => 0.1 * Math.sin(i * 0.0471) + rnd() * 0.003]) assert.equal((await live(sound(20, f))).text, ''); });
  await test('speech after a minute of silence', async () => { const e = wer([us[0].text + ' ' + us[1].text], [(await live(join([new Float32Array(60 * S), us[0].pcm, new Float32Array(20 * S), us[1].pcm], 0))).text], lang === 'zh'); assert.ok(e < 30, `WER ${e}`); return `WER ${e.toFixed(1)} %`; });
  if (lang === 'zh') await test('characters before a mark keep their time', async () => { const { words } = await live(us[0].pcm), last = words.at(-1); assert.match(last.text, /[。？！]$/); assert.ok(last.end - last.start > 0.1, JSON.stringify(last)); });
  for (const slow of [0, 1]) await test(`speech without a pause, ${slow ? 'slow' : 'fast'} device`, async () => {
    const refs = [], got = []; let longest = 0;
    for (let k = 0; k < us.length; k += 6) { const g = us.slice(k, k + 6), r = await live(join(g.map((u) => trim(u.pcm)), 0.02), slow); refs.push(g.map((u) => u.text).join(' ')); got.push(r.text); longest = Math.max(longest, r.longest); }
    const e = wer(refs, got, lang === 'zh'); assert.ok(longest < LIMIT, `a pass of ${longest} s`); assert.ok(e < 30, `WER ${e}`); return `WER ${e.toFixed(1)} %, longest pass ${longest.toFixed(1)} s`;
  });
}
process.exit(failed ? 1 : 0);
