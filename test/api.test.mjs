// The public API in a real browser. node test/api.test.mjs [group...]   groups: webgpu wasm threads nogpu
import assert from 'node:assert/strict';
import { open, b64, helpers } from './browser.mjs'; import { fleurs, join } from './lib.mjs';
const want = process.argv.slice(2), uk = fleurs('uk_ua', 3), en = fleurs('en_us', 2), ru = fleurs('ru_ru', 2);
let failed = 0;
const norm = (s) => s.toLowerCase().replace(/[^\p{L}\p{N}' ]+/gu, ' ').replace(/\s+/g, ' ').trim();
const near = (got, ref, what, most = 0.3) => { const g = norm(got).split(' '), r = norm(ref).split(' '); let row = r.map((_, i) => i); row.push(r.length); for (let i = 1; i <= g.length; i++) { let d = row[0]; row[0] = i; for (let j = 1; j <= r.length; j++) { const t = row[j]; row[j] = Math.min(row[j] + 1, row[j - 1] + 1, d + (g[i - 1] !== r[j - 1])); d = t; } } const w = row[r.length] / r.length; assert.ok(w <= most, `${what}: WER ${w.toFixed(2)}\n   got ${got}\n   ref ${ref}`); };
async function group(name, opts, tests) {
  if (want.length && !want.includes(name)) return;
  const b = await open(opts), t = { ...b, run: (f, a) => b.page.evaluate(f, a) };
  await t.run(`${helpers} (async () => { globalThis.L = await import('/dist/index.js'); globalThis.base = { modelBaseUrl: '/models/' };
    globalThis.fails = async (f) => { try { await f(); } catch (e) { return { name: e.name, code: e.code, message: e.message }; } return null; }; })()`);
  await t.run((a) => { for (const k in a) globalThis[k] = pcm(a[k]); }, { UK: b64(join(uk.map((s) => s.pcm))), UK1: b64(uk[0].pcm), EN: b64(en[0].pcm), RU: b64(ru[0].pcm), JERRY: b64(fleurs('uk_ua', 14).find((s) => s.text.includes('джеррі')).pcm), LITTORAL: b64(fleurs('en_us', 8).find((s) => s.text.includes('littoral')).pcm) });
  for (const [n, f] of Object.entries(tests)) { const t0 = performance.now(); try { await f(t); console.log(`ok   ${name}: ${n} (${(performance.now() - t0).toFixed(0)} ms)`); } catch (e) { failed++; console.log(`FAIL ${name}: ${n}\n  ${e.message.slice(0, 1500)}`); } }
  await b.close();
}
const common = (backend) => ({
  'loads with progress, says what runs': async (t) => {
    const r = await t.run(async (backend) => { const p = []; globalThis.A = await L.TinyAsr.create({ ...base, model: 'en-ru-uk', backend, onProgress: (x) => p.push(x) }); return { info: A.info, p }; }, backend);
    console.log('    ', JSON.stringify(r.info));
    assert.equal(r.info.backend, backend); assert.equal(r.info.components.encoder, backend); assert.deepEqual(r.info.languages, ['en', 'ru', 'uk']); assert.equal(r.info.fallbackReason, undefined);
    const m = r.p.filter((x) => x.asset === 'model' && x.phase === 'download'); assert.ok(m.length >= 2 && m.at(-1).loaded === m.at(-1).total && m[0].loaded === 0); assert.equal(r.p.at(-1).phase, 'ready');
  },
  'transcribes Ukrainian, English, Russian': async (t) => {
    for (const [v, lang, ref] of [['UK', 'uk', uk.map((s) => s.text).join(' ')], ['EN', 'en', en[0].text], ['RU', 'ru', ru[0].text]]) {
      const r = await t.run(async ([v, language]) => { const seg = []; const r = await A.transcribe(globalThis[v], { language, onSegment: (s) => seg.push(s.text) }); return { ...r, seg, same: globalThis[v].length > 0 }; }, [v, lang]);
      near(r.text, ref, lang); assert.ok(r.same, 'the caller\'s audio must stay'); assert.equal(r.seg.length, r.segments.length); assert.match(r.text, /[.?!]$/); assert.match(r.text, /^\p{Lu}|^\p{N}/u);
      let last = 0; for (const w of r.words) { assert.ok(w.start >= last - 0.011 && w.end >= w.start && w.end <= r.duration + 0.05, JSON.stringify(w)); last = w.start; }
    }
  },
  'streams: interim words, commits, the end': async (t) => {
    const r = await t.run(async () => {
      const s = A.stream({ language: 'uk' }), seen = { interim: 0, commit: 0, eou: 0, update: 0 };
      s.on('event', (e) => { if (e.type === 'partial' && e.open.length + e.tail.length) seen.interim++; if (e.type in seen) seen[e.type]++; }); s.on('update', () => seen.update++);
      for (let o = 0; o < UK.length; o += 3200) s.push(UK.subarray(o, o + 3200)); // no waiting: calls queue
      const b0 = s.backlog, f = await s.finish(); return { ...f, seen, backlog: [b0, s.backlog], after: await fails(() => s.push(EN)) };
    });
    near(r.text, uk.map((s) => s.text).join(' '), 'stream'); assert.ok(r.seen.interim > 10 && r.seen.commit >= 3 && r.seen.eou >= 1, JSON.stringify(r.seen)); assert.equal(r.after.code, 'DISPOSED'); assert.ok(r.backlog[0] > 5 && r.backlog[1] === 0, `backlog ${r.backlog}`);
  },
  'two sessions and a file at once do not mix': async (t) => {
    const r = await t.run(async () => { const go = async (language, x) => { const s = A.stream({ language }); for (let o = 0; o < x.length; o += 8000) await s.push(x.subarray(o, o + 8000)); return (await s.finish()).text; }; const [a, b, c] = await Promise.all([go('en', EN), go('ru', RU), A.transcribe(UK1, { language: 'uk' })]); return [a, b, c.text]; });
    near(r[0], en[0].text, 'en'); near(r[1], ru[0].text, 'ru'); near(r[2], uk[0].text, 'uk');
  },
  'identifies languages; auto in files and streams': async (t) => {
    const r = await t.run(async () => { const s = A.stream({ language: 'auto' }); let got; s.on('language', (l) => { got = l; }); for (let o = 0; o < RU.length; o += 8000) s.push(RU.subarray(o, o + 8000)); const f = await s.finish(); return { uk: await A.detectLanguage(UK1), en: await A.detectLanguage(EN), none: await A.detectLanguage(new Float32Array(48000)), file: (await A.transcribe(EN, { language: 'auto' })).language, stream: got.language, text: f.text }; });
    assert.equal(r.uk.language, 'uk'); assert.equal(r.en.language, 'en'); assert.equal(r.none, null); assert.equal(r.file, 'en'); assert.equal(r.stream, 'ru'); near(r.text, ru[0].text, 'auto stream');
  },
  'phrases and context change what is heard, in files and streams, with beam 1 too': async (t) => {
    const r = await t.run(async () => {
      const file = (x, language, o) => A.transcribe(x, { language, ...o }).then((r) => r.text), live = async (x, language, o) => { const s = A.stream({ language, ...o }); await s.push(x); return (await s.finish()).text; };
      const many = Array.from({ length: 1023 }, (_, i) => `Назва${i} Товар${i}`), jerry = { phrases: [...many, 'Джеррі'] };
      return { without: await file(JERRY, 'uk'), jerry: [await file(JERRY, 'uk', { context: jerry }), await file(JERRY, 'uk', { beam: 1, context: jerry }), await live(JERRY, 'uk', { context: jerry }), await file(JERRY, 'uk', { context: { title: 'Джеррі' } })], littoral: await file(LITTORAL, 'en', { context: { phrases: ['littoral'] } }), other: [await file(UK1, 'uk'), await file(UK1, 'uk', { context: { phrases: ['Джеррі', 'Каталонія'] } })] };
    });
    assert.doesNotMatch(r.without, /Джеррі/); for (const x of r.jerry) assert.match(x, /ураган Джеррі/); assert.match(r.littoral, /largest littoral mangrove/); assert.equal(r.other[1], r.other[0], 'phrases nobody says');
  },
  'locales, broken samples': async (t) => {
    const r = await t.run(async () => { const bad = Float32Array.from(EN); bad[20000] = NaN; bad[40000] = Infinity; const s = A.stream({ language: 'en_GB' }); await s.push(bad); const f = await A.transcribe(bad, { language: 'en-US' }); return { file: f.text, language: f.language, live: (await s.finish()).text, de: await fails(() => A.transcribe(EN, { language: 'de-DE' })) }; });
    near(r.file, en[0].text, 'file'); near(r.live, en[0].text, 'live'); assert.equal(r.language, 'en'); assert.equal(r.de.code, 'LANGUAGE');
  },
  'silence, noise and nothing give no words': async (t) => {
    const r = await t.run(async () => { const noise = Float32Array.from({ length: 80000 }, (_, i) => 0.003 * Math.sin(i * i * 0.7)); const s = A.stream({ language: 'en' }); await s.push(noise); return [await A.transcribe(new Float32Array(64000), { language: 'en' }), await A.transcribe(new Float32Array(0), { language: 'en' }), await A.transcribe(noise, { language: 'en' }), await s.finish()].map((x) => x.text); });
    assert.deepEqual(r, ['', '', '', '']);
  },
  'cancels': async (t) => {
    const r = await t.run(async () => { const long = new Float32Array(UK.length * 6); for (let i = 0; i < 6; i++) long.set(UK, i * UK.length); const c = new AbortController(); let n = 0; const e = await fails(() => A.transcribe(long, { language: 'uk', signal: c.signal, onSegment: () => { if (++n === 2) c.abort(); } })); const s = A.stream({ language: 'uk' }); const p = fails(() => s.push(UK)); await s.abort(); return { e, n, p: await p, still: (await A.transcribe(EN, { language: 'en' })).text }; });
    assert.equal(r.e.name, 'AbortError'); assert.ok(r.n <= 4, `${r.n} pieces after the cancellation`); assert.equal(r.p.name, 'AbortError'); near(r.still, en[0].text, 'after cancelling');
  },
  'explains mistakes': async (t) => {
    const r = await t.run(async () => ({ none: await fails(() => A.transcribe(EN)), wrong: await fails(() => A.transcribe(EN, { language: 'de' })), beam: await fails(() => A.transcribe(EN, { language: 'en', beam: 0 })), audio: await fails(() => A.transcribe([1, 2], { language: 'en' })), name: await fails(() => L.TinyAsr.create({ model: 'xx' })) }));
    assert.equal(r.none.code, 'LANGUAGE'); assert.equal(r.wrong.code, 'LANGUAGE'); assert.match(r.wrong.message, /en, ru, uk/); assert.equal(r.beam.code, 'INVALID_ARGUMENT'); assert.equal(r.audio.code, 'INVALID_ARGUMENT'); assert.equal(r.name.code, 'INVALID_ARGUMENT');
  },
  'frees everything': async (t) => {
    const r = await t.run(async () => { const m = await A.memory(); const s = A.stream({ language: 'en' }); s.push(EN).catch(() => {}); await A.dispose(); return { m, e: await fails(() => A.transcribe(EN, { language: 'en' })) }; });
    console.log('    ', JSON.stringify(r.m)); assert.equal(r.e.code, 'DISPOSED');
  },
});
const loading = {
  'refuses bad files; second load from the cache; own URLs and bytes; inline': async (t) => {
    const r = await t.run(async () => {
      const w = { ...base, backend: 'wasm' }, b = new Uint8Array(await (await fetch('/models/en-ru-uk.tzf.gz')).arrayBuffer());
      const out = { missing: await fails(() => L.TinyAsr.create({ ...w, model: '/models/nope.tzf.gz' })), cut: await fails(() => L.TinyAsr.create({ ...w, model: b.slice(0, 1e6) })), junk: await fails(() => L.TinyAsr.create({ ...w, model: new Uint8Array(5000) })), junkGpu: await fails(() => L.TinyAsr.create({ ...base, model: new Uint8Array(5000) })) };
      const c = new AbortController(); setTimeout(() => c.abort(), 30); out.abort = await fails(() => L.TinyAsr.create({ ...base, model: 'uz', signal: c.signal, cache: false }));
      let cached; const a = await L.TinyAsr.create({ ...base, model: 'en-ru-uk', onProgress: (p) => { if (p.asset === 'model' && p.phase === 'download') cached = p.cached; } }); out.cached = cached; await a.dispose();
      const i = await L.TinyAsr.create({ ...base, model: b, worker: false, paragraphs: false }); out.inline = [(await i.transcribe(EN, { language: 'en' })).text, i.info.components.paragraphs]; await i.dispose();
      const u = await L.TinyAsr.create({ ...base, model: 'en-ru-uk', worker: '/dist/worker.js' }); out.url = (await u.transcribe(EN, { language: 'en' })).text; await u.dispose();
      out.cleared = await L.clearModelCache(); return out;
    });
    assert.equal(r.missing.code, 'MODEL_DOWNLOAD'); assert.equal(r.cut.code, 'MODEL_FORMAT'); assert.equal(r.junk.code, 'MODEL_FORMAT'); assert.equal(r.junkGpu.code, 'MODEL_FORMAT'); assert.equal(r.abort.name, 'AbortError'); assert.equal(r.cached, true); near(r.inline[0], en[0].text, 'inline'); assert.equal(r.inline[1], 'off'); near(r.url, en[0].text, 'worker url'); assert.equal(r.cleared, true);
  },
};
await Promise.all([
  group('webgpu', {}, { ...common('webgpu'), ...loading }),
  group('wasm', {}, common('wasm')),
  group('threads', { isolated: true }, { 'uses threads on an isolated page': async (t) => { const r = await t.run(async () => { const a = await L.TinyAsr.create({ ...base, model: 'en-ru-uk', backend: 'wasm', threads: 4 }); const r = await a.transcribe(EN, { language: 'en' }); const l = await a.detectLanguage(UK1); await a.dispose(); return { i: a.info, t: r.text, l }; }); assert.equal(r.i.threads, 4); near(r.t, en[0].text, 'threads'); assert.equal(r.l.language, 'uk'); },
    'WebGPU: threads change the speed, not the result': async (t) => {
      const r = await t.run(async () => { const out = []; for (const threads of [1, 4]) { const a = await L.TinyAsr.create({ ...base, model: 'en-ru-uk', threads }); const f = await a.transcribe(UK, { language: 'uk' }); const s = a.stream({ language: 'uk', adaptive: false }), s2 = a.stream({ language: 'en', adaptive: false }); for (let o = 0; o < EN.length; o += 8000) { s.push(UK1.subarray(o, o + 8000)); s2.push(EN.subarray(o, o + 8000)); } const [x, y] = await Promise.all([s.finish(), s2.finish()]); const l = await a.detectLanguage(RU); await a.dispose(); out.push({ i: a.info, r: JSON.stringify([f.words, x.words, y.words, l]) }); } return out; });
      assert.deepEqual(r.map((x) => x.i.threads), [1, 4]); assert.equal(r[1].i.backend, 'webgpu'); assert.equal(r[0].r, r[1].r); assert.ok(r[0].r.length > 1000);
    },
    'WebGPU: goes on with one thread where helpers are forbidden': async (t) => {
      const r = await t.run(async () => { const code = await (await fetch('/dist/worker.js')).text(), url = URL.createObjectURL(new Blob(['self.Worker = class { constructor() { throw new DOMException("blocked", "SecurityError"); } };', code])); const a = await L.TinyAsr.create({ ...base, model: 'en-ru-uk', threads: 4, worker: url }); const t = (await a.transcribe(EN, { language: 'en' })).text; await a.dispose(); return { n: a.info.threads, t }; });
      assert.equal(r.n, 1); near(r.t, en[0].text, 'one thread');
    } }),
  group('nogpu', { webgpu: false }, { 'no silent fallback; auto says why': async (t) => {
    const r = await t.run(async () => { const e = await fails(() => L.TinyAsr.create({ ...base, model: 'en-ru-uk' })); let why; const a = await L.TinyAsr.create({ ...base, model: 'en-ru-uk', backend: 'auto', onFallback: (x) => { why = x.message; } }); const x = (await a.transcribe(EN, { language: 'en' })).text; await a.dispose(); return { e, i: a.info, why, x, c: await L.getCapabilities() }; });
    console.log('    ', JSON.stringify(r.e)); assert.equal(r.e.code, 'WEBGPU_UNAVAILABLE'); assert.equal(r.i.backend, 'wasm'); assert.equal(r.i.components.encoder, 'wasm'); assert.ok(r.why && r.i.fallbackReason); near(r.x, en[0].text, 'fallback'); assert.equal(r.c.webgpu.available, false);
  } }),
]);
console.log(failed ? `${failed} FAILED` : 'all passed'); process.exit(failed ? 1 : 0);
