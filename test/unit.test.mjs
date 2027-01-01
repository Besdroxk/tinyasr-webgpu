// Parts that need neither a browser nor a GPU. node test/unit.test.mjs
import test from 'node:test'; import assert from 'node:assert/strict'; import fs from 'node:fs'; import { pathToFileURL } from 'node:url'; import path from 'node:path'; import { build } from 'esbuild';
import { root } from './lib.mjs';
const out = path.join(root, '.cache', `unit-${process.pid}.mjs`);
await build({ stdin: { contents: ['audio', 'text', 'models', 'webgpu/tzf', 'errors'].map((f) => `export * from './src/${f}.ts';`).join('\n'), resolveDir: root }, bundle: true, format: 'esm', outfile: out, logLevel: 'error' });
const I = await import(pathToFileURL(out)); fs.unlinkSync(out);
test('words to text: joins, line breaks', () => {
  assert.equal(I.wordsToText([{ text: 'Hello,' }, { text: 'world.' }, { text: '\n\n', join: true }, { text: 'Next' }]), 'Hello, world.\n\nNext');
  assert.equal(I.wordsToText([{ text: '你' }, { text: '好', join: true }]), '你好'); assert.equal(I.wordsToText([]), '');
});
test('resampling keeps length, level and pitch', () => {
  for (const rate of [8000, 22050, 44100, 48000]) {
    const x = Float32Array.from({ length: rate }, (_, i) => Math.sin((2 * Math.PI * 440 * i) / rate)), y = I.resample(x, rate);
    assert.ok(Math.abs(y.length - 16000) <= 1, `${rate}: ${y.length}`);
    let e = 0; for (let i = 200; i < 15800; i++) e = Math.max(e, Math.abs(y[i] - Math.sin((2 * Math.PI * 440 * i) / 16000))); assert.ok(e < 0.03, `${rate}: error ${e}`);
  }
});
test('resampling to 16 kHz removes what would alias', () => {
  const x = Float32Array.from({ length: 48000 }, (_, i) => Math.sin((2 * Math.PI * 11000 * i) / 48000)), y = I.resample(x, 48000);
  assert.ok(Math.max(...y.subarray(200, 15800).map(Math.abs)) < 0.05);
});
test('audio input: int16, wrong input', () => {
  assert.deepEqual([...I.toPcm(Int16Array.of(0, 16384, -32768))], [0, 0.5, -1]); assert.deepEqual([...I.toPcm(Float32Array.of(0.5, NaN, Infinity, -1))], [0.5, 0, 0, -1]); assert.throws(() => I.toPcm('x'), { code: 'INVALID_ARGUMENT' });
});
test('model list', () => { const all = Object.values(I.MODELS); assert.equal(all.length, 38); for (const m of all) { assert.match(m.sha256, /^[0-9a-f]{64}$/); assert.ok(m.size > 2e7 && m.languages.length); } });
test('model files: garbage is refused, not read', () => {
  for (const b of [new Uint8Array(0), new Uint8Array(100), new TextEncoder().encode('TZF7' + '\xff'.repeat(50))]) assert.throws(() => I.parseTzf(b));
});
