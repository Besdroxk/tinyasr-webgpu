// The built site in a real browser, served like GitHub Pages does it: below the base path and without isolation headers.
// Needs a GPU, Edge (or BROWSER_CHANNEL=chrome), and the repository's test files: scripts/get-models.sh, scripts/get-audio.sh.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { chromium } from 'playwright-core';

const here = import.meta.dirname, dist = path.join(here, '../dist'), repo = path.join(here, '../..'), shots = path.join(repo, '.cache/site');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.wasm': 'application/wasm', '.png': 'image/png' };
fs.mkdirSync(shots, { recursive: true });
const audio = path.join(repo, '.cache/audio/en_us'), [, name, , text] = fs.readFileSync(path.join(audio, 'test.tsv'), 'utf8').split('\n').map((l) => l.split('\t')).find((c) => c[1] && fs.existsSync(path.join(audio, c[1])));
const recording = path.join(audio, name), words = (s) => s.toLowerCase().replace(/[^\p{L}\p{N} ]+/gu, ' ').split(/\s+/).filter(Boolean);
const recognized = (got) => { const has = new Set(words(got)), want = words(text); return want.filter((w) => has.has(w)).length / want.length; };

const server = http.createServer((q, r) => {
  const p = decodeURIComponent(new URL(q.url, 'http://x').pathname);
  let file = p.startsWith('/models/') ? path.join(repo, p) : path.join(dist, p.replace('/tinyasr-webgpu/', '/').replace(/\/$/, '/index.html'));
  if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) { r.statusCode = 404; file = path.join(dist, '404.html'); }
  r.setHeader('content-type', TYPES[path.extname(file)] ?? 'application/octet-stream');
  r.setHeader('content-length', fs.statSync(file).size);
  fs.createReadStream(file).pipe(r);
});
await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
const site = `http://localhost:${server.address().port}/tinyasr-webgpu/`;
const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL ?? 'msedge', args: ['--enable-unsafe-webgpu', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${recording}%noloop`] });

let failures = 0;
async function test(title, options, run) {
  const context = await browser.newContext(options), page = await context.newPage(), errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(e.message));
  try { await run(page, errors); assert.deepEqual(errors, []); console.log('ok  ', title); } catch (e) { failures++; console.log('FAIL', title, '\n ', e.message.slice(0, 1200)); }
  await context.close();
}
const status = (page, pattern) => page.waitForFunction((p) => new RegExp(p).test(document.querySelector('#status').textContent), pattern, { timeout: 40000 });
const load = async (page, query) => { await page.goto(`${site}demo/?models=/models/&model=en-ru-uk&${query}`); await page.waitForFunction(() => crossOriginIsolated, null, { timeout: 10000 }); await page.click('#load'); await status(page, '^Ready'); };

await Promise.all([
  test('pages: no errors, nothing wider than the screen', { colorScheme: 'light' }, async (page) => {
    for (const [width, size] of [[1280, 'wide'], [360, 'narrow']]) for (const p of ['', 'demo/', 'docs/api/', 'docs/models/', 'docs/browsers/', 'docs/benchmarks/', 'docs/architecture/', 'docs/upstream/']) {
      await page.setViewportSize({ width, height: 800 });
      await page.goto(site + p);
      const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(over <= 0, `${p || 'front page'} is ${over} px too wide at ${width}`);
      await page.screenshot({ path: `${shots}/${size}-${p.replaceAll('/', '-') || 'front'}.png`, fullPage: !p || p === 'demo/' });
    }
  }),
  test('dark front page; a missing page', { colorScheme: 'dark' }, async (page, errors) => {
    await page.goto(site); await page.screenshot({ path: `${shots}/dark-front.png`, fullPage: true });
    assert.equal((await page.goto(`${site}nothing/`)).status(), 404); assert.match(await page.textContent('h1'), /not found/); errors.length = 0; // the 404 itself
  }),
  test('WebGPU: isolated by the service worker, file, times, second load', { colorScheme: 'dark' }, async (page) => {
    await load(page, 'backend=webgpu');
    assert.match(await page.textContent('#facts'), /WebGPU.*CPU threads[2-9]/s);
    await page.setInputFiles('#file', recording); await status(page, '^Done');
    const got = await page.textContent('#transcript'); assert.ok(recognized(got) > 0.8, got);
    const littoral = fs.readFileSync(path.join(audio, 'test.tsv'), 'utf8').split('\n').map((l) => l.split('\t')).find((c) => c[3]?.includes('littoral') && fs.existsSync(path.join(audio, c[1])));
    await page.fill('#phrases', 'Oravec, littoral'); await page.setInputFiles('#file', path.join(audio, littoral[1])); await page.waitForFunction(() => /^Done/.test(document.querySelector('#status').textContent) && /littoral/.test(document.querySelector('#transcript').textContent), null, { timeout: 20000 });
    await page.check('#times'); assert.ok(await page.$('#transcript small')); await page.screenshot({ path: `${shots}/demo-file.png`, fullPage: true });
    await page.click('#load'); await status(page, '^Ready');
  }),
  test('WebAssembly: file', {}, async (page) => {
    await load(page, 'backend=wasm'); assert.match(await page.textContent('#facts'), /WebAssembly/);
    await page.setInputFiles('#file', recording); await status(page, '^Done'); assert.ok(recognized(await page.textContent('#transcript')) > 0.8);
  }),
  test('microphone', {}, async (page) => {
    await load(page, 'backend=auto'); await page.click('#microphone'); await status(page, '^Listening'); await page.waitForSelector('#transcript .tail, #transcript .open', { timeout: 15000 });
    await page.waitForTimeout(12000); await page.click('#microphone'); await status(page, '^Stopped'); const got = await page.textContent('#transcript'); assert.ok(recognized(got) > 0.6, got);
  }),
  test('works on one thread without service workers', { serviceWorkers: 'block' }, async (page) => {
    await page.goto(`${site}demo/?models=/models/&model=en-ru-uk`); await page.click('#load'); await status(page, '^Ready'); assert.match(await page.textContent('#facts'), /CPU threads1/);
  }),
]);
await browser.close(); server.close();
console.log(failures ? `${failures} FAILED` : 'all passed'); process.exit(failures ? 1 : 0);
