// The packed package in fresh projects: TypeScript, Vite (dev and build), webpack, Rollup, Next.js; each result runs in the browser on WebGPU and WASM.
// node test/bundlers.test.mjs [vite-dev vite webpack rollup next types]     Projects are made in .cache/consumers.
import assert from 'node:assert/strict'; import fs from 'node:fs'; import path from 'node:path'; import { spawn } from 'node:child_process'; import { open, b64, helpers } from './browser.mjs'; import { fleurs, root } from './lib.mjs';
const want = process.argv.slice(2), dir = path.join(root, '.cache/consumers'), node = process.execPath, sh = process.platform === 'win32';
const exec = (cmd, args, cwd, shell = false) => new Promise((ok, no) => { const p = spawn(cmd, args, { cwd, shell, windowsHide: true, env: { ...process.env, NEXT_TELEMETRY_DISABLED: '1' } }); let o = ''; p.stdout.on('data', (d) => { o += d; }); p.stderr.on('data', (d) => { o += d; }); p.on('close', (c) => (c ? no(new Error(`${cmd} ${args.join(' ')}: ${o.slice(-1500)}`)) : ok(o))); });
fs.rmSync(dir, { recursive: true, force: true }); fs.mkdirSync(dir, { recursive: true });
const files = JSON.parse((await exec('npm', ['pack', '--json', '--ignore-scripts', '--pack-destination', '.cache/consumers', '--loglevel=error'], root, sh)).replace(/^[^[{]*/, '')), info = Array.isArray(files) ? files[0] : Object.values(files)[0];
console.log(`package: ${info.entryCount} files, ${(info.size / 1e6).toFixed(2)} MB packed, ${(info.unpackedSize / 1e6).toFixed(2)} MB unpacked`);
fs.writeFileSync(dir + '/package.json', JSON.stringify({ name: 'consumer', private: true, type: 'module' }));
await exec('npm', ['install', '--no-audit', '--no-fund', '--loglevel=error', `./${info.filename}`, 'next', 'react', 'react-dom', '@types/react', '@types/node', 'typescript@5'], dir, sh);
const MAIN = `import { TinyAsr, getCapabilities } from 'tinyasr-webgpu';\nglobalThis.TinyAsr = TinyAsr; globalThis.getCapabilities = getCapabilities; document.title = 'up';\n`;
const make = (n, f) => { const d = path.join(dir, n); fs.mkdirSync(d, { recursive: true }); for (const [k, v] of Object.entries(f)) { fs.mkdirSync(path.dirname(path.join(d, k)), { recursive: true }); fs.writeFileSync(path.join(d, k), v); } return d; };
const html = (s) => `<!doctype html><link rel="icon" href="data:,"><div id="app"></div><script type="module" src="${s}"></script>`;
const u = fleurs('en_us', 1)[0], bin = (f) => path.join(root, 'node_modules', f);
let failed = 0;
async function runs(url, dist) { // `url`: a running server, or `dist`: a folder of files
  const b = await open(dist ? { dir: dist, path: '/index.html' } : { path: '/blank' });
  try {
    const models = b.url + '/models/'; if (url) { await b.page.route('**/models/**', async (r) => { const f = await fetch(models + r.request().url().split('/models/')[1]); await r.fulfill({ status: f.status, body: Buffer.from(await f.arrayBuffer()) }); }); await b.page.goto(url); }
    await b.page.waitForFunction(() => document.title === 'up', null, { timeout: 60000 }); await b.page.evaluate(helpers);
    for (const backend of ['webgpu', 'wasm']) { const r = await b.page.evaluate(async ([backend, x, options]) => { const a = await TinyAsr.create({ model: 'en-ru-uk', modelBaseUrl: '/models/', backend, ...options }); const t = await a.transcribe(pcm(x), { language: 'en' }); await a.dispose(); return { b: a.info.backend, t: t.text }; }, [backend, b64(u.pcm), dist?.includes('rollup') ? { wasmBaseUrl: '/wasm/' } : {}]); assert.equal(r.b, backend); assert.match(r.t.toLowerCase(), new RegExp(u.text.split(' ').slice(1, 3).join(' '))); }
  } finally { await b.close(); }
}
const all = {
  types: async () => { const d = make('types', { 'main.ts': fs.readFileSync(root + '/examples/vite/main.ts', 'utf8'), 'tsconfig.json': JSON.stringify({ compilerOptions: { target: 'es2022', module: 'esnext', moduleResolution: 'bundler', lib: ['es2022', 'dom'], types: [], strict: true, noEmit: true, skipLibCheck: false }, files: ['main.ts'] }) }); await exec(node, [dir + '/node_modules/typescript/bin/tsc', '-p', '.'], d); await exec(node, [bin('typescript/bin/tsc'), '-p', '.'], d); },
  vite: async () => { const d = make('vite', { 'index.html': html('./main.js'), 'main.js': MAIN }); await exec(node, [bin('vite/bin/vite.js'), 'build'], d); await runs(null, d + '/dist'); },
  'vite-dev': async () => { const d = make('vite-dev', { 'index.html': html('./main.js'), 'main.js': MAIN }); const { createServer } = await import('vite'); const s = await createServer({ root: d, logLevel: 'error', server: { port: 5199 } }); await s.listen(); try { await runs('http://localhost:5199/'); } finally { await s.close(); } },
  webpack: async () => { const d = make('webpack', { 'main.js': MAIN, 'dist/index.html': html('./main.js') }); await exec(node, ['-e', `import(${JSON.stringify('file:///' + bin('webpack/lib/index.js').replace(/\\/g, '/'))}).then(({default:w})=>w({mode:'production',performance:{hints:false},context:process.cwd(),entry:'./main.js',output:{path:process.cwd()+'/dist'}},(e,s)=>{if(e||s.hasErrors()||s.hasWarnings()){console.error(e||s.toString());process.exit(1)}}))`], d); await runs(null, d + '/dist'); },
  rollup: async () => { const d = make('rollup', { 'main.js': MAIN, 'dist/index.html': html('./main.js'), 'rollup.config.mjs': `import r from ${JSON.stringify('file:///' + bin('@rollup/plugin-node-resolve/dist/es/index.js').replace(/\\/g, '/'))};\nexport default { input: 'main.js', output: { dir: 'dist', format: 'es' }, plugins: [r({ browser: true })] };` }); await exec(node, [bin('rollup/dist/bin/rollup'), '-c'], d); fs.cpSync(dir + '/node_modules/tinyasr-webgpu/dist/wasm', d + '/dist/wasm', { recursive: true }); await runs(null, d + '/dist'); },
  next: async () => {
    const layout = `export default function L({ children }: { children: React.ReactNode }) { return <html><body>{children}</body></html>; }`;
    const probe = `'use client';\nimport { useEffect } from 'react';\nimport { TinyAsr, getCapabilities } from 'tinyasr-webgpu';\nexport default function P() { useEffect(() => { Object.assign(globalThis, { TinyAsr, getCapabilities }); document.title = 'up'; }, []); return <p>x</p>; }`;
    const d = make('next', { 'package.json': '{"private":true}', 'app/layout.tsx': layout, 'app/page.tsx': probe, 'app/live/page.tsx': `import T from './transcriber';\nexport default function P() { return <T />; }`, 'app/live/transcriber.tsx': fs.readFileSync(root + '/examples/nextjs/transcriber.tsx', 'utf8'), 'next.config.mjs': `export default { turbopack: { root: ${JSON.stringify(dir)} } };` });
    const next = dir + '/node_modules/next/dist/bin/next'; console.log('     next build:', (await exec(node, [next, 'build'], d)).match(/Next\.js [^\n]*/)?.[0]);
    const s = spawn(node, [next, 'start', '-p', '5198'], { cwd: d, stdio: 'ignore' }); try { for (let i = 0; i < 60 && !(await fetch('http://localhost:5198/').catch(() => null)); i++) await new Promise((r) => setTimeout(r, 250)); await runs('http://localhost:5198/'); } finally { s.kill(); }
  },
};
await Promise.all(Object.entries(all).filter(([k]) => !want.length || want.includes(k)).map(async ([k, f]) => { try { await f(); console.log('ok  ', k); } catch (e) { failed++; console.log('FAIL', k, '\n ', e.message.slice(0, 1800)); } }));
console.log(failed ? `${failed} FAILED` : 'all passed'); process.exit(failed ? 1 : 0);
