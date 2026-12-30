// Static server for the demo and the tests. node scripts/serve.mjs [port]   (then http://localhost:8787/examples/browser/)
// /models/... serves local model files (TINYASR_MODELS, or models/), if there are any.
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const root = path.resolve(import.meta.dirname, '..');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.css': 'text/css', '.map': 'application/json' };
/** `isolated`: with COOP / COEP, so WebAssembly threads work. */
export function serve({ isolated = false, port = 0, dir = root, models = process.env.TINYASR_MODELS ?? path.join(root, 'models') } = {}) {
  const s = http.createServer((q, r) => {
    let u; try { u = decodeURIComponent(new URL(q.url, 'http://x').pathname); } catch { r.statusCode = 400; r.end(); return; }
    if (isolated) { r.setHeader('Cross-Origin-Opener-Policy', 'same-origin'); r.setHeader('Cross-Origin-Embedder-Policy', 'require-corp'); }
    if (u === '/blank') { r.setHeader('content-type', 'text/html'); r.end('<!doctype html><link rel="icon" href="data:,"><title>test</title>'); return; }
    const [base, rel] = u.startsWith('/models/') ? [models, u.slice(8)] : [dir, u.slice(1)], f = path.join(base, rel.endsWith('/') || !rel ? rel + 'index.html' : rel);
    if (!f.startsWith(path.resolve(base) + path.sep) || !fs.existsSync(f)) { r.statusCode = 404; r.end(); return; }
    if (fs.statSync(f).isDirectory()) { r.statusCode = 301; r.setHeader('location', u + '/'); r.end(); return; }
    r.setHeader('content-type', TYPES[path.extname(f)] ?? 'application/octet-stream'); r.setHeader('content-length', fs.statSync(f).size); r.setHeader('cache-control', 'no-cache');
    if (q.method === 'HEAD') r.end(); else fs.createReadStream(f).pipe(r);
  });
  return new Promise((ok, no) => s.on('error', no).listen(port, '127.0.0.1', () => ok({ url: `http://localhost:${s.address().port}`, close: () => { s.closeAllConnections(); s.close(); } })));
}
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  if (!fs.existsSync(path.join(root, 'dist/index.js'))) { console.error('Run "npm run build" first.'); process.exit(1); }
  const { url } = await serve({ isolated: true, port: +(process.argv[2] ?? 8787) });
  console.log(`Demo: ${url}/examples/browser/`);
}
