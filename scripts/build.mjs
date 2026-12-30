// Builds dist/: ES modules, type declarations, the worker (inside worker-source.js, and as worker.js), wasm files.
import { build } from 'esbuild'; import { execFileSync } from 'node:child_process'; import fs from 'node:fs'; import path from 'node:path';
process.chdir(path.resolve(import.meta.dirname, '..'));
fs.rmSync('dist', { recursive: true, force: true }); fs.mkdirSync('dist/wasm', { recursive: true }); fs.mkdirSync('.cache', { recursive: true });
const common = { bundle: true, target: ['es2022', 'chrome113', 'safari17.4', 'firefox121'], logLevel: 'warning', legalComments: 'none' };
await build({ ...common, entryPoints: ['src/engine/worker.ts'], outfile: 'dist/worker.js', format: 'iife', minify: true });
fs.writeFileSync('.cache/worker-source.js', `export default ${JSON.stringify(fs.readFileSync('dist/worker.js', 'utf8'))};\n`);
await build({
  ...common, entryPoints: ['src/index.ts'], outdir: 'dist', format: 'esm', splitting: true, minifySyntax: true, chunkNames: 'chunks/[name]-[hash]', sourcemap: true,
  plugins: [{ name: 'worker-source', setup(b) { b.onResolve({ filter: /\/worker-source\.js$/ }, () => ({ path: path.resolve('.cache/worker-source.js') })); } }],
});
// the worker's source as a string needs no source map
for (const f of fs.readdirSync('dist/chunks').filter((f) => f.startsWith('worker-source'))) {
  if (f.endsWith('.map')) fs.rmSync(`dist/chunks/${f}`); else fs.writeFileSync(`dist/chunks/${f}`, fs.readFileSync(`dist/chunks/${f}`, 'utf8').replace(/\/\/# sourceMappingURL=.*\s*$/, ''));
}
execFileSync(process.execPath, ['node_modules/typescript/bin/tsc', '-p', '.', '--noEmit', 'false', '--emitDeclarationOnly', '--outDir', 'dist/types'], { stdio: 'inherit' });
for (const f of ['tinyasr-core.wasm', 'tinyasr-core-mt.wasm']) fs.copyFileSync(`wasm/${f}`, `dist/wasm/${f}`);
for (const f of fs.readdirSync('native/upstream-wasm')) fs.copyFileSync(`native/upstream-wasm/${f}`, `dist/wasm/${f}`);
for (const f of fs.readdirSync('dist', { recursive: true })) { const s = fs.statSync('dist/' + f); if (s.isFile() && !/types/.test(f)) console.log(String(s.size).padStart(9), f); }
