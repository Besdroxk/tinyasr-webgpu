// What the benchmarks compare with: this package's version 0.1.1, whose `wasm` backend is TinyASR's own published
// WebAssembly build, unchanged. Downloaded from npm once, into .cache/original.
import fs from 'node:fs'; import path from 'node:path'; import { execFileSync, execSync } from 'node:child_process';
import { root } from '../test/lib.mjs';
const VERSION = '0.1.1', dir = path.join(root, '.cache/original');
if (!fs.existsSync(path.join(dir, 'package/dist/index.js'))) {
  fs.mkdirSync(dir, { recursive: true });
  execSync(`npm pack tinyasr-webgpu@${VERSION} --silent`, { cwd: dir, stdio: ['ignore', 'ignore', 'inherit'] });
  execFileSync('tar', ['-xzf', `tinyasr-webgpu-${VERSION}.tgz`], { cwd: dir });
}
/** Its address on the test server. */
export const ORIGINAL = '/.cache/original/package/dist/index.js', NOW = '/dist/index.js';
