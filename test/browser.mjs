// A page in a real browser (Edge or Chrome, headless) with the built library, for tests and benchmarks.
import { chromium } from 'playwright-core';
import { serve } from '../scripts/serve.mjs'; import { modelDir } from './lib.mjs';
export async function open({ isolated = false, webgpu = true, args = [], dir, path = '/blank' } = {}) {
  const server = await serve({ isolated, dir, models: modelDir });
  const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL ?? 'msedge', headless: !process.env.HEADED, args: ['--autoplay-policy=no-user-gesture-required', '--use-fake-ui-for-media-stream', ...(webgpu ? ['--enable-unsafe-webgpu'] : ['--disable-features=WebGPU,WebGPUService', '--disable-gpu']), ...args] });
  const page = await (await browser.newContext()).newPage();
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log('  [page]', m.text().slice(0, 600)); });
  page.on('pageerror', (e) => console.log('  [page error]', e.message.slice(0, 600)));
  await page.goto(server.url + path);
  return { page, url: server.url, version: browser.version(), close: async () => { await browser.close(); server.close(); } };
}
/** PCM as base64 for page.evaluate; in the page: `pcm(b64)`. */
export const b64 = (x) => Buffer.from(x.buffer, x.byteOffset, x.byteLength).toString('base64');
export const helpers = `globalThis.pcm = (s) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < u.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); };`;
