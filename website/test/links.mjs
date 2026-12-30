// Checks dist/ without a browser: every internal link, asset and anchor exists, and links into the repository name real files.
import fs from 'node:fs';
import path from 'node:path';

const dist = path.resolve(import.meta.dirname, '../dist'), repo = path.resolve(import.meta.dirname, '../..');
const base = `/${(process.env.SITE_BASE ?? 'tinyasr-webgpu').replace(/^\/|\/$/g, '')}/`.replace('//', '/');
const pages = fs.readdirSync(dist, { recursive: true }).map((f) => f.replaceAll('\\', '/')).filter((f) => f.endsWith('.html'));
const html = new Map(pages.map((f) => [f, fs.readFileSync(path.join(dist, f), 'utf8')]));
const bad = [];
let links = 0;

for (const [page, text] of html) {
  const url = new URL(base + page.replace(/index\.html$/, ''), 'http://site');
  for (const [, link] of text.matchAll(/\s(?:href|src)="([^"]*)"/g)) {
    links++;
    const u = new URL(link.replaceAll('&amp;', '&'), url), source = /^\/Besdroxk\/tinyasr-webgpu\/(?:blob|edit)\/main\/(.+)$/.exec(u.pathname);
    if (u.host === 'github.com' && source && !fs.existsSync(path.join(repo, source[1]))) bad.push(`${page}: ${link} is not in the repository`);
    if (u.host !== 'site') continue;
    if (!u.pathname.startsWith(base)) { bad.push(`${page}: ${link} is outside ${base}`); continue; }
    const file = decodeURIComponent(u.pathname.slice(base.length)).replace(/(^|\/)$/, '$1index.html');
    if (!fs.existsSync(path.join(dist, file))) bad.push(`${page}: ${link} does not exist`);
    else if (u.hash && !html.get(file)?.includes(`id="${decodeURIComponent(u.hash.slice(1))}"`)) bad.push(`${page}: ${link} has no such anchor`);
  }
}
const docs = fs.readdirSync(path.join(repo, 'docs')).filter((f) => f.endsWith('.md'));
for (const d of docs) if (!html.has(`docs/${d.slice(0, -3)}/index.html`)) bad.push(`docs/${d} has no page`);
if (!fs.readdirSync(path.join(dist, '_astro')).some((f) => f.endsWith('.wasm'))) bad.push('the WebAssembly files are missing');

console.log(bad.length ? bad.join('\n') : `ok: ${pages.length} pages, ${links} links`);
process.exit(bad.length ? 1 : 0);
