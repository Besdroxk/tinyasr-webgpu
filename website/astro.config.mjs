import { defineConfig } from 'astro/config';
import { satteri } from '@astrojs/markdown-satteri';

// GitHub Pages serves the site below the repository's name. The workflow passes the real values,
// so a fork or a custom domain needs no change here.
const site = process.env.SITE_URL || 'https://besdroxk.github.io';
const base = '/' + (process.env.SITE_BASE ?? 'tinyasr-webgpu').replace(/^\/|\/$/g, '');
const repository = 'https://github.com/Besdroxk/tinyasr-webgpu';

/** The files in ../docs link to each other and to the source for GitHub: point those links to this site and to GitHub. */
const docLinks = {
  name: 'doc-links',
  link(node, ctx) {
    if (/^([a-z]+:|#|\/)/i.test(node.url)) return;
    const [file, hash] = node.url.split('#'), doc = /^(\w[\w-]*)\.md$/.exec(file);
    const url = doc
      ? `${base.replace(/\/$/, '')}/docs/${doc[1]}/`
      : `${repository}/blob/main/${new URL(file, 'http://x/docs/').pathname.slice(1)}`;
    ctx.setProperty(node, 'url', hash ? `${url}#${hash}` : url);
  },
};

export default defineConfig({
  site,
  base,
  trailingSlash: 'always',
  markdown: {
    processor: satteri({ mdastPlugins: [docLinks], features: { smartPunctuation: false } }),
    shikiConfig: { themes: { light: 'github-light', dark: 'github-dark' }, defaultColor: 'light-dark()' },
  },
  // For CPU threads. The preview goes without, like GitHub Pages, and relies on public/sw.js.
  server: ({ command }) => (command === 'dev' ? { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } } : {}),
  // The library is linked from the folder above (package.json: "file:..").
  vite: { server: { fs: { allow: ['..'] } } },
});
