# Website

The project's site: front page, live demo and documentation. It is built with [Astro](https://astro.build) into static files and published at <https://besdroxk.github.io/tinyasr-webgpu/>.

It is a package of its own and not part of the npm package. The demo uses the library in the folder above through its public API (`"tinyasr-webgpu": "file:.."`), so it always shows the code of the same commit.

## Commands

Node 22.23 or newer. Build the library first, and again after changing it:

```sh
npm install && npm run build     # in the repository's root
cd website
npm install
npm run dev                      # http://localhost:4321/tinyasr-webgpu/
npm run build                    # static files in website/dist
npm run preview                  # serves them
npm run typecheck
npm test                         # links, anchors and assets of the build
npm run test:browser             # the build in Edge with a GPU; needs the root's test models and recordings
```

The demo downloads models from Hugging Face. To use other files, open `demo/?models=<folder's URL>`.

## Where things are

| | |
| --- | --- |
| `src/pages/` | One file per page. A new `.astro` or `.md` file is a new page |
| `src/layouts/Page.astro` | Head, header, footer |
| `src/demo/` | The demo: `main.ts` (controls), `transcript.ts` (output), `format.ts` (texts) |
| `src/site.ts` | Addresses, order of the documentation, `to()` for links |
| `src/benchmarks.ts` | The front page's numbers, read from `bench/results/` |
| `src/isolation.ts`, `public/sw.js` | CPU threads on GitHub Pages, see below |

The documentation pages are the files of [`docs/`](../docs). A new `docs/*.md` file gets a page and a menu entry; its place in the menu is set in `src/site.ts`.

Internal links must start with the base path: write `to('demo/')`, not `/demo/`.

## Deployment

[`website.yml`](../.github/workflows/website.yml) builds, tests and publishes the site when `main` changes. Once, in the repository's settings: Pages, Source: GitHub Actions.

For a fork or your own domain, set `SITE_URL` (`https://example.com`) and `SITE_BASE` (the path; empty for none) for the build and the test.

## CPU threads

WebAssembly threads need two response headers that GitHub Pages can't send. `public/sw.js`, a service worker, adds them to the site's pages. The demo therefore reloads once on the first visit. Without service workers it runs on one thread.
