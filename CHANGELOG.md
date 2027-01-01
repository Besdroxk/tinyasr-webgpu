# Changelog

## 0.2.0

Now based on TinyASR of 31 December 2026 (commit 388ffb2), with corrections for problems that are still open there.
[What changed in detail](https://github.com/Besdroxk/tinyasr-webgpu/blob/main/docs/upstream.md). Code written for 0.1 works unchanged.

Better recognition:

- Live captions of the Zapformer models (Greek, Bengali, Georgian and others): the newest words are right far more often. Word error rate of the first pass in Greek: 9 % instead of 78 %.
- Short phrases come back empty much less often, and fast speech no longer loses text with beam search.
- The first word after a cut in a long live sentence is no longer lost.
- Chinese: long speech without pauses is recognized better.

New:

- `context.phrases`: names and terms to listen for. `context` now also works with `beam: 1`.
- `language` takes locales such as `'en-US'`.

Faster and smaller:

- WebGPU with the Zapformer models: recordings take about 12 % less time, `finish()` of a live session half. With the other models `finish()` takes 15 to 20 % less.
- The `wasm` backend is built from the same core as the WebGPU backend, with its faster decoder: 12 to 20 % less time on recordings. It used to be TinyASR's published build.
- The package is a third smaller.
- Silence no longer fills the memory, and slow devices no longer fall further and further behind.
- If a page forbids helper threads, the `wasm` backend now goes on with one thread instead of failing.

Also: samples that are not finite numbers are taken as silence. The documentation gave a wrong default for `context.score`; it is 1.3.

If you host the package's `.wasm` files yourself (`wasmBaseUrl`), copy the folder again: the files have other names.

## 0.1.1

Documentation only: new banner and badges in the README.

## 0.1.0

First version: WebGPU and WebAssembly backends, streaming, whole recordings, language identification, paragraphs,
microphone capture. CPU threads for both backends on cross-origin isolated pages. Faster decoder than the original's. Based on TinyASR 10 (commit c2e03f2).
