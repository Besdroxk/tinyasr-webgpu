<p align="center">
  <a href="https://github.com/Besdroxk/tinyasr-webgpu"><img src="https://raw.githubusercontent.com/Besdroxk/tinyasr-webgpu/main/assets/banner.png" alt="TinyASR WebGPU" width="100%"></a>
</p>

<h1 align="center">tinyasr-webgpu</h1>

<p align="center">
  <b>Speech recognition that runs entirely in the browser, on WebGPU.</b><br>
  Live and recorded speech, word timestamps, punctuation. No server.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/tinyasr-webgpu"><img src="https://img.shields.io/npm/v/tinyasr-webgpu?color=06b6d4&label=npm" alt="npm version"></a>
  <a href="https://github.com/Besdroxk/tinyasr-webgpu/blob/main/LICENSE"><img src="https://img.shields.io/github/license/Besdroxk/tinyasr-webgpu?color=06b6d4" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/types-included-06b6d4" alt="TypeScript types included">
  <img src="https://img.shields.io/badge/runtime_dependencies-0-06b6d4" alt="No runtime dependencies">
</p>

<p align="center">
  <a href="https://besdroxk.github.io/tinyasr-webgpu/demo/"><b>Live demo</b></a> ·
  <a href="https://www.npmjs.com/package/tinyasr-webgpu"><b>npm package</b></a> ·
  <a href="#install">Install</a> ·
  <a href="docs/api.md">API</a> ·
  <a href="docs/models.md">Models</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="docs/browsers.md">Browser support</a>
</p>

This is [TinyASR](https://github.com/dkaraush/tinyasr) with its neural encoder on **WebGPU**, and with WebAssembly as an optional second backend.

- 38 model files covering TinyASR's languages, 30 to 40 MB each, among them Ukrainian, English and Russian in one file
- live transcription with interim words, and full-context transcription of recordings
- punctuation, capitalization, paragraphs, word timestamps, end-of-utterance detection, language identification
- hints: give it names and terms, and it listens for them
- runs in a Web Worker; no runtime dependencies; TypeScript types included
- audio never leaves the device: the only network traffic is the model download

## Speed

60 s of Ukrainian speech with the default settings, on a Ryzen 7 5700X with a Radeon RX 6600 XT in Edge:

| | WebGPU | Original WebAssembly |
| --- | --- | --- |
| Ordinary page (1 CPU thread) | **0.74 s** | 4.30 s |
| Cross-origin isolated page (4 CPU threads) | **0.50 s** | 1.54 s |

On recordings, the word error rates of the two are equal within 0.8 percentage points in the seven languages tested. Method, streaming, memory and accuracy: [benchmarks](docs/benchmarks.md).

## Install

```sh
npm install tinyasr-webgpu
```

Package page: [npmjs.com/package/tinyasr-webgpu](https://www.npmjs.com/package/tinyasr-webgpu)

## Transcribe a recording

```js
import { TinyAsr, decodeAudio } from 'tinyasr-webgpu';

const asr = await TinyAsr.create({
  model: 'en-ru-uk',
  onProgress: (p) => console.log(p.asset, p.phase, p.loaded, p.total),
});
const { text, words } = await asr.transcribe(await decodeAudio(file), { language: 'uk' });
// words: [{ text: 'Комісія', start: 0.52, end: 0.98 }, ...]
await asr.dispose();
```

## Transcribe the microphone live

```js
const session = asr.stream({ language: 'auto' });
session.on('update', (s) => render(s.text, s.interimText)); // final words, words that may still change
session.on('error', (e) => console.error(e.code, e.message));
await session.startMicrophone();
// ...
const { text } = await session.finish();
```

Your own audio works the same way: `session.push(samples)` takes 16 kHz mono `Float32Array` or `Int16Array`, or `{ data, sampleRate }` or an `AudioBuffer`.

## Names and terms

```js
await asr.transcribe(audio, { language: 'uk', context: { phrases: ['Джеррі', 'Кривий Ріг'] } });
```

This works in live sessions too, and a title or description can be given instead of a list: [context](docs/api.md#context).

## Choose the backend

| `backend` | |
| --- | --- |
| `'webgpu'` (default) | Fails with the code `WEBGPU_UNAVAILABLE` where WebGPU can't be used. |
| `'wasm'` | Everything on the CPU. |
| `'auto'` | WebGPU, else WebAssembly. |

There is no silent fallback: `asr.info.backend` always says what is running, `asr.info.components` where each part runs, and `asr.info.fallbackReason` why `'auto'` did not take WebGPU.

On WebGPU, the encoder (most of the arithmetic) runs on the GPU. Feature extraction, voice activity detection, the decoder with its beam search, paragraphs and language identification run in WebAssembly on the CPU. [Why](docs/architecture.md).

### Make it faster: threads

On a cross-origin isolated page the CPU part uses up to four threads, which made WebGPU 1.1 to 1.5 times as fast in our [benchmarks](docs/benchmarks.md). Send these headers with your page:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Everything works without them, on one thread. `asr.info.threads` says how many are in use.

## Bundlers

Vite, webpack 5 and Next.js need no configuration. Rollup does not copy files referenced by `new URL(..., import.meta.url)`: copy `node_modules/tinyasr-webgpu/dist/wasm` next to your build and pass `wasmBaseUrl`. The same goes for any other bundler that leaves the `.wasm` files behind.

In Next.js, call the library from client components only ([example](examples/nextjs/transcriber.tsx)). There is an ES module build only.

## Documentation

- [API](docs/api.md)
- [Models: languages, hosting, file format, conversion](docs/models.md)
- [Browser support](docs/browsers.md)
- [Architecture](docs/architecture.md)
- [Benchmarks](docs/benchmarks.md)
- [Relation to TinyASR: version, corrections, updating](docs/upstream.md)
- [Changelog](CHANGELOG.md)

## Development

```sh
npm install
bash scripts/get-models.sh models   # models for the tests
bash scripts/get-audio.sh           # FLEURS recordings for the tests
npm run build
npm run demo                        # http://localhost:8787/examples/browser/
npm test
```

The browser tests drive an installed Microsoft Edge (`BROWSER_CHANNEL=chrome` for Chrome). `npm run build:core` rebuilds the WebAssembly core and needs Rust with the `wasm32-unknown-unknown` target and the `rust-src` component.

The website with the demo is in [`website/`](website/README.md).

## License

[Apache License 2.0](LICENSE), the license of TinyASR and its models. [NOTICE](NOTICE) lists what comes from TinyASR.
