# Browser support

| | WebGPU backend | WebAssembly backend |
| --- | --- | --- |
| Tested | Edge 159, Windows 11, AMD Radeon RX 6600 XT | the same |
| Expected, **not tested** | Chrome 116+, Safari 26+, Firefox 141+ on Windows (other systems later) | Chrome 116+, Firefox 124+, Safari 17.4+ |

The "expected" versions follow from the browser features used, not from a test. Try yours with the demo (`npm run demo`), or with `getCapabilities()`.

## What the WebGPU backend needs

- A secure context: https or localhost.
- A hardware adapter. Software adapters are refused unless `webgpu.allowSoftwareAdapter` is set.
- Only WebGPU's guaranteed minimum limits. No optional features (`shader-f16`, `subgroups`, `timestamp-query`) and no optional WGSL language features are used.
- About 90 to 150 MB of GPU memory, depending on the model ([measured](benchmarks.md)).

If a buffer can't be created or a shader fails, the call rejects with `WEBGPU_ERROR`; it does not return wrong text.

## Device loss

Browsers can take the GPU away (driver update or reset, sometimes on mobile when the page is in the background). Running calls then reject with `WEBGPU_DEVICE_LOST` and sessions emit `error`. Dispose of the recognizer and create a new one; the model comes from the cache.

## CPU threads

Both backends use up to four threads for their work on the CPU. This needs a cross-origin isolated page:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Without the headers they run on one thread, and `info.threads` says 1. If the page forbids the helper threads, the WebGPU backend goes on with one; the WebAssembly backend fails, so give it `threads: 1`.

## Content Security Policy

The library needs `script-src 'wasm-unsafe-eval'` and `connect-src` for the models' host. The recognition worker, the threads and the microphone's audio worklet are started from `blob:` URLs. If you can't allow `blob:` in `worker-src`, pass `worker: '<URL of your copy of dist/worker.js>'`, set `threads: 1`, and feed audio with `push`.
