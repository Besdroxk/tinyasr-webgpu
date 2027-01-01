# API

Everything is exported from `tinyasr-webgpu`, with types. All times are in seconds.

## `TinyAsr.create(options)`

Downloads the model (or takes it from the browser's cache), starts the backend and resolves to a `TinyAsr`.

| Option | Default | |
| --- | --- | --- |
| `model` | required | A name from `MODELS` (such as `'en-ru-uk'`), or the URL or bytes of a `.tzf` / `.tzf.gz` file |
| `backend` | `'webgpu'` | `'webgpu'`, `'wasm'`, `'auto'`, or [your own](#your-own-backend) |
| `onFallback(error)` | | Called when `'auto'` settles for WebAssembly |
| `onProgress(p)` | | `{ phase, asset, loaded, total, cached }`; `phase` is `'download'`, `'load'` or `'ready'` |
| `signal` | | Cancels loading |
| `modelBaseUrl` | Hugging Face | Folder with the published model files, if you host them |
| `vad`, `paragraphs`, `languageId` | from `modelBaseUrl` | URL or bytes of a supporting model; `paragraphs: false` turns paragraphs off |
| `wasmBaseUrl` | next to the package | Folder of the package's `.wasm` files |
| `worker` | `true` | `false`: compute on the calling thread. A URL: use your copy of `tinyasr-webgpu/worker.js` (for pages whose CSP forbids `blob:` workers) |
| `threads` | half the cores, at most 4 | CPU threads, of either backend. More than one needs a [cross-origin isolated](https://developer.mozilla.org/docs/Web/API/Window/crossOriginIsolated) page, else one is used |
| `cache` | `true` | Keep downloads in Cache Storage |
| `webgpu` | | `{ powerPreference, allowSoftwareAdapter }`; adapters that compute on the CPU are refused by default |

### `asr.info`

`backend`, `components` (where each part runs), `fallbackReason`, `languages`, `architecture`, `threads`, `gpu` (vendor, architecture, description), `timing` (ms for files and for preparation).

### `asr.transcribe(audio, options)`

Recognizes a whole recording with full context. Resolves to `{ text, words, segments, language, duration, elapsed }`.

`onSegment(segment)` receives each finished piece at once, `onProgress(0..1)` the position. `signal` cancels.

### `asr.stream(options)`

Starts live recognition: see [`StreamingSession`](#streamingsession). Further options: `lowPower` (fewer re-decodes, searched on one thread; for slow devices), `detectAfter` (seconds heard before `language: 'auto'` decides; default 3), `adaptive: false` (results independent of the device's speed, for tests).

### Decoding options of both

| Option | Default | |
| --- | --- | --- |
| `language` | required if the model has several | One of `info.languages`, a locale of one (`'en-US'`), or `'auto'` |
| `beam` | 4 | Beam width of the full-context pass. 1 is greedy and fastest |
| `context` | | What recognition should favour: [below](#context) |

### Context

Names and terms the model does not know come out right more often if you give them:

```js
await asr.transcribe(audio, { language: 'uk', context: { phrases: ['Джеррі', 'Кривий Ріг'] } });
```

| Field | |
| --- | --- |
| `phrases` | Words or phrases as they should be written. At most 1024; very long ones (over 20 of the model's tokens) are left out |
| `title`, `caption`, `description` | Any text about the recording, such as a chat's or a video's. Its rare words are picked out, up to 32. The title counts most |
| `score` | Strength, 1.3 by default. Large values damage the rest of the text |

Context works on the full-context pass, so in live recognition a name can be corrected a moment after it appears. It needs a beam: with `beam: 1` a beam of 2 is used. With `lowPower`, context counts only when a sentence ends.

### `asr.detectLanguage(audio, { candidates, signal })`

`{ language, probability }`, or `null` without speech. Candidates are the model's languages unless given. Downloads tinylid (3.9 MB) at its first use.

### `asr.memory()`, `asr.dispose()`

Bytes of WebAssembly memory and GPU buffers (`wasm`, `gpu`, `gpuPeak`); and the end: closes all sessions, frees the GPU and stops the worker.

Several sessions and transcriptions can run at once on one `TinyAsr`.

## `StreamingSession`

| | |
| --- | --- |
| `push(audio)` | Feeds audio of any length. Resolves once it is recognized; you need not wait before the next call |
| `startMicrophone({ constraints, stream })` | Feeds the microphone, or a `MediaStream` you have, until `finish` or `abort` |
| `finish()` | End of audio: recognizes the rest, closes, resolves to `{ text, words, language }` |
| `abort()` | Closes without the rest |
| `text`, `committed` | Final text and words |
| `interimText`, `interim` | Words that may still change |
| `language` | Undefined until `'auto'` has decided |
| `backlog` | Seconds of audio waiting. If it keeps growing, the device is too slow: try `beam: 1` or `lowPower` |

`session.on(name, listener)` returns a function that removes the listener.

- `update`: something changed; the argument is the session
- `event`: the recognizer's own events:
  - `commit`: new final `words`
  - `partial`: `open` words from the full-context pass and `tail` words from the streaming pass; replaces the previous `partial`
  - `eou`: at a pause `at` s, the probability `p` that the speaker has finished
  - `replace`: at the end, all words again with paragraph breaks
- `language`: `'auto'` has decided
- `error`: the session is over

## Words

`{ text, start, end, join }`. `text` includes punctuation. `join` means there is no space before the word. A word whose text is `"\n"` or `"\n\n"` is a line or paragraph break. `wordsToText(words)` applies these rules.

## Helpers

- `decodeAudio(blobOrBuffer)`: any audio or video file the browser can decode, as 16 kHz mono
- `resample(samples, rate)`: to 16 kHz
- `getCapabilities()`: what this browser can run, without loading anything
- `clearModelCache()`: deletes the cached files
- `Microphone.open(onAudio, options)`: capture without a session

## Errors

Cancellation rejects with an `AbortError`. Every other failure is a `TinyAsrError` with a `code`:

| Code | |
| --- | --- |
| `WEBGPU_UNAVAILABLE` | No WebGPU, no adapter, or limits too low |
| `WEBGPU_DEVICE_LOST` | The GPU was reset or taken away. Dispose, and create a new `TinyAsr` |
| `WEBGPU_ERROR` | A GPU operation failed, for example for lack of memory |
| `WASM_UNAVAILABLE` | No WebAssembly SIMD |
| `MODEL_DOWNLOAD`, `MODEL_INTEGRITY`, `MODEL_FORMAT` | The file did not arrive, is not the published one (SHA-256), or can't be read |
| `LANGUAGE` | Not a language of this model, or none given |
| `INVALID_ARGUMENT`, `MICROPHONE`, `DISPOSED`, `INTERNAL` | |

## Your own backend

Pass a `BackendFactory` with `worker: false`. `prepare` runs before any model download and throws if the backend can't run here; `load` receives the files and returns a `Backend` (sessions, files, language detection, memory, disposal). The interfaces are in [`src/backends/backend.ts`](../src/backends/backend.ts).
