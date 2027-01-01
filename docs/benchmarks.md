# Benchmarks

All numbers were measured on one computer; none are estimates. Other GPUs, CPUs and browsers will give other results, and a slow integrated GPU may well lose to a fast CPU.

- AMD Ryzen 7 5700X, AMD Radeon RX 6600 XT, 48 GB RAM, Windows 11, Edge 159 (headless)
- "WebGPU" and "WebAssembly": this version's two backends
- "WebGPU, 0.1.1": the WebGPU backend of the previous version
- "Original": TinyASR's published WebAssembly build with relaxed SIMD. It was the `wasm` backend of version 0.1.1 and is measured from that package
- The same recordings, model files and decoding parameters for all; beam 4 unless stated
- Speed was measured with nothing else running, and every run had a new recognizer that did not know the text (medians of three; live delay and `finish()`: one run); results are in `bench/results/` of the repository

## Speed

60 s of joined FLEURS recordings. The real-time factor (RTF) is computing time divided by audio time; lower is faster. More than one CPU thread needs a [cross-origin isolated page](browsers.md#cpu-threads).

**English, Russian, Ukrainian (`en-ru-uk`, Zipformer2), ordinary page, 1 CPU thread**

| | WebGPU | WebAssembly | WebGPU, 0.1.1 | Original |
| --- | --- | --- | --- | --- |
| Recording, beam 4 | 0.74 s (RTF 0.012) | 3.66 s (RTF 0.061) | 0.73 s (RTF 0.012) | 4.30 s (RTF 0.072) |
| Recording, beam 1 | 0.38 s (RTF 0.006) | 3.24 s (RTF 0.054) | 0.38 s (RTF 0.006) | 3.37 s (RTF 0.056) |
| Streaming, RTF | 0.076 | 0.355 | 0.077 | 0.420 |
| Live delay, median / 95 % | 11 / 103 ms | 42 / 456 ms | 12 / 106 ms | 31 / 569 ms |
| `finish()` | 0.13 s | 1.24 s | 0.16 s | 1.50 s |

**The same on an isolated page, 4 CPU threads**

| | WebGPU | WebAssembly | WebGPU, 0.1.1 | Original |
| --- | --- | --- | --- | --- |
| Recording, beam 4 | 0.50 s (RTF 0.008) | 1.35 s (RTF 0.022) | 0.49 s (RTF 0.008) | 1.54 s (RTF 0.026) |
| Recording, beam 1 | 0.28 s (RTF 0.005) | 1.09 s (RTF 0.018) | 0.29 s (RTF 0.005) | 1.15 s (RTF 0.019) |
| Streaming, RTF | 0.058 | 0.146 | 0.060 | 0.226 |
| Live delay, median / 95 % | 11 / 73 ms | 18 / 188 ms | 12 / 73 ms | 40 / 335 ms |
| `finish()` | 0.09 s | 0.41 s | 0.11 s | 0.66 s |

**Bengali (`bn`, Zapformer), ordinary page, 1 CPU thread**

| | WebGPU | WebAssembly | WebGPU, 0.1.1 | Original |
| --- | --- | --- | --- | --- |
| Recording, beam 4 | 0.77 s (RTF 0.013) | 8.09 s (RTF 0.135) | 0.88 s (RTF 0.015) | 10.01 s (RTF 0.167) |
| Recording, beam 1 | 0.48 s (RTF 0.008) | 7.96 s (RTF 0.133) | 0.57 s (RTF 0.009) | 9.30 s (RTF 0.155) |
| Streaming, RTF | 0.075 | 1.022 | 0.080 | 1.089 |
| Live delay, median / 95 % | 14 / 80 ms | 694 / 1503 ms | 14 / 84 ms | 669 / 1576 ms |
| `finish()` | 0.08 s | 1.01 s | 0.17 s | 1.95 s |

**The same on an isolated page, 4 CPU threads**

| | WebGPU | WebAssembly | WebGPU, 0.1.1 | Original |
| --- | --- | --- | --- | --- |
| Recording, beam 4 | 0.60 s (RTF 0.010) | 2.75 s (RTF 0.046) | 0.69 s (RTF 0.012) | 3.38 s (RTF 0.056) |
| Recording, beam 1 | 0.42 s (RTF 0.007) | 2.55 s (RTF 0.042) | 0.49 s (RTF 0.008) | 2.98 s (RTF 0.050) |
| Streaming, RTF | 0.066 | 0.353 | 0.070 | 0.397 |
| Live delay, median / 95 % | 14 / 65 ms | 85 / 285 ms | 13 / 64 ms | 84 / 316 ms |
| `finish()` | 0.06 s | 0.32 s | 0.14 s | 0.90 s |

*Live delay* is the time from the moment a 100 ms piece of audio is complete until it has been processed. It excludes the time the model itself waits for more context. The 95 % value is the pieces that trigger a new full-context pass.

What this shows:

- **WebGPU against the original.** On ordinary pages it is 5.8 to 13 times as fast on recordings with beam 4, and 5.6 to 14 times in streaming. On isolated pages it is 3.1 to 5.6 times as fast on recordings and 3.9 to 6 times in streaming.
- **WebGPU against version 0.1.1.** With the Zapformer, recordings take 12 to 13 % less time and `finish()` half. With the Zipformer2, recordings take the same time and `finish()` 15 to 20 % less.
- **The WebAssembly backend against the original.** It takes 12 to 20 % less time on recordings with beam 4, and 4 to 15 % less with beam 1.
- WebGPU with one CPU thread is faster than the original with four, in every row.
- The Zapformer has a larger encoder and gains the most from the GPU. With one CPU thread, neither WebAssembly build keeps up with live speech in Bengali.

## Where the time goes

On WebGPU the encoder is only a part of the work, so version 0.1.0 came with an optimized decoder. Before and after that work, one CPU thread, `en-ru-uk`, measured in Node with Dawn on the same computer:

| | Before | After |
| --- | --- | --- |
| 60 s recording, beam 4: total | 1512 ms | 709 ms |
| of it on the CPU | 1390 ms | 591 ms |
| 30 s streamed: total | 4628 ms | 2435 ms |
| of it on the CPU | 3349 ms | 1208 ms |

Words, times and punctuation were the same in every measured run before and after. [What was done, and what did not help](architecture.md#optimizations).

## Loading and memory

| | WebGPU | WebAssembly | WebGPU, 0.1.1 | Original |
| --- | --- | --- | --- | --- |
| `en-ru-uk`, 1 thread: from the cache until ready | 0.46 s | 0.36 s | 0.46 s | 0.36 s |
| `en-ru-uk`, 1 thread: WebAssembly memory | 25 MiB | 96 MiB | 26 MiB | 96 MiB |
| `en-ru-uk`, 4 threads: from the cache until ready | 0.45 s | 0.35 s | 0.45 s | 0.35 s |
| `en-ru-uk`, 4 threads: WebAssembly memory | 64 MiB | 135 MiB | 64 MiB | 99 MiB |
| `en-ru-uk`: GPU buffers, peak | 98 MiB | 0 | 98 MiB | 0 |
| `bn`, 1 thread: from the cache until ready | 0.44 s | 0.36 s | 0.45 s | 0.35 s |
| `bn`, 1 thread: WebAssembly memory | 15 MiB | 90 MiB | 17 MiB | 99 MiB |
| `bn`, 4 threads: from the cache until ready | 0.43 s | 0.35 s | 0.44 s | 0.35 s |
| `bn`, 4 threads: WebAssembly memory | 64 MiB | 157 MiB | 64 MiB | 140 MiB |
| `bn`: GPU buffers, peak | 149 MiB | 0 | 149 MiB | 0 |

GPU buffers are what the library allocates; the driver's own overhead is not visible to a page. Segments longer than 16 s need larger buffers: up to 159 MiB for `en-ru-uk` at the longest possible segment.

## Accuracy

FLEURS test recordings (a part of each set), transcribed as files. Word error rate after lowercasing and removing punctuation:

| Language | Recordings | Minutes | WebGPU | WebAssembly | Original | Words that differ, WebGPU and original |
| --- | --- | --- | --- | --- | --- | --- |
| Ukrainian | 60 | 10.6 | 6.78 % | 6.78 % | 6.78 % | 0 % |
| English | 73 | 11.6 | 7.33 % | 7.21 % | 7.08 % | 0.52 % |
| Russian | 53 | 10.8 | 7.03 % | 7.30 % | 7.75 % | 0.83 % |
| French | 58 | 10.5 | 8.79 % | 8.85 % | 8.92 % | 0.47 % |
| Bengali | 43 | 9.8 | 11.98 % | 11.98 % | 11.98 % | 0 % |
| Greek | 22 | 4.1 | 8.81 % | 8.81 % | 8.81 % | 0 % |
| Chinese (characters) | 23 | 4.2 | 10.70 % | 10.57 % | 10.57 % | 0.14 % |

WebGPU differs from the original by at most 8 wrong words per language: fewer in Russian and French, more in English and Chinese. That is too little to call either more accurate. TinyASR publishes 6.5, 7.8, 5.1, 8.8 and 14.4 % for its full test sets in the first five languages with its own text normalization, so these are not directly comparable.

Live recognition, final text, on smaller samples:

| Language | Recordings | Minutes | WebGPU | WebAssembly | Original | Words that differ, WebGPU and original |
| --- | --- | --- | --- | --- | --- | --- |
| Ukrainian | 16 | 3.1 | 6.59 % | 6.59 % | 6.59 % | 0 % |
| English | 16 | 2.5 | 10.00 % | 10.00 % | 10.00 % | 0 % |
| Russian | 16 | 3 | 7.26 % | 7.26 % | 7.26 % | 0 % |
| Bengali | 10 | 2.5 | 15.98 % | 14.16 % | 14.16 % | 1.85 % |
| Greek | 10 | 1.8 | 6.67 % | 6.67 % | 6.67 % | 0 % |
| Chinese (characters) | 16 | 3 | 10.73 % | 10.73 % | 10.55 % | 0.59 % |

In Bengali the difference comes from one recording of ten. Version 0.1.1 gave the same error rate as this one there.

**The newest words in live captions** come from a faster first pass, which this version corrects for the Zapformer models: in Greek its error rate fell from 77.5 to 9.3 %. [Table](upstream.md#what-came-from-tinyasr-in-020).

**Word times** (file mode): 92 to 98 % of all starts and ends are equal to the original's, 96 to 99 % are within 40 ms, which is one step of the model; the largest difference is 280 ms.

**Difficult audio** (`npm run test:extra`): a live session of speech without any pause, on a simulated slow device, minutes of silence, noises and clicks. What changed is in the [list of corrections](upstream.md#corrections-ahead-of-tinyasr).

**Voice activity, end of utterance, paragraphs, language identification** use the same Rust code in both backends. The browser tests check that both give no words for silence and quiet noise and identify Ukrainian, English and Russian recordings correctly. There is no separate accuracy measurement for them.

Where the encoder's small numerical differences come from is explained in the [architecture](architecture.md#numerical-differences).

## Repeat it

```sh
bash scripts/get-models.sh models && bash scripts/get-audio.sh
npm run build
npm run bench:speed -- en-ru-uk uk uk_ua
npm run bench:accuracy -- en-ru-uk uk uk_ua file
```

The accuracy script takes `stream` instead of `file` for live recognition, and a number of recordings as the last argument.
