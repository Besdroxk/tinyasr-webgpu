# Benchmarks

All numbers were measured on one computer; none are estimates. Other GPUs, CPUs and browsers will give other results, and a slow integrated GPU may well lose to a fast CPU.

- AMD Ryzen 7 5700X, AMD Radeon RX 6600 XT, 48 GB RAM, Windows 11, Edge 159 (headless)
- "Original": TinyASR's published WebAssembly build with relaxed SIMD, which is this package's `wasm` backend
- The same recordings, model files and decoding parameters for both; beam 4 unless stated
- Speed was measured with nothing else running, and every run had a new recognizer that did not know the text (medians of three; live delay: one run); results are in `bench/results/` of the repository

## Speed

60 s of joined FLEURS recordings. The real-time factor (RTF) is computing time divided by audio time; lower is faster.

**English, Russian, Ukrainian (`en-ru-uk`, Zipformer2)**

| | WebGPU, 1 CPU thread | WebGPU, 4 CPU threads | Original, 1 thread | Original, 4 threads |
| --- | --- | --- | --- | --- |
| Recording, beam 4 | 0.72 s (RTF 0.012) | 0.49 s (RTF 0.008) | 4.25 s (RTF 0.071) | 1.50 s (RTF 0.025) |
| Recording, beam 1 | 0.38 s (RTF 0.006) | 0.29 s (RTF 0.005) | 3.34 s (RTF 0.056) | 1.13 s (RTF 0.019) |
| Streaming, RTF | 0.078 | 0.060 | 0.421 | 0.224 |
| Live delay, median / 95 % | 12 / 105 ms | 12 / 77 ms | 43 / 566 ms | 31 / 321 ms |
| `finish()` | 0.16 s | 0.11 s | 1.49 s | 0.66 s |

**Bengali (`bn`, Zapformer)**

| | WebGPU, 1 CPU thread | WebGPU, 4 CPU threads | Original, 1 thread | Original, 4 threads |
| --- | --- | --- | --- | --- |
| Recording, beam 4 | 0.88 s (RTF 0.015) | 0.69 s (RTF 0.011) | 9.88 s (RTF 0.165) | 3.34 s (RTF 0.056) |
| Recording, beam 1 | 0.56 s (RTF 0.009) | 0.49 s (RTF 0.008) | 9.21 s (RTF 0.154) | 2.97 s (RTF 0.050) |
| Streaming, RTF | 0.079 | 0.070 | 1.079 | 0.395 |
| Live delay, median / 95 % | 14 / 83 ms | 14 / 66 ms | 803 / 1749 ms | 82 / 327 ms |
| `finish()` | 0.17 s | 0.14 s | 1.92 s | 0.90 s |

*Live delay* is the time from the moment a 100 ms piece of audio is complete until it has been processed. It excludes the time the model itself waits for more context. The 95 % value is the pieces that trigger a new full-context pass.

What this shows:

- More than one thread needs a [cross-origin isolated page](browsers.md#cpu-threads). Compare the first and third columns for ordinary pages, the second and fourth for isolated ones.
- On ordinary pages, WebGPU is 5.9 to 11.3 times as fast on recordings with beam 4, and 5.4 to 13.6 times in streaming.
- On isolated pages it is 3.1 to 4.9 times as fast on recordings with beam 4, and 3.7 to 5.6 times in streaming.
- WebGPU with one CPU thread is faster than the original with four, in every row.
- The Zapformer has a larger encoder and gains the most. With one CPU thread the original does not keep up with live speech.

## Where the time goes

On WebGPU the encoder is only a part of the work, so the decoder was optimized next. Before and after, one CPU thread, `en-ru-uk`, measured in Node with Dawn on the same computer:

| | Before | After |
| --- | --- | --- |
| 60 s recording, beam 4: total | 1512 ms | 709 ms |
| of it on the CPU | 1390 ms | 591 ms |
| 30 s streamed: total | 4628 ms | 2435 ms |
| of it on the CPU | 3349 ms | 1208 ms |

Words, times and punctuation were the same in every measured run before and after. [What was done, and what did not help](architecture.md#optimizations).

## Loading and memory

| | WebGPU, 1 CPU thread | WebGPU, 4 CPU threads | Original, 1 thread | Original, 4 threads |
| --- | --- | --- | --- | --- |
| `en-ru-uk`: from the cache until ready | 0.47 s | 0.46 s | 0.36 s | 0.35 s |
| `en-ru-uk`: WebAssembly memory | 26 MiB | 64 MiB | 96 MiB | 98 MiB |
| `en-ru-uk`: GPU buffers, peak | 98 MiB | 98 MiB | 0 | 0 |
| `bn`: from the cache until ready | 0.44 s | 0.44 s | 0.35 s | 0.36 s |
| `bn`: WebAssembly memory | 17 MiB | 64 MiB | 99 MiB | 140 MiB |
| `bn`: GPU buffers, peak | 149 MiB | 149 MiB | 0 | 0 |

GPU buffers are what the library allocates; the driver's own overhead is not visible to a page. Segments longer than 16 s need larger buffers: up to 159 MiB for `en-ru-uk` at the longest possible segment.

## Accuracy

FLEURS test recordings (a part of each set), transcribed as files. Word error rate after lowercasing and removing punctuation:

| Language | Recordings | Minutes | WebGPU | Original | Words that differ between the two |
| --- | --- | --- | --- | --- | --- |
| Ukrainian | 60 | 10.6 | 6.78 % | 6.78 % | 0 % |
| English | 73 | 11.6 | 7.27 % | 7.08 % | 0.32 % |
| Russian | 53 | 10.8 | 7.48 % | 7.75 % | 0.28 % |
| French | 58 | 10.5 | 8.85 % | 8.92 % | 0.61 % |
| Bengali | 43 | 9.8 | 11.98 % | 11.98 % | 0 % |

The differences go both ways and are 0 to 3 words per language, too few to call either backend more accurate. TinyASR publishes 6.5, 7.8, 5.1, 8.8 and 14.4 % for its full test sets with its own text normalization, so these are not directly comparable.

Streaming, on smaller samples:

| Language | Recordings | WebGPU | Original |
| --- | --- | --- | --- |
| Ukrainian | 16 | 6.59 % | 6.59 % |
| English | 16 | 9.33 % | 10.00 % |
| Russian | 16 | 7.26 % | 7.26 % |
| Bengali | 6 | 16.95 % | 16.95 % |

**Word times** (file mode): 94 to 97 % of all starts and ends are equal, 97 to 99 % are within 40 ms, which is one step of the model; the largest difference is 280 ms.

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
