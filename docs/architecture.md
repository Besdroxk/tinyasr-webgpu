# Architecture

```
your code ── TinyAsr / StreamingSession          (page)
                 │ messages
             Engine ── Backend                   (Web Worker, or the page with worker: false)
                         ├─ webgpu: WGSL encoder  +  tinyasr-core (everything else)
                         └─ wasm:   tinyasr-core (everything, with TinyASR's CPU encoder)
```

## What runs where on WebGPU

| Part | Where | Why |
| --- | --- | --- |
| Encoder (Zipformer2, Zapformer) | GPU | Large matrix products on many frames at once |
| Features, voice activity | CPU | Small, in sequence |
| Decoder and beam search | CPU | Each step depends on the last one's result; every step would need a round trip to the GPU |
| Paragraphs, language identification | CPU | Short and rare |

The CPU part is TinyASR's own Rust code with a faster decoder and [a few corrections](upstream.md), so its rules for streaming, segments, end of utterance, timestamps and punctuation are the original ones.

The original code calls the encoder like a function, but a GPU answers later. `scripts/patch-core.py` therefore turns the few functions that lead to the encoder into `async` ones; [`native/ext.rs`](../native/ext.rs) stops them there, hands the features to JavaScript and continues with the result. This needs neither Asyncify nor `SharedArrayBuffer`. The script checks every edit, so a changed upstream version fails to build instead of building wrongly.

With threads, the bigger steps of the decoder are shared out to helper workers on one shared memory. The results are the same for any number of threads. One rule differs from the original: that one searches on one thread during live recognition, because there the encoder takes most of the time. With the encoder on the GPU the search does, so here it uses all threads, except with `lowPower`.

## One core for both backends

`tinyasr-core` contains TinyASR's CPU encoder too. Given a whole model it runs everything itself: that is the `wasm` backend. The WebGPU backend gives it the model without the encoder, and then it asks for encoder outputs. So both backends decode, segment and time words with the same code.

There are four builds, and a page loads one: with or without threads (`-mt`), and with or without relaxed SIMD (`-relaxed`). The CPU encoder is faster with relaxed SIMD, so the `wasm` backend takes it where the browser has it. The WebGPU backend does not need it. Until version 0.1.1 the `wasm` backend was TinyASR's published build, unchanged.

## The two passes

As in the original, a live session runs a **streaming pass**, which gives the newest words, and repeats a **full-context pass** over the current sentence, which corrects them and becomes final at a pause.

- Zipformer2 streaming keeps attention and convolution state per stream in GPU buffers. Only new frames are computed.
- Zapformer streaming recomputes a window of at most 301 feature frames, as the original does. The last two output frames belong to the next chunk and are left out.
- The full-context pass covers the open sentence, not the whole recording.

## Shaders

- **Weights** stay in the file's int4 / int8 packing and are unpacked during the product.
- **Plans**: a run is a fixed list of dispatches, made once per length class (400, 800 or 1664 rows, 50 per second of audio). Another length only changes parameters.
- **Buffers** are pooled within a plan, and nothing is allocated per run once a length class has been used.
- **Transfers**: features go up and the encoder's output comes back, once per run.
- **Attention** computes its softmax in workgroup memory.

## Optimizations

What made a measurable difference, in [numbers](benchmarks.md#where-the-time-goes):

- **Decoder states are kept by text** ([`history.rs`](../native/history.rs)). The decoder sees only the text so far, never the audio. A live session decodes the open sentence about three times a second, mostly to the same text, and now looks those states up. Up to 1024 are kept, about 6 KB each.
- **Integer products in the joiner's output layer** ([`dot.rs`](../native/dot.rs)). Weights are int8; activations are now rounded to 16 bits instead of widening every weight to f32.
- **A kernel for one row.** The original multiplies rows in pairs, but a decoder step usually has one.
- **CPU threads** for the search, also in live recognition.

What was tried and dropped:

- **Relaxed SIMD** for the WebGPU backend: no difference in the decoder.
- **A shader for 4 outputs x 4 rows per invocation**, to read memory less often. It was 14 % faster on 15 s of audio with the Zapformer, but about 2.5 times slower on streaming blocks, which are too small to fill the GPU.

What limits it now: a streaming block takes about 8 ms, of which about 3 ms are the browser's round trip to the GPU even with nothing to compute. `shader-f16` and subgroups were not tried; they may help on slower GPUs, which were not available for tests.

## Numerical differences

The original quantizes activations to int8 to be fast on a CPU. The GPU computes them in float. Compared on all 38 models:

| GPU encoder against | Relative difference of the output, mean per model |
| --- | --- |
| the original with float activations | below 1e-3 |
| the original as published (int8 activations) | 1 to 8 % |

So the difference is the original's own rounding, not the port. Single streaming blocks, mostly at pauses, amplify any rounding: up to 0.8 % against float and 39 % against int8, and the difference fades within a few blocks. The effect on the text is in the [benchmarks](benchmarks.md): 0 to 0.8 % of the words differ from the original's, without a trend in accuracy.

`npm run test:encoder -- <model> <language> <FLEURS set> [--float]` repeats the comparison after `bash scripts/build-core.sh debug`.

## Alternatives considered

This comparison is by design, from what each option requires. The alternatives were not built or measured.

| Option | For | Against |
| --- | --- | --- |
| **Own WGSL shaders** (chosen) | Reads the published files directly; compact weights on the GPU; tens of KB of code; runs on the minimum limits | Shaders to maintain; a new architecture needs new code |
| ONNX Runtime Web, WebGPU | Maintained operators for many GPUs | Megabytes of runtime; needs ONNX graphs, and only TZF files are published; the grouping of the int4 weights and the streaming state must be mapped onto its operators |
| Transformers.js | Ready pipelines | Based on ONNX Runtime; these architectures are not among its models |
| WebNN | Can reach NPUs | Not generally available in browsers |
| Rust with wgpu or Burn | One language | Larger WebAssembly; the same shaders would still be needed for these weights |
| float32 or float16 weights | Simpler shaders | About 8 or 4 times the memory of int4; needs a conversion |
