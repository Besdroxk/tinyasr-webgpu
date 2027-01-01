# Relation to TinyASR

The recognizer is [TinyASR](https://github.com/dkaraush/tinyasr)'s. This page says which version of it is inside, what this project corrects ahead of it, and how to move to a newer one. Numbers with `#` are issues and pull requests of TinyASR.

**Inside:** commit [`388ffb2`](https://github.com/dkaraush/tinyasr/commit/388ffb2eb7) of 31 December 2026, the newest one when version 0.2.0 was made. TinyASR has no tagged releases.

## What came from TinyASR in 0.2.0

There was one change to the code since the version that 0.1 was built from: the live first pass of the Zapformer models no longer reads two output frames that belong to the next, unfinished chunk (#162, #170). Before, the newest words in their live captions were mostly wrong until the second pass corrected them. `asr.info.architecture` says which kind a model is.

Word error rate of the first pass alone, eight FLEURS recordings per language:

| Model | Language | 0.1.1 | 0.2.0 |
| --- | --- | --- | --- |
| Zapformer | Greek | 77.5 % | 9.3 % |
| Zapformer | Bengali | 81.3 % | 19.8 % |
| Zapformer | Georgian | 85.8 % | 19.4 % |
| Zapformer | Hungarian | 90.4 % | 21.2 % |
| Zipformer2 | Ukrainian | 9.2 % | 9.2 % |
| Zipformer2 | Chinese (characters) | 14.8 % | 14.8 % |

The WebAssembly files that TinyASR publishes for the web do not have the correction yet. That is one reason why the `wasm` backend now uses this project's own build.

## Corrections ahead of TinyASR

These problems are reported there and still open. The corrections are in [`scripts/patch-core.py`](../scripts/patch-core.py), partly after the pull requests named here and partly different from them. Both backends have them.

| Problem | Correction |
| --- | --- |
| Short phrases often came back empty: the decoder started with a context it never saw in training (#165, #169) | It starts as in training. Of two-word pieces cut out of running speech, 5 of 50 stay empty in French instead of 20, and 7 of 50 in Ukrainian instead of 19 |
| Beam search could lose long stretches of fast speech (#91, #160) | If it wrote very little for the time, it is compared with greedy search |
| The first word after a cut could be lost (#30, #132) | A word timed up to 0.25 s before the cut is kept, unless it is already in the text |
| On a slow device the part that is decoded again kept growing (#72, #77, #171), also in speech without words (#127, #156) | It is cut after 20 s in any case. On a simulated slow device, the longest pass in speech without pauses fell from 34 to 23 s (Ukrainian) and from 39 to 25 s (Greek), with the error rate within 0.3 points |
| Chinese text without spaces counted as one word, so it could not be cut (#96, #99) | The recognizer works with characters there. In speech without pauses the longest pass fell from 45 to 24 s and the error rate from 16.4 to 13.8 %. On a simulated slow device the error rate is 14.5 %; it was 13.2 % with passes too long for such a device |
| Silence was kept in memory for as long as it lasted (#176, #181) | At most 30 s are kept. Ten minutes of silence took 60 to 75 MB, now none |
| The end of a live session computed a streaming block that nobody reads (#133), and an end-of-turn pass in models that cannot use it (#119) | Both are skipped |
| Context needed words of two tokens or more (#120), at most 64 phrases (#157), did nothing with `beam: 1` (#158), and missed Chinese phrases inside a sentence (#144) | All of these work, and applications can give [`context.phrases`](api.md#context) |
| A locale such as `en-US` was refused (#172) | It selects the model's language |

## Looked at and left out

- **Kernels for x86 processors** (#121, #177): for native builds, not for WebAssembly.
- **Reusing buffers in voice activity detection** (#123, #152): the results would be the same, and the encoder and decoder take most of the time.
- **Persian half-spaces in context** (#153) **and context words that end inside another one** (#122): no recordings here to measure them with.
- **Checks in the C interface and for malformed models** (#176): the published models are verified by their SHA-256 sums, and a WebAssembly module cannot reach memory outside its own.

## What is specific to this project

The encoder in WGSL, the faster decoder, threads in live recognition and everything in TypeScript. See the [architecture](architecture.md).

## Moving to a newer version

```sh
git -C .upstream/tinyasr checkout <commit>
bash scripts/make-core-source.sh .upstream/tinyasr
bash scripts/build-core.sh debug
npm test && npm run test:extra
npm run test:encoder -- en-ru-uk uk uk_ua && npm run test:encoder -- bn bn bn_in
```

`patch-core.py` checks that each edit finds the text it expects as often as it expects it. When TinyASR takes over one of the corrections, the script stops there, and the edit can be removed. If the encoder itself changed, [`src/webgpu`](../src/webgpu) has to follow; the encoder test shows it.
