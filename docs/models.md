# Models

## Published files

`MODELS` lists the 38 language packs with languages, sizes and SHA-256 sums. By default they come from [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) on Hugging Face at a fixed revision, and the sums are checked. They are not part of the npm package.

| File | Size | Needed |
| --- | --- | --- |
| `<languages>.tzf.gz` | 30 to 40 MB | always |
| `silero_vad.onnx.gz` (voice activity) | 1.9 MB | always |
| `tinypar.tpar.gz` (paragraphs) | 0.7 MB | unless `paragraphs: false` |
| `tinylid.bin.gz` (language identification) | 3.9 MB | at the first use |

## Hosting them yourself

```sh
bash scripts/get-models.sh public/models en-ru-uk
```

```js
await TinyAsr.create({ model: 'en-ru-uk', modelBaseUrl: '/models/' });
```

From another origin, the server must allow CORS. Serve the `.gz` files as they are; whether or not the server adds `Content-Encoding: gzip`, the library recognizes the content by its first bytes. Files from `modelBaseUrl` are not checked against the published sums.

## The TZF format

Read by [`src/webgpu/tzf.ts`](../src/webgpu/tzf.ts). Little-endian:

1. `TZF` and a version digit
2. Integer settings: count (u32), then name (u16 length, UTF-8) and value (i32)
3. From version 3, text settings: count, then name and value
4. Tensors: count, then name, type (u8), number of dimensions (u8), dimensions (u32), data aligned to 4 bytes
5. The vocabulary's pieces

Tensors are f32, or int4 / int8 with one scale (f32 or f16) per group of 64 weights or per row. Int4 values are stored with an offset of 8, two per byte, the lower half first.

## No conversion

**There is nothing to convert.** The WebGPU backend uploads the int4 and int8 data as it is in the file and unpacks it in the shaders, so both backends use the same files and the GPU holds the compact weights. Only small tensors (biases, normalizations, embeddings) are widened to f32.

A new model works if it is a TZF file of one of the two known architectures:

- Zipformer2, with cached state per stream
- Zapformer, with a sliding window for streaming

`node scripts/inspect-tzf.mjs <file>` prints a file's settings and tensors. TinyASR publishes no tool that makes TZF files from float32 checkpoints, and neither does this project.
