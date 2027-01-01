/** The WASM backend: everything on the CPU, the encoder with TinyASR's own kernels. The core is the WebGPU backend's. */
import { runTask } from '../core/tasks.js';
import { TinyAsrError, message } from '../errors.js';
import type { BackendFactory } from './backend.js';
import { startCore } from './core.js';
import { recognizers } from './recognizers.js';
import { useThreads } from './threads.js';
import { wasmRelaxedSimd, wasmSimd } from './wasm-features.js';

const inside = () => { throw new Error('the encoder is in the core'); };

export const wasmBackend: BackendFactory = {
  name: 'wasm',
  async prepare(ctx) {
    if (!wasmSimd()) throw new TinyAsrError('WASM_UNAVAILABLE', 'this browser has no WebAssembly SIMD');
    const relaxed = wasmRelaxedSimd();
    return {
      dispose() {},
      async load(files) {
        const { m, threads, stop } = await startCore(ctx, relaxed);
        let models: number;
        try {
          models = m.loadModels(files.model, files.vad, files.paragraphs);
        } catch (e) {
          stop();
          throw new TinyAsrError('MODEL_FORMAT', message(e), { cause: e });
        }
        if (threads > 1) useThreads(m, models, threads);
        return {
          info: {
            backend: 'wasm',
            components: { encoder: 'wasm', decoder: 'wasm', vad: 'wasm', features: 'wasm', paragraphs: files.paragraphs ? 'wasm' : 'off', languageId: 'wasm' },
            languages: m.languages(models), architecture: `tinyasr ${m.x.tinyasr_version()}${relaxed ? ', relaxed SIMD' : ''}`, threads,
          },
          ...recognizers(m, models, (task) => runTask(m, task, 0, inside)),
          detect: (file, pcm, candidates) => m.detect(file, files.vad, pcm, candidates),
          memory: () => ({ wasm: m.bytes, gpu: 0, gpuPeak: 0 }),
          dispose: async () => stop(),
        };
      },
    };
  },
};
