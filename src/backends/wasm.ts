/** The WASM backend: the original project's published WebAssembly builds, unchanged (native/upstream-wasm). */
import { Mod } from '../core/module.js';
import { TinyAsrError, message } from '../errors.js';
import type { BackendFactory } from './backend.js';
import { threaded, usableThreads, useThreads, type ThreadExports } from './threads.js';
import { wasmRelaxedSimd, wasmSimd } from './wasm-features.js';

interface UpstreamExports extends ThreadExports {
  tinyasr_session_push(s: number, pcm: number, n: number): number;
  tinyasr_session_finish(s: number): number;
  tinyasr_file_next(f: number): number;
}

export const wasmBackend: BackendFactory = {
  name: 'wasm',
  async prepare(ctx) {
    if (!wasmSimd()) throw new TinyAsrError('WASM_UNAVAILABLE', 'this browser has no WebAssembly SIMD');
    const suffix = wasmRelaxedSimd() ? '-relaxed.wasm' : '.wasm';
    const threads = usableThreads(ctx.threads);
    return {
      dispose() {},
      async load(files) {
        let m: Mod<UpstreamExports>, stop = () => {};
        if (threads > 1) ({ m, stop } = await threaded<UpstreamExports>(await ctx.runtime(`tinyasr-mt${suffix}`), threads));
        else m = new Mod((await WebAssembly.instantiate(await ctx.runtime(`tinyasr${suffix}`), { env: { now: () => performance.now() / 1000 } })).instance.exports as UpstreamExports);
        const { x } = m;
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
            languages: m.languages(models), architecture: `original (tinyasr ${x.tinyasr_version()})${suffix === '.wasm' ? '' : ', relaxed SIMD'}`, threads,
          },
          session(o) {
            const s = m.recognizer(o.language, (l, e, n) => x.tinyasr_session_new(models, l, o.adaptive ? x.tinyasr_clock() : 0, o.beam, +o.lowPower, e, n));
            m.bias(s, x.tinyasr_session_set_context, o.context);
            return {
              push: async (pcm) => m.with([pcm], (p) => m.str(x.tinyasr_session_push(s, p!, pcm.length))),
              finish: async () => m.str(x.tinyasr_session_finish(s)),
              free: () => x.tinyasr_session_free(s),
            };
          },
          file(o) {
            const f = m.recognizer(o.language, (l, e, n) => x.tinyasr_file_new(models, l, o.beam, e, n));
            m.bias(f, x.tinyasr_file_set_context, o.context);
            return {
              push: (pcm) => m.with([pcm], (p) => x.tinyasr_file_push(f, p!, pcm.length)),
              finish: () => x.tinyasr_file_finish(f),
              next: async () => { const r = x.tinyasr_file_next(f); return r ? m.str(r) : null; },
              position: () => x.tinyasr_file_position(f),
              free: () => x.tinyasr_file_free(f),
            };
          },
          detect: (file, pcm, candidates) => m.detect(file, files.vad, pcm, candidates),
          memory: () => ({ wasm: m.bytes, gpu: 0, gpuPeak: 0 }),
          dispose: async () => stop(),
        };
      },
    };
  },
};
