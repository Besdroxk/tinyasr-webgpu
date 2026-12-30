/** The WebGPU backend: the encoder in WGSL (src/webgpu), everything else in the WebAssembly core (native/). */
import { Mod } from '../core/module.js';
import { CHUNK, FULL, runTask, type CoreExports, type Encode } from '../core/tasks.js';
import { TinyAsrError, message } from '../errors.js';
import { adapterOptions, isSoftware } from '../webgpu/adapter.js';
import { Encoder } from '../webgpu/encoder.js';
import { Gpu } from '../webgpu/runtime.js';
import { parseTzf, withoutEncoder } from '../webgpu/tzf.js';
import { threaded, usableThreads, useThreads } from './threads.js';
import type { Backend, BackendContext, BackendFactory, BackendFile, BackendFiles, BackendSession, RecognizerOptions } from './backend.js';

const unavailable = (why: string, cause?: unknown) => new TinyAsrError('WEBGPU_UNAVAILABLE', why, { cause });

async function openDevice(o: BackendContext['webgpu']): Promise<{ device: GPUDevice; info: GPUAdapterInfo }> {
  const gpu = (globalThis.navigator as Navigator | undefined)?.gpu;
  if (!gpu) throw unavailable(globalThis.isSecureContext === false ? 'WebGPU needs a secure context (https or localhost)' : 'this browser has no WebGPU');
  let adapter: GPUAdapter | null;
  try {
    adapter = await gpu.requestAdapter(adapterOptions(o.powerPreference));
  } catch (e) {
    throw unavailable(`no WebGPU adapter: ${message(e)}`, e);
  }
  if (!adapter) throw unavailable('no WebGPU adapter: the GPU or its driver is not supported');
  const info = adapter.info ?? ({} as GPUAdapterInfo);
  const soft = isSoftware(info);
  if (soft && !o.allowSoftwareAdapter) throw unavailable('the only WebGPU adapter is a software one (it would run on the CPU)');
  const l = adapter.limits;
  if (l.maxComputeInvocationsPerWorkgroup < 64 || l.maxStorageBuffersPerShaderStage < 6 || l.maxComputeWorkgroupStorageSize < 16384) throw unavailable('the GPU\'s compute limits are too low');
  try {
    const device = await adapter.requestDevice({
      label: 'tinyasr',
      // the defaults (128 / 256 MiB) are enough for the usual lengths; more only if the adapter has it
      requiredLimits: { maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxBufferSize: l.maxBufferSize },
    });
    return { device, info };
  } catch (e) {
    throw unavailable(`the WebGPU device could not be opened: ${message(e)}`, e);
  }
}

export const webgpuBackend: BackendFactory = {
  name: 'webgpu',
  async prepare(ctx) {
    const { device, info } = await openDevice(ctx.webgpu);
    let failure: TinyAsrError | undefined, closing = false;
    void device.lost.then((l) => { if (!closing) failure ??= new TinyAsrError('WEBGPU_DEVICE_LOST', `the GPU device was lost (${l.reason}): ${l.message}`); });
    // errors outside a promise (validation, out of memory) would otherwise only show as wrong results
    device.addEventListener('uncapturederror', (e) => { failure ??= new TinyAsrError('WEBGPU_ERROR', e.error.message); });
    const check = () => { if (failure) throw failure; };
    const close = () => { closing = true; device.destroy(); };
    return { load: (files) => load(ctx, files, device, info, check).catch((e) => { close(); throw e; }).then((b) => ({ ...b, dispose: async () => { await b.dispose(); close(); } })), dispose: close };
  },
};

/** The CPU part, with threads where the page allows them. */
async function startCore(ctx: BackendContext): Promise<{ m: Mod<CoreExports>; threads: number; stop(): void }> {
  const threads = usableThreads(ctx.threads);
  if (threads > 1) {
    const bytes = await ctx.runtime('tinyasr-core-mt.wasm');
    try {
      return { ...(await threaded<CoreExports>(bytes, threads)), threads };
    } catch {
      // helper threads may be forbidden (a Content Security Policy without blob: workers): one thread does it too,
      // and `info.threads` says so
    }
  }
  const { instance } = await WebAssembly.instantiate(await ctx.runtime('tinyasr-core.wasm'), { env: { now: () => performance.now() / 1000 } });
  return { m: new Mod(instance.exports as CoreExports), threads: 1, stop() {} };
}

async function load(ctx: BackendContext, files: BackendFiles, device: GPUDevice, gi: GPUAdapterInfo, check: () => void): Promise<Backend> {
  const starting = startCore(ctx);
  const gpu = new Gpu(device);
  let encoder: Encoder, core: Uint8Array;
  try {
    const tzf = parseTzf(files.model);
    encoder = new Encoder(gpu, tzf);
    core = withoutEncoder(tzf, encoder.d0, encoder.dim);
  } catch (e) {
    void starting.then((c) => c.stop(), () => {});
    throw new TinyAsrError('MODEL_FORMAT', message(e), { cause: e });
  }
  const [cpu, warm] = await Promise.allSettled([starting, guarded(() => encoder.warmUp())]);
  if (cpu.status === 'rejected') throw cpu.reason;
  const { m, threads, stop } = cpu.value, { x } = m;
  if (warm.status === 'rejected') {
    stop();
    throw warm.reason;
  }
  let models: number;
  try {
    models = m.loadModels(core, files.vad, files.paragraphs);
  } catch (e) {
    stop();
    throw new TinyAsrError('MODEL_FORMAT', message(e), { cause: e });
  }
  if (threads > 1) useThreads(m, models, threads);

  async function guarded<T>(f: () => Promise<T>): Promise<T> {
    check();
    try {
      const r = await f();
      check();
      return r;
    } catch (e) {
      check(); // the device's own error says more
      if (e instanceof TinyAsrError) throw e;
      throw new TinyAsrError('WEBGPU_ERROR', message(e), { cause: e });
    }
  }
  const encode: Encode = (kind, id, feats, t, lang) => guarded(() => (kind === FULL ? encoder.full(feats, t, lang) : kind === CHUNK ? encoder.chunk(id, feats, t, lang) : encoder.window(feats, t, lang)));
  const run = (task: number) => runTask(m, task, encoder.dim, encode);

  return {
    info: {
      backend: 'webgpu',
      components: { encoder: 'webgpu', decoder: 'wasm', vad: 'wasm', features: 'wasm', paragraphs: files.paragraphs ? 'wasm' : 'off', languageId: 'wasm' },
      languages: m.languages(models), architecture: encoder.kind, threads,
      gpu: { vendor: gi.vendor ?? '', architecture: gi.architecture ?? '', description: gi.description ?? '' },
    },
    session(o): BackendSession {
      const s = m.recognizer(o.language, (l, e, n) => x.tinyasr_session_new(models, l, o.adaptive ? x.tinyasr_clock() : 0, o.beam, +o.lowPower, e, n));
      m.bias(s, x.tinyasr_session_set_context, o.context);
      const stream = x.tinyasr_session_stream_id(s);
      return {
        push: async (pcm) => (await run(m.with([pcm], (p) => x.tinyasr_session_push_task(s, p!, pcm.length)))) ?? '[]',
        finish: async () => (await run(x.tinyasr_session_finish_task(s))) ?? '[]',
        free() { x.tinyasr_session_free(s); encoder.freeStream(stream); },
      };
    },
    file(o: RecognizerOptions): BackendFile {
      const f = m.recognizer(o.language, (l, e, n) => x.tinyasr_file_new(models, l, o.beam, e, n));
      m.bias(f, x.tinyasr_file_set_context, o.context);
      return {
        push: (pcm) => m.with([pcm], (p) => x.tinyasr_file_push(f, p!, pcm.length)),
        finish: () => x.tinyasr_file_finish(f),
        next: () => run(x.tinyasr_file_next_task(f)),
        position: () => x.tinyasr_file_position(f),
        free: () => x.tinyasr_file_free(f),
      };
    },
    detect: (file, pcm, candidates) => m.detect(file, files.vad, pcm, candidates),
    memory: () => ({ wasm: m.bytes, gpu: gpu.bytes, gpuPeak: gpu.peakBytes }),
    dispose: async () => { stop(); await encoder.destroy(); },
  };
}
