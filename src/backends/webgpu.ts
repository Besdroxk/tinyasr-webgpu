/** The WebGPU backend: the encoder in WGSL (src/webgpu), everything else in the WebAssembly core (native/). */
import { CHUNK, FULL, runTask, type Encode } from '../core/tasks.js';
import { TinyAsrError, message } from '../errors.js';
import { adapterOptions, isSoftware } from '../webgpu/adapter.js';
import { Encoder } from '../webgpu/encoder.js';
import { Gpu } from '../webgpu/runtime.js';
import { parseTzf, withoutEncoder } from '../webgpu/tzf.js';
import type { Backend, BackendContext, BackendFactory, BackendFiles } from './backend.js';
import { startCore } from './core.js';
import { recognizers } from './recognizers.js';
import { useThreads } from './threads.js';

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
  const { m, threads, stop } = cpu.value;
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

  return {
    info: {
      backend: 'webgpu',
      components: { encoder: 'webgpu', decoder: 'wasm', vad: 'wasm', features: 'wasm', paragraphs: files.paragraphs ? 'wasm' : 'off', languageId: 'wasm' },
      languages: m.languages(models), architecture: encoder.kind, threads,
      gpu: { vendor: gi.vendor ?? '', architecture: gi.architecture ?? '', description: gi.description ?? '' },
    },
    ...recognizers(m, models, (task) => runTask(m, task, encoder.dim, encode), (id) => encoder.freeStream(id)),
    detect: (file, pcm, candidates) => m.detect(file, files.vad, pcm, candidates),
    memory: () => ({ wasm: m.bytes, gpu: gpu.bytes, gpuPeak: gpu.peakBytes }),
    dispose: async () => { stop(); await encoder.destroy(); },
  };
}
