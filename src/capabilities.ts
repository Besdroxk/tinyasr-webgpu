import { wasmRelaxedSimd, wasmSimd, wasmThreads } from './backends/wasm-features.js';
import { adapterOptions, isSoftware } from './webgpu/adapter.js';

export interface Capabilities {
  webgpu: {
    available: boolean;
    /** Why not. */
    reason?: string;
    /** The adapter runs on the CPU (refused unless `webgpu.allowSoftwareAdapter`). */
    software: boolean;
    adapter?: { vendor: string; architecture: string; description: string };
    limits?: { maxBufferSize: number; maxStorageBufferBindingSize: number };
  };
  wasm: { simd: boolean; relaxedSimd: boolean; /** Needs a cross-origin isolated page. */ threads: boolean };
}

/** What this browser can run, without loading anything. */
export async function getCapabilities(): Promise<Capabilities> {
  const wasm = { simd: wasmSimd(), relaxedSimd: wasmRelaxedSimd(), threads: wasmThreads() };
  const no = (reason: string): Capabilities => ({ webgpu: { available: false, reason, software: false }, wasm });
  const gpu = (globalThis.navigator as Navigator | undefined)?.gpu;
  if (!gpu) return no(globalThis.isSecureContext === false ? 'needs a secure context (https or localhost)' : 'this browser has no WebGPU');
  const a = await gpu.requestAdapter(adapterOptions()).catch(() => null);
  if (!a) return no('no adapter: the GPU or its driver is not supported');
  const i = a.info, software = isSoftware(i);
  return {
    webgpu: {
      available: !software, software, reason: software ? 'only a software adapter' : undefined,
      adapter: { vendor: i.vendor, architecture: i.architecture, description: i.description },
      limits: { maxBufferSize: a.limits.maxBufferSize, maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize },
    },
    wasm,
  };
}
