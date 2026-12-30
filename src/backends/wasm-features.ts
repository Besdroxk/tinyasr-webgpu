// one-function modules that use the feature
const SIMD = [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11];
const RELAXED = [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0, 65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11];
export const wasmSimd = (): boolean => typeof WebAssembly === 'object' && WebAssembly.validate(new Uint8Array(SIMD));
export const wasmRelaxedSimd = (): boolean => typeof WebAssembly === 'object' && WebAssembly.validate(new Uint8Array(RELAXED));
export const wasmThreads = (): boolean => globalThis.crossOriginIsolated === true && typeof SharedArrayBuffer === 'function' && typeof Worker === 'function';
