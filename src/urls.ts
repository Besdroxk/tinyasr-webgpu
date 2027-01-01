/** Where the package's WebAssembly files are. Bundlers find and copy them by these exact expressions. */
export function runtimeUrls(base?: string): Record<string, string> {
  if (base !== undefined) {
    return Object.fromEntries(['tinyasr-core', 'tinyasr-core-mt', 'tinyasr-core-relaxed', 'tinyasr-core-mt-relaxed'].map((n) => [`${n}.wasm`, new URL(`${n}.wasm`, base).href]));
  }
  return {
    'tinyasr-core.wasm': new URL('./wasm/tinyasr-core.wasm', import.meta.url).href,
    'tinyasr-core-mt.wasm': new URL('./wasm/tinyasr-core-mt.wasm', import.meta.url).href,
    'tinyasr-core-relaxed.wasm': new URL('./wasm/tinyasr-core-relaxed.wasm', import.meta.url).href,
    'tinyasr-core-mt-relaxed.wasm': new URL('./wasm/tinyasr-core-mt-relaxed.wasm', import.meta.url).href,
  };
}
