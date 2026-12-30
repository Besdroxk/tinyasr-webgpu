/** Where the package's WebAssembly files are. Bundlers find and copy them by these exact expressions. */
export function runtimeUrls(base?: string): Record<string, string> {
  if (base !== undefined) {
    return Object.fromEntries(['tinyasr-core', 'tinyasr-core-mt', 'tinyasr', 'tinyasr-relaxed', 'tinyasr-mt', 'tinyasr-mt-relaxed'].map((n) => [`${n}.wasm`, new URL(`${n}.wasm`, base).href]));
  }
  return {
    'tinyasr-core.wasm': new URL('./wasm/tinyasr-core.wasm', import.meta.url).href,
    'tinyasr-core-mt.wasm': new URL('./wasm/tinyasr-core-mt.wasm', import.meta.url).href,
    'tinyasr.wasm': new URL('./wasm/tinyasr.wasm', import.meta.url).href,
    'tinyasr-relaxed.wasm': new URL('./wasm/tinyasr-relaxed.wasm', import.meta.url).href,
    'tinyasr-mt.wasm': new URL('./wasm/tinyasr-mt.wasm', import.meta.url).href,
    'tinyasr-mt-relaxed.wasm': new URL('./wasm/tinyasr-mt-relaxed.wasm', import.meta.url).href,
  };
}
