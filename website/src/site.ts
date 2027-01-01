/** Names, addresses and navigation used on several pages. */
export const REPOSITORY = 'https://github.com/Besdroxk/tinyasr-webgpu';
export const NPM = 'https://www.npmjs.com/package/tinyasr-webgpu';
export const UPSTREAM = 'https://github.com/dkaraush/tinyasr';

/** A path of this site with the base path in front: `to('demo/')`. */
export const to = (path = ''): string => import.meta.env.BASE_URL.replace(/\/?$/, '/') + path;

/** Order and descriptions of the documents in ../docs. A file that is not listed here comes last. */
export const DOCS: Record<string, string> = {
  api: 'Every option, method, event and error of the library.',
  models: 'The published language packs, hosting them yourself, and the file format.',
  browsers: 'Where it runs, threads, device loss and content security policy.',
  benchmarks: 'Speed, memory and accuracy against the original WebAssembly build.',
  architecture: 'What runs on the GPU and what on the CPU, and why.',
  upstream: 'Which version of TinyASR is inside, and what is corrected ahead of it.',
};
export const docOrder = (id: string): number => { const i = Object.keys(DOCS).indexOf(id); return i < 0 ? Infinity : i; };
