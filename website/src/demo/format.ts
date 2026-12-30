import { MODELS, type EngineInfo, type ModelName } from 'tinyasr-webgpu';

export const megabytes = (bytes: number): string => `${(bytes / 1e6).toFixed(1)} MB`;

/** 'uk' -> 'Ukrainian'. Codes the browser has no name for stay as they are. */
export function languageName(code: string): string {
  try { return new Intl.DisplayNames('en', { type: 'language' }).of(code.replace('_latn', '-Latn')) ?? code; } catch { return code; }
}

/** The model for the browser's language: the most specific one, but English with Russian and Ukrainian for those three. */
export function suggestedModel(language = navigator.language): ModelName {
  const base = language.split('-')[0]!, names = Object.keys(MODELS) as ModelName[];
  const speaks = (n: ModelName) => MODELS[n].languages.some((l: string) => l === base || l.startsWith(`${base}-`));
  return speaks('en-ru-uk') ? 'en-ru-uk' : names.find((n) => n.split('-')[0] === base) ?? names.find(speaks) ?? 'en-ru-uk';
}

export function facts(info: EngineInfo, memory?: { wasm: number; gpu: number }): [string, string][] {
  const gpu = info.gpu && [info.gpu.vendor, info.gpu.architecture, info.gpu.description].filter(Boolean).join(' ');
  return [
    ['Backend', info.backend === 'webgpu' ? 'WebGPU' : `WebAssembly${info.fallbackReason ? `, because WebGPU can't be used: ${info.fallbackReason}` : ''}`],
    ...(gpu ? [['GPU', gpu] as [string, string]] : []),
    ['CPU threads', String(info.threads)],
    ...(memory ? [['Memory', `${megabytes(memory.wasm)} WebAssembly, ${megabytes(memory.gpu)} GPU`] as [string, string]] : []),
  ];
}
