/** Browsers on Windows ignore the preference, with a warning in the console: only given there if asked for. */
export const adapterOptions = (p?: GPUPowerPreference): GPURequestAdapterOptions =>
  p === undefined && /Windows/.test(navigator.userAgent) ? {} : { powerPreference: p ?? 'high-performance' };

/** Does this adapter compute on the CPU? */
export const isSoftware = (info: GPUAdapterInfo): boolean =>
  info.isFallbackAdapter || /swiftshader|llvmpipe|basic render/i.test(`${info.architecture} ${info.description}`);
