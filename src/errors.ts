export type TinyAsrErrorCode =
  | 'WEBGPU_UNAVAILABLE'
  | 'WEBGPU_DEVICE_LOST'
  | 'WEBGPU_ERROR'
  | 'WASM_UNAVAILABLE'
  | 'MODEL_DOWNLOAD'
  | 'MODEL_INTEGRITY'
  | 'MODEL_FORMAT'
  | 'LANGUAGE'
  | 'INVALID_ARGUMENT'
  | 'MICROPHONE'
  | 'DISPOSED'
  | 'INTERNAL';

/** Every failure of the library except cancellation, which is an `AbortError` `DOMException` (or the signal's reason). */
export class TinyAsrError extends Error {
  override readonly name = 'TinyAsrError';
  constructor(readonly code: TinyAsrErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
  }
}

export const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

export interface WireError { name: string; code?: TinyAsrErrorCode; message: string }

/** Errors as plain data between threads. */
export function toWire(e: unknown): WireError {
  if (e instanceof TinyAsrError) return { name: e.name, code: e.code, message: e.message };
  if (e instanceof Error || e instanceof DOMException) return { name: e.name, message: e.message };
  return { name: 'Error', message: String(e) };
}

export function fromWire(w: WireError): Error {
  if (w.name === 'AbortError') return new DOMException(w.message, 'AbortError');
  return new TinyAsrError(w.code ?? 'INTERNAL', w.message);
}
