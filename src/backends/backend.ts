/** What a backend is: implement this (and pass a factory as `backend` with `worker: false`) to add one. */
import type { ContextBias, EngineInfo, MemoryInfo, WebGpuOptions } from '../types.js';

export interface BackendFiles {
  model: Uint8Array<ArrayBuffer>;
  vad: Uint8Array<ArrayBuffer>;
  paragraphs?: Uint8Array<ArrayBuffer>;
}

export interface BackendContext {
  /** The bytes of one of the package's WebAssembly files. */
  runtime(file: string): Promise<Uint8Array<ArrayBuffer>>;
  threads: number;
  webgpu: WebGpuOptions;
  signal: AbortSignal;
}

export interface RecognizerOptions {
  language: string;
  beam: number;
  context?: ContextBias;
}

/** A live session. Calls come one at a time; results are the JSON events of `TranscriptEvent[]`. */
export interface BackendSession {
  push(pcm: Float32Array): Promise<string>;
  finish(): Promise<string>;
  free(): void;
}

/** A recording fed in pieces. */
export interface BackendFile {
  push(pcm: Float32Array): void;
  finish(): void;
  /** The next piece's words (JSON `Word[]`); null: more audio is needed, or (after `finish`) the end. */
  next(): Promise<string | null>;
  /** Seconds recognized so far. */
  position(): number;
  free(): void;
}

export interface Backend {
  readonly info: Pick<EngineInfo, 'backend' | 'components' | 'languages' | 'architecture' | 'threads' | 'gpu'>;
  session(o: RecognizerOptions & { lowPower: boolean; adaptive: boolean }): BackendSession;
  file(o: RecognizerOptions): BackendFile;
  /** Spoken language of `pcm` among `candidates` (null: no speech), with the tinylid model `file`. */
  detect(file: Uint8Array, pcm: Float32Array, candidates: string[]): { language: string; probability: number } | null;
  memory(): MemoryInfo;
  dispose(): Promise<void>;
}

/** Makes a backend: first `prepare` (is it possible here? throws if not; before any model download), then `load`. */
export interface BackendFactory {
  readonly name: string;
  prepare(ctx: BackendContext): Promise<{ load(files: BackendFiles): Promise<Backend>; dispose(): void }>;
}
