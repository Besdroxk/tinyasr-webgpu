import type { ModelName } from './models.js';

/** A recognized word. `text` includes punctuation. A `"\n"` or `"\n\n"` text (with `join`) is a line / paragraph break. */
export interface Word {
  text: string;
  /** Seconds from the start of the audio. */
  start: number;
  end: number;
  /** Written without a space before it (Chinese characters, Khmer syllables, breaks). */
  join?: boolean;
}

/** Changes reported by a live session, in order. */
export type TranscriptEvent =
  /** Final words, after all earlier ones. */
  | { type: 'commit'; words: Word[] }
  /** At the end, with paragraphs on: replaces all committed words (the same text laid out in paragraphs). */
  | { type: 'replace'; words: Word[] }
  /** Words that may still change, replacing the previous `partial`: `open` from the full-context pass, `tail` (newest) from the streaming pass. */
  | { type: 'partial'; open: Word[]; tail: Word[] }
  /** At a pause `at` s: the probability that the speaker has finished (above 0.5 the sentence ends). */
  | { type: 'eou'; at: number; p: number };

export type BackendName = 'webgpu' | 'wasm';

/** Where a file comes from: a URL (absolute, or relative to the page) or its bytes. Gzipped or not. */
export type AssetSource = string | URL | ArrayBuffer | Uint8Array | Blob;

export interface ProgressInfo {
  /** `download`: bytes arriving; `load`: file complete, being prepared; `ready`: the backend is up. */
  phase: 'download' | 'load' | 'ready';
  /** The file this is about (`model`, `vad`, `paragraphs`, `languageId`, `runtime`). */
  asset: AssetName;
  loaded: number;
  /** 0 if unknown. */
  total: number;
  /** From the browser's cache, without a download. */
  cached: boolean;
}

export type AssetName = 'model' | 'vad' | 'paragraphs' | 'languageId' | 'runtime';

export interface WebGpuOptions {
  /** Default: `'high-performance'`. */
  powerPreference?: 'high-performance' | 'low-power';
  /** Accept a software (CPU) WebGPU adapter. Default: false, such an adapter counts as "no WebGPU". */
  allowSoftwareAdapter?: boolean;
}

export interface CreateOptions {
  /** A published language pack (see `MODELS`), or the URL / bytes of a `.tzf` or `.tzf.gz` file. */
  model: ModelName | AssetSource;
  /**
   * `'webgpu'` (default): fails if WebGPU can't be used. `'wasm'`: everything on the CPU.
   * `'auto'`: WebGPU, else WASM; `info.backend` says which, `info.fallbackReason` why.
   */
  backend?: BackendName | 'auto';
  /** Called when `backend: 'auto'` settles for WASM. */
  onFallback?: (reason: Error) => void;
  /** Where published model files are, instead of Hugging Face. */
  modelBaseUrl?: string | URL;
  /** Silero VAD (needed; default: from `modelBaseUrl`). */
  vad?: AssetSource;
  /** Paragraph segmentation (tinypar, 0.7 MB): `true` (default), `false`, or the file. */
  paragraphs?: boolean | AssetSource;
  /** Language identification (tinylid, 3.9 MB), loaded when first used. Default: from `modelBaseUrl`. */
  languageId?: AssetSource;
  /** Folder of the package's `.wasm` files, if your bundler does not handle `new URL(..., import.meta.url)`. */
  wasmBaseUrl?: string | URL;
  /** `true` (default): recognition runs in a Web Worker. `false`: on the calling thread. Or the URL of `dist/worker.js` (for pages whose CSP forbids `blob:` workers). */
  worker?: boolean | string | URL;
  /** CPU threads (of either backend): more than 1 needs a cross-origin isolated page. Default: up to 4. */
  threads?: number;
  /** Keep downloaded files in the browser's Cache Storage. Default: true. */
  cache?: boolean;
  webgpu?: WebGpuOptions;
  onProgress?: (p: ProgressInfo) => void;
  signal?: AbortSignal;
}

/** What recognition should favour: phrases, and raw text whose rare words (names, terms) are picked out. */
export interface ContextBias {
  /** Words or phrases exactly as they should be written (names, products, terms). At most 1024. */
  phrases?: readonly string[];
  /** Strongest: a title, contact or channel name. */
  title?: string;
  caption?: string;
  description?: string;
  /** Strength; default 1.3. */
  score?: number;
}

export interface DecodingOptions {
  /** One of `info.languages`, a locale of one (`'en-US'`), or `'auto'` (tinylid picks among them). May be left out if the model has one language. */
  language?: string;
  /** Beam width of the full-context pass; 1: greedy (fastest). Default 4. */
  beam?: number;
  context?: ContextBias;
}

export interface StreamOptions extends DecodingOptions {
  /** Fewer re-decodes and end-of-utterance checks, for slow devices. */
  lowPower?: boolean;
  /** `language: 'auto'`: seconds of audio heard before the language is chosen. Default 3. */
  detectAfter?: number;
  /**
   * `true` (default): re-decodes are spaced by how long they take. `false`: by audio time only, so results do not
   * depend on the device's speed (for tests).
   */
  adaptive?: boolean;
}

export interface TranscribeOptions extends DecodingOptions {
  /** Each finished piece as soon as it is decoded. */
  onSegment?: (s: Segment) => void;
  /** 0..1 */
  onProgress?: (done: number) => void;
  signal?: AbortSignal;
}

export interface Segment {
  text: string;
  start: number;
  end: number;
  words: Word[];
}

export interface Transcript {
  text: string;
  words: Word[];
  segments: Segment[];
  language: string;
  /** Seconds of audio. */
  duration: number;
  /** Seconds the recognition took. */
  elapsed: number;
}

export interface EngineInfo {
  /** What runs the recognizer's encoder (nearly all of the computation). */
  backend: BackendName | (string & {});
  /** Where each part runs. */
  components: Record<'encoder' | 'decoder' | 'vad' | 'features' | 'paragraphs' | 'languageId', 'webgpu' | 'wasm' | 'off' | (string & {})>;
  /** Why `backend: 'auto'` is not using WebGPU. */
  fallbackReason?: string;
  languages: string[];
  architecture: string;
  /** CPU threads in use. */
  threads: number;
  gpu?: { vendor: string; architecture: string; description: string };
  /** ms: downloads (or cache reads), then preparing the backend. */
  timing: { download: number; load: number };
}

export interface MemoryInfo {
  /** Bytes of WebAssembly memory. */
  wasm: number;
  /** Bytes of GPU buffers now, and at most so far. */
  gpu: number;
  gpuPeak: number;
}
