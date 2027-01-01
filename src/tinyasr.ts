import { toPcm, type AudioInput } from './audio.js';
import type { BackendFactory } from './backends/backend.js';
import type { EngineOptions } from './engine/engine.js';
import type { Host } from './engine/host.js';
import type { FileRef } from './engine/loader.js';
import { TinyAsrError, message } from './errors.js';
import { MODELS, MODEL_BASE_URL, SUPPORT_FILES, type ModelFile, type ModelName } from './models.js';
import { StreamingSession } from './session.js';
import { wordsToText } from './text.js';
import type { AssetName, AssetSource, CreateOptions, DecodingOptions, EngineInfo, MemoryInfo, ProgressInfo, Segment, StreamOptions, Transcript, TranscribeOptions, Word } from './types.js';
import { runtimeUrls } from './urls.js';

const here = (u: string | URL): string => new URL(u, typeof location === 'undefined' ? undefined : location.href).href;

function fileRef(asset: AssetName, source: AssetSource | undefined, known: ModelFile | undefined, base: string): FileRef {
  if (source === undefined) return { asset, source: new URL(known!.file, base).href, size: known!.size, sha256: base === MODEL_BASE_URL ? known!.sha256 : undefined };
  return { asset, source: typeof source === 'string' || source instanceof URL ? here(source) : source };
}

/** A loaded recognizer. Several sessions and transcriptions can run at once. */
export class TinyAsr {
  private sessions = new Set<StreamingSession>();
  private disposed = false;
  private constructor(private host: Host, /** What runs where, and the model's languages. */ readonly info: Readonly<EngineInfo>, private onProgress?: (p: ProgressInfo) => void) {}

  /** Downloads a model (or takes it from the cache) and starts a backend. */
  static async create(o: Omit<CreateOptions, 'backend'> & { backend?: CreateOptions['backend'] | BackendFactory }): Promise<TinyAsr> {
    const { signal, onProgress } = o, backend = o.backend ?? 'webgpu';
    signal?.throwIfAborted();
    const custom = typeof backend === 'object';
    if (!custom && !['webgpu', 'wasm', 'auto'].includes(backend)) throw new TinyAsrError('INVALID_ARGUMENT', `there is no backend ${JSON.stringify(backend)}`);
    if (custom && o.worker) throw new TinyAsrError('INVALID_ARGUMENT', 'a custom backend runs on the calling thread: use worker: false');
    const base = o.modelBaseUrl === undefined ? MODEL_BASE_URL : here(String(o.modelBaseUrl).replace(/\/?$/, '/'));
    const named = typeof o.model === 'string' && Object.hasOwn(MODELS, o.model) ? MODELS[o.model as ModelName] : undefined;
    if (!named && typeof o.model === 'string' && !/[./]/.test(o.model)) throw new TinyAsrError('INVALID_ARGUMENT', `there is no published model ${JSON.stringify(o.model)} (see MODELS); a URL or the file's bytes work too`);
    if (o.model === undefined) throw new TinyAsrError('INVALID_ARGUMENT', 'model is missing');
    const par = o.paragraphs ?? true;
    const cores = globalThis.navigator?.hardwareConcurrency ?? 4;
    const options: EngineOptions = {
      backends: custom ? [backend] : backend === 'auto' ? ['webgpu', 'wasm'] : [backend],
      files: {
        model: fileRef('model', named ? undefined : o.model, named, base),
        vad: fileRef('vad', o.vad, SUPPORT_FILES.vad, base),
        paragraphs: par === false ? undefined : fileRef('paragraphs', par === true ? undefined : par, SUPPORT_FILES.paragraphs, base),
        languageId: fileRef('languageId', o.languageId, SUPPORT_FILES.languageId, base),
      },
      // some bundlers (Turbopack) give URLs without the origin, which mean nothing in a blob: worker
      runtime: Object.fromEntries(Object.entries(runtimeUrls(o.wasmBaseUrl === undefined ? undefined : here(String(o.wasmBaseUrl).replace(/\/?$/, '/')))).map(([n, u]) => [n, here(u)])),
      threads: o.threads ?? Math.min(4, Math.max(1, cores >> 1)),
      cache: o.cache ?? true,
      webgpu: o.webgpu ?? {},
    };
    const host = await openHost(custom ? false : o.worker ?? true);
    try {
      const info = await host.call('init', options, { signal, notify: (n) => { if (n.type === 'progress') onProgress?.(n.info); } });
      if (info.fallbackReason) o.onFallback?.(new TinyAsrError('WEBGPU_UNAVAILABLE', info.fallbackReason));
      return new TinyAsr(host, info, onProgress);
    } catch (e) {
      host.close();
      throw e;
    }
  }

  /** Starts live recognition. */
  stream(o: StreamOptions = {}): StreamingSession {
    this.alive();
    const language = this.language(o);
    const s = new StreamingSession(
      this.host,
      (language) => this.host.call('session', { language, beam: beam(o), context: o.context, lowPower: !!o.lowPower, adaptive: o.adaptive ?? true }),
      language,
      { after: o.detectAfter ?? 3, run: (pcm) => this.detectLanguage(pcm) },
      () => this.sessions.delete(s),
    );
    this.sessions.add(s);
    return s;
  }

  /** Recognizes a whole recording with full context (the most accurate way). */
  async transcribe(audio: AudioInput, o: TranscribeOptions = {}): Promise<Transcript> {
    this.alive();
    const t0 = performance.now(), pcm = toPcm(audio), duration = pcm.length / 16_000;
    let language = this.language(o);
    language ??= (await this.detectLanguage(pcm.subarray(0, 60 * 16_000), { signal: o.signal }))?.language ?? this.info.languages[0]!;
    const segments: Segment[] = [];
    await this.host.call('file', { pcm, language, beam: beam(o), context: o.context }, {
      signal: o.signal, transfer: [pcm.buffer],
      notify: (n) => {
        if (n.type !== 'piece') return;
        const words = JSON.parse(n.words) as Word[];
        if (words.length) {
          const s: Segment = { text: wordsToText(words).trim(), start: words[0]!.start, end: words.at(-1)!.end, words };
          segments.push(s);
          o.onSegment?.(s);
        }
        o.onProgress?.(duration ? Math.min(1, n.position / duration) : 1);
      },
    });
    o.onProgress?.(1);
    const words = segments.flatMap((s) => s.words);
    return { text: wordsToText(words), words, segments, language, duration, elapsed: (performance.now() - t0) / 1000 };
  }

  /** The language spoken, among `candidates` (default: the model's); null if there is no speech. */
  async detectLanguage(audio: AudioInput, o: { candidates?: readonly string[]; signal?: AbortSignal } = {}): Promise<{ language: string; probability: number } | null> {
    this.alive();
    const pcm = toPcm(audio);
    return this.host.call('detect', { pcm, candidates: [...(o.candidates ?? this.info.languages)] }, { signal: o.signal, transfer: [pcm.buffer], notify: (n) => { if (n.type === 'progress') this.onProgress?.(n.info); } });
  }

  memory(): Promise<MemoryInfo> { this.alive(); return this.host.call('memory', {}); }

  /** Ends every session and frees the GPU buffers, the memory and the worker. */
  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    await Promise.all([...this.sessions].map((s) => s.abort()));
    await this.host.call('dispose', {}).catch(() => {});
    this.host.close();
  }

  private alive(): void { if (this.disposed) throw new TinyAsrError('DISPOSED', 'the recognizer has been disposed'); }

  /** The language asked for; undefined: to be detected. */
  private language(o: DecodingOptions): string | undefined {
    const { languages } = this.info;
    if (o.language === 'auto') return languages.length === 1 ? languages[0] : undefined;
    if (o.language !== undefined) return fromLocale(o.language, languages);
    if (languages.length === 1) return languages[0];
    throw new TinyAsrError('LANGUAGE', `this model has several languages (${languages.join(', ')}): give one as language, or 'auto'`);
  }
}

/** A locale (`en-US`) as the model's code for its language. Other codes as they are: the recognizer knows the variants, and says what it has. */
function fromLocale(code: string, languages: readonly string[]): string {
  const key = (s: string) => s.trim().toLowerCase().replaceAll('_', '-');
  for (let c = key(code); c; c = c.slice(0, Math.max(0, c.lastIndexOf('-')))) {
    const found = languages.find((l) => key(l) === c);
    if (found !== undefined) return c === key(code) ? code : found;
  }
  return code;
}

function beam(o: DecodingOptions): number {
  const b = o.beam ?? 4;
  if (!(Number.isInteger(b) && b >= 1 && b <= 64)) throw new TinyAsrError('INVALID_ARGUMENT', `beam must be a whole number from 1 to 64, not ${b}`);
  return b;
}

async function openHost(worker: boolean | string | URL): Promise<Host> {
  const { InlineHost, WorkerHost } = await import('./engine/host.js');
  if (worker === false) return new InlineHost(new (await import('./engine/engine.js')).Engine());
  if (typeof Worker === 'undefined') throw new TinyAsrError('INVALID_ARGUMENT', 'there are no Web Workers here (server-side rendering?): create the recognizer in the browser');
  let url: string, blob = false;
  if (worker === true) {
    const { default: code } = await import('./worker-source.js');
    url = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }));
    blob = true;
  } else {
    url = here(worker);
  }
  try {
    return new WorkerHost(new Worker(url, { name: 'tinyasr' }));
  } catch (e) {
    throw new TinyAsrError('INTERNAL', `the recognition worker could not be started: ${message(e)}`, { cause: e });
  } finally {
    if (blob) setTimeout(() => URL.revokeObjectURL(url), 60_000); // WebKit reads it after the constructor returns
  }
}
