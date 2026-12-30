/** Everything that computes, behind plain-data calls, so it runs the same in a worker or on the calling thread. */
import type { Backend, BackendFactory, BackendFile, BackendSession, RecognizerOptions } from '../backends/backend.js';
import { wasmBackend } from '../backends/wasm.js';
import { webgpuBackend } from '../backends/webgpu.js';
import { TinyAsrError, message } from '../errors.js';
import type { EngineInfo, MemoryInfo, ProgressInfo, WebGpuOptions } from '../types.js';
import { loadFile, type FileRef } from './loader.js';

export interface EngineOptions {
  /** Tried in this order. */
  backends: (string | BackendFactory)[];
  files: { model: FileRef; vad: FileRef; paragraphs?: FileRef; languageId: FileRef };
  /** URL of each WebAssembly file by name. */
  runtime: Record<string, string>;
  threads: number;
  cache: boolean;
  webgpu: WebGpuOptions;
}

export interface Calls {
  init(o: EngineOptions): EngineInfo;
  session(o: RecognizerOptions & { lowPower: boolean; adaptive: boolean }): number;
  push(o: { id: number; pcm: Float32Array }): string;
  finish(o: { id: number }): string;
  close(o: { id: number }): void;
  file(o: RecognizerOptions & { pcm: Float32Array }): void;
  detect(o: { pcm: Float32Array; candidates: string[] }): { language: string; probability: number } | null;
  memory(o: Record<string, never>): MemoryInfo;
  dispose(o: Record<string, never>): void;
}
export type Method = keyof Calls;
export type Notice = { type: 'progress'; info: ProgressInfo } | { type: 'piece'; words: string; position: number };
export interface CallContext { signal: AbortSignal; notify(n: Notice): void }

/** A thread has other work too (messages, a cancellation): let it run. */
const breathe = () => new Promise<void>((r) => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); r(); }; c.port2.postMessage(0); });

export class Engine {
  private backend?: Backend;
  private options?: EngineOptions;
  private lid?: Promise<Uint8Array<ArrayBuffer>>;
  private sessions = new Map<number, { s: BackendSession; last: Promise<unknown> }>();
  private nextId = 1;

  async call<M extends Method>(method: M, args: Parameters<Calls[M]>[0], c: CallContext): Promise<ReturnType<Calls[M]>> {
    c.signal.throwIfAborted();
    return (await (this[method] as (a: unknown, c: CallContext) => unknown)(args, c)) as ReturnType<Calls[M]>;
  }

  private get up(): Backend {
    if (!this.backend) throw new TinyAsrError('DISPOSED', 'the recognizer has been disposed');
    return this.backend;
  }

  private async init(o: EngineOptions, c: CallContext): Promise<EngineInfo> {
    this.options = o;
    const t0 = performance.now(), abort = new AbortController(), signal = AbortSignal.any([c.signal, abort.signal]);
    const lc = { cache: o.cache, signal, progress: (info: ProgressInfo) => c.notify({ type: 'progress', info }) };
    let files: Promise<[Uint8Array<ArrayBuffer>, Uint8Array<ArrayBuffer>, Uint8Array<ArrayBuffer> | undefined]> | undefined, downloaded = 0, reason: string | undefined;
    const ctx = { threads: o.threads, webgpu: o.webgpu, signal, runtime: (name: string) => loadFile({ asset: 'runtime', source: o.runtime[name]! }, { ...lc, cache: false }) };
    try {
      for (const [i, b] of o.backends.entries()) {
        const factory = typeof b === 'string' ? { webgpu: webgpuBackend, wasm: wasmBackend }[b] : b;
        if (!factory) throw new TinyAsrError('INVALID_ARGUMENT', `there is no backend ${JSON.stringify(b)}`);
        try {
          const ready = await factory.prepare(ctx); // before the download: an unsupported device is known at once
          try {
            files ??= Promise.all([loadFile(o.files.model, lc), loadFile(o.files.vad, lc), o.files.paragraphs && loadFile(o.files.paragraphs, lc)]).then((f) => { downloaded = performance.now(); return f; });
            const [model, vad, paragraphs] = await files;
            const t1 = performance.now(), backend = await ready.load({ model, vad, paragraphs });
            if (signal.aborted) { await backend.dispose(); signal.throwIfAborted(); }
            this.backend = backend;
            c.notify({ type: 'progress', info: { phase: 'ready', asset: 'model', loaded: model.length, total: model.length, cached: false } });
            return { ...backend.info, fallbackReason: reason, timing: { download: downloaded - t0, load: performance.now() - t1 } };
          } catch (e) {
            ready.dispose();
            throw e;
          }
        } catch (e) {
          c.signal.throwIfAborted();
          const mine = e instanceof TinyAsrError && (e.code.startsWith('WEBGPU') || e.code === 'WASM_UNAVAILABLE');
          if (!mine || i === o.backends.length - 1) throw e; // a bad file is as bad for the next backend
          reason = message(e);
        }
      }
      throw new TinyAsrError('INVALID_ARGUMENT', 'no backend given');
    } catch (e) {
      abort.abort();
      void files?.catch(() => {});
      throw e;
    }
  }

  private session(o: Parameters<Calls['session']>[0]): number {
    const id = this.nextId++;
    this.sessions.set(id, { s: this.up.session(o), last: Promise.resolve() });
    return id;
  }

  /** One call at a time per session, in order. */
  private inTurn<T>(id: number, f: (s: BackendSession) => Promise<T>): Promise<T> {
    const e = this.sessions.get(id);
    if (!e) throw new TinyAsrError('DISPOSED', 'the session is closed');
    const r = e.last.then(() => { if (!this.sessions.has(id)) throw new DOMException('the session was closed', 'AbortError'); return f(e.s); });
    e.last = r.catch(() => {});
    return r;
  }
  private push(o: { id: number; pcm: Float32Array }): Promise<string> { return this.inTurn(o.id, (s) => s.push(o.pcm)); }
  private finish(o: { id: number }): Promise<string> { return this.inTurn(o.id, (s) => s.finish()); }
  private async close(o: { id: number }): Promise<void> {
    const e = this.sessions.get(o.id);
    if (!e) return;
    this.sessions.delete(o.id);
    await e.last; // the call running now still uses it
    e.s.free();
  }

  private files = new Set<Promise<void>>();
  private file(o: Parameters<Calls['file']>[0], c: CallContext): Promise<void> {
    const run = this.runFile(this.up.file(o), o.pcm, c);
    const done = run.catch(() => {}).then(() => { this.files.delete(done); });
    this.files.add(done);
    return run;
  }
  private async runFile(f: BackendFile, pcm: Float32Array, c: CallContext): Promise<void> {
    try {
      const drain = async () => {
        for (let words; (words = await f.next()) !== null;) {
          c.notify({ type: 'piece', words, position: f.position() });
          await breathe();
          c.signal.throwIfAborted();
          void this.up;
        }
      };
      for (let at = 0; at < pcm.length; at += 80_000) { // 5 s: the recognizer keeps only what it still needs
        f.push(pcm.subarray(at, at + 80_000));
        await drain();
        c.signal.throwIfAborted();
      }
      f.finish();
      await drain();
    } finally {
      f.free();
    }
  }

  private async detect(o: { pcm: Float32Array; candidates: string[] }, c: CallContext): Promise<{ language: string; probability: number } | null> {
    const backend = this.up;
    this.lid ??= loadFile(this.options!.files.languageId, { cache: this.options!.cache, signal: new AbortController().signal, progress: (info) => c.notify({ type: 'progress', info }) });
    let file: Uint8Array;
    try {
      file = await this.lid;
    } catch (e) {
      this.lid = undefined; // another try may work
      throw e;
    }
    c.signal.throwIfAborted();
    return backend.detect(file, o.pcm, o.candidates);
  }

  private memory(): MemoryInfo { return this.up.memory(); }

  private async dispose(): Promise<void> {
    const b = this.backend;
    this.backend = undefined;
    if (!b) return;
    await Promise.all([...this.sessions.keys()].map((id) => this.close({ id })));
    await Promise.all(this.files);
    await b.dispose();
  }
}
