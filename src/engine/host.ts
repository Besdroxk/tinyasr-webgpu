/** How the API reaches the engine: directly, or in a Web Worker through messages. */
import { TinyAsrError, fromWire, toWire, type WireError } from '../errors.js';
import type { CallContext, Calls, Engine, Method, Notice } from './engine.js';

export interface Host {
  call<M extends Method>(method: M, args: Parameters<Calls[M]>[0], o?: { signal?: AbortSignal; notify?: (n: Notice) => void; transfer?: Transferable[] }): Promise<ReturnType<Calls[M]>>;
  close(): void;
}

type ToWorker = { id: number; method: Method; args: unknown } | { id: number; abort: true };
type FromWorker = { id: number; ok: true; value: unknown } | { id: number; ok: false; error: WireError } | { id: number; notice: Notice };

export class InlineHost implements Host {
  constructor(private engine: Engine) {}
  call: Host['call'] = (method, args, o = {}) => this.engine.call(method, args, { signal: o.signal ?? new AbortController().signal, notify: o.notify ?? (() => {}) } satisfies CallContext);
  close(): void {}
}

export class WorkerHost implements Host {
  private calls = new Map<number, { ok: (v: never) => void; no: (e: unknown) => void; notify?: (n: Notice) => void }>();
  private next = 1;
  private dead?: Error;
  constructor(private worker: Worker) {
    worker.onmessage = (ev: MessageEvent<FromWorker>) => {
      const m = ev.data, c = this.calls.get(m.id);
      if (!c) return;
      if ('notice' in m) { c.notify?.(m.notice); return; }
      this.calls.delete(m.id);
      if (m.ok) c.ok(m.value as never);
      else c.no(fromWire(m.error));
    };
    worker.onerror = (e) => { e.preventDefault(); this.fail(new TinyAsrError('INTERNAL', `the recognition worker failed: ${e.message || 'it could not be started (a Content-Security-Policy without worker-src blob:?)'}`)); };
  }

  call: Host['call'] = (method, args, o = {}) => {
    if (this.dead) return Promise.reject(this.dead);
    const id = this.next++, { signal } = o;
    if (signal?.aborted) return Promise.reject(signal.reason);
    return new Promise<never>((ok, no) => {
      const abort = () => this.worker.postMessage({ id, abort: true } satisfies ToWorker);
      const end = () => signal?.removeEventListener('abort', abort);
      signal?.addEventListener('abort', abort, { once: true });
      this.calls.set(id, { ok: (v) => { end(); ok(v); }, no: (e) => { end(); no(signal?.aborted ? signal.reason : e); }, notify: o.notify });
      this.worker.postMessage({ id, method, args } satisfies ToWorker, o.transfer ?? []);
    });
  };

  private fail(e: Error): void {
    this.dead = e;
    this.calls.forEach((c) => c.no(e));
    this.calls.clear();
  }
  close(): void { this.worker.terminate(); this.fail(new TinyAsrError('DISPOSED', 'the recognizer has been disposed')); }
}

/** The worker's side. */
export function serve(engine: Engine, port: { postMessage(m: unknown): void; onmessage: ((ev: MessageEvent) => void) | null }): void {
  const running = new Map<number, AbortController>();
  port.onmessage = async (ev: MessageEvent<ToWorker>) => {
    const m = ev.data;
    if ('abort' in m) { running.get(m.id)?.abort(); return; }
    const c = new AbortController(), post = (r: FromWorker) => port.postMessage(r);
    running.set(m.id, c);
    try {
      post({ id: m.id, ok: true, value: await engine.call(m.method, m.args as never, { signal: c.signal, notify: (notice) => post({ id: m.id, notice }) }) });
    } catch (e) {
      post({ id: m.id, ok: false, error: toWire(e) });
    } finally {
      running.delete(m.id);
    }
  };
}
