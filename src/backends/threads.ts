/** Threads for the WebAssembly builds that have them: Web Workers running the same module on one shared memory. */
import { Mod, type TinyAsrExports } from '../core/module.js';
import { wasmThreads } from './wasm-features.js';

export interface ThreadExports extends TinyAsrExports {
  tinyasr_set_parallel_for(m: number, f: number, user: number, threads: number): void;
  tinylid_set_parallel_for(h: number, f: number, user: number, threads: number): void;
  tinyasr_web_parallel_for(): number;
  tinyasr_web_task(task: number, ctx: number, i: number): void;
  __stack_pointer: WebAssembly.Global;
  __wasm_init_tls(p: number): void;
  __tls_size: WebAssembly.Global;
}

/** How many of `wanted` threads can be used here. (Atomics.wait is not allowed on a page's main thread.) */
export const usableThreads = (wanted: number): number => (wasmThreads() && typeof document === 'undefined' ? Math.max(1, wanted) : 1);

/** A helper thread: the same module on the shared memory with its own stack; takes its share of every parallel step. */
const HELPER = `onmessage = (ev) => {
  const w = ev.data;
  const e = new WebAssembly.Instance(w.mod, { env: { memory: w.memory, now: () => performance.now() / 1000, parallel_for() { throw new Error('nested parallel step'); } } }).exports;
  e.__stack_pointer.value = w.top; e.__wasm_init_tls(w.tls);
  postMessage('up');
  const ctl = w.ctl; let seen = 0;
  for (;;) {
    for (let k = 0; Atomics.load(ctl, 0) === seen; k++) if (k > 2000) Atomics.wait(ctl, 0, seen);
    seen = Atomics.load(ctl, 0);
    const n = ctl[1], task = ctl[4], ctx = ctl[5];
    for (;;) { const i = Atomics.add(ctl, 2, 1); if (i >= n) break; e.tinyasr_web_task(task, ctx, i); }
    Atomics.add(ctl, 3, 1); Atomics.notify(ctl, 3);
  }
};`;

export async function threaded<E extends ThreadExports>(bytes: Uint8Array<ArrayBuffer>, threads: number): Promise<{ m: Mod<E>; stop(): void }> {
  const memory = new WebAssembly.Memory({ initial: 1024, maximum: 16384, shared: true });
  const ctl = new Int32Array(new SharedArrayBuffer(64)); // step, tasks, next task, helpers done, task, context
  const helpers: Worker[] = [], n = threads - 1;
  const mod = await WebAssembly.compile(bytes);
  let run: ThreadExports['tinyasr_web_task'];
  const parallel_for = (count: number, task: number, ctx: number) => {
    ctl[1] = count; ctl[4] = task; ctl[5] = ctx;
    Atomics.store(ctl, 2, 0); Atomics.store(ctl, 3, 0);
    Atomics.add(ctl, 0, 1); Atomics.notify(ctl, 0);
    for (;;) { const i = Atomics.add(ctl, 2, 1); if (i >= count) break; run(task, ctx, i); }
    for (let k = 0, done; (done = Atomics.load(ctl, 3)) < n; k++) if (k > 2000) Atomics.wait(ctl, 3, done, 1);
  };
  const x = (await WebAssembly.instantiate(mod, { env: { memory, now: () => performance.now() / 1000, parallel_for } })).exports as E;
  run = x.tinyasr_web_task;
  const url = URL.createObjectURL(new Blob([HELPER], { type: 'text/javascript' })), STACK = 1 << 20;
  try {
    await new Promise<void>((ok, no) => {
      let up = 0;
      const timer = setTimeout(() => no(new Error('helper threads did not start')), 10_000);
      for (let k = 0; k < n; k++) {
        const w = new Worker(url);
        helpers.push(w);
        w.onerror = (e) => { e.preventDefault(); clearTimeout(timer); no(new Error(e.message || 'a helper thread failed')); };
        w.onmessage = () => { if (++up === n) { clearTimeout(timer); ok(); } };
        w.postMessage({ mod, memory, ctl, top: x.tinyasr_alloc(STACK) + STACK, tls: x.tinyasr_alloc(x.__tls_size.value as number) });
      }
    });
  } catch (e) {
    helpers.forEach((w) => w.terminate());
    throw e;
  } finally {
    URL.revokeObjectURL(url);
  }
  return { m: new Mod(x, memory), stop: () => helpers.forEach((w) => w.terminate()) };
}

/** Lets the loaded models (and language identification, once loaded) use the module's threads. */
export function useThreads(m: Mod<ThreadExports>, models: number, threads: number): void {
  const { x } = m;
  x.tinyasr_set_parallel_for(models, x.tinyasr_web_parallel_for(), 0, threads);
  m.parallelLid = (h) => x.tinylid_set_parallel_for(h, x.tinyasr_web_parallel_for(), 0, threads);
}
