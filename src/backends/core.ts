/** Starts the WebAssembly core (native/), with threads where the page allows them. */
import { Mod } from '../core/module.js';
import type { CoreExports } from '../core/tasks.js';
import type { BackendContext } from './backend.js';
import { threaded, usableThreads } from './threads.js';

/** `relaxed`: the builds with relaxed SIMD, which the CPU encoder is faster with. */
export async function startCore(ctx: BackendContext, relaxed = false): Promise<{ m: Mod<CoreExports>; threads: number; stop(): void }> {
  const threads = usableThreads(ctx.threads), end = relaxed ? '-relaxed.wasm' : '.wasm';
  if (threads > 1) {
    const bytes = await ctx.runtime(`tinyasr-core-mt${end}`);
    try {
      return { ...(await threaded<CoreExports>(bytes, threads)), threads };
    } catch {
      // helper threads may be forbidden (a Content Security Policy without blob: workers): one thread does it too,
      // and `info.threads` says so
    }
  }
  const { instance } = await WebAssembly.instantiate(await ctx.runtime(`tinyasr-core${end}`), { env: { now: () => performance.now() / 1000 } });
  return { m: new Mod(instance.exports as CoreExports), threads: 1, stop() {} };
}
