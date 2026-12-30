/** Runs the core's calls whose encoder is outside: the request / response loop of native/ext.rs. */
import type { ThreadExports } from '../backends/threads.js';
import type { Mod } from './module.js';

export interface CoreExports extends ThreadExports {
  tinyasr_session_push_task(s: number, pcm: number, n: number): number;
  tinyasr_session_finish_task(s: number): number;
  tinyasr_session_stream_id(s: number): number;
  tinyasr_file_next_task(f: number): number;
  tinyasr_task_poll(t: number): number;
  tinyasr_task_request(t: number): number;
  tinyasr_task_response(t: number, frames: number, dim: number): number;
  tinyasr_task_result(t: number): number;
  tinyasr_task_free(t: number): void;
}

export const FULL = 0, WINDOW = 1, CHUNK = 2;

export type Encode = (kind: number, stream: number, feats: Float32Array<ArrayBuffer>, frames: number, lang: number) => Promise<{ data: Float32Array; frames: number }>;

/** The task's result (JSON), or null without one. `task` is freed whatever happens. */
export async function runTask(m: Mod<CoreExports>, task: number, dim: number, encode: Encode): Promise<string | null> {
  const { x } = m;
  try {
    for (;;) {
      const st = x.tinyasr_task_poll(task);
      if (st === 0) return null;
      if (st === 1) return m.str(x.tinyasr_task_result(task));
      const [kind, id, t, lang, at] = new Uint32Array(m.u8.buffer, x.tinyasr_task_request(task) >>> 0, 5) as unknown as [number, number, number, number, number];
      const feats = new Float32Array(m.u8.buffer, at, t * 80).slice();
      const r = await encode(kind, id, feats, t, lang);
      const p = x.tinyasr_task_response(task, r.frames, dim) >>> 0;
      new Float32Array(m.u8.buffer, p, r.data.length).set(r.data);
    }
  } finally {
    x.tinyasr_task_free(task);
  }
}
