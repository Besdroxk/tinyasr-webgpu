/** Sessions and recordings of a loaded core, the same for every backend: only the way a task runs differs. */
import type { Mod } from '../core/module.js';
import type { CoreExports } from '../core/tasks.js';
import type { Backend } from './backend.js';

/** `run`: a task to its result. `freed`: told the encoder stream's id of a closed session. */
export function recognizers(m: Mod<CoreExports>, models: number, run: (task: number) => Promise<string | null>, freed?: (stream: number) => void): Pick<Backend, 'session' | 'file'> {
  const { x } = m;
  return {
    session(o) {
      const s = m.recognizer(o.language, (l, e, n) => x.tinyasr_session_new(models, l, o.adaptive ? x.tinyasr_clock() : 0, o.beam, +o.lowPower, e, n));
      m.bias(s, x.tinyasr_session_set_hints, o.context);
      const stream = x.tinyasr_session_stream_id(s);
      return {
        push: async (pcm) => (await run(m.with([pcm], (p) => x.tinyasr_session_push_task(s, p!, pcm.length)))) ?? '[]',
        finish: async () => (await run(x.tinyasr_session_finish_task(s))) ?? '[]',
        free() { x.tinyasr_session_free(s); freed?.(stream); },
      };
    },
    file(o) {
      const f = m.recognizer(o.language, (l, e, n) => x.tinyasr_file_new(models, l, o.beam, e, n));
      m.bias(f, x.tinyasr_file_set_hints, o.context);
      return {
        push: (pcm) => m.with([pcm], (p) => x.tinyasr_file_push(f, p!, pcm.length)),
        finish: () => x.tinyasr_file_finish(f),
        next: () => run(x.tinyasr_file_next_task(f)),
        position: () => x.tinyasr_file_position(f),
        free: () => x.tinyasr_file_free(f),
      };
    },
  };
}
