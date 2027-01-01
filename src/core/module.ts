import { TinyAsrError, message } from '../errors.js';
import type { ContextBias } from '../types.js';

/** Typed access to the tinyasr WebAssembly modules: memory, strings, errors. */
export interface TinyAsrExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  tinyasr_alloc(n: number): number;
  tinyasr_dealloc(p: number, n: number): void;
  tinyasr_clock(): number;
  tinyasr_version(): number;
  tinyasr_load(asr: number, asrLen: number, vad: number, vadLen: number, err: number, errLen: number): number;
  tinyasr_set_para(m: number, para: number, len: number, err: number, errLen: number): number;
  tinyasr_free(m: number): void;
  tinyasr_lang_count(m: number): number;
  tinyasr_lang(m: number, i: number): number;
  tinyasr_chunk_ms(m: number): number;
  tinyasr_session_new(m: number, lang: number, clock: number, beam: number, lowCpu: number, err: number, errLen: number): number;
  tinyasr_session_set_hints(s: number, title: number, description: number, caption: number, phrases: number, score: number): void;
  tinyasr_session_lang(s: number): number;
  tinyasr_session_free(s: number): void;
  tinyasr_file_new(m: number, lang: number, beam: number, err: number, errLen: number): number;
  tinyasr_file_set_hints(f: number, title: number, description: number, caption: number, phrases: number, score: number): void;
  tinyasr_file_push(f: number, pcm: number, n: number): void;
  tinyasr_file_finish(f: number): void;
  tinyasr_file_lang(f: number): number;
  tinyasr_file_position(f: number): number;
  tinyasr_file_free(f: number): void;
  tinylid_load(p: number, n: number): number;
  tinylid_set_vad(h: number, p: number, n: number): number;
  tinylid_detect(h: number, pcm: number, n: number, candidates: number, out: number, outLen: number, p: number): number;
  tinylid_num_languages(h: number): number;
  tinylid_language(h: number, i: number): number;
  tinylid_free(h: number): void;
}

export class Mod<E extends TinyAsrExports = TinyAsrExports> {
  private td = new TextDecoder();
  private te = new TextEncoder();
  constructor(readonly x: E, private memory: WebAssembly.Memory = x.memory) {}

  /** The memory now (it moves when it grows: never keep the view). */
  get u8(): Uint8Array<ArrayBuffer> { return new Uint8Array(this.memory.buffer as ArrayBuffer); }
  get bytes(): number { return this.memory.buffer.byteLength; }

  alloc(n: number): number {
    const p = this.x.tinyasr_alloc(n) >>> 0;
    if (!p) throw new RangeError(`out of WebAssembly memory (${n} bytes)`);
    return p;
  }

  /** The NUL-terminated string at p. */
  str(p: number): string {
    p >>>= 0;
    if (!p) return '';
    const m = this.u8, e = m.indexOf(0, p);
    return this.td.decode(m.slice(p, e)); // a copy: TextDecoder refuses shared memory
  }

  /** Runs `f` with copies of `parts` in the module's memory (strings NUL-terminated), freed afterwards. */
  with<T>(parts: (Uint8Array | Float32Array | string | number)[], f: (...p: number[]) => T): T {
    const held: [number, number][] = [];
    try {
      const ps = parts.map((v) => {
        const b = typeof v === 'number' ? new Uint8Array(v) : typeof v === 'string' ? this.te.encode(v + '\0') : new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
        const p = this.alloc(b.length);
        held.push([p, b.length]);
        this.u8.set(b, p);
        return p;
      });
      return f(...ps);
    } finally {
      for (const [p, n] of held) this.x.tinyasr_dealloc(p, n);
    }
  }

  /** Calls f(err, errLen); a zero result is an Error with the library's reason. */
  check(what: string, f: (err: number, n: number) => number): number {
    return this.with([512], (err) => {
      const r = f(err, 512) >>> 0;
      if (!r) throw new Error(this.str(err) || what);
      return r;
    });
  }

  loadModels(asr: Uint8Array, vad: Uint8Array, para?: Uint8Array): number {
    const { x } = this;
    const m = this.with([asr, vad], (a, v) => this.check('could not load the model', (e, n) => x.tinyasr_load(a!, asr.length, v!, vad.length, e, n)));
    if (para) {
      try {
        this.with([para], (p) => this.check('could not load the paragraph model', (e, n) => x.tinyasr_set_para(m, p!, para.length, e, n)));
      } catch (e) {
        x.tinyasr_free(m);
        throw e;
      }
    }
    return m;
  }

  /** A new session or file: `make` gets the language, err, errLen. */
  recognizer(language: string, make: (lang: number, err: number, n: number) => number): number {
    try {
      return this.with([language], (l) => this.check('could not start recognition', (e, n) => make(l!, e, n)));
    } catch (e) {
      throw new TinyAsrError('LANGUAGE', message(e));
    }
  }

  /** Context biasing through `set` (tinyasr_session_set_hints or tinyasr_file_set_hints). */
  bias(target: number, set: TinyAsrExports['tinyasr_session_set_hints'], c?: ContextBias): void {
    if (c) this.with([c.title ?? '', c.description ?? '', c.caption ?? '', (c.phrases ?? []).map((p) => p.replace(/\s+/g, ' ')).join('\n')], (t, d, p, n) => set(target, t!, d!, p!, n!, c.score ?? 0));
  }

  private lid = 0;
  detect(file: Uint8Array, vad: Uint8Array, pcm: Float32Array, candidates: string[]): { language: string; probability: number } | null {
    const { x } = this;
    if (!this.lid) {
      const h = this.with([file, vad], (f, v) => { const h = x.tinylid_load(f!, file.length); if (h) x.tinylid_set_vad(h, v!, vad.length); return h; });
      if (!h) throw new TinyAsrError('MODEL_FORMAT', 'the language identification model could not be loaded');
      this.lid = h;
      this.parallelLid?.(h);
    }
    return this.with([pcm, candidates.join(','), 32, 4], (a, c, out, p) => {
      const r = x.tinylid_detect(this.lid, a!, pcm.length, c!, out!, 32, p!);
      return r === 1 ? { language: this.str(out!), probability: new DataView(this.memory.buffer).getFloat32(p!, true) } : null;
    });
  }
  /** Gives the language model the threads of a threaded build. */
  parallelLid?: (h: number) => void;

  languages(m: number): string[] {
    return Array.from({ length: this.x.tinyasr_lang_count(m) }, (_, i) => this.str(this.x.tinyasr_lang(m, i)));
  }
}
