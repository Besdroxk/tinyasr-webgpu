import { toPcm, type AudioInput } from './audio.js';
import type { Host } from './engine/host.js';
import { TinyAsrError } from './errors.js';
import { Microphone, type MicrophoneOptions } from './microphone.js';
import { wordsToText } from './text.js';
import type { TranscriptEvent, Word } from './types.js';

export interface SessionEventMap {
  /** Anything changed: read `text` / `interimText` (or the words). */
  update: StreamingSession;
  /** The recognizer's own events, see `TranscriptEvent`. */
  event: TranscriptEvent;
  /** `language: 'auto'` has settled. */
  language: { language: string; probability: number };
  /** Recognition failed; the session is over. */
  error: Error;
}

/** Live recognition: audio in as it comes, committed and interim words out. Made by `TinyAsr.stream`. */
export class StreamingSession {
  private listeners = new Map<string, Set<(v: never) => void>>();
  private id?: number;
  private last: Promise<unknown> = Promise.resolve();
  private state: 'open' | 'finishing' | 'closed' = 'open';
  private failure?: unknown;
  private mic?: Microphone;
  private held: Float32Array[] = [];
  private _committed: Word[] = [];
  private _open: Word[] = [];
  private _tail: Word[] = [];
  private _language?: string;
  private queued = 0;

  /** @internal */
  constructor(
    private host: Host,
    private open: (language: string) => Promise<number>,
    language: string | undefined,
    private detect: { after: number; run(pcm: Float32Array<ArrayBuffer>, last: boolean): Promise<{ language: string; probability: number } | null> },
    private onClose: () => void,
  ) {
    this._language = language;
  }

  /** Final words. */
  get committed(): readonly Word[] { return this._committed; }
  /** Words that may still change. */
  get interim(): readonly Word[] { return [...this._open, ...this._tail]; }
  get text(): string { return wordsToText(this._committed); }
  get interimText(): string { return wordsToText(this.interim); }
  /** Undefined until `language: 'auto'` has settled. */
  get language(): string | undefined { return this._language; }
  /** Seconds of audio given but not recognized yet: grows if the device can't keep up. */
  get backlog(): number { return this.queued / 16_000; }

  /** Calls `f` on every `name`; returns the function that stops it. */
  on<K extends keyof SessionEventMap>(name: K, f: (v: SessionEventMap[K]) => void): () => void {
    let s = this.listeners.get(name);
    if (!s) this.listeners.set(name, (s = new Set()));
    s.add(f as (v: never) => void);
    return () => s.delete(f as (v: never) => void);
  }

  /** Feeds audio (any length). Resolves once it has been recognized; there is no need to wait before the next push. */
  push(audio: AudioInput): Promise<void> {
    if (this.state !== 'open') return Promise.reject(this.failure ?? new TinyAsrError('DISPOSED', 'the session has ended'));
    const pcm = toPcm(audio), n = pcm.length; // (empty once handed to the worker)
    this.queued += n;
    return this.enqueue(async () => {
      try {
        await this.feed(pcm);
      } finally {
        this.queued -= n;
      }
    });
  }

  /** Feeds the microphone until `finish` or `abort`. */
  async startMicrophone(o?: MicrophoneOptions): Promise<Microphone> {
    if (this.state !== 'open') throw new TinyAsrError('DISPOSED', 'the session has ended');
    if (this.mic) throw new TinyAsrError('MICROPHONE', 'this session already has a microphone');
    // failures reach the `error` event
    const mic = await Microphone.open((pcm) => { if (this.state === 'open') this.push(pcm).catch(() => {}); }, o);
    if (this.state !== 'open') { // ended while the user was asked
      await mic.close();
      throw new DOMException('the session has ended', 'AbortError');
    }
    return (this.mic = mic);
  }

  /** End of audio: recognizes the rest and closes the session. The final words are the result (and `committed`). */
  async finish(): Promise<{ text: string; words: Word[]; language: string | undefined }> {
    if (this.state !== 'open') throw this.failure ?? new TinyAsrError('DISPOSED', 'the session has ended');
    this.state = 'finishing';
    await this.mic?.close();
    await this.enqueue(async () => {
      if (this.id === undefined) await this.settle(true);
      if (this.id !== undefined) this.apply(await this.host.call('finish', { id: this.id }));
      this._open = this._tail = [];
      this.emit('update', this);
    });
    await this.close();
    return { text: this.text, words: this._committed, language: this._language };
  }

  /** Drops the session without recognizing what is left. */
  async abort(): Promise<void> {
    if (this.state === 'closed') return;
    this.failure ??= new DOMException('the session was aborted', 'AbortError');
    this.state = 'closed';
    await this.mic?.close();
    await this.close();
  }

  private enqueue(f: () => Promise<void>): Promise<void> {
    const r = this.last.then(async () => {
      if (this.failure) throw this.failure;
      try {
        await f();
      } catch (e) {
        if (!this.failure) {
          this.failure = e;
          this.state = 'closed';
          void this.mic?.close();
          void this.close().catch(() => {});
          this.emit('error', e as Error);
        }
        throw this.failure;
      }
    });
    this.last = r.catch(() => {});
    return r;
  }

  private async feed(pcm: Float32Array<ArrayBuffer>): Promise<void> {
    if (this.id === undefined) {
      if (this._language !== undefined) this.id = await this.open(this._language);
      else {
        this.held.push(pcm);
        await this.settle(false);
        return;
      }
      if (this.failure) throw this.failure;
    }
    this.apply(await this.host.call('push', { id: this.id, pcm }, { transfer: [pcm.buffer] }));
  }

  /** `language: 'auto'`: enough audio with speech in it? Then the session starts, with all of it. */
  private async settle(last: boolean): Promise<void> {
    if (this._language === undefined) {
      const n = this.held.reduce((a, x) => a + x.length, 0);
      if (!last && n < this.detect.after * 16_000) return;
      const all = new Float32Array(n);
      let o = 0;
      for (const x of this.held) { all.set(x, o); o += x.length; }
      this.held = [all];
      const r = n ? await this.detect.run(all.slice(), last) : null;
      if (!r) { // no speech yet: listen on, asking again after as much audio
        if (last) this.held = [];
        this.detect.after += 1;
        return;
      }
      this._language = r.language;
      this.emit('language', r);
    }
    const held = this.held;
    this.held = [];
    if (last && !held.length) return;
    this.id = await this.open(this._language);
    if (this.failure) throw this.failure;
    for (const pcm of held) this.apply(await this.host.call('push', { id: this.id, pcm }));
  }

  private apply(json: string): void {
    const events = JSON.parse(json) as TranscriptEvent[];
    if (this.state === 'closed') return;
    for (const e of events) {
      if (e.type === 'commit') { this._committed = this._committed.concat(e.words); this._open = []; } else if (e.type === 'replace') this._committed = e.words;
      else if (e.type === 'partial') { this._open = e.open; this._tail = e.tail; }
      this.emit('event', e);
    }
    if (events.length) this.emit('update', this);
  }

  private emit<K extends keyof SessionEventMap>(name: K, v: SessionEventMap[K]): void {
    for (const f of this.listeners.get(name) ?? []) {
      // a listener's mistake is its own: it must not end the recognition
      try { (f as (v: SessionEventMap[K]) => void)(v); } catch (e) { setTimeout(() => { throw e; }); }
    }
  }

  private async close(): Promise<void> {
    this.state = 'closed';
    this.onClose();
    const id = this.id;
    this.id = undefined;
    if (id !== undefined) await this.host.call('close', { id }).catch(() => {});
  }
}
