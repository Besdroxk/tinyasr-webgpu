/** Audio in: 16 kHz mono f32 from what applications have. */
import { TinyAsrError, message } from './errors.js';

/** Sample rate of all PCM the recognizer takes. */
export const SAMPLE_RATE = 16_000;

/** Mono PCM: samples at 16 kHz, or with their rate; an `AudioBuffer` (its channels are averaged). */
export type AudioInput = Float32Array | Int16Array | AudioBuffer | { data: Float32Array | Int16Array; sampleRate: number };

/** Band-limited resampling (windowed sinc, 16 zero crossings), `from` Hz to 16 kHz. */
export function resample(x: Float32Array, from: number): Float32Array<ArrayBuffer> {
  if (!(from > 0)) throw new TinyAsrError('INVALID_ARGUMENT', `bad sample rate ${from}`);
  if (from === SAMPLE_RATE) return new Float32Array(x);
  const step = from / SAMPLE_RATE, cut = Math.min(1, 1 / step) * 0.97, half = 16 / cut, out = new Float32Array(Math.floor(x.length / step));
  const N = 512, table = new Float64Array(Math.ceil(half) * N + 2); // the kernel at 1/512 sample steps
  for (let i = 0; i < table.length; i++) {
    const t = i / N, a = Math.PI * cut * t;
    table[i] = t >= half ? 0 : cut * (a ? Math.sin(a) / a : 1) * (0.5 + 0.5 * Math.cos((Math.PI * t) / half));
  }
  for (let i = 0; i < out.length; i++) {
    const c = i * step, lo = Math.max(0, Math.ceil(c - half)), hi = Math.min(x.length - 1, Math.floor(c + half));
    let s = 0;
    for (let j = lo; j <= hi; j++) s += x[j]! * table[Math.round(Math.abs(c - j) * N)]!;
    out[i] = s;
  }
  return out;
}

export function toPcm(a: AudioInput): Float32Array<ArrayBuffer> {
  if (a instanceof Float32Array) {
    const x = new Float32Array(a);
    for (let i = 0; i < x.length; i++) if (!Number.isFinite(x[i])) x[i] = 0; // one NaN would spoil all that follows it
    return x;
  }
  if (a instanceof Int16Array) return Float32Array.from(a, (v) => v / 32768);
  if (typeof a === 'object' && a !== null) {
    if ('numberOfChannels' in a) {
      const m = new Float32Array(a.length), n = a.numberOfChannels;
      for (let c = 0; c < n; c++) { const d = a.getChannelData(c); for (let i = 0; i < m.length; i++) m[i]! += d[i]! / n; }
      return resample(toPcm(m), a.sampleRate);
    }
    if (a.data instanceof Float32Array || a.data instanceof Int16Array) return resample(toPcm(a.data), a.sampleRate);
  }
  throw new TinyAsrError('INVALID_ARGUMENT', 'audio must be a Float32Array or Int16Array (16 kHz mono), { data, sampleRate }, or an AudioBuffer');
}

/** Decodes an audio or video file with the browser's decoders to 16 kHz mono. */
export async function decodeAudio(file: Blob | ArrayBuffer): Promise<Float32Array<ArrayBuffer>> {
  const bytes = file instanceof Blob ? await file.arrayBuffer() : file.slice(0);
  try {
    // decodeAudioData resamples to its context's rate
    const b = await new OfflineAudioContext(1, 1, SAMPLE_RATE).decodeAudioData(bytes);
    return toPcm(b);
  } catch (e) {
    throw new TinyAsrError('INVALID_ARGUMENT', `the audio could not be decoded: ${message(e)}`, { cause: e });
  }
}
