import { TinyAsrError, message } from './errors.js';

export interface MicrophoneOptions {
  /** Default: mono without the browser's echo cancellation, noise suppression and gain control (the models were trained on raw audio). */
  constraints?: MediaTrackConstraints;
  /** Use this stream instead of asking for the microphone (it is not stopped at the end). */
  stream?: MediaStream;
}

// 3-tap average, then linear interpolation to 16 kHz, in pieces of 40 ms. The device's own rate: a 16 kHz AudioContext
// gives silence with some inputs. (As the original web demo does it.)
const WORKLET = `registerProcessor('tinyasr-mic', class extends AudioWorkletProcessor {
  constructor() { super(); this.r = sampleRate / 16000; this.t = 0; this.p = 0; this.q = 0; this.o = []; }
  process(inputs) {
    const ch = inputs[0]; if (!ch.length) return true;
    const n = ch[0].length, x = new Float32Array(n), r = this.r;
    const c = ch.length === 1 ? ch[0] : ch[0].map((v, i) => { let s = v; for (let k = 1; k < ch.length; k++) s += ch[k][i]; return s / ch.length; });
    for (let j = 0; j < n; j++) { const a = j ? c[j - 1] : this.p, b = c[j], d = j + 1 < n ? c[j + 1] : b; x[j] = r >= 2 ? (a + b + d) / 3 : b; }
    let t = this.t;
    while (t < n - 1) { const k = Math.floor(t), f = t - k, a = k < 0 ? this.q : x[k]; this.o.push(a + (x[k + 1] - a) * f); t += r; }
    this.t = t - n; this.p = c[n - 1]; this.q = x[n - 1];
    if (this.o.length >= 640) { const o = Float32Array.from(this.o); this.o = []; this.port.postMessage(o, [o.buffer]); }
    return true;
  }
});`;

/** Microphone audio as 16 kHz mono pieces of ~40 ms. */
export class Microphone {
  private constructor(private ctx: AudioContext, private node: AudioWorkletNode, readonly stream: MediaStream, private own: boolean) {}

  static async open(onAudio: (pcm: Float32Array<ArrayBuffer>) => void, o: MicrophoneOptions = {}): Promise<Microphone> {
    let { stream } = o;
    if (!stream) {
      if (!navigator.mediaDevices?.getUserMedia) throw new TinyAsrError('MICROPHONE', 'no microphone access: it needs a secure context (https or localhost)');
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: o.constraints ?? { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
      } catch (e) {
        throw new TinyAsrError('MICROPHONE', `the microphone could not be opened: ${message(e)}`, { cause: e });
      }
    }
    const own = !o.stream, ctx = new AudioContext(), url = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }));
    try {
      await ctx.audioWorklet.addModule(url);
      const node = new AudioWorkletNode(ctx, 'tinyasr-mic', { numberOfOutputs: 0 });
      node.port.onmessage = (e: MessageEvent<Float32Array<ArrayBuffer>>) => onAudio(e.data);
      ctx.createMediaStreamSource(stream).connect(node);
      if (ctx.state === 'suspended') await ctx.resume();
      return new Microphone(ctx, node, stream, own);
    } catch (e) {
      if (own) stream.getTracks().forEach((t) => t.stop());
      void ctx.close();
      throw new TinyAsrError('MICROPHONE', `audio capture failed: ${message(e)}`, { cause: e });
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async close(): Promise<void> {
    this.node.port.onmessage = null;
    if (this.own) this.stream.getTracks().forEach((t) => t.stop());
    if (this.ctx.state !== 'closed') await this.ctx.close();
  }
}
