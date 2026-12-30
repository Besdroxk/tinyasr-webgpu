/**
 * TinyASR's encoders on WebGPU: Zipformer2 and Zapformer, full context and streaming, reading the int4 / int8 weights
 * as they are in the model file. Mirrors native/tinyasr/src/{model,zapformer}.rs step by step.
 */
import * as K from './kernels.js';
import { Gpu, Plan, Pool, type Dispatch } from './runtime.js';
import { toF32, type Tensor, type Tzf } from './tzf.js';

const BINS = 80, FW = 19, C3 = 128;
/** Time rows of the front end's ConvNeXt computed at a time: its hidden layer is wide (7 MB per block). */
const BLOCK = 256;

interface Lin { w: GPUBuffer; s?: GPUBuffer; b?: GPUBuffer; bits: 4 | 8 | 32; scale16: boolean; n: number; k: number; words: number; stride: number; groups: number }

/** Dimensions of one run: feature frames, rows at 50 Hz, language, cached context rows, chunk mask. */
interface Dims {
  feats: number;
  /** Rows out of the convolutions; rows of the encoder (50 Hz). */
  conv: number;
  t: number;
  lang: number;
  /** Zipformer2 streaming: rows of left context that hold no audio yet. */
  empty: number;
  /** Zapformer streaming: rows per chunk and of left context (0: full context). */
  chunk: number;
  left: number;
}

const up = (a: number, b: number) => Math.ceil(a / b);
const each = (rows: number, d4: number): Dispatch['wg'] => [up(d4, 16), up(rows, 4)];

/** Weights shared by every plan of a model. */
class Weights {
  buffers: GPUBuffer[] = [];
  private lins = new Map<string, Lin>();
  private small = new Map<string, GPUBuffer>();
  constructor(readonly gpu: Gpu, readonly m: Tzf) {}

  tensor(name: string): Tensor {
    const t = this.m.tensors.get(name);
    if (!t) throw new Error(`model file: tensor ${name} is missing`);
    return t;
  }
  has(name: string): boolean { return this.m.tensors.has(name); }
  c(name: string): number {
    const v = this.m.cfg.get(name);
    if (v === undefined) throw new Error(`model file: setting ${name} is missing`);
    return v;
  }
  f32(name: string): Float32Array<ArrayBuffer> { return toF32(this.tensor(name)); }
  scalar(name: string): number { return this.f32(name)[0]!; }
  up(d: ArrayBufferView<ArrayBuffer>): GPUBuffer { const b = this.gpu.upload(d); this.buffers.push(b); return b; }

  /** A buffer uploaded once, however many plans use it. */
  once(key: string, make: () => ArrayBufferView<ArrayBuffer>): GPUBuffer {
    let b = this.small.get(key);
    if (!b) this.small.set(key, (b = this.up(make())));
    return b;
  }
  lin(key: string, make: () => Lin): Lin {
    let l = this.lins.get(key);
    if (!l) this.lins.set(key, (l = make()));
    return l;
  }

  /** `name`.weight (n x k) and `name`.bias. */
  linear(name: string, bias = true): Lin {
    return this.lin(name, () => this.from(this.tensor(name + '.weight'), bias ? this.f32(name + '.bias') : undefined));
  }

  from(t: Tensor, bias?: Float32Array<ArrayBuffer>): Lin {
    const n = t.dims[0]!, k = t.dims.slice(1).reduce((a, d) => a * d, 1);
    const b = bias && this.up(bias);
    const per = 32 / t.bits; // codes per word
    if (t.bits === 32 || t.row !== k || k % per || t.group % per) return this.dense(toF32(t), n, k, b);
    return {
      w: this.up(t.data as Uint8Array<ArrayBuffer>), s: this.up(t.scales as Uint8Array<ArrayBuffer>), b, bits: t.bits, scale16: t.scale16,
      n, k, words: t.group / per, stride: k / per, groups: k / t.group,
    };
  }

  dense(v: Float32Array<ArrayBuffer>, n: number, k: number, b?: GPUBuffer): Lin {
    return { w: this.up(v), b, bits: 32, scale16: false, n, k, words: k / 4, stride: k / 4, groups: 1 };
  }

  destroy(): void { this.buffers.forEach((b) => this.gpu.free(b)); this.buffers = []; }
}

/** cols x rows of a rows x cols matrix. */
function transpose(x: Float32Array, rows: number, cols: number): Float32Array<ArrayBuffer> {
  const y = new Float32Array(x.length);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) y[c * rows + r] = x[r * cols + c]!;
  return y;
}
function concat(...xs: Float32Array[]): Float32Array<ArrayBuffer> {
  const y = new Float32Array(xs.reduce((a, x) => a + x.length, 0));
  let o = 0;
  for (const x of xs) { y.set(x, o); o += x.length; }
  return y;
}
function softmax(b: Float32Array): Float32Array<ArrayBuffer> {
  const m = Math.max(...b), e = Float32Array.from(b, (v) => Math.exp(v - m)), s = e.reduce((a, v) => a + v, 0);
  return e.map((v) => v / s);
}

/** Adds steps to a plan. */
class Builder {
  constructor(readonly w: Weights, readonly plan: Plan<Dims>, readonly pool: Pool, readonly cap: number) {}

  linear(label: string, l: Lin, x: GPUBuffer, y: GPUBuffer, rows: (d: Dims) => number, o: { act?: string; add?: boolean; mul?: number; from?: number; to?: (d: Dims) => number } = {}): void {
    const bufs = [l.w, x, y];
    if (l.s) bufs.push(l.s);
    if (l.b) bufs.push(l.b);
    this.plan.add(label, K.linear(l.bits, l.scale16, o.act ?? '', !!o.add, !!l.b), bufs, (d) => {
      const r = rows(d);
      return { a: [r, l.k / 4, l.n, l.words], b: [l.groups, l.stride, o.from ?? 0, o.to?.(d) ?? 0], f: [o.mul ?? 1], wg: [up(l.n, 64), up(r, 4)] };
    });
  }

  /** Convolutions, ConvNeXt, projection. Returns d.t rows x d0 (Zapformer: before padding). */
  frontEnd(feats: GPUBuffer, d0: number, zap: boolean, stream?: { prev: GPUBuffer; next: GPUBuffer }): GPUBuffer {
    const { w, plan, pool, cap } = this, p = 'encoder_embed.';
    const names = zap ? ['conv.0', 'conv.3', 'conv.5'] : ['conv.0', 'conv.4', 'conv.7'];
    // the second convolution has 2 rows more than the last, which has 3 more than a stream's chunk. (Writes past a
    // buffer's end are dropped without an error in WebGPU: too small a size here shows only as a worse encoding.)
    const convCap = cap + 5;
    const shape = [{ st: 1, sf: 1, pf: 1, f: 80, fo: 80 }, { st: 2, sf: 2, pf: 0, f: 80, fo: 39 }, { st: 1, sf: 2, pf: 0, f: 39, fo: FW }];
    let x = feats, cin = 1;
    names.forEach((name, i) => {
      const t = w.tensor(p + name + '.weight'), n = t.dims[0]!, g = shape[i]!, ci = cin;
      const tw = w.once(p + name, () => { // [out][in][tap] -> [out][tap][in]
        const v = toF32(t), q = new Float32Array(v.length);
        for (let o = 0; o < n; o++) for (let c = 0; c < ci; c++) for (let k = 0; k < 9; k++) q[(o * 9 + k) * ci + c] = v[(o * ci + c) * 9 + k]!;
        return q;
      });
      const y = pool.take((i ? convCap : 2 * convCap + 8) * g.fo * n * 4);
      plan.add('front.conv', K.conv3(zap ? 'swash' : 'swooshr', ci >= 4), [tw, x, y, w.once(p + name + '.bias', () => w.f32(p + name + '.bias'))], (d) => {
        const to = i === 0 ? d.feats - 2 : i === 1 ? d.conv + 2 : d.conv;
        return { a: [to, g.fo, n, g.f], b: [ci, g.st, g.sf, g.pf], wg: [up(n, 8), up(g.fo, 8), to] };
      });
      if (i) pool.give(x);
      x = y; cin = n;
    });
    // the image, with 3 rows of context on each side: rows outside it are zeros (full), or a stream's last rows
    const R4 = (FW * C3) / 4;
    let img = x, pad = 3;
    if (stream) {
      // cache rows prev[t .. t + 3], then the new rows
      plan.add('front.cache', K.cat, [stream.prev, x, stream.next], (d) => ({ a: [d.conv + 3, R4, d.t, 3], wg: each(d.conv + 3, R4) }));
      const y = pool.take(cap * FW * C3 * 4);
      plan.add('front.cache', K.copy, [stream.next, y], (d) => ({ a: [d.t, R4, R4, R4], b: [3], wg: each(d.t, R4) }));
      pool.give(x);
      img = stream.next; x = y; pad = 0;
    }
    const dwb = w.once(p + 'dw', () => concat(transpose(w.f32(p + 'convnext.depthwise_conv.weight'), C3, 49), w.f32(p + 'convnext.depthwise_conv.bias')));
    const pw1 = w.linear(p + 'convnext.pointwise_conv1'), pw2 = w.linear(p + 'convnext.pointwise_conv2');
    const act = zap ? 'swash' : 'swooshl';
    const blk = Math.min(BLOCK, cap);
    const h0 = pool.take(blk * FW * C3 * 4), h1 = pool.take(blk * FW * pw1.n * 4);
    // the residual is added in place, so blocks after the first must not read rows already changed: into a new image
    let out = x;
    if (!stream) {
      out = pool.take(convCap * FW * C3 * 4);
      plan.add('front.copy', K.copy, [x, out], (d) => ({ a: [d.conv, R4, R4, R4], wg: each(d.conv, R4) }));
    }
    for (let b = 0; b * blk < cap; b++) {
      const rows = (d: Dims) => Math.max(0, Math.min(blk, (stream ? d.t : d.conv) - b * blk));
      plan.add('front.dw7', K.dw7, [dwb, img, h0], (d) => ({ a: [rows(d), b * blk, stream ? d.conv + 3 : d.conv, 64 - pad], wg: [1, FW, rows(d)] }));
      this.linear('front.pw', pw1, h0, h1, (d) => rows(d) * FW, { act });
      this.linear('front.pw', pw2, h1, out, (d) => rows(d) * FW, { add: true, to: () => b * blk * FW });
    }
    pool.give(h0, h1);
    if (!stream) pool.give(x);
    // the projection's columns are (channel, frequency) in the file, (frequency, channel) here
    const ol = w.lin(p + 'out', () => {
      const ot = w.tensor(p + 'out.weight'), k = FW * C3, bias = w.f32(p + 'out.bias'), from = (c: number) => (c % C3) * FW + Math.floor(c / C3);
      const int = ot.bits === 8 && ot.row === k && ot.group === k, v = int ? ot.data : toF32(ot), q = int ? new Uint8Array(v.length) : new Float32Array(v.length);
      for (let r = 0; r < d0; r++) for (let c = 0; c < k; c++) q[r * k + c] = v[r * k + from(c)]!;
      return q instanceof Uint8Array ? w.from({ ...ot, data: q }, bias) : w.dense(q, d0, k, w.up(bias));
    });
    const e = pool.take((cap + 8) * d0 * 4);
    this.linear('front.out', ol, out, e, (d) => (stream ? d.t : d.conv));
    pool.give(out);
    return e;
  }

  copy(label: string, x: GPUBuffer, rows: (d: Dims) => number, dim: number): GPUBuffer {
    const y = this.pool.take(this.cap * dim * 4);
    this.plan.add(label, K.copy, [x, y], (d) => ({ a: [rows(d), dim / 4, dim / 4, dim / 4], wg: each(rows(d), dim / 4) }));
    return y;
  }
}

/** A stream's caches: every one is a pair of buffers (cached rows + chunk), written in turns. */
class Caches {
  private pairs: [GPUBuffer, GPUBuffer][] = [];
  private at = 0;
  constructor(private gpu: Gpu) {}
  /** Buffers (previous, next) of the next cache in plan order, for turn `turn`. */
  pair(turn: number, bytes: number): [GPUBuffer, GPUBuffer] {
    this.pairs[this.at] ??= [this.gpu.buffer(bytes), this.gpu.buffer(bytes)];
    const [a, b] = this.pairs[this.at++]!;
    return turn ? [b, a] : [a, b];
  }
  rewind(): void { this.at = 0; }
  clear(enc: GPUCommandEncoder): void { this.pairs.flat().forEach((b) => enc.clearBuffer(b)); }
  destroy(): void { this.pairs.flat().forEach((b) => this.gpu.free(b)); this.pairs = []; }
}

interface Arch {
  pos: Positions;
  d0: number;
  encDim: number;
  build(b: Builder, feats: GPUBuffer, stream?: { caches: Caches; turn: number }): GPUBuffer;
  frames(t: number): number;
  /** Encoder rows are padded to a multiple of this. */
  pad: number;
  /** Relative-position tables for lags up to `cap` rows. */
  positions(cap: number): Promise<void>;
}

// ------------------------------------------------------------------------------------------------ Zipformer2

/** Compact relative positional encodings of lags -(n - 1) ..= n - 1 (model.rs `rel_pe`). */
function zipPe(n: number, dim: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array((2 * n - 1) * dim), cl = Math.sqrt(dim), ls = dim / (2 * Math.PI);
  for (let r = 0; r < 2 * n - 1; r++) {
    const v = r - (n - 1), a = Math.atan((cl * Math.sign(v) * (Math.log(Math.abs(v) + cl) - Math.log(cl))) / ls);
    for (let f = 0; f < dim / 2; f++) { out[r * dim + 2 * f] = Math.cos(a * (f + 1)); out[r * dim + 2 * f + 1] = Math.sin(a * (f + 1)); }
    out[r * dim + dim - 1] = 1;
  }
  return out;
}

/** Zapformer's angular-frequency basis for lags -(n - 1) ..= n - 1 (zapformer.rs `angular_freq_basis`). */
function zapBasis(n: number): Float32Array<ArrayBuffer> {
  const F = 64, low = 0.001, lo = Math.log(low), hi = Math.log(1 + low), fr = new Float64Array(F);
  for (let k = 1; k < F; k++) fr[k] = Math.PI * (Math.exp(lo + ((hi - lo) * k) / (F - 1)) - low);
  const out = new Float32Array((2 * n - 1) * 2 * F), z = n - 1;
  for (let k = 0; k < F; k++) out[z * 2 * F + k] = 1;
  for (let k = 0; k < F; k++) {
    const wl = k ? fr[k]! - fr[k - 1]! : fr[1]! - fr[0]!, wr = k + 1 < F ? fr[k + 1]! - fr[k]! : fr[F - 1]! - fr[F - 2]!;
    const inv = 1 / (0.5 * (wl + wr)), c = fr[k]!;
    for (let d = 1; d < n; d++) {
      const t2 = d * d, a = c * d, ar = (c - wr) * d, al = (c + wl) * d;
      const re = ((Math.cos(a) - Math.cos(ar)) / (wr * t2) + (Math.cos(a) - Math.cos(al)) / (wl * t2)) * inv;
      const im = ((Math.sin(a) - Math.sin(ar)) / (wr * t2) + (Math.sin(a) - Math.sin(al)) / (wl * t2)) * inv;
      const p = (z + d) * 2 * F, q = (z - d) * 2 * F;
      out[p + k] = re; out[p + F + k] = im; out[q + k] = re; out[q + F + k] = -im;
    }
  }
  return out;
}

/** Projected relative positions per layer (lag rows x heads * pos dim): the same for every run, so computed once. */
class Positions {
  private tables = new Map<string, GPUBuffer>();
  cap = 0;
  /** Changes when the tables are made anew: plans that use them are rebuilt. */
  generation = 0;
  constructor(private w: Weights, private layers: { name: string; ds: number; weight: () => Lin }[], private make: (n: number) => Float32Array<ArrayBuffer>) {}
  table(name: string): GPUBuffer { return this.tables.get(name)!; }
  /** Rows at the layer's rate -> the row of lag 0. */
  center(ds: number): number { return up(this.cap, ds) - 1; }

  async grow(cap: number): Promise<void> {
    if (cap <= this.cap) return;
    const { gpu } = this.w;
    this.destroy();
    this.cap = cap;
    this.generation++;
    const plan = new Plan<Dims>(gpu, this.layers.length), pool = new Pool(gpu);
    const b = new Builder(this.w, plan, pool, cap);
    const all = gpu.upload(this.make(cap));
    for (const l of this.layers) {
      const n = up(cap, l.ds), rows = 2 * n - 1, lin = l.weight();
      const y = gpu.buffer(rows * lin.n * 4);
      this.tables.set(l.name, y);
      b.linear('pos', lin, all, y, () => rows, { from: cap - n });
    }
    await gpu.ready();
    const enc = gpu.device.createCommandEncoder();
    const done = plan.encode(enc, {} as Dims, 'pos');
    gpu.device.queue.submit([enc.finish()]);
    await done?.();
    plan.destroy(); pool.destroy(); gpu.free(all);
  }

  destroy(): void { this.tables.forEach((t) => this.w.gpu.free(t)); this.tables.clear(); this.cap = 0; }
}

function zipformer(w: Weights): Arch {
  const ns = w.c('n_stacks'), left = w.c('left_context'), posDim = w.c('pos_dim');
  const stacks = Array.from({ length: ns }, (_, s) => {
    const g = (k: string) => w.c(`${k}.${s}`);
    const ds = g('downsampling_factor');
    return { s, ds, dim: g('encoder_dim'), nl: g('num_encoder_layers'), heads: g('num_heads'), qd: g('query_head_dim'), kernel: g('cnn_module_kernel'), base: `encoder.encoders.${s}${ds === 1 ? '' : '.encoder'}` };
  });
  const encDim = Math.max(...stacks.map((s) => s.dim)), d0 = stacks[0]!.dim;
  const pos = new Positions(w, stacks.flatMap((s) => Array.from({ length: s.nl }, (_, l) => {
    const name = `${s.base}.layers.${l}`;
    return { name, ds: s.ds, weight: () => w.linear(`${name}.self_attn_weights.linear_pos`, false) };
  })), (n) => zipPe(n, posDim));
  const outW = softmax(w.f32('encoder.downsample_output.bias'));
  const langs = w.up(w.f32('lang_embed.weight'));

  const layer = (b: Builder, name: string, st: (typeof stacks)[number], x: GPUBuffer, stream?: { caches: Caches; turn: number }) => {
    const { plan, pool, cap } = b, { dim, heads, qd, ds, kernel } = st, D = dim / 4, L = stream ? left / ds : 0;
    const T = up(cap, ds), t = (d: Dims) => up(d.t, ds), hid = (3 * dim) / 4;
    const n = (k: string) => `${name}.${k}`;
    /** `rows` of cache before `y`: the concatenation (a stream), or `y` itself. Gives `y` back if it was copied. */
    const cached = (y: GPUBuffer, width: number, rows: number): GPUBuffer => {
      if (!stream) return y;
      const [prev, next] = stream.caches.pair(stream.turn, (rows + T) * width * 4);
      plan.add('cache', K.cat, [prev, y, next], (d) => ({ a: [rows + t(d), width / 4, t(d), rows], wg: each(rows + t(d), width / 4) }));
      pool.give(y);
      return next;
    };
    const done = (y: GPUBuffer) => { if (!stream) pool.give(y); };
    const mask = (d: Dims) => [0, 0, Math.min(L, up(d.empty, ds))];

    const orig = b.copy('copy', x, t, dim);
    // attention weights
    const inp = w.linear(n('self_attn_weights.in_proj')), q = pool.take(T * inp.n * 4), Q = (heads * qd) / 4;
    b.linear('attn.in', inp, x, q, t);
    let keys = q;
    if (stream) {
      const kb = pool.take(T * heads * qd * 4);
      plan.add('cache', K.copy, [q, kb], (d) => ({ a: [t(d), Q, inp.n / 4, Q], b: [0, 0, 0, Q], wg: each(t(d), Q) }));
      keys = cached(kb, heads * qd, L);
    }
    const wts = pool.take(heads * T * (L + T) * 4);
    plan.add('attn.weights', K.attention, [q, keys, pos.table(name), wts], (d) => ({
      a: [t(d), L + t(d), heads, qd / 4], b: [inp.n / 4, stream ? Q : inp.n / 4, stream ? 0 : Q, L], c: mask(d), f: [1, pos.center(ds)], wg: [t(d), heads],
    }));
    pool.give(q);
    const ff = (k: string) => {
      const i = w.linear(n(k + '.in_proj')), h = pool.take(T * i.n * 4);
      b.linear('ff', i, x, h, t, { act: 'swooshl' });
      b.linear('ff', w.linear(n(k + '.out_proj')), h, x, t, { add: true });
      pool.give(h);
    };
    const selfAttn = (k: string) => {
      const i = w.linear(n(k + '.in_proj')), v = pool.take(T * i.n * 4);
      b.linear('attn.values', i, x, v, t);
      const all = cached(v, i.n, L), o = pool.take(T * i.n * 4), V = i.n / 4;
      plan.add('attn.apply', K.attend(''), [wts, all, o], (d) => ({ a: [t(d), V, L + t(d), V / heads], c: mask(d), wg: each(t(d), V) }));
      done(all);
      b.linear('attn.out', w.linear(n(k + '.out_proj')), o, x, t, { add: true });
      pool.give(o);
    };
    const conv = (k: string) => {
      const z = pool.take(T * 2 * dim * 4), g = pool.take(T * dim * 4), lp = kernel >> 1, half = lp + 1, dc = k + '.depthwise_conv.';
      b.linear('conv.in', w.linear(n(k + '.in_proj')), x, z, t);
      plan.add('conv.glu', K.glu, [z, g], (d) => ({ a: [t(d), D, 2 * D], wg: each(t(d), D) }));
      pool.give(z);
      const all = cached(g, dim, lp), y = pool.take(T * dim * 4), cw = small(n(k), () => {
        const sc = w.f32(n(dc + 'chunkwise_conv_scale'));
        return concat(
          transpose(w.f32(n(dc + 'causal_conv.weight')), dim, half), w.f32(n(dc + 'causal_conv.bias')),
          transpose(w.f32(n(dc + 'chunkwise_conv.weight')), dim, kernel), w.f32(n(dc + 'chunkwise_conv.bias')),
          transpose(sc.subarray(0, dim * kernel), dim, kernel), transpose(sc.subarray(dim * kernel), dim, kernel));
      });
      plan.add('conv.dw', K.zipConv, [cw, all, y], (d) => ({ a: [t(d), D, kernel, stream ? lp : 0], wg: each(t(d), D) }));
      done(all);
      b.linear('conv.out', w.linear(n(k + '.out_proj')), y, x, t, { add: true });
      pool.give(y);
    };
    ff('feed_forward1');
    { // nonlinear attention, with the first head's weights
      const i = w.linear(n('nonlin_attention.in_proj')), z = pool.take(T * i.n * 4), xs = pool.take(T * hid * 4), H = hid / 4;
      b.linear('nonlin', i, x, z, t);
      plan.add('nonlin', K.tanhGate, [z, xs], (d) => ({ a: [t(d), H], wg: each(t(d), H) }));
      const all = cached(xs, hid, L), o = pool.take(T * hid * 4);
      plan.add('attn.apply', K.attend('nonlin'), [wts, all, o, z], (d) => ({ a: [t(d), H, L + t(d), H], c: mask(d), wg: each(t(d), H) }));
      done(all); pool.give(z);
      b.linear('nonlin', w.linear(n('nonlin_attention.out_proj')), o, x, t, { add: true });
      pool.give(o);
    }
    selfAttn('self_attn1');
    conv('conv_module1');
    ff('feed_forward2');
    plan.add('bypass', K.bypass, [orig, small(n('bypass_mid'), () => w.f32(n('bypass_mid.bypass_scale'))), x], (d) => ({ a: [t(d), D], wg: each(t(d), D) }));
    selfAttn('self_attn2');
    conv('conv_module2');
    ff('feed_forward3');
    const scale = Math.exp(w.scalar(n('norm.log_scale')));
    plan.add('norm', K.biasNormBypass, [orig, small(n('norm'), () => concat(w.f32(n('norm.bias')), w.f32(n('bypass.bypass_scale')))), x], (d) => ({ a: [t(d), D], f: [scale, 1 / dim], wg: [up(t(d), 16)] }));
    pool.give(orig, wts);
  };
  const small = w.once.bind(w);

  return {
    d0, encDim, pad: 1, pos,
    frames: (t) => up(t, outW.length),
    positions: (cap) => pos.grow(cap + left),
    build(b, feats, stream) {
      const { plan, pool, cap } = b, T = (d: Dims) => d.t;
      const e = b.frontEnd(feats, d0, false, stream && (([prev, next]) => ({ prev, next }))(stream.caches.pair(stream.turn, (cap + 6) * FW * C3 * 4)));
      const ns0 = Math.exp(w.scalar('encoder_embed.out_norm.log_scale'));
      plan.add('front.norm', K.biasNormLang, [small('front.norm', () => w.f32('encoder_embed.out_norm.bias')), langs, e], (d) => ({ a: [d.t, d0 / 4], b: [d.lang], f: [ns0, 1 / d0], wg: [up(d.t, 16)] }));
      let x = e, cd = d0;
      const outs: GPUBuffer[] = [];
      for (const st of stacks) {
        const D = st.dim / 4;
        if (st.s > 0) {
          const y = pool.take(cap * st.dim * 4), from = cd / 4;
          plan.add('stack', K.convert, [x, y], (d) => ({ a: [d.t, D, from], wg: each(d.t, D) }));
          x = y; cd = st.dim;
        }
        const layers = (y: GPUBuffer) => { for (let l = 0; l < st.nl; l++) layer(b, `${st.base}.layers.${l}`, st, y, stream); };
        if (st.ds === 1) layers(x);
        else {
          const k = `encoder.encoders.${st.s}`, y = pool.take(up(cap, st.ds) * st.dim * 4), t = (d: Dims) => up(d.t, st.ds);
          plan.add('stack', K.downsample, [x, small(k + '.down', () => softmax(w.f32(k + '.downsample.bias'))), y], (d) => ({ a: [t(d), D, st.ds, d.t], wg: each(t(d), D) }));
          layers(y);
          plan.add('stack', K.upsample, [y, small(k + '.combine', () => w.f32(k + '.out_combiner.bypass_scale')), x], (d) => ({ a: [d.t, D, st.ds], wg: each(d.t, D) }));
          pool.give(y);
        }
        outs.push(x);
      }
      // full width: the last stack, then the extra channels of earlier, wider ones
      const full = pool.take(cap * encDim * 4);
      let o = 0;
      for (let i = stacks.length - 1; i >= 0; i--) {
        const dim = stacks[i]!.dim, from = o;
        if (dim <= from) continue;
        const src = outs[i]!;
        plan.add('out', K.copy, [src, full], (d) => ({ a: [d.t, (dim - from) / 4, dim / 4, encDim / 4], b: [0, from / 4, 0, from / 4], wg: each(d.t, (dim - from) / 4) }));
        o = dim;
      }
      pool.give(...outs);
      const y = pool.take(up(cap, outW.length) * encDim * 4), ds = outW.length;
      plan.add('out', K.downsample, [full, small('out.down', () => outW), y], (d) => ({ a: [up(T(d), ds), encDim / 4, ds, d.t], wg: each(up(d.t, ds), encDim / 4) }));
      pool.give(full);
      return y;
    },
  };
}

// ------------------------------------------------------------------------------------------------ Zapformer

function zapformer(w: Weights): Arch {
  const ns = w.c('n_stacks'), d0 = w.c('encoder_dim.0'), outDs = w.m.cfg.get('output_downsampling_factor') ?? 2, encDim = d0 * outDs;
  const stacks = Array.from({ length: ns }, (_, s) => {
    const g = (k: string) => w.c(`${k}.${s}`);
    return { ds: g('downsampling_factor'), dim: g('encoder_dim'), nl: g('num_encoder_layers'), heads: g('num_heads'), qd: g('query_head_dim'), vd: g('value_head_dim'), pd: g('pos_head_dim'), kernel: g('cnn_module_kernel'), base: `encoder.encoders.${s}` };
  });
  const pos = new Positions(w, stacks.flatMap((s) => Array.from({ length: s.nl }, (_, l) => {
    const name = `${s.base}.layers.${l}`;
    return { name, ds: s.ds, weight: () => w.lin(`${name}.pos`, () => w.dense(w.f32(`${name}.self_attn.rel_pos.weight`), s.heads * s.pd, 128)) };
  })), zapBasis);
  const pad = Math.max(...stacks.map((s) => s.ds));
  const langs = w.up(w.f32('lang_embed.weight'));
  const small = w.once.bind(w);
  const rms = (name: string) => { const e = w.scalar(name + '.eps'); return [w.scalar(name + '.scale'), Math.max(e * e, 1e-12)] as const; };

  const layer = (b: Builder, name: string, st: (typeof stacks)[number], x: GPUBuffer) => {
    const { plan, pool, cap } = b, { dim, heads, qd, vd, ds, kernel } = st, D = dim / 4, T = up(cap, ds), t = (d: Dims) => d.t / ds;
    const n = (k: string) => `${name}.${k}`, V = (heads * vd) / 4, Q = (heads * qd) / 4;
    const mask = (d: Dims) => (d.chunk >= ds ? [d.chunk / ds, Math.floor(d.left / d.chunk), 0] : [0, 0, 0]);
    const ff = (k: string) => {
      const i = w.linear(n(k + '.in_proj')), h = pool.take(T * i.n * 4);
      b.linear('ff', i, x, h, t, { act: 'silu' });
      b.linear('ff', w.linear(n(k + '.out_proj')), h, x, t, { add: true });
      pool.give(h);
    };
    const orig = b.copy('copy', x, t, dim);
    ff('feed_forward1');
    { // attention: queries and keys from the layer's input, values from the feed-forward's output
      const xq = pool.take(T * dim * 4), [scale, eps] = rms(n('self_attn.in_norm'));
      plan.add('norm', K.rmsNorm, [orig, xq], (d) => ({ a: [t(d), D], f: [scale, 1 / dim, eps], wg: [up(t(d), 16)] }));
      const qi = w.linear(n('self_attn.qkp_in_proj')), q = pool.take(T * qi.n * 4), vi = w.linear(n('self_attn.vg_in_proj')), vg = pool.take(T * vi.n * 4);
      b.linear('attn.in', qi, xq, q, t);
      pool.give(xq);
      b.linear('attn.values', vi, x, vg, t);
      const v = pool.take(T * V * 16), mean = pool.take(T * V * 16), wts = pool.take(heads * T * T * 4), o = pool.take(T * V * 16);
      plan.add('attn.gate', K.glu, [vg, v], (d) => ({ a: [t(d), V, 3 * V], wg: each(t(d), V) }));
      plan.add('mean', K.cumMean, [v, small(n('attn.mean'), () => w.f32(n('self_attn.weighted_mean.weights'))), mean], (d) => ({ a: [t(d), V, V], wg: [V] }));
      plan.add('attn.weights', K.attention, [q, q, pos.table(name), wts], (d) => ({
        a: [t(d), t(d), heads, qd / 4], b: [qi.n / 4, qi.n / 4, Q, 0], c: mask(d), f: [1 / Math.sqrt(qd), pos.center(ds)], wg: [t(d), heads],
      }));
      plan.add('attn.apply', K.attend('zap'), [wts, v, o, vg, mean], (d) => ({ a: [t(d), V, t(d), vd / 4], c: mask(d), wg: each(t(d), V) }));
      pool.give(q, vg, v, mean, wts);
      b.linear('attn.out', w.linear(n('self_attn.out_proj')), o, x, t, { add: true });
      pool.give(o);
    }
    if (kernel > 0) {
      const z = pool.take(T * 2 * dim * 4), mean = pool.take(T * dim * 4), y = pool.take(T * dim * 4);
      b.linear('conv.in', w.linear(n('conv_module.in_proj')), x, z, t, { mul: 3 });
      plan.add('mean', K.cumMean, [z, small(n('conv.mean'), () => w.f32(n('conv_module.weighted_mean.weights'))), mean], (d) => ({ a: [t(d), D, 2 * D], wg: [D] }));
      plan.add('conv.dw', K.zapConv, [small(n('conv.dw'), () => transpose(w.f32(n('conv_module.depthwise_conv.weight')), dim, kernel)), z, mean, y], (d) => ({ a: [t(d), D, kernel], wg: each(t(d), D) }));
      b.linear('conv.out', w.linear(n('conv_module.out_proj')), y, x, t, { add: true });
      pool.give(z, mean, y);
      ff('feed_forward2');
    }
    const g = pool.take(T * 4), s = (k: string) => w.scalar(n('norm.' + k)), bf = 100 * Math.abs(s('ballast_frames')), br = s('ballast_rms');
    const f = [s('scale'), s('offset'), bf, bf * br * br];
    plan.add('norm', K.blend, [orig, x, g], (d) => ({ a: [t(d), D], f: [0, 1 / dim], wg: [up(t(d), 16)] }));
    plan.add('norm', K.seqGain, [g], (d) => ({ a: [t(d)], f, wg: [1] }));
    plan.add('norm', K.gainClamp, [g, x], (d) => ({ a: [t(d), D], wg: each(t(d), D) }));
    pool.give(orig, g);
  };

  return {
    d0, encDim, pad, pos,
    frames: (t) => up(t, outDs),
    positions: (cap) => pos.grow(cap),
    build(b, feats) {
      const { plan, pool, cap } = b;
      const e = b.frontEnd(feats, d0, true), x = pool.take(cap * d0 * 4);
      plan.add('front.norm', K.scaleLang, [e, langs, x], (d) => ({ a: [d.t, d0 / 4, d.conv], b: [d.lang], f: [0.15], wg: each(d.t, d0 / 4) }));
      pool.give(e);
      for (const st of stacks) {
        const T = up(cap, st.ds), t = (d: Dims) => d.t / st.ds, D = st.dim / 4, pt = w.tensor(st.base + '.proj.weight'), wide = d0 * st.ds;
        const res = w.f32(st.base + '.residual_scales'), scale = w.scalar(st.base + '.input_scale');
        const src = pool.take(T * st.dim * 4), sum = pool.take(T * st.dim * 4);
        b.linear('stack', w.lin(st.base + '.proj', () => w.from(pt)), x, src, t);
        plan.add('stack', K.stackIn, [src, sum], (d) => ({ a: [t(d), D], f: [res[0]!, scale], wg: each(t(d), D) }));
        for (let l = 0; l < st.nl; l++) {
          layer(b, `${st.base}.layers.${l}`, st, src);
          plan.add('stack', K.axpy, [src, sum], (d) => ({ a: [t(d), D], f: [res[l + 1]!], wg: each(t(d), D) }));
        }
        b.linear('stack', w.lin(st.base + '.proj_t', () => w.dense(transpose(toF32(pt), st.dim, wide), wide, st.dim)), sum, x, t, { add: true });
        pool.give(src, sum);
      }
      const y = pool.take(up(cap, outDs) * encDim * 4), [scale, eps] = rms('encoder.out_norm');
      plan.add('out', K.rmsNorm, [x, y], (d) => ({ a: [up(d.conv, outDs), encDim / 4], f: [scale, 1 / encDim, eps], wg: [up(up(d.conv, outDs), 16)] }));
      pool.give(x);
      return y;
    },
  };
}
// ------------------------------------------------------------------------------------------------ the model's encoder

interface Built { plan: Plan<Dims>; out: GPUBuffer }
/** The full-context (and Zapformer window) plan: buffers for up to `cap` rows. */
interface Main extends Built { cap: number; pool: Pool; feats: GPUBuffer }
/** A Zipformer2 stream: its caches, and the plan in two copies that read and write them in turns. */
interface Stream { caches: Caches; pool: Pool; feats: GPUBuffer; plans: Built[]; generation: number; processed: number; turn: number }

export interface Encoded {
  /** frames x dim. */
  data: Float32Array;
  frames: number;
}

/** Rows (50 Hz) of the first plans: 8, 16, then 33 s (the longest turn the end-of-turn head reads); more on demand. */
const CAPS = [400, 800, 1664];

export class Encoder {
  readonly dim: number;
  readonly d0: number;
  readonly kind: 'zipformer2' | 'zapformer';
  private w: Weights;
  private arch: Arch;
  private main?: Main;
  private streams = new Map<number, Stream>();
  private staging?: GPUBuffer;
  private queue: Promise<unknown> = Promise.resolve();
  private chunkRows: number;
  private left: number;
  private closed = false;

  constructor(readonly gpu: Gpu, m: Tzf) {
    this.w = new Weights(gpu, m);
    const zap = m.text.get('arch') === 'zapformer' || m.cfg.get('arch') === 1;
    this.kind = zap ? 'zapformer' : 'zipformer2';
    this.arch = zap ? zapformer(this.w) : zipformer(this.w);
    this.dim = this.arch.encDim;
    this.d0 = this.arch.d0;
    this.chunkRows = this.w.c('chunk');
    this.left = this.w.c('left_context');
  }

  /** Uploads the weights, compiles every pipeline and runs once, so the first audio does not wait for either. */
  async warmUp(): Promise<void> {
    await this.full(new Float32Array(100 * BINS), 100, 0);
    if (this.kind === 'zipformer2') {
      const n = 2 * this.chunkRows + 13;
      await this.chunk(0, new Float32Array(n * BINS), n, 0);
      this.freeStream(0);
    } else {
      await this.window(new Float32Array(100 * BINS), 100, 0);
    }
  }

  /** Full-context encoder output of `t` feature frames (t x 80). */
  full(feats: Float32Array, t: number, lang: number): Promise<Encoded> { return this.enqueue(() => this.runMain(feats, t, lang, 0)); }
  /** Zapformer streaming: the same with the causal chunk mask, over a sliding window. */
  window(feats: Float32Array, t: number, lang: number): Promise<Encoded> { return this.enqueue(() => this.runMain(feats, t, lang, this.chunkRows)); }
  /** Zipformer2 streaming: the next window of stream `id`. */
  chunk(id: number, feats: Float32Array, t: number, lang: number): Promise<Encoded> { return this.enqueue(() => this.runChunk(id, feats, t, lang)); }

  freeStream(id: number): void {
    const s = this.streams.get(id);
    if (!s) return;
    this.streams.delete(id);
    void this.enqueue(async () => { this.dropStream(s); }).catch(() => {});
  }

  async destroy(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    await this.queue.catch(() => {});
    this.streams.forEach((s) => this.dropStream(s));
    this.streams.clear();
    this.dropMain();
    if (this.staging) this.gpu.free(this.staging);
    this.staging = undefined;
    this.arch.pos.destroy();
    this.w.destroy();
  }

  private enqueue<T>(f: () => Promise<T>): Promise<T> {
    const r = this.queue.then(f);
    this.queue = r.catch(() => {});
    return r;
  }

  private async runMain(feats: Float32Array, t: number, lang: number, chunk: number): Promise<Encoded> {
    const conv = Math.floor((t - 7) / 2);
    if (this.closed) throw new Error('the encoder is closed');
    if (conv < 1) return { data: new Float32Array(0), frames: 0 };
    const rows = up(conv, this.arch.pad) * this.arch.pad;
    if (!this.main || rows > this.main.cap) await this.buildMain(rows);
    const m = this.main!;
    return this.run(m, m.feats, feats.subarray(0, t * BINS), { feats: t, conv, t: rows, lang, empty: 0, chunk, left: chunk ? this.left : 0 }, this.arch.frames(conv));
  }

  private async buildMain(rows: number): Promise<void> {
    const cap = CAPS.find((c) => c >= rows) ?? up(rows, 512) * 512;
    if (cap > K.MAX_KEYS) throw new RangeError(`a segment of ${rows / 50} s is too long for the GPU encoder (at most ${K.MAX_KEYS / 50} s)`);
    await this.arch.positions(Math.max(cap, CAPS[2]!));
    this.dropMain();
    const pool = new Pool(this.gpu), plan = new Plan<Dims>(this.gpu), feats = this.gpu.buffer((2 * cap + 16) * BINS * 4);
    const out = this.arch.build(new Builder(this.w, plan, pool, cap), feats);
    this.main = { cap, pool, plan, feats, out };
    await this.gpu.ready();
  }

  private async runChunk(id: number, feats: Float32Array, t: number, lang: number): Promise<Encoded> {
    if (this.closed) throw new Error('the encoder is closed');
    const conv = Math.floor((t - 7) / 2), rows = conv - 3;
    await this.arch.positions(CAPS[2]!);
    let s = this.streams.get(id);
    if (!s || s.generation !== this.arch.pos.generation) {
      const fresh = !s;
      s ??= { caches: new Caches(this.gpu), pool: new Pool(this.gpu), feats: this.gpu.buffer(t * BINS * 4), plans: [], generation: 0, processed: 0, turn: 0 };
      s.plans.forEach((p) => p.plan.destroy());
      s.pool.destroy();
      s.plans = [0, 1].map((turn) => {
        const plan = new Plan<Dims>(this.gpu), pool = s!.pool;
        s!.caches.rewind();
        const out = this.arch.build(new Builder(this.w, plan, pool, rows), s!.feats, { caches: s!.caches, turn });
        pool.give(out); // both turns may use the same temporary buffers
        return { plan, out };
      });
      s.generation = this.arch.pos.generation;
      this.streams.set(id, s);
      await this.gpu.ready();
      if (fresh) {
        const enc = this.gpu.device.createCommandEncoder();
        s.caches.clear(enc);
        this.gpu.device.queue.submit([enc.finish()]);
      }
    }
    const r = await this.run(s.plans[s.turn]!, s.feats, feats.subarray(0, t * BINS), { feats: t, conv, t: rows, lang, empty: Math.max(0, this.left - s.processed), chunk: 0, left: 0 }, this.arch.frames(rows));
    s.processed += rows;
    s.turn ^= 1;
    return r;
  }

  private async run(p: Built, input: GPUBuffer, feats: Float32Array, d: Dims, frames: number): Promise<Encoded> {
    const { gpu } = this, { device } = gpu, bytes = frames * this.dim * 4;
    if (!this.staging || this.staging.size < bytes) {
      if (this.staging) gpu.free(this.staging);
      this.staging = gpu.buffer(Math.max(bytes, 1 << 18), GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    }
    gpu.write(input, feats as Float32Array<ArrayBuffer>);
    const enc = device.createCommandEncoder();
    const profile = p.plan.encode(enc, d, Object.values(d).join());
    enc.copyBufferToBuffer(p.out, 0, this.staging, 0, bytes);
    device.queue.submit([enc.finish()]);
    await this.staging.mapAsync(GPUMapMode.READ, 0, bytes);
    const data = new Float32Array(this.staging.getMappedRange(0, bytes).slice(0));
    this.staging.unmap();
    await profile?.();
    return { data, frames };
  }

  private dropMain(): void {
    const m = this.main;
    if (!m) return;
    m.plan.destroy(); m.pool.destroy(); this.gpu.free(m.feats);
    this.main = undefined;
  }
  private dropStream(s: Stream): void {
    s.plans.forEach((p) => p.plan.destroy());
    s.pool.destroy(); s.caches.destroy(); this.gpu.free(s.feats);
  }
}
