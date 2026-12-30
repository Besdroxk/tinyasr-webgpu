/**
 * WGSL compute kernels. Activations are row-major `rows x channels` f32; every kernel gets 4 vec4 of parameters
 * (`p.a`, `p.b`, `p.c`: u32, `p.f`: f32) from a uniform buffer with dynamic offset, so one pipeline serves every layer.
 */
export interface Kernel {
  /** Storage bindings 1, 2, ...: r = read, w = read_write. */
  sig: string;
  code: string;
}

const HEAD = 'struct P { a: vec4u, b: vec4u, c: vec4u, f: vec4f }\n@group(0) @binding(0) var<uniform> p: P;\n';
const bind = (types: string[]): { sig: string; decl: string } => ({
  sig: types.map((t) => t[0]).join(''),
  decl: HEAD + types.map((t, i) => {
    const [mode, name, ty] = t.split(' ') as [string, string, string];
    return `@group(0) @binding(${i + 1}) var<storage, ${mode === 'r' ? 'read' : 'read_write'}> ${name}: array<${ty}>;\n`;
  }).join(''),
});
const kernel = (types: string[], body: string): Kernel => { const b = bind(types); return { sig: b.sig, code: b.decl + body }; };

/** Activation functions by name, as WGSL over `T` (f32 or vec4f). */
const ACT = (name: string, T: 'f32' | 'vec4f') => {
  const sp = `fn softplus(x: ${T}) -> ${T} { return max(x, ${T}(0.0)) + log(1.0 + exp(-abs(x))); }\n`;
  switch (name) {
    case 'swooshl': return sp + `fn act(x: ${T}) -> ${T} { return softplus(x - 4.0) - 0.08 * x - 0.035; }\n`;
    case 'swooshr': return sp + `fn act(x: ${T}) -> ${T} { return softplus(x - 1.0) - 0.08 * x - 0.3132617; }\n`;
    case 'swash': return sp + `fn act(x: ${T}) -> ${T} { return 0.25 * softplus(4.0 * x - 1.0) - 0.08 * x - 0.07831542; }\n`;
    case 'silu': return `fn act(x: ${T}) -> ${T} { return x / (1.0 + exp(-x)); }\n`;
    default: return `fn act(x: ${T}) -> ${T} { return x; }\n`;
  }
};
const SIG = 'fn sigmoid(x: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-x)); }\n';

/**
 * y = act(f.x * x W^T + bias), or y += ... (`add`). W: n rows of k, int4 (two codes per byte, offset 8), int8, or f32,
 * read in the file's own packing. One invocation: one output of 4 rows, so each weight word is unpacked once for 4 rows.
 * a = (rows, k / 4, n, words per group), b = (groups, words per row, first row of x, first row of y).
 */
export function linear(bits: 4 | 8 | 32, scale16: boolean, act: string, add: boolean, bias: boolean): Kernel {
  const types = [bits === 32 ? 'r w vec4f' : 'r w u32', 'r x vec4f', 'w y f32'];
  if (bits !== 32) types.push('r s ' + (scale16 ? 'u32' : 'f32'));
  if (bias) types.push('r bias f32');
  const step = bits === 4
    ? `let c = w[wi + u];
      let lo = vec4f((vec4u(c) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(15u)) - 8.0;
      let hi = vec4f((vec4u(c) >> vec4u(4u, 12u, 20u, 28u)) & vec4u(15u)) - 8.0;
      let e = vec4f(lo.x, hi.x, lo.y, hi.y);
      let o = vec4f(lo.z, hi.z, lo.w, hi.w);
      let i = q + u * 2u;
      g += vec4f(dot(e, x[r.x + i]), dot(e, x[r.y + i]), dot(e, x[r.z + i]), dot(e, x[r.w + i]))
         + vec4f(dot(o, x[r.x + i + 1u]), dot(o, x[r.y + i + 1u]), dot(o, x[r.z + i + 1u]), dot(o, x[r.w + i + 1u]));`
    : `let e = ${bits === 8 ? 'vec4f(vec4i(vec4u(w[wi + u]) << vec4u(24u, 16u, 8u, 0u)) >> vec4u(24u))' : 'w[wi + u]'};
      let i = q + u;
      g += vec4f(dot(e, x[r.x + i]), dot(e, x[r.y + i]), dot(e, x[r.z + i]), dot(e, x[r.w + i]));`;
  return kernel(types, `${ACT(act, 'vec4f')}
${bits === 32 ? '' : `fn scale(i: u32) -> f32 { return ${scale16 ? 'unpack2x16float(s[i >> 1u])[i & 1u]' : 's[i]'}; }`}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = p.a.z; let j = id.x;
  if (j >= n) { return; }
  let r0 = id.y * 4u; let rows = p.a.x;
  // rows past the end repeat the last one (and are not written)
  let ri = min(vec4u(r0, r0 + 1u, r0 + 2u, r0 + 3u), vec4u(rows - 1u));
  let r = (ri + p.b.z) * p.a.y;
  let wpg = p.a.w;
  var acc = vec4f(0.0);
  var wi = j * p.b.y;
  var q = 0u;
  for (var gi = 0u; gi < p.b.x; gi++) {
    var g = vec4f(0.0);
    for (var u = 0u; u < wpg; u++) {
      ${step}
    }
    acc += g${bits === 32 ? '' : ' * scale(j * p.b.x + gi)'};
    wi += wpg; q += wpg * ${bits === 4 ? 2 : 1}u;
  }
  let v = act(acc * p.f.x${bias ? ' + bias[j]' : ''});
  for (var i = 0u; i < 4u; i++) {
    if (r0 + i < rows) { y[(r0 + i + p.b.w) * n + j] ${add ? '+=' : '='} v[i]; }
  }
}`);
}

/** 3x3 convolution of a channels-last image, f32 weights [out][tap][in]. a = (t out, f out, n, f in), b = (cin, stride t, stride f, pad f). */
export function conv3(act: string, vec: boolean): Kernel {
  return kernel([vec ? 'r w vec4f' : 'r w f32', vec ? 'r x vec4f' : 'r x f32', 'w y f32', 'r bias f32'], `${ACT(act, 'f32')}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = p.a.z; let c = id.x; let f = id.y; let t = id.z;
  if (c >= n || f >= p.a.y) { return; }
  let m = p.b.x${vec ? ' / 4u' : ''};
  var s = bias[c];
  for (var a = 0u; a < 3u; a++) {
    for (var b = 0u; b < 3u; b++) {
      let ff = f * p.b.z + b - p.b.w; // wraps below 0
      if (ff >= p.a.w) { continue; }
      let xi = ((t * p.b.y + a) * p.a.w + ff) * m;
      let wi = (c * 9u + a * 3u + b) * m;
      for (var i = 0u; i < m; i++) { s += ${vec ? 'dot(w[wi + i], x[xi + i])' : 'w[wi + i] * x[xi + i]'}; }
    }
  }
  y[(t * p.a.y + f) * n + c] = act(s);
}`);
}

/** ConvNeXt's 7x7 depthwise convolution. a = (rows, first row, valid input rows, input row of tap 0 for output row 0, + 64). */
export const dw7 = kernel(['r w vec4f', 'r x vec4f', 'w y vec4f'], `
@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let f = id.y;
  var s = w[49u * 32u + c];
  for (var a = 0u; a < 7u; a++) {
    let t = id.z + p.a.y + a + p.a.w - 64u;
    if (t >= p.a.z) { continue; }
    for (var b = 0u; b < 7u; b++) {
      let ff = f + b - 3u;
      if (ff < 19u) { s += w[(a * 7u + b) * 32u + c] * x[(t * 19u + ff) * 32u + c]; }
    }
  }
  y[(id.z * 19u + f) * 32u + c] = s;
}`);

/** Elementwise kernels: `id.x` = 4 channels, `id.y` = row. a = (rows, channels / 4, ...). */
const each = (types: string[], body: string, fns = '') => kernel(types, `${fns}
@compute @workgroup_size(16, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let i = id.y; let d = p.a.y;
  if (c >= d || i >= p.a.x) { return; }
  let k = i * d + c;
  ${body}
}`);

/** Copy of rows and columns: y[i + b.z][c + b.y] = x[i + b.x][c + b.w]; a.z, a.w: channels / 4 of x, y. */
export const copy = each(['r x vec4f', 'w y vec4f'], 'y[(i + p.b.z) * p.a.w + c + p.b.y] = x[(i + p.b.x) * p.a.z + c + p.b.w];');
/** x truncated or zero-padded from a.z to a.y channels / 4. */
export const convert = each(['r x vec4f', 'w y vec4f'], 'if (c < p.a.z) { y[k] = x[i * p.a.z + c]; } else { y[k] = vec4f(0.0); }');
/** all = [prev rows a.z .. a.z + a.w, new rows]: a stream's cache followed by the new chunk (a.w rows of cache). */
export const cat = each(['r prev vec4f', 'r x vec4f', 'w all vec4f'], 'if (i < p.a.w) { all[k] = prev[(i + p.a.z) * d + c]; } else { all[k] = x[(i - p.a.w) * d + c]; }');
/** x = orig + (x - orig) * s. */
export const bypass = each(['r o vec4f', 'r s vec4f', 'w x vec4f'], 'x[k] = o[k] + (x[k] - o[k]) * s[c];');
/** x = x + (y[row / a.z] - x) * s: SimpleUpsample and the out combiner. */
export const upsample = each(['r y vec4f', 'r s vec4f', 'w x vec4f'], 'x[k] += (y[(i / p.a.z) * d + c] - x[k]) * s[c];');
/** NonlinAttention's input: second third times tanh of the first. */
export const tanhGate = each(['r z vec4f', 'w y vec4f'], 'y[k] = z[i * 3u * d + d + c] * tanh(clamp(z[i * 3u * d + c], vec4f(-20.0), vec4f(20.0)));');
/** z[c] * sigmoid(z[d + c]); a.z: channels / 4 of z. */
export const glu = each(['r z vec4f', 'w y vec4f'], 'y[k] = z[i * p.a.z + c] * sigmoid(z[i * p.a.z + d + c]);', SIG);
/** y = x[min(i, a.z - 1)] * f.x + lang (the lang row b.x): Zapformer's front-end output, padded with its last row. */
export const scaleLang = each(['r x vec4f', 'r l vec4f', 'w y vec4f'], 'y[k] = x[min(i, p.a.z - 1u) * d + c] * p.f.x + l[p.b.x * d + c];');
/** bypass = f.x * x, x *= f.y. */
export const stackIn = each(['w x vec4f', 'w y vec4f'], 'y[k] = p.f.x * x[k]; x[k] *= p.f.y;');
/** y += f.x * x. */
export const axpy = each(['r x vec4f', 'w y vec4f'], 'y[k] += p.f.x * x[k];');

/** Weighted sum of a.z consecutive rows (the last of a.w rows repeated). */
export const downsample = each(['r x vec4f', 'r w f32', 'w y vec4f'], `var s = vec4f(0.0);
  for (var u = 0u; u < p.a.z; u++) { s += w[u] * x[min(i * p.a.z + u, p.a.w - 1u) * d + c]; }
  y[k] = s;`);

const row = (types: string[], body: string) => kernel(types, `
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let d = p.a.y;
  if (i >= p.a.x) { return; }
  let k = i * d;
  var s = 0.0;
  ${body}
}`);
/** BiasNorm, then + lang (front end; row b.x of l). f.x = scale, f.y = 1 / channels. */
export const biasNormLang = row(['r b vec4f', 'r l vec4f', 'w x vec4f'], `for (var c = 0u; c < d; c++) { let v = x[k + c] - b[c]; s += dot(v, v); }
  let m = p.f.x * inverseSqrt(s * p.f.y);
  for (var c = 0u; c < d; c++) { x[k + c] = x[k + c] * m + l[p.b.x * d + c]; }`);
/** BiasNorm, then bypass (the end of a Zipformer2 layer); w = [bias, bypass scale]. */
export const biasNormBypass = row(['r o vec4f', 'r w vec4f', 'w x vec4f'], `for (var c = 0u; c < d; c++) { let v = x[k + c] - w[c]; s += dot(v, v); }
  let m = p.f.x * inverseSqrt(s * p.f.y);
  for (var c = 0u; c < d; c++) { x[k + c] = o[k + c] + (x[k + c] * m - o[k + c]) * w[d + c]; }`);
/** RmsNorm: x * f.x / sqrt(mean(x^2) + f.z). */
export const rmsNorm = row(['r x vec4f', 'w y vec4f'], `for (var c = 0u; c < d; c++) { let v = x[k + c]; s += dot(v, v); }
  let m = p.f.x * inverseSqrt(s * p.f.y + p.f.z);
  for (var c = 0u; c < d; c++) { y[k + c] = x[k + c] * m; }`);
/** x = o + 0.25 (x - o), and the mean square of each row (for `seqNorm`). */
export const blend = row(['r o vec4f', 'w x vec4f', 'w ms f32'], `for (var c = 0u; c < d; c++) { let v = o[k + c] + 0.25 * (x[k + c] - o[k + c]); x[k + c] = v; s += dot(v, v); }
  ms[i] = s * p.f.y;`);

/**
 * CausalSeqNorm's gain per row, from the running sum of `ms`; f = (scale, offset, ballast frames, ballast sum).
 * Prefix sums in blocks: 64 invocations sum a block each, then go through it again from the sum before it.
 */
export const seqGain = kernel(['w ms f32'], `
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) b: u32) {
  let n = p.a.x; let len = (n + 63u) / 64u; let lo = b * len; let hi = min(lo + len, n);
  var s = 0.0;
  for (var i = lo; i < hi; i++) { s += ms[i]; }
  part[b] = s;
  workgroupBarrier();
  s = p.f.w;
  for (var q = 0u; q < b; q++) { s += part[q]; }
  workgroupBarrier();
  for (var i = lo; i < hi; i++) { s += ms[i]; ms[i] = p.f.x * sqrt((p.f.z + f32(i + 1u)) / max(s, 1e-12)) + p.f.y; }
}`);
/** x = clamp(x * gain, -5, 5). */
export const gainClamp = each(['r g f32', 'w x vec4f'], 'x[k] = clamp(x[k] * g[i], vec4f(-5.0), vec4f(5.0));');

/** Causal running mean times w: y[i] = w * sum(x[0..=i]) / (i + 1), 4 channels per workgroup; a = (rows, channels / 4, channels / 4 of x). */
export const cumMean = kernel(['r x vec4f', 'r w vec4f', 'w y vec4f'], `
var<workgroup> part: array<vec4f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) b: u32, @builtin(workgroup_id) wg: vec3u) {
  let c = wg.x; let n = p.a.x; let len = (n + 63u) / 64u; let lo = b * len; let hi = min(lo + len, n);
  var s = vec4f(0.0);
  for (var i = lo; i < hi; i++) { s += x[i * p.a.z + c]; }
  part[b] = s;
  workgroupBarrier();
  s = vec4f(0.0);
  for (var q = 0u; q < b; q++) { s += part[q]; }
  for (var i = lo; i < hi; i++) { s += x[i * p.a.z + c]; y[i * p.a.y + c] = s * w[c] / f32(i + 1u); }
}`);

/** The keys row i may see: its chunk of c.x rows and c.y chunks before it, or (c.x = 0) all from c.z on. */
const RANGE = `fn keys(i: u32, tk: u32) -> vec2u {
  if (p.c.x == 0u) { return vec2u(p.c.z, tk); }
  let t = i / p.c.x;
  return vec2u((max(t, p.c.y) - p.c.y) * p.c.x, min((t + 1u) * p.c.x, tk));
}\n`;

/** Longest key axis of `attention` (its scores of one row stay in workgroup memory). */
export const MAX_KEYS = 3072;

/**
 * Attention weights (heads x t x tk) with relative positions: softmax(f.x * q k + p pos[j - i]), one workgroup per
 * head and row. a = (t, tk, heads, qd / 4), b = (channels / 4 of q, channels / 4 of k, first column / 4 of k, left),
 * pos rows: lag j - left - i + f.y. Keys outside `keys(i)` get no weight.
 */
export const attention = kernel(['r q vec4f', 'r k vec4f', 'r pos vec4f', 'w o f32'], `${RANGE}
var<workgroup> sc: array<f32, ${MAX_KEYS}>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) l: u32, @builtin(workgroup_id) wg: vec3u) {
  let i = wg.x; let h = wg.y; let tk = p.a.y; let qd = p.a.w; let heads = p.a.z;
  let range = keys(i, tk);
  let qi = i * p.b.x + h * qd; let pq = q[i * p.b.x + 2u * heads * qd + h];
  let lag = u32(p.f.y) - p.b.w - i;
  var mx = -1e30;
  for (var j = l; j < tk; j += 64u) {
    if (j < range.x || j >= range.y) { continue; }
    var s = 0.0;
    let ki = j * p.b.y + p.b.z + h * qd;
    for (var c = 0u; c < qd; c++) { s += dot(q[qi + c], k[ki + c]); }
    s = s * p.f.x + dot(pq, pos[(lag + j) * heads + h]);
    sc[j] = s;
    mx = max(mx, s);
  }
  red[l] = mx;
  workgroupBarrier();
  for (var u = 0u; u < 64u; u++) { mx = max(mx, red[u]); }
  workgroupBarrier();
  var sum = 0.0;
  for (var j = l; j < tk; j += 64u) {
    if (j < range.x || j >= range.y) { continue; }
    let e = exp(sc[j] - mx);
    sc[j] = e;
    sum += e;
  }
  red[l] = sum;
  workgroupBarrier();
  sum = 0.0;
  for (var u = 0u; u < 64u; u++) { sum += red[u]; }
  let inv = 1.0 / sum; let at = (h * p.a.x + i) * tk;
  for (var j = l; j < tk; j += 64u) {
    if (j < range.x || j >= range.y) { o[at + j] = 0.0; } else { o[at + j] = sc[j] * inv; }
  }
}`);

/**
 * Attention applied to values: y[i][h, c] = sum_j w[h][i][j] v[j][h, c]. `gate`: '' as is; 'nonlin': times the last
 * third of g; 'zap': (y + mean) * sigmoid(last third of g). a = (t, channels / 4, tk, channels / 4 of one head).
 */
export function attend(gate: '' | 'nonlin' | 'zap'): Kernel {
  const extra = gate === '' ? [] : gate === 'nonlin' ? ['r g vec4f'] : ['r g vec4f', 'r mean vec4f'];
  return each(['r w f32', 'r v vec4f', 'w y vec4f', ...extra], `let tk = p.a.z; let range = keys(i, tk); let wi = ((c / p.a.w) * p.a.x + i) * tk;
  var s = vec4f(0.0);
  for (var j = range.x; j < range.y; j++) { s += w[wi + j] * v[j * d + c]; }
  y[k] = ${gate === '' ? 's' : gate === 'nonlin' ? 's * g[(i * 3u + 2u) * d + c]' : '(s + mean[k]) * sigmoid(g[(i * 3u + 2u) * d + c])'};`, RANGE + (gate === 'zap' ? SIG : ''));
}

/**
 * Zipformer2's ChunkCausalDepthwiseConv1d and SwooshR. w = [causal taps, causal bias, chunk taps, chunk bias, left
 * edge scales, right edge scales] (rows of channels). a = (t, channels / 4, kernel, rows of x before the chunk).
 */
export const zipConv = each(['r w vec4f', 'r x vec4f', 'w y vec4f'], `let t = p.a.x; let n = p.a.z; let lp = n / 2u; let half = lp + 1u; let off = lp - p.a.w;
  var s = w[half * d + c];
  for (var u = 0u; u < half; u++) { if (i + u >= off) { s += w[u * d + c] * x[(i + u - off) * d + c]; } }
  let w2 = half + 1u;
  var b = w[(w2 + n) * d + c];
  for (var u = max(lp, i) - i; u < min(n, t + lp - i); u++) { b += w[(w2 + u) * d + c] * x[(i + u - off) * d + c]; }
  var e = vec4f(1.0); let ls = w2 + n + 1u; let rs = ls + n;
  if (t < n) { e += w[(ls + i) * d + c] + w[(rs + n - t + i) * d + c]; }
  else { if (i < n) { e += w[(ls + i) * d + c]; } if (i >= t - n) { e += w[(rs + i - (t - n)) * d + c]; } }
  y[k] = act(s + b * e);`, ACT('swooshr', 'vec4f'));

/** Zapformer's causal depthwise convolution + running mean, gated, SiLU. x: [input, gate] rows. a = (t, channels / 4, kernel). */
export const zapConv = each(['r w vec4f', 'r x vec4f', 'r mean vec4f', 'w y vec4f'], `let lp = p.a.z - 1u;
  var s = mean[k];
  for (var u = max(lp, i) - i; u <= lp; u++) { s += w[u * d + c] * x[(i + u - lp) * 2u * d + c]; }
  y[k] = act(s * sigmoid(x[(i * 2u + 1u) * d + c]));`, SIG + ACT('silu', 'vec4f'));
