/** Reader of `.tzf` model files (TZF2..TZF7), see docs/model-format.md. Tensor data stays in the file's buffer. */
export interface Tensor {
  name: string;
  dims: number[];
  /** 32: f32 values; 8, 4: integer codes with one scale per `group` weights of a row. */
  bits: 32 | 8 | 4;
  group: number;
  /** Row length with padding (a multiple of `group`). */
  row: number;
  /** Codes (or f32 values), as in the file: int4 is offset by 8, two per byte, low nibble first. */
  data: Uint8Array;
  /** Scales: f16 (`scale16`) or f32. */
  scales: Uint8Array;
  scale16: boolean;
  /** The tensor's bytes in the file from the dimension count on (before alignment). */
  head: Uint8Array;
}

export interface Tzf {
  version: number;
  cfg: Map<string, number>;
  text: Map<string, string>;
  tensors: Map<string, Tensor>;
  /** The vocabulary section, as in the file. */
  pieces: Uint8Array;
}

const bad = (why: string): never => { throw new Error(`model file: ${why}`); };

export function parseTzf(b: Uint8Array): Tzf {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const td = new TextDecoder();
  let p = 4;
  const skip = (n: number) => { const s = p; p += n; if (p > b.length) bad('truncated'); return s; };
  const u8 = () => dv.getUint8(skip(1));
  const u32 = () => dv.getUint32(skip(4), true);
  const str = () => { const n = dv.getUint16(skip(2), true), s = skip(n); return td.decode(b.subarray(s, p)); };
  const align = () => { p = (p + 3) & ~3; };
  const magic = td.decode(b.subarray(0, 4));
  const version = magic.startsWith('TZF') ? Number(magic[3]) : 0;
  if (!(version >= 2 && version <= 7)) bad(`not a TZF2..TZF7 file (starts with ${JSON.stringify(magic)})`);
  const cfg = new Map<string, number>(), text = new Map<string, string>(), tensors = new Map<string, Tensor>();
  for (let n = u32(); n > 0; n--) { const k = str(); cfg.set(k, dv.getInt32(skip(4), true)); }
  if (version >= 3) for (let n = u32(); n > 0; n--) { const k = str(); text.set(k, str()); }
  for (let n = u32(); n > 0; n--) {
    const name = str(), h0 = p;
    const int = u8() === 1, dims = Array.from({ length: u8() }, u32), count = dims.reduce((a, d) => a * d, 1);
    if (!int) {
      const head = b.subarray(h0, p);
      align();
      const s = skip(count * 4);
      tensors.set(name, { name, dims, bits: 32, group: 0, row: count / (dims[0] || 1), data: b.subarray(s, p), scales: b.subarray(p, p), scale16: false, head });
      continue;
    }
    const bits = u8(), group = u32(), st = u8(), head = b.subarray(h0, p);
    if (!count || !group || (bits !== 4 && bits !== 8)) bad(`bad header of tensor ${name}`);
    align();
    const row = Math.ceil(count / dims[0]! / group) * group, total = row * dims[0]!;
    const s = skip(bits === 8 ? total : Math.ceil(total / 2)), data = b.subarray(s, p);
    align();
    const q = skip((total / group) * (st === 1 ? 2 : 4));
    tensors.set(name, { name, dims, bits: bits as 4 | 8, group, row, data, scales: b.subarray(q, p), scale16: st === 1, head });
  }
  return { version, cfg, text, tensors, pieces: b.subarray(p) };
}

const isEncoder = (name: string) => name.startsWith('encoder.') || name.startsWith('encoder_embed.');

/** The model file without its encoder, with settings that tell the core where the encoder is (`ext_encoder`). */
export function withoutEncoder(m: Tzf, d0: number, encDim: number): Uint8Array<ArrayBuffer> {
  const te = new TextEncoder();
  const keep = [...m.tensors.values()].filter((t) => !isEncoder(t.name));
  let size = 1024 + m.pieces.length;
  for (const k of m.cfg.keys()) size += k.length * 3 + 6;
  for (const [k, v] of m.text) size += (k.length + v.length) * 3 + 4;
  for (const t of keep) size += t.name.length * 3 + t.head.length + t.data.length + t.scales.length + 16;
  const out = new Uint8Array(size), dv = new DataView(out.buffer);
  let p = 0;
  const raw = (b: Uint8Array) => { out.set(b, p); p += b.length; };
  const u32 = (v: number) => { dv.setUint32(p, v, true); p += 4; };
  const str = (s: string) => { const b = te.encode(s); dv.setUint16(p, b.length, true); p += 2; raw(b); };
  const align = () => { p = (p + 3) & ~3; };
  raw(te.encode(`TZF${m.version}`));
  const cfg = new Map([...m.cfg, ['ext_encoder', 1], ['ext_d0', d0], ['ext_enc_dim', encDim]]);
  u32(cfg.size);
  for (const [k, v] of cfg) { str(k); dv.setInt32(p, v, true); p += 4; }
  if (m.version >= 3) { u32(m.text.size); for (const [k, v] of m.text) { str(k); str(v); } }
  u32(keep.length);
  for (const t of keep) { str(t.name); raw(t.head); align(); raw(t.data); if (t.bits !== 32) { align(); raw(t.scales); } }
  raw(m.pieces);
  return out.slice(0, p);
}

function f16(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  return e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
}

export function scaleValues(t: Tensor): Float32Array<ArrayBuffer> {
  const dv = new DataView(t.scales.buffer, t.scales.byteOffset, t.scales.byteLength);
  return Float32Array.from({ length: t.scales.length / (t.scale16 ? 2 : 4) }, (_, i) => (t.scale16 ? f16(dv.getUint16(i * 2, true)) : dv.getFloat32(i * 4, true)));
}

/** All values as f32 (padding dropped). */
export function toF32(t: Tensor): Float32Array<ArrayBuffer> {
  if (t.bits === 32) return new Float32Array(t.data.slice().buffer);
  const n = t.dims[0]!, k = t.dims.slice(1).reduce((a, d) => a * d, 1), s = scaleValues(t), out = new Float32Array(n * k);
  const perRow = t.row / t.group;
  for (let r = 0, o = 0; r < n; r++) {
    for (let c = 0; c < k; c++, o++) {
      const i = r * t.row + c;
      const q = t.bits === 8 ? (t.data[i]! << 24) >> 24 : (i & 1 ? t.data[i >> 1]! >> 4 : t.data[i >> 1]! & 15) - 8;
      out[o] = q * s[r * perRow + Math.floor(c / t.group)]!;
    }
  }
  return out;
}
