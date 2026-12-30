// Prints settings and tensors of a .tzf(.gz) model: node scripts/inspect-tzf.mjs model.tzf.gz [--tensors]
import fs from 'node:fs'; import zlib from 'node:zlib';
export function parse(b) {
  let p = 0; const dv = new DataView(b.buffer, b.byteOffset, b.length), td = new TextDecoder();
  const u8 = () => b[p++], u16 = () => (p += 2, dv.getUint16(p - 2, true)), u32 = () => (p += 4, dv.getUint32(p - 4, true)), i32 = () => (p += 4, dv.getInt32(p - 4, true));
  const str = () => { const n = u16(); p += n; return td.decode(b.subarray(p - n, p)); };
  const al = () => { p = (p + 3) & ~3; };
  const magic = td.decode(b.subarray(0, 4)); p = 4; const v = +magic[3];
  const cfg = {}, text = {}, t = [];
  for (let n = u32(); n--;) { const k = str(); cfg[k] = i32(); }
  if (v >= 3) for (let n = u32(); n--;) { const k = str(); text[k] = str(); }
  for (let n = u32(); n--;) {
    const name = str(), int = v >= 2 && u8() === 1, dims = Array.from({ length: u8() }, u32), c = dims.reduce((a, x) => a * x, 1);
    if (!int) { al(); t.push({ name, dims, bits: 32, off: p, bytes: c * 4 }); p += c * 4; continue; }
    const bits = u8(), group = u32(), st = u8(); al();
    const row = Math.ceil(c / dims[0] / group) * group, total = row * dims[0], raw = bits === 8 ? total : Math.ceil(total / 2), off = p; p += raw; al();
    const so = p; p += total / group * (st === 1 ? 2 : 4); t.push({ name, dims, bits, group, row, st, off, so, bytes: raw });
  }
  const pieces = []; for (let n = u32(); n--;) pieces.push(str());
  return { magic, cfg, text, t, pieces };
}
const f = process.argv[2]; let b = fs.readFileSync(f); if (b[0] === 31) b = zlib.gunzipSync(b);
const m = parse(b); console.log(f, b.length, m.magic, JSON.stringify(m.cfg), JSON.stringify(m.text), 'pieces', m.pieces.length, 'tensors', m.t.length);
const h = {}; for (const x of m.t) { const k = x.bits + (x.group ? (x.group === x.row ? '/row' : '/g' + x.group) + '/st' + x.st : ''); (h[k] ??= { n: 0, bytes: 0 }).n++; h[k].bytes += x.bytes; } console.log(h);
if (process.argv[3]) for (const x of m.t) console.log(x.name, x.dims.join('x'), x.bits, x.group ?? '', x.row ?? '', x.bytes);
