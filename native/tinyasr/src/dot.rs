//! int8 weights x few rows of f32 activations for WebAssembly SIMD, with the activations at 16-bit precision: one
//! `i32x4.dot_i16x8_s` does eight products, where f32 needs the weights widened to f32 and does four. The sums are
//! exact; only the activations are rounded, to 1/32767 of their row's largest.
#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#![allow(unsafe_code)]

use alloc::vec::Vec;
use core::arch::wasm32::*;

const NR: usize = 16;
/// k x 32767 x 128 must fit an i32.
pub const MAX_K: usize = 512;

/// Output panels jp0..jp1 of m rows of `a` (k each) into `o` (m x (jp1 - jp0) * 16). `q`: panels of k x 16, inputs in
/// pairs; `s`: a scale per output.
#[allow(clippy::too_many_arguments)]
pub fn panels(q: &[i8], s: &[f32], a: &[f32], m: usize, n: usize, k: usize, bias: Option<&[f32]>, jp0: usize, jp1: usize, o: &mut [f32]) {
    let w = (jp1 - jp0) * NR;
    assert!(k % 2 == 0 && k <= MAX_K && a.len() >= m * k && o.len() >= m * w && q.len() >= jp1 * k * NR && s.len() >= jp1 * NR);
    // rows as i16, two values to an i32
    let mut act = vec![0i32; m * k / 2];
    let steps: Vec<f32> = act.chunks_exact_mut(k / 2).zip(a.chunks_exact(k)).map(|(q, a)| quantize(a, q)).collect();
    for jp in jp0..jp1 {
        let j0 = jp * NR;
        let mut b = [0f32; NR];
        if let Some(v) = bias {
            let cols = NR.min(n - j0);
            b[..cols].copy_from_slice(&v[j0..j0 + cols]);
        }
        let panel = &q[j0 * k..(j0 + NR) * k];
        for half in 0..2 {
            let mut i = 0;
            while i < m {
                let r = (m - i).min(4);
                let x = &act[i * k / 2..(i + r) * k / 2];
                match r {
                    4 => sums::<4>(panel, x, k, half, &s[j0..], &b, &steps[i..], &mut o[i * w + j0 - jp0 * NR..], w),
                    3 => sums::<3>(panel, x, k, half, &s[j0..], &b, &steps[i..], &mut o[i * w + j0 - jp0 * NR..], w),
                    2 => sums::<2>(panel, x, k, half, &s[j0..], &b, &steps[i..], &mut o[i * w + j0 - jp0 * NR..], w),
                    _ => sums::<1>(panel, x, k, half, &s[j0..], &b, &steps[i..], &mut o[i * w + j0 - jp0 * NR..], w),
                }
                i += r;
            }
        }
    }
}

/// a -> round(a / step); returns the step.
fn quantize(a: &[f32], q: &mut [i32]) -> f32 {
    let max = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    if !(max > 0.0 && max.is_finite()) {
        return 0.0;
    }
    let inv = f32x4_splat(32767.0 / max);
    let mut i = 0;
    while i + 8 <= a.len() {
        // SAFETY: 8 values of a, 4 of q (asserted by the bounds of the loop: q has a.len() / 2).
        unsafe {
            let p = a.as_ptr().add(i);
            let (x, y) = (f32x4_mul(v128_load(p as *const v128), inv), f32x4_mul(v128_load(p.add(4) as *const v128), inv));
            v128_store(q[i / 2..i / 2 + 4].as_mut_ptr() as *mut v128, i16x8_narrow_i32x4(i32x4_trunc_sat_f32x4(f32x4_nearest(x)), i32x4_trunc_sat_f32x4(f32x4_nearest(y))));
        }
        i += 8;
    }
    while i < a.len() {
        let r = |v: f32| ((v * (32767.0 / max)).round() as i32).clamp(-32767, 32767);
        q[i / 2] = (r(a[i]) & 0xffff) | (r(a[i + 1]) << 16);
        i += 2;
    }
    max / 32767.0
}

/// R rows x 8 outputs (`half` of a panel).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sums<const R: usize>(panel: &[i8], x: &[i32], k: usize, half: usize, s: &[f32], b: &[f32; NR], steps: &[f32], o: &mut [f32], stride: usize) {
    let (h, c0) = (k / 2, half * 8);
    assert!(panel.len() >= k * NR && x.len() >= R * h && s.len() >= NR && steps.len() >= R && half < 2 && o.len() >= (R - 1) * stride + c0 + 8);
    // SAFETY: SIMD is enabled; all reads and writes are inside the slices (asserted).
    unsafe {
        let (mut lo, mut hi) = ([i32x4_splat(0); R], [i32x4_splat(0); R]);
        let (mut w, x) = (panel.as_ptr().add(2 * c0), x.as_ptr());
        for p in 0..h {
            let (w0, w1) = (i16x8_load_extend_i8x8(w), i16x8_load_extend_i8x8(w.add(8)));
            for r in 0..R {
                let v = v128_load32_splat(x.add(r * h + p) as *const u32);
                lo[r] = i32x4_add(lo[r], i32x4_dot_i16x8(w0, v));
                hi[r] = i32x4_add(hi[r], i32x4_dot_i16x8(w1, v));
            }
            w = w.add(2 * NR);
        }
        let (s0, s1) = (v128_load(s.as_ptr().add(c0) as *const v128), v128_load(s.as_ptr().add(c0 + 4) as *const v128));
        let (b0, b1) = (v128_load(b.as_ptr().add(c0) as *const v128), v128_load(b.as_ptr().add(c0 + 4) as *const v128));
        for r in 0..R {
            let (st, out) = (f32x4_splat(steps[r]), o.as_mut_ptr().add(r * stride + c0));
            v128_store(out as *mut v128, f32x4_add(b0, f32x4_mul(f32x4_convert_i32x4(lo[r]), f32x4_mul(s0, st))));
            v128_store(out.add(4) as *mut v128, f32x4_add(b1, f32x4_mul(f32x4_convert_i32x4(hi[r]), f32x4_mul(s1, st))));
        }
    }
}

/// One or two rows of int8 activations x a panel of 8 outputs of an int4 / int8 `Quant` (its pair layout), as
/// `kernels::wasm::tile` does for one row pair, with the same integer sums and float operations, so the same bits. A
/// second row of zeros (a decoder step has one row) costs nothing here.
///
/// # Safety
/// As for `kernels::wasm::tile` with one row pair: `a` holds 2 x k values, `sa` k / g x 4 scales, `w` and `sw` a panel;
/// g is a multiple of 16.
#[cfg(not(target_feature = "relaxed-simd"))] // the relaxed kernel has its own dot product
pub unsafe fn tile<const INT4: bool>(a: *const i8, sa: *const f32, w: *const u8, sw: *const f32, k: usize, g: usize, t: &mut [[f32; 4]; 4]) {
    let ng = k / g;
    // SAFETY: the caller's contract; a scale of 0 means a row (group) of zeros.
    unsafe {
        if (0..ng).all(|c| *sa.add(c * 4 + 2) == 0.0) {
            rows::<1, INT4>(a, sa, w, sw, ng, g, t);
        } else {
            rows::<2, INT4>(a, sa, w, sw, ng, g, t);
        }
    }
}

#[cfg(not(target_feature = "relaxed-simd"))] // the relaxed kernel has its own dot product
#[inline(always)]
unsafe fn rows<const R: usize, const INT4: bool>(a: *const i8, sa: *const f32, w: *const u8, sw: *const f32, ng: usize, g: usize, t: &mut [[f32; 4]; 4]) {
    let high = i8x16_splat(0xf0u8 as i8);
    // SAFETY: as above.
    unsafe {
        for half in 0..2 {
            let w = w.add(32 * half);
            let mut f = [f32x4_splat(0.0); R]; // outputs 4 * half ..
            for c in 0..ng {
                let mut s = [[i32x4_splat(0); 4]; R];
                let mut kk = c * g;
                while kk < (c + 1) * g {
                    for step in 0..2 {
                        let x: [v128; R] = core::array::from_fn(|r| i16x8_load_extend_i8x8(a.add((kk + 8 * step) * 2 + 8 * r)));
                        for pair in 0..2 {
                            let (w0, w1) = if INT4 {
                                // codes in the upper half of each byte: 16 times their value (the scales are for that)
                                let v = v128_load(w.add(kk * 4 + 16 * pair) as *const v128);
                                let v = if step == 0 { i8x16_shl(v, 4) } else { v128_and(v, high) };
                                (i16x8_extend_low_i8x16(v), i16x8_extend_high_i8x16(v))
                            } else {
                                let p = w.add(kk * 8 + 64 * step + 16 * pair) as *const i8;
                                (i16x8_load_extend_i8x8(p), i16x8_load_extend_i8x8(p.add(8)))
                            };
                            for r in 0..R {
                                s[r][2 * pair] = i32x4_add(s[r][2 * pair], i32x4_dot_i16x8(x[r], w0));
                                s[r][2 * pair + 1] = i32x4_add(s[r][2 * pair + 1], i32x4_dot_i16x8(x[r], w1));
                            }
                        }
                    }
                    kk += 16;
                }
                let sc = v128_load(sw.add(c * 8 + 4 * half) as *const v128);
                for r in 0..R {
                    let [p, q, u, v] = s[r];
                    let (pq0, pq1) = (i32x4_shuffle::<0, 4, 1, 5>(p, q), i32x4_shuffle::<2, 6, 3, 7>(p, q));
                    let (uv0, uv1) = (i32x4_shuffle::<0, 4, 1, 5>(u, v), i32x4_shuffle::<2, 6, 3, 7>(u, v));
                    let (pq, uv) = (i32x4_add(pq0, pq1), i32x4_add(uv0, uv1));
                    let sum = i32x4_add(i64x2_shuffle::<0, 2>(pq, uv), i64x2_shuffle::<1, 3>(pq, uv));
                    f[r] = f32x4_add(f[r], f32x4_mul(f32x4_convert_i32x4(sum), f32x4_mul(f32x4_splat(*sa.add(c * 4 + 2 * r)), sc)));
                }
            }
            // lanes of a pair of outputs: row 0 (o, o + 1), row 1 (o, o + 1)
            let z = if R == 2 { f[R - 1] } else { f32x4_splat(0.0) };
            v128_store(t[2 * half].as_mut_ptr() as *mut v128, i64x2_shuffle::<0, 2>(f[0], z));
            v128_store(t[2 * half + 1].as_mut_ptr() as *mut v128, i64x2_shuffle::<1, 3>(f[0], z));
        }
    }
}
