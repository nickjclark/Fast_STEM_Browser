//! The basic numerical kernels. All work on row-major f32 images, run on the calling rayon
//! pool and treat image edges as mirrored (scipy's "reflect" mode: d c b a | a b c d | d c b a).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use super::{Cancelled, Stop};

pub(crate) type Res<T> = Result<T, Cancelled>;

/// Compile a loop for AVX-512 and AVX2 as well as the baseline, chosen when it runs.
macro_rules! multiversion {
    ($(#[$m:meta])* $v:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $body:block) => {
        $(#[$m])*
        #[inline]
        #[allow(clippy::too_many_arguments)]
        $v fn $name($($a: $t),*) {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn imp($($a: $t),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn v512($($a: $t),*) { imp($($a),*) }
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn v256($($a: $t),*) { imp($($a),*) }
                if std::arch::is_x86_feature_detected!("avx512f") {
                    return unsafe { v512($($a),*) };
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    return unsafe { v256($($a),*) };
                }
            }
            imp($($a),*)
        }
    };
}
pub(crate) use multiversion;

/// Index `i` mirrored into 0..n (half-sample symmetric).
#[inline]
pub fn reflect(i: isize, n: usize) -> usize {
    let p = 2 * n as isize;
    let m = i.rem_euclid(p);
    if m < n as isize { m as usize } else { (p - 1 - m) as usize }
}

/// Copy row `src` into `t` with `r` mirrored samples on each side.
pub(crate) fn pad_row(src: &[f32], t: &mut [f32], r: usize) {
    let n = src.len();
    t[r..r + n].copy_from_slice(src);
    for i in 0..r {
        t[r - 1 - i] = src[reflect(-(i as isize) - 1, n)];
        t[r + n + i] = src[reflect((n + i) as isize, n)];
    }
}

// ---------------------------------------------------------------- Gaussian

/// One half of scipy's Gaussian kernel (truncate = 4): weights for offsets 0..=radius.
pub fn gaussian_half(sigma: f64) -> Vec<f64> {
    let r = (4.0 * sigma + 0.5) as usize;
    let k: Vec<f64> = (0..=r).map(|i| (-0.5 * (i * i) as f64 / (sigma * sigma)).exp()).collect();
    let sum = k[0] + 2.0 * k[1..].iter().sum::<f64>();
    k.into_iter().map(|v| v / sum).collect()
}

multiversion! {
    fn add_pair(out: &mut [f32], a: &[f32], b: &[f32], k: f32) {
        for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
            *o += k * (*x + *y);
        }
    }
}

multiversion! {
    fn scale_into(out: &mut [f32], a: &[f32], k: f32) {
        for (o, x) in out.iter_mut().zip(a) {
            *o = k * *x;
        }
    }
}

/// Above this radius the Gaussian is applied through the DCT, whose cost does not depend on it.
const GAUSS_DIRECT_MAX: usize = 48;

/// Whether a blur of this width goes through the DCT, where one bad pixel reaches every output
/// pixel. Narrower blurs only spread it over their own width.
pub fn gaussian_is_global(sigma: f64) -> bool {
    sigma > 0.0 && (4.0 * sigma + 0.5) as usize > GAUSS_DIRECT_MAX
}

/// Same result as `scipy.ndimage.gaussian_filter(img, sigma, mode="reflect", truncate=4)`.
pub fn gaussian(src: &[f32], w: usize, h: usize, sigma: f64, stop: &Stop) -> Res<Vec<f32>> {
    if sigma <= 0.0 {
        return Ok(src.to_vec());
    }
    let half = gaussian_half(sigma);
    let r = half.len() - 1;
    if r == 0 {
        return Ok(src.to_vec());
    }
    if r > GAUSS_DIRECT_MAX {
        return gaussian_dct(src, w, h, &half, stop);
    }
    let k: Vec<f32> = half.iter().map(|v| *v as f32).collect();
    let mut a = vec![0f32; w * h];
    a.par_chunks_mut(w).enumerate().try_for_each_init(
        || vec![0f32; w + 2 * r],
        |t, (y, o)| {
            stop.check()?;
            pad_row(&src[y * w..(y + 1) * w], t, r);
            scale_into(o, &t[r..r + w], k[0]);
            for j in 1..=r {
                add_pair(o, &t[r - j..r - j + w], &t[r + j..r + j + w], k[j]);
            }
            Ok::<(), Cancelled>(())
        },
    )?;
    let mut out = vec![0f32; w * h];
    let ar = &a;
    out.par_chunks_mut(w).enumerate().try_for_each(|(y, o)| {
        stop.check()?;
        scale_into(o, &ar[y * w..(y + 1) * w], k[0]);
        for j in 1..=r {
            let u = reflect(y as isize - j as isize, h);
            let d = reflect((y + j) as isize, h);
            add_pair(o, &ar[u * w..(u + 1) * w], &ar[d * w..(d + 1) * w], k[j]);
        }
        Ok::<(), Cancelled>(())
    })?;
    Ok(out)
}

/// Response of a symmetric kernel to each DCT frequency of a length-`n` axis. With mirrored
/// edges, convolving is exactly a multiplication by this.
fn kernel_response(half: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .into_par_iter()
        .map(|k| {
            let th = std::f64::consts::PI * k as f64 / n as f64;
            // cos(j th) by recurrence.
            let (mut c0, mut c1) = (1.0f64, th.cos());
            let step = 2.0 * c1;
            let mut s = half[0];
            for v in &half[1..] {
                s += 2.0 * v * c1;
                let c2 = step * c1 - c0;
                c0 = c1;
                c1 = c2;
            }
            s
        })
        .collect()
}

fn gaussian_dct(src: &[f32], w: usize, h: usize, half: &[f64], stop: &Stop) -> Res<Vec<f32>> {
    let mut c = dct2(src, w, h, stop)?;
    let (rx, ry) = (kernel_response(half, w), kernel_response(half, h));
    let ryr = &ry;
    c.par_chunks_mut(h).zip(rx.par_iter()).try_for_each(|(row, gx)| {
        stop.check()?;
        for (v, gy) in row.iter_mut().zip(ryr) {
            *v = (*v as f64 * gx * gy) as f32;
        }
        Ok::<(), Cancelled>(())
    })?;
    idct2(c, w, h, stop)
}

// ---------------------------------------------------------------- window shapes

/// The shape of a filter's window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Square,
    Circle,
    /// Every pixel of a square counts, weighted by a Gaussian (sigma = a quarter of its width).
    Gaussian,
}

impl Shape {
    pub fn from_choice(c: usize) -> Self {
        [Shape::Square, Shape::Circle, Shape::Gaussian][c.min(2)]
    }
}

/// For each row of a window of radius `r`, how far it reaches each side.
fn half_widths(r: usize, shape: Shape) -> Vec<usize> {
    (-(r as isize)..=r as isize)
        .map(|dy| match shape {
            Shape::Circle => (((r * r) as f64 - (dy * dy) as f64).sqrt() + 1e-9) as usize,
            _ => r,
        })
        .collect()
}

// ---------------------------------------------------------------- median

#[inline(always)]
pub(crate) fn lo(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}
#[inline(always)]
pub(crate) fn hi(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
#[inline(always)]
fn med3(a: f32, b: f32, c: f32) -> f32 {
    hi(lo(a, b), lo(hi(a, b), c))
}

multiversion! {
    /// 3 x 3 median of a row: sort each column of three, then the median is the median of
    /// (largest minimum, median of medians, smallest maximum). `a`, `b`, `c` have one mirrored
    /// sample at each end.
    fn median3_row(a: &[f32], b: &[f32], c: &[f32], l: &mut [f32], m: &mut [f32], u: &mut [f32], out: &mut [f32]) {
        let n = a.len();
        for i in 0..n {
            let (x, y, z) = (a[i], b[i], c[i]);
            let (p, q) = (lo(x, y), hi(x, y));
            let (q2, r) = (lo(q, z), hi(q, z));
            l[i] = lo(p, q2);
            m[i] = hi(p, q2);
            u[i] = r;
        }
        let w = out.len();
        let (l, m, u) = (&l[..w + 2], &m[..w + 2], &u[..w + 2]);
        for x in 0..w {
            let mx = hi(hi(l[x], l[x + 1]), l[x + 2]);
            let md = med3(m[x], m[x + 1], m[x + 2]);
            let mn = lo(lo(u[x], u[x + 1]), u[x + 2]);
            out[x] = med3(mx, md, mn);
        }
    }
}

fn median3(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().try_for_each_init(
        || (vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2]),
        |(a, b, c, l, m, u), (y, o)| {
            stop.check()?;
            let up = reflect(y as isize - 1, h);
            let dn = reflect(y as isize + 1, h);
            pad_row(&src[up * w..(up + 1) * w], a, 1);
            pad_row(&src[y * w..(y + 1) * w], b, 1);
            pad_row(&src[dn * w..(dn + 1) * w], c, 1);
            median3_row(a, b, c, l, m, u, o);
            Ok::<(), Cancelled>(())
        },
    )?;
    Ok(out)
}

/// The `k`-th (from 0) set bit of `v`.
#[inline(always)]
fn select_bit<const BMI: bool>(v: u64, k: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if BMI {
        return unsafe { std::arch::x86_64::_pdep_u64(1u64 << k, v) }.trailing_zeros();
    }
    select_bit_broadword(v, k)
}

/// The `k`-th set bit of `v` without BMI2 (Apple silicon, ARM Linux, older x86): each byte's
/// count of set bits by arithmetic, the byte holding the bit found in one step, then a table
/// for the bit within that byte. Clearing bits one at a time took up to 63 steps, each waiting
/// on the last.
#[inline(always)]
fn select_bit_broadword(v: u64, k: u32) -> u32 {
    const L8: u64 = 0x0101_0101_0101_0101;
    const H8: u64 = 0x8080_8080_8080_8080;
    let mut s = v - ((v >> 1) & 0x5555_5555_5555_5555);
    s = (s & 0x3333_3333_3333_3333) + ((s >> 2) & 0x3333_3333_3333_3333);
    s = (s + (s >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    // Byte i: the set bits in bytes 0 to i (at most 64, so the top bit of each byte is free).
    let upto = s.wrapping_mul(L8);
    // The top bit of byte i is set where more than k bits are in bytes 0 to i.
    let more = ((upto | H8) - (k as u64 + 1) * L8) & H8;
    let byte = more.trailing_zeros() >> 3;
    let before = ((upto << 8) >> (8 * byte)) as u32 & 0xFF;
    8 * byte + SELECT_IN_BYTE[(((v >> (8 * byte)) & 0xFF) as usize) * 8 + (k - before) as usize] as u32
}

/// Entry `b * 8 + k`: the position of the k-th set bit of byte b (8 where b has no such bit).
static SELECT_IN_BYTE: [u8; 2048] = {
    let mut t = [8u8; 2048];
    let mut b = 0;
    while b < 256 {
        let (mut k, mut bit) = (0, 0);
        while bit < 8 {
            if b & (1 << bit) != 0 {
                t[b * 8 + k] = bit as u8;
                k += 1;
            }
            bit += 1;
        }
        b += 1;
    }
    t
};

/// Buffers reused between tiles.
#[derive(Default)]
struct MedianTile {
    keys: Vec<u64>,
    tmp: Vec<u64>,
    vals: Vec<f32>,
    ranks: Vec<u16>,
    bits: Vec<u64>,
    cols: Vec<usize>,
    edges: Vec<usize>,
}

/// A value as an integer in `total_cmp`'s order (negative numbers flipped, positive ones' sign
/// set), and back.
#[inline(always)]
fn order_key(v: f32) -> u32 {
    let b = v.to_bits();
    b ^ (((b as i32 >> 31) as u32) | 0x8000_0000)
}
#[inline(always)]
fn from_order_key(k: u32) -> f32 {
    f32::from_bits(if k & 0x8000_0000 != 0 { k ^ 0x8000_0000 } else { !k })
}

/// `(key << 32 | place)` values sorted by their key: a radix sort, 11 bits at a time, a pass left
/// out where every key has the same digit.
fn radix_by_key(a: &mut Vec<u64>, tmp: &mut Vec<u64>) {
    let n = a.len();
    if n < 2 {
        return;
    }
    tmp.resize(n, 0);
    let mut hist = [[0u32; 2048]; 3];
    for &v in a.iter() {
        let k = (v >> 32) as u32;
        hist[0][(k & 2047) as usize] += 1;
        hist[1][((k >> 11) & 2047) as usize] += 1;
        hist[2][(k >> 22) as usize] += 1;
    }
    for (p, h) in hist.iter_mut().enumerate() {
        let shift = 32 + 11 * p as u32;
        if h[(a[0] >> shift) as usize & 2047] as usize == n {
            continue;
        }
        let mut sum = 0u32;
        for c in h.iter_mut() {
            (*c, sum) = (sum, sum + *c);
        }
        for &v in a.iter() {
            let d = (v >> shift) as usize & 2047;
            tmp[h[d] as usize] = v;
            h[d] += 1;
        }
        std::mem::swap(a, tmp);
    }
}

/// A rank leaving the window (`a`) and one entering (`b`); `below` counts the window's ranks in
/// the words before `wp`.
#[inline(always)]
fn swap_ranks(bits: &mut [u64], a: usize, b: usize, wp: usize, below: &mut usize) {
    bits[a >> 6] ^= 1 << (a & 63);
    *below -= ((a >> 6) < wp) as usize;
    bits[b >> 6] ^= 1 << (b & 63);
    *below += ((b >> 6) < wp) as usize;
}

/// The window's `target`-th rank's value, moving `wp` to the word that holds it.
#[inline(always)]
fn middle<const BMI: bool>(bits: &[u64], vals: &[f32], wp: &mut usize, below: &mut usize, target: usize) -> f32 {
    loop {
        if *below > target {
            *wp -= 1;
            *below -= bits[*wp].count_ones() as usize;
        } else {
            let c = bits[*wp].count_ones() as usize;
            if *below + c <= target {
                *below += c;
                *wp += 1;
            } else {
                break;
            }
        }
    }
    vals[*wp * 64 + select_bit::<BMI>(bits[*wp], (target - *below) as u32) as usize]
}

/// Exact median of one tile. The tile and its surroundings are ranked once (a radix sort of
/// `keys`, each pixel's `order_key`), so the window is a bit set of ranks: moving it a pixel flips
/// 2 x (2r + 1) bits, whatever the data type. The window goes along a row, down one, and back
/// along the next, never built again. `out` starts at row `y0` of the image and has rows of `w`.
/// Against sorting each tile by value, building the window afresh for each row and keeping counts
/// per word: radius 5 at 4096 px, 105 to 54 ms; radius 25, 356 to 133 ms (M4 Pro, 14 threads).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn median_tile_impl<const BMI: bool>(keys: &[u32], w: usize, h: usize, r: usize, spans: &[usize], x0: usize, x1: usize, y0: usize, y1: usize, out: &mut [f32], t: &mut MedianTile) {
    let (tw, th) = (x1 - x0, y1 - y0);
    let (rw, rh) = (tw + 2 * r, th + 2 * r);
    let n = rw * rh;
    t.cols.clear();
    t.cols.extend((0..rw).map(|i| reflect(x0 as isize + i as isize - r as isize, w)));
    t.keys.clear();
    let inside = x0 >= r && x0 + rw - r <= w;
    for j in 0..rh {
        let sy = reflect(y0 as isize + j as isize - r as isize, h);
        let row = &keys[sy * w..(sy + 1) * w];
        let base = (j * rw) as u64;
        if inside {
            t.keys.extend(row[x0 - r..x0 - r + rw].iter().enumerate().map(|(i, &k)| ((k as u64) << 32) | (base + i as u64)));
        } else {
            t.keys.extend(t.cols.iter().enumerate().map(|(i, &c)| ((row[c] as u64) << 32) | (base + i as u64)));
        }
    }
    radix_by_key(&mut t.keys, &mut t.tmp);
    t.vals.clear();
    t.vals.extend(t.keys.iter().map(|p| from_order_key((p >> 32) as u32)));
    t.ranks.resize(n, 0);
    for (rank, p) in t.keys.iter().enumerate() {
        t.ranks[(*p as u32) as usize] = rank as u16;
    }
    let nw = n.div_ceil(64);
    t.bits.clear();
    t.bits.resize(nw, 0);
    let target = (spans.iter().map(|s| 2 * s + 1).sum::<usize>() - 1) / 2;
    let (ranks, vals, bits) = (&t.ranks, &t.vals, &mut t.bits);
    // The window at the tile's first pixel.
    for (k, &s) in spans.iter().enumerate() {
        for &q in &ranks[k * rw + r - s..k * rw + r + s + 1] {
            bits[q as usize >> 6] |= 1 << (q & 63);
        }
    }
    let (mut wp, mut below) = (0usize, 0usize);
    let nk = spans.len();
    for oy in 0..th {
        let right = oy % 2 == 0;
        let start = if right { 0 } else { tw - 1 };
        if oy > 0 {
            // Down a row at `start`: each column of the window (as tall as its row is wide; the
            // shapes are symmetric) loses its top and gains a new bottom.
            for (c, &s) in spans.iter().enumerate() {
                let x = start + c;
                swap_ranks(bits, ranks[(oy - 1 + r - s) * rw + x] as usize, ranks[(oy + r + s) * rw + x] as usize, wp, &mut below);
            }
        }
        let row = oy * w + x0;
        out[row + start] = middle::<BMI>(bits, vals, &mut wp, &mut below, target);
        // Each window row's left and right ends with the window at the row's first pixel.
        t.edges.clear();
        t.edges.extend(spans.iter().enumerate().map(|(k, &s)| (oy + k) * rw + r - s));
        t.edges.extend(spans.iter().enumerate().map(|(k, &s)| (oy + k) * rw + r + s));
        let (left, rgt) = t.edges.split_at(nk);
        if right {
            for ox in 1..tw {
                for k in 0..nk {
                    swap_ranks(bits, ranks[left[k] + ox - 1] as usize, ranks[rgt[k] + ox] as usize, wp, &mut below);
                }
                out[row + ox] = middle::<BMI>(bits, vals, &mut wp, &mut below, target);
            }
        } else {
            for ox in (0..tw - 1).rev() {
                for k in 0..nk {
                    swap_ranks(bits, ranks[rgt[k] + ox + 1] as usize, ranks[left[k] + ox] as usize, wp, &mut below);
                }
                out[row + ox] = middle::<BMI>(bits, vals, &mut wp, &mut below, target);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn median_tile_bmi(keys: &[u32], w: usize, h: usize, r: usize, spans: &[usize], x0: usize, x1: usize, y0: usize, y1: usize, out: &mut [f32], t: &mut MedianTile) {
    median_tile_impl::<true>(keys, w, h, r, spans, x0, x1, y0, y1, out, t)
}

/// BMI2 is there and its bit deposit is quick: on AMD before Zen 3 it takes up to a few hundred
/// cycles, against a few for `select_bit_broadword`. On a Ryzen 9 9950X it was 5 to 10 % faster
/// than that (4096 px, radius 5 circle: 43-50 against 55-57 ms).
#[cfg(target_arch = "x86_64")]
fn quick_pdep() -> bool {
    static QUICK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *QUICK.get_or_init(|| {
        if !(std::arch::is_x86_feature_detected!("bmi2") && std::arch::is_x86_feature_detected!("popcnt")) {
            return false;
        }
        let (v, f) = (std::arch::x86_64::__cpuid(0), std::arch::x86_64::__cpuid(1));
        let amd = (v.ebx, v.edx, v.ecx) == (0x6874_7541, 0x6974_6E65, 0x444D_4163); // "AuthenticAMD"
        let family = ((f.eax >> 8) & 0xF) + if (f.eax >> 8) & 0xF == 0xF { (f.eax >> 20) & 0xFF } else { 0 };
        !amd || family >= 0x19
    })
}

/// Same result as `scipy.ndimage.median_filter(img, size=2*r+1, mode="reflect")`.
pub fn median(src: &[f32], w: usize, h: usize, r: usize, stop: &Stop) -> Res<Vec<f32>> {
    median_shaped(src, w, h, r, Shape::Square, stop)
}

/// Median over a square or circular window (same as scipy's `median_filter` with that footprint).
pub fn median_shaped(src: &[f32], w: usize, h: usize, r: usize, shape: Shape, stop: &Stop) -> Res<Vec<f32>> {
    match (r, shape) {
        (0, _) => return Ok(src.to_vec()),
        (1, Shape::Square) => return median3(src, w, h, stop),
        _ => {}
    }
    let spans = half_widths(r, shape);
    let spans = &spans;
    const TILE: usize = 64;
    #[cfg(target_arch = "x86_64")]
    let bmi = quick_pdep();
    // Every pixel's value as an integer in total_cmp's order, once, for the tiles' radix sorts.
    let keys: Vec<u32> = src.par_iter().map(|v| order_key(*v)).collect();
    let keys = &keys;
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(TILE * w).enumerate().try_for_each_init(MedianTile::default, |t, (b, chunk)| {
        let y0 = b * TILE;
        let y1 = (y0 + TILE).min(h);
        let mut x0 = 0;
        while x0 < w {
            stop.check()?;
            let x1 = (x0 + TILE).min(w);
            #[cfg(target_arch = "x86_64")]
            if bmi {
                unsafe { median_tile_bmi(keys, w, h, r, spans, x0, x1, y0, y1, chunk, t) };
                x0 = x1;
                continue;
            }
            median_tile_impl::<false>(keys, w, h, r, spans, x0, x1, y0, y1, chunk, t);
            x0 = x1;
        }
        Ok::<(), Cancelled>(())
    })?;
    Ok(out)
}

/// Same value as `numpy.median`, without sorting everything: count into bins in parallel, then
/// sort only the bins holding the middle.
pub fn np_median(v: &[f32]) -> f32 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    let (r0, r1) = ((n - 1) / 2, n / 2);
    if n < 1 << 16 {
        let mut s = v.to_vec();
        s.sort_unstable_by(f32::total_cmp);
        return ((s[r0] as f64 + s[r1] as f64) / 2.0) as f32;
    }
    let (mn, mx) = v
        .par_chunks(1 << 14)
        .map(|c| c.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (lo(a, x), hi(b, x))))
        .reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |p, q| (lo(p.0, q.0), hi(p.1, q.1)));
    if !(mx > mn) {
        return mn;
    }
    const BINS: usize = 1 << 14;
    let f = (BINS as f64 - 1.0) / (mx as f64 - mn as f64);
    let bin = |x: f32| (((x as f64 - mn as f64) * f) as usize).min(BINS - 1);
    let counts = v
        .par_chunks(1 << 16)
        .fold(
            || vec![0u32; BINS],
            |mut c, s| {
                for &x in s {
                    c[bin(x)] += 1;
                }
                c
            },
        )
        .reduce(
            || vec![0u32; BINS],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    let (mut seen, mut b0, mut before0, mut b1) = (0usize, 0, 0, 0);
    let mut got0 = false;
    for (i, &c) in counts.iter().enumerate() {
        let c = c as usize;
        if !got0 && seen + c > r0 {
            (b0, before0, got0) = (i, seen, true);
        }
        if seen + c > r1 {
            b1 = i;
            break;
        }
        seen += c;
    }
    let mut mid: Vec<f32> = v.par_iter().copied().filter(|&x| (b0..=b1).contains(&bin(x))).collect();
    mid.par_sort_unstable_by(f32::total_cmp);
    ((mid[r0 - before0] as f64 + mid[r1 - before0] as f64) / 2.0) as f32
}

/// If the image holds counts, possibly scaled and offset, its zero level and the size of one
/// count. At least 99% of the pixels must sit on the levels `base + n x unit`. Two levels with
/// a non-zero base can't be told from a flat image with hot pixels, so they don't count.
fn count_levels(src: &[f32]) -> Option<(f64, f64)> {
    let step = (src.len() >> 18).max(1);
    let mut s: Vec<f32> = src.iter().step_by(step).copied().filter(|v| v.is_finite()).collect();
    if s.is_empty() {
        return None;
    }
    s.par_sort_unstable_by(f32::total_cmp);
    let need = (s.len() as f64 * 0.99).ceil() as usize;
    if s.iter().filter(|v| v.fract() == 0.0).count() >= need {
        return Some((s[s.len() / 1000] as f64, 1.0));
    }
    // Levels that recur; hot pixels and continuous data rarely do.
    let mut levels: Vec<f64> = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let j = i + s[i..].partition_point(|v| *v <= s[i]);
        if j - i >= 8 {
            levels.push(s[i] as f64);
        }
        i = j;
    }
    if levels.len() < 2 || (levels.len() == 2 && levels[0] != 0.0) {
        return None;
    }
    let (base, unit) = (levels[0], levels[1] - levels[0]);
    let on = s.iter().filter(|v| {
        let q = (**v as f64 - base) / unit;
        (q - q.round()).abs() < 0.01
    });
    (on.count() >= need).then_some((base, unit))
}

/// The Python app's despike: replace pixels further than `k` x the median deviation from their
/// 3 x 3 median by that median.
/// Local mean and variance over a (2r + 1) square window, edges mirrored: two running sums, along
/// the rows then down the columns, of the values less the image's mean (so the variance doesn't
/// lose its digits to the mean).
/// Each window's mean and variance about it, and the mean variance (the noise at strength 1).
pub struct Moments {
    mean: Vec<f32>,
    var: Vec<f32>,
    noise: f64,
}

/// [`Moments`] of `src` over windows of radius `r`.
pub fn local_moments(src: &[f32], w: usize, h: usize, r: usize, stop: &Stop) -> Res<Moments> {
    let (mean, var, noise) = local_moments_parts(src, w, h, r, stop)?;
    Ok(Moments { mean, var, noise })
}

fn local_moments_parts(src: &[f32], w: usize, h: usize, r: usize, stop: &Stop) -> Res<(Vec<f32>, Vec<f32>, f64)> {
    let m0 = src.par_iter().map(|v| *v as f64).sum::<f64>() / (w * h) as f64;
    let k = 2 * r + 1;
    // Along the rows: sums of x and x^2 over the window.
    let mut s1 = vec![0f32; w * h];
    let mut s2 = vec![0f32; w * h];
    s1.par_chunks_mut(w).zip(s2.par_chunks_mut(w)).enumerate().try_for_each(|(y, (o1, o2))| {
        stop.check()?;
        let row = &src[y * w..(y + 1) * w];
        let at = |i: isize| row[reflect(i, w)] as f64 - m0;
        let (mut a, mut b) = (0f64, 0f64);
        for i in -(r as isize)..=(r as isize) {
            let v = at(i);
            a += v;
            b += v * v;
        }
        for x in 0..w {
            o1[x] = a as f32;
            o2[x] = b as f32;
            let (add, drop) = (at((x + r + 1) as isize), at(x as isize - r as isize));
            a += add - drop;
            b += add * add - drop * drop;
        }
        Ok::<(), Cancelled>(())
    })?;
    // Down the columns, a run of columns per task, sliding over the rows in order.
    const COLS: usize = 64;
    let n = (k * k) as f64;
    let mut mean = vec![0f32; w * h];
    let mut var = vec![0f32; w * h];
    let runs: Vec<(usize, Vec<f32>, Vec<f32>)> = (0..w.div_ceil(COLS))
        .into_par_iter()
        .map(|c| {
            let (x0, x1) = (c * COLS, ((c + 1) * COLS).min(w));
            let cw = x1 - x0;
            let (mut a, mut b) = (vec![0f64; cw], vec![0f64; cw]);
            let row = |y: isize| reflect(y, h) * w;
            for i in -(r as isize)..=(r as isize) {
                let o = row(i);
                for j in 0..cw {
                    a[j] += s1[o + x0 + j] as f64;
                    b[j] += s2[o + x0 + j] as f64;
                }
            }
            let (mut m, mut v) = (vec![0f32; cw * h], vec![0f32; cw * h]);
            for y in 0..h {
                for j in 0..cw {
                    let mu = a[j] / n;
                    m[y * cw + j] = (mu + m0) as f32;
                    v[y * cw + j] = (b[j] / n - mu * mu).max(0.0) as f32;
                }
                let (add, drop) = (row((y + r + 1) as isize), row(y as isize - r as isize));
                for j in 0..cw {
                    a[j] += (s1[add + x0 + j] - s1[drop + x0 + j]) as f64;
                    b[j] += (s2[add + x0 + j] - s2[drop + x0 + j]) as f64;
                }
            }
            (x0, m, v)
        })
        .collect();
    stop.check()?;
    // Back into whole rows, a row per task (on one thread: 15-25 ms at 4096 px).
    mean.par_chunks_mut(w).zip(var.par_chunks_mut(w)).enumerate().for_each(|(y, (mr, vr))| {
        for (x0, m, v) in &runs {
            let cw = m.len() / h;
            mr[*x0..x0 + cw].copy_from_slice(&m[y * cw..(y + 1) * cw]);
            vr[*x0..x0 + cw].copy_from_slice(&v[y * cw..(y + 1) * cw]);
        }
    });
    let noise = var.par_iter().map(|v| *v as f64).sum::<f64>() / (w * h) as f64;
    Ok((mean, var, noise))
}

/// Wiener filtering in the image, as scipy.signal.wiener but with mirrored edges: each pixel moves
/// towards its window's mean by the share of the window's variance that is noise, the noise being
/// `strength` x the mean variance of all windows (scipy's estimate at strength 1). Where the
/// window varies less than the noise, the mean.
pub fn local_wiener(src: &[f32], w: usize, h: usize, r: usize, strength: f64, stop: &Stop) -> Res<Vec<f32>> {
    Ok(local_wiener_with(&local_moments(src, w, h, r, stop)?, src, strength))
}

/// [`local_wiener`] from the windows' moments of the same `src`.
pub fn local_wiener_with(m: &Moments, src: &[f32], strength: f64) -> Vec<f32> {
    let noise = (m.noise * strength) as f32;
    src.par_iter()
        .zip(m.mean.par_iter().zip(m.var.par_iter()))
        .map(|(&x, (&m, &v))| if v > noise { m + (x - m) * (1.0 - noise / v) } else { m })
        .collect()
}

pub fn despike(src: &[f32], w: usize, h: usize, k: f64, stop: &Stop) -> Res<Vec<f32>> {
    despike_shaped(src, w, h, k, 1, Shape::Square, stop)
}

/// Despike against a local median of radius `r` and the given shape.
///
/// In sparse images most pixels equal their local median, so the median deviation is zero and
/// can't set a threshold. Count images therefore also have a floor from counting noise: about
/// the median deviation of Poisson noise at the local median, and never under one count. Other
/// images whose median deviation is zero use the median of the non-zero deviations, unless
/// fewer than 1% of pixels deviate: those are outliers and are replaced.
#[allow(clippy::too_many_arguments)]
pub fn despike_shaped(src: &[f32], w: usize, h: usize, k: f64, r: usize, shape: Shape, stop: &Stop) -> Res<Vec<f32>> {
    Ok(despike_with(&despike_prepare(src, w, h, r, shape, stop)?, src, k))
}

/// What [`despike_shaped`] works out before the threshold comes in: the local median, each
/// pixel's deviation from it, the scale of the deviations and the counting levels.
pub struct DespikePrep {
    med: Vec<f32>,
    dev: Vec<f32>,
    global: f64,
    levels: Option<(f64, f64)>,
}

/// [`DespikePrep`] of `src` over windows of radius `r` and `shape`.
pub fn despike_prepare(src: &[f32], w: usize, h: usize, r: usize, shape: Shape, stop: &Stop) -> Res<DespikePrep> {
    let med = median_shaped(src, w, h, r, shape, stop)?;
    let dev: Vec<f32> = src.par_iter().zip(med.par_iter()).map(|(a, b)| (a - b).abs()).collect();
    stop.check()?;
    let spread = np_median(&dev) as f64;
    let levels = count_levels(src);
    let global = if spread > 0.0 || levels.is_some() {
        spread
    } else {
        let moved: Vec<f32> = dev.par_iter().copied().filter(|d| *d > 0.0).collect();
        if moved.len() * 100 >= dev.len() { np_median(&moved) as f64 } else { 0.0 }
    }
    .max(1e-12);
    stop.check()?;
    Ok(DespikePrep { med, dev, global, levels })
}

/// [`despike_shaped`] at threshold `k`, from its prepared part for the same `src`.
pub fn despike_with(d: &DespikePrep, src: &[f32], k: f64) -> Vec<f32> {
    let (global, levels) = (d.global, d.levels);
    let limit = |m: f32| -> f64 {
        k * match levels {
            Some((base, unit)) => global.max(unit * (0.55 * ((m as f64 - base) / unit).max(1.0).sqrt() + 0.45)),
            None => global,
        }
    };
    src.par_iter().zip(d.med.par_iter()).zip(d.dev.par_iter()).map(|((s, m), d)| if *d as f64 > limit(*m) { *m } else { *s }).collect()
}

// ---------------------------------------------------------------- Sobel

multiversion! {
    fn sobel_row(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32], gain: f32) {
        let w = out.len();
        let (a, b, c) = (&a[..w + 2], &b[..w + 2], &c[..w + 2]);
        for x in 0..w {
            let gx = (a[x + 2] - a[x]) + 2.0 * (b[x + 2] - b[x]) + (c[x + 2] - c[x]);
            let gy = (c[x] - a[x]) + 2.0 * (c[x + 1] - a[x + 1]) + (c[x + 2] - a[x + 2]);
            out[x] = (gx * gx + gy * gy).sqrt() * gain;
        }
    }
}

/// Edge strength, as `numpy.hypot(ndimage.sobel(img, 0), ndimage.sobel(img, 1))`, times `gain`.
pub fn sobel(src: &[f32], w: usize, h: usize, gain: f32, stop: &Stop) -> Res<Vec<f32>> {
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().try_for_each_init(
        || (vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2]),
        |(a, b, c), (y, o)| {
            stop.check()?;
            let up = reflect(y as isize - 1, h);
            let dn = reflect(y as isize + 1, h);
            pad_row(&src[up * w..(up + 1) * w], a, 1);
            pad_row(&src[y * w..(y + 1) * w], b, 1);
            pad_row(&src[dn * w..(dn + 1) * w], c, 1);
            sobel_row(a, b, c, o, gain);
            Ok::<(), Cancelled>(())
        },
    )?;
    Ok(out)
}

// ---------------------------------------------------------------- local entropy

/// Grey levels used for local entropy.
pub const ENTROPY_LEVELS: usize = 256;

/// The 0.1 and 99.9 percentiles of every `step`-th pixel (at most about 2^18 pixels), so that
/// a few hot pixels don't squeeze all the data into a few levels.
pub fn robust_range(src: &[f32]) -> (f32, f32) {
    let step = (src.len() >> 18).max(1);
    let mut s: Vec<f32> = src.iter().step_by(step).copied().filter(|v| v.is_finite()).collect();
    if s.is_empty() {
        return (0.0, 1.0);
    }
    s.par_sort_unstable_by(f32::total_cmp);
    let m = s.len() - 1;
    (s[(m as f64 * 0.001) as usize], s[(m as f64 * 0.999) as usize])
}

/// log2 of a positive, finite, normal `x`, to about 1e-9, in a form the compiler can run several
/// at once: the exponent from the bits, the rest from a short odd series in
/// t = (m - 1) / (m + 1) with the mantissa m moved into [sqrt(1/2), sqrt(2)).
#[inline(always)]
fn log2_fast(x: f64) -> f64 {
    let bits = x.to_bits();
    // The bits of sqrt(1/2): above it the exponent stays, below it m doubles.
    let adj = bits.wrapping_sub(0x3FE6_A09E_667F_3BCD);
    let e = (adj as i64 >> 52) as f64;
    let m = f64::from_bits(bits.wrapping_sub(adj & 0xFFF0_0000_0000_0000));
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let s = t * (2.0 + t2 * (2.0 / 3.0 + t2 * (2.0 / 5.0 + t2 * (2.0 / 7.0 + t2 * (2.0 / 9.0 + t2 * (2.0 / 11.0))))));
    e + s * std::f64::consts::LOG2_E
}

/// Shannon entropy (bits) of the grey levels in a (2r+1)² window around each pixel, after
/// quantising the image's robust range into 256 levels.
pub fn entropy(src: &[f32], w: usize, h: usize, r: usize, stop: &Stop) -> Res<Vec<f32>> {
    entropy_shaped(src, w, h, r, Shape::Square, ENTROPY_LEVELS, stop)
}

/// Local entropy with a choice of window shape and number of grey levels.
pub fn entropy_shaped(src: &[f32], w: usize, h: usize, r: usize, shape: Shape, levels: usize, stop: &Stop) -> Res<Vec<f32>> {
    let (l, u) = robust_range(src);
    let f = if u > l { levels as f32 / (u - l) } else { 0.0 };
    let side = 2 * r + 1;
    let (pw, ph) = (w + 2 * r, h + 2 * r);
    // Quantised image with mirrored margins.
    let mut q = vec![0u8; pw * ph];
    q.par_chunks_mut(pw).enumerate().for_each(|(j, row)| {
        let sy = reflect(j as isize - r as isize, h);
        let s = &src[sy * w..(sy + 1) * w];
        for (i, o) in row.iter_mut().enumerate() {
            let sx = if i >= r && i < r + w { i - r } else { reflect(i as isize - r as isize, w) };
            *o = (((s[sx] - l) * f) as i32).clamp(0, levels as i32 - 1) as u8;
        }
    });
    stop.check()?;
    let q = &q;
    let mut out = vec![0f32; w * h];
    if shape == Shape::Gaussian {
        let sigma = side as f64 / 4.0;
        let g: Vec<f64> = (0..side * side)
            .map(|i| {
                let (dy, dx) = ((i / side) as f64 - r as f64, (i % side) as f64 - r as f64);
                (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp()
            })
            .collect();
        let total: f64 = g.iter().sum();
        // With W the weight of each level and T their total, the entropy is
        // log2 T - (sum of W log2 W) / T.
        let (log_t, inv_t) = (total.log2(), 1.0 / total);
        let g = &g;
        out.par_chunks_mut(w).enumerate().try_for_each_init(
            || (vec![0f64; 256], Vec::with_capacity(256)),
            |(wt, ws): &mut (Vec<f64>, Vec<f64>), (y, o)| {
                stop.check()?;
                for (x, v) in o.iter_mut().enumerate() {
                    // The levels seen, as bits: a test for a level's first time in the window
                    // was a guess the processor lost about half the time.
                    let mut seen = [0u64; 4];
                    for j in 0..side {
                        let row = &q[(y + j) * pw + x..(y + j) * pw + x + side];
                        for (&b, &gw) in row.iter().zip(&g[j * side..(j + 1) * side]) {
                            wt[b as usize] += gw;
                            seen[(b >> 6) as usize] |= 1 << (b & 63);
                        }
                    }
                    ws.clear();
                    for (k, &bits) in seen.iter().enumerate() {
                        let mut m = bits;
                        while m != 0 {
                            let b = k * 64 + m.trailing_zeros() as usize;
                            ws.push(wt[b]);
                            wt[b] = 0.0;
                            m &= m - 1;
                        }
                    }
                    // The logarithms took half the time: these run several at once.
                    let s: f64 = ws.iter().map(|&p| p * log2_fast(p)).sum();
                    *v = (log_t - s * inv_t).max(0.0) as f32;
                }
                Ok::<(), Cancelled>(())
            },
        )?;
        return Ok(out);
    }
    let spans = half_widths(r, shape);
    let n: usize = spans.iter().map(|s| 2 * s + 1).sum();
    let table: Vec<f64> = (0..=n).map(|c| if c == 0 { 0.0 } else { c as f64 * (c as f64).log2() }).collect();
    let (log_n, nf) = ((n as f64).log2(), n as f64);
    let (table, spans) = (&table, &spans);
    out.par_chunks_mut(w).enumerate().try_for_each_init(
        || vec![0u32; levels],
        |counts, (y, o)| {
            stop.check()?;
            counts.fill(0);
            for (k, &s) in spans.iter().enumerate() {
                let j = y + k;
                for &b in &q[j * pw + r - s..j * pw + r + s + 1] {
                    counts[b as usize] += 1;
                }
            }
            let mut e: f64 = counts.iter().map(|&c| table[c as usize]).sum();
            for (x, v) in o.iter_mut().enumerate() {
                if x > 0 {
                    for (k, &s) in spans.iter().enumerate() {
                        let j = y + k;
                        let (a, b) = (q[j * pw + x - 1 + r - s] as usize, q[j * pw + x + r + s] as usize);
                        if a != b {
                            let (ca, cb) = (counts[a] as usize, counts[b] as usize);
                            e += table[ca - 1] - table[ca] + table[cb + 1] - table[cb];
                            counts[a] -= 1;
                            counts[b] += 1;
                        }
                    }
                }
                *v = (log_n - e / nf).max(0.0) as f32;
            }
            Ok::<(), Cancelled>(())
        },
    )?;
    Ok(out)
}

// ---------------------------------------------------------------- DCT

struct Dct {
    n: usize,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    /// exp(-i pi k / 2n)
    tw: Vec<Complex<f32>>,
}

#[derive(Default)]
struct DctBuf {
    v: Vec<f32>,
    spec: Vec<Complex<f32>>,
    s1: Vec<Complex<f32>>,
    s2: Vec<Complex<f32>>,
}

impl Dct {
    fn get(n: usize) -> Arc<Dct> {
        type Plans = (RealFftPlanner<f32>, HashMap<usize, Arc<Dct>>);
        static PLANS: OnceLock<Mutex<Plans>> = OnceLock::new();
        let mut g = PLANS.get_or_init(|| Mutex::new((RealFftPlanner::new(), HashMap::new()))).lock().unwrap();
        if let Some(d) = g.1.get(&n) {
            return d.clone();
        }
        let r2c = g.0.plan_fft_forward(n);
        let c2r = g.0.plan_fft_inverse(n);
        let tw = (0..=n / 2)
            .map(|k| {
                let a = -std::f64::consts::PI * k as f64 / (2.0 * n as f64);
                Complex::new(a.cos() as f32, a.sin() as f32)
            })
            .collect();
        let d = Arc::new(Dct { n, r2c, c2r, tw });
        g.1.insert(n, d.clone());
        d
    }

    fn prepare(&self, b: &mut DctBuf) {
        b.v.resize(self.n, 0.0);
        b.spec.resize(self.n / 2 + 1, Complex::new(0.0, 0.0));
        b.s1.resize(self.r2c.get_scratch_len(), Complex::new(0.0, 0.0));
        b.s2.resize(self.c2r.get_scratch_len(), Complex::new(0.0, 0.0));
    }

    /// DCT-II with scipy's scaling (X[k] = 2 sum x[n] cos(pi k (2n+1) / 2N)), in place.
    fn forward(&self, x: &mut [f32], b: &mut DctBuf) {
        let n = self.n;
        if n == 1 {
            x[0] *= 2.0;
            return;
        }
        for i in 0..n.div_ceil(2) {
            b.v[i] = x[2 * i];
        }
        for i in 0..n / 2 {
            b.v[n - 1 - i] = x[2 * i + 1];
        }
        self.r2c.process_with_scratch(&mut b.v, &mut b.spec, &mut b.s1).expect("fft sizes");
        x[0] = 2.0 * b.spec[0].re;
        for k in 1..=n / 2 {
            let z = self.tw[k] * b.spec[k];
            x[k] = 2.0 * z.re;
            if k != n - k {
                x[n - k] = -2.0 * z.im;
            }
        }
    }

    /// The exact inverse of [`Dct::forward`], in place.
    fn inverse(&self, x: &mut [f32], b: &mut DctBuf) {
        let n = self.n;
        if n == 1 {
            x[0] *= 0.5;
            return;
        }
        b.spec[0] = Complex::new(x[0] * 0.5, 0.0);
        for k in 1..=n / 2 {
            let other = if k == n - k { x[k] } else { x[n - k] };
            let z = Complex::new(x[k] * 0.5, -other * 0.5);
            b.spec[k] = self.tw[k].conj() * z;
        }
        if n % 2 == 0 {
            b.spec[n / 2].im = 0.0;
        }
        self.c2r.process_with_scratch(&mut b.spec, &mut b.v, &mut b.s2).expect("fft sizes");
        let g = 1.0 / n as f32;
        for i in 0..n.div_ceil(2) {
            x[2 * i] = b.v[i] * g;
        }
        for i in 0..n / 2 {
            x[2 * i + 1] = b.v[n - 1 - i] * g;
        }
    }
}

/// Swap rows and columns: `src` has rows of `w`, the result has rows of `h`.
/// `n` copies of `T::default()`, written by every core. `vec![x; n]` writes them on one core
/// unless `x` is a plain zero number: for the FFTs' complex arrays that was a third of each
/// transform's time on many cores.
pub(crate) fn zeros<T: Copy + Default + Send + Sync>(n: usize) -> Vec<T> {
    let mut v = Vec::with_capacity(n);
    v.par_extend(rayon::iter::repeat_n(T::default(), n));
    v
}

pub(crate) fn transpose<T: Copy + Default + Send + Sync>(src: &[T], w: usize, h: usize) -> Vec<T> {
    // A task per 16 columns (70 at 2048 px with an FFT border, against 35 of 32 before), each in
    // tiles of 64 rows, so both what is read and what is written stay in the core's cache.
    const BLOCK: usize = 16;
    const TILE: usize = 64;
    let mut dst = zeros::<T>(w * h);
    dst.par_chunks_mut(BLOCK * h).enumerate().for_each(|(b, chunk)| {
        let (cols, x0) = (chunk.len() / h, b * BLOCK);
        for y0 in (0..h).step_by(TILE) {
            let y1 = (y0 + TILE).min(h);
            for c in 0..cols {
                let out = &mut chunk[c * h + y0..c * h + y1];
                for (k, o) in out.iter_mut().enumerate() {
                    *o = src[(y0 + k) * w + x0 + c];
                }
            }
        }
    });
    dst
}

/// Most threads a 2-D FFT runs on. Its stages wait on memory, and on a 16-core Ryzen 9950X more
/// threads made it slower: a 2250 px FFT took 4.0 ms on 8 threads and 5.2 to 6.7 ms on 32, a
/// 1024 px one 0.7 against 1.9 ms (`fft_speed` in crates/devtools). The cosine transforms (`dct2`) are
/// not run this way: limited to 8 threads, the FFT filter took 24 ms instead of 17 at 2048 px.
const FFT_THREADS: usize = 8;

/// The FFTs' own threads: one set at the filters' priority, and one at the lowest for background
/// work (a video's frames, saving), so that work never holds up the window's own FFTs.
fn fft_pool(lowest: bool) -> Option<&'static rayon::ThreadPool> {
    static POOLS: [OnceLock<Option<rayon::ThreadPool>>; 2] = [OnceLock::new(), OnceLock::new()];
    let level = if lowest { 2 } else { 1 };
    POOLS[lowest as usize]
        .get_or_init(|| {
            // STEM_FFT_THREADS sets another limit, for timing on other computers.
            let most = std::env::var("STEM_FFT_THREADS").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(FFT_THREADS);
            let n = std::thread::available_parallelism().map_or(4, |v| v.get()).min(most);
            rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(move |i| format!("fft{level}-{i}")).start_handler(move |_| crate::background_priority(level)).build().ok()
        })
        .as_ref()
}

/// `f` on the FFT threads of the caller's priority when the caller's pool has more threads than
/// they do. A smaller pool, as when the user limits the threads, keeps its own.
pub(crate) fn on_fft_threads<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match fft_pool(crate::priority_level() >= 2) {
        Some(p) if rayon::current_num_threads() > p.current_num_threads() => p.install(f),
        _ => f(),
    }
}

fn each_row(a: &mut [f32], n: usize, inverse: bool, stop: &Stop) -> Res<()> {
    let d = Dct::get(n);
    a.par_chunks_mut(n).try_for_each_init(
        || {
            let mut b = DctBuf::default();
            d.prepare(&mut b);
            b
        },
        |b, row| {
            stop.check()?;
            if inverse { d.inverse(row, b) } else { d.forward(row, b) }
            Ok::<(), Cancelled>(())
        },
    )
}

/// 2-D DCT-II (same values as `scipy.fft.dctn(img, type=2)`). The result is stored with rows
/// along y: element `kx * h + ky`. A DCT treats the edges as mirrored, so there are no streaks
/// from opposite edges of the image not matching.
pub fn dct2(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    let mut a = src.to_vec();
    each_row(&mut a, w, false, stop)?;
    let mut b = transpose(&a, w, h);
    drop(a);
    each_row(&mut b, h, false, stop)?;
    Ok(b)
}

/// Inverse of [`dct2`].
pub fn idct2(mut c: Vec<f32>, w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    each_row(&mut c, h, true, stop)?;
    let mut a = transpose(&c, h, w);
    drop(c);
    each_row(&mut a, w, true, stop)?;
    Ok(a)
}

// ---------------------------------------------------------------- band-pass

/// Shape of the band-pass response.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BandShape {
    /// Amplitude 1 / sqrt(1 + (f / fc)^(2 order)).
    Butterworth(u32),
    /// Low-pass exp(-ln2 (f / fc)²); high-pass is one minus that; band-pass is the difference
    /// of two low-passes (difference of Gaussians).
    Gaussian,
}

/// Gain of the band-pass at a spatial frequency, in cycles per pixel, for cut-off periods in
/// pixels. Used for the plot; `bandpass` computes the same thing faster for a whole image.
pub fn band_gain(f: f64, fine: Option<f64>, coarse: Option<f64>, shape: BandShape) -> f64 {
    let f2 = f * f;
    match shape {
        BandShape::Butterworth(n) => {
            let low = fine.map_or(1.0, |d| 1.0 / (1.0 + (f2 * d * d).powi(n as i32)).sqrt());
            let high = coarse.map_or(1.0, |d| if f2 > 0.0 { 1.0 / (1.0 + (1.0 / (f2 * d * d)).powi(n as i32)).sqrt() } else { 0.0 });
            low * high
        }
        BandShape::Gaussian => {
            let l2 = std::f64::consts::LN_2;
            (fine.map_or(1.0, |d| (-l2 * f2 * d * d).exp()) - coarse.map_or(0.0, |d| (-l2 * f2 * d * d).exp())).max(0.0)
        }
    }
}

/// Squared frequency (cycles per pixel) of each DCT index along an axis of length `n`.
fn freq2(n: usize) -> Vec<f64> {
    (0..n).map(|k| (k as f64 / (2.0 * n as f64)).powi(2)).collect()
}

multiversion! {
    fn butter_row(row: &mut [f32], fy: &[f64], fx: f64, lp: f64, hp: f64, order: i32) {
        for (v, f) in row.iter_mut().zip(fy) {
            let f2 = fx + *f;
            let mut g = 1.0f64;
            if lp > 0.0 {
                let q = f2 * lp;
                let mut p = 1.0;
                for _ in 0..order { p *= q; }
                g /= (1.0 + p).sqrt();
            }
            if hp > 0.0 {
                let q = 1.0 / (f2 * hp);
                let mut p = 1.0;
                for _ in 0..order { p *= q; }
                g /= (1.0 + p).sqrt();
            }
            *v = (*v as f64 * g) as f32;
        }
    }
}

/// Filter by spatial frequency. `fine`: detail finer than this period (pixels) is removed;
/// `coarse`: features coarser than this are removed. Either may be absent (low-pass or
/// high-pass). The response is 1/sqrt(2) (Butterworth) or 1/2 (Gaussian) at a cut-off, and the
/// image mean is always kept. The gain is never negative: if a Gaussian band's cut-offs are
/// crossed, only the mean is left.
pub fn bandpass(src: &[f32], w: usize, h: usize, fine: Option<f64>, coarse: Option<f64>, shape: BandShape, stop: &Stop) -> Res<Vec<f32>> {
    bandpass_from(&dct2(src, w, h, stop)?, w, h, fine, coarse, shape, stop)
}

/// [`bandpass`] from the image's cosine transform (`dct2`), which is left as it is.
pub fn bandpass_from(coef: &[f32], w: usize, h: usize, fine: Option<f64>, coarse: Option<f64>, shape: BandShape, stop: &Stop) -> Res<Vec<f32>> {
    let mut c = vec![0f32; coef.len()];
    let (fx, fy) = (freq2(w), freq2(h));
    let lp = fine.map_or(0.0, |d| d * d);
    let hp = coarse.map_or(0.0, |d| d * d);
    let fyr = &fy;
    c.par_chunks_mut(h).zip(coef.par_chunks(h)).zip(fx.par_iter()).try_for_each(|((row, from), f)| {
        stop.check()?;
        row.copy_from_slice(from);
        match shape {
            BandShape::Butterworth(n) => butter_row(row, fyr, *f, lp, hp, n as i32),
            BandShape::Gaussian => {
                let l2 = std::f64::consts::LN_2;
                for (v, q) in row.iter_mut().zip(fyr) {
                    let f2 = *f + *q;
                    let keep = if lp > 0.0 { (-l2 * f2 * lp).exp() } else { 1.0 };
                    let drop = if hp > 0.0 { (-l2 * f2 * hp).exp() } else { 0.0 };
                    *v = (*v as f64 * (keep - drop).max(0.0)) as f32;
                }
            }
        }
        Ok::<(), Cancelled>(())
    })?;
    c[0] = coef[0];
    idct2(c, w, h, stop)
}

// ---------------------------------------------------------------- polynomial background

/// Solve a linear system by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        let p = (i..n).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs())).unwrap();
        a.swap(i, p);
        b.swap(i, p);
        let d = a[i][i];
        if d.abs() < 1e-300 {
            continue;
        }
        for r in i + 1..n {
            let f = a[r][i] / d;
            if f != 0.0 {
                for c in i..n {
                    a[r][c] -= f * a[i][c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    for i in (0..n).rev() {
        let mut v = b[i];
        for c in i + 1..n {
            v -= a[i][c] * b[c];
        }
        b[i] = if a[i][i].abs() < 1e-300 { 0.0 } else { v / a[i][i] };
    }
    b
}

/// Legendre polynomials P0..=Pn at t in [-1, 1]. They keep the fit well conditioned.
fn legendre(t: f64, n: usize, out: &mut [f64]) {
    out[0] = 1.0;
    if n >= 1 {
        out[1] = t;
    }
    for k in 2..=n {
        out[k] = ((2 * k - 1) as f64 * t * out[k - 1] - (k - 1) as f64 * out[k - 2]) / k as f64;
    }
}

/// Subtract a least-squares polynomial of total degree `order` in x and y, fitted on every
/// s-th pixel with s = max(1, min(h, w) // 128), and add its mean back. Order 1 is the Python
/// app's "flatten".
pub fn flatten_poly(src: &[f32], w: usize, h: usize, order: usize, stop: &Stop) -> Res<Vec<f32>> {
    let s = (w.min(h) / 128).max(1);
    let terms: Vec<(usize, usize)> = (0..=order).flat_map(|i| (0..=order - i).map(move |j| (i, j))).collect();
    let nt = terms.len();
    let coord = |v: usize, n: usize| if n > 1 { 2.0 * v as f64 / (n - 1) as f64 - 1.0 } else { 0.0 };
    let table = |n: usize| -> Vec<f64> {
        let mut t = vec![0f64; n * (order + 1)];
        for (v, c) in t.chunks_mut(order + 1).enumerate() {
            legendre(coord(v, n), order, c);
        }
        t
    };
    let (px, py) = (table(w), table(h));
    let ys: Vec<usize> = (0..h).step_by(s).collect();
    let (ata, atb) = ys
        .par_iter()
        .fold(
            || (vec![0f64; nt * nt], vec![0f64; nt], vec![0f64; nt]),
            |(mut m, mut v, mut b), &y| {
                for x in (0..w).step_by(s) {
                    let val = src[y * w + x] as f64;
                    if !val.is_finite() {
                        continue;
                    }
                    for (t, &(i, j)) in terms.iter().enumerate() {
                        b[t] = px[x * (order + 1) + i] * py[y * (order + 1) + j];
                    }
                    for a in 0..nt {
                        v[a] += b[a] * val;
                        for c in a..nt {
                            m[a * nt + c] += b[a] * b[c];
                        }
                    }
                }
                (m, v, b)
            },
        )
        .map(|(m, v, _)| (m, v))
        .reduce(
            || (vec![0f64; nt * nt], vec![0f64; nt]),
            |(mut m, mut v), (n, u)| {
                m.iter_mut().zip(&n).for_each(|(p, q)| *p += q);
                v.iter_mut().zip(&u).for_each(|(p, q)| *p += q);
                (m, v)
            },
        );
    stop.check()?;
    let mut a = vec![vec![0f64; nt]; nt];
    for i in 0..nt {
        for j in i..nt {
            a[i][j] = ata[i * nt + j];
            a[j][i] = ata[i * nt + j];
        }
    }
    let coef = solve(a, atb);
    let (terms, coef, px, py) = (&terms, &coef, &px, &py);
    let mut out = vec![0f32; w * h];
    let total: f64 = out
        .par_chunks_mut(w)
        .enumerate()
        .map_init(
            || vec![0f64; order + 1],
            |by_x, (y, o)| {
                if stop.stale() {
                    return 0.0;
                }
                by_x.fill(0.0);
                for (t, &(i, j)) in terms.iter().enumerate() {
                    by_x[i] += coef[t] * py[y * (order + 1) + j];
                }
                let mut sum = 0.0;
                for (x, v) in o.iter_mut().enumerate() {
                    let p = &px[x * (order + 1)..(x + 1) * (order + 1)];
                    let fit: f64 = p.iter().zip(by_x.iter()).map(|(a, b)| a * b).sum();
                    let f = fit as f32;
                    sum += f as f64;
                    *v = src[y * w + x] - f;
                }
                sum
            },
        )
        .sum();
    stop.check()?;
    let mean = (total / (w * h) as f64) as f32;
    out.par_iter_mut().for_each(|v| *v += mean);
    Ok(out)
}

/// Subtract a background image and add its mean back.
pub fn subtract_keep_mean(src: &[f32], bg: &[f32]) -> Vec<f32> {
    let mean = (bg.par_iter().map(|v| *v as f64).sum::<f64>() / bg.len().max(1) as f64) as f32;
    src.par_iter().zip(bg.par_iter()).map(|(a, b)| a - b + mean).collect()
}

// ---------------------------------------------------------------- resizing

/// Average blocks of `k` x `k` pixels. The last row and column of blocks may be partial.
/// A small copy of an image for a picture of a filter's work (`small_view`).
pub struct SmallView {
    pub data: Vec<f32>,
    pub w: usize,
    pub h: usize,
    /// Image pixels in one of its pixels.
    pub k: usize,
    /// The central piece of the image it is of, when not the whole image.
    pub piece: Option<[usize; 2]>,
}

/// A copy at most `side` pixels across in which spatial frequencies up to `finest` cycles per
/// pixel survive: the image shrunk as far as they allow, and when that leaves it more than `side`
/// across, a central piece `side` x the shrink across. Shrinking the whole image to `side` lost
/// fine lattices: Strain's maps came out empty and Bragg's outputs flat.
pub fn small_view(src: &[f32], w: usize, h: usize, side: usize, finest: f64) -> SmallView {
    let by_size = w.max(h).div_ceil(side.max(1)).max(1);
    // Kept below the shrunk image's Nyquist frequency (0.5), with room for an aperture.
    let by_freq = if finest > 0.0 && finest.is_finite() { ((0.45 / finest).floor() as usize).max(1) } else { by_size };
    let k = by_size.min(by_freq);
    if k == by_size {
        let (data, sw, sh) = box_down(src, w, h, k);
        return SmallView { data, w: sw, h: sh, k, piece: None };
    }
    let (pw, ph) = ((side * k).min(w), (side * k).min(h));
    let (x0, y0) = ((w - pw) / 2, (h - ph) / 2);
    let mut piece = Vec::with_capacity(pw * ph);
    for y in y0..y0 + ph {
        piece.extend_from_slice(&src[y * w + x0..y * w + x0 + pw]);
    }
    let (data, sw, sh) = box_down(&piece, pw, ph, k);
    SmallView { data, w: sw, h: sh, k, piece: Some([pw, ph]) }
}

pub fn box_down(src: &[f32], w: usize, h: usize, k: usize) -> (Vec<f32>, usize, usize) {
    let (nw, nh) = (w.div_ceil(k), h.div_ceil(k));
    let mut out = vec![0f32; nw * nh];
    out.par_chunks_mut(nw).enumerate().for_each_init(
        || vec![0f32; nw],
        |acc, (j, o)| {
            acc.fill(0.0);
            let (y0, y1) = (j * k, ((j + 1) * k).min(h));
            for y in y0..y1 {
                let row = &src[y * w..(y + 1) * w];
                for (a, c) in acc.iter_mut().zip(row.chunks(k)) {
                    *a += c.iter().sum::<f32>();
                }
            }
            let ny = (y1 - y0) as f32;
            for (x, (v, a)) in o.iter_mut().zip(acc.iter()).enumerate() {
                let nx = (((x + 1) * k).min(w) - x * k) as f32;
                *v = *a / (ny * nx);
            }
        },
    );
    (out, nw, nh)
}

/// Copy the rectangle (x0, y0, cw, ch).
pub fn crop(src: &[f32], w: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<f32> {
    let mut out = vec![0f32; cw * ch];
    out.par_chunks_mut(cw).enumerate().for_each(|(j, o)| {
        let a = (y0 + j) * w + x0;
        o.copy_from_slice(&src[a..a + cw]);
    });
    out
}

#[cfg(test)]
mod median_tests {
    use super::*;

    #[test]
    fn the_broadword_bit_select_finds_every_bit() {
        let mut v = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20000 {
            v ^= v << 13;
            v ^= v >> 7;
            v ^= v << 17;
            // Sparse and dense words as well as even ones.
            for w in [v, v & (v >> 3) & (v >> 5), v | (v << 1) | (v << 2), u64::MAX, 1 << (v % 64)] {
                let mut x = w;
                for k in 0..w.count_ones() {
                    assert_eq!(select_bit_broadword(w, k), x.trailing_zeros(), "{w:#x} bit {k}");
                    x &= x - 1;
                }
            }
        }
    }

    #[test]
    fn median_matches_sorting_each_window() {
        let (w, h) = (75, 70);
        // Many equal values, so ties are covered.
        let src: Vec<f32> = (0..w * h).map(|i| ((i * 7919 + i * i * 31) % 53) as f32).collect();
        for shape in [Shape::Square, Shape::Circle] {
            for r in [1, 2, 3, 6, 25] {
                let got = median_shaped(&src, w, h, r, shape, &Stop::never()).unwrap();
                let spans = half_widths(r, shape);
                for y in 0..h {
                    for x in 0..w {
                        let mut v = Vec::new();
                        for (k, &s) in spans.iter().enumerate() {
                            let sy = reflect(y as isize + k as isize - r as isize, h);
                            for dx in -(s as isize)..=s as isize {
                                v.push(src[sy * w + reflect(x as isize + dx, w)]);
                            }
                        }
                        v.sort_by(f32::total_cmp);
                        assert_eq!(got[y * w + x], v[(v.len() - 1) / 2], "{shape:?} r {r} at ({x}, {y})");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod entropy_tests {
    use super::*;

    #[test]
    fn the_fast_log2_is_within_1e_9_everywhere() {
        let mut x = 1e-300f64;
        while x < 1e300 {
            for k in 0..64 {
                let v = x * (1.0 + k as f64 / 64.0);
                let d = (log2_fast(v) - v.log2()).abs();
                assert!(d < 1e-9, "{v}: {} against {}", log2_fast(v), v.log2());
            }
            x *= 1.7;
        }
        assert_eq!(log2_fast(1.0), 0.0);
        assert!((log2_fast(0.5) + 1.0).abs() < 1e-15);
    }

    #[test]
    fn gaussian_entropy_matches_the_formula_worked_out_directly() {
        let (w, h, r) = (23, 17, 3);
        let src: Vec<f32> = (0..w * h).map(|i| ((i * 7919 + i * i * 31) % 997) as f32).collect();
        let got = entropy_shaped(&src, w, h, r, Shape::Gaussian, 64, &Stop::never()).unwrap();
        let (l, u) = robust_range(&src);
        let f = 64.0 / (u - l);
        let side = 2 * r + 1;
        let sigma = side as f64 / 4.0;
        for y in 0..h {
            for x in 0..w {
                let mut wt = [0f64; 64];
                for dy in -(r as isize)..=r as isize {
                    for dx in -(r as isize)..=r as isize {
                        let (sx, sy) = (reflect(x as isize + dx, w), reflect(y as isize + dy, h));
                        let b = (((src[sy * w + sx] - l) * f) as i32).clamp(0, 63) as usize;
                        wt[b] += (-((dx * dx + dy * dy) as f64) / (2.0 * sigma * sigma)).exp();
                    }
                }
                let t: f64 = wt.iter().sum();
                let e: f64 = wt.iter().filter(|&&v| v > 0.0).map(|&v| -(v / t) * (v / t).log2()).sum();
                assert!((got[y * w + x] as f64 - e).abs() < 2e-6, "({x}, {y}): {} against {e}", got[y * w + x]);
            }
        }
    }
}

#[cfg(test)]
mod fft_pool_tests {
    use super::on_fft_threads;

    #[test]
    fn background_work_gets_the_lowest_fft_threads_and_the_window_the_others() {
        // A pool larger than the FFT pool, so its work moves over.
        let big = rayon::ThreadPoolBuilder::new().num_threads(64).build().unwrap();
        let name = |level: Option<i32>| {
            big.install(|| {
                let (tx, rx) = std::sync::mpsc::channel();
                rayon::scope(|s| {
                    s.spawn(|_| {
                        if let Some(l) = level {
                            crate::background_priority(l);
                        }
                        let n = on_fft_threads(|| std::thread::current().name().map(String::from));
                        tx.send(n).unwrap();
                    })
                });
                rx.recv().unwrap()
            })
        };
        let lowest = name(Some(2)).unwrap_or_default();
        let normal = name(Some(1)).unwrap_or_default();
        assert!(lowest.starts_with("fft2-"), "{lowest}");
        assert!(normal.starts_with("fft1-"), "{normal}");
        // A pool no larger than the FFT pool keeps its own threads.
        let small = rayon::ThreadPoolBuilder::new().num_threads(2).thread_name(|i| format!("own-{i}")).build().unwrap();
        let here = small.install(|| on_fft_threads(|| std::thread::current().name().map(String::from))).unwrap_or_default();
        assert!(here.starts_with("own-"), "{here}");
    }
}