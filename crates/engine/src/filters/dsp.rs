//! The basic numerical kernels. All work on row-major f32 images, run on the calling rayon
//! pool and treat image edges as mirrored (scipy's "reflect" mode: d c b a | a b c d | d c b a).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealToComplex};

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

// ---------------------------------------------------------------- median

#[inline(always)]
pub(crate) fn lo(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}
#[inline(always)]
pub(crate) fn hi(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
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

/// What [`despike_shaped`] works out before the threshold comes in: the local median, each
/// pixel's deviation from it, the scale of the deviations and the counting levels.
pub struct DespikePrep {
    med: Vec<f32>,
    dev: Vec<f32>,
    global: f64,
    levels: Option<(f64, f64)>,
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

// ---------------------------------------------------------------- local entropy

/// Grey levels used for local entropy.
pub const ENTROPY_LEVELS: usize = 256;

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

// ---------------------------------------------------------------- polynomial background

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

mod smooth;
mod median;
mod moments;
mod dct;
mod flatten;
pub use {smooth::*, median::*, moments::*, dct::*, flatten::*};
#[cfg(test)]
mod median_tests;
#[cfg(test)]
mod entropy_tests;
