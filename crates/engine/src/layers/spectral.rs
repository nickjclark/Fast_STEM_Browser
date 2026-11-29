//! Filters that change the amplitudes of the Fourier transform: ABSF, Wiener and the Bragg
//! peak mask.
//!
//! An image's opposite edges rarely match, which puts a bright cross through its FFT. Before
//! transforming, the image is split into a periodic part and a smooth part (Moisan 2011). Only
//! the periodic part is filtered; the smooth part is added back unchanged.
//!
//! That removes the brightness step at the border but not the mismatch in a crystal lattice. So
//! noise levels and peaks are measured on a tapered copy of the image, and the filter runs on the
//! image with a border around it. In the border, the strongest lattice spots are continued past
//! the edge and everything else is reflected. One filter pass then refines the border, a second
//! gives the result, and the border is cropped off.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use super::dsp::{Res, crop, on_fft_threads, transpose, zeros};
use super::{Cancelled, Stop};

pub(crate) type C = Complex<f32>;

struct Plans {
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
}

fn real_plan(n: usize) -> Arc<Plans> {
    type Store = (RealFftPlanner<f32>, HashMap<usize, Arc<Plans>>);
    static P: OnceLock<Mutex<Store>> = OnceLock::new();
    let mut g = P.get_or_init(|| Mutex::new((RealFftPlanner::new(), HashMap::new()))).lock().unwrap();
    if let Some(p) = g.1.get(&n) {
        return p.clone();
    }
    let p = Arc::new(Plans { r2c: g.0.plan_fft_forward(n), c2r: g.0.plan_fft_inverse(n) });
    g.1.insert(n, p.clone());
    p
}

pub(crate) fn complex_plan(n: usize, inverse: bool) -> Arc<dyn Fft<f32>> {
    type Store = (FftPlanner<f32>, HashMap<(usize, bool), Arc<dyn Fft<f32>>>);
    static P: OnceLock<Mutex<Store>> = OnceLock::new();
    let mut g = P.get_or_init(|| Mutex::new((FftPlanner::new(), HashMap::new()))).lock().unwrap();
    if let Some(p) = g.1.get(&(n, inverse)) {
        return p.clone();
    }
    let p = if inverse { g.0.plan_fft_inverse(n) } else { g.0.plan_fft_forward(n) };
    g.1.insert((n, inverse), p.clone());
    p
}

/// The non-redundant half of a 2-D FFT of a real image, stored as `kx * h + ky` with
/// kx in 0..=w/2 and ky in 0..h (above h/2 meaning negative frequencies).
#[derive(Clone)]
pub struct Spectrum {
    pub nx: usize,
    pub h: usize,
    pub data: Vec<C>,
}

fn columns(a: &mut [C], h: usize, inverse: bool, stop: &Stop) -> Res<()> {
    let f = complex_plan(h, inverse);
    a.par_chunks_mut(h).try_for_each_init(
        || vec![C::new(0.0, 0.0); f.get_inplace_scratch_len()],
        |s, row| {
            stop.check()?;
            f.process_with_scratch(row, s);
            Ok::<(), Cancelled>(())
        },
    )
}

pub fn rfft2(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Spectrum> {
    on_fft_threads(|| rfft2_here(src, w, h, stop))
}

fn rfft2_here(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Spectrum> {
    let nx = w / 2 + 1;
    let p = real_plan(w);
    let mut rows = zeros::<C>(nx * h);
    rows.par_chunks_mut(nx).enumerate().try_for_each_init(
        || (vec![0f32; w], vec![C::new(0.0, 0.0); p.r2c.get_scratch_len()]),
        |(t, s), (y, o)| {
            stop.check()?;
            t.copy_from_slice(&src[y * w..(y + 1) * w]);
            p.r2c.process_with_scratch(t, o, s).expect("fft sizes");
            Ok::<(), Cancelled>(())
        },
    )?;
    let mut data = transpose(&rows, nx, h);
    drop(rows);
    columns(&mut data, h, false, stop)?;
    Ok(Spectrum { nx, h, data })
}

/// As [`rfft2`], for a `w` x `h` image placed in the middle of an `n` x `n` square of zeros. Rows
/// that are all zero are skipped.
pub fn rfft2_padded(src: &[f32], w: usize, h: usize, n: usize, stop: &Stop) -> Res<Spectrum> {
    on_fft_threads(|| rfft2_padded_here(src, w, h, n, stop))
}

fn rfft2_padded_here(src: &[f32], w: usize, h: usize, n: usize, stop: &Stop) -> Res<Spectrum> {
    let nx = n / 2 + 1;
    let (x0, y0) = ((n - w) / 2, (n - h) / 2);
    let p = real_plan(n);
    let mut rows = zeros::<C>(nx * n);
    rows[y0 * nx..(y0 + h) * nx].par_chunks_mut(nx).enumerate().try_for_each_init(
        || (vec![0f32; n], vec![C::new(0.0, 0.0); p.r2c.get_scratch_len()]),
        |(t, s), (y, o)| {
            stop.check()?;
            t.fill(0.0);
            t[x0..x0 + w].copy_from_slice(&src[y * w..(y + 1) * w]);
            p.r2c.process_with_scratch(t, o, s).expect("fft sizes");
            Ok::<(), Cancelled>(())
        },
    )?;
    let mut data = transpose(&rows, nx, n);
    drop(rows);
    columns(&mut data, n, false, stop)?;
    Ok(Spectrum { nx, h: n, data })
}

pub fn irfft2(sp: Spectrum, w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    on_fft_threads(|| irfft2_here(sp, w, h, stop))
}

fn irfft2_here(mut sp: Spectrum, w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    let nx = sp.nx;
    columns(&mut sp.data, h, true, stop)?;
    let mut rows = transpose(&sp.data, h, nx);
    drop(sp);
    let p = real_plan(w);
    let g = 1.0 / (w * h) as f32;
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).zip(rows.par_chunks_mut(nx)).try_for_each_init(
        || vec![C::new(0.0, 0.0); p.c2r.get_scratch_len()],
        |s, (o, r)| {
            stop.check()?;
            r[0].im = 0.0;
            if w % 2 == 0 {
                r[nx - 1].im = 0.0;
            }
            p.c2r.process_with_scratch(r, o, s).expect("fft sizes");
            for v in o.iter_mut() {
                *v *= g;
            }
            Ok::<(), Cancelled>(())
        },
    )?;
    Ok(out)
}

/// Mean power at each spatial frequency, from a Hann-windowed central crop of up to 1024 px, so
/// that the highest frequencies are in it whatever the image size. Returns frequencies in
/// cycles per pixel and log10 of the power.
pub fn radial_power(src: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let n = w.min(h).min(1024);
    if n < 8 {
        return (vec![], vec![]);
    }
    let (x0, y0) = ((w - n) / 2, (h - n) / 2);
    let hann: Vec<f32> = (0..n).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos()) as f32).collect();
    let mean = (0..n).map(|y| src[(y + y0) * w + x0..(y + y0) * w + x0 + n].iter().map(|v| *v as f64).sum::<f64>()).sum::<f64>() / (n * n) as f64;
    let mut c = vec![0f32; n * n];
    c.par_chunks_mut(n).enumerate().for_each(|(y, o)| {
        for (x, v) in o.iter_mut().enumerate() {
            *v = (src[(y + y0) * w + x + x0] - mean as f32) * hann[x] * hann[y];
        }
    });
    let Ok(sp) = rfft2(&c, n, n, &Stop::never()) else { return (vec![], vec![]) };
    let m = n / 2;
    let (mut sum, mut cnt) = (vec![0f64; m + 1], vec![0f64; m + 1]);
    for kx in 0..sp.nx {
        for ky in 0..n {
            let sy = if ky > n / 2 { n - ky } else { ky };
            let r = (((kx * kx + sy * sy) as f64).sqrt() + 0.5) as usize;
            if r <= m {
                sum[r] += sp.data[kx * n + ky].norm_sqr() as f64;
                cnt[r] += 1.0;
            }
        }
    }
    let (mut f, mut p) = (Vec::with_capacity(m), Vec::with_capacity(m));
    for r in 1..=m {
        if cnt[r] > 0.0 {
            f.push(r as f32 / n as f32);
            p.push(((sum[r] / cnt[r]).max(1e-30)).log10() as f32);
        }
    }
    (f, p)
}

/// Periodic-plus-smooth decomposition: returns (periodic, smooth), which add up to `src`.
pub fn periodic_smooth(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<(Vec<f32>, Vec<f32>)> {
    let s = irfft2(smooth_spectrum(src, w, h), w, h, stop)?;
    let p = src.par_iter().zip(s.par_iter()).map(|(a, b)| a - b).collect();
    Ok((p, s))
}

/// The FFT of the smooth part, without a 2-D transform. The smooth part solves a Poisson equation
/// whose source is nonzero only along the edges: d, the jumps from the bottom row to the top, on
/// the top and bottom rows; e, the jumps from the right column to the left, on the side columns.
/// So its spectrum is (D(kx) (1 - e^(2 pi i ky / h)) + E(ky) (1 - e^(2 pi i kx / w))) over
/// 2 cos(2 pi kx / w) + 2 cos(2 pi ky / h) - 4, with D and E their 1-D FFTs; zero at the mean.
/// It took as long as two 2-D FFTs before.
fn smooth_spectrum(src: &[f32], w: usize, h: usize) -> Spectrum {
    let nx = w / 2 + 1;
    let mut d: Vec<f32> = (0..w).map(|x| src[(h - 1) * w + x] - src[x]).collect();
    let mut dk = vec![C::new(0.0, 0.0); nx];
    real_plan(w).r2c.process(&mut d, &mut dk).expect("fft sizes");
    let mut ek: Vec<C> = (0..h).map(|y| C::new(src[y * w + w - 1] - src[y * w], 0.0)).collect();
    complex_plan(h, false).process(&mut ek);
    let turn = |k: usize, n: usize| {
        let a = std::f64::consts::TAU * k as f64 / n as f64;
        (a.cos(), a.sin())
    };
    let wy: Vec<(f64, f64)> = (0..h).map(|k| turn(k, h)).collect();
    let mut data = zeros::<C>(nx * h);
    data.par_chunks_mut(h).enumerate().for_each(|(kx, col)| {
        let (cx, sx) = turn(kx, w);
        let dx = Complex::new(dk[kx].re as f64, dk[kx].im as f64);
        for (ky, z) in col.iter_mut().enumerate() {
            let (cy, sy) = wy[ky];
            let den = 2.0 * cx + 2.0 * cy - 4.0;
            if den.abs() < 1e-12 {
                continue;
            }
            let e = Complex::new(ek[ky].re as f64, ek[ky].im as f64);
            let v = dx * Complex::new(1.0 - cy, -sy) + e * Complex::new(1.0 - cx, -sx);
            *z = C::new((v.re / den) as f32, (v.im / den) as f32);
        }
    });
    Spectrum { nx, h, data }
}

/// Ring of equal spatial frequency for each FFT bin (rings are one bin wide along the longer
/// side of the image), and how many rings there are.
#[derive(Clone, Copy)]
struct Rings {
    ax: f64,
    ay: f64,
    h: usize,
    n: usize,
}

impl Rings {
    fn new(w: usize, h: usize) -> Self {
        let s = w.max(h) as f64;
        Rings { ax: s / w as f64, ay: s / h as f64, h, n: (s * 0.5 * std::f64::consts::SQRT_2) as usize + 3 }
    }
    #[inline]
    fn of(&self, kx: usize, ky: usize) -> usize {
        let sy = if ky > self.h / 2 { self.h - ky } else { ky };
        let (x, y) = (kx as f64 * self.ax, sy as f64 * self.ay);
        ((x * x + y * y).sqrt() + 0.5) as usize
    }
}

/// Bins with kx strictly between 0 and the last column stand for two bins of the full FFT.
#[inline]
fn weight(kx: usize, w: usize) -> f64 {
    if kx == 0 || (w % 2 == 0 && kx == w / 2) { 1.0 } else { 2.0 }
}

/// Mean of `value(z)` in each ring, leaving out bins above `limit[ring]` if given.
fn ring_mean(sp: &Spectrum, w: usize, r: Rings, limit: Option<&[f64]>, value: impl Fn(C) -> f64 + Sync) -> Vec<f64> {
    let (sum, cnt) = sp
        .data
        .par_chunks(sp.h)
        .enumerate()
        .fold(
            || (vec![0f64; r.n], vec![0f64; r.n]),
            |(mut a, mut n), (kx, row)| {
                let g = weight(kx, w);
                for (ky, z) in row.iter().enumerate() {
                    if kx == 0 && ky == 0 {
                        continue;
                    }
                    let q = r.of(kx, ky);
                    let v = value(*z);
                    if limit.is_none_or(|l| v < l[q]) {
                        a[q] += g * v;
                        n[q] += g;
                    }
                }
                (a, n)
            },
        )
        .reduce(
            || (vec![0f64; r.n], vec![0f64; r.n]),
            |(mut a, mut n), (b, m)| {
                for i in 0..r.n {
                    a[i] += b[i];
                    n[i] += m[i];
                }
                (a, n)
            },
        );
    sum.iter().zip(&cnt).map(|(a, n)| if *n > 0.0 { a / n } else { 0.0 }).collect()
}

/// Mean power of the background in each ring, ignoring bright spots: the mean is recomputed
/// twice over the bins below 4 x the current mean. For exponentially distributed noise power
/// the truncated mean is 0.9254 of the true mean, which is corrected for.
fn background_power(sp: &Spectrum, w: usize, r: Rings) -> Vec<f64> {
    let power = |z: C| z.norm_sqr() as f64;
    let mut m = ring_mean(sp, w, r, None, power);
    for _ in 0..2 {
        let limit: Vec<f64> = m.iter().map(|v| 4.0 * v).collect();
        let t = ring_mean(sp, w, r, Some(&limit), power);
        m = t.iter().zip(&m).map(|(a, b)| if *a > 0.0 { a / 0.9254 } else { *b }).collect();
    }
    m
}

/// From the image's spectrum `f` and its smooth part's `s`: the periodic part's spectrum (f - s),
/// every bin but the mean multiplied by `gain(kx, ky, bin)`, the smooth part added back if `keep`,
/// transformed back. One inverse FFT, as the smooth part's spatial copy is never needed.
fn filtered(mut f: Spectrum, s: &Spectrum, keep: bool, w: usize, h: usize, stop: &Stop, gain: impl Fn(usize, usize, C) -> f32 + Sync) -> Res<Vec<f32>> {
    f.data.par_chunks_mut(h).zip(s.data.par_chunks(h)).enumerate().try_for_each(|(kx, (col, sm))| {
        stop.check()?;
        for (ky, (z, b)) in col.iter_mut().zip(sm).enumerate() {
            if kx == 0 && ky == 0 {
                continue;
            }
            let per = *z - *b;
            *z = per * gain(kx, ky, per) + if keep { *b } else { C::new(0.0, 0.0) };
        }
        Ok::<(), Cancelled>(())
    })?;
    irfft2(f, w, h, stop)
}

/// Width of the border added around the image, in pixels.
const EDGE_PAD: usize = 64;
/// At most this many lattice spots are continued into the border.
const EDGE_WAVES: usize = 64;
/// A spot must be this far above the noise in the tapered FFT to be continued into the border.
const EDGE_WAVE_RATIO: f64 = 16.0;

/// Whether `m`'s only factors are 2, 3 and 5, which FFTs handle fastest.
fn smooth(m: usize) -> bool {
    let mut v = m;
    for f in [2, 3, 5] {
        while v % f == 0 {
            v /= f;
        }
    }
    v == 1
}

/// The smallest size at or above `n` with only the factors 2, 3 and 5.
pub(crate) fn fft_size(n: usize) -> usize {
    (n.max(1)..).find(|m| smooth(*m)).unwrap()
}

/// The size at or above `n` whose FFT is quickest, and even, so the real FFT along the rows works
/// on half its length. Each size is counted as m^2 log m, more for the factors that slow it.
///
/// On ARM (Apple silicon) only a power of 2 times 1, 3, 5, 9 or 15 is tried, a third more with a
/// factor besides 2. An M4 Pro, 2 threads, a 2-D FFT forward: 2304 (2^8 3^2) 7.5 ms, 2250 (2 3^2
/// 5^3) 14.8 ms, 2187 (3^7) 16.2 ms; 3200 (2^7 5^2) 21.4 ms, 3840 (2^8 3 5) 23.0 ms, 4096 19.6 ms.
/// More 3s and 5s than these were always slower.
///
/// Elsewhere every even size with only the factors 2, 3 and 5 is tried, 15 % more with 5^3. A
/// Ryzen 9 9950X, 2 threads: 2187 8.1 ms, 2250 9.3, 2304 8.0, 2400 8.6; 3200 17.9, 3240 18.3,
/// 4096 29.2; 4320 33.6, 4500 41.1, 4608 38.0: the time follows the size, and 4096 is not quick.
/// So near the edges a Wiener, ABSF or Bragg result differs slightly between the two kinds.
fn fft_size_even(n: usize) -> usize {
    let n = n.max(2);
    let cost = |m: usize, more: f64| {
        let m = m as f64;
        m * m * m.log2() * more
    };
    let best = |c: Vec<(usize, f64)>| c.into_iter().min_by(|a, b| cost(a.0, a.1).total_cmp(&cost(b.0, b.1))).map_or(2, |(m, _)| m);
    if cfg!(target_arch = "aarch64") {
        best(
            [1usize, 3, 5, 9, 15]
                .into_iter()
                .map(|k| {
                    let mut m = 2 * k;
                    while m < n {
                        m *= 2;
                    }
                    (m, if k == 1 { 1.0 } else { 1.33 })
                })
                .collect(),
        )
    } else {
        // Every size from n to 2n whose factors are 2, 3 and 5; a power of 2 is always among them.
        best((n..=2 * n).filter(|m| m % 2 == 0 && smooth(*m)).map(|m| (m, if m % 125 == 0 { 1.15 } else { 1.0 })).collect())
    }
}

/// Index into `0..n` after reflecting about the image's edges.
#[inline]
fn reflect(i: isize, n: usize) -> usize {
    let m = i.rem_euclid(2 * n as isize) as usize;
    if m < n { m } else { 2 * n - 1 - m }
}

/// The image with its border: `w` x `h` with the image's top-left corner at (x0, y0).
#[derive(Clone, Copy)]
struct Bordered {
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
}

impl Bordered {
    fn new(w: usize, h: usize) -> Self {
        let pad = EDGE_PAD.min(w.min(h) / 2);
        let (bw, bh) = (fft_size_even(w + 2 * pad), fft_size_even(h + 2 * pad));
        Bordered { w: bw, h: bh, x0: (bw - w) / 2, y0: (bh - h) / 2 }
    }

    /// The image with its border filled: the lattice `waves` continue past the edge, and what
    /// they don't explain is reflected.
    fn filled(&self, src: &[f32], w: usize, h: usize, waves: &[Wave]) -> Vec<f32> {
        let tau = std::f64::consts::TAU;
        let phases = |n: usize, o: usize, f: fn(&Wave) -> f64| -> Vec<Vec<C>> {
            waves
                .par_iter()
                .map(|v| {
                    (0..n)
                        .map(|i| {
                            let (s, c) = (tau * f(v) * (i as f64 - o as f64)).sin_cos();
                            C::new(c as f32, s as f32)
                        })
                        .collect()
                })
                .collect()
        };
        let (px, py) = (phases(self.w, self.x0, |v| v.fx), phases(self.h, self.y0, |v| v.fy));
        // The x phases column by column, every wave's together, so the sum over waves at a pixel
        // reads one run of memory: 18 ms instead of 30 at 2048 px on 2 threads. Real and imaginary
        // parts apart, padded with zeros to a multiple of 8 waves, so that sum runs in 8 lanes
        // instead of one chain of adds (38 to 25 ms at 4096 px on 2 threads).
        let nw = (waves.len().div_ceil(8) * 8).max(8);
        let (mut pre, mut pim) = (vec![0f32; self.w * nw], vec![0f32; self.w * nw]);
        pre.par_chunks_mut(nw).zip(pim.par_chunks_mut(nw)).enumerate().for_each(|(x, (a, b))| {
            for (k, p) in px.iter().enumerate() {
                (a[k], b[k]) = (p[x].re, p[x].im);
            }
        });
        let cols: Vec<usize> = (0..self.w).map(|x| reflect(x as isize - self.x0 as isize, w)).collect();
        // Bordered column of the reflected pixel, to look up its wave phases.
        let back: Vec<usize> = cols.iter().map(|c| c + self.x0).collect();
        let mut out = vec![0f32; self.w * self.h];
        out.par_chunks_mut(self.w).enumerate().for_each(|(y, o)| {
            let sy = reflect(y as isize - self.y0 as isize, h);
            let row = &src[sy * w..(sy + 1) * w];
            let inside_row = y >= self.y0 && y < self.y0 + h;
            // This row's and its reflection's wave terms, real and imaginary parts apart.
            let (mut hr, mut hi, mut tr, mut ti) = (vec![0f32; nw], vec![0f32; nw], vec![0f32; nw], vec![0f32; nw]);
            for (k, (v, p)) in waves.iter().zip(&py).enumerate() {
                let (a, b) = (v.c * p[y], v.c * p[sy + self.y0]);
                (hr[k], hi[k], tr[k], ti[k]) = (a.re, a.im, b.re, b.im);
            }
            let (hr, hi, tr, ti) = (hr.as_chunks::<8>().0, hi.as_chunks::<8>().0, tr.as_chunks::<8>().0, ti.as_chunks::<8>().0);
            for (x, v) in o.iter_mut().enumerate() {
                *v = row[cols[x]];
                if inside_row && x >= self.x0 && x < self.x0 + w {
                    continue;
                }
                let (ar, ai) = (pre[x * nw..(x + 1) * nw].as_chunks::<8>().0, pim[x * nw..(x + 1) * nw].as_chunks::<8>().0);
                let (br, bi) = (pre[back[x] * nw..(back[x] + 1) * nw].as_chunks::<8>().0, pim[back[x] * nw..(back[x] + 1) * nw].as_chunks::<8>().0);
                let mut d = [0f32; 8];
                for c in 0..ar.len() {
                    for l in 0..8 {
                        d[l] += hr[c][l] * ar[c][l] - hi[c][l] * ai[c][l] - (tr[c][l] * br[c][l] - ti[c][l] * bi[c][l]);
                    }
                }
                *v += ((d[0] + d[4]) + (d[1] + d[5])) + ((d[2] + d[6]) + (d[3] + d[7]));
            }
        });
        out
    }

    fn put_back(&self, big: &mut [f32], src: &[f32], w: usize) {
        big.par_chunks_mut(self.w).skip(self.y0).zip(src.par_chunks(w)).for_each(|(o, s)| {
            o[self.x0..self.x0 + w].copy_from_slice(s);
        });
    }

    /// [`Bordered::run`] from `prep`: the bordered image's first FFT and smooth part already made.
    fn finish(&self, prep: &FourierPrep, src: &[f32], keep_smooth: bool, stop: &Stop, gain: impl Fn(usize, usize, C) -> f32 + Sync) -> Res<Vec<f32>> {
        let (w, h) = (prep.w, prep.h);
        // Copied on every core: 75 MB at 4096 px.
        let first = Spectrum { nx: prep.first.nx, h: prep.first.h, data: prep.first.data.par_iter().copied().collect() };
        let mut x = filtered(first, &prep.smooth, true, self.w, self.h, stop, &gain)?;
        self.put_back(&mut x, src, w);
        let f = rfft2(&x, self.w, self.h, stop)?;
        let out = filtered(f, &smooth_spectrum(&x, self.w, self.h), keep_smooth, self.w, self.h, stop, &gain)?;
        Ok(crop(&out, self.w, self.x0, self.y0, w, h))
    }

    /// Filter the bordered image with `gain`, refining the border once, and crop it off.
    /// `keep_smooth` restores the smooth part in the result. A mask that keeps only chosen spots
    /// must not: that part holds the background near the edges, which would show as a smear there.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, src: &[f32], w: usize, h: usize, waves: &[Wave], keep_smooth: bool, stop: &Stop, gain: impl Fn(usize, usize, C) -> f32 + Sync) -> Res<Vec<f32>> {
        let pass = |x: &[f32], keep: bool| -> Res<Vec<f32>> {
            let f = rfft2(x, self.w, self.h, stop)?;
            filtered(f, &smooth_spectrum(x, self.w, self.h), keep, self.w, self.h, stop, &gain)
        };
        let mut x = self.filled(src, w, h, waves);
        stop.check()?;
        // A real lattice drifts away from the fitted one, so the border is refined once from the
        // filter's own output. More passes cost time and barely change the result.
        x = pass(&x, true)?;
        self.put_back(&mut x, src, w);
        let out = pass(&x, keep_smooth)?;
        Ok(crop(&out, self.w, self.x0, self.y0, w, h))
    }
}

/// One lattice spot: `Re(c exp(2 pi i (fx x + fy y)))`, with x and y in image pixels.
struct Wave {
    fx: f64,
    fy: f64,
    c: C,
}

/// How far a spot lies from its FFT bin along one axis, from the larger neighbour's amplitude.
/// Exact for a pure wave under a Hann taper.
fn bin_offset(mid: f32, below: f32, above: f32) -> f64 {
    if mid <= 0.0 {
        return 0.0;
    }
    let (n, sign) = if above >= below { (above, 1.0) } else { (below, -1.0) };
    let a = (n / mid) as f64;
    (sign * (2.0 * a - 1.0) / (a + 1.0)).clamp(-0.5, 0.5)
}

/// Response of a Hann taper of `n` samples to a wave `d` bins away from the bin measured.
fn hann_response(n: usize, d: f64) -> Complex<f64> {
    let tau = std::f64::consts::TAU;
    (0..n).fold(Complex::new(0.0, 0.0), |sum, i| {
        let g = 0.5 - 0.5 * (tau * (i as f64 + 0.5) / n as f64).cos();
        let (s, c) = (tau * d * i as f64 / n as f64).sin_cos();
        sum + Complex::new(g * c, g * s)
    })
}

/// The strongest lattice spots of a tapered spectrum, with their exact frequencies and phases.
/// `bg`: its `background_power` on `Rings::new(w, h)`.
fn lattice_waves(sp: &Spectrum, w: usize, h: usize, bg: &[f64]) -> Vec<Wave> {
    let peaks = find_peaks(sp, Rings::new(w, h), EDGE_WAVE_RATIO, bg);
    let at = |kx: isize, ky: isize| -> f32 {
        let (kx, ky) = if kx < 0 { (-kx, -ky) } else { (kx, ky) };
        if kx as usize >= sp.nx {
            return 0.0;
        }
        sp.data[kx as usize * h + ky.rem_euclid(h as isize) as usize].norm()
    };
    peaks
        .iter()
        .take(EDGE_WAVES)
        .map(|&(kx, ky, _)| {
            let (x, y) = (kx as isize, ky);
            let mid = at(x, y);
            let dx = bin_offset(mid, at(x - 1, y), at(x + 1, y));
            let dy = bin_offset(mid, at(x, y - 1), at(x, y + 1));
            let z = sp.data[kx * h + ky.rem_euclid(h as isize) as usize];
            let r = hann_response(w, dx) * hann_response(h, dy);
            let c = Complex::new(z.re as f64, z.im as f64) * 2.0 / r;
            Wave { fx: (kx as f64 + dx) / w as f64, fy: (ky as f64 + dy) / h as f64, c: C::new(c.re as f32, c.im as f32) }
        })
        .collect()
}

/// FFT of the image with its mean removed and a Hann taper applied, so that spots don't leak
/// across the spectrum, and the factor by which the taper lowers the noise power.
fn tapered(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<(Spectrum, f64)> {
    let hann = |n: usize| -> Vec<f32> { (0..n).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * (i as f64 + 0.5) / n as f64).cos()) as f32).collect() };
    let (hx, hy) = (hann(w), hann(h));
    let mean = (src.par_iter().map(|v| *v as f64).sum::<f64>() / (w * h) as f64) as f32;
    let mut c = vec![0f32; w * h];
    c.par_chunks_mut(w).zip(src.par_chunks(w)).zip(hy.par_iter()).for_each(|((o, s), b)| {
        for ((v, a), g) in o.iter_mut().zip(s).zip(&hx) {
            *v = (a - mean) * g * b;
        }
    });
    let power = |g: &[f32]| g.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / g.len() as f64;
    Ok((rfft2(&c, w, h, stop)?, power(&hx) * power(&hy)))
}

/// Noise power in each ring of the bordered image's FFT, from the tapered spectrum of the image.
/// The border is filled with the image's own pixels, reflected, so it carries the same noise per
/// pixel, and the noise power per bin grows with the number of pixels transformed: the image's
/// level is scaled by the bordered area over the image's. Without that, the filters took off a
/// quarter of the noise at 128 px (its border doubles each side) and 88 % at 2048 px.
/// `bg`: the tapered spectrum's `background_power` on `Rings::new(w, h)`, worked out once for
/// this and `lattice_waves` (it was worked out for each, a third of Wiener's time on 2 threads).
fn noise_rings(bg: &[f64], gain: f64, w: usize, h: usize, big: Rings, b: Bordered) -> Vec<f64> {
    let area = (b.w * b.h) as f64 / (w * h) as f64;
    let mut m = bg.to_vec();
    if m.len() > 1 {
        m[0] = m[1];
    }
    let to_image = w.max(h) as f64 / b.w.max(b.h) as f64;
    let last = m.len() - 1;
    (0..big.n)
        .map(|q| {
            let t = q as f64 * to_image;
            let i = (t as usize).min(last);
            let f = t - i as f64;
            (m[i] * (1.0 - f) + m[(i + 1).min(last)] * f) * area / gain
        })
        .collect()
}

/// The FFT by spatial frequency with the noise level ABSF and Wiener measure from it.
pub struct NoiseProfile {
    /// Cycles per pixel.
    pub freq: Vec<f32>,
    /// log10 of the mean power in each ring, spots included.
    pub power: Vec<f32>,
    /// log10 of the noise power: the ring's background, leaving out bright spots.
    pub noise: Vec<f32>,
}

/// Measure the noise as [`absf`] and [`wiener`] do, on the same tapered FFT and in the same units.
pub fn noise_profile(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<NoiseProfile> {
    let r = Rings::new(w, h);
    let (sp, gain) = tapered(src, w, h, stop)?;
    let total = ring_mean(&sp, w, r, None, |z| z.norm_sqr() as f64);
    let noise = background_power(&sp, w, r);
    stop.check()?;
    let side = w.max(h);
    let log = |v: f64| (v / gain).max(1e-30).log10() as f32;
    let rings = 1..=(side / 2).min(r.n - 1);
    Ok(NoiseProfile {
        freq: rings.clone().map(|q| q as f32 / side as f32).collect(),
        power: rings.clone().map(|q| log(total[q])).collect(),
        noise: rings.map(|q| log(noise[q])).collect(),
    })
}

/// What ABSF and Wiener work out before the strength comes in, kept between moves of the
/// Strength slider: the noise level in each ring of the bordered FFT, and the bordered image's
/// first FFT and smooth part. A move at 4096 px then takes 32 ms instead of 78 (M4 Pro, 14
/// threads), with the same result.
pub struct FourierPrep {
    b: Bordered,
    r: Rings,
    /// Each bordered ring's noise power, before the strength.
    noise: Vec<f64>,
    first: Spectrum,
    smooth: Spectrum,
    w: usize,
    h: usize,
}

impl FourierPrep {
    /// The image's width and height.
    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// Memory one for a `w` x `h` image would take.
    pub fn bytes_for(w: usize, h: usize) -> usize {
        let b = Bordered::new(w, h);
        16 * (b.w / 2 + 1) * b.h
    }
}

/// The part of [`absf`] and [`wiener`] that doesn't depend on the strength.
pub fn fourier_prepare(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<FourierPrep> {
    let b = Bordered::new(w, h);
    let r = Rings::new(b.w, b.h);
    let (sp, gain) = tapered(src, w, h, stop)?;
    let power = background_power(&sp, w, Rings::new(w, h));
    let noise = noise_rings(&power, gain, w, h, r, b);
    let waves = lattice_waves(&sp, w, h, &power);
    drop(sp);
    stop.check()?;
    let x = b.filled(src, w, h, &waves);
    stop.check()?;
    let first = rfft2(&x, b.w, b.h, stop)?;
    let smooth = smooth_spectrum(&x, b.w, b.h);
    Ok(FourierPrep { b, r, noise, first, smooth, w, h })
}

/// [`absf`] from its prepared part, for the same `src`.
pub fn absf_with(prep: &FourierPrep, src: &[f32], strength: f64, stop: &Stop) -> Res<Vec<f32>> {
    let bg: Vec<f32> = prep.noise.iter().map(|v| ((std::f64::consts::FRAC_PI_4 * v).sqrt() * strength) as f32).collect();
    let r = prep.r;
    prep.b.finish(prep, src, true, stop, |kx, ky, z| {
        let a = z.norm();
        if a > 0.0 { ((a - bg[r.of(kx, ky)]) / a).max(0.0) } else { 0.0 }
    })
}

/// [`wiener`] from its prepared part, for the same `src`.
pub fn wiener_with(prep: &FourierPrep, src: &[f32], strength: f64, stop: &Stop) -> Res<Vec<f32>> {
    let noise: Vec<f64> = prep.noise.iter().map(|v| v * strength).collect();
    let r = prep.r;
    prep.b.finish(prep, src, true, stop, |kx, ky, z| {
        let pw = z.norm_sqr() as f64;
        if pw > 0.0 { ((pw - noise[r.of(kx, ky)]) / pw).max(0.0) as f32 } else { 0.0 }
    })
}

/// Average background subtraction: subtract `strength` x the mean noise amplitude of each ring
/// from every amplitude (not below zero), keeping the phases. The noise amplitude comes from
/// the ring's background power, which leaves out bright spots: for noise with exponentially
/// distributed power, mean amplitude = sqrt(pi / 4 x mean power).
pub fn absf(src: &[f32], w: usize, h: usize, strength: f64, stop: &Stop) -> Res<Vec<f32>> {
    absf_with(&fourier_prepare(src, w, h, stop)?, src, strength, stop)
}

/// Wiener filter with the noise power taken from the background of each ring:
/// gain = max(P - strength x N, 0) / P.
pub fn wiener(src: &[f32], w: usize, h: usize, strength: f64, stop: &Stop) -> Res<Vec<f32>> {
    wiener_with(&fourier_prepare(src, w, h, stop)?, src, strength, stop)
}

/// Bins closer than this to the centre of the FFT are the image's slow variations.
const CENTRE_RADIUS: f64 = 4.0;
/// At most this many spots are used to continue the lattice into the border.
const LATTICE_MAX_SPOTS: usize = 256;

/// Local maxima of the power spectrum at least `threshold` x the ring's background, as
/// (kx, signed ky, ratio), strongest first and at most [`LATTICE_MAX_SPOTS`]. Used only to fit
/// the lattice that fills the border. It never decides what a filter keeps.
fn find_peaks(sp: &Spectrum, r: Rings, threshold: f64, bg: &[f64]) -> Vec<(usize, isize, f64)> {
    let h = sp.h;
    let d = &sp.data;
    let at = |kx: isize, ky: isize| -> f32 {
        // Outside the stored half, use the conjugate-symmetric bin.
        let (kx, ky) = if kx < 0 { (-kx, -ky) } else { (kx, ky) };
        if kx as usize >= sp.nx {
            return 0.0;
        }
        d[kx as usize * h + ky.rem_euclid(h as isize) as usize].norm_sqr()
    };
    let mut peaks: Vec<(usize, isize, f64)> = (0..sp.nx)
        .into_par_iter()
        .flat_map_iter(|kx| {
            let at = &at;
            let bg = &bg;
            (0..h).filter_map(move |ky| {
                let sy = if ky > h / 2 { ky as isize - h as isize } else { ky as isize };
                // Each conjugate pair once.
                if kx == 0 && sy <= 0 {
                    return None;
                }
                let rad = ((kx as f64 * r.ax).powi(2) + (sy as f64 * r.ay).powi(2)).sqrt();
                if rad < CENTRE_RADIUS {
                    return None;
                }
                let v = d[kx * h + ky].norm_sqr();
                let b = bg[r.of(kx, ky)];
                if b <= 0.0 || (v as f64) < threshold * b {
                    return None;
                }
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if (dx != 0 || dy != 0) && at(kx as isize + dx, sy + dy) > v {
                            return None;
                        }
                    }
                }
                Some((kx, sy, v as f64 / b))
            })
        })
        .collect();
    peaks.par_sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    peaks.truncate(LATTICE_MAX_SPOTS);
    peaks
}

/// The FFT of an image, for placing spots on it by hand.
pub struct SpotMap {
    w: usize,
    h: usize,
    nx: usize,
    rings: Rings,
    power: Vec<f32>,
    background: Vec<f64>,
    /// Bins closer than this to the centre are never a spot.
    centre: f64,
}

impl SpotMap {
    /// From a centred `n` x `n` picture of FFT magnitudes. `centre` is the radius of the central
    /// peak in its pixels.
    pub fn from_magnitude(mag: &[f32], n: usize, centre: f64) -> Self {
        let (nx, half) = (n / 2 + 1, (n / 2) as isize);
        let mut data = zeros::<C>(nx * n);
        data.par_chunks_mut(n).enumerate().for_each(|(kx, col)| {
            for (ky, z) in col.iter_mut().enumerate() {
                let fy = if ky as isize >= n as isize - half { ky as isize - n as isize } else { ky as isize };
                let (px, py) = (kx as isize + half, fy + half);
                if px < n as isize && py >= 0 && py < n as isize {
                    *z = C::new(mag[py as usize * n + px as usize], 0.0);
                }
            }
        });
        let sp = Spectrum { nx, h: n, data };
        let rings = Rings::new(n, n);
        let background = background_power(&sp, n, rings);
        let power = sp.data.par_iter().map(|z| z.norm_sqr()).collect();
        SpotMap { w: n, h: n, nx, rings, power, background, centre }
    }

    pub fn new(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Self> {
        let rings = Rings::new(w, h);
        let (sp, _) = tapered(src, w, h, stop)?;
        let background = background_power(&sp, w, rings);
        stop.check()?;
        let power = sp.data.par_iter().map(|z| z.norm_sqr()).collect();
        Ok(SpotMap { w, h, nx: sp.nx, rings, power, background, centre: CENTRE_RADIUS })
    }

    /// The FFT bin within `reach` bins of (`bx`, `by`) that stands highest above the background
    /// at its own spatial frequency, so that the bright centre of the FFT doesn't pull a click
    /// towards it. Returned as cycles across the image, as the one of its mirror pair with
    /// positive x. `None` if there is no bin there, or only the centre.
    pub fn snap(&self, bx: f64, by: f64, reach: [f64; 2]) -> Option<[f64; 2]> {
        self.snap_with_ratio(bx, by, reach).map(|q| q.0)
    }

    /// As [`SpotMap::snap`], with how many times the background's power the spot is.
    pub fn snap_with_ratio(&self, bx: f64, by: f64, reach: [f64; 2]) -> Option<([f64; 2], f64)> {
        let (rx, ry) = (reach[0].max(1.0), reach[1].max(1.0));
        let (half_x, half_y) = ((self.w / 2) as isize, (self.h / 2) as isize);
        let (x0, x1) = (((bx - rx).ceil() as isize).max(-half_x), ((bx + rx).floor() as isize).min(half_x));
        let (y0, y1) = (((by - ry).ceil() as isize).max(-half_y), ((by + ry).floor() as isize).min(half_y));
        let mut best: Option<(f64, f64, isize, isize)> = None;
        for ky in y0..=y1 {
            for kx in x0..=x1 {
                let t = ((kx as f64 - bx) / rx).powi(2) + ((ky as f64 - by) / ry).powi(2);
                if t > 1.0 {
                    continue;
                }
                let (cx, cy) = if kx < 0 || (kx == 0 && ky < 0) { (-kx, -ky) } else { (kx, ky) };
                if cx as usize >= self.nx {
                    continue;
                }
                let radial = ((cx as f64 * self.rings.ax).powi(2) + (cy as f64 * self.rings.ay).powi(2)).sqrt();
                if radial < self.centre {
                    continue;
                }
                let iy = cy.rem_euclid(self.h as isize) as usize;
                let b = self.background[self.rings.of(cx as usize, iy)];
                if b <= 0.0 {
                    continue;
                }
                let v = self.power[cx as usize * self.h + iy] as f64 / b;
                if best.is_none_or(|q| v > q.0 || (v == q.0 && t < q.1)) {
                    best = Some((v, t, cx, cy));
                }
            }
        }
        best.map(|q| ([q.2 as f64, q.3 as f64], q.0))
    }
}

/// The FFT as a picture: log power of a tapered central square of at most `max` pixels, with zero
/// frequency in the middle. Returns the pixels and the side of the square.
pub fn fft_picture(src: &[f32], w: usize, h: usize, max: usize, stop: &Stop) -> Res<(Vec<f32>, usize)> {
    let n = w.min(h).min(max) & !1;
    if n < 8 {
        return Ok((vec![], 0));
    }
    let c = crop(src, w, (w - n) / 2, (h - n) / 2, n, n);
    let (sp, _) = tapered(&c, n, n, stop)?;
    drop(c);
    let half = (n / 2) as isize;
    let mut out = vec![0f32; n * n];
    out.par_chunks_mut(n).enumerate().for_each(|(py, row)| {
        let fy = py as isize - half;
        for (px, o) in row.iter_mut().enumerate() {
            let fx = px as isize - half;
            let (kx, ky) = if fx < 0 { (-fx, -fy) } else { (fx, fy) };
            let z = sp.data[kx as usize * n + ky.rem_euclid(n as isize) as usize];
            *o = (z.norm_sqr().max(1e-20)).log10();
        }
    });
    Ok((out, n))
}

/// FFT peak mask: keep only soft discs of `radius` FFT bins around the chosen spots and their
/// mirror images, and the image mean. The mask is 1 inside the radius and falls to 0 at
/// 1.5 x radius. `spots` is `[bx, by, bx, by, ...]` in cycles across the full image, and `radius`
/// is in bins of the full image. `bins` is how many bins of this image one bin of the full image
/// is along x and y: 1 at full size, and about 1 for a reduced copy of the same field of view.
pub fn bragg(src: &[f32], w: usize, h: usize, spots: &[f64], radius: f64, bins: [f64; 2], stop: &Stop) -> Res<Vec<f32>> {
    let spots: Vec<Aperture> = spots.chunks_exact(2).map(|q| Aperture::disc([q[0], q[1]], radius)).collect();
    bragg_mask(src, w, h, &spots, &[], 0.5, bins, stop)
}

/// One aperture on the FFT, with its mirror image, in bins of the full image: a disc of `radius`
/// round `at`; with `half` set, a box of that half-size round `at`; with `poly` set, the polygon
/// through those points. The edge of a box or polygon fades over `soft` x `radius` (see
/// [`bragg_mask`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Aperture {
    pub at: [f64; 2],
    pub radius: f64,
    pub half: Option<[f64; 2]>,
    pub poly: Option<Vec<[f64; 2]>>,
}

impl Aperture {
    pub fn disc(at: [f64; 2], radius: f64) -> Self {
        Aperture { at, radius, half: None, poly: None }
    }
}

/// Whether `p` is inside the polygon (even-odd rule).
fn inside_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// The distance from `p` to the polygon's nearest edge.
fn polygon_edge_distance(p: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
        best = best.min((p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dy));
    }
    best
}

/// FFT apertures: soft discs and boxes around spots and their mirror images. With any in `keep`,
/// only what they cover and the image mean are kept; with none, everything is. Then what those in
/// `remove` cover is taken out. A disc is 1 inside its radius and falls to 0 at (1 + `soft`) x
/// radius; a box is 1 inside and falls to 0 `soft` x radius outside its edges. Spots and `bins`
/// are otherwise as for [`bragg`].
///
/// The fit of the lattice used to fill the border only extends the image past its edges. It has
/// no say in which spots are kept.
#[allow(clippy::too_many_arguments)]
pub fn bragg_mask(src: &[f32], w: usize, h: usize, keep: &[Aperture], remove: &[Aperture], soft: f64, bins: [f64; 2], stop: &Stop) -> Res<Vec<f32>> {
    if keep.is_empty() && !remove.is_empty() {
        // Only removing: take away exactly what keeping those spots gives, apart from the mean.
        // Filtering with the mask (1 - discs) instead would leave a few percent of each spot in
        // the smooth part that is put back unfiltered.
        let taken = bragg_mask(src, w, h, remove, &[], soft, bins, stop)?;
        let mean = (src.iter().map(|v| *v as f64).sum::<f64>() / src.len().max(1) as f64) as f32;
        return Ok(src.iter().zip(&taken).map(|(a, t)| a - (t - mean)).collect());
    }
    let (sp, _) = tapered(src, w, h, stop)?;
    let waves = lattice_waves(&sp, w, h, &background_power(&sp, w, Rings::new(w, h)));
    drop(sp);
    stop.check()?;
    let b = Bordered::new(w, h);
    let (nx, bh) = (b.w / 2 + 1, b.h);
    // The border makes the FFT finer, so a spot and its disc cover more bins.
    let (ax, ay) = (b.w as f64 / w as f64 * bins[0], b.h as f64 / h as f64 * bins[1]);
    let discs = |spots: &[Aperture]| stamp_apertures(spots, soft.clamp(0.0, 2.0), [ax, ay], b.w, nx, bh, stop);
    if keep.is_empty() {
        return Ok(src.to_vec());
    }
    let mask: Vec<f32> = if remove.is_empty() { discs(keep)? } else { discs(keep)?.into_iter().zip(discs(remove)?).map(|(k, r)| k * (1.0 - r)).collect() };
    let mask = &mask;
    // Only spots kept: the smooth part holds the background near the edges and is left out.
    b.run(src, w, h, &waves, false, stop, |kx, ky, _| mask[kx * bh + ky])
}

/// Stamp a box or polygon, `value` at each bin (in bins of the full image) inside the rectangle
/// `x0..=x1` by `y0..=y1` of this FFT's bins, and its mirror image, on the stored half `mask`
/// (`nx` x `bh`). Each stored column takes both the bins in it and the mirrors that land in it,
/// so the columns are independent: on every core, with a stop between them. One thread with no
/// stop took about 10 s for a 64-point polygon on a 16k image.
#[allow(clippy::too_many_arguments)]
fn stamp_region(mask: &mut [f32], bh: usize, a: [f64; 2], x: (isize, isize), y: (isize, isize), stop: &Stop, value: impl Fn([f64; 2]) -> Option<f32> + Sync) -> Res<()> {
    let ((x0, x1), (y0, y1)) = (x, y);
    mask.par_chunks_mut(bh).enumerate().try_for_each(|(kx, col)| {
        let kx = kx as isize;
        let (here, mirrored) = (kx >= x0 && kx <= x1, -kx >= x0 && -kx <= x1);
        if !here && !mirrored {
            return Ok(());
        }
        stop.check()?;
        let mut put = |ky: isize, m: f32| {
            let i = ky.rem_euclid(bh as isize) as usize;
            if m > col[i] {
                col[i] = m;
            }
        };
        for ky in y0..=y1 {
            if here {
                if let Some(m) = value([kx as f64 / a[0], ky as f64 / a[1]]) {
                    put(ky, m);
                }
            }
            // The bin at (-kx, ky) is stored here, at (kx, -ky).
            if mirrored {
                if let Some(m) = value([-kx as f64 / a[0], ky as f64 / a[1]]) {
                    put(-ky, m);
                }
            }
        }
        Ok::<(), Cancelled>(())
    })
}

/// Soft discs, boxes and polygons round `spots` and their mirrors on the stored half of an FFT
/// `bw` wide, `nx` x `bh`.
#[allow(clippy::too_many_arguments)]
fn stamp_apertures(spots: &[Aperture], soft: f64, a: [f64; 2], bw: usize, nx: usize, bh: usize, stop: &Stop) -> Res<Vec<f32>> {
    let (ax, ay) = (a[0], a[1]);
    let mut mask = vec![0f32; nx * bh];
    // Stamp bin (kx, ky), or its mirror if it falls in the half that is not stored.
    let mut put = |mut kx: isize, mut ky: isize, m: f32| {
        if kx < 0 {
            (kx, ky) = (-kx, -ky);
        }
        if kx as usize >= nx {
            return;
        }
        let i = kx as usize * bh + ky.rem_euclid(bh as isize) as usize;
        if m > mask[i] {
            mask[i] = m;
        }
        // Along kx = 0 both of a mirror pair are stored.
        if kx == 0 {
            let j = (-ky).rem_euclid(bh as isize) as usize;
            if m > mask[j] {
                mask[j] = m;
            }
        }
    };
    // 1 at `d` 0 and below, falling to 0 at `fade`.
    let falloff = |d: f64, fade: f64| -> Option<f32> {
        if d <= 0.0 {
            Some(1.0)
        } else if d >= fade {
            None
        } else {
            Some((0.5 * (1.0 + (std::f64::consts::PI * d / fade).cos())) as f32)
        }
    };
    // Only the bins this FFT holds: a box or polygon can reach past the finest frequency.
    let (lim_x, lim_y) = ((bw / 2) as isize, (bh / 2) as isize);
    // Boxes and polygons after the discs, all columns at once.
    let mut regions = Vec::new();
    for q in spots {
        let radius = q.radius.max(0.0);
        let fade = radius * soft;
        let (cx, cy) = (q.at[0] * ax, q.at[1] * ay);
        if let Some(poly) = q.poly.as_ref().filter(|p| p.len() >= 3) {
            let lo = |k: usize| poly.iter().map(|v| v[k]).fold(f64::INFINITY, f64::min) - fade;
            let hi = |k: usize| poly.iter().map(|v| v[k]).fold(f64::NEG_INFINITY, f64::max) + fade;
            let x0 = ((lo(0) * ax).floor() as isize).max(-lim_x);
            let x1 = ((hi(0) * ax).ceil() as isize).min(lim_x);
            let y0 = ((lo(1) * ay).floor() as isize).max(-lim_y);
            let y1 = ((hi(1) * ay).ceil() as isize).min(bh as isize - 1 - lim_y);
            regions.push((q, (x0, x1), (y0, y1)));
            continue;
        }
        match q.half {
            None => {
                let outer = radius + fade;
                let (reach_x, reach_y) = ((outer * ax).ceil() as isize + 1, (outer * ay).ceil() as isize + 1);
                // Finer than this image can show, as on a reduced preview.
                if cx.abs() > (bw / 2) as f64 || cy.abs() > (bh / 2) as f64 {
                    continue;
                }
                let (ix, iy) = (cx.round() as isize, cy.round() as isize);
                for dy in -reach_y..=reach_y {
                    for dx in -reach_x..=reach_x {
                        let (kx, ky) = (ix + dx, iy + dy);
                        let d = (((kx as f64 - cx) / ax).powi(2) + ((ky as f64 - cy) / ay).powi(2)).sqrt();
                        if let Some(m) = falloff(d - radius, fade) {
                            put(kx, ky, m);
                        }
                    }
                }
            }
            Some(half) => {
                let (hx, hy) = (half[0].abs(), half[1].abs());
                let x0 = (((q.at[0] - hx - fade) * ax).floor() as isize).max(-lim_x);
                let x1 = (((q.at[0] + hx + fade) * ax).ceil() as isize).min(lim_x);
                let y0 = (((q.at[1] - hy - fade) * ay).floor() as isize).max(-lim_y);
                let y1 = (((q.at[1] + hy + fade) * ay).ceil() as isize).min(bh as isize - 1 - lim_y);
                regions.push((q, (x0, x1), (y0, y1)));
            }
        }
    }
    for (q, x, y) in regions {
        let fade = q.radius.max(0.0) * soft;
        match (&q.poly, q.half) {
            (Some(poly), _) => stamp_region(&mut mask, bh, a, x, y, stop, |p| {
                let d = if inside_polygon(p, poly) { 0.0 } else { polygon_edge_distance(p, poly) };
                falloff(d, fade)
            })?,
            (None, Some(half)) => {
                let (hx, hy) = (half[0].abs(), half[1].abs());
                stamp_region(&mut mask, bh, a, x, y, stop, |p| {
                    let (ex, ey) = (((p[0] - q.at[0]).abs() - hx).max(0.0), ((p[1] - q.at[1]).abs() - hy).max(0.0));
                    falloff(ex.hypot(ey), fade)
                })?
            }
            (None, None) => {}
        }
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kept_part_gives_what_the_whole_filter_gives() {
        let (w, h) = (96, 80);
        let mut img = white(w, h, 1.0);
        for (i, v) in img.iter_mut().enumerate() {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            *v += 3.0 * (0.7 * x + 0.3 * y).sin();
        }
        let stop = Stop::never();
        let prep = fourier_prepare(&img, w, h, &stop).unwrap();
        for s in [0.5, 1.0, 2.0] {
            assert_eq!(wiener_with(&prep, &img, s, &stop).unwrap(), wiener(&img, w, h, s, &stop).unwrap());
            assert_eq!(absf_with(&prep, &img, s, &stop).unwrap(), absf(&img, w, h, s, &stop).unwrap());
        }
    }

    #[test]
    fn borders_are_the_quickest_fft_sizes() {
        // 2048 px and its 64 px border each side: 2304, not 2250.
        assert_eq!(fft_size_even(2048 + 128), 2304);
        assert_eq!(fft_size_even(1024 + 128), 1152);
        // On Apple silicon 4096 is quicker than 3200 or 3840 though larger; on x86 it isn't.
        assert_eq!(fft_size_even(3000 + 128), if cfg!(target_arch = "aarch64") { 4096 } else { 3200 });
        assert_eq!(fft_size_even(4096 + 128), if cfg!(target_arch = "aarch64") { 4608 } else { 4320 });
        for n in [2, 3, 17, 100, 513, 2177, 5000] {
            let m = fft_size_even(n);
            assert!(m >= n && m % 2 == 0 && m < 2 * n.max(2), "{n} -> {m}");
        }
    }

    fn white(w: usize, h: usize, sigma: f32) -> Vec<f32> {
        let mut x = 987654321u32;
        let mut uniform = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as f32 / u32::MAX as f32
        };
        (0..w * h)
            .map(|_| {
                let (a, b) = (uniform().max(1e-6), uniform());
                sigma * (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
            })
            .collect()
    }

    fn wave(w: usize, h: usize, bx: f32, by: f32) -> Vec<f32> {
        (0..w * h).map(|i| (std::f32::consts::TAU * (bx * (i % w) as f32 / w as f32 + by * (i / w) as f32 / h as f32)).cos()).collect()
    }

    #[test]
    fn a_click_snaps_to_the_spot_and_gives_it_as_cycles_across_the_image() {
        for (w, h) in [(256usize, 256usize), (320, 180)] {
            let mut a = white(w, h, 0.2);
            for (o, v) in a.iter_mut().zip(wave(w, h, 31.0, -14.0)) {
                *o += v;
            }
            let map = SpotMap::new(&a, w, h, &Stop::never()).unwrap();
            assert_eq!(map.snap(33.0, -12.0, [4.0, 4.0]), Some([31.0, -14.0]), "{w} x {h}");
            // Clicked on the mirror spot, it gives the same pair.
            assert_eq!(map.snap(-30.0, 15.0, [3.0, 3.0]), Some([31.0, -14.0]), "{w} x {h}");
        }
    }

    #[test]
    fn a_click_is_not_pulled_to_the_bright_centre() {
        let (w, h) = (256, 256);
        // A strong slow variation, and a much weaker spot beside it.
        let mut a = white(w, h, 0.05);
        for (o, (s, v)) in a.iter_mut().zip(wave(w, h, 5.0, 0.0).iter().zip(wave(w, h, 12.0, 0.0))) {
            *o += 40.0 * s + 0.5 * v;
        }
        let map = SpotMap::new(&a, w, h, &Stop::never()).unwrap();
        assert_eq!(map.snap(11.0, 1.0, [4.0, 4.0]), Some([12.0, 0.0]));
        // Only the centre in reach: nothing to select.
        assert_eq!(map.snap(0.0, 0.0, [2.0, 2.0]), None);
    }

    #[test]
    fn only_the_selected_spot_passes() {
        let (w, h) = (256, 256);
        let spots = [(30.0f32, 0.0f32), (15.0, 26.0), (-15.0, 26.0)];
        let mut a = white(w, h, 0.05);
        for s in spots {
            for (o, v) in a.iter_mut().zip(wave(w, h, s.0, s.1)) {
                *o += v;
            }
        }
        let size = |d: &[f32], s: (f32, f32)| {
            let sum: f32 = d.iter().zip(wave(w, h, s.0, s.1)).map(|(a, b)| a * b).sum();
            2.0 * sum / (w * h) as f32
        };
        // Selected by its mirror image.
        let o = bragg(&a, w, h, &[-15.0, -26.0], 3.0, [1.0, 1.0], &Stop::never()).unwrap();
        assert!((size(&o, spots[1]) - 1.0).abs() < 0.05, "kept {}", size(&o, spots[1]));
        assert!(size(&o, spots[0]).abs() < 0.02, "left {}", size(&o, spots[0]));
        assert!(size(&o, spots[2]).abs() < 0.02, "left {}", size(&o, spots[2]));
    }

    #[test]
    fn the_noise_level_of_white_noise_is_its_known_power() {
        let (w, h, sigma) = (256, 192, 3.0f32);
        let n = noise_profile(&white(w, h, sigma), w, h, &Stop::never()).unwrap();
        // The transform isn't scaled, so white noise has sigma^2 x w x h power in each bin.
        let want = ((sigma * sigma) as f64 * (w * h) as f64).log10() as f32;
        let mut sorted = n.noise.clone();
        sorted.sort_by(f32::total_cmp);
        let middle = sorted[sorted.len() / 2];
        assert!((middle - want).abs() < 0.03, "noise level {middle}, expected {want}");
        assert_eq!(n.freq.len(), 128);
        assert_eq!((n.freq[0], *n.freq.last().unwrap()), (1.0 / 256.0, 0.5));
    }

    #[test]
    fn the_smooth_part_s_spectrum_is_the_2d_one() {
        // The way it was done before: the edge jumps as an image, its 2-D FFT, divided.
        for (w, h) in [(64, 48), (45, 70), (128, 128)] {
            let src: Vec<f32> = white(w, h, 2.0).iter().enumerate().map(|(i, v)| v + (i % w) as f32 * 0.3 + (i / w) as f32 * 0.1).collect();
            let mut v = vec![0f32; w * h];
            for x in 0..w {
                let d = src[(h - 1) * w + x] - src[x];
                v[x] += d;
                v[(h - 1) * w + x] -= d;
            }
            for y in 0..h {
                let d = src[y * w + w - 1] - src[y * w];
                v[y * w] += d;
                v[y * w + w - 1] -= d;
            }
            let mut want = rfft2(&v, w, h, &Stop::never()).unwrap();
            let tau = std::f64::consts::TAU;
            for kx in 0..want.nx {
                for ky in 0..h {
                    let d = 2.0 * (tau * kx as f64 / w as f64).cos() + 2.0 * (tau * ky as f64 / h as f64).cos() - 4.0;
                    let z = &mut want.data[kx * h + ky];
                    *z = if d.abs() < 1e-12 { C::new(0.0, 0.0) } else { *z / d as f32 };
                }
            }
            let got = smooth_spectrum(&src, w, h);
            let scale = want.data.iter().map(|z| z.norm()).fold(0f32, f32::max);
            let worst = got.data.iter().zip(&want.data).map(|(a, b)| (a - b).norm()).fold(0f32, f32::max);
            assert!(worst < 1e-4 * scale, "{w} x {h}: {worst} of {scale}");
        }
    }

    #[test]
    fn the_filters_take_off_the_same_share_of_noise_at_any_size() {
        // On white noise with the noise level exact, Wiener at strength 1 leaves
        // E[(x - 1)^2 / x; x > 1] = E1(1) = 0.219 of the variance (x = P / N exponential). Before the
        // level was scaled to the bordered area, 128 px kept far more than 2048 px did.
        let var = |v: &[f32]| {
            let m = v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
            v.iter().map(|x| (*x as f64 - m).powi(2)).sum::<f64>() / v.len() as f64
        };
        let mut kept = vec![];
        for n in [128, 512, 2048] {
            let a = white(n, n, 3.0);
            let o = wiener(&a, n, n, 1.0, &Stop::never()).unwrap();
            kept.push(var(&o) / var(&a));
        }
        // Measured 0.175, 0.154, 0.191: the background estimate errs a little high.
        for k in &kept {
            assert!((0.12..0.26).contains(k), "share kept {kept:?}");
        }
        let spread = kept.iter().cloned().fold(f64::MIN, f64::max) - kept.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread < 0.06, "share kept {kept:?}");
        // ABSF at strength 1 takes off the mean noise amplitude: less than Wiener at 1, the same at
        // every size.
        let absf_kept: Vec<f64> = [128, 2048].iter().map(|&n| {
            let a = white(n, n, 3.0);
            var(&absf(&a, n, n, 1.0, &Stop::never()).unwrap()) / var(&a)
        }).collect();
        assert!((absf_kept[0] - absf_kept[1]).abs() < 0.05, "ABSF share kept {absf_kept:?}");
    }

    #[test]
    fn a_lattice_spot_raises_the_fft_but_not_the_noise_level() {
        let (w, h) = (256, 256);
        let mut a = white(w, h, 1.0);
        let plain = noise_profile(&a, w, h, &Stop::never()).unwrap();
        for y in 0..h {
            for x in 0..w {
                a[y * w + x] += 4.0 * (std::f32::consts::TAU * 32.0 * x as f32 / w as f32).cos();
            }
        }
        let n = noise_profile(&a, w, h, &Stop::never()).unwrap();
        let ring = n.freq.iter().position(|f| (*f - 32.0 / 256.0).abs() < 1e-6).unwrap();
        assert!(n.power[ring] > n.noise[ring] + 0.5, "the spot should stand above the noise level");
        assert!((n.noise[ring] - plain.noise[ring]).abs() < 0.15, "the spot moved the noise level");
    }
}
