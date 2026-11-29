//! Removes a sideways (and optionally vertical) wobble locked to the mains, using the scan
//! timing. The time at a pixel is `y * line_time + x * dwell`.
//!
//! Without line sync, each line meets the mains at a different phase, so the wobble shows as
//! shifts between neighbouring lines. These are measured in segments along each line,
//! demodulated at each mains harmonic and smoothed along the slow scan to follow the mains
//! phase, then the displacement at every pixel is rebuilt and the image resampled.
//!
//! With line sync, every line starts at the same mains phase, so all lines wobble alike and
//! comparing lines shows nothing. The wobble is then measured against the lattice instead: the
//! phase of the strongest FFT peaks along x.

use std::f64::consts::TAU;

use rayon::prelude::*;

use super::dsp::{Res, multiversion, np_median};
use super::spectral;
use super::{Cancelled, Stop};

/// Lines on each side in the reference a line is compared with.
const R: usize = 6;
/// Lines on each side for the vertical measurement, which needs lines that look alike.
const R_V: usize = 2;
/// Segments along each line.
const SEG: usize = 8;
/// Largest shift looked for, in pixels.
const MAX_LAG: usize = 12;
/// Smoothing along the slow scan (lines), which follows slow changes of the mains phase.
const SMOOTH: f64 = 24.0;
/// A harmonic this close to a multiple of the line rate barely differs between lines.
const MIN_GAIN: f64 = 0.25;
/// A harmonic must be this many times the level at nearby frequencies to count as real.
pub const MIN_SCORE: f64 = 3.0;
/// A segment must correlate at least this fraction as well as the image's typical segment.
const MIN_CORR: f32 = 0.5;
/// ... and at least this well in absolute terms.
const MIN_CORR_ANY: f32 = 0.08;
/// Below these amplitudes (pixels) a harmonic is not corrected, sideways and vertically.
const MIN_AMP: f64 = 0.05;
const MIN_AMP_V: f64 = 0.1;
/// Largest difference (Hz) between a harmonic and the same multiple of the fundamental.
const MAX_HARMONIC_ERROR: f64 = 0.1;
/// Largest shift looked for once the wobble has been mostly removed.
const REFINE_LAG: usize = 3;
/// Passes that measure what is left after correcting.
const PASSES: usize = 3;
/// With line sync: smoothing of the lattice phase along a line (pixels), and passes that
/// measure what is left after correcting.
const PHASE_SMOOTH: f64 = 8.0;
const SYNC_PASSES: usize = 2;
/// Frequencies either side of a harmonic used to measure the noise level (Hz).
const NULL_OFFSETS: [f64; 8] = [-6.7, -5.1, -3.7, -2.3, 2.3, 3.7, 5.1, 6.7];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Timing {
    pub dwell_s: f64,
    /// Start of one line to the start of the next.
    pub line_s: f64,
    pub sync: bool,
    pub mains_hz: f64,
}

type Z = (f64, f64);

#[inline]
fn zmul(a: Z, b: Z) -> Z {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// What was measured at one harmonic.
#[derive(Clone, Debug)]
pub struct Harmonic {
    pub order: u32,
    pub hz: f64,
    /// Frequency measured from the drift of the phase (not available with line sync).
    pub measured_hz: Option<f64>,
    /// Sideways amplitude, pixels.
    pub amp_px: f64,
    /// Sideways amplitude relative to the level at nearby frequencies.
    pub score: f64,
    /// Sideways part can be corrected.
    pub usable: bool,
    /// Why not, when it can't.
    pub why: Option<String>,
    pub amp_v_px: f64,
    pub score_v: f64,
    pub usable_v: bool,
    /// Complex amplitude per line, sideways and vertical (empty when not used).
    zx: Vec<Z>,
    zy: Vec<Z>,
}

pub struct Measured {
    pub harmonics: Vec<Harmonic>,
    pub timing: Timing,
    pub w: usize,
    pub h: usize,
    /// Peaks used (line sync only).
    pub lattice_peaks: usize,
}

/// The fitted sideways wobble over a short stretch of time, for a plot.
pub struct WobbleCurve {
    /// Time from the start of the stretch, in milliseconds.
    pub ms: Vec<f32>,
    /// Shift in pixels from each harmonic being corrected, with its frequency.
    pub parts: Vec<(f64, Vec<f32>)>,
    /// Their sum.
    pub total: Vec<f32>,
}

/// Mains cycles shown in a [`WobbleCurve`] when lines don't all wobble alike.
const CURVE_CYCLES: f64 = 3.0;

impl Measured {
    /// The wobble the correction removes, at full strength. Without line sync the stretch starts
    /// at the middle line and runs for a few mains cycles. With line sync, every line wobbles
    /// alike, so it is one line. `None` if no harmonic is being corrected.
    pub fn wobble_curve(&self, points: usize) -> Option<WobbleCurve> {
        let t = &self.timing;
        let used: Vec<&Harmonic> = self.harmonics.iter().filter(|g| g.usable).collect();
        if used.is_empty() || points < 2 || self.h == 0 {
            return None;
        }
        let y0 = self.h / 2;
        let span = if t.sync { self.w.saturating_sub(1) as f64 * t.dwell_s } else { CURVE_CYCLES / t.mains_hz };
        let start = if t.sync { 0.0 } else { y0 as f64 * t.line_s };
        let times: Vec<f64> = (0..points).map(|i| span * i as f64 / (points - 1) as f64).collect();
        let parts: Vec<(f64, Vec<f32>)> = used
            .iter()
            .map(|g| {
                let om = TAU * g.hz;
                let shift = times.iter().map(|s| {
                    let y = if t.sync { y0 } else { (y0 + (s / t.line_s) as usize).min(self.h - 1) };
                    let a = zmul(g.zx[y], ((om * (start + s)).cos(), (om * (start + s)).sin()));
                    (2.0 * a.0) as f32
                });
                (g.hz, shift.collect())
            })
            .collect();
        let total = (0..points).map(|i| parts.iter().map(|p| p.1[i]).sum()).collect();
        Some(WobbleCurve { ms: times.iter().map(|s| (s * 1e3) as f32).collect(), parts, total })
    }

    /// How large each corrected harmonic is along the slow scan: its frequency, and (line,
    /// amplitude in pixels) at no more than about `max_points` lines.
    pub fn size_along_scan(&self, max_points: usize) -> Vec<(f64, Vec<[f32; 2]>)> {
        let step = (self.h / max_points.max(1)).max(1);
        self.harmonics
            .iter()
            .filter(|g| g.usable)
            .map(|g| (g.hz, g.zx.iter().enumerate().step_by(step).map(|(y, z)| [y as f32, (2.0 * z.0.hypot(z.1)) as f32]).collect()))
            .collect()
    }
}

multiversion! {
    /// The dot product in 8 lanes, so the adds don't each wait on the last (one chain of adds
    /// was most of the shift search's time).
    fn dot_into(u: &[f32], v: &[f32], out: &mut f32) {
        let n = u.len().min(v.len());
        let ((uc, ur), (vc, vr)) = (u[..n].as_chunks::<8>(), v[..n].as_chunks::<8>());
        let mut acc = [0f32; 8];
        for (a, b) in uc.iter().zip(vc) {
            for l in 0..8 {
                acc[l] += a[l] * b[l];
            }
        }
        *out = lanes(&acc) + ur.iter().zip(vr).map(|(a, b)| a * b).sum::<f32>();
    }
}

/// Eight lanes added up.
#[inline(always)]
fn lanes(a: &[f32; 8]) -> f32 {
    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
}

/// A sum in 8 lanes, as `dot_into`.
#[inline(always)]
fn sum8(u: &[f32]) -> f32 {
    let (uc, ur) = u.as_chunks::<8>();
    let mut acc = [0f32; 8];
    for a in uc {
        for l in 0..8 {
            acc[l] += a[l];
        }
    }
    lanes(&acc) + ur.iter().sum::<f32>()
}

/// Median-centred image, clipped so hot pixels don't dominate the correlations.
fn normalised(src: &[f32]) -> Vec<f32> {
    let med = np_median(src);
    let dev: Vec<f32> = src.par_iter().step_by(((src.len() >> 20).max(1)) as usize).map(|v| (v - med).abs()).collect();
    let mut d = dev;
    let k = ((d.len().max(1) - 1) as f64 * 0.9) as usize;
    let s = if d.is_empty() { 1.0 } else { *d.select_nth_unstable_by(k, f32::total_cmp).1 };
    let s = if s > 0.0 { s } else { 1.0 };
    src.par_iter().map(|v| ((v - med) / s).clamp(-8.0, 8.0)).collect()
}

/// Shift of each segment of each line against the mean of the `R` lines on each side, as two
/// arrays of `SEG` values per line (sideways, vertical); NaN where a segment doesn't resemble
/// its neighbours, such as between atom rows.
/// Sideways is always measured by cross-correlation, which copes with large shifts. With
/// `refine`, vertical is measured too, from the image gradients against the closest `R_V` lines
/// on each side, in one fit with any sideways shift so that the two don't get mixed up.
fn segment_shifts(a: &[f32], w: usize, h: usize, lag: usize, refine: bool, stop: &Stop, progress: &(dyn Fn(f64) + Sync)) -> Res<(Vec<f32>, Vec<f32>)> {
    let n = w / SEG;
    let mut both = vec![f32::NAN; h * 3 * SEG];
    if n < 4 * MAX_LAG || h < 2 * R + 8 {
        return Ok((vec![f32::NAN; h * SEG], vec![f32::NAN; h * SEG]));
    }
    let win: Vec<f32> = (0..n).map(|i| (0.5 - 0.5 * (TAU * i as f64 / (n - 1) as f64).cos()) as f32).collect();
    let done = std::sync::atomic::AtomicUsize::new(0);
    both.par_chunks_mut(3 * SEG).enumerate().skip(R).take(h - 2 * R).try_for_each_init(
        || (vec![0f32; w], vec![0f32; w], vec![0f32; w], vec![0f32; w], vec![0f32; n], vec![0f32; n]),
        |(rf, near, gx, gy, uw, vw), (y, o)| {
            stop.check()?;
            rf.fill(0.0);
            for k in 1..=R {
                let (p, q) = (&a[(y - k) * w..(y - k + 1) * w], &a[(y + k) * w..(y + k + 1) * w]);
                for (r, (x, z)) in rf.iter_mut().zip(p.iter().zip(q)) {
                    *r += *x + *z;
                }
            }
            let g = 1.0 / (2 * R) as f32;
            rf.iter_mut().for_each(|v| *v *= g);
            if refine {
                near.fill(0.0);
                for k in 1..=R_V {
                    let (p, q) = (&a[(y - k) * w..(y - k + 1) * w], &a[(y + k) * w..(y + k + 1) * w]);
                    for (r, (x, z)) in near.iter_mut().zip(p.iter().zip(q)) {
                        *r += (*x + *z) / (2 * R_V) as f32;
                    }
                }
                for x in 2..w - 2 {
                    gx[x] = (2.0 * (near[x + 2] - near[x - 2]) + near[x + 1] - near[x - 1]) / 10.0;
                    gy[x] = (2.0 * (a[(y + 2) * w + x] - a[(y - 2) * w + x]) + a[(y + 1) * w + x] - a[(y - 1) * w + x]) / 10.0;
                }
            }
            let line = &a[y * w..(y + 1) * w];
            for j in 0..SEG {
                let (u, v) = (&line[j * n..(j + 1) * n], &rf[j * n..(j + 1) * n]);
                let (mu, mv) = (sum8(u) / n as f32, sum8(v) / n as f32);
                for i in 0..n {
                    uw[i] = (u[i] - mu) * win[i];
                    vw[i] = (v[i] - mv) * win[i];
                }
                let (mut uu, mut vv) = (0f32, 0f32);
                dot_into(uw, uw, &mut uu);
                dot_into(vw, vw, &mut vv);
                if refine {
                    let (lx, ly, nr) = (&gx[j * n..(j + 1) * n], &gy[j * n..(j + 1) * n], &near[j * n..(j + 1) * n]);
                    let mn = sum8(nr) / n as f32;
                    // Eight lanes of each sum, as in `dot_into`, then the rest one by one.
                    let mut acc = [[0f32; 8]; 5];
                    let m8 = n / 8 * 8;
                    let (wc, uc, nc) = (win[..m8].as_chunks::<8>().0, u[..m8].as_chunks::<8>().0, nr[..m8].as_chunks::<8>().0);
                    let (xc, yc) = (lx[..m8].as_chunks::<8>().0, ly[..m8].as_chunks::<8>().0);
                    for ((((t, u8), n8), x8), y8) in wc.iter().zip(uc).zip(nc).zip(xc).zip(yc) {
                        for l in 0..8 {
                            let e = (u8[l] - mu) - (n8[l] - mn);
                            acc[0][l] += x8[l] * x8[l] * t[l];
                            acc[1][l] += x8[l] * y8[l] * t[l];
                            acc[2][l] += y8[l] * y8[l] * t[l];
                            acc[3][l] += e * x8[l] * t[l];
                            acc[4][l] += e * y8[l] * t[l];
                        }
                    }
                    let (mut xx, mut xy, mut yy, mut ex, mut ey) = (lanes(&acc[0]), lanes(&acc[1]), lanes(&acc[2]), lanes(&acc[3]), lanes(&acc[4]));
                    for i in m8..n {
                        let t = win[i];
                        let e = (u[i] - mu) - (nr[i] - mn);
                        xx += lx[i] * lx[i] * t;
                        xy += lx[i] * ly[i] * t;
                        yy += ly[i] * ly[i] * t;
                        ex += e * lx[i] * t;
                        ey += e * ly[i] * t;
                    }
                    let det = xx * yy - xy * xy;
                    if det > 1e-3 * xx * yy && det > 0.0 {
                        o[SEG + j] = (-(xx * ey - xy * ex) / det).clamp(-3.0, 3.0);
                    }
                }
                // Correlation at lags -(L+1)..=(L+1): line[i + lag] against the reference[i].
                let l = (if refine { REFINE_LAG.min(lag) } else { lag }) as isize + 1;
                let mut full = [0f32; 2 * MAX_LAG + 3];
                let c = &mut full[..2 * l as usize + 1];
                for lag in -l..=l {
                    let s = (lag + l) as usize;
                    if lag >= 0 {
                        dot_into(&uw[lag as usize..], &vw[..n - lag as usize], &mut c[s]);
                    } else {
                        dot_into(&uw[..n - (-lag) as usize], &vw[(-lag) as usize..], &mut c[s]);
                    }
                }
                let best = (1..c.len() - 1).max_by(|&p, &q| c[p].total_cmp(&c[q])).unwrap();
                let norm = (uu * vv).sqrt();
                if norm > 0.0 && c[best] > 0.0 {
                    o[2 * SEG + j] = c[best] / norm;
                    let den = c[best - 1] - 2.0 * c[best] + c[best + 1];
                    let frac = if den != 0.0 { 0.5 * (c[best - 1] - c[best + 1]) / den } else { 0.0 };
                    o[j] = (best as f32 - l as f32 + frac).clamp(-8.0, 8.0);
                }
            }
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k % 64 == 0 {
                progress(k as f64 / (h - 2 * R) as f64);
            }
            Ok::<(), Cancelled>(())
        },
    )?;
    // Keep segments that correlate at least half as well as is typical for this image: lines
    // between atom rows fall below that, and a noisy image isn't rejected as a whole.
    let ncc: Vec<f32> = both.chunks_exact(3 * SEG).flat_map(|c| c[2 * SEG..].iter().copied()).filter(|v| v.is_finite()).collect();
    let limit = (MIN_CORR * np_median(&ncc)).max(MIN_CORR_ANY);
    let (mut dx, mut dy) = (vec![f32::NAN; h * SEG], vec![f32::NAN; h * SEG]);
    for (i, c) in both.chunks_exact(3 * SEG).enumerate() {
        for j in 0..SEG {
            if c[2 * SEG + j] >= limit {
                dx[i * SEG + j] = c[j];
                dy[i * SEG + j] = c[SEG + j];
            }
        }
    }
    Ok((dx, dy))
}

/// Mark segments further than 3 robust standard deviations from the fitted wobble as unmeasured.
fn drop_outliers(d: &mut [f32], w: usize, t: &Timing, fit: &[(f64, Vec<Z>)]) {
    let n = w / SEG;
    let model = |y: usize, j: usize| -> f32 {
        let tt = y as f64 * t.line_s + (j as f64 + 0.5) * n as f64 * t.dwell_s;
        fit.iter().map(|(hz, z)| { let p = TAU * hz * tt; 2.0 * (z[y].0 * p.cos() - z[y].1 * p.sin()) }).sum::<f64>() as f32
    };
    let res: Vec<f32> = d.par_chunks(SEG).enumerate().flat_map_iter(|(y, c)| {
        let model = &model;
        c.iter().enumerate().map(move |(j, v)| if v.is_finite() { *v - model(y, j) } else { f32::NAN }).collect::<Vec<_>>()
    }).collect();
    let abs: Vec<f32> = res.iter().filter(|v| v.is_finite()).map(|v| v.abs()).collect();
    if abs.is_empty() {
        return;
    }
    let limit = 3.0 * 1.4826 * np_median(&abs);
    for (v, r) in d.iter_mut().zip(&res) {
        if !(r.abs() <= limit) {
            *v = f32::NAN;
        }
    }
}

/// Remove each segment's mean over the frame.
fn centre(d: &mut [f32], h: usize) {
    for j in 0..SEG {
        let (mut s, mut c) = (0f64, 0f64);
        for y in 0..h {
            let v = d[y * SEG + j];
            if v.is_finite() {
                s += v as f64;
                c += 1.0;
            }
        }
        let m = if c > 0.0 { (s / c) as f32 } else { 0.0 };
        for y in 0..h {
            d[y * SEG + j] -= m;
        }
    }
}

fn gauss_smooth(z: &[Z], sigma: f64) -> Vec<Z> {
    let r = (4.0 * sigma + 0.5) as isize;
    let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i * i) as f64 / (sigma * sigma)).exp()).collect();
    let sum: f64 = k.iter().sum();
    let n = z.len() as isize;
    (0..n)
        .into_par_iter()
        .map(|i| {
            let (mut a, mut b) = (0f64, 0f64);
            for (q, g) in (-r..=r).zip(&k) {
                let v = z[(i + q).clamp(0, n - 1) as usize];
                a += g * v.0;
                b += g * v.1;
            }
            (a / sum, b / sum)
        })
        .collect()
}

/// Complex amplitude per line at `hz`, smoothed along the slow scan. Only lines with valid
/// segments count.
fn demodulate(d: &[f32], w: usize, h: usize, t: &Timing, hz: f64) -> Vec<Z> {
    let n = w / SEG;
    let om = TAU * hz;
    let seg: Vec<Z> = (0..SEG).map(|j| { let a = -om * ((j as f64 + 0.5) * n as f64) * t.dwell_s; (a.cos(), a.sin()) }).collect();
    let z: Vec<(Z, f64)> = (0..h)
        .into_par_iter()
        .map(|y| {
            let a = -om * y as f64 * t.line_s;
            let base = (a.cos(), a.sin());
            let (mut re, mut im, mut c) = (0f64, 0f64, 0f64);
            for j in 0..SEG {
                let v = d[y * SEG + j];
                if v.is_finite() {
                    let e = zmul(base, seg[j]);
                    re += v as f64 * e.0;
                    im += v as f64 * e.1;
                    c += 1.0;
                }
            }
            ((re, im), c)
        })
        .collect();
    let num: Vec<Z> = z.iter().map(|v| v.0).collect();
    let den: Vec<Z> = z.iter().map(|v| (v.1, 0.0)).collect();
    let (num, den) = (gauss_smooth(&num, SMOOTH), gauss_smooth(&den, SMOOTH));
    num.iter().zip(&den).map(|(a, b)| if b.0 > 1e-6 { (a.0 / b.0, a.1 / b.0) } else { (0.0, 0.0) }).collect()
}

fn mean_amp(z: &[Z]) -> f64 {
    let m = 20.min(z.len() / 4);
    let s = &z[m..z.len() - m];
    2.0 * s.iter().map(|v| v.0.hypot(v.1)).sum::<f64>() / s.len().max(1) as f64
}

/// How a wobble at `hz` shows up when a line is compared with its neighbours.
pub fn line_gain(hz: f64, line_s: f64) -> f64 {
    gain_over(hz, line_s, R)
}

fn gain_over(hz: f64, line_s: f64, r: usize) -> f64 {
    1.0 - (1..=r).map(|k| (TAU * hz * k as f64 * line_s).cos()).sum::<f64>() / r as f64
}

/// Amplitude at `hz` against the median amplitude at nearby frequencies.
fn with_score(d: &[f32], w: usize, h: usize, t: &Timing, hz: f64) -> (Vec<Z>, f64, f64) {
    let z = demodulate(d, w, h, t, hz);
    let amp = mean_amp(&z);
    let mut nulls: Vec<f64> = NULL_OFFSETS.iter().map(|o| mean_amp(&demodulate(d, w, h, t, hz + o))).collect();
    nulls.sort_by(f64::total_cmp);
    let floor = (nulls[3] + nulls[4]) / 2.0;
    (z, amp, if floor > 0.0 { amp / floor } else { 0.0 })
}

fn drift_hz(z: &[Z], line_s: f64) -> f64 {
    let lag = 64.min(z.len() / 4).max(1);
    let (mut a, mut b) = (0f64, 0f64);
    for y in 0..z.len() - lag {
        let p = zmul(z[y + lag], (z[y].0, -z[y].1));
        a += p.0;
        b += p.1;
    }
    b.atan2(a) / (TAU * lag as f64 * line_s)
}

/// Measure the wobble at the harmonics in `orders`, sideways and vertically.
pub fn measure(src: &[f32], w: usize, h: usize, t: Timing, orders: &[u32], stop: &Stop, progress: &(dyn Fn(f64) + Sync)) -> Res<Measured> {
    if t.sync {
        return measure_sync(src, w, h, t, orders, SYNC_PASSES, stop);
    }
    let a = normalised(src);
    stop.check()?;
    let mut reject: Vec<u32> = Vec::new();
    loop {
        let m = measure_lines(&a, w, h, t, orders, &reject, stop, progress)?;
        // A real harmonic drifts with the mains, so its frequency stays a whole multiple of the
        // fundamental's. If one doesn't, it is something else: measure again without it.
        let f1 = m.harmonics.iter().find(|g| g.order == 1 && g.usable).and_then(|g| g.measured_hz);
        let bad: Vec<u32> = f1.map_or(vec![], |f1| m.harmonics.iter().filter(|g| g.order > 1 && g.usable && g.measured_hz.is_some_and(|f| (f - f1 * g.order as f64).abs() > MAX_HARMONIC_ERROR)).map(|g| g.order).collect());
        if bad.is_empty() {
            return Ok(m);
        }
        reject.extend(bad);
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_lines(a: &[f32], w: usize, h: usize, t: Timing, orders: &[u32], reject: &[u32], stop: &Stop, progress: &(dyn Fn(f64) + Sync)) -> Res<Measured> {
    let part = 1.0 / (PASSES + 1) as f64;
    // Look no further than the next repeat of the lattice along the line.
    let lag = super::scanline::usable_lag(a, w, h, MAX_LAG);
    let (mut dx, _) = segment_shifts(a, w, h, lag, false, stop, &|f| progress(f * part))?;
    centre(&mut dx, h);
    // Some segments lock on to the wrong thing, such as where a line runs between two atom
    // rows. Fit once, drop segments far from the fit, and fit again.
    let first: Vec<(f64, Vec<Z>)> = orders.iter().filter(|o| line_gain(t.mains_hz * **o as f64, t.line_s) >= MIN_GAIN).map(|o| { let hz = t.mains_hz * *o as f64; (hz, demodulate(&dx, w, h, &t, hz)) }).collect();
    drop_outliers(&mut dx, w, &t, &first);
    let mut hs = Vec::new();
    for &o in orders {
        let hz = t.mains_hz * o as f64;
        let gain = line_gain(hz, t.line_s);
        let (z, amp, score) = with_score(&dx, w, h, &t, hz);
        stop.check()?;
        let mut why = None;
        let mut usable = true;
        if gain < MIN_GAIN {
            usable = false;
            why = Some("at a line-rate multiple".to_string());
        } else if reject.contains(&o) {
            usable = false;
            why = Some("probably the lattice".to_string());
        } else if score < MIN_SCORE || amp / gain < MIN_AMP {
            usable = false;
            why = Some(format!("below noise ({:.3} px, {score:.1} ×)", amp / gain));
        }
        let g = gain.max(MIN_GAIN);
        let zx: Vec<Z> = z.iter().map(|v| (v.0 / g, v.1 / g)).collect();
        hs.push(Harmonic { order: o, hz, measured_hz: None, amp_px: amp / g, score, usable, why, amp_v_px: 0.0, score_v: 0.0, usable_v: false, zx, zy: vec![(0.0, 0.0); h] });
    }
    let mut m = Measured { harmonics: hs, timing: t, w, h, lattice_peaks: 0 };
    // Measure again on the corrected image and add what is left: the shifts being measured get
    // smaller, where the measurement is most accurate.
    let mut left: Vec<f64> = m.harmonics.iter().map(|g| g.amp_px).collect();
    let mut open = vec![true; m.harmonics.len()];
    for pass in 0..PASSES {
        let cur = resample(a, &m, 1.0, true, stop)?;
        let (mut ex, mut ey) = segment_shifts(&cur, w, h, lag, true, stop, &|f| progress((pass as f64 + 1.0 + f) * part))?;
        centre(&mut ex, h);
        centre(&mut ey, h);
        drop_outliers(&mut ex, w, &t, &[]);
        drop_outliers(&mut ey, w, &t, &[]);
        for (i, g) in m.harmonics.iter_mut().enumerate() {
            let gain = line_gain(g.hz, t.line_s).max(MIN_GAIN);
            if g.usable && open[i] {
                let z = demodulate(&ex, w, h, &t, g.hz);
                let now = mean_amp(&z) / gain;
                if now < 0.8 * left[i] {
                    left[i] = now;
                    for (p, q) in g.zx.iter_mut().zip(&z) {
                        p.0 += q.0 / gain;
                        p.1 += q.1 / gain;
                    }
                } else {
                    open[i] = false;
                }
            }
            let gv = gain_over(g.hz, t.line_s, R_V);
            if pass == 0 {
                // Whether there is a vertical part at all is decided on the first look at it.
                let (z, amp, score) = with_score(&ey, w, h, &t, g.hz);
                let k = gv.max(MIN_GAIN);
                g.amp_v_px = amp / k;
                g.score_v = score;
                g.usable_v = gv >= MIN_GAIN && score >= MIN_SCORE && amp / k >= MIN_AMP_V;
                if g.usable_v {
                    g.zy = z.iter().map(|v| (v.0 / k, v.1 / k)).collect();
                }
            } else if g.usable_v {
                let z = demodulate(&ey, w, h, &t, g.hz);
                for (p, q) in g.zy.iter_mut().zip(&z) {
                    p.0 += q.0 / gv;
                    p.1 += q.1 / gv;
                }
            }
        }
        stop.check()?;
    }
    for g in &mut m.harmonics {
        if g.usable {
            g.amp_px = mean_amp(&g.zx);
            g.measured_hz = Some(g.hz + drift_hz(&g.zx, t.line_s));
        }
        if g.usable_v {
            g.amp_v_px = mean_amp(&g.zy);
        }
    }
    Ok(m)
}

/// How much [`gauss_smooth`] keeps of a sinusoid of `f` cycles per pixel.
fn smooth_gain(f: f64, sigma: f64) -> f64 {
    let r = (4.0 * sigma + 0.5) as isize;
    let (mut kept, mut sum) = (0f64, 0f64);
    for i in -r..=r {
        let g = (-0.5 * (i * i) as f64 / (sigma * sigma)).exp();
        kept += g * (TAU * f * i as f64).cos();
        sum += g;
    }
    kept / sum
}

/// Fit an offset, a slope and each harmonic to the phase of each lattice peak along x. Returns
/// the summed coefficients, their total weight, the summed residual and the peaks used.
fn fit_sync(a: &[f32], w: usize, h: usize, t: Timing, orders: &[u32], peaks: &[(f64, f64)], stop: &Stop) -> Res<(Vec<f64>, f64, f64, usize)> {
    let n_terms = 2 + 2 * orders.len();
    let basis = |x: usize, out: &mut [f64]| {
        let u = 2.0 * x as f64 / (w - 1) as f64 - 1.0;
        out[0] = 1.0;
        out[1] = u;
        for (k, o) in orders.iter().enumerate() {
            let ph = TAU * t.mains_hz * *o as f64 * x as f64 * t.dwell_s;
            out[2 + 2 * k] = ph.cos();
            out[3 + 2 * k] = ph.sin();
        }
    };
    // Weighted average over the peaks of the fitted cosine and sine amplitudes.
    let mut coef = vec![0f64; n_terms];
    let (mut total, mut resid) = (0f64, 0f64);
    let mut used = 0;
    for &(gx, gy) in peaks {
        let (ph, weight) = lattice_phase(a, w, h, gx, gy);
        stop.check()?;
        let d: Vec<f64> = ph.iter().map(|p| -p / (TAU * gx)).collect();
        let m = 32.min(w / 8);
        let mut ata = vec![vec![0f64; n_terms]; n_terms];
        let mut atb = vec![0f64; n_terms];
        let mut b = vec![0f64; n_terms];
        for x in m..w - m {
            basis(x, &mut b);
            for i in 0..n_terms {
                atb[i] += b[i] * d[x];
                for j in 0..n_terms {
                    ata[i][j] += b[i] * b[j];
                }
            }
        }
        let Some(c) = solve(ata, atb) else { continue };
        let mut e = 0f64;
        for x in m..w - m {
            basis(x, &mut b);
            let f: f64 = b.iter().zip(&c).map(|(p, q)| p * q).sum();
            e += (d[x] - f).powi(2);
        }
        let e = (e / (w - 2 * m) as f64).sqrt();
        let wt = weight * gx * gx;
        for i in 0..n_terms {
            coef[i] += wt * c[i];
        }
        resid += wt * e;
        total += wt;
        used += 1;
    }
    Ok((coef, total, resid, used))
}

/// Line sync: all lines wobble alike, so follow the phase of lattice peaks along x. The phase
/// is smoothed along the line, so each amplitude is divided by what the smoothing keeps of it.
/// That is exact only for small wobbles, so `passes` more measurements of what is left after
/// correcting are added.
fn measure_sync(src: &[f32], w: usize, h: usize, t: Timing, orders: &[u32], passes: usize, stop: &Stop) -> Res<Measured> {
    let a = normalised(src);
    // A wobble puts copies of each peak either side of it along x, at multiples of its frequency.
    let copies: Vec<f64> = orders.iter().flat_map(|o| [1.0, 2.0].map(|j| j * t.mains_hz * *o as f64 * t.dwell_s)).collect();
    let peaks = strongest_peaks(&a, w, h, 8, &copies, stop)?;
    stop.check()?;
    let (coef, total, resid, used) = fit_sync(&a, w, h, t, orders, &peaks, stop)?;
    let gains: Vec<f64> = orders.iter().map(|o| smooth_gain(t.mains_hz * *o as f64 * t.dwell_s, PHASE_SMOOTH)).collect();
    let mut hs = Vec::new();
    for (k, &o) in orders.iter().enumerate() {
        let hz = t.mains_hz * o as f64;
        let cycles = hz * w as f64 * t.dwell_s;
        let (p, q) = if total > 0.0 { (coef[2 + 2 * k] / total, coef[3 + 2 * k] / total) } else { (0.0, 0.0) };
        // Standard error of a sinusoid fitted to a residual correlated over about 16 pixels.
        let e = if total > 0.0 { resid / total } else { 0.0 };
        let se = e * (2.0 / (w as f64 / 16.0)).sqrt();
        let score = if se > 0.0 { p.hypot(q) / se } else { 0.0 };
        let (usable, why) = if used == 0 {
            (false, Some("line sync, no lattice peaks".to_string()))
        } else if cycles < 1.0 {
            (false, Some(format!("line sync, {cycles:.2} cycles per line")))
        } else if gains[k] < MIN_GAIN {
            (false, Some(format!("line sync, repeats every {:.0} px", 1.0 / (hz * t.dwell_s))))
        } else if score < MIN_SCORE {
            (false, Some(format!("below noise ({score:.1} ×)")))
        } else {
            (true, None)
        };
        let g = gains[k].max(MIN_GAIN);
        let (p, q) = (p / g, q / g);
        // p cos + q sin = 2 Re(z e^{i w t}) with z = (p - i q) / 2, the same for every line.
        hs.push(Harmonic { order: o, hz, measured_hz: None, amp_px: p.hypot(q), score, usable, why, amp_v_px: 0.0, score_v: 0.0, usable_v: false, zx: vec![(p / 2.0, -q / 2.0); h], zy: vec![] });
    }
    let mut m = Measured { harmonics: hs, timing: t, w, h, lattice_peaks: used };
    for _ in 0..passes {
        if !m.harmonics.iter().any(|g| g.usable) {
            break;
        }
        let cur = resample(&a, &m, 1.0, false, stop)?;
        let (c, tot, _, _) = fit_sync(&cur, w, h, t, orders, &peaks, stop)?;
        if tot <= 0.0 {
            break;
        }
        for (k, g) in m.harmonics.iter_mut().enumerate().filter(|(_, g)| g.usable) {
            let (p, q) = (c[2 + 2 * k] / tot / gains[k], c[3 + 2 * k] / tot / gains[k]);
            let z = (g.zx[0].0 + p / 2.0, g.zx[0].1 - q / 2.0);
            g.zx = vec![z; h];
            g.amp_px = 2.0 * z.0.hypot(z.1);
        }
    }
    Ok(m)
}

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let p = (i..n).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))?;
        a.swap(i, p);
        b.swap(i, p);
        if a[i][i].abs() < 1e-9 {
            return None;
        }
        for r in i + 1..n {
            let f = a[r][i] / a[i][i];
            for c in i..n {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    for i in (0..n).rev() {
        for c in i + 1..n {
            b[i] -= a[i][c] * b[c];
        }
        b[i] /= a[i][i];
    }
    Some(b)
}

/// Up to six strong lattice peaks, in cycles per pixel, with at least `min_kx` FFT bins along x.
/// A peak this far along x (cycles per pixel) from a stronger one in its row is not a lattice
/// peak but a copy made by the wobble, and is skipped.
fn strongest_peaks(a: &[f32], w: usize, h: usize, min_kx: usize, copies: &[f64], stop: &Stop) -> Res<Vec<(f64, f64)>> {
    let n = w.min(h).min(1024);
    let (x0, y0) = ((w - n) / 2, (h - n) / 2);
    let hann: Vec<f32> = (0..n).map(|i| (0.5 - 0.5 * (TAU * i as f64 / (n - 1) as f64).cos()) as f32).collect();
    let mut c = vec![0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            c[y * n + x] = a[(y + y0) * w + x + x0] * hann[x] * hann[y];
        }
    }
    let sp = spectral::rfft2(&c, n, n, stop)?;
    let mut cand: Vec<(f32, usize, isize)> = Vec::new();
    let at = |kx: isize, ky: isize| -> f32 {
        let (kx, ky) = if kx < 0 { (-kx, -ky) } else { (kx, ky) };
        if kx as usize >= sp.nx { 0.0 } else { sp.data[kx as usize * n + ky.rem_euclid(n as isize) as usize].norm_sqr() }
    };
    for kx in min_kx..sp.nx - 1 {
        for ky in 0..n {
            let sy = if ky > n / 2 { ky as isize - n as isize } else { ky as isize };
            let v = sp.data[kx * n + ky].norm_sqr();
            if v <= 0.0 || (kx * kx) as isize + sy * sy < 64 {
                continue;
            }
            let mut top = true;
            'near: for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    if (dx != 0 || dy != 0) && at(kx as isize + dx, sy + dy) > v {
                        top = false;
                        break 'near;
                    }
                }
            }
            if top {
                cand.push((v, kx, sy));
            }
        }
    }
    cand.sort_by(|p, q| q.0.total_cmp(&p.0));
    let strongest = cand.first().map_or(0.0, |c| c.0);
    let mut kept: Vec<(f32, usize, isize)> = Vec::new();
    for c in cand.iter().take_while(|c| c.0 > 0.05 * strongest) {
        let copy = kept.iter().any(|p| p.2 == c.2 && copies.iter().any(|f| ((c.1 as f64 - p.1 as f64).abs() - f * n as f64).abs() <= 1.5));
        if !copy {
            kept.push(*c);
        }
        if kept.len() == 6 {
            break;
        }
    }
    Ok(kept.iter().map(|c| (c.1 as f64 / n as f64, c.2 as f64 / n as f64)).collect())
}

/// Unwrapped phase along x of the lattice component (gx, gy), and its strength.
fn lattice_phase(a: &[f32], w: usize, h: usize, gx: f64, gy: f64) -> (Vec<f64>, f64) {
    let ex: Vec<Z> = (0..w).map(|x| { let p = -TAU * gx * x as f64; (p.cos(), p.sin()) }).collect();
    let sum: Vec<Z> = (0..h)
        .into_par_iter()
        .fold(
            || vec![(0f64, 0f64); w],
            |mut acc, y| {
                let p = -TAU * gy * y as f64;
                let e = (p.cos(), p.sin());
                for (x, v) in a[y * w..(y + 1) * w].iter().enumerate() {
                    let q = zmul(e, ex[x]);
                    acc[x].0 += *v as f64 * q.0;
                    acc[x].1 += *v as f64 * q.1;
                }
                acc
            },
        )
        .reduce(
            || vec![(0f64, 0f64); w],
            |mut p, q| {
                for (a, b) in p.iter_mut().zip(q) {
                    a.0 += b.0;
                    a.1 += b.1;
                }
                p
            },
        );
    let s = gauss_smooth(&sum, PHASE_SMOOTH);
    let mut ph = vec![0f64; w];
    let mut prev = s[0].1.atan2(s[0].0);
    ph[0] = prev;
    for x in 1..w {
        let a = s[x].1.atan2(s[x].0);
        let mut d = a - prev;
        d -= TAU * (d / TAU).round();
        ph[x] = ph[x - 1] + d;
        prev = a;
    }
    let strength = s.iter().map(|v| v.0.hypot(v.1)).sum::<f64>() / w as f64;
    (ph, strength)
}

#[inline(always)]
fn cubic(f: f32) -> [f32; 4] {
    let (f2, f3) = (f * f, f * f * f);
    [-0.5 * f3 + f2 - 0.5 * f, 1.5 * f3 - 2.5 * f2 + 1.0, -1.5 * f3 + 2.0 * f2 + 0.5 * f, 0.5 * f3 - 0.5 * f2]
}

/// Resample with the measured displacement scaled by `strength`. Sideways, each line is
/// resampled along itself. Vertically, the samples of a line really sit at `y - dy`, a
/// different offset for each line, so each column is interpolated from those irregular positions.
pub fn resample(src: &[f32], m: &Measured, strength: f64, use_vertical: bool, stop: &Stop) -> Res<Vec<f32>> {
    let (w, h) = (m.w, m.h);
    let t = m.timing;
    let line = if t.sync { 0.0 } else { t.line_s };
    let parts: Vec<(&[Z], f64, Vec<f64>, Vec<f64>)> = m.harmonics.iter().filter(|g| g.usable).map(|g| table(&g.zx, g.hz, t.dwell_s, w)).collect();
    const PAD: usize = 18;
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().try_for_each_init(
        || (vec![0f32; w], vec![0f32; w + 2 * PAD]),
        |(dx, row), (y, o)| {
            stop.check()?;
            displacement(&parts, y, line, strength, dx);
            super::dsp::pad_row(&src[y * w..(y + 1) * w], row, PAD);
            for (x, v) in o.iter_mut().enumerate() {
                let p = x as f32 + dx[x].clamp(-15.0, 15.0);
                let i = p.floor();
                let c = cubic(p - i);
                let q = (i as isize + PAD as isize) as usize;
                *v = c[0] * row[q - 1] + c[1] * row[q] + c[2] * row[q + 1] + c[3] * row[q + 2];
            }
            Ok::<(), Cancelled>(())
        },
    )?;
    let vparts: Vec<(&[Z], f64, Vec<f64>, Vec<f64>)> = if use_vertical { m.harmonics.iter().filter(|g| g.usable_v && !g.zy.is_empty()).map(|g| table(&g.zy, g.hz, t.dwell_s, w)).collect() } else { vec![] };
    if vparts.is_empty() {
        return Ok(out);
    }
    let mut dy = vec![0f32; w * h];
    dy.par_chunks_mut(w).enumerate().for_each(|(y, d)| displacement(&vparts, y, line, strength, d));
    stop.check()?;
    let (across, dy) = (&out, &dy);
    let mut fixed = vec![0f32; w * h];
    fixed.par_chunks_mut(w).enumerate().try_for_each(|(y, o)| {
        stop.check()?;
        const REACH: isize = 4;
        for (x, v) in o.iter_mut().enumerate() {
            // The two samples nearest on each side of this row.
            let target = y as f32;
            let (mut below, mut above) = ([(f32::NEG_INFINITY, 0f32); 2], [(f32::INFINITY, 0f32); 2]);
            for q in (y as isize - REACH).max(0)..=(y as isize + REACH).min(h as isize - 1) {
                let q = q as usize;
                let pos = q as f32 - dy[q * w + x];
                let val = across[q * w + x];
                if pos <= target {
                    if pos > below[0].0 {
                        below[1] = below[0];
                        below[0] = (pos, val);
                    } else if pos > below[1].0 {
                        below[1] = (pos, val);
                    }
                } else if pos < above[0].0 {
                    above[1] = above[0];
                    above[0] = (pos, val);
                } else if pos < above[1].0 {
                    above[1] = (pos, val);
                }
            }
            *v = irregular(target, below, above);
        }
        Ok::<(), Cancelled>(())
    })?;
    Ok(fixed)
}

/// Value at `t` from up to two samples on each side: cubic through four, limited to their
/// range; linear or nearest when there are fewer (at the image edges).
#[inline]
fn irregular(t: f32, below: [(f32, f32); 2], above: [(f32, f32); 2]) -> f32 {
    let (b0, a0) = (below[0], above[0]);
    if !b0.0.is_finite() {
        return a0.1;
    }
    if !a0.0.is_finite() {
        return b0.1;
    }
    let linear = b0.1 + (a0.1 - b0.1) * (t - b0.0) / (a0.0 - b0.0).max(1e-6);
    let (b1, a1) = (below[1], above[1]);
    if !b1.0.is_finite() || !a1.0.is_finite() {
        return linear;
    }
    let nodes = [b1, b0, a0, a1];
    let mut s = 0f32;
    for i in 0..4 {
        let mut l = 1f32;
        for j in 0..4 {
            if i != j {
                let d = nodes[i].0 - nodes[j].0;
                if d.abs() < 1e-3 {
                    return linear;
                }
                l *= (t - nodes[j].0) / d;
            }
        }
        s += l * nodes[i].1;
    }
    let (lo, hi) = nodes.iter().fold((f32::MAX, f32::MIN), |(p, q), n| (p.min(n.1), q.max(n.1)));
    s.clamp(lo, hi)
}

/// cos and sin of the mains phase along a line.
fn table(z: &[Z], hz: f64, dwell: f64, w: usize) -> (&[Z], f64, Vec<f64>, Vec<f64>) {
    let om = TAU * hz;
    let (mut c, mut s) = (Vec::with_capacity(w), Vec::with_capacity(w));
    for x in 0..w {
        let p = om * x as f64 * dwell;
        c.push(p.cos());
        s.push(p.sin());
    }
    (z, om, c, s)
}

fn displacement(parts: &[(&[Z], f64, Vec<f64>, Vec<f64>)], y: usize, line: f64, strength: f64, d: &mut [f32]) {
    d.fill(0.0);
    for (z, om, c, s) in parts {
        let p = om * y as f64 * line;
        let a = zmul(z[y], (p.cos(), p.sin()));
        let (re, im) = (2.0 * strength * a.0, 2.0 * strength * a.1);
        for (v, (cc, ss)) in d.iter_mut().zip(c.iter().zip(s)) {
            *v += (re * cc - im * ss) as f32;
        }
    }
}

/// The displacement at every pixel, for tests.
pub fn displacement_field(m: &Measured, strength: f64, vertical: bool) -> Vec<f32> {
    let t = m.timing;
    let line = if t.sync { 0.0 } else { t.line_s };
    let parts: Vec<(&[Z], f64, Vec<f64>, Vec<f64>)> = m
        .harmonics
        .iter()
        .filter(|g| if vertical { g.usable_v && !g.zy.is_empty() } else { g.usable })
        .map(|g| table(if vertical { &g.zy } else { &g.zx }, g.hz, t.dwell_s, m.w))
        .collect();
    let mut out = vec![0f32; m.w * m.h];
    out.par_chunks_mut(m.w).enumerate().for_each(|(y, d)| displacement(&parts, y, line, strength, d));
    out
}

/// Amplitude left at each harmonic after correction, measured the same way (pixels).
pub fn residual(fixed: &[f32], m: &Measured, stop: &Stop) -> Res<Vec<f64>> {
    if m.timing.sync {
        let again = measure_sync(fixed, m.w, m.h, m.timing, &m.harmonics.iter().map(|g| g.order).collect::<Vec<_>>(), 0, stop)?;
        return Ok(again.harmonics.iter().map(|g| g.amp_px).collect());
    }
    let a = normalised(fixed);
    let lag = super::scanline::usable_lag(&a, m.w, m.h, MAX_LAG);
    let (mut dx, _) = segment_shifts(&a, m.w, m.h, lag, false, stop, &|_| {})?;
    centre(&mut dx, m.h);
    Ok(m.harmonics.iter().map(|g| mean_amp(&demodulate(&dx, m.w, m.h, &m.timing, g.hz)) / line_gain(g.hz, m.timing.line_s).max(MIN_GAIN)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn harmonic(order: u32, usable: bool, h: usize, z: impl Fn(usize) -> Z) -> Harmonic {
        Harmonic {
            order,
            hz: 50.0 * order as f64,
            measured_hz: None,
            amp_px: 0.0,
            score: 9.0,
            usable,
            why: None,
            amp_v_px: 0.0,
            score_v: 0.0,
            usable_v: false,
            zx: (0..h).map(z).collect(),
            zy: vec![],
        }
    }

    fn measured(sync: bool) -> Measured {
        let (w, h) = (256, 200);
        let timing = Timing { dwell_s: 2e-5, line_s: 256.0 * 2e-5 + 3e-4, sync, mains_hz: 50.0 };
        let harmonics = vec![
            harmonic(1, true, h, |y| (0.4 + y as f64 * 1e-3, -0.2)),
            harmonic(2, true, h, |_| (0.1, 0.15)),
            harmonic(3, false, h, |_| (5.0, 5.0)),
        ];
        Measured { harmonics, timing, w, h, lattice_peaks: 0 }
    }

    #[test]
    fn the_curve_is_the_shift_the_correction_uses() {
        for sync in [false, true] {
            let m = measured(sync);
            let c = m.wobble_curve(4001).unwrap();
            assert_eq!(c.parts.len(), 2, "a harmonic that isn't corrected is left out");
            let field = displacement_field(&m, 1.0, false);
            // Along the middle line the curve must match the shift applied to each pixel.
            let y = m.h / 2;
            for x in (0..m.w).step_by(17) {
                let ms = (x as f64 * m.timing.dwell_s * 1e3) as f32;
                let i = c.ms.partition_point(|t| *t < ms).min(c.ms.len() - 1);
                let dt = (c.ms[i] - ms).abs() as f64 * 1e-3;
                // The curve's samples are this far from the pixel's time; the slope is at most
                // the amplitude times the angular frequency.
                let tolerance = dt * TAU * 100.0 * 2.0 + 1e-3;
                assert!(((c.total[i] - field[y * m.w + x]) as f64).abs() < tolerance, "sync {sync}, x {x}: {} against {}", c.total[i], field[y * m.w + x]);
            }
        }
    }

    #[test]
    fn the_total_adds_up_the_harmonics() {
        let c = measured(false).wobble_curve(50).unwrap();
        for i in 0..50 {
            assert!((c.total[i] - c.parts[0].1[i] - c.parts[1].1[i]).abs() < 1e-5);
        }
        assert!(c.ms[0] == 0.0 && (c.ms[49] - 60.0).abs() < 1e-3, "three cycles of 50 Hz");
    }

    #[test]
    fn nothing_corrected_gives_no_curve() {
        let mut m = measured(false);
        m.harmonics.iter_mut().for_each(|g| g.usable = false);
        assert!(m.wobble_curve(50).is_none());
        assert!(m.size_along_scan(50).is_empty());
    }

    #[test]
    fn the_size_along_the_scan_follows_each_line() {
        let m = measured(false);
        let s = m.size_along_scan(1000);
        assert_eq!(s.len(), 2);
        let (hz, line) = &s[0];
        assert_eq!((*hz, line.len()), (50.0, 200));
        let want = 2.0 * (0.4f64 + 120.0 * 1e-3).hypot(0.2);
        assert!((line[120][1] as f64 - want).abs() < 1e-5);
        assert!(m.size_along_scan(50)[0].1.len() <= 51);
    }
}
