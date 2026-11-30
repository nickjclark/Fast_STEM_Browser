//! Scan-line correction, along the fast-scan direction (rows here; columns are handled by
//! transposing). Two independent parts:
//!
//! - **Brightness.** Each line's median is compared with a running median of its neighbours.
//!   Atom rows parallel to the scan make genuine, regular line-to-line differences; these show
//!   as sharp peaks in the 1-D spectrum of the series and are kept. Only the irregular part is
//!   removed.
//! - **Shift.** Each line is cross-correlated with the mean of the two lines on either side.
//!   A symmetric reference leaves a steady tilt of the lattice at zero shift. The second line
//!   from each end uses the one line on either side. The end line has neighbours on one side
//!   only, so its offset from the next line is measured and the usual step between lines there
//!   is taken off. Slow trends and regular patterns in the estimated shifts are kept; only the
//!   fast, irregular part is removed.

use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use super::dsp::{Res, reflect, transpose};
use super::{Cancelled, Stop};

/// Lines on each side in the running median of the line brightness.
const TREND_HALF: usize = 20;
/// Lines on each side in the running mean that smooths that median.
const TREND_SMOOTH_HALF: usize = 50;
/// Lines on each side in the running mean of the shifts.
const SHIFT_TREND_HALF: usize = 40;
/// Largest shift looked for, in pixels.
const MAX_SHIFT: usize = 6;
/// A spectral peak this many times the median power counts as a real, regular pattern.
const PEAK_RATIO: f64 = 25.0;
/// At most this many regular components are kept.
const MAX_COMPONENTS: usize = 24;
/// Passes of shift estimation. Each pass compares a line with its already-aligned neighbours.
const SHIFT_PASSES: usize = 10;
/// A line is only moved if it correlates at least this well with its neighbours. Lines between
/// atom rows hold little but noise, and their apparent shift means nothing.
const MIN_CORRELATION: f32 = 0.35;
/// Lines next to each end used to measure the usual step from one line to the next.
const END_STEP_LINES: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub brightness: bool,
    pub shift: bool,
    /// 0 to 1: how much of the estimated error to remove.
    pub strength: f32,
}

pub struct Corrected {
    pub image: Vec<f32>,
    /// Brightness removed from each line.
    pub offsets: Vec<f32>,
    /// Sideways shift removed from each line, in pixels.
    pub shifts: Vec<f32>,
}

fn running_median(v: &[f32], half: usize) -> Vec<f32> {
    let n = v.len();
    (0..n)
        .into_par_iter()
        .map_init(Vec::new, |t: &mut Vec<f32>, i| {
            t.clear();
            for k in -(half as isize)..=half as isize {
                t.push(v[reflect(i as isize + k, n)]);
            }
            let m = t.len() / 2;
            *t.select_nth_unstable_by(m, f32::total_cmp).1
        })
        .collect()
}

fn running_mean(v: &[f32], half: usize) -> Vec<f32> {
    let n = v.len();
    (0..n)
        .map(|i| {
            let mut s = 0f64;
            for k in -(half as isize)..=half as isize {
                s += v[reflect(i as isize + k, n)] as f64;
            }
            (s / (2 * half + 1) as f64) as f32
        })
        .collect()
}

/// Split a series into its regular (sharp spectral peaks) and irregular parts. Peaks are taken
/// one at a time, strongest first: the frequency is refined, a sinusoid is fitted by least
/// squares and subtracted. Returns (regular, irregular).
pub fn split_periodic(series: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = series.len();
    let mut rest: Vec<f64> = series.iter().map(|v| *v as f64).collect();
    let mut regular = vec![0f64; n];
    if n < 16 {
        return (vec![0.0; n], series.to_vec());
    }
    let nfft = (2 * n).next_power_of_two();
    let plan = RealFftPlanner::<f64>::new().plan_fft_forward(nfft);
    let hann: Vec<f64> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64 + 0.5) / n as f64).cos()).collect();
    let mut input = vec![0f64; nfft];
    let mut spec = vec![Complex::new(0f64, 0f64); nfft / 2 + 1];
    let mut scratch = vec![Complex::new(0f64, 0f64); plan.get_scratch_len()];
    // Skip the lowest frequencies: fewer than about three cycles over the series is a trend.
    let first = 3 * nfft / n;
    for _ in 0..MAX_COMPONENTS {
        let mean = rest.iter().sum::<f64>() / n as f64;
        input.fill(0.0);
        for i in 0..n {
            input[i] = (rest[i] - mean) * hann[i];
        }
        plan.process_with_scratch(&mut input, &mut spec, &mut scratch).expect("fft sizes");
        let power: Vec<f64> = spec.iter().map(|z| z.norm_sqr()).collect();
        if power.len() <= first + 2 {
            break;
        }
        let mut sorted = power[first..].to_vec();
        let mid = sorted.len() / 2;
        let med = *sorted.select_nth_unstable_by(mid, f64::total_cmp).1;
        let Some(k) = (first..power.len() - 1).max_by(|&a, &b| power[a].total_cmp(&power[b])) else { break };
        if med <= 0.0 || power[k] < PEAK_RATIO * med {
            break;
        }
        // Refine the frequency with a parabola through the log power.
        let (a, b, c) = (power[k - 1].max(1e-300).ln(), power[k].max(1e-300).ln(), power[k + 1].max(1e-300).ln());
        let den = a - 2.0 * b + c;
        let delta = if den.abs() > 1e-12 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 };
        let om = 2.0 * std::f64::consts::PI * (k as f64 + delta) / nfft as f64;
        // Least-squares fit of a cos + b sin + c.
        let (mut cc, mut ss, mut cs, mut c1, mut s1, mut yc, mut ys, mut y1) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        for (i, y) in rest.iter().enumerate() {
            let (s, c) = (om * i as f64).sin_cos();
            cc += c * c;
            ss += s * s;
            cs += c * s;
            c1 += c;
            s1 += s;
            yc += y * c;
            ys += y * s;
            y1 += y;
        }
        let m = [[cc, cs, c1], [cs, ss, s1], [c1, s1, n as f64]];
        let Some([p, q, _]) = solve3(m, [yc, ys, y1]) else { break };
        for i in 0..n {
            let (s, c) = (om * i as f64).sin_cos();
            let v = p * c + q * s;
            rest[i] -= v;
            regular[i] += v;
        }
    }
    // A constant is not a line-to-line error: it belongs with the part that is kept.
    let mean = rest.iter().sum::<f64>() / n as f64;
    for (a, b) in rest.iter_mut().zip(regular.iter_mut()) {
        *a -= mean;
        *b += mean;
    }
    (regular.iter().map(|v| *v as f32).collect(), rest.iter().map(|v| *v as f32).collect())
}

fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for i in 0..3 {
        let p = (i..3).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))?;
        a.swap(i, p);
        b.swap(i, p);
        if a[i][i].abs() < 1e-12 {
            return None;
        }
        for r in i + 1..3 {
            let f = a[r][i] / a[i][i];
            for c in i..3 {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut x = [0f64; 3];
    for i in (0..3).rev() {
        let mut v = b[i];
        for c in i + 1..3 {
            v -= a[i][c] * x[c];
        }
        x[i] = v / a[i][i];
    }
    Some(x)
}

/// The largest shift that can be told apart from the next repeat of the pattern along the
/// lines: under half the strongest period, and at most `MAX_SHIFT`.
pub(crate) fn usable_lag(src: &[f32], w: usize, h: usize, max: usize) -> usize {
    let plan = RealFftPlanner::<f32>::new().plan_fft_forward(w);
    let mut spec = vec![Complex::new(0f32, 0f32); w / 2 + 1];
    let mut scratch = vec![Complex::new(0f32, 0f32); plan.get_scratch_len()];
    let mut line = vec![0f32; w];
    let mut power = vec![0f64; w / 2 + 1];
    let every = (h / 64).max(1);
    for y in (0..h).step_by(every) {
        let row = &src[y * w..(y + 1) * w];
        let m = row.iter().sum::<f32>() / w as f32;
        for (i, (o, v)) in line.iter_mut().zip(row).enumerate() {
            let t = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (i as f32 + 0.5) / w as f32).cos();
            *o = (*v - m) * t;
        }
        plan.process_with_scratch(&mut line, &mut spec, &mut scratch).expect("fft sizes");
        for (a, z) in power.iter_mut().zip(&spec) {
            *a += z.norm_sqr() as f64;
        }
    }
    // Ignore variations slower than a quarter of the line.
    let first = 4.min(power.len() - 1);
    let mut sorted = power[first..].to_vec();
    if sorted.is_empty() {
        return max;
    }
    let mid = sorted.len() / 2;
    let med = *sorted.select_nth_unstable_by(mid, f64::total_cmp).1;
    let Some(k) = (first..power.len()).max_by(|&a, &b| power[a].total_cmp(&power[b])) else { return max };
    if med <= 0.0 || power[k] < 8.0 * med {
        return max;
    }
    ((0.45 * w as f64 / k as f64) as usize).clamp(1, max)
}

/// How far `line` is displaced relative to `reference`, to a fraction of a pixel, looking up
/// to `s` pixels each way. Zero if the two don't correlate well.
fn line_shift(line: &[f32], reference: &[f32], s: usize) -> f32 {
    measure_shift(line, reference, s, None).unwrap_or(0.0)
}

/// As [`line_shift`], with `None` if the two don't correlate well. With `near` (a position and a
/// distance), the peak is looked for only that close to the position.
fn measure_shift(line: &[f32], reference: &[f32], s: usize, near: Option<(f32, f32)>) -> Option<f32> {
    let n = line.len();
    if n < 4 * s + 4 {
        return None;
    }
    let ml = line.iter().sum::<f32>() / n as f32;
    let mr = reference.iter().sum::<f32>() / n as f32;
    // Both lines less their means, once, in this thread's buffers.
    CENTRED.with_borrow_mut(|(lc, rc)| {
        lc.clear();
        lc.extend(line.iter().map(|x| x - ml));
        rc.clear();
        rc.extend(reference[s..n - s].iter().map(|y| y - mr));
        let mut c = [0f32; 2 * MAX_SHIFT + 1];
        for (k, o) in c[..2 * s + 1].iter_mut().enumerate() {
            // line[x + lag] against reference[x], with lag = k - s.
            *o = dot(&lc[k..k + n - 2 * s], rc);
        }
        let c = &c[..2 * s + 1];
        let allowed = |k: usize| near.is_none_or(|(at, reach)| (k as f32 - s as f32 - at).abs() <= reach);
        let best = (0..c.len()).filter(|&k| allowed(k)).max_by(|&a, &b| c[a].total_cmp(&c[b]))?;
        let a = &lc[best..best + n - 2 * s];
        let (ell, err) = (dot(a, a), dot(rc, rc));
        peak(c, best, s, ell, err)
    })
}

thread_local! {
    /// A line and its reference less their means, for `measure_shift`.
    static CENTRED: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// The sum of `a[i] * b[i]`, in eight running sums so that it vectorises (a single running sum
/// can't be reordered, so it went one value at a time).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut s = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum::<f32>() + tail
}

/// The best lag's position to a fraction of a pixel, from the correlations `c` around it, or
/// `None` if the correlation there is too weak (`ell`, `err`: the two lines' sums of squares).
fn peak(c: &[f32], best: usize, s: usize, ell: f32, err: f32) -> Option<f32> {
    if c[best] <= MIN_CORRELATION * (ell * err).sqrt() {
        return None;
    }
    let mut pos = best as f32 - s as f32;
    if best > 0 && best + 1 < c.len() {
        let den = c[best - 1] - 2.0 * c[best] + c[best + 1];
        if den < 0.0 {
            pos += (0.5 * (c[best - 1] - c[best + 1]) / den).clamp(-0.5, 0.5);
        }
    }
    Some(pos)
}

/// The shift of an end line, which has neighbours on one side only. Compared with the next line
/// alone, a tilted lattice reads as a shift of one line's step. So the usual step, the median over
/// the lines just inside the end, is taken off, and the peak is looked for near that step: on a
/// short period the next repeat of the pattern can otherwise look like a better match.
fn end_line_shift(al: &[f32], w: usize, h: usize, y: usize, lag: usize) -> f32 {
    let inward: isize = if y == 0 { 1 } else { -1 };
    let line = |k: usize| {
        let q = (y as isize + k as isize * inward) as usize;
        &al[q * w..(q + 1) * w]
    };
    let reach = END_STEP_LINES.min(h / 2 - 1);
    let mut steps: Vec<f32> = (1..reach).filter_map(|k| measure_shift(line(k), line(k + 1), lag, None)).collect();
    let step = if steps.is_empty() {
        0.0
    } else {
        let mid = steps.len() / 2;
        *steps.select_nth_unstable_by(mid, f32::total_cmp).1
    };
    measure_shift(line(0), line(1), lag, Some((step, lag.div_ceil(2) as f32))).map_or(0.0, |v| v - step)
}

/// Move a line by `-t` pixels (so content displaced by `t` returns), with cubic interpolation
/// and mirrored ends. `pad` is a buffer for the line with its mirrored ends, made once: mirroring
/// each sample read took an integer division per read.
fn unshift(src: &[f32], t: f32, out: &mut [f32], pad: &mut Vec<f32>) {
    let n = src.len();
    let whole = t.floor();
    let f = t - whole;
    let k = whole as isize;
    // Samples x + k - 1 to x + k + 2 are read for x in 0..n.
    let m = k.unsigned_abs() + 3;
    pad.clear();
    pad.extend((0..m).map(|i| src[reflect(i as isize - m as isize, n)]));
    pad.extend_from_slice(src);
    pad.extend((0..m).map(|i| src[reflect((n + i) as isize, n)]));
    // src[i] is pad[i + m]; sample x + k is pad[x + base].
    let base = (m as isize + k) as usize;
    if f.abs() < 1e-4 {
        out.copy_from_slice(&pad[base..base + n]);
        return;
    }
    // Catmull-Rom weights.
    let (f2, f3) = (f * f, f * f * f);
    let wa = -0.5 * f3 + f2 - 0.5 * f;
    let wb = 1.5 * f3 - 2.5 * f2 + 1.0;
    let wc = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
    let wd = 0.5 * f3 - 0.5 * f2;
    let (a, b, c, d) = (&pad[base - 1..base - 1 + n], &pad[base..base + n], &pad[base + 1..base + 1 + n], &pad[base + 2..base + 2 + n]);
    for (x, o) in out.iter_mut().enumerate() {
        *o = wa * a[x] + wb * b[x] + wc * c[x] + wd * d[x];
    }
}

fn estimate_shifts(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    let lag = usable_lag(src, w, h, MAX_SHIFT);
    let mut total = vec![0f32; h];
    let mut aligned = src.to_vec();
    for _ in 0..SHIFT_PASSES {
        let al = &aligned;
        let d: Vec<f32> = (0..h)
            .into_par_iter()
            .map_init(
                || vec![0f32; w],
                |r, y| {
                    if stop.stale() {
                        return 0.0;
                    }
                    // Only neighbours that exist on both sides, so the reference stays centred.
                    let reach = y.min(h - 1 - y).min(2);
                    if reach == 0 {
                        return end_line_shift(al, w, h, y, lag);
                    }
                    r.fill(0.0);
                    let share = 0.5 / reach as f32;
                    for k in 1..=reach {
                        for q in [y - k, y + k] {
                            for (a, b) in r.iter_mut().zip(&al[q * w..(q + 1) * w]) {
                                *a += *b * share;
                            }
                        }
                    }
                    line_shift(&al[y * w..(y + 1) * w], r, lag)
                },
            )
            .collect();
        stop.check()?;
        for (t, v) in total.iter_mut().zip(&d) {
            *t += *v;
        }
        let tot = &total;
        aligned.par_chunks_mut(w).enumerate().for_each_init(Vec::new, |pad, (y, o)| unshift(&src[y * w..(y + 1) * w], tot[y], o, pad));
    }
    Ok(total)
}

/// Mean of the middle half of the values. Like a median it ignores atoms and hot pixels, but on
/// low-count images it isn't stuck on whole numbers, which would add stripes. Reorders `t`.
fn middle_mean(t: &mut [f32]) -> f32 {
    let (lo, hi) = (t.len() / 4, t.len() - t.len() / 4);
    t.select_nth_unstable_by(lo, f32::total_cmp);
    t[lo..].select_nth_unstable_by(hi - lo - 1, f32::total_cmp);
    let (sum, n) = t[lo..hi].iter().filter(|v| v.is_finite()).fold((0f64, 0usize), |(s, n), v| (s + *v as f64, n + 1));
    if n > 0 { (sum / n as f64) as f32 } else { 0.0 }
}

/// Each row's shift to remove at full Strength: the slow part of a correction, which Strength
/// doesn't change. Zero for images too small to measure.
fn row_shifts(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    if w < 4 * MAX_SHIFT || h < 8 {
        return Ok(vec![0f32; h]);
    }
    let est = estimate_shifts(src, w, h, stop)?;
    // Keep the slow trend, then the regular part.
    let trend = running_mean(&est, SHIFT_TREND_HALF);
    let fast: Vec<f32> = est.iter().zip(&trend).map(|(a, b)| a - b).collect();
    Ok(split_periodic(&fast).1)
}

/// Each scan line's shift to remove at full Strength, along rows (`columns` false) or columns:
/// kept, a Strength move needs only [`correct_with`].
pub fn line_shifts(src: &[f32], w: usize, h: usize, columns: bool, stop: &Stop) -> Res<Vec<f32>> {
    if !columns {
        return row_shifts(src, w, h, stop);
    }
    row_shifts(&transpose(src, w, h), h, w, stop)
}

/// Correct scan lines that run along the rows.
pub fn correct_rows(src: &[f32], w: usize, h: usize, o: Options, stop: &Stop) -> Res<Corrected> {
    correct_rows_with(src, w, h, o, None, stop)
}

/// As [`correct_rows`], with each row's shift at full Strength from [`line_shifts`] if given.
fn correct_rows_with(src: &[f32], w: usize, h: usize, o: Options, full: Option<&[f32]>, stop: &Stop) -> Res<Corrected> {
    let mut image = src.to_vec();
    let mut shifts = vec![0f32; h];
    if o.shift && w >= 4 * MAX_SHIFT && h >= 8 {
        let measured;
        let full = match full {
            Some(f) if f.len() == h => f,
            _ => {
                measured = row_shifts(src, w, h, stop)?;
                &measured
            }
        };
        shifts = full.iter().map(|v| v * o.strength).collect();
        let sh = &shifts;
        image.par_chunks_mut(w).enumerate().try_for_each_init(Vec::new, |pad, (y, out)| {
            stop.check()?;
            if sh[y].abs() > 1e-3 {
                unshift(&src[y * w..(y + 1) * w], sh[y], out, pad);
            }
            Ok::<(), Cancelled>(())
        })?;
    }
    let mut offsets = vec![0f32; h];
    if o.brightness && h >= 8 {
        let levels: Vec<f32> = image
            .par_chunks(w)
            .map_init(Vec::new, |t: &mut Vec<f32>, row| {
                t.clear();
                t.extend_from_slice(row);
                middle_mean(t)
            })
            .collect();
        stop.check()?;
        let trend = running_mean(&running_median(&levels, TREND_HALF), TREND_SMOOTH_HALF);
        let e: Vec<f32> = levels.iter().zip(&trend).map(|(a, b)| a - b).collect();
        let (_, irregular) = split_periodic(&e);
        offsets = irregular.iter().map(|v| v * o.strength).collect();
        let of = &offsets;
        image.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for v in row.iter_mut() {
                *v -= of[y];
            }
        });
    }
    Ok(Corrected { image, offsets, shifts })
}

/// Correct scan lines along rows (`columns` false) or columns.
pub fn correct(src: &[f32], w: usize, h: usize, columns: bool, o: Options, stop: &Stop) -> Res<Corrected> {
    correct_with(src, w, h, columns, o, None, stop)
}

/// As [`correct`], with each line's shift at full Strength from [`line_shifts`] if given.
pub fn correct_with(src: &[f32], w: usize, h: usize, columns: bool, o: Options, full: Option<&[f32]>, stop: &Stop) -> Res<Corrected> {
    if !columns {
        return correct_rows_with(src, w, h, o, full, stop);
    }
    let t = transpose(src, w, h);
    let mut c = correct_rows_with(&t, h, w, o, full, stop)?;
    c.image = transpose(&c.image, h, w);
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A perfect tilted lattice with these periods along and across the lines, each line then
    /// displaced by `error[y]` pixels.
    fn tilted(n: usize, along: f64, across: f64, error: &[f64]) -> Vec<f32> {
        let tau = std::f64::consts::TAU;
        (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as f64, (i / n) as f64);
                (100.0 + 20.0 * ((x - error[i / n]) * tau / along + y * tau / across).cos()) as f32
            })
            .collect()
    }

    const SHIFT_ONLY: Options = Options { brightness: false, shift: true, strength: 1.0 };

    #[test]
    fn a_perfect_tilted_lattice_does_not_move() {
        let n = 512;
        for (along, across) in [(11.0, 17.0), (9.0, 31.0), (13.0, 23.0), (20.0, 13.0), (7.0, 19.0)] {
            let c = correct_rows(&tilted(n, along, across, &vec![0.0; n]), n, n, SHIFT_ONLY, &Stop::never()).unwrap();
            let most = c.shifts.iter().fold(0f32, |a, v| a.max(v.abs()));
            assert!(most < 0.1, "periods {along} / {across}: a line moved {most} px");
        }
    }

    #[test]
    fn a_real_error_on_the_end_lines_is_still_removed() {
        let n = 512;
        for (along, across) in [(11.0, 17.0), (13.0, 23.0)] {
            let mut error = vec![0.0; n];
            (error[0], error[1], error[n - 2], error[n - 1]) = (1.5, -0.8, 0.9, -1.2);
            let c = correct_rows(&tilted(n, along, across, &error), n, n, SHIFT_ONLY, &Stop::never()).unwrap();
            for y in [0, 1, n - 2, n - 1] {
                assert!((c.shifts[y] as f64 - error[y]).abs() < 0.25, "periods {along} / {across}, line {y}: {} found, {} put in", c.shifts[y], error[y]);
            }
        }
    }
}
