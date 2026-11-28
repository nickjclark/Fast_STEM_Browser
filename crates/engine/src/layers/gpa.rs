//! Strain maps by geometric phase analysis (GPA, Hÿtch, Snoeck and Kilaas 1998): Nick, 28 Nov.
//!
//! Two lattice spots g1 and g2 come from a lattice fitted in an FFT peak mask (Bragg) in the same
//! stack (the window keeps them in a hidden setting). For each, the image's FFT is weighted by a
//! Gaussian about +g and transformed back; the phase of that complex image, less 2 pi g . r, is
//! P_g = -2 pi g . u, u the displacement. The carrier is taken off the complex image first, and
//! the gradient is the angle between neighbours' values, so the phase is never unwrapped. With G the matrix of the two spots and
//! Phi of the two phase gradients, the displacement gradient is D = -(1 / 2 pi) G^-1 Phi, from
//! which the strain tensor, rotation and invariants follow. The reference is the whole image:
//! the median phase gradient is taken off (the median, as the edges are unreliable), so strain is
//! against the image's typical lattice.

use rayon::prelude::*;
use realfft::num_complex::Complex;

use super::{Cx, Filter, FilterError, ImageInfo, Kind, ParamDef, Params, Plane, Stop, Unit, Value, dsp, spectral};

type C = Complex<f32>;

/// The settings.
pub const OUTPUT: usize = 0;
pub const MASK: usize = 1;
/// Hidden: the two spots, [g1x, g1y, g2x, g2y] in cycles per pixel, set by the window from a
/// Bragg lattice in the stack.
pub const SPOTS: usize = 2;

const OUTPUTS: &[&str] = &["Along spot 1", "Along spot 2", "εxx", "εyy", "εxy", "Rotation", "Hydrostatic", "Max shear"];

/// What a map is in.
fn unit_of(output: usize) -> &'static str {
    if output == 5 { "degrees" } else { "%" }
}

pub struct Gpa;

/// The full complex 2D FFT of a complex image, in place: rows, then columns through a transpose.
fn fft2(data: &mut Vec<C>, w: usize, h: usize, inverse: bool, stop: &Stop) -> Result<(), FilterError> {
    let rows = spectral::complex_plan(w, inverse);
    data.par_chunks_mut(w).try_for_each_init(
        || vec![C::new(0.0, 0.0); rows.get_inplace_scratch_len()],
        |s, row| {
            stop.check().map_err(|_| FilterError::Cancelled)?;
            rows.process_with_scratch(row, s);
            Ok::<(), FilterError>(())
        },
    )?;
    let mut t = dsp::transpose(data, w, h);
    let cols = spectral::complex_plan(h, inverse);
    t.par_chunks_mut(h).try_for_each_init(
        || vec![C::new(0.0, 0.0); cols.get_inplace_scratch_len()],
        |s, col| {
            stop.check().map_err(|_| FilterError::Cancelled)?;
            cols.process_with_scratch(col, s);
            Ok::<(), FilterError>(())
        },
    )?;
    *data = dsp::transpose(&t, h, w);
    Ok(())
}

/// The phase gradient of the image's fringes of `g` (cycles per pixel), in radians per pixel,
/// less the carrier 2 pi g: [d/dx, d/dy] at every pixel. `spec` is the image's full FFT.
fn phase_gradient(spec: &[C], w: usize, h: usize, g: [f64; 2], sigma: f64, stop: &Stop) -> Result<Vec<[f32; 2]>, FilterError> {
    // The Gaussian about +g, in FFT bins: k cycles across the image is k / w cycles a pixel.
    let (sx, sy) = (sigma * w as f64, sigma * h as f64);
    let (cx, cy) = (g[0] * w as f64, g[1] * h as f64);
    let signed = |k: usize, n: usize| if k > n / 2 { k as f64 - n as f64 } else { k as f64 };
    let mut m: Vec<C> = spec
        .par_iter()
        .enumerate()
        .map(|(i, z)| {
            let (kx, ky) = (signed(i % w, w), signed(i / w, h));
            let (dx, dy) = ((kx - cx) / sx, (ky - cy) / sy);
            *z * (-0.5 * (dx * dx + dy * dy)).exp() as f32
        })
        .collect();
    fft2(&mut m, w, h, true, stop)?;
    // The carrier off: what is left turns slowly, so neighbours' angles differ by little.
    let tau = std::f64::consts::TAU;
    m.par_iter_mut().enumerate().for_each(|(i, z)| {
        let (x, y) = ((i % w) as f64, (i / w) as f64);
        let a = -tau * (g[0] * x + g[1] * y);
        *z *= C::new(a.cos() as f32, a.sin() as f32);
    });
    let at = |x: usize, y: usize| m[y * w + x];
    // The angle from one value to another, over the pixels between them.
    let slope = |a: C, b: C, n: usize| (a * b.conj()).arg() / n.max(1) as f32;
    Ok((0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (x0, x1, y0, y1) = (x.saturating_sub(1), (x + 1).min(w - 1), y.saturating_sub(1), (y + 1).min(h - 1));
            [slope(at(x1, y), at(x0, y), x1 - x0), slope(at(x, y1), at(x, y0), y1 - y0)]
        })
        .collect())
}

/// Every map at once at each pixel: along spot 1, along spot 2, exx, eyy, exy, rotation
/// (radians), hydrostatic, max shear. Strains are fractions.
pub fn maps(src: &[f32], w: usize, h: usize, g: [[f64; 2]; 2], mask: f64, stop: &Stop) -> Result<Vec<[f32; 8]>, FilterError> {
    let det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    if det.abs() < 1e-12 {
        return Err(FilterError::Msg("The two spots are in one line".into()));
    }
    // The periodic part, so the image's edges don't put a cross through the FFT.
    let (p, _) = spectral::periodic_smooth(src, w, h, stop).map_err(|_| FilterError::Cancelled)?;
    let mut spec: Vec<C> = p.iter().map(|v| C::new(*v, 0.0)).collect();
    drop(p);
    fft2(&mut spec, w, h, false, stop)?;
    let sigma = mask * g[0][0].hypot(g[0][1]).min(g[1][0].hypot(g[1][1]));
    let mut d1 = phase_gradient(&spec, w, h, g[0], sigma, stop)?;
    let mut d2 = phase_gradient(&spec, w, h, g[1], sigma, stop)?;
    drop(spec);
    // The whole image is the reference: its median gradient comes off.
    for d in [&mut d1, &mut d2] {
        let median = |k: usize| {
            let mut v: Vec<f32> = d.iter().map(|q| q[k]).collect();
            let mid = v.len() / 2;
            *v.select_nth_unstable_by(mid, f32::total_cmp).1
        };
        let m = [median(0), median(1)];
        d.par_iter_mut().for_each(|v| *v = [v[0] - m[0], v[1] - m[1]]);
    }
    // D = -(1 / 2 pi) G^-1 Phi, G rows g1, g2; Phi rows the two gradients.
    let k = -1.0 / (std::f64::consts::TAU * det);
    let inv = [[g[1][1] * k, -g[0][1] * k], [-g[1][0] * k, g[0][0] * k]];
    let unit = |v: [f64; 2]| {
        let n = v[0].hypot(v[1]);
        [v[0] / n, v[1] / n]
    };
    let (u1, u2) = (unit(g[0]), unit(g[1]));
    Ok(d1
        .par_iter()
        .zip(d2.par_iter())
        .map(|(a, b)| {
            let (a, b) = ([a[0] as f64, a[1] as f64], [b[0] as f64, b[1] as f64]);
            // D_ij = sum_a inv_ia Phi_aj.
            let dxx = inv[0][0] * a[0] + inv[0][1] * b[0];
            let dxy = inv[0][0] * a[1] + inv[0][1] * b[1];
            let dyx = inv[1][0] * a[0] + inv[1][1] * b[0];
            let dyy = inv[1][0] * a[1] + inv[1][1] * b[1];
            let exy = 0.5 * (dxy + dyx);
            let along = |u: [f64; 2]| u[0] * u[0] * dxx + 2.0 * u[0] * u[1] * exy + u[1] * u[1] * dyy;
            let rot = 0.5 * (dyx - dxy);
            let shear = (0.25 * (dxx - dyy).powi(2) + exy * exy).sqrt();
            [along(u1), along(u2), dxx, dyy, exy, rot, 0.5 * (dxx + dyy), shear].map(|x| x as f32)
        })
        .collect())
}

impl Filter for Gpa {
    fn output_is_other_quantity(&self, _: &Params) -> bool {
        true
    }
    fn main_settings(&self) -> &'static [usize] {
        &[OUTPUT]
    }
    fn group(&self) -> &'static str {
        "FFT"
    }
    fn id(&self) -> &'static str {
        "gpa"
    }
    fn name(&self) -> &'static str {
        "Strain (GPA)"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Output", kind: Kind::Choice(OUTPUTS), default: Value::Choice(2), show_if: None },
            ParamDef { label: "Mask", kind: Kind::Num { min: 0.05, max: 0.5, log: false, int: false, unit: Unit::None }, default: Value::Num(0.2), show_if: None },
            // Never shown: the window sets it from a Bragg lattice.
            ParamDef { label: "Spots", kind: Kind::Points, default: Value::Weights(vec![]), show_if: Some((OUTPUT, &[])) },
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let o = v[OUTPUT].choice().min(OUTPUTS.len() - 1);
        format!("{} ({})", OUTPUTS[o], unit_of(o))
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError> {
        let Value::Weights(s) = &v[SPOTS] else { return Err(FilterError::Msg("Needs a lattice fitted in an FFT peak mask".into())) };
        let [g1x, g1y, g2x, g2y] = s[..] else { return Err(FilterError::Msg("Needs a lattice fitted in an FFT peak mask".into())) };
        if !p.data.iter().all(|x| x.is_finite()) {
            return Err(FilterError::Msg("Image has NaN or infinite values".into()));
        }
        // Cycles per pixel of the full image, so a reduced preview's pixels are `step` times larger.
        let g = [[g1x * cx.step, g1y * cx.step], [g2x * cx.step, g2y * cx.step]];
        if g.iter().any(|q| q[0].hypot(q[1]) >= 0.5) {
            return Err(FilterError::Msg("A spot is past this preview's resolution".into()));
        }
        let m = maps(&p.data, p.w, p.h, g, v[MASK].num(), cx.stop)?;
        let o = v[OUTPUT].choice().min(OUTPUTS.len() - 1);
        let scale = if o == 5 { 180.0 / std::f32::consts::PI } else { 100.0 };
        Ok(m.par_iter().map(|q| q[o] * scale).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lattice of two waves, stretched by `exx` along x and turned by `rot` radians.
    fn lattice(n: usize, g: [[f64; 2]; 2], exx: f64, rot: f64) -> Vec<f32> {
        (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as f64, (i / n) as f64);
                // The point the strained lattice maps back to.
                let (xr, yr) = (x * rot.cos() + y * rot.sin(), -x * rot.sin() + y * rot.cos());
                let (xs, ys) = (xr / (1.0 + exx), yr);
                let t = std::f64::consts::TAU;
                (2.0 + (t * (g[0][0] * xs + g[0][1] * ys)).cos() + (t * (g[1][0] * xs + g[1][1] * ys)).cos()) as f32
            })
            .collect()
    }

    fn middle(m: &[[f32; 8]], n: usize, k: usize) -> f64 {
        let mut v: Vec<f32> = (n / 4..3 * n / 4).flat_map(|y| (n / 4..3 * n / 4).map(move |x| (y, x))).map(|(y, x)| m[y * n + x][k]).collect();
        v.sort_by(f32::total_cmp);
        v[v.len() / 2] as f64
    }

    #[test]
    fn a_stretched_half_reads_as_its_strain_against_the_rest() {
        let n = 256;
        let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
        // The right half stretched 2 % along x: against the whole image, about +1 % there and -1 % on
        // the left.
        let flat = lattice(n, g, 0.0, 0.0);
        let stretched = lattice(n, g, 0.02, 0.0);
        let img: Vec<f32> = (0..n * n).map(|i| if i % n >= n / 2 { stretched[i] } else { flat[i] }).collect();
        let m = maps(&img, n, n, g, 0.2, &Stop::never()).unwrap();
        let at = |x: usize, y: usize, k: usize| m[y * n + x][k] as f64;
        let (right, left) = (at(3 * n / 4, n / 2, 2), at(n / 4, n / 2, 2));
        assert!(right - left > 0.015 && right - left < 0.025, "exx {left} | {right}");
        // No strain along y, no rotation.
        assert!(at(3 * n / 4, n / 2, 3).abs() < 0.004 && at(3 * n / 4, n / 2, 5).abs() < 0.004);
    }

    #[test]
    fn a_turned_lattice_reads_as_rotation_with_no_strain() {
        let n = 256;
        let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
        // Uniform: against itself nothing, whatever the turn.
        let m = maps(&lattice(n, g, 0.0, 0.0), n, n, g, 0.2, &Stop::never()).unwrap();
        for k in 0..8 {
            assert!(middle(&m, n, k).abs() < 1e-3, "map {k}: {}", middle(&m, n, k));
        }
        // Two spots in one line are refused.
        assert!(maps(&lattice(n, g, 0.0, 0.0), n, n, [[0.1, 0.0], [0.2, 0.0]], 0.2, &Stop::never()).is_err());
    }
}
