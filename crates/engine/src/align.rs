//! The shift between two images of one place: phase correlation of both (each to zero mean and
//! under a Hann window), the peak refined to a fraction of a pixel by a parabola through its
//! neighbours. Inverted contrast gives a negative peak, so the larger of the positive and the
//! negative peak is taken, and the result says which it was.

use crate::fft::{Spectrum, irfft2, rfft2};
use crate::filters::Plane;
use crate::task::Stop;

/// What [`shift_between`] found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shift {
    /// How far to move Moving, in pixels, to lie on Fixed: a feature at `(x, y)` in Moving is at
    /// `(x + dx, y + dy)` in Fixed. Images of different sizes are compared with the smaller one
    /// placed at the middle of the larger, and the shift is from there.
    pub dx: f64,
    pub dy: f64,
    /// The peak over the mean of the rest of the correlation. Near 1 for images with nothing in
    /// common; tens or more for a match.
    pub strength: f64,
    /// The larger peak was the negative one: the contrast of Moving is the opposite of Fixed's.
    pub inverted: bool,
}

/// `p` to zero mean, under a Hann window over its own extent, in the middle of `ow` x `oh` zeros.
fn prepared(p: &Plane, ow: usize, oh: usize) -> Vec<f32> {
    let (w, h) = (p.w, p.h);
    let mean = p.data.iter().map(|&v| v as f64).sum::<f64>() / (w * h).max(1) as f64;
    let hann = |i: usize, n: usize| 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64 + 0.5) / n as f64).cos();
    let wx: Vec<f64> = (0..w).map(|i| hann(i, w)).collect();
    let (x0, y0) = ((ow - w) / 2, (oh - h) / 2);
    let mut out = vec![0f32; ow * oh];
    for y in 0..h {
        let wy = hann(y, h);
        let row = &mut out[(y0 + y) * ow + x0..(y0 + y) * ow + x0 + w];
        for (x, o) in row.iter_mut().enumerate() {
            *o = ((p.data[y * w + x] as f64 - mean) * wy * wx[x]) as f32;
        }
    }
    out
}

/// How the peak is placed between pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Refine {
    /// A parabola through the peak and the pixel either side.
    Parabola,
    /// The shape a shift of a whole image gives, a sinc: the offset is the larger neighbour over
    /// the sum of it and the peak. A neighbour of the opposite sign falls back to the parabola.
    Sinc,
}

/// How [`shift_between_with`] works. `whiten` is the power of the cross-power's size that is
/// divided out: 1 keeps only the phase, 0 is the plain cross-correlation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub whiten: f32,
    pub refine: Refine,
}

/// The offset of a peak from its whole-pixel position, from the values either side of it.
fn refined(how: Refine, a: f32, b: f32, c: f32) -> f64 {
    let parabola = || {
        let d = a as f64 - 2.0 * b as f64 + c as f64;
        if d == 0.0 { 0.0 } else { (0.5 * (a as f64 - c as f64) / d).clamp(-0.5, 0.5) }
    };
    if how == Refine::Sinc && b > 0.0 {
        let (side, n) = if c >= a { (1.0, c) } else { (-1.0, a) };
        if n > 0.0 {
            return side * (n / (n + b)) as f64;
        }
    }
    parabola()
}

/// The shift that puts `moving` on `fixed`. Both are brought to the larger size (the smaller
/// placed at the middle) and to zero mean under a Hann window; the correlation keeps only the
/// phase of their cross-power, so a sharp peak stands where they agree.
pub fn shift_between(fixed: &Plane, moving: &Plane) -> Shift {
    shift_between_with(fixed, moving, Settings { whiten: 1.0, refine: Refine::Parabola })
}

/// As [`shift_between`], with the way it works chosen.
pub fn shift_between_with(fixed: &Plane, moving: &Plane, how: Settings) -> Shift {
    let (w, h) = (fixed.w.max(moving.w), fixed.h.max(moving.h));
    let stop = Stop::never();
    let f = rfft2(&prepared(fixed, w, h), w, h, &stop).expect("not stopped");
    let g = rfft2(&prepared(moving, w, h), w, h, &stop).expect("not stopped");
    let mut cross: Vec<_> = f.data.iter().zip(&g.data).map(|(a, b)| a * b.conj()).collect();
    let top = cross.iter().map(|c| c.norm()).fold(0f32, f32::max);
    for c in &mut cross {
        let n = c.norm();
        *c = if n > top * 1e-6 { *c / n.powf(how.whiten) } else { 0.0.into() };
    }
    let r = irfft2(Spectrum { nx: f.nx, h: f.h, data: cross }, w, h, &stop).expect("not stopped");
    let (mut hi, mut lo) = (0usize, 0usize);
    for (i, &v) in r.iter().enumerate() {
        if v > r[hi] {
            hi = i;
        }
        if v < r[lo] {
            lo = i;
        }
    }
    let inverted = -r[lo] > r[hi];
    let (at, sign) = if inverted { (lo, -1.0f32) } else { (hi, 1.0f32) };
    let (px, py) = (at % w, at / w);
    let v = |x: usize, y: usize| sign * r[(y % h) * w + x % w];
    let ox = refined(how.refine, v(px + w - 1, py), v(px, py), v(px + 1, py));
    let oy = refined(how.refine, v(px, py + h - 1), v(px, py), v(px, py + 1));
    // The rest: everything outside the 3 x 3 around the peak.
    let (mut sum, mut n) = (0f64, 0usize);
    for y in 0..h {
        let near_y = (y + h - py) % h <= 1 || (py + h - y) % h <= 1;
        for x in 0..w {
            let near_x = (x + w - px) % w <= 1 || (px + w - x) % w <= 1;
            if !(near_x && near_y) {
                sum += r[y * w + x].abs() as f64;
                n += 1;
            }
        }
    }
    let rest = if n > 0 { sum / n as f64 } else { 0.0 };
    let peak = v(px, py).abs() as f64;
    let wrap = |p: usize, n: usize| if p > n / 2 { p as f64 - n as f64 } else { p as f64 };
    Shift { dx: wrap(px, w) + ox, dy: wrap(py, h) + oy, strength: if rest > 0.0 { peak / rest } else { f64::INFINITY }, inverted }
}

/// `p` moved by `(dx, dy)` pixels, fractions included, by a shift of its Fourier transform: what
/// leaves one edge comes back at the other.
pub fn moved(p: &Plane, dx: f64, dy: f64) -> Vec<f32> {
    let (w, h) = (p.w, p.h);
    let stop = Stop::never();
    let mut s = rfft2(&p.data, w, h, &stop).expect("not stopped");
    for kx in 0..s.nx {
        for ky in 0..s.h {
            let k = if ky > h / 2 { ky as f64 - h as f64 } else { ky as f64 };
            let a = -std::f64::consts::TAU * (kx as f64 * dx / w as f64 + k * dy / h as f64);
            let rot = crate::fft::C::new(a.cos() as f32, a.sin() as f32);
            s.data[kx * h + ky] *= rot;
        }
    }
    irfft2(s, w, h, &stop).expect("not stopped")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured image: many soft blobs at made-up places.
    fn blobs(w: usize, h: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let spots: Vec<(f64, f64, f64, f64)> = (0..60).map(|_| (next() * w as f64, next() * h as f64, 2.0 + next() * 5.0, next() + 0.2)).collect();
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                spots.iter().map(|&(cx, cy, r, a)| a * (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * r * r)).exp()).sum::<f64>() as f32
            })
            .collect()
    }

    /// The part of `src` (`w` wide) from `(x0, y0)`, `cw` x `ch`.
    fn crop(src: &[f32], w: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<f32> {
        (0..ch).flat_map(|y| src[(y0 + y) * w + x0..(y0 + y) * w + x0 + cw].iter().copied()).collect()
    }

    #[test]
    fn a_whole_pixel_shift_is_found() {
        let fixed = Plane::new(128, 96, blobs(128, 96, 1));
        let moving = Plane::new(128, 96, moved(&fixed, 7.0, -4.0));
        let s = shift_between(&fixed, &moving);
        assert!((s.dx + 7.0).abs() < 0.15 && (s.dy - 4.0).abs() < 0.15, "{s:?}");
        assert!(!s.inverted && s.strength > 10.0, "{s:?}");
    }

    #[test]
    fn a_shift_to_a_fraction_of_a_pixel_is_found() {
        let fixed = Plane::new(128, 128, blobs(128, 128, 2));
        let moving = Plane::new(128, 128, moved(&fixed, 10.5, 2.25));
        let s = shift_between(&fixed, &moving);
        assert!((s.dx + 10.5).abs() < 0.2 && (s.dy + 2.25).abs() < 0.2, "{s:?}");
    }

    #[test]
    fn inverted_contrast_gives_the_negative_peak_and_says_so() {
        let fixed = Plane::new(128, 128, blobs(128, 128, 3));
        let m = moved(&fixed, -6.0, 9.0);
        let top = m.iter().copied().fold(f32::MIN, f32::max);
        let moving = Plane::new(128, 128, m.iter().map(|v| top - v).collect());
        let s = shift_between(&fixed, &moving);
        assert!(s.inverted, "{s:?}");
        assert!((s.dx - 6.0).abs() < 0.1 && (s.dy + 9.0).abs() < 0.1, "{s:?}");
    }

    #[test]
    fn a_smaller_image_is_found_inside_a_larger_one() {
        let big = blobs(128, 128, 4);
        // Cut from (27, 28): the middle placement is at (14, 14).
        let fixed = Plane::new(128, 128, big.clone());
        let small = Plane::new(100, 100, crop(&big, 128, 27, 28, 100, 100));
        let s = shift_between(&fixed, &small);
        assert!((s.dx - 13.0).abs() < 0.2 && (s.dy - 14.0).abs() < 0.2, "{s:?}");
    }

    #[test]
    fn images_with_nothing_in_common_have_a_weak_peak() {
        let noise = |seed: u64| {
            let mut s = seed | 1;
            (0..128 * 128)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 40) as f32
                })
                .collect::<Vec<f32>>()
        };
        let a = Plane::new(128, 128, noise(0x9E37_79B9_7F4A_7C15));
        let b = Plane::new(128, 128, noise(0xD1B5_4A32_D192_ED03));
        let same = shift_between(&a, &a);
        let apart = shift_between(&a, &b);
        assert!(same.strength > 5.0 * apart.strength, "{same:?} {apart:?}");
    }
}
