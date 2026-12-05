//! Parallax, or tilt-corrected bright field (tcBF), on held data.
//!
//! Each bright-disc pixel sees the specimen through a tilted beam, so with the probe out of focus
//! its scan image is the bright-field image moved by the defocus times the tilt (turned by the
//! turn between the pattern and the scan, stretched one way by astigmatism). The pixels' images
//! are moved back and added: the bright-field image the focused probe would give, and, since the
//! shifts are fractions of a scan step, sharper than the scan's own grid (Upsample).
//!
//! The disc's pixels are put in square groups (at most `MOST_GROUPS`), each group's scan image
//! found in one pass over the patterns. The shifts are taken to be M k, k the group's place on the
//! pattern from the disc's centre, and M is found one of two ways:
//!
//! - Standard (py4DSTEM's `Parallax.reconstruct` and `aberration_fit`): the groups are joined
//!   into subsets on a coarse grid over the disc, from a few big ones (each a quarter of the disc)
//!   down to small ones, halving each time, with the smallest done twice. At each, every subset's
//!   image is cross-correlated with the mean image, from the disc's centre outwards, the mean
//!   kept as a running average of the subsets aligned so far, the peak found to an eighth of a
//!   pixel by an upsampled Fourier transform; the shifts found are fitted by least squares to
//!   M k, and the next level starts from that fit. The images are windowed at the scan's edges
//!   and padded, as py4DSTEM's. Where py4DSTEM goes down to single pixels, the smallest subsets
//!   here are kept to `MOST_SUBSETS`: fewer counts in each send the correlation astray, and the
//!   fit is the same straight line through them.
//! - Sharpest: M is the one whose images, moved back and added, give the image with the most
//!   contrast: first by trying every turn, mirrored and not, and every defocus on a few big
//!   groups, then by small changes to M's four numbers on more groups.
//!
//! The images are then moved back by M k and added on a grid `upsample` times finer than the
//! scan, each value shared between its four nearest points of the grid.
//!
//! M says the optics in SSB's terms ([`optics_of`], [`Optics`]): the turn and mirroring from the
//! pattern's axes to the scan's, as the centre of mass gives them, and the defocus and two-fold
//! astigmatism, each with SSB's sign. A turn and the same turn plus 180 degrees with the opposite
//! defocus give the same shifts: the turn is given from 0 to 180 degrees, as the centre of mass
//! gives it.

use std::collections::BTreeMap;

use rayon::prelude::*;
use rustfft::num_complex::Complex;

use super::Held;
use super::ssb::Optics;
use crate::fft;
use crate::task::Stop;

/// Groups of disc pixels worked on, at most: the disc's pixels are grouped in squares to keep to
/// it (1,024 group images of a 254 x 255 scan take 265 MB).
pub const MOST_GROUPS: usize = 1024;

/// Subsets the standard method aligns at its finest level, at most.
pub const MOST_SUBSETS: usize = 256;

/// The sign between the shifts and SSB's defocus: an image moves by `DEFOCUS_SIGN` C1 theta
/// (turned into the scan's axes) for a tilt theta. Fixed on abTEM simulations against SSB's own
/// sign, so that both give the same defocus.
const DEFOCUS_SIGN: f64 = -1.0;

/// The standard method's shifts, pixels from the fit (the larger of its two finest levels), past
/// which they are taken not to fit (simulations 0.1 to 0.3, thin WS2 1.6 to 2.6; a simulated
/// lattice alone 3.3 and thick MoS2 crystals 11 and more).
pub const SCATTERED: f64 = 3.0;

/// The fitted shift at the disc's edge must be this many times its uncertainty (the spread, at
/// least half a pixel, over the root of the number of subsets) for the fit to say the turn: near
/// focus the shifts are too small to say which way they point.
pub const SURE: f64 = 4.0;

/// How the shift matrix is found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Method {
    /// Cross-correlation of the images and a fit to the shifts (py4DSTEM's way).
    #[default]
    Standard,
    /// The shifts that give the image with the most contrast.
    Sharpest,
}

/// The standard method's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Standard {
    /// Width of the window at the scan's edges, pixels (py4DSTEM's `edge_blend`), at most an
    /// eighth of the scan.
    pub edge: f64,
    /// The cross-correlation's peak is found to 1 / `upsample` of a pixel.
    pub upsample: usize,
    /// A Gaussian smoothing of the cross-correlation, pixels, at the levels before the finest (0:
    /// none, as py4DSTEM), and at the finest.
    pub smooth: f64,
    pub smooth_finest: f64,
    /// Subsets at the finest level, at most.
    pub most_subsets: usize,
    /// The shifts fitted with those far from the fit weighted down (py4DSTEM: plain least
    /// squares).
    pub robust: bool,
}

impl Default for Standard {
    fn default() -> Self {
        Standard { edge: 16.0, upsample: 8, smooth: 0.0, smooth_finest: 0.0, most_subsets: MOST_SUBSETS, robust: false }
    }
}

/// The groups' images and the shifts fitted to them: what a new upsampling needs.
pub struct Aligned {
    pub scan: [usize; 2],
    /// Each group's image over the scan, as its value over its mean, less 1; one after another.
    images: Vec<f32>,
    /// Each group's place on the pattern, from the disc's centre (x, y), in the held pixels.
    at: Vec<[f64; 2]>,
    /// Each group's weight: its mean counts (0 for a group with none).
    weight: Vec<f64>,
    /// The bright field's mean counts, all groups together.
    level: f64,
    /// The disc's radius and the side of a group, in the held pixels.
    pub radius: f64,
    pub group: usize,
    /// The fitted shift (scan columns, rows) for a place k on the pattern: M k.
    pub m: [[f64; 2]; 2],
    pub method: Method,
    /// Each stage of the search, in order.
    pub rounds: Vec<Round>,
}

/// One stage of the search: how many groups or subsets, the shift matrix found, and its score:
/// for the standard method, how far the shifts found are from the fit (root mean square,
/// pixels); for the sharpest, the image's contrast.
#[derive(Clone, Debug)]
pub struct Round {
    pub groups: usize,
    pub m: [[f64; 2]; 2],
    pub score: f64,
    /// The standard method's subsets: each one's place on the pattern (its groups' mean) and the
    /// shift found for it (scan columns, rows).
    pub found: Vec<([f64; 2], [f64; 2])>,
}

impl Aligned {
    pub fn bytes(&self) -> u64 {
        4 * self.images.len() as u64
    }

    /// How many groups of pixels were used.
    pub fn groups(&self) -> usize {
        self.at.len()
    }

    /// The image on a grid `upsample` times finer than the scan (rows x columns, row by row).
    pub fn render(&self, upsample: usize) -> Vec<f32> {
        self.render_by(self.m, upsample)
    }

    /// The image with shift matrix `m` in place of the fitted one.
    pub fn render_by(&self, m: [[f64; 2]; 2], upsample: usize) -> Vec<f32> {
        let shifts: Vec<[f64; 2]> = self.at.iter().map(|k| apply(m, *k)).collect();
        self.render_with(&shifts, upsample.max(1))
    }

    /// The plain bright field: every group's image as it is, added.
    pub fn plain(&self) -> Vec<f32> {
        self.render_with(&vec![[0.0, 0.0]; self.at.len()], 1)
    }

    fn render_with(&self, shifts: &[[f64; 2]], u: usize) -> Vec<f32> {
        let n = self.scan[0] * self.scan[1];
        let contrast = splat(&self.images, n, self.scan, shifts, &self.weight, u);
        contrast.into_iter().map(|c| (self.level * (1.0 + c as f64)) as f32).collect()
    }

    /// How far the standard method's shifts are from the fit (pixels, the larger of its two finest
    /// levels), and whether they fit: within [`SCATTERED`], and the fitted shift at the disc's
    /// edge [`SURE`] times its uncertainty. The sharpest method has no shifts to fit: never.
    pub fn fits(&self) -> (f64, bool) {
        if self.method != Method::Standard || self.rounds.is_empty() {
            return (f64::INFINITY, false);
        }
        let n = self.rounds.len();
        let spread = self.rounds[n.saturating_sub(2)..].iter().map(|r| r.score).fold(0.0, f64::max);
        let subsets = self.rounds[n - 1].groups.max(1) as f64;
        let m = self.m;
        let edge = (0.5 * (m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[1][0] * m[1][0] + m[1][1] * m[1][1])).sqrt() * self.radius;
        // The shifts are found to a fraction of a pixel however well they fit.
        (spread, spread <= SCATTERED && edge >= SURE * spread.max(0.5) / subsets.sqrt())
    }

    /// The optics the fitted shifts say, in SSB's terms: `base` gives the wavelength, convergence
    /// semi-angle and scan step (its own aberrations are not used).
    pub fn optics(&self, base: &Optics) -> Optics {
        optics_of(self.m, base.semi_angle / self.radius, base)
    }
}

/// The optics shift matrix `m` (scan pixels per pattern pixel) says, with `rad_per_px` the tilt
/// of a pattern pixel: `base` with its turn, mirroring, defocus and two-fold astigmatism replaced
/// (three-fold astigmatism and spherical aberration set to 0). The turn is from 0 to 180 degrees.
pub fn optics_of(m: [[f64; 2]; 2], rad_per_px: f64, base: &Optics) -> Optics {
    // The shift (scan length) per radian of tilt: R(turn) W S, W the swap when mirrored, S
    // symmetric on the pattern's axes.
    let k = DEFOCUS_SIGN * base.step / rad_per_px;
    let mut a = [[m[0][0] * k, m[0][1] * k], [m[1][0] * k, m[1][1] * k]];
    let mirror = a[0][0] * a[1][1] - a[0][1] * a[1][0] < 0.0;
    if mirror {
        // a W = R (W S W).
        a = [[a[0][1], a[0][0]], [a[1][1], a[1][0]]];
    }
    // The nearest turn, and what is left: R(-turn) a, symmetric.
    let t = (a[1][0] - a[0][1]).atan2(a[0][0] + a[1][1]);
    let (c, s) = (t.cos(), t.sin());
    let mut sym = [[c * a[0][0] + s * a[1][0], c * a[0][1] + s * a[1][1]], [-s * a[0][0] + c * a[1][0], -s * a[0][1] + c * a[1][1]]];
    if mirror {
        // Back on the pattern's own axes: W S W.
        sym = [[sym[1][1], sym[1][0]], [sym[0][1], sym[0][0]]];
    }
    let mut turn = t.to_degrees().rem_euclid(360.0);
    if turn >= 180.0 {
        turn -= 180.0;
        sym = sym.map(|r| r.map(|v| -v));
    }
    let defocus = 0.5 * (sym[0][0] + sym[1][1]);
    let (ax, ay) = (0.5 * (sym[0][0] - sym[1][1]), 0.5 * (sym[0][1] + sym[1][0]));
    Optics { turn: (turn, mirror), defocus, astig: (ax.hypot(ay), 0.5 * ay.atan2(ax).to_degrees()), trefoil: (0.0, 0.0), cs: 0.0, ..*base }
}

/// The same optics with the turn the nearer to `near` (degrees) of the turn and the turn plus 180
/// degrees, which give the same shifts with the defocus and astigmatism the other way: so that
/// they read as another method's (the centre of mass's, SSB's) that took the turn near there.
pub fn near_turn(o: Optics, near: f64) -> Optics {
    let d = (o.turn.0 - near).rem_euclid(360.0);
    if d > 90.0 && d < 270.0 {
        Optics { turn: ((o.turn.0 + 180.0).rem_euclid(360.0), o.turn.1), defocus: -o.defocus, astig: (o.astig.0, (o.astig.1 + 90.0 + 90.0).rem_euclid(180.0) - 90.0), ..o }
    } else {
        o
    }
}

/// The shift matrix (scan pixels per pattern pixel) the optics' turn, mirroring, defocus and
/// two-fold astigmatism give, with `rad_per_px` the tilt of a pattern pixel: [`optics_of`]
/// undone.
pub fn shifts_of(o: &Optics, rad_per_px: f64) -> [[f64; 2]; 2] {
    let (c2, s2) = ((2.0 * o.astig.1).to_radians().cos(), (2.0 * o.astig.1).to_radians().sin());
    let mut sym = [[o.defocus + o.astig.0 * c2, o.astig.0 * s2], [o.astig.0 * s2, o.defocus - o.astig.0 * c2]];
    if o.turn.1 {
        // W S: the pattern's axes swapped first.
        sym = [sym[1], sym[0]];
    }
    let (c, s) = (o.turn.0.to_radians().cos(), o.turn.0.to_radians().sin());
    let k = rad_per_px / (DEFOCUS_SIGN * o.step);
    [
        [k * (c * sym[0][0] - s * sym[1][0]), k * (c * sym[0][1] - s * sym[1][1])],
        [k * (s * sym[0][0] + c * sym[1][0]), k * (s * sym[0][1] + c * sym[1][1])],
    ]
}

fn apply(m: [[f64; 2]; 2], k: [f64; 2]) -> [f64; 2] {
    [m[0][0] * k[0] + m[0][1] * k[1], m[1][0] * k[0] + m[1][1] * k[1]]
}

/// The disc's groups of pixels and their images.
struct Groups {
    /// Each group's image over the scan, as its value over its mean, less 1; one after another.
    images: Vec<f32>,
    /// Each group's square on the pattern, and its place from the disc's centre.
    keys: Vec<(i64, i64)>,
    at: Vec<[f64; 2]>,
    weight: Vec<f64>,
    level: f64,
    g: usize,
}

fn groups(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, stop: &Stop) -> Result<Groups, String> {
    let n = held.scan[0] * held.scan[1];
    let (dh, dw) = (held.det[0], held.det[1]);
    // The disc's pixels, less its edge, where pixels are only partly lit.
    let inside = if radius > 4.0 { radius - 0.5 } else { radius };
    let mut pixels: Vec<(usize, [f64; 2])> = Vec::new();
    for y in 0..dh {
        for x in 0..dw {
            let p = y * dw + x;
            let k = [x as f64 + 0.5 - centre[0], y as f64 + 0.5 - centre[1]];
            if k[0].hypot(k[1]) < inside && !mask.is_some_and(|m| m.get(p).copied().unwrap_or(false)) {
                pixels.push((p, k));
            }
        }
    }
    if pixels.len() < 4 {
        return Err("too few pixels in the bright disc".into());
    }
    let mut g = 1usize;
    while pixels.len() > MOST_GROUPS * g * g {
        g += 1;
    }
    let mut blocks: BTreeMap<(i64, i64), Vec<(usize, [f64; 2])>> = BTreeMap::new();
    for (p, k) in pixels {
        blocks.entry(((k[0] / g as f64).floor() as i64, (k[1] / g as f64).floor() as i64)).or_default().push((p, k));
    }
    // A group at the disc's edge with under half its pixels is left out.
    let blocks: Vec<((i64, i64), Vec<(usize, [f64; 2])>)> = blocks.into_iter().filter(|(_, v)| 2 * v.len() >= g * g).collect();
    if blocks.len() < 4 {
        return Err("too few pixels in the bright disc".into());
    }
    let keys: Vec<(i64, i64)> = blocks.iter().map(|b| b.0).collect();
    let at: Vec<[f64; 2]> = blocks.iter().map(|(_, v)| {
        let c = v.len() as f64;
        [v.iter().map(|p| p.1[0]).sum::<f64>() / c, v.iter().map(|p| p.1[1]).sum::<f64>() / c]
    }).collect();
    let lists: Vec<Vec<usize>> = blocks.iter().map(|(_, v)| v.iter().map(|p| p.0).collect()).collect();
    super::report(0.0, "Parallax");
    let mut images = held.runs_of(&lists, stop)?;
    let means: Vec<f64> = images.par_chunks(n).map(|r| r.iter().map(|v| *v as f64).sum::<f64>() / n as f64).collect();
    images.par_chunks_mut(n).zip(&means).for_each(|(r, m)| {
        if *m > 0.0 {
            let inv = 1.0 / m;
            for v in r.iter_mut() {
                *v = (*v as f64 * inv - 1.0) as f32;
            }
        } else {
            r.fill(0.0);
        }
    });
    let weight: Vec<f64> = means.iter().map(|m| m.max(0.0)).collect();
    let level: f64 = weight.iter().sum();
    if !(level > 0.0) {
        return Err("no counts in the bright disc".into());
    }
    Ok(Groups { images, keys, at, weight, level, g })
}

/// The groups' images and fitted shifts. `centre` and `radius` are the bright disc's, in the held
/// pattern's pixels (pixel centres at +0.5); `mask` (on the held patterns) leaves pixels out.
/// `seed`, a shift matrix found already (on these patterns' pixels: the binned copy's divided by
/// the binning), starts the search from it: the standard method aligns at its finest level only,
/// the sharpest skips the trying of every turn and defocus.
pub fn align(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, method: Method, seed: Option<[[f64; 2]; 2]>, stop: &Stop) -> Result<Aligned, String> {
    align_with(held, centre, radius, mask, method, &Standard::default(), seed, stop)
}

/// [`align`] with the standard method's settings given.
#[allow(clippy::too_many_arguments)]
pub fn align_with(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, method: Method, settings: &Standard, seed: Option<[[f64; 2]; 2]>, stop: &Stop) -> Result<Aligned, String> {
    let [h, w] = held.scan;
    if h < 4 || w < 4 {
        return Err("the scan is too small".into());
    }
    let gr = groups(held, centre, radius, mask, stop)?;
    let (m, rounds) = match method {
        Method::Standard => standard(&gr, held.scan, radius, settings, seed, stop)?,
        Method::Sharpest => sharpest(&gr, held.scan, radius, seed, stop)?,
    };
    let Groups { images, at, weight, level, g, .. } = gr;
    Ok(Aligned { scan: held.scan, images, at, weight, level, radius, group: g, m, method, rounds })
}

type C = Complex<f32>;

/// The smallest length at least `n` with no prime factors but 2, 3 and 5, for quick transforms.
fn quick_length(n: usize) -> usize {
    (n.max(1)..).find(|&k| {
        let mut k = k;
        for p in [2, 3, 5] {
            while k % p == 0 {
                k /= p;
            }
        }
        k == 1
    }).unwrap()
}

/// A complex `h` x `w` grid's 2-D transform in place, rows then columns.
fn fft2(d: &mut [C], h: usize, w: usize, row: &dyn rustfft::Fft<f32>, col: &dyn rustfft::Fft<f32>) {
    row.process(d);
    let mut t = vec![Complex::new(0.0, 0.0); h * w];
    for r in 0..h {
        for c in 0..w {
            t[c * h + r] = d[r * w + c];
        }
    }
    col.process(&mut t);
    for c in 0..w {
        for r in 0..h {
            d[r * w + c] = t[c * h + r];
        }
    }
}

/// Frequency index `i` of a transform of `n`, signed, as cycles per pixel.
fn freq(i: usize, n: usize) -> f64 {
    if i <= n / 2 { i as f64 / n as f64 } else { (i as f64 - n as f64) / n as f64 }
}

/// The factors exp(2 pi i f s) along one axis of `n`, for a shift `s`.
fn ramp(n: usize, s: f64) -> Vec<C> {
    (0..n).map(|i| {
        let a = std::f64::consts::TAU * freq(i, n) * s;
        Complex::new(a.cos() as f32, a.sin() as f32)
    }).collect()
}

/// `to` += `f` `spec` moved by `s` (scan columns, rows): the image at r + s, as py4DSTEM's shift.
fn add_moved(to: &mut [C], spec: &[C], s: [f64; 2], f: f32, ph: usize, pw: usize) {
    let (ey, ex) = (ramp(ph, s[1]), ramp(pw, s[0]));
    for (r, (o, v)) in to.chunks_mut(pw).zip(spec.chunks(pw)).enumerate() {
        let e = ey[r] * f;
        for ((a, b), x) in o.iter_mut().zip(v).zip(&ex) {
            *a += b * x * e;
        }
    }
}

/// The shift (scan columns, rows) that moves the image of spectrum `b` onto that of `reference`,
/// to 1 / `up` of a pixel: the peak of their cross-correlation, first to half a pixel by a
/// parabola through the highest point and its neighbours, then on a grid `up` times finer around
/// it by a Fourier transform worked out there only (py4DSTEM's `align_images_fourier`).
/// `smooth` (pixels): the peak is first found on the cross-correlation smoothed by a Gaussian that
/// wide, which keeps it off the lattice's own spacings and off noise, and then on the plain one
/// within that width of it: smoothing an uneven peak moves it (a defocus of 5 nm read as 6.2 on
/// simulations with the peak taken from the smoothed one).
fn best_shift(reference: &[C], b: &[C], ph: usize, pw: usize, up: usize, smooth: f64, back: (&dyn rustfft::Fft<f32>, &dyn rustfft::Fft<f32>)) -> [f64; 2] {
    let spectrum: Vec<C> = reference.iter().zip(b).map(|(a, b)| a * b.conj()).collect();
    let mut cc = spectrum.clone();
    fft2(&mut cc, ph, pw, back.0, back.1);
    let top_of = |cc: &[C]| cc.iter().enumerate().fold((f32::NEG_INFINITY, 0usize), |t, (i, v)| if v.re > t.0 { (v.re, i) } else { t }).1;
    let (y0, x0) = if smooth > 0.0 {
        let g = |i: usize, n: usize| (-2.0 * (std::f64::consts::PI * smooth * freq(i, n)).powi(2)).exp() as f32;
        let (gy, gx): (Vec<f32>, Vec<f32>) = ((0..ph).map(|i| g(i, ph)).collect(), (0..pw).map(|i| g(i, pw)).collect());
        let mut s: Vec<C> = spectrum.iter().enumerate().map(|(i, v)| v * (gy[i / pw] * gx[i % pw])).collect();
        fft2(&mut s, ph, pw, back.0, back.1);
        let at = top_of(&s);
        // The plain cross-correlation's highest point within the smoothing's width.
        let reach = smooth.ceil().max(1.0) as i64;
        let (ys, xs) = ((at / pw) as i64, (at % pw) as i64);
        let mut best = (f32::NEG_INFINITY, ys, xs);
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                if ((dy * dy + dx * dx) as f64) > smooth.max(1.0).powi(2) + 0.5 {
                    continue;
                }
                let (y, x) = ((ys + dy).rem_euclid(ph as i64), (xs + dx).rem_euclid(pw as i64));
                let v = cc[y as usize * pw + x as usize].re;
                if v > best.0 {
                    best = (v, y, x);
                }
            }
        }
        (best.1 as usize, best.2 as usize)
    } else {
        let at = top_of(&cc);
        (at / pw, at % pw)
    };
    let v = |y: usize, x: usize| cc[(y % ph) * pw + x % pw].re as f64;
    let parabola = |a: f64, b: f64, c: f64| {
        let d = 4.0 * b - 2.0 * a - 2.0 * c;
        if d.abs() > 1e-30 { (c - a) / d } else { 0.0 }
    };
    let dy = parabola(v(y0 + ph - 1, x0), v(y0, x0), v(y0 + 1, x0));
    let dx = parabola(v(y0, x0 + pw - 1), v(y0, x0), v(y0, x0 + 1));
    let wrap = |p: f64, n: usize| if p > n as f64 / 2.0 { p - n as f64 } else { p };
    let (cy, cx) = (wrap(((y0 as f64 + dy) * 2.0).round() / 2.0, ph), wrap(((x0 as f64 + dx) * 2.0).round() / 2.0, pw));
    // The cross-correlation at cy + (i - half) / up, cx + (j - half) / up.
    let side = (1.5 * up as f64).ceil() as usize;
    let half = (side / 2) as f64;
    let ys: Vec<f64> = (0..side).map(|i| cy + (i as f64 - half) / up as f64).collect();
    let xs: Vec<f64> = (0..side).map(|j| cx + (j as f64 - half) / up as f64).collect();
    let rows: Vec<Vec<Complex<f64>>> = ys.par_iter().map(|y| {
        let mut a = vec![Complex::new(0.0f64, 0.0); pw];
        for qy in 0..ph {
            let e = Complex::from_polar(1.0, std::f64::consts::TAU * freq(qy, ph) * y);
            for (o, s) in a.iter_mut().zip(&spectrum[qy * pw..(qy + 1) * pw]) {
                *o += e * Complex::new(s.re as f64, s.im as f64);
            }
        }
        a
    }).collect();
    let ex: Vec<Vec<Complex<f64>>> = xs.iter().map(|x| (0..pw).map(|q| Complex::from_polar(1.0, std::f64::consts::TAU * freq(q, pw) * x)).collect()).collect();
    let mut best = (f64::NEG_INFINITY, cy, cx);
    for (i, a) in rows.iter().enumerate() {
        for (j, e) in ex.iter().enumerate() {
            let s: f64 = a.iter().zip(e).map(|(a, e)| (a * e).re).sum();
            if s > best.0 {
                best = (s, ys[i], xs[j]);
            }
        }
    }
    // The correlation peaks at minus the shift that moves `b` onto the reference.
    [-best.2, -best.1]
}

/// The standard method (see the module's notes): the shift matrix and each level's fit.
fn standard(gr: &Groups, scan: [usize; 2], radius: f64, set: &Standard, seed: Option<[[f64; 2]; 2]>, stop: &Stop) -> Result<([[f64; 2]; 2], Vec<Round>), String> {
    let [h, w] = scan;
    let n = h * w;
    // The window at the edges: sin^2 over `edge` pixels, as py4DSTEM's, but at most an eighth of
    // the scan (wider pulls the shifts found towards none: a 48-pixel scan read 7% low with 12);
    // the images padded with zeros (the mean), at least 32 pixels, as py4DSTEM's.
    let edge = set.edge.min(h.min(w) as f64 / 8.0).max(1.0);
    let window = |i: usize, len: usize| {
        let d = (i as f64 + 0.5).min(len as f64 - i as f64 - 0.5);
        ((d / edge).clamp(0.0, 1.0) * std::f64::consts::FRAC_PI_2).sin().powi(2) as f32
    };
    let (wy, wx): (Vec<f32>, Vec<f32>) = ((0..h).map(|y| window(y, h)).collect(), (0..w).map(|x| window(x, w)).collect());
    let (ph, pw) = (quick_length(h + 32.max(h / 4)), quick_length(w + 32.max(w / 4)));
    let (oy, ox) = ((ph - h) / 2, (pw - w) / 2);
    let (row_f, col_f, row_b, col_b) = (fft::complex_plan(pw, false), fft::complex_plan(ph, false), fft::complex_plan(pw, true), fft::complex_plan(ph, true));
    let spectrum = |img: &[f32]| -> Vec<C> {
        let mut d = vec![Complex::new(0.0, 0.0); ph * pw];
        for y in 0..h {
            for x in 0..w {
                d[(y + oy) * pw + x + ox] = Complex::new(img[y * w + x] * wy[y] * wx[x], 0.0);
            }
        }
        fft2(&mut d, ph, pw, &*row_f, &*col_f);
        d
    };
    let used: Vec<usize> = (0..gr.at.len()).filter(|j| gr.weight[*j] > 0.0).collect();
    // The subsets at bin `b` (held pixels): groups whose places, over b and rounded, match;
    // from the disc's centre outwards.
    let subsets = |b: f64| -> Vec<Vec<usize>> {
        let mut by: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        for &j in &used {
            by.entry(((gr.at[j][0] / b).round() as i64, (gr.at[j][1] / b).round() as i64)).or_default().push(j);
        }
        let mut v: Vec<((i64, i64), Vec<usize>)> = by.into_iter().collect();
        v.sort_by_key(|(k, _)| k.0 * k.0 + k.1 * k.1);
        v.into_iter().map(|(_, js)| js).collect()
    };
    // The levels: powers of two from below the disc's diameter down to the finest with at most
    // `most_subsets` subsets, the finest twice (py4DSTEM's `num_iter_at_min_bin`).
    let mut finest = 1.0f64;
    while subsets(finest).len() > set.most_subsets.max(4) {
        finest *= 2.0;
    }
    let mut levels: Vec<f64> = Vec::new();
    if seed.is_none() {
        let mut b = 2f64.powi((2.0 * radius).log2().ceil() as i32 - 1);
        while b > finest {
            levels.push(b);
            b /= 2.0;
        }
    }
    levels.extend([finest, finest]);
    let mut m = seed.unwrap_or([[0.0; 2]; 2]);
    let mut rounds = Vec::new();
    for (li, &b) in levels.iter().enumerate() {
        stop.check().map_err(|_| "stopped".to_string())?;
        let sets = subsets(b);
        // Each subset's mean image, moved back by the shifts so far, as a spectrum.
        let specs: Vec<(Vec<C>, f64)> = sets.par_iter().map(|js| {
            let total: f64 = js.iter().map(|j| gr.weight[*j]).sum();
            let mut acc = vec![Complex::new(0.0, 0.0); ph * pw];
            for &j in js {
                let s = spectrum(&gr.images[j * n..(j + 1) * n]);
                add_moved(&mut acc, &s, apply(m, gr.at[j]), (gr.weight[j] / total) as f32, ph, pw);
            }
            (acc, total)
        }).collect();
        stop.check().map_err(|_| "stopped".to_string())?;
        // The reference: the mean of them all, then a running average of those aligned so far.
        let all: f64 = specs.iter().map(|s| s.1).sum();
        let mut reference = vec![Complex::new(0.0f32, 0.0); ph * pw];
        for (s, t) in &specs {
            let f = (t / all) as f32;
            reference.iter_mut().zip(s).for_each(|(a, b)| *a += b * f);
        }
        let mut found = vec![[0.0f64; 2]; sets.len()];
        for (a, (s, _)) in specs.iter().enumerate() {
            let d = best_shift(&reference, s, ph, pw, set.upsample.max(1), if li + 2 < levels.len() { set.smooth } else { set.smooth_finest }, (&*row_b, &*col_b));
            found[a] = d;
            let k = a as f32;
            reference.iter_mut().for_each(|v| *v *= k / (k + 1.0));
            add_moved(&mut reference, s, d, 1.0 / (k + 1.0), ph, pw);
        }
        let prior = m;
        // The shifts fitted to M k, every group counted once.
        let shifts: Vec<([f64; 2], [f64; 2])> = sets.iter().zip(&found).flat_map(|(js, d)| js.iter().map(move |&j| (gr.at[j], *d))).map(|(k, d)| {
            let now = apply(m, k);
            (k, [now[0] + d[0], now[1] + d[1]])
        }).collect();
        let (fitted, spread) = fit(&shifts, set.robust).ok_or("too few pixels in the bright disc")?;
        m = fitted;
        let found = sets.iter().zip(&found).map(|(js, d)| {
            let k = js.iter().fold([0.0, 0.0], |a, j| [a[0] + gr.at[*j][0], a[1] + gr.at[*j][1]]).map(|v| v / js.len() as f64);
            let before = apply(prior, k);
            (k, [before[0] + d[0], before[1] + d[1]])
        }).collect();
        rounds.push(Round { groups: sets.len(), m, score: spread, found });
        super::report((li + 1) as f32 / levels.len() as f32, "Parallax");
    }
    Ok((m, rounds))
}

/// The matrix M for which M k is nearest the shifts t, for the pairs (k, t), by least squares; and
/// how far the shifts are from it (root mean square, pixels). `robust`: then again with each pair
/// weighted down the further it is from the last fit (Tukey's biweight, at 4.685 times the
/// spread, the median distance over 0.6745), five times, so that a few shifts gone astray (to the
/// next lattice spacing, say) don't pull it; the spread is then that median's.
fn fit(pairs: &[([f64; 2], [f64; 2])], robust: bool) -> Option<([[f64; 2]; 2], f64)> {
    let solve = |w: &dyn Fn(usize) -> f64| -> Option<[[f64; 2]; 2]> {
        let (mut kk, mut tk) = ([[0.0f64; 2]; 2], [[0.0f64; 2]; 2]);
        for (i, (k, t)) in pairs.iter().enumerate() {
            let w = w(i);
            for r in 0..2 {
                for c in 0..2 {
                    kk[r][c] += w * k[r] * k[c];
                    tk[r][c] += w * t[r] * k[c];
                }
            }
        }
        let det = kk[0][0] * kk[1][1] - kk[0][1] * kk[1][0];
        if !(det.abs() > 1e-12 * (kk[0][0] * kk[1][1]).abs().max(f64::MIN_POSITIVE)) {
            return None;
        }
        let inv = [[kk[1][1] / det, -kk[0][1] / det], [-kk[1][0] / det, kk[0][0] / det]];
        Some([
            [tk[0][0] * inv[0][0] + tk[0][1] * inv[1][0], tk[0][0] * inv[0][1] + tk[0][1] * inv[1][1]],
            [tk[1][0] * inv[0][0] + tk[1][1] * inv[1][0], tk[1][0] * inv[0][1] + tk[1][1] * inv[1][1]],
        ])
    };
    let far = |m: [[f64; 2]; 2]| -> Vec<f64> {
        pairs.iter().map(|(k, t)| {
            let f = apply(m, *k);
            (t[0] - f[0]).hypot(t[1] - f[1])
        }).collect()
    };
    let mut m = solve(&|_| 1.0)?;
    if !robust {
        let d = far(m);
        return Some((m, (d.iter().map(|v| v * v).sum::<f64>() / d.len().max(1) as f64).sqrt()));
    }
    let median = |d: &[f64]| {
        let mut s = d.to_vec();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    };
    for _ in 0..5 {
        let d = far(m);
        let c = 4.685 * (median(&d) / 0.6745).max(1e-3);
        let w: Vec<f64> = d.iter().map(|v| if *v < c { (1.0 - (v / c).powi(2)).powi(2) } else { 0.0 }).collect();
        match solve(&|i| w[i]) {
            Some(next) => m = next,
            None => break,
        }
    }
    let d = far(m);
    Some((m, median(&d)))
}

/// The sharpest-image method (see the module's notes): the shift matrix and each stage's.
fn sharpest(gr: &Groups, scan: [usize; 2], radius: f64, seed: Option<[[f64; 2]; 2]>, stop: &Stop) -> Result<([[f64; 2]; 2], Vec<Round>), String> {
    let [h, w] = scan;
    let n = h * w;
    let Groups { images, keys, at, weight, g, .. } = gr;
    let g = *g;
    // The search, on groups put together into about 6 across the disc: each turn, mirrored and
    // not, and each shift at the disc's edge up to a sixth of the scan, without astigmatism.
    let across = 2.0 * radius / g as f64;
    let coarse = Level::of(images, n, &keys, &at, &weight, (across / 6.0).round().max(1.0) as i64);
    let most = (h.min(w) as f64 / 6.0).max(2.0);
    let step = (most / 40.0).max(0.5);
    let edges: Vec<f64> = (-(most / step).floor() as i64..=(most / step).floor() as i64).map(|i| i as f64 * step).collect();
    let mut tries: Vec<[[f64; 2]; 2]> = seed.into_iter().collect();
    for mirror in [false, true].into_iter().filter(|_| seed.is_none()) {
        for t in (0..30).map(|i| (i as f64 * 6.0).to_radians()) {
            for e in &edges {
                let k = e / radius;
                let r = [[k * t.cos(), -k * t.sin()], [k * t.sin(), k * t.cos()]];
                tries.push(if mirror { [[r[0][1], r[0][0]], [r[1][1], r[1][0]]] } else { r });
            }
        }
    }
    let scores = coarse.scores(images, n, scan, &tries, stop)?;
    let best = scores.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, s)| if *s > b.1 { (i, *s) } else { b });
    let mut m = tries[best.0];
    let mut rounds = vec![Round { groups: coarse.at.len(), m, score: best.1, found: Vec::new() }];
    super::report(0.5, "Parallax");
    // Then each of M's four numbers in turn, on groups about 16 across the disc (all of them if
    // fewer), a step either way, the step halved when neither is better, down to a fiftieth of a
    // pixel at the disc's edge. Astigmatism and mirroring come in here.
    let fine = Level::of(images, n, &keys, &at, &weight, (across / 16.0).round().max(1.0) as i64);
    let mut now = fine.scores(images, n, scan, &[m], stop)?[0];
    let (first, last) = (if seed.is_some() { 0.5 } else { 0.5 * step } / radius, 0.02 / radius);
    let mut d = first;
    while d > last {
        let near: Vec<[[f64; 2]; 2]> = (0..8).map(|i| {
            let mut c = m;
            c[i / 4][(i / 2) % 2] += if i % 2 == 0 { d } else { -d };
            c
        }).collect();
        let s = fine.scores(images, n, scan, &near, stop)?;
        let (i, top) = s.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, s)| if *s > b.1 { (i, *s) } else { b });
        if top > now {
            (m, now) = (near[i], top);
        } else {
            d *= 0.5;
        }
        super::report(0.5 + 0.5 * ((first / d).log2() / (first / last).log2()).min(1.0) as f32, "Parallax");
    }
    rounds.push(Round { groups: fine.at.len(), m, score: now, found: Vec::new() });
    Ok((m, rounds))
}


/// The groups put together into bigger squares of `l` x `l` groups.
struct Level {
    /// The bigger groups' images, or None when `l` is 1 (the groups' own).
    images: Option<Vec<f32>>,
    at: Vec<[f64; 2]>,
    weight: Vec<f64>,
}

impl Level {
    fn of(images: &[f32], n: usize, keys: &[(i64, i64)], at: &[[f64; 2]], weight: &[f64], l: i64) -> Level {
        if l <= 1 {
            return Level { images: None, at: at.to_vec(), weight: weight.to_vec() };
        }
        let mut joined: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        for (j, k) in keys.iter().enumerate() {
            joined.entry((k.0.div_euclid(l), k.1.div_euclid(l))).or_default().push(j);
        }
        let parts: Vec<Vec<usize>> = joined.into_values().filter(|v| v.iter().any(|j| weight[*j] > 0.0)).collect();
        let mut out = vec![0f32; parts.len() * n];
        out.par_chunks_mut(n).zip(&parts).for_each(|(o, js)| {
            let total: f64 = js.iter().map(|j| weight[*j]).sum();
            for j in js {
                let f = (weight[*j] / total) as f32;
                for (a, v) in o.iter_mut().zip(&images[j * n..(j + 1) * n]) {
                    *a += f * v;
                }
            }
        });
        let at = parts.iter().map(|js| {
            let total: f64 = js.iter().map(|j| weight[*j]).sum();
            [js.iter().map(|j| weight[*j] * at[*j][0]).sum::<f64>() / total, js.iter().map(|j| weight[*j] * at[*j][1]).sum::<f64>() / total]
        }).collect();
        let weight = parts.iter().map(|js| js.iter().map(|j| weight[*j]).sum()).collect();
        Level { images: Some(out), at, weight }
    }

    fn images<'a>(&'a self, own: &'a [f32]) -> &'a [f32] {
        self.images.as_deref().unwrap_or(own)
    }

    /// The contrast of the image each shift matrix in `tries` makes (see [`contrast`]), the tries
    /// shared out between the cores.
    fn scores(&self, own: &[f32], n: usize, scan: [usize; 2], tries: &[[[f64; 2]; 2]], stop: &Stop) -> Result<Vec<f64>, String> {
        let images = self.images(own);
        tries
            .par_iter()
            .map_init(
                || (vec![0f32; n], vec![0f32; n]),
                |(num, den), m| {
                    stop.check().map_err(|_| "stopped".to_string())?;
                    num.fill(0.0);
                    den.fill(0.0);
                    for (j, k) in self.at.iter().enumerate() {
                        if self.weight[j] > 0.0 {
                            splat_one(&images[j * n..(j + 1) * n], scan, apply(*m, *k), self.weight[j] as f32, 1, num, den);
                        }
                    }
                    Ok(contrast(num, den, scan))
                },
            )
            .collect()
    }
}

/// How much the image varies: the standard deviation of the weighted mean (`num` over `den`),
/// smoothed by a pixel so that a shift of a fraction of a pixel, which shares values between
/// neighbours, isn't marked down for it, inside an eighth of the scan from its edges.
fn contrast(num: &[f32], den: &[f32], scan: [usize; 2]) -> f64 {
    let [h, w] = scan;
    let most = den.iter().fold(0f32, |m, v| m.max(*v));
    let v: Vec<f32> = num.iter().zip(den).map(|(a, d)| if *d > most * 1e-6 { a / d } else { 0.0 }).collect();
    // A Gaussian of one pixel, rows then columns, inside the margin and its reach only.
    let k = [0.054f32, 0.242, 0.399, 0.242, 0.054];
    let (my, mx) = ((h / 8).max(2), (w / 8).max(2));
    let mut rows = vec![0f32; h * w];
    for y in my - 2..h - my + 2 {
        for x in mx..w - mx {
            rows[y * w + x] = (0..5).map(|i| k[i] * v[y * w + x + i - 2]).sum();
        }
    }
    let (mut s, mut s2, mut c) = (0f64, 0f64, 0f64);
    for y in my..h - my {
        for x in mx..w - mx {
            let a = (0..5).map(|i| k[i] * rows[(y + i - 2) * w + x]).sum::<f32>() as f64;
            s += a;
            s2 += a * a;
            c += 1.0;
        }
    }
    if c < 1.0 {
        return 0.0;
    }
    let mean = s / c;
    (s2 / c - mean * mean).max(0.0).sqrt()
}

/// Images moved back by `shifts` (scan columns, rows) and added on a grid `u` times finer, each
/// weighted by `weight`, each value shared between the four nearest points of the grid. On a
/// finer grid, both sums are smoothed a little (half a fine pixel), as py4DSTEM's kernel, so that
/// points few values fell near are not left out. Returns the weighted mean at each point.
fn splat(images: &[f32], n: usize, scan: [usize; 2], shifts: &[[f64; 2]], weight: &[f64], u: usize) -> Vec<f32> {
    let [h, w] = scan;
    let (hu, wu) = (h * u, w * u);
    let (mut num, mut den) = sums(images, n, scan, shifts, weight, u);
    if u > 1 {
        num = smooth(&num, hu, wu, 0.5);
        den = smooth(&den, hu, wu, 0.5);
    }
    let most = den.iter().fold(0f32, |m, v| m.max(*v));
    num.iter().zip(&den).map(|(a, d)| if *d > most * 1e-6 { a / d } else { 0.0 }).collect()
}

/// The two sums of [`splat`], before they are smoothed and divided: the weighted values at each
/// point of the grid, and the weights.
fn sums(images: &[f32], n: usize, scan: [usize; 2], shifts: &[[f64; 2]], weight: &[f64], u: usize) -> (Vec<f32>, Vec<f32>) {
    let len = scan[0] * u * scan[1] * u;
    let used: Vec<usize> = (0..shifts.len()).filter(|j| weight[*j] > 0.0 && shifts[*j][0].is_finite() && shifts[*j][1].is_finite()).collect();
    let chunk = used.len().div_ceil(rayon::current_num_threads().max(1)).max(1);
    let (num, den) = used
        .par_chunks(chunk)
        .map(|js| {
            let (mut num, mut den) = (vec![0f32; len], vec![0f32; len]);
            for &j in js {
                splat_one(&images[j * n..(j + 1) * n], scan, shifts[j], weight[j] as f32, u, &mut num, &mut den);
            }
            (num, den)
        })
        .reduce(
            || (Vec::new(), Vec::new()),
            |a, b| {
                if a.0.is_empty() {
                    return b;
                }
                if b.0.is_empty() {
                    return a;
                }
                let (mut an, mut ad) = a;
                an.iter_mut().zip(&b.0).for_each(|(x, y)| *x += y);
                ad.iter_mut().zip(&b.1).for_each(|(x, y)| *x += y);
                (an, ad)
            },
        );
    if num.is_empty() { (vec![0.0; len], vec![0.0; len]) } else { (num, den) }
}

/// One image moved back by `shift` and added to the sums with weight `wt` (negative to take it
/// away again).
fn splat_one(img: &[f32], scan: [usize; 2], shift: [f64; 2], wt: f32, u: usize, num: &mut [f32], den: &mut [f32]) {
    let [h, w] = scan;
    let (hu, wu) = (h * u, w * u);
    // Where pixel (y, x) lands: (y - shift) u + (u - 1) / 2, the same fraction for all.
    let oy = -shift[1] * u as f64 + (u as f64 - 1.0) / 2.0;
    let ox = -shift[0] * u as f64 + (u as f64 - 1.0) / 2.0;
    let (fy, fx) = (oy.floor(), ox.floor());
    let (ty, tx) = ((oy - fy) as f32, (ox - fx) as f32);
    let (fy, fx) = (fy as i64, fx as i64);
    for y in 0..h {
        for (dy, wy) in [(0i64, 1.0 - ty), (1, ty)] {
            let row = (y * u) as i64 + fy + dy;
            if wy == 0.0 || row < 0 || row >= hu as i64 {
                continue;
            }
            let (nr, dr) = (&mut num[row as usize * wu..(row as usize + 1) * wu], &mut den[row as usize * wu..(row as usize + 1) * wu]);
            let src = &img[y * w..(y + 1) * w];
            for (x, v) in src.iter().enumerate() {
                for (dx, wx) in [(0i64, 1.0 - tx), (1, tx)] {
                    let col = (x * u) as i64 + fx + dx;
                    if col >= 0 && col < wu as i64 {
                        let f = wt * wy * wx;
                        nr[col as usize] += f * v;
                        dr[col as usize] += f;
                    }
                }
            }
        }
    }
}

/// A Gaussian blur of `sigma` pixels, rows then columns.
fn smooth(v: &[f32], h: usize, w: usize, sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as i64;
    let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32).collect();
    let mut rows = vec![0f32; h * w];
    rows.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for (x, a) in o.iter_mut().enumerate() {
            for (i, kv) in k.iter().enumerate() {
                let xx = x as i64 + i as i64 - r;
                if xx >= 0 && xx < w as i64 {
                    *a += kv * v[y * w + xx as usize];
                }
            }
        }
    });
    let mut out = vec![0f32; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for (i, kv) in k.iter().enumerate() {
            let yy = y as i64 + i as i64 - r;
            if yy >= 0 && yy < h as i64 {
                for (a, b) in o.iter_mut().zip(&rows[yy as usize * w..(yy as usize + 1) * w]) {
                    *a += kv * b;
                }
            }
        }
    });
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The specimen: soft bumps, and a point (a bump of 0.5 pixels) at (23.3, 20.6), away from them.
    fn specimen(x: f64, y: f64) -> f64 {
        let bump = |cx: f64, cy: f64, s: f64| (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * s * s)).exp();
        bump(10.0, 12.0, 2.0) + 0.8 * bump(36.0, 9.0, 3.0) + 0.6 * bump(14.0, 37.0, 1.5) + 0.9 * bump(38.0, 34.0, 2.5) + 0.5 * bump(28.0, 41.0, 1.8) + bump(23.3, 20.6, 0.5)
    }

    /// A 48 x 48 scan of 24 x 24 patterns, a bright disc of radius 8 at (12, 12): each disc pixel
    /// at k (pattern pixels from the centre) sees the specimen moved by `per_px` R(`turn`) k scan
    /// pixels. Pixels in `left_out` are huge.
    pub(crate) fn made_up(per_px: f64, turn: f64, left_out: &[usize]) -> Held {
        let (c, s) = (turn.to_radians().cos(), turn.to_radians().sin());
        made_up_by([[per_px * c, -per_px * s], [per_px * s, per_px * c]], left_out)
    }

    /// [`made_up`] with each disc pixel's image moved by `m` k.
    fn made_up_by(m: [[f64; 2]; 2], left_out: &[usize]) -> Held {
        let (scan, det) = ([48usize, 48usize], [24usize, 24usize]);
        let n = scan[0] * scan[1];
        let mut data = vec![1f32; det[0] * det[1] * n];
        for p in 0..det[0] * det[1] {
            let k = [(p % det[1]) as f64 + 0.5 - 12.0, (p / det[1]) as f64 + 0.5 - 12.0];
            if left_out.contains(&p) {
                data[p * n..(p + 1) * n].fill(1e7);
                continue;
            }
            if k[0].hypot(k[1]) >= 8.0 {
                continue;
            }
            let sh = apply(m, k);
            for i in 0..n {
                let (x, y) = ((i % scan[1]) as f64, (i / scan[1]) as f64);
                data[p * n + i] = (100.0 * (1.0 + 0.3 * specimen(x - sh[0], y - sh[1]))) as f32;
            }
        }
        Held::from_f32(scan, det, data)
    }

    /// The optics of the made-up scans: a pattern pixel 2.5 mrad (a disc of 8 pixels at 20 mrad),
    /// the step 0.1 nm; so 0.5 scan pixels a pattern pixel is a defocus of 20 nm.
    fn base() -> Optics {
        Optics { wavelength: 0.00418, semi_angle: 0.02, step: 0.1, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 }
    }

    /// The point's contrast: the most over its 3 x 3 scan pixels, over the mean of the image.
    fn point(img: &[f32], u: usize) -> f64 {
        let (w, mean) = (48 * u, img.iter().map(|v| *v as f64).sum::<f64>() / img.len() as f64);
        let (cx, cy) = ((23.3 * u as f64 + (u as f64 - 1.0) / 2.0).round() as usize, (20.6 * u as f64 + (u as f64 - 1.0) / 2.0).round() as usize);
        let r = 2 * u;
        (cy - r..=cy + r).flat_map(|y| (cx - r..=cx + r).map(move |x| img[y * w + x] as f64 / mean - 1.0)).fold(f64::MIN, f64::max)
    }

    #[test]
    fn the_defocus_and_turn_come_back_and_the_point_is_sharper() {
        for method in [Method::Standard, Method::Sharpest] {
            for (per_px, turn, want_df, want_turn) in [(0.5, 30.0, 20.0, 30.0), (-0.5, 120.0, -20.0, 120.0), (0.5, 250.0, -20.0, 70.0)] {
                let held = made_up(per_px, turn, &[]);
                let (c, r) = crate::fourd::bright_disc(&held.mean, held.det).unwrap();
                let a = align(&held, c, r, None, method, None, &Stop::never()).unwrap();
                let f = optics_of(a.m, 2.5e-3, &base());
                assert!((f.defocus - DEFOCUS_SIGN * want_df).abs() < 0.6, "{method:?}: defocus {} against {want_df}", f.defocus);
                assert!((f.turn.0 - want_turn).abs() < 1.0, "{method:?}: turn {} against {want_turn}", f.turn.0);
                assert!(f.astig.0 < 0.4 && !f.turn.1, "{method:?}: {f:?}");
                let (plain, one, two) = (point(&a.plain(), 1), point(&a.render(1), 1), point(&a.render(2), 2));
                assert!(one > 3.0 * plain && two > 3.0 * plain && two > one, "{method:?}: plain {plain}, corrected {one}, upsampled {two}");
            }
        }
    }

    #[test]
    fn the_standard_method_finds_known_optics_mirrored_or_not() {
        // Defocus, astigmatism, turn and mirroring each made into shifts, found again from the
        // images alone.
        let cases = [(20.0, (0.0, 0.0), (35.0, false)), (-15.0, (4.0, 30.0), (100.0, false)), (20.0, (0.0, 0.0), (35.0, true)), (12.0, (3.0, -50.0), (160.0, true))];
        for (df, astig, turn) in cases {
            let want = Optics { defocus: df, astig, turn, ..base() };
            let held = made_up_by(shifts_of(&want, 2.5e-3), &[]);
            let a = align(&held, [12.0, 12.0], 8.0, None, Method::Standard, None, &Stop::never()).unwrap();
            let f = optics_of(a.m, 2.5e-3, &base());
            assert_eq!(f.turn.1, want.turn.1, "{f:?} against {want:?}");
            assert!((f.defocus - df).abs() < 0.5 && (f.turn.0 - turn.0).abs() < 1.5, "{f:?} against {want:?}");
            assert!((f.astig.0 - astig.0).abs() < 0.5, "{f:?} against {want:?}");
            if astig.0 > 0.0 {
                let d = (f.astig.1 - astig.1 + 90.0).rem_euclid(180.0) - 90.0;
                assert!(d.abs() < 5.0, "{f:?} against {want:?}");
            }
        }
    }

    #[test]
    fn optics_and_shifts_go_both_ways() {
        for (df, astig, turn) in [(20.0, (0.0, 0.0), (0.0, true)), (-7.0, (2.0, 10.0), (40.0, false)), (5.0, (1.5, -70.0), (170.0, true))] {
            let o = Optics { defocus: df, astig, turn, ..base() };
            let back = optics_of(shifts_of(&o, 2.5e-3), 2.5e-3, &base());
            assert!((back.defocus - df).abs() < 1e-9 && (back.turn.0 - turn.0).abs() < 1e-9 && back.turn.1 == turn.1, "{back:?} against {o:?}");
            assert!((back.astig.0 - astig.0).abs() < 1e-9, "{back:?} against {o:?}");
            if astig.0 > 0.0 {
                assert!(((back.astig.1 - astig.1 + 90.0).rem_euclid(180.0) - 90.0).abs() < 1e-9, "{back:?} against {o:?}");
            }
        }
        // Mirrored: the pattern's axes swapped, then turned.
        let f = optics_of([[0.0, 0.5], [0.5, 0.0]], 2.5e-3, &base());
        assert!(f.turn.1 && (f.defocus - DEFOCUS_SIGN * 20.0).abs() < 1e-9 && f.turn.0.abs() < 1e-9, "{f:?}");
    }

    #[test]
    fn smoothing_finds_the_peak_without_moving_it() {
        // A sharp spot moved by (2.25, -1.5), beside a faint broad one to one side: the
        // cross-correlation's peak is uneven. Smoothed, its top moves towards the broad side; the
        // shift found is still the plain peak's.
        let (ph, pw) = (64usize, 64usize);
        let (rf, cf, rb, cb) = (fft::complex_plan(pw, false), fft::complex_plan(ph, false), fft::complex_plan(pw, true), fft::complex_plan(ph, true));
        let spot = |x: f64, y: f64, cx: f64, cy: f64, s: f64| (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * s * s)).exp();
        let image = |f: &dyn Fn(f64, f64) -> f64| -> Vec<C> {
            let mut d: Vec<C> = (0..ph * pw).map(|i| Complex::new(f((i % pw) as f64, (i / pw) as f64) as f32, 0.0)).collect();
            fft2(&mut d, ph, pw, &*rf, &*cf);
            d
        };
        let reference = image(&|x, y| spot(x, y, 30.0, 30.0, 0.8));
        let moved = image(&|x, y| spot(x, y, 32.25, 28.5, 0.8));
        let uneven = image(&|x, y| spot(x, y, 32.25, 28.5, 0.8) + 0.1 * spot(x, y, 37.0, 28.5, 4.0));
        let back = (&*rb as &dyn rustfft::Fft<f32>, &*cb as &dyn rustfft::Fft<f32>);
        let truth = best_shift(&reference, &moved, ph, pw, 20, 0.0, back);
        assert!((truth[0].abs() - 2.25).abs() < 0.06 && (truth[1].abs() - 1.5).abs() < 0.06, "{truth:?}");
        let got = best_shift(&reference, &uneven, ph, pw, 20, 2.0, back);
        // The top of the smoothed cross-correlation: the reference smoothed, the peak then taken
        // as it is.
        let g = |i: usize, n: usize| (-2.0 * (std::f64::consts::PI * 2.0 * freq(i, n)).powi(2)).exp() as f32;
        let smoothed: Vec<C> = reference.iter().enumerate().map(|(i, v)| v * (g(i / pw, ph) * g(i % pw, pw))).collect();
        let top = best_shift(&smoothed, &uneven, ph, pw, 20, 0.0, back);
        let off = |a: [f64; 2]| (a[0] - truth[0]).hypot(a[1] - truth[1]);
        assert!(off(got) < 0.1 && off(top) > 0.3, "found {got:?}, smoothed top {top:?}, against {truth:?}");
    }

    #[test]
    fn the_fit_fits_when_its_shifts_are_close_to_it_and_large_enough() {
        let fitted = |m: [[f64; 2]; 2], scores: [f64; 2], subsets: usize| {
            let round = |score: f64| Round { groups: subsets, m, score, found: Vec::new() };
            Aligned { scan: [8, 8], images: Vec::new(), at: Vec::new(), weight: Vec::new(), level: 1.0, radius: 10.0, group: 1, m, method: Method::Standard, rounds: vec![round(9.0), round(scores[0]), round(scores[1])] }
        };
        // Half a scan pixel a pattern pixel: 5 at the disc's edge.
        let m = [[0.5, 0.0], [0.0, 0.5]];
        assert_eq!(fitted(m, [0.2, 0.1], 100).fits(), (0.2, true));
        // Thin WS2: 2 pixels from the fit, 4 at the edge.
        assert!(fitted([[0.4, 0.0], [0.0, 0.4]], [1.7, 2.1], 97).fits().1);
        // Scattered: a lattice alone, a thick crystal.
        assert!(!fitted(m, [3.3, 3.4], 177).fits().1 && !fitted(m, [12.0, 0.0], 256).fits().1);
        // Close to the fit, but too small to say which way they point (near focus).
        assert!(!fitted([[0.01, 0.0], [0.0, 0.01]], [0.5, 0.4], 177).fits().1);
        // The sharpest method has no shifts to fit.
        assert!(!Aligned { method: Method::Sharpest, ..fitted(m, [0.1, 0.1], 100) }.fits().1);
    }

    #[test]
    fn pixels_left_out_are_not_used() {
        let left = [11 * 24 + 12, 13 * 24 + 9, 5 * 24 + 14];
        let held = made_up(0.5, 30.0, &left);
        let mut mask = vec![false; 24 * 24];
        for p in left {
            mask[p] = true;
        }
        for method in [Method::Standard, Method::Sharpest] {
            let a = align(&held, [12.0, 12.0], 8.0, Some(&mask), method, None, &Stop::never()).unwrap();
            let f = optics_of(a.m, 2.5e-3, &base());
            assert!((f.defocus - DEFOCUS_SIGN * 20.0).abs() < 0.6 && (f.turn.0 - 30.0).abs() < 1.0, "{method:?}: {f:?}");
            let img = a.render(2);
            let mean = img.iter().map(|v| *v as f64).sum::<f64>() / img.len() as f64;
            assert!(img.iter().all(|v| v.is_finite() && (*v as f64) < 2.0 * mean));
        }
    }
}
