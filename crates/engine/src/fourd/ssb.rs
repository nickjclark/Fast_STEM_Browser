//! Single side-band ptychography (SSB; Rodenburg 1993, Pennycook et al. 2015), on held data.
//!
//! For each spatial frequency Q of the scan, the Fourier transform over the scan of the bright
//! disc's pixels carries the object's Q component where the central disc overlaps the disc
//! shifted by Q (one "trotter") and its conjugate where it overlaps the disc shifted by -Q (the
//! other). The difference of the two trotters' means, for every Q, is the object's spectrum;
//! its inverse transform is the object, whose angle is the phase image. As the reference
//! (ptychography40's `generate_mask`), each trotter excludes the other's overlap, and trotters
//! are dropped where the discs don't overlap.
//!
//! With the data held pixel by pixel, step one is a 2-D FFT over the scan of each bright-disc
//! pixel's run (the disc binned until it has at most `MOST_DISC` pixels: on MoS2, binning 2 x 2
//! gave the same image, correlation 0.98, in a seventh of the time); step two goes through the scan frequencies, a range per core, adding the
//! pixels inside its two trotters. Step one doesn't depend on the optics, so it is kept
//! (`Prepared`) and step two alone runs again when they change.
//!
//! Aberrations are corrected: each trotter pixel's value is turned by the difference of the
//! probe's aberration phase at the two discs' points it joins (as in Pennycook et al. 2015 and
//! Yang et al. 2016). The phase, for an angle theta at azimuth phi, is
//! chi = 2 pi / wavelength x (C1 theta^2 / 2 + A1 theta^2 cos 2(phi - phi1) / 2
//!       + A2 theta^3 cos 3(phi - phi2) / 3 + C3 theta^4 / 4):
//! defocus C1, two-fold astigmatism A1, three-fold astigmatism A2, spherical aberration C3. It
//! is worked out as polynomials in the angle's two components, without trigonometry, since it
//! is needed hundreds of millions of times a run. Its sign was fixed on simulated data, a
//! probe defocused by a known amount.

use rayon::prelude::*;
use rustfft::num_complex::Complex;

use super::Held;
use crate::fft;
use crate::task::Stop;

/// What SSB needs to know about the experiment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Optics {
    /// Electron wavelength, in the same length unit as `step` (both nm, say).
    pub wavelength: f64,
    /// Probe convergence semi-angle, radians.
    pub semi_angle: f64,
    /// Scan step, along x and y.
    pub step: f64,
    /// The turn (degrees) and mirroring from the pattern's axes to the scan's, as the centre of
    /// mass finds it (`com::best_turn`).
    pub turn: (f64, bool),
    /// Defocus (C1), in the same unit as `wavelength`.
    pub defocus: f64,
    /// Two-fold astigmatism (A1): size, same unit, and angle in degrees on the pattern's axes.
    pub astig: (f64, f64),
    /// Three-fold astigmatism (A2): size and angle.
    pub trefoil: (f64, f64),
    /// Spherical aberration (C3), same unit.
    pub cs: f64,
}

impl Optics {
    /// Any aberration to correct.
    fn aberrated(&self) -> bool {
        self.defocus != 0.0 || self.astig.0 != 0.0 || self.trefoil.0 != 0.0 || self.cs != 0.0
    }

    /// The aberration phase at the angle (`tx`, `ty`), radians, on the pattern's axes.
    pub fn chi(&self, tx: f64, ty: f64) -> f64 {
        self.phase().at(tx, ty)
    }

    /// The aberration phase's angles worked out once, for many points.
    fn phase(&self) -> Phase {
        let (c2, s2) = ((2.0 * self.astig.1).to_radians().cos(), (2.0 * self.astig.1).to_radians().sin());
        let (c3, s3) = ((3.0 * self.trefoil.1).to_radians().cos(), (3.0 * self.trefoil.1).to_radians().sin());
        Phase { o: *self, c2, s2, c3, s3 }
    }
}

/// [`Optics::chi`] with its sines and cosines worked out: the Guess asked for them twice for
/// every pixel of every trotter, a third of its time.
struct Phase {
    o: Optics,
    c2: f64,
    s2: f64,
    c3: f64,
    s3: f64,
}

impl Phase {
    fn at(&self, tx: f64, ty: f64) -> f64 {
        let (o, c2, s2, c3, s3) = (&self.o, self.c2, self.s2, self.c3, self.s3);
        let t2 = tx * tx + ty * ty;
        // theta^2 cos 2(phi - a) and theta^3 cos 3(phi - b), from the components.
        let two = (tx * tx - ty * ty) * c2 + 2.0 * tx * ty * s2;
        let three = (tx * tx * tx - 3.0 * tx * ty * ty) * c3 + (3.0 * tx * tx * ty - ty * ty * ty) * s3;
        std::f64::consts::TAU / o.wavelength * (0.5 * o.defocus * t2 + 0.5 * o.astig.0 * two + o.trefoil.0 * three / 3.0 + 0.25 * o.cs * t2 * t2)
    }
}

/// Each disc pixel's scan FFT, one after another in one block: as one block each (0.5 MB for a
/// 254 x 255 scan) they came fresh from Windows one by one, the threads taking turns, and took
/// most of SSB's first step at full size (5,000 pixels: 1.2 s of 2.0).
struct Spectra {
    n: usize,
    data: Vec<Complex<f32>>,
}

impl std::ops::Index<usize> for Spectra {
    type Output = [Complex<f32>];
    fn index(&self, k: usize) -> &[Complex<f32>] {
        &self.data[k * self.n..(k + 1) * self.n]
    }
}

/// `len` zeros, from the system already zeroed (2.6 GB written with zeros first took a pass), or
/// `None` if there isn't the memory.
fn zeroed(len: usize) -> Option<Vec<Complex<f32>>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<Complex<f32>>(len).ok()?;
    // SAFETY: the layout is not empty.
    let p = unsafe { std::alloc::alloc_zeroed(layout) } as *mut Complex<f32>;
    // SAFETY: allocated by the global allocator with the layout of `len` of them, all bits zero,
    // which is the complex number 0.
    (!p.is_null()).then(|| unsafe { Vec::from_raw_parts(p, len, len) })
}

impl Spectra {
    fn iter(&self) -> std::slice::Chunks<'_, Complex<f32>> {
        self.data.chunks(self.n.max(1))
    }
}

/// Step one of SSB, kept for running step two again with other optics: the bright disc's pixels
/// (as positions from its centre, in its own binned pixels) and each one's scan FFT.
pub struct Prepared {
    disc: Vec<(usize, f64, f64)>,
    g: Spectra,
    scan: [usize; 2],
    /// The disc's radius in its binned pixels.
    r: f64,
}

/// Bright-disc pixels SSB works on, at most; the disc is binned to bring it down.
pub const MOST_DISC: usize = 6000;

/// The relativistic electron wavelength in nm at `volts`.
pub fn wavelength_nm(volts: f64) -> f64 {
    1.226_426 / (volts * (1.0 + 0.978_476e-6 * volts)).sqrt()
}

/// The complex object from SSB: one value per scan position (row-major). `centre` and `radius`
/// are the bright disc's, in full pattern pixels (pixel centres at +0.5); `mask` (on the held
/// patterns) leaves pixels out.
pub fn ssb(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, optics: &Optics, stop: &Stop) -> Result<Vec<Complex<f32>>, String> {
    run(&prepare(held, centre, radius, mask, stop)?, optics, stop)
}

/// Step one: the bright disc's pixels and their scan FFTs. See [`ssb`].
pub fn prepare(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, stop: &Stop) -> Result<Prepared, String> {
    let [sh, sw] = held.scan;
    let n = sh * sw;
    let (hh, hw) = (held.det[0], held.det[1]);
    // The disc's own binning, on top of the held one, to keep it to MOST_DISC pixels.
    let r_held = radius / held.bin as f64;
    // Each disc pixel's FFT over the scan takes 8 bytes a position: kept to a quarter of the free
    // memory (a full-size disc of 6,000 pixels on a 254 x 255 scan is 3.1 GB).
    let room = crate::memory_free(0).map_or(u64::MAX, |f| f / 4);
    let mut extra = 1usize;
    while std::f64::consts::PI * (r_held / extra as f64).powi(2) > MOST_DISC as f64 || extra < 64 && (std::f64::consts::PI * (r_held / extra as f64).powi(2)) as u64 * n as u64 * 8 > room {
        extra *= 2;
    }
    let (dh, dw) = (hh / extra, hw / extra);
    let b = (held.bin * extra) as f64;
    let (cx, cy, r) = (centre[0] / b, centre[1] / b, radius / b);
    if !(r > 1.0) || n < 4 {
        return Err("the bright disc is too small".into());
    }
    // The bright disc's pixels, as positions from its centre; a binned pixel is left out if any
    // pixel in it is masked.
    let mut disc: Vec<(usize, f64, f64)> = Vec::new();
    for y in 0..dh {
        for x in 0..dw {
            let (kx, ky) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
            let masked = mask.is_some_and(|m| (y * extra..(y + 1) * extra).any(|yy| (x * extra..(x + 1) * extra).any(|xx| m[yy * hw + xx])));
            if kx.hypot(ky) < r && !masked {
                disc.push((y * dw + x, kx, ky));
            }
        }
    }
    if disc.is_empty() {
        return Err("no pixels in the bright disc".into());
    }
    let (row_fft, col_fft) = (fft::real_plan(sw), fft::complex_plan(sh, false));
    let done = std::sync::atomic::AtomicUsize::new(0);
    super::report(0.0, "SSB");
    let report = super::reporter();
    // Each disc pixel's run over the scan, a batch at a time (read in one pass over full-size
    // frames), then its FFT.
    let groups: Vec<Vec<usize>> = disc
        .iter()
        .map(|(p, _, _)| {
            let (y, x) = (p / dw, p % dw);
            (y * extra..(y + 1) * extra).flat_map(|yy| (x * extra..(x + 1) * extra).map(move |xx| yy * hw + xx)).collect()
        })
        .collect();
    // Batches of 512 MB of runs; over full-size frames each batch is a pass over every frame
    // (about a second for the 17 GB scan), so up to 1.6 GB in one pass there while free memory
    // holds four times the runs (a disc of 2,000 to 6,000 pixels took 2 or 3 passes).
    let all = groups.len() * 4 * n;
    let one_pass = matches!(held.data, super::HeldData::Full(_)) && all <= 1600 << 20 && crate::memory_free(0).is_none_or(|f| f > 4 * all as u64);
    let batch = if one_pass { groups.len().max(1) } else { ((512usize << 20) / (4 * n.max(1))).max(1) };
    let mut data = zeroed(disc.len() * n).ok_or("not enough memory for SSB's first step")?;
    for (b, part) in groups.chunks(batch).enumerate() {
        let runs = held.runs_of(part, stop)?;
        let out = &mut data[b * batch * n..(b * batch + part.len()) * n];
        runs.par_chunks(n).zip(out.par_chunks_mut(n)).try_for_each_init(Fft2Work::default, |work, (run, d)| -> Result<(), String> {
            stop.check().map_err(|_| "stopped".to_string())?;
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k % 256 == 0 {
                report(0.8 * k as f32 / disc.len() as f32, "SSB");
            }
            fft2_into(run, sh, sw, &*row_fft.r2c, &*col_fft, work, d);
            Ok(())
        })?;
    }
    Ok(Prepared { disc, g: Spectra { n, data }, scan: held.scan, r })
}

/// Which way the aberration phase is taken off; fixed on simulated data (see the tests).
const CHI_SIGN: f64 = -1.0;

/// Step two: the object from prepared data and the optics. See [`ssb`].
pub fn run(prep: &Prepared, optics: &Optics, stop: &Stop) -> Result<Vec<Complex<f32>>, String> {
    let [sh, sw] = prep.scan;
    let n = sh * sw;
    let spectrum = spectrum(prep, optics, stop)?;
    let (row_inv, col_inv) = (fft::complex_plan(sw, true), fft::complex_plan(sh, true));
    let mut obj = spectrum;
    fft2_complex(&mut obj, sh, sw, &*row_inv, &*col_inv);
    let scale = 1.0 / n as f32;
    Ok(obj.into_iter().map(|v| v * scale).collect())
}

/// The object's spectrum: for each scan frequency, the two trotters' means (step two without
/// the last inverse transform).
fn spectrum(prep: &Prepared, optics: &Optics, stop: &Stop) -> Result<Vec<Complex<f32>>, String> {
    let n = prep.scan[0] * prep.scan[1];
    spectrum_at(prep, optics, &(0..n).collect::<Vec<usize>>(), stop)
}

/// The spectrum at the scan frequencies `qs` only.
fn spectrum_at(prep: &Prepared, optics: &Optics, qs: &[usize], stop: &Stop) -> Result<Vec<Complex<f32>>, String> {
    let [sh, sw] = prep.scan;
    let (disc, g, r) = (&prep.disc, &prep.g, prep.r);
    // A scan frequency (index) as a shift of the disc, in its pixels on the pattern's axes:
    // q = index / (count x step), as an angle q x wavelength, as pixels of the disc whose radius
    // is the semi-angle; then the turn undone (scan axes back to pattern axes).
    let per_q = optics.wavelength * r / optics.semi_angle;
    let (s, c) = ((-optics.turn.0).to_radians().sin(), (-optics.turn.0).to_radians().cos());
    let shift = |qy: usize, qx: usize| -> (f64, f64) {
        let fy = if qy <= sh / 2 { qy as f64 } else { qy as f64 - sh as f64 } / (sh as f64 * optics.step);
        let fx = if qx <= sw / 2 { qx as f64 } else { qx as f64 - sw as f64 } / (sw as f64 * optics.step);
        let (ax, ay) = (c * fx - s * fy, s * fx + c * fy);
        let (ax, ay) = if optics.turn.1 { (ay, ax) } else { (ax, ay) };
        (ax * per_q, ay * per_q)
    };
    // The aberration phase at a point of the pattern, in disc pixels from its centre: the angle
    // is pixels x semi-angle / r.
    let per_px = optics.semi_angle / r;
    let phase = optics.phase();
    let chi = |x: f64, y: f64| phase.at(x * per_px, y * per_px);
    let aberrated = optics.aberrated();
    // Each disc pixel's own phase, the same for every frequency.
    let own: Vec<f64> = if aberrated { disc.iter().map(|(_, kx, ky)| chi(*kx, *ky)).collect() } else { Vec::new() };
    let turned = |v: Complex<f32>, phase: f64| v * Complex::from_polar(1.0f32, (CHI_SIGN * phase) as f32);
    let r2 = r * r;
    stop.check().map_err(|_| "stopped".to_string())?;
    let spectrum: Vec<Complex<f32>> = qs
        .par_iter()
        .map(|&q| {
            let (qy, qx) = (q / sw, q % sw);
            if q == 0 {
                let sum: Complex<f32> = g.iter().map(|v| v[0]).sum();
                return sum / disc.len() as f32;
            }
            let (sx, sy) = shift(qy, qx);
            if sx * sx + sy * sy > 4.0 * r2 {
                return Complex::new(0.0, 0.0);
            }
            let (mut plus, mut minus) = (Complex::new(0.0f32, 0.0), Complex::new(0.0f32, 0.0));
            let (mut np, mut nm) = (0u32, 0u32);
            for (k, (_, kx, ky)) in disc.iter().enumerate() {
                let in_p = (kx - sx).powi(2) + (ky - sy).powi(2) < r2;
                let in_m = (kx + sx).powi(2) + (ky + sy).powi(2) < r2;
                if in_p && !in_m {
                    let v = g[k][q];
                    plus += if aberrated { turned(v, own[k] - chi(kx - sx, ky - sy)) } else { v };
                    np += 1;
                } else if in_m && !in_p {
                    let v = g[k][q];
                    minus += if aberrated { turned(v, chi(kx + sx, ky + sy) - own[k]) } else { v };
                    nm += 1;
                }
            }
            if np == 0 || nm == 0 {
                return Complex::new(0.0, 0.0);
            }
            (plus / np as f32 - minus / nm as f32) * 0.5
        })
        .collect();
    Ok(spectrum)
}

/// How strong the SSB signal is with these aberrations: the spectrum's power away from zero
/// frequency. Wrong aberrations turn the parts of each trotter against each other, so they
/// partly cancel; the right ones add them up.
fn signal(prep: &Prepared, optics: &Optics, qs: &[usize], stop: &Stop) -> Result<f64, String> {
    Ok(spectrum_at(prep, optics, qs, stop)?.iter().map(|v| v.norm_sqr() as f64).sum())
}

/// The scan frequencies whose disc shift is less than `most` of the most the discs overlap at
/// (two radii), every `every`th of them; never zero frequency.
fn frequencies(prep: &Prepared, optics: &Optics, most: f64, every: usize) -> Vec<usize> {
    let [sh, sw] = prep.scan;
    let per_q = optics.wavelength * prep.r / optics.semi_angle;
    (1..sh * sw)
        .filter(|q| {
            let (qy, qx) = (q / sw, q % sw);
            let fy = if qy <= sh / 2 { qy as f64 } else { qy as f64 - sh as f64 } / (sh as f64 * optics.step);
            let fx = if qx <= sw / 2 { qx as f64 } else { qx as f64 - sw as f64 } / (sw as f64 * optics.step);
            fx.hypot(fy) * per_q < most * 2.0 * prep.r
        })
        .step_by(every.max(1))
        .collect()
}

/// The aberration phase's six terms at the angle (x, y), as shares of the semi-angle: defocus,
/// two-fold astigmatism's x and y parts, three-fold's, and spherical aberration. The phase is
/// the sum of these times the terms' sizes `v`, each in radians at the aperture's edge.
fn terms(x: f64, y: f64) -> [f64; 6] {
    let t2 = x * x + y * y;
    [0.5 * t2, 0.5 * (x * x - y * y), x * y, (x * x * x - 3.0 * x * y * y) / 3.0, (3.0 * x * x * y - y * y * y) / 3.0, 0.25 * t2 * t2]
}

/// The optics' aberrations as the sizes of `terms`.
fn to_terms(o: &Optics) -> [f64; 6] {
    let (k, a) = (std::f64::consts::TAU / o.wavelength, o.semi_angle);
    let (a1, a2) = ((2.0 * o.astig.1).to_radians(), (3.0 * o.trefoil.1).to_radians());
    let (k2, k3, k4) = (k * a * a, k * a.powi(3), k * a.powi(4));
    [k2 * o.defocus, k2 * o.astig.0 * a1.cos(), k2 * o.astig.0 * a1.sin(), k3 * o.trefoil.0 * a2.cos(), k3 * o.trefoil.0 * a2.sin(), k4 * o.cs]
}

/// The optics with the aberrations whose `terms` have sizes `v`.
fn from_terms(v: [f64; 6], o: &Optics) -> Optics {
    let (k, a) = (std::f64::consts::TAU / o.wavelength, o.semi_angle);
    let (k2, k3, k4) = (k * a * a, k * a.powi(3), k * a.powi(4));
    Optics {
        defocus: v[0] / k2,
        astig: (v[1].hypot(v[2]) / k2, 0.5 * v[2].atan2(v[1]).to_degrees()),
        trefoil: (v[3].hypot(v[4]) / k3, v[4].atan2(v[3]).to_degrees() / 3.0),
        cs: v[5] / k4,
        ..*o
    }
}

/// The solution of `a` x = `b` (n x n, n up to 6) by elimination with pivoting, if it has one.
fn solve(mut a: [[f64; 6]; 6], mut b: [f64; 6], n: usize) -> Option<[f64; 6]> {
    for c in 0..n {
        let p = (c..n).max_by(|i, j| a[*i][c].abs().total_cmp(&a[*j][c].abs()))?;
        if a[p][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0f64; 6];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| a[c][k] * x[k]).sum();
        x[c] = (b[c] - s) / a[c][c];
    }
    Some(x)
}

/// The aberrations guessed from the data. Inside one trotter, where the disc shifted by S
/// overlaps the unshifted one, the data's phase is the aberration phase's difference between
/// the two, chi(K) - chi(K - S), plus the object's (the same across the trotter). So the phase
/// difference between neighbouring pixels of a trotter is linear in the six aberration terms
/// (defocus, two-fold and three-fold astigmatism, spherical aberration), and every pair of
/// neighbouring pixels of every trotter gives an equation; they are solved by least squares,
/// each weighted by its strength. That is done four times, the shifts allowed growing from a
/// third of the disc's radius to one and a half, each time on what the last left (so the
/// phase never wraps). Three-fold astigmatism and spherical aberration are kept from that fit
/// only if they make the SSB signal stronger than the values given; then a simplex search on
/// the signal's strength (Nelder and Mead) refines defocus and two-fold astigmatism. `report`
/// is told how far it has got (0 to 1).
pub fn guess(prep: &Prepared, optics: &Optics, stop: &Stop, report: &dyn Fn(f32)) -> Result<Optics, String> {
    search(prep, optics, true, stop, report)
}

/// Defocus and two-fold astigmatism refined from `optics` (the parallax fit's, say), the rest as
/// given: [`guess`]'s least-squares fit of those two alone, kept if it makes the signal stronger
/// than `optics` does, then its simplex search. `report` is told how far it has got (0 to 1).
pub fn refine(prep: &Prepared, optics: &Optics, stop: &Stop, report: &dyn Fn(f32)) -> Result<Optics, String> {
    search(prep, optics, false, stop, report)
}

/// [`guess`] (`every` term fitted) or [`refine`].
fn search(prep: &Prepared, optics: &Optics, every: bool, stop: &Stop, report: &dyn Fn(f32)) -> Result<Optics, String> {
    let [sh, sw] = prep.scan;
    let (disc, g, r) = (&prep.disc, &prep.g, prep.r);
    // The disc pixels by place, to find each one's neighbours.
    let (x0, y0) = (disc.iter().map(|d| d.1.floor() as i64).min().unwrap_or(0), disc.iter().map(|d| d.2.floor() as i64).min().unwrap_or(0));
    let (x1, y1) = (disc.iter().map(|d| d.1.floor() as i64).max().unwrap_or(0), disc.iter().map(|d| d.2.floor() as i64).max().unwrap_or(0));
    let (gw, gh) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
    let mut at = vec![usize::MAX; gw * gh];
    for (k, d) in disc.iter().enumerate() {
        at[(d.2.floor() as i64 - y0) as usize * gw + (d.1.floor() as i64 - x0) as usize] = k;
    }
    let cell = |k: usize| ((disc[k].1.floor() as i64 - x0) as usize, (disc[k].2.floor() as i64 - y0) as usize);
    let per_q = optics.wavelength * r / optics.semi_angle;
    let (sn, cs) = ((-optics.turn.0).to_radians().sin(), (-optics.turn.0).to_radians().cos());
    let shift = |q: usize| -> (f64, f64) {
        let (qy, qx) = (q / sw, q % sw);
        let fy = if qy <= sh / 2 { qy as f64 } else { qy as f64 - sh as f64 } / (sh as f64 * optics.step);
        let fx = if qx <= sw / 2 { qx as f64 } else { qx as f64 - sw as f64 } / (sw as f64 * optics.step);
        let (ax, ay) = (cs * fx - sn * fy, sn * fx + cs * fy);
        let (ax, ay) = if optics.turn.1 { (ay, ax) } else { (ax, ay) };
        (ax * per_q, ay * per_q)
    };
    let r2 = r * r;
    // The data's phase is the opposite of the correction's.
    let sign = -CHI_SIGN;
    // One least-squares step from `v` with the terms `free` (others held): the change to `v`.
    let step = |v: [f64; 6], free: &[usize], most: f64| -> Result<[f64; 6], String> {
        stop.check().map_err(|_| "stopped".to_string())?;
        let qs: Vec<usize> = (1..sh * sw).filter(|q| {
            let (sx, sy) = shift(*q);
            let d = sx.hypot(sy);
            d >= 0.5 && d <= most * r
        }).collect();
        // A few thousand frequencies are plenty.
        let every = qs.len().div_ceil(3000).max(1);
        let nf = free.len();
        let (ata, atb) = qs
            .par_iter()
            .step_by(every)
            .map(|&q| {
                let (sx, sy) = shift(q);
                let in_p = |k: usize| {
                    let (kx, ky) = (disc[k].1, disc[k].2);
                    (kx - sx).powi(2) + (ky - sy).powi(2) < r2 && (kx + sx).powi(2) + (ky + sy).powi(2) >= r2
                };
                let (ssx, ssy) = (sx / r, sy / r);
                let mut ata = [[0f64; 6]; 6];
                let mut atb = [0f64; 6];
                for k in 0..disc.len() {
                    if !in_p(k) {
                        continue;
                    }
                    let (cx, cy) = cell(k);
                    let v0 = g[k][q];
                    let v0 = Complex::new(v0.re as f64, v0.im as f64);
                    let (kx, ky) = (disc[k].1 / r, disc[k].2 / r);
                    let (a0, b0) = (terms(kx, ky), terms(kx - ssx, ky - ssy));
                    for (dx, dy) in [(1usize, 0usize), (0, 1)] {
                        let (nx, ny) = (cx + dx, cy + dy);
                        if nx >= gw || ny >= gh {
                            continue;
                        }
                        let j = at[ny * gw + nx];
                        if j == usize::MAX || !in_p(j) {
                            continue;
                        }
                        let (jx, jy) = (disc[j].1 / r, disc[j].2 / r);
                        let (a1, b1) = (terms(jx, jy), terms(jx - ssx, jy - ssy));
                        let row: [f64; 6] = std::array::from_fn(|u| sign * ((a1[u] - b1[u]) - (a0[u] - b0[u])));
                        let w1 = g[j][q];
                        let prod = Complex::new(w1.re as f64, w1.im as f64) * v0.conj();
                        let weight = prod.norm();
                        if weight == 0.0 {
                            continue;
                        }
                        let pred: f64 = (0..6).map(|u| v[u] * row[u]).sum();
                        let left = (prod * Complex::from_polar(1.0, -pred)).arg();
                        for (a, &u) in free.iter().enumerate() {
                            atb[a] += weight * row[u] * left;
                            for (b, &w) in free.iter().enumerate() {
                                ata[a][b] += weight * row[u] * row[w];
                            }
                        }
                    }
                }
                (ata, atb)
            })
            .reduce(|| ([[0f64; 6]; 6], [0f64; 6]), |(mut a, mut b), (c, d)| {
                for i in 0..6 {
                    b[i] += d[i];
                    for j in 0..6 {
                        a[i][j] += c[i][j];
                    }
                }
                (a, b)
            });
        // A touch of damping, for terms the data says little about.
        let mut ata = ata;
        let tr: f64 = (0..nf).map(|i| ata[i][i]).sum::<f64>() / nf.max(1) as f64;
        for i in 0..nf {
            ata[i][i] += 1e-6 * tr;
        }
        let d = solve(ata, atb, nf).ok_or("too little signal to guess from")?;
        let mut out = [0f64; 6];
        for (a, &u) in free.iter().enumerate() {
            out[u] = d[a];
        }
        Ok(out)
    };
    let fit = |free: &[usize], from: f32, to: f32| -> Result<[f64; 6], String> {
        let mut v = to_terms(optics);
        for (i, most) in [0.35, 0.7, 1.0, 1.5].iter().enumerate() {
            report(from + (to - from) * i as f32 / 4.0);
            let d = step(v, free, *most)?;
            for u in 0..6 {
                v[u] += d[u];
            }
        }
        Ok(v)
    };
    report(0.0);
    let all = frequencies(prep, optics, 1.0, 3);
    let first = if every {
        // Every term, and the first two with the others as given; the stronger signal kept.
        let every = fit(&[0, 1, 2, 3, 4, 5], 0.0, 0.25)?;
        let two = fit(&[0, 1, 2], 0.25, 0.5)?;
        let (o_every, o_two) = (from_terms(every, optics), from_terms(two, optics));
        if signal(prep, &o_every, &all, stop)? > signal(prep, &o_two, &all, stop)? { o_every } else { o_two }
    } else {
        // The first two alone, or none if the fit makes the signal weaker.
        let two = from_terms(fit(&[0, 1, 2], 0.0, 0.5)?, optics);
        let two = Optics { defocus: two.defocus, astig: two.astig, ..*optics };
        if signal(prep, &two, &all, stop)? >= signal(prep, optics, &all, stop)? { two } else { *optics }
    };
    // Defocus and two-fold astigmatism refined on the signal's strength, in depths of field.
    let dof = optics.wavelength / (optics.semi_angle * optics.semi_angle);
    let to_optics = |v: [f64; 3]| Optics { defocus: v[0] * dof, astig: (v[1].hypot(v[2]) * dof, 0.5 * v[2].atan2(v[1]).to_degrees()), ..first };
    let a2 = (first.astig.1 * 2.0).to_radians();
    let start = [first.defocus / dof, first.astig.0 / dof * a2.cos(), first.astig.0 / dof * a2.sin()];
    let tries = std::cell::Cell::new(0usize);
    let best = simplex(start, 0.25, 0.02, &|v| {
        tries.set(tries.get() + 1);
        report((0.5 + 0.5 * tries.get() as f32 / 90.0).min(0.99));
        signal(prep, &to_optics(v), &all, stop)
    })?;
    report(1.0);
    Ok(to_optics(best))
}

/// How strong the SSB signal is with these optics (what [`guess`] makes largest), over the scan
/// frequencies where the discs overlap.
pub fn strength(prep: &Prepared, optics: &Optics, stop: &Stop) -> Result<f64, String> {
    signal(prep, optics, &frequencies(prep, optics, 1.0, 3), stop)
}

/// [`guess`] from each of `starts`, the one with the strongest signal kept: a start far from the
/// truth (an astigmatism the guess does not agree with, say) can leave it at a weaker optimum.
/// `report` is told how far it has got (0 to 1).
pub fn guess_from(prep: &Prepared, starts: &[Optics], stop: &Stop, report: &dyn Fn(f32)) -> Result<Optics, String> {
    let n = starts.len().max(1) as f32;
    let mut best: Option<(f64, Optics)> = None;
    for (i, start) in starts.iter().enumerate() {
        let found = guess(prep, start, stop, &|f| report((i as f32 + f) / n))?;
        let s = strength(prep, &found, stop)?;
        if best.as_ref().is_none_or(|b| s > b.0) {
            best = Some((s, found));
        }
    }
    best.map(|b| b.1).ok_or_else(|| "nothing to guess from".to_string())
}

/// The point near `start` where `f` is largest, by a simplex search (Nelder and Mead) starting
/// `step` across and stopping when it is `tol` across.
fn simplex(start: [f64; 3], step: f64, tol: f64, f: &dyn Fn([f64; 3]) -> Result<f64, String>) -> Result<[f64; 3], String> {
    let mut pts: Vec<([f64; 3], f64)> = vec![(start, f(start)?)];
    for d in 0..3 {
        let mut v = start;
        v[d] += step;
        pts.push((v, f(v)?));
    }
    for _ in 0..90 {
        pts.sort_by(|a, b| b.1.total_cmp(&a.1));
        let spread = (1..4).map(|i| (0..3).map(|d| (pts[i].0[d] - pts[0].0[d]).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
        if spread < tol {
            break;
        }
        let c: [f64; 3] = std::array::from_fn(|d| (pts[0].0[d] + pts[1].0[d] + pts[2].0[d]) / 3.0);
        let worst = pts[3];
        let along = |t: f64| -> [f64; 3] { std::array::from_fn(|d| c[d] + t * (worst.0[d] - c[d])) };
        let r = along(-1.0);
        let fr = f(r)?;
        if fr > pts[0].1 {
            let e = along(-2.0);
            let fe = f(e)?;
            pts[3] = if fe > fr { (e, fe) } else { (r, fr) };
        } else if fr > pts[2].1 {
            pts[3] = (r, fr);
        } else {
            let k = along(0.5);
            let fk = f(k)?;
            if fk > worst.1 {
                pts[3] = (k, fk);
            } else {
                for i in 1..4 {
                    let v: [f64; 3] = std::array::from_fn(|d| pts[0].0[d] + 0.5 * (pts[i].0[d] - pts[0].0[d]));
                    pts[i] = (v, f(v)?);
                }
            }
        }
    }
    pts.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(pts[0].0)
}

/// A real `h` x `w` grid's 2-D FFT: real FFTs along the rows (half the work), the half of the
/// columns they give in one call, the other half from symmetry. 1.7 times as fast as complex FFTs
/// throughout on a 254-row scan, whose 127 goes through rustfft's slowest method.
#[cfg(test)]
fn fft2(v: &[f32], h: usize, w: usize, row: &dyn realfft::RealToComplex<f32>, col: &dyn rustfft::Fft<f32>) -> Vec<Complex<f32>> {
    let mut d = vec![Complex::new(0.0, 0.0); h * w];
    fft2_into(v, h, w, row, col, &mut Fft2Work::default(), &mut d);
    d
}

/// The work buffers of [`fft2_into`], kept by each core rather than made for each disc pixel.
#[derive(Default)]
struct Fft2Work {
    inp: Vec<f32>,
    spec: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    t: Vec<Complex<f32>>,
    cs: Vec<Complex<f32>>,
}

/// A real `h` x `w` grid's 2-D FFT into `d` (`h * w`), with work buffers kept between calls.
#[allow(clippy::too_many_arguments)]
fn fft2_into(v: &[f32], h: usize, w: usize, row: &dyn realfft::RealToComplex<f32>, col: &dyn rustfft::Fft<f32>, b: &mut Fft2Work, d: &mut [Complex<f32>]) {
    let half = w / 2 + 1;
    if b.inp.len() != w {
        (b.inp, b.spec, b.scratch) = (row.make_input_vec(), row.make_output_vec(), row.make_scratch_vec());
    }
    let zero = Complex::new(0.0, 0.0);
    b.t.resize(half * h, zero);
    b.cs.resize(col.get_inplace_scratch_len(), zero);
    let (inp, spec, scratch, t) = (&mut b.inp, &mut b.spec, &mut b.scratch, &mut b.t);
    // The rows' spectra, by columns.
    for r in 0..h {
        inp.copy_from_slice(&v[r * w..(r + 1) * w]);
        row.process_with_scratch(inp, spec, scratch).expect("sizes made for it");
        for (c, x) in spec.iter().enumerate() {
            t[c * h + r] = *x;
        }
    }
    col.process_with_scratch(t, &mut b.cs);
    for c in 0..half {
        for r in 0..h {
            d[r * w + c] = t[c * h + r];
        }
    }
    // A real grid's spectrum at (-ky, -kx) is the conjugate of that at (ky, kx).
    for r in 0..h {
        for c in half..w {
            d[r * w + c] = d[((h - r) % h) * w + (w - c)].conj();
        }
    }
}

/// A complex `h` x `w` grid's 2-D FFT in place, rows then columns.
fn fft2_complex(d: &mut [Complex<f32>], h: usize, w: usize, row: &dyn rustfft::Fft<f32>, col: &dyn rustfft::Fft<f32>) {
    for r in d.chunks_mut(w) {
        row.process(r);
    }
    let mut t = vec![Complex::new(0.0, 0.0); h];
    for c in 0..w {
        for r in 0..h {
            t[r] = d[r * w + c];
        }
        col.process(&mut t);
        for r in 0..h {
            d[r * w + c] = t[r];
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_real_grid_fft_matches_complex_ffts_throughout() {
        for (h, w) in [(6, 8), (7, 5), (254, 255), (1, 4), (9, 1)] {
            let v: Vec<f32> = (0..h * w).map(|i| ((i * 7919) % 101) as f32 * 0.1 - 3.0).collect();
            let (rf, cf) = (fft::complex_plan(w, false), fft::complex_plan(h, false));
            let mut want: Vec<Complex<f32>> = v.iter().map(|x| Complex::new(*x, 0.0)).collect();
            fft2_complex(&mut want, h, w, &*rf, &*cf);
            let got = fft2(&v, h, w, &*fft::real_plan(w).r2c, &*cf);
            let big = want.iter().map(|z| z.norm()).fold(0f32, f32::max);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).norm() <= 1e-5 * big, "{h} x {w}: {a} against {b}");
            }
        }
    }

    /// A weak phase object scanned with a disc-aperture probe: the pattern at each position is
    /// |FFT(probe x object)|^2 over a 32 x 32 window. The probe's disc has a radius of 8 pattern
    /// pixels; with a wavelength of 1 and a scan step of 1, its semi-angle is 8 / 32.
    pub(crate) fn simulated() -> (Held, Vec<f32>, Optics) {
        simulated_with(&plain())
    }

    /// The simulation's optics with no aberrations.
    fn plain() -> Optics {
        Optics { wavelength: 1.0, semi_angle: 8.0 / 32.0, step: 1.0, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 }
    }

    /// As `simulated`, the probe aberrated as `aberr` says (lengths in scan steps, the wavelength
    /// being 1).
    fn simulated_with(aberr: &Optics) -> (Held, Vec<f32>, Optics) {
        let (m, scan) = (32usize, [32usize, 32usize]);
        let n = scan[0] * scan[1];
        // The object's phase: a few soft bumps, periodic over the scan.
        let phase: Vec<f32> = (0..n).map(|i| {
            let (y, x) = ((i / 32) as f32, (i % 32) as f32);
            let bump = |cx: f32, cy: f32| {
                let (dx, dy) = ((x - cx + 16.0).rem_euclid(32.0) - 16.0, (y - cy + 16.0).rem_euclid(32.0) - 16.0);
                (-(dx * dx + dy * dy) / 6.0).exp()
            };
            0.1 * (bump(8.0, 9.0) + bump(22.0, 12.0) + 0.7 * bump(14.0, 25.0))
        }).collect();
        // The probe: a disc of radius 8 in Fourier space, centred, transformed to real space.
        let (f, inv) = (fft::complex_plan(m, false), fft::complex_plan(m, true));
        let mut probe: Vec<Complex<f32>> = (0..m * m).map(|i| {
            let (ky, kx) = ((i / m) as f32, (i % m) as f32);
            let (ky, kx) = (if ky >= 16.0 { ky - 32.0 } else { ky }, if kx >= 16.0 { kx - 32.0 } else { kx });
            // The probe's aberration phase at the angle k x wavelength, k = pixels / 32.
            let chi = aberr.chi(kx as f64 / 32.0, ky as f64 / 32.0);
            if kx.hypot(ky) < 8.0 { Complex::from_polar(1.0, -chi as f32) } else { Complex::new(0.0, 0.0) }
        }).collect();
        fft2_complex(&mut probe, m, m, &*inv, &*inv);
        let mut data = vec![0f32; m * m * n];
        for i in 0..n {
            let (ry, rx) = (i / 32, i % 32);
            // Exit wave over the window, the probe centred on (ry, rx) of the periodic object.
            let mut ew: Vec<Complex<f32>> = (0..m * m).map(|j| {
                let (wy, wx) = (j / m, j % m);
                let (oy, ox) = ((ry + wy + 32 - 16) % 32, (rx + wx + 32 - 16) % 32);
                let pr = probe[((wy + 16) % m) * m + (wx + 16) % m];
                pr * Complex::from_polar(1.0, phase[oy * 32 + ox])
            }).collect();
            fft2_complex(&mut ew, m, m, &*f, &*f);
            for j in 0..m * m {
                // The pattern with its zero frequency in the middle, at pixel (16, 16).
                let (ky, kx) = (j / m, j % m);
                let p = ((ky + 16) % m) * m + (kx + 16) % m;
                data[p * n + i] = ew[j].norm_sqr();
            }
        }
        (Held::from_f32(scan, [m, m], data), phase, plain())
    }

    fn correlation(a: &[f32], b: &[f32]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().map(|v| *v as f64).sum::<f64>() / n, b.iter().map(|v| *v as f64).sum::<f64>() / n);
        let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (*x as f64 - ma, *y as f64 - mb);
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        ab / (aa * bb).sqrt()
    }

    #[test]
    fn ssb_recovers_a_weak_phase_object() {
        let (held, phase, optics) = simulated();
        let obj = ssb(&held, [16.5, 16.5], 8.0, None, &optics, &Stop::never()).unwrap();
        let got: Vec<f32> = obj.iter().map(|v| v.arg()).collect();
        let c = correlation(&got, &phase);
        assert!(c > 0.8, "correlation {c}");
        assert!((wavelength_nm(80e3) - 0.004_176).abs() < 2e-6, "{}", wavelength_nm(80e3));
    }

    #[test]
    fn a_defocused_probe_is_corrected_when_its_defocus_is_given() {
        // Defocus that turns the aperture's edge by 12 radians.
        let df = 12.0 / (std::f64::consts::PI * 64.0 / 1024.0);
        let (held, phase, mut optics) = simulated_with(&Optics { defocus: df, ..plain() });
        let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
        let corr = |o: &Optics| correlation(&run(&prep, o, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
        let plain = corr(&optics);
        optics.defocus = df;
        let fixed = corr(&optics);
        optics.defocus = -df;
        let wrong = corr(&optics);
        assert!(fixed > 0.95 && fixed > plain + 0.05 && fixed > wrong + 0.05, "corrected {fixed}, not {plain}, wrong sign {wrong}");
    }

    #[test]
    fn the_guess_finds_the_defocus_and_astigmatism() {
        // Probes defocused and astigmatic; the guess starts from neither.
        let dof = 1.0 / (0.25f64 * 0.25);
        for truth in [Optics { defocus: 3.0 * dof, astig: (2.0 * dof, 45.0), ..plain() }, Optics { defocus: -2.0 * dof, astig: (1.0 * dof, -30.0), ..plain() }] {
            let (held, phase, optics) = simulated_with(&truth);
            let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
            let found = guess(&prep, &optics, &Stop::never(), &|_| {}).unwrap();
            let corr = correlation(&run(&prep, &found, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
            assert!(corr > 0.9, "found {found:?} for {truth:?}, correlation {corr}");
            assert!((found.defocus - truth.defocus).abs() < 0.5 * dof, "{found:?} for {truth:?}");
        }
    }

    #[test]
    fn refining_brings_a_near_defocus_and_astigmatism_to_the_truth_and_keeps_the_rest() {
        let dof = 1.0 / (0.25f64 * 0.25);
        let truth = Optics { defocus: 3.0 * dof, astig: (1.5 * dof, 45.0), ..plain() };
        let (held, phase, optics) = simulated_with(&truth);
        let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
        let corr = |o: &Optics| correlation(&run(&prep, o, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
        // Started as a parallax fit might leave it: the defocus a depth of field out, the
        // astigmatism half its size and turned.
        let start = Optics { defocus: 4.0 * dof, astig: (0.75 * dof, 20.0), ..optics };
        let found = refine(&prep, &start, &Stop::never(), &|_| {}).unwrap();
        let (df, a1) = ((found.defocus - truth.defocus).abs(), (found.astig.0 - truth.astig.0).abs());
        let off = (found.astig.1 - truth.astig.1).rem_euclid(180.0);
        assert!(df < 0.3 * dof && a1 < 0.3 * dof && off.min(180.0 - off) < 10.0, "found {found:?} for {truth:?}");
        let (got, before) = (corr(&found), corr(&start));
        assert!(got > 0.95 && got > before + 0.05, "correlation {got}, from {before}");
        // Nothing else changed.
        assert_eq!(Optics { defocus: start.defocus, astig: start.astig, ..found }, start);
        // Started from the truth, it stays there.
        let found = refine(&prep, &truth, &Stop::never(), &|_| {}).unwrap();
        assert!((found.defocus - truth.defocus).abs() < 0.2 * dof && (found.astig.0 - truth.astig.0).abs() < 0.2 * dof, "found {found:?} for {truth:?}");
        // Three-fold astigmatism and spherical aberration given are kept as given.
        let start = Optics { trefoil: (2.0, 10.0), cs: 30.0, ..start };
        let found = refine(&prep, &start, &Stop::never(), &|_| {}).unwrap();
        assert_eq!((found.trefoil, found.cs, found.turn), (start.trefoil, start.cs, start.turn));
    }

    #[test]
    fn the_guess_finds_three_fold_astigmatism_and_spherical_aberration() {
        // Each turning the aperture's edge by about 5 radians, beside some defocus.
        let edge: f64 = 8.0 / 32.0;
        let dof = 1.0 / (edge * edge);
        let a2 = 5.0 * 3.0 / (std::f64::consts::TAU * edge.powi(3));
        let c3 = 5.0 * 4.0 / (std::f64::consts::TAU * edge.powi(4));
        // (Defocus of the other sign would partly balance the spherical aberration.)
        for truth in [Optics { defocus: 1.0 * dof, trefoil: (a2, 20.0), ..plain() }, Optics { defocus: 1.0 * dof, cs: c3, ..plain() }] {
            let (held, phase, optics) = simulated_with(&truth);
            let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
            let corr = |o: &Optics| correlation(&run(&prep, o, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
            let found = guess(&prep, &optics, &Stop::never(), &|_| {}).unwrap();
            let (got, plain_c) = (corr(&found), corr(&optics));
            assert!(got > 0.95 && got > plain_c + 0.05, "found {found:?} for {truth:?}: correlation {got}, uncorrected {plain_c}");
            assert!((found.trefoil.0 - truth.trefoil.0).abs() < 0.15 * a2 && (found.cs - truth.cs).abs() < 0.15 * c3, "found {found:?} for {truth:?}");
            if truth.trefoil.0 > 0.0 {
                // Its angle repeats every 120 degrees.
                let off = (found.trefoil.1 - truth.trefoil.1).rem_euclid(120.0);
                assert!(off.min(120.0 - off) < 5.0, "found {found:?} for {truth:?}");
            }
        }
    }

    #[test]
    fn astigmatism_three_fold_and_spherical_aberration_are_corrected() {
        // Each strong enough to turn the aperture's edge by about 8 radians.
        let edge: f64 = 8.0 / 32.0;
        let cases = [
            Optics { astig: (8.0 / (std::f64::consts::PI * edge * edge), 30.0), ..plain() },
            Optics { trefoil: (8.0 * 3.0 / (std::f64::consts::TAU * edge.powi(3)), 20.0), ..plain() },
            Optics { cs: 8.0 * 4.0 / (std::f64::consts::TAU * edge.powi(4)), ..plain() },
        ];
        for aberr in cases {
            let (held, phase, optics) = simulated_with(&aberr);
            let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
            let corr = |o: &Optics| correlation(&run(&prep, o, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
            let plain_c = corr(&optics);
            let fixed = corr(&Optics { astig: aberr.astig, trefoil: aberr.trefoil, cs: aberr.cs, ..optics });
            assert!(fixed > 0.95 && fixed > plain_c + 0.05, "{aberr:?}: corrected {fixed}, not {plain_c}");
        }
    }

    #[test]
    fn with_the_detector_turned_the_centre_of_mass_finds_the_turn_for_ssb() {
        let (held, phase, mut optics) = simulated();
        // The same data seen by a detector turned a quarter turn: pattern pixel (x, y) shows what
        // (y, 31 - x) did.
        let (m, n) = (32, 1024);
        let mut data = vec![0f32; m * m * n];
        for y in 0..m {
            for x in 0..m {
                let mut run = vec![0f32; n];
                held.add_run(x * m + (m - 1 - y), &mut run);
                data[(y * m + x) * n..(y * m + x + 1) * n].copy_from_slice(&run);
            }
        }
        let turned = Held::from_f32([32, 32], [m, m], data);
        let disc = super::super::Detector::ring([m, m], 16.5, 16.5, 0.0, 8.0);
        let c = super::super::com::com(&turned, &disc);
        optics.turn = super::super::com::best_turn(&c.x, &c.y, [32, 32]);
        let obj = ssb(&turned, [16.5, 16.5], 8.0, None, &optics, &Stop::never()).unwrap();
        let got: Vec<f32> = obj.iter().map(|v| v.arg()).collect();
        // A turn found by least curl may be off by a half turn, which only changes the sign.
        let cor = correlation(&got, &phase);
        assert!(cor.abs() > 0.8, "correlation {cor} with turn {:?}", optics.turn);
    }
}
