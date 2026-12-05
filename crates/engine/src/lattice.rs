//! Fitting crystal lattices to the spots of an FFT. No window code.
//!
//! Start from one or two spots and a lattice type. The fit predicts where the other reflections
//! should be, finds each one's true position in the FFT, drops those that don't stand above their
//! local background, and fits the two reciprocal basis vectors to the rest by least squares. It
//! works outward from the lowest orders, so a small error in the starting spots can't lock on to
//! the wrong spot further out.
//!
//! Several lattices can be fitted together, as in a twisted bilayer. Each FFT pixel belongs to the
//! lattice whose predicted spot is nearest. A spot that two lattices both predict, too close to
//! tell apart, is labelled as shared and is used by neither fit.
//!
//! Frequencies are in cycles per calibrated unit (nm⁻¹ for a calibrated image), with x along the
//! image's columns and y down its rows. A real image's FFT is mirror-symmetric, so each reflection
//! is listed once, as the one of (h k) and (-h -k) with h > 0, or h = 0 and k > 0.
//!
//! For a hexagonal lattice the labels are the usual ones: the reciprocal basis vectors are 60
//! degrees apart and the real-space ones 120 degrees apart, so d(1 0) = a * sqrt(3) / 2 and
//! d(1 1) = a / 2.
//!
//! The stated uncertainties come from how well the spots agree with the fitted lattice. They don't
//! include the error of the image's calibration, or distortion that varies across the image.

use rayon::prelude::*;

use crate::fft;
use crate::task::Stop;
use crate::filters::fft_view::{Grid, Padding, Window};
use crate::measure::Scale;

/// A pair of reciprocal basis vectors.
type Basis = [[f64; 2]; 2];

/// A spot must reach this many times the local background's power, at least.
pub const MIN_SPOT_RATIO: f64 = 10.0;
/// Chance allowed per reflection of noise passing for a spot inside the search area.
const FALSE_SPOT_CHANCE: f64 = 1e-3;
/// Weights stop growing here, so that a few very strong spots can't decide the whole fit.
const MAX_WEIGHT: f64 = 400.0;
/// Fewest accepted reflections that can be called a fit.
const MIN_SPOTS: usize = 3;
/// Peak positions between FFT pixels aren't trusted to better than this many pixels.
const POSITION_FLOOR_PX: f64 = 0.02;
/// Spots of two lattices closer than this many spot half-widths pull on each other's measured
/// positions, so they count as shared.
const RESOLVE: f64 = 1.6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LatticeKind {
    /// Hexagonal or triangular.
    #[default]
    Hexagonal,
    Rectangular,
    /// Any two basis vectors.
    Oblique,
}

impl LatticeKind {
    /// The lattice looks the same after turning by this many degrees.
    pub fn symmetry_deg(self) -> f64 {
        match self {
            LatticeKind::Hexagonal => 60.0,
            _ => 180.0,
        }
    }
}

/// The FFT power of an image, centred, ready for fitting.
pub struct FftMap {
    nx: usize,
    ny: usize,
    power: Vec<f32>,
    /// Frequency from one FFT pixel to the next, in each direction.
    df: [f64; 2],
    /// Half-width of a spot, in FFT pixels, in each direction.
    lobe: [f64; 2],
    /// The same half-width in bins of the unpadded transform.
    lobe_bins: f64,
    /// Radius of the central peak, in spot half-widths.
    centre: f64,
    /// Strongest side lobe to expect, as a fraction of its spot's power.
    side_lobe: f32,
    unit: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FftOptions {
    pub window: Window,
    pub padding: Padding,
}

impl Default for FftOptions {
    fn default() -> Self {
        FftOptions { window: Window::Hann, padding: Padding::Double }
    }
}

struct Found {
    px: [f64; 2],
    ratio: f64,
}

/// A spot found in the FFT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peak {
    pub freq: [f64; 2],
    /// Spacing: 1 / frequency.
    pub d: f64,
    /// Power compared with the local background.
    pub ratio: f64,
    /// Direction on screen, anticlockwise from horizontal, 0 to 180 degrees.
    pub angle_deg: f64,
}

/// Where the fit starts.
#[derive(Clone, Debug, PartialEq)]
pub struct Seed {
    pub kind: LatticeKind,
    /// One spot (hexagonal only) or two, as frequencies.
    pub spots: Vec<[f64; 2]>,
    /// What the two spots are, if known, such as (2 -1) and (1 1). Without this they are taken
    /// as the lowest orders that fit.
    pub indices: Option<[(i32, i32); 2]>,
}

impl Seed {
    pub fn new(kind: LatticeKind, spots: Vec<[f64; 2]>) -> Self {
        Seed { kind, spots, indices: None }
    }

    /// Two spots whose reflections are known.
    pub fn indexed(kind: LatticeKind, a: ([f64; 2], (i32, i32)), b: ([f64; 2], (i32, i32))) -> Self {
        Seed { kind, spots: vec![a.0, b.0], indices: Some([a.1, b.1]) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitOptions {
    /// Hold a hexagonal lattice to perfect symmetry, or a rectangular one to a right angle.
    pub constrain: bool,
    /// Highest order tried, as the largest index.
    pub max_order: i32,
    /// How far a starting spot may be from the real one, as a fraction of the shortest basis
    /// vector.
    pub seed_tolerance: f64,
    /// A spot must reach this many times the local background's power.
    pub min_ratio: f64,
    /// Ignore reflections above this frequency.
    pub max_freq: Option<f64>,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions { constrain: false, max_order: 6, seed_tolerance: 0.06, min_ratio: MIN_SPOT_RATIO, max_freq: None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpotStatus {
    /// Found, and used in the fit.
    Used,
    /// Nothing there stands above the local background.
    NotFound,
    /// Found, but too far from where the lattice puts it.
    Outlier,
    /// Another lattice predicts a spot at the same place, so it is used by neither.
    Shared,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Reflection {
    pub h: i32,
    pub k: i32,
    /// Where the fitted lattice puts it.
    pub predicted: [f64; 2],
    /// Where it was found.
    pub measured: Option<[f64; 2]>,
    /// Spacing from the fitted lattice.
    pub d: f64,
    /// Power compared with the local background. 0 if nothing was found.
    pub strength: f64,
    /// Distance from measured to predicted, in frequency.
    pub residual: Option<f64>,
    /// The same in FFT pixels.
    pub residual_px: Option<f64>,
    pub status: SpotStatus,
    /// The other lattices, by index, that predict this spot.
    pub shared_with: Vec<usize>,
}

/// A real-space unit cell with uncertainties (one standard error).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub a: f64,
    pub b: f64,
    pub gamma_deg: f64,
    pub a_err: f64,
    pub b_err: f64,
    pub gamma_err: f64,
}

/// How far a free fit is from a perfect hexagon: the signature of scan distortion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HexDeparture {
    /// How much longer the lattice is in its longest direction than its shortest, in percent, in
    /// reciprocal space. Always positive, so compare it with `anisotropy_err`.
    pub anisotropy_percent: f64,
    pub anisotropy_err: f64,
    /// On-screen direction of the longest reciprocal axis (0 to 180 degrees). The real-space
    /// lattice is most compressed along this direction.
    pub axis_deg: f64,
    /// |g2| / |g1| of the free fit.
    pub length_ratio: f64,
    /// Angle between g1 and g2 of the free fit. 60 for a perfect hexagon.
    pub angle_deg: f64,
    /// RMS distance of the spots from a perfect hexagon, in FFT pixels.
    pub rms_px_if_perfect: f64,
    /// Side of the perfect hexagonal cell with the same area as the fitted one. A distortion that
    /// lengthens one direction and shortens another largely cancels here, so this is the value
    /// to compare with a known lattice parameter.
    pub equal_area_a: f64,
    pub equal_area_a_err: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Plenty of spots, in close agreement with the lattice.
    Good,
    /// Usable, with the reservations listed.
    Fair,
    /// Don't rely on it, for the reasons listed.
    Poor,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Quality {
    pub verdict: Verdict,
    /// Plain statements of what limits the fit.
    pub notes: Vec<String>,
    /// Reflections used.
    pub used: usize,
    /// Reflections predicted inside the FFT.
    pub predicted: usize,
    /// Reflections predicted at orders up to the highest one found.
    pub predicted_to_highest: usize,
    /// RMS distance of used spots from the lattice, in frequency.
    pub rms: f64,
    pub rms_px: f64,
    /// The same as a fraction of a spot's half-width.
    pub rms_of_spot: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LatticeFit {
    pub kind: LatticeKind,
    /// True if held to perfect symmetry.
    pub constrained: bool,
    pub g1: [f64; 2],
    pub g2: [f64; 2],
    /// Real-space basis vectors.
    pub a1: [f64; 2],
    pub a2: [f64; 2],
    pub cell: Cell,
    pub unit: String,
    /// On-screen direction of the lattice, in degrees, within its symmetry.
    pub orientation_deg: f64,
    pub orientation_err: f64,
    /// Hexagonal lattices only.
    pub departure: Option<HexDeparture>,
    pub reflections: Vec<Reflection>,
    pub quality: Quality,
    /// The basis without any symmetry held, and its covariance as (g1x, g1y, g2x, g2y). The twist
    /// between lattices is worked out from these.
    pub free_basis: [[f64; 2]; 2],
    pub free_cov: [[f64; 4]; 4],
}

/// A fit that could not be made, and what was found on the way.
#[derive(Clone, Debug, PartialEq)]
pub struct FitFailure {
    pub reason: String,
    pub accepted: usize,
    pub needed: usize,
    pub reflections: Vec<Reflection>,
}

impl std::fmt::Display for FitFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.reason)
    }
}

/// The twist between two lattices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Twist {
    /// Size of the twist: from 0 to half of `period_deg`.
    pub angle_deg: f64,
    /// From the first lattice to the second, anticlockwise on screen.
    pub signed_deg: f64,
    pub err_deg: f64,
    /// The angle is only known modulo this, from the lattices' symmetry.
    pub period_deg: f64,
    /// The worse of the two lattices' verdicts: a twist is no better than its fits.
    pub verdict: Verdict,
}

/// Several lattices fitted together.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiFit {
    pub fits: Vec<Result<LatticeFit, FitFailure>>,
    /// (first lattice, second lattice, twist) for each pair that fitted.
    pub twists: Vec<(usize, usize, Twist)>,
}

// ---------------------------------------------------------------- geometry

/// Order of a reflection: the shells the fit works outward through.
pub fn order_of(kind: LatticeKind, h: i32, k: i32) -> i32 {
    match kind {
        LatticeKind::Hexagonal => h.abs().max(k.abs()).max((h + k).abs()),
        _ => h.abs().max(k.abs()),
    }
}

// ---------------------------------------------------------------- least squares

#[derive(Clone, Copy)]
enum Model {
    Free,
    /// Second vector 60 degrees from the first, on this side.
    Hex(f64),
    /// Second vector 90 degrees from the first, on this side.
    Rect(f64),
}

/// One measured spot for the fit.
#[derive(Clone, Copy)]
struct Obs {
    h: i32,
    k: i32,
    q: [f64; 2],
    w: f64,
}

struct Solved {
    g: Basis,
    /// Covariance of (g1x, g1y, g2x, g2y).
    cov: [[f64; 4]; 4],
    rms: f64,
}

// ---------------------------------------------------------------- starting basis

// ---------------------------------------------------------------- the fit

struct Measured {
    h: i32,
    k: i32,
    found: Option<Found>,
    shared_with: Vec<usize>,
}

/// The twist between two fitted lattices, modulo the symmetry they share. For two lattices of the
/// same type it comes from their free fits, in a form that a scan distortion common to both
/// doesn't change.
/// Every spot of the lattice with basis `g` up to `order` (in the shells [`order_of`] counts),
/// below `max` in each direction, as (h, k, frequency): one of each mirror pair, lowest first.
pub fn lattice_spots(kind: LatticeKind, g: [[f64; 2]; 2], order: i32, max: [f64; 2]) -> Vec<(i32, i32, [f64; 2])> {
    let mut out = Vec::new();
    for hh in 0..=order {
        for k in -order..=order {
            if (hh == 0 && k <= 0) || order_of(kind, hh, k) > order {
                continue;
            }
            let q = point(&g, hh, k);
            if q[0].abs() < max[0] && q[1].abs() < max[1] {
                out.push((hh, k, q));
            }
        }
    }
    out.sort_by_key(|(hh, k, _)| order_of(kind, *hh, *k));
    out
}

/// The moiré of two lattices: the differences of their matching spots. Each of `a`'s basis
/// vectors is paired with the spot of `b` nearest to it (any of `b`'s low-order spots, either
/// sign), so the result doesn't depend on how `b`'s basis happens to be labelled.
pub fn moire(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let mut cands = Vec::new();
    for hh in -2..=2 {
        for k in -2..=2 {
            if (hh, k) != (0, 0) {
                cands.push(point(&b, hh, k));
            }
        }
    }
    let near = |v: [f64; 2]| *cands.iter().min_by(|p, q| (p[0] - v[0]).hypot(p[1] - v[1]).total_cmp(&(q[0] - v[0]).hypot(q[1] - v[1]))).unwrap();
    let (m0, m1) = (near(a[0]), near(a[1]));
    [[a[0][0] - m0[0], a[0][1] - m0[1]], [a[1][0] - m1[0], a[1][1] - m1[1]]]
}

/// Strongest spots tried as starting points when looking for lattices by themselves.
const SEARCH_SPOTS: usize = 8;

/// The kind of lattice two spots suggest: hexagonal if they are as long as each other and 60 or
/// 120 degrees apart, rectangular if at a right angle, otherwise oblique.
pub fn kind_of_pair(a: [f64; 2], b: [f64; 2]) -> LatticeKind {
    let (ang, ratio) = (between(a, b), len(a) / len(b));
    if (0.97..=1.03).contains(&ratio) && ((ang - 60.0).abs() < 4.0 || (ang - 120.0).abs() < 4.0) {
        LatticeKind::Hexagonal
    } else if (ang - 90.0).abs() < 4.0 {
        LatticeKind::Rectangular
    } else {
        LatticeKind::Oblique
    }
}

/// Spacing (1 / frequency) and on-screen direction in degrees (0 to 180) of a reciprocal vector.
pub fn spacing_and_angle(g: [f64; 2]) -> (f64, f64) {
    (1.0 / len(g), screen_angle(g).rem_euclid(180.0))
}

pub fn twist(a: &LatticeFit, b: &LatticeFit) -> Twist {
    let period_deg = a.kind.symmetry_deg().min(b.kind.symmetry_deg());
    let verdict = match (a.quality.verdict, b.quality.verdict) {
        (Verdict::Poor, _) | (_, Verdict::Poor) => Verdict::Poor,
        (Verdict::Fair, _) | (_, Verdict::Fair) => Verdict::Fair,
        _ => Verdict::Good,
    };
    if a.kind == b.kind {
        if let Some(turn) = smallest_rotation(a.kind, &a.free_basis, &b.free_basis) {
            let on_a = propagate(&a.free_basis, &a.free_cov, |x| smallest_rotation(a.kind, x, &b.free_basis).unwrap_or(turn));
            let on_b = propagate(&b.free_basis, &b.free_cov, |x| smallest_rotation(a.kind, &a.free_basis, x).unwrap_or(turn));
            // y runs down the image, so a turn in (x, y) is the opposite way round on screen.
            let signed_deg = -turn + 0.0;
            return Twist { angle_deg: turn.abs(), signed_deg, err_deg: on_a.hypot(on_b), period_deg, verdict };
        }
    }
    let mut d = (b.orientation_deg - a.orientation_deg).rem_euclid(period_deg);
    if d > period_deg / 2.0 {
        d -= period_deg;
    }
    Twist { angle_deg: d.abs(), signed_deg: d, err_deg: a.orientation_err.hypot(b.orientation_err), period_deg, verdict }
}

mod fft_map;
mod solve;
mod fit;
mod search;
pub use {fit::*, search::*};
use {fft_map::*, solve::*};

#[cfg(test)]
#[path = "lattice_tests.rs"]
mod tests;
