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

/// The standard method's shifts must be within this fraction of the fitted shift at the disc's
/// edge for the fit to be used: on a scan too coarse for the lattice the cross-correlations lock
/// onto the wrong lattice site, and the shifts can fit a wrong matrix about as well as they are
/// large (abTEM simulations at 1.2 A steps: 1.1 and 1.5 times; thin WS2 0.1 to 0.5).
pub const CLOSE: f64 = 0.75;

/// The shift (scan pixels) shift matrix `m` gives at the edge of a disc of `radius` pattern
/// pixels, on average over the edge.
pub fn edge_shift(m: [[f64; 2]; 2], radius: f64) -> f64 {
    (0.5 * (m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[1][0] * m[1][0] + m[1][1] * m[1][1])).sqrt() * radius
}

/// Whether shifts `spread` pixels from a fit `m` (on a disc of `radius`) are close enough to it,
/// so that a fit failing is for its shifts being too small.
pub fn close(spread: f64, m: [[f64; 2]; 2], radius: f64) -> bool {
    spread <= SCATTERED && spread <= CLOSE * edge_shift(m, radius)
}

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
    /// The disc's groups of pixels and their images.
    stack: Stack,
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
        self.stack.bytes()
    }

    /// How many groups of pixels were used.
    pub fn groups(&self) -> usize {
        self.stack.at.len()
    }

    /// The image on a grid `upsample` times finer than the scan (rows x columns, row by row).
    pub fn render(&self, upsample: usize) -> Vec<f32> {
        self.render_by(self.m, upsample)
    }

    /// The image with shift matrix `m` in place of the fitted one.
    pub fn render_by(&self, m: [[f64; 2]; 2], upsample: usize) -> Vec<f32> {
        self.stack.upsampled(m, upsample).image
    }

    /// The plain bright field: every group's image as it is, added.
    pub fn plain(&self) -> Vec<f32> {
        self.stack.upsampled([[0.0; 2]; 2], 1).image
    }

    /// How far the standard method's shifts are from the fit (pixels, the larger of its two finest
    /// levels), and whether they fit: within [`SCATTERED`] and [`CLOSE`] of the fitted shift at
    /// the disc's edge, and that shift [`SURE`] times its uncertainty. The sharpest method has no
    /// shifts to fit: never.
    pub fn fits(&self) -> (f64, bool) {
        if self.method != Method::Standard || self.rounds.is_empty() {
            return (f64::INFINITY, false);
        }
        let n = self.rounds.len();
        let spread = self.rounds[n.saturating_sub(2)..].iter().map(|r| r.score).fold(0.0, f64::max);
        let subsets = self.rounds[n - 1].groups.max(1) as f64;
        let edge = edge_shift(self.m, self.radius);
        // The shifts are found to a fraction of a pixel however well they fit.
        (spread, close(spread, self.m, self.radius) && edge >= SURE * spread.max(0.5) / subsets.sqrt())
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

/// The sign of the bright field's transfer: its spatial frequency q carries the specimen's phase
/// times `CTF_SIGN` sin chi(wavelength q), chi the probe's aberration phase ([`Optics::chi`]; Ma,
/// Li, Muller and Zeltmann 2025, "Information in 4D-STEM": -A(q) sin chi for tilt-corrected
/// bright field, in their sign of chi). Fixed on abTEM simulations (MoS2 and carbon, 0.8 A steps,
/// 5 and 10 nm either side of focus) with SSB's sign of the defocus, so that atoms come out bright
/// when the turn is the true one; with the turn half a turn on and the defocus's sign changed
/// (which give the same shifts) they come out dark, as SSB's phase and the iCoM turn over too.
const CTF_SIGN: f64 = 1.0;

/// Groups of the bright disc's pixels and each one's image over the scan: what the images moved
/// back and added are made from.
pub struct Stack {
    pub scan: [usize; 2],
    /// Each group's image over the scan, as its value over its mean, less 1; one after another.
    images: Vec<f32>,
    /// Each group's square on the pattern, and its place from the disc's centre (x, y), in the
    /// held pixels.
    keys: Vec<(i64, i64)>,
    at: Vec<[f64; 2]>,
    /// Each group's weight: its mean counts (0 for a group with none).
    weight: Vec<f64>,
    /// The mean counts, all groups together.
    level: f64,
    /// The side of a group, in the held pixels.
    pub group: usize,
    /// Each group's mean of the two weights its pixels' counts are taken with for a centre of
    /// mass (x and y), when one was asked for.
    moments: Vec<[f64; 2]>,
    /// The mean counts of an area's pixels that were left out as outside the bright disc, and of
    /// all its pixels.
    pub outside: (f64, f64),
}

/// What [`Stack::upsampled`] makes, on a grid `size` (rows, columns).
pub struct Upsampled {
    pub size: [usize; 2],
    /// The counts of the pixels' images moved back and added: the bright field over the pixels.
    pub image: Vec<f32>,
    /// The centre of mass (x, y), in the units of the weights it was asked with; NaN where no
    /// counts fell. Only when it was asked for.
    pub com: Option<[Vec<f32>; 2]>,
}

/// The weights a pixel's counts are taken with for the centre of mass (x and y), by its place in
/// the held pattern.
pub type Moments<'a> = (&'a dyn Fn(usize) -> f64, &'a dyn Fn(usize) -> f64);

/// Which pixels of the disc a stack is made of.
struct Pick<'a> {
    /// Pixels whose centres are nearer the disc's centre than this.
    inside: f64,
    /// Only these, if given (held pattern pixels).
    area: Option<&'a [bool]>,
    /// A group at the disc's edge with under half its pixels is left out.
    whole: bool,
    moments: Option<Moments<'a>>,
}

type C = Complex<f32>;

/// The groups put together into bigger squares of `l` x `l` groups.
struct Level {
    /// The bigger groups' images, or None when `l` is 1 (the groups' own).
    images: Option<Vec<f32>>,
    at: Vec<[f64; 2]>,
    weight: Vec<f64>,
}

mod stack;
mod shifts;
mod render;
pub use {stack::*, shifts::*, render::*};

#[cfg(test)]
#[path = "parallax_tests.rs"]
pub(crate) mod tests;
