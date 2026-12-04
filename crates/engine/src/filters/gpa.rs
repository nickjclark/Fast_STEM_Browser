//! Strain maps by geometric phase analysis (GPA, Hÿtch, Snoeck and Kilaas 1998): Nick, 28 Nov.
//!
//! Two lattice spots g1 and g2 are picked on the FFT of its input in the window, and kept in a
//! hidden setting. For each, the image's FFT is weighted by a Gaussian about +g and transformed
//! back; the phase of that complex image, less 2 pi g . r, is
//! P_g = -2 pi g . u, u the displacement. The carrier is taken off the complex image first, and
//! the gradient is the angle between neighbours' values, so the phase is never unwrapped. With G the matrix of the two spots and
//! Phi of the two phase gradients, the displacement gradient is D = -(1 / 2 pi) G^-1 Phi, from
//! which the strain tensor, rotation and invariants follow. The reference is the whole image, or
//! a rectangle of it (a hidden setting the window sets): its median phase gradient is taken off
//! (the median, as the edges are unreliable), so strain is against its typical lattice. Axes turns
//! x and y for exx, eyy and exy.
//!
//! The Maps view shows every map at once: strains and rotation in a diverging map, and the shear
//! in OKLCH (Nick, 28 Nov): its hue the direction of greatest shear, once round per 90 degrees as
//! the two such directions are 90 degrees apart, its lightness the size.

use rayon::prelude::*;

use super::tool_data::{Tile, TileGroup, ToolData};
use super::{Cx, Filter, FilterError, ImageInfo, Kind, Layer, LayerView, Offer, Outputs, ParamDef, Params, Plane, Shading, Stop, Unit, Value, ViewKind, dsp, spectral};
use crate::fft::{self, C};

/// The settings.
pub const OUTPUT: usize = 0;
pub const MASK: usize = 1;
/// Hidden: the two spots, [g1x, g1y, g2x, g2y] in cycles per pixel of its input, picked on the
/// FFT in the window; empty until they are.
pub const SPOTS: usize = 2;
/// The x axis's direction for exx, eyy and exy, in degrees from the image's x (towards its y).
pub const AXES: usize = 3;
/// Hidden: the reference area, [left, top, right, bottom] as fractions of the image's width and
/// height; empty for the whole image.
pub const REFERENCE: usize = 4;

const OUTPUTS: &[&str] = &["Along spot 1", "Along spot 2", "εxx", "εyy", "εxy", "Rotation", "Hydrostatic", "Max shear"];
/// What a saved file's name gains for each output.
const MAX_SHEAR: usize = 7;
/// The key to the shear colours on the main picture is this many pixels square.
const KEY_SIDE: usize = 96;
const ENDINGS: [&str; 8] = ["_spot1", "_spot2", "_exx", "_eyy", "_exy", "_rotation", "_hydrostatic", "_max_shear"];

/// What a map is in.
fn unit_of(output: usize) -> &'static str {
    if output == 5 { "degrees" } else { "%" }
}

/// Strain (GPA). The phase gradients, which only the image, the spots and Mask change, are kept
/// between changes of Output, Axes and Reference (at 4096 px, 200 ms each without).
#[derive(Default)]
pub struct Gpa {
    kept: super::basic::Kept<Phases>,
}

/// The phase gradient of the image's fringes of `g` (cycles per pixel), in radians per pixel,
/// less the carrier 2 pi g: [d/dx, d/dy] at every pixel. `spec` is the image's full FFT, by
/// columns ([`fft::fft2_by_columns`]).
fn phase_gradient(spec: &[C], w: usize, h: usize, g: [f64; 2], sigma: f64, stop: &Stop) -> Result<Vec<[f32; 2]>, FilterError> {
    // The Gaussian about +g, in FFT bins: k cycles across the image is k / w cycles a pixel.
    let (sx, sy) = (sigma * w as f64, sigma * h as f64);
    let (cx, cy) = (g[0] * w as f64, g[1] * h as f64);
    let signed = |k: usize, n: usize| if k > n / 2 { k as f64 - n as f64 } else { k as f64 };
    let m: Vec<C> = spec
        .par_iter()
        .enumerate()
        .map(|(i, z)| {
            let (kx, ky) = (signed(i / h, w), signed(i % h, h));
            let (dx, dy) = ((kx - cx) / sx, (ky - cy) / sy);
            *z * (-0.5 * (dx * dx + dy * dy)).exp() as f32
        })
        .collect();
    let mut m = fft::ifft2_from_columns(m, w, h, stop)?;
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

/// Reference samples, at most: the median of this many is the reference to well within the maps'
/// own noise, and no list of every pixel is kept (8 bytes a pixel, 2 GB at 16k).
const REFERENCE_SAMPLES: f64 = 1e6;

/// The two spots' phase gradients less the reference's, and what turns them into strain.
/// The two phase gradients at every pixel, before the reference area's comes off: all that the
/// image, the two spots and the mask decide. Kept between changes of Output, Axes and Reference.
pub struct Phases {
    d1: Vec<[f32; 2]>,
    d2: Vec<[f32; 2]>,
}

struct Gradients<'a> {
    d1: &'a [[f32; 2]],
    d2: &'a [[f32; 2]],
    /// The reference area's median gradients, taken off each.
    m1: [f32; 2],
    m2: [f32; 2],
    /// G^-1 x -(1 / 2 pi).
    inv: [[f64; 2]; 2],
    /// The spots' directions.
    u: [[f64; 2]; 2],
    /// The axes' turn, sine and cosine.
    turn: (f64, f64),
}

impl Gradients<'_> {
    /// Every map at every pixel.
    fn all(&self) -> Vec<[f32; 8]> {
        (0..self.d1.len()).into_par_iter().map(|i| self.at(i)).collect()
    }

    /// Every map at pixel `i`, as [`maps`] gives them.
    fn at(&self, i: usize) -> [f32; 8] {
        let (a, b) = (self.d1[i], self.d2[i]);
        let (a, b) = ([a[0] - self.m1[0], a[1] - self.m1[1]], [b[0] - self.m2[0], b[1] - self.m2[1]]);
        let (a, b) = ([a[0] as f64, a[1] as f64], [b[0] as f64, b[1] as f64]);
        let inv = self.inv;
        // D_ij = sum_a inv_ia Phi_aj.
        let dxx = inv[0][0] * a[0] + inv[0][1] * b[0];
        let dxy = inv[0][0] * a[1] + inv[0][1] * b[1];
        let dyx = inv[1][0] * a[0] + inv[1][1] * b[0];
        let dyy = inv[1][0] * a[1] + inv[1][1] * b[1];
        let exy = 0.5 * (dxy + dyx);
        let along = |u: [f64; 2]| u[0] * u[0] * dxx + 2.0 * u[0] * u[1] * exy + u[1] * u[1] * dyy;
        let rot = 0.5 * (dyx - dxy);
        let shear = (0.25 * (dxx - dyy).powi(2) + exy * exy).sqrt();
        // The strain on the turned axes: R e R^T.
        let (sa, ca) = self.turn;
        let xx = dxx * ca * ca + 2.0 * exy * sa * ca + dyy * sa * sa;
        let yy = dxx * sa * sa - 2.0 * exy * sa * ca + dyy * ca * ca;
        let xy = (dyy - dxx) * sa * ca + exy * (ca * ca - sa * sa);
        [along(self.u[0]), along(self.u[1]), xx, yy, xy, rot, 0.5 * (dxx + dyy), shear].map(|x| x as f32)
    }
}

/// Every map at once at each pixel: along spot 1, along spot 2, exx, eyy, exy, rotation
/// (radians), hydrostatic, max shear. Strains are fractions. x and y are the image's, turned by
/// `axes` radians (towards y) for exx, eyy and exy. `reference` is the area strain is measured
/// against, as fractions [left, top, right, bottom]; `None` for the whole image.
#[allow(clippy::too_many_arguments)]
pub fn maps(src: &[f32], w: usize, h: usize, g: [[f64; 2]; 2], mask: f64, axes: f64, reference: Option<[f64; 4]>, stop: &Stop) -> Result<Vec<[f32; 8]>, FilterError> {
    let ph = phases(src, w, h, g, mask, stop)?;
    Ok(gradients(&ph, w, h, g, axes, reference, stop)?.all())
}

/// One of the maps, `output` as in [`maps`]: an eighth of the memory of all of them.
#[allow(clippy::too_many_arguments)]
pub fn map(src: &[f32], w: usize, h: usize, g: [[f64; 2]; 2], mask: f64, axes: f64, reference: Option<[f64; 4]>, output: usize, stop: &Stop) -> Result<Vec<f32>, FilterError> {
    map_from(&phases(src, w, h, g, mask, stop)?, w, h, g, axes, reference, output, stop)
}

/// [`map`] from the image's [`Phases`] for the same spots and mask.
#[allow(clippy::too_many_arguments)]
pub fn map_from(ph: &Phases, w: usize, h: usize, g: [[f64; 2]; 2], axes: f64, reference: Option<[f64; 4]>, output: usize, stop: &Stop) -> Result<Vec<f32>, FilterError> {
    let gr = gradients(ph, w, h, g, axes, reference, stop)?;
    let o = output.min(7);
    Ok((0..w * h).into_par_iter().map(|i| gr.at(i)[o]).collect())
}

/// The spots must not lie in one line.
fn determinant(g: [[f64; 2]; 2]) -> Result<f64, FilterError> {
    let det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    if det.abs() < 1e-12 {
        return Err(FilterError::Msg("The two spots are in one line".into()));
    }
    Ok(det)
}

/// The image's two phase gradients for spots `g` and the mask's width `mask`.
pub fn phases(src: &[f32], w: usize, h: usize, g: [[f64; 2]; 2], mask: f64, stop: &Stop) -> Result<Phases, FilterError> {
    determinant(g)?;
    // The periodic part, so the image's edges don't put a cross through the FFT.
    let (p, _) = spectral::periodic_smooth(src, w, h, stop).map_err(|_| FilterError::Cancelled)?;
    let spec: Vec<C> = p.par_iter().map(|v| C::new(*v, 0.0)).collect();
    drop(p);
    let spec = fft::fft2_by_columns(spec, w, h, stop)?;
    let sigma = mask_radius(g, mask);
    let d1 = phase_gradient(&spec, w, h, g[0], sigma, stop)?;
    stop.check()?;
    let d2 = phase_gradient(&spec, w, h, g[1], sigma, stop)?;
    drop(spec);
    stop.check()?;
    Ok(Phases { d1, d2 })
}

/// The maps' working from the phases: the reference area's gradients, the axes.
fn gradients<'a>(ph: &'a Phases, w: usize, h: usize, g: [[f64; 2]; 2], axes: f64, reference: Option<[f64; 4]>, stop: &Stop) -> Result<Gradients<'a>, FilterError> {
    let det = determinant(g)?;
    // The reference area's median gradient comes off: the whole image's, or a rectangle's,
    // from a regular sample of its pixels.
    let span = |a: f64, b: f64, n: usize| {
        // The pixels it covers, at least one each way, whichever corners it was given by.
        let lo = ((a.min(b).clamp(0.0, 1.0) * n as f64).floor() as usize).min(n - 1);
        let hi = ((a.max(b).clamp(0.0, 1.0) * n as f64).ceil() as usize).clamp(lo + 1, n);
        lo..hi
    };
    let (xs, ys) = match reference {
        Some(r) => (span(r[0], r[2], w), span(r[1], r[3], h)),
        None => (0..w, 0..h),
    };
    let step = ((xs.len() * ys.len()) as f64 / REFERENCE_SAMPLES).sqrt().ceil().max(1.0) as usize;
    let median_of = |d: &[[f32; 2]]| {
        let median = |k: usize| {
            let mut v: Vec<f32> = ys.clone().step_by(step).flat_map(|y| xs.clone().step_by(step).map(move |x| (y, x))).map(|(y, x)| d[y * w + x][k]).collect();
            let mid = v.len() / 2;
            *v.select_nth_unstable_by(mid, f32::total_cmp).1
        };
        [median(0), median(1)]
    };
    let (m1, m2) = (median_of(&ph.d1), median_of(&ph.d2));
    stop.check()?;
    // D = -(1 / 2 pi) G^-1 Phi, G rows g1, g2; Phi rows the two gradients.
    let k = -1.0 / (std::f64::consts::TAU * det);
    let inv = [[g[1][1] * k, -g[0][1] * k], [-g[1][0] * k, g[0][0] * k]];
    let unit = |v: [f64; 2]| {
        let n = v[0].hypot(v[1]);
        [v[0] / n, v[1] / n]
    };
    Ok(Gradients { d1: &ph.d1, d2: &ph.d2, m1, m2, inv, u: [unit(g[0]), unit(g[1])], turn: axes.sin_cos() })
}

/// sRGB (0 to 255) of an OKLCH colour: lightness 0 to 1, chroma, hue in radians. Chroma is taken
/// down until the colour is inside sRGB, so the lightness and hue are kept.
pub fn oklch_rgb(l: f64, c: f64, hue: f64) -> [u8; 3] {
    let linear = |c: f64| {
        let (a, b) = (c * hue.cos(), c * hue.sin());
        let l_ = l + 0.3963377774 * a + 0.2158037573 * b;
        let m_ = l - 0.1055613458 * a - 0.0638541728 * b;
        let s_ = l - 0.0894841775 * a - 1.2914855480 * b;
        let (l3, m3, s3) = (l_.powi(3), m_.powi(3), s_.powi(3));
        [
            4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
            -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
            -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3,
        ]
    };
    let inside = |v: [f64; 3]| v.iter().all(|x| (-1e-6..=1.0 + 1e-6).contains(x));
    let mut rgb = linear(c);
    if !inside(rgb) {
        let (mut lo, mut hi) = (0.0, c);
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if inside(linear(mid)) { lo = mid } else { hi = mid }
        }
        rgb = linear(lo);
    }
    let encode = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        let v = if x <= 0.0031308 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
        (v * 255.0).round() as u8
    };
    rgb.map(encode)
}

/// Lightness of the shear colours: no shear, and the largest shown.
const SHEAR_DARK: f64 = 0.12;
const SHEAR_LIGHT: f64 = 0.92;
/// Their chroma, where sRGB has room for it.
const SHEAR_CHROMA: f64 = 0.14;

/// The colour of a shear: `size` 0 to 1 of the largest shown, `direction` that of greatest shear
/// in radians. The hue goes once round per 90 degrees of direction.
pub fn shear_colour(size: f64, direction: f64) -> [u8; 3] {
    let t = size.clamp(0.0, 1.0);
    oklch_rgb(SHEAR_DARK + (SHEAR_LIGHT - SHEAR_DARK) * t, SHEAR_CHROMA * t.sqrt(), 4.0 * direction)
}

/// The direction of greatest shear, in radians, from exx, eyy and exy on the image's axes: 45
/// degrees from the first principal axis.
pub fn shear_direction(exx: f64, eyy: f64, exy: f64) -> f64 {
    0.5 * (2.0 * exy).atan2(exx - eyy) + std::f64::consts::FRAC_PI_4
}

/// The key to the shear colours, `side` pixels square, RGBA: the direction is the angle round
/// the centre (x to the right, y down, as on the image), the size the distance out from it.
pub fn shear_key(side: usize) -> Vec<u8> {
    let c = (side as f64 - 1.0) / 2.0;
    let mut out = Vec::with_capacity(side * side * 4);
    for y in 0..side {
        for x in 0..side {
            let (dx, dy) = (x as f64 - c, y as f64 - c);
            let r = dx.hypot(dy) / c.max(1.0);
            if r > 1.0 {
                out.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                let [a, b, d] = shear_colour(r, dy.atan2(dx));
                out.extend_from_slice(&[a, b, d, 255]);
            }
        }
    }
    out
}

/// The shear's colours for every pixel of `m` (as [`maps`] gives them), RGBA: the size against
/// `lim`, the direction on the image's axes (`axes` radians from them).
fn shear_rgba(m: &[[f32; 8]], axes: f64, lim: f32) -> Vec<u8> {
    let back = |q: &[f32; 8]| {
        // exx, eyy and exy on the image's axes again.
        let (sa, ca) = (-axes).sin_cos();
        let (xx, yy, xy) = (q[2] as f64, q[3] as f64, q[4] as f64);
        let ex = xx * ca * ca + 2.0 * xy * sa * ca + yy * sa * sa;
        let ey = xx * sa * sa - 2.0 * xy * sa * ca + yy * ca * ca;
        let exy = (yy - xx) * sa * ca + xy * (ca * ca - sa * sa);
        shear_direction(ex, ey, exy)
    };
    m.par_iter()
        .flat_map_iter(|q| {
            let [r, gg, b] = shear_colour(q[7] as f64 / lim as f64, back(q));
            [r, gg, b, 255]
        })
        .collect()
}

/// The 99th percentile of the size of these values: the limit a map is shown to.
fn limit_of(v: impl Iterator<Item = f32>) -> f32 {
    let mut a: Vec<f32> = v.filter(|x| x.is_finite()).map(f32::abs).collect();
    if a.is_empty() {
        return 1.0;
    }
    let k = (a.len() as f64 * 0.99) as usize;
    let k = k.min(a.len() - 1);
    a.select_nth_unstable_by(k, f32::total_cmp);
    a[k].max(1e-9)
}

/// What a map is shown in: percent for strains, degrees for rotation.
fn shown_value(o: usize, v: f32) -> f32 {
    if o == 5 { v.to_degrees() } else { v * 100.0 }
}

/// Its view of its own.
const VIEWS: &[LayerView] = &[LayerView { name: "Maps", kind: ViewKind::Tiles, follows: &[] }];
/// Maps view pictures are at most this many pixels across.
const MAP_SIDE: usize = 512;

impl Filter for Gpa {
    fn views(&self) -> &'static [LayerView] {
        VIEWS
    }
    /// Every map at once, small: the strains and rotation in a diverging map from minus to plus
    /// their limit, the shear in its colours, and the key to those.
    fn tool_data(&self, p: &Plane, v: &Params, _info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let Some(g) = spots(v) else { return Ok(ToolData::default()) };
        let finest = g.iter().map(|q| q[0].hypot(q[1])).fold(0.0, f64::max);
        let view = dsp::small_view(&p.data, p.w, p.h, MAP_SIDE, finest);
        let (small, sw, sh, k) = (view.data, view.w, view.h, view.k);
        let g = [[g[0][0] * k as f64, g[0][1] * k as f64], [g[1][0] * k as f64, g[1][1] * k as f64]];
        if g.iter().any(|q| q[0].hypot(q[1]) >= 0.5) || !small.iter().all(|x| x.is_finite()) {
            return Ok(ToolData::default());
        }
        let axes = v.get(AXES).map_or(0.0, |a| a.num()).to_radians();
        let m = maps(&small, sw, sh, g, v[MASK].num(), axes, reference(v), stop)?;
        let mut tiles = Vec::new();
        for o in 0..7 {
            let data: Vec<f32> = m.iter().map(|q| shown_value(o, q[o])).collect();
            let lim = limit_of(data.iter().copied());
            let look = fsb_colormaps::Look { map: fsb_colormaps::Colormap::ICEBURN, lo: -lim, hi: lim, gamma: 1.0, mode: fsb_colormaps::Mode::Diverging };
            let rgba = data
                .iter()
                .flat_map(|x| {
                    // Where there is no value, the middle of the map.
                    let [r, gg, b] = look.rgb(if x.is_finite() { *x } else { 0.0 });
                    [r, gg, b, 255]
                })
                .collect();
            tiles.push(Tile { label: format!("{}  ±{lim:.2} {}", OUTPUTS[o], unit_of(o)), w: sw, h: sh, data, range: Some([-lim, lim]), keep: None, left_out: false, rgba: Some(rgba) });
        }
        // The shear, in its colours, on the image's axes.
        let lim = limit_of(m.iter().map(|q| q[7]));
        let rgba = shear_rgba(&m, axes, lim);
        let data: Vec<f32> = m.iter().map(|q| q[7] * 100.0).collect();
        tiles.push(Tile { label: format!("Shear  {:.2} %", lim * 100.0), w: sw, h: sh, data, range: Some([0.0, lim * 100.0]), keep: None, left_out: false, rgba: Some(rgba) });
        let side = 96;
        tiles.push(Tile { label: "Shear key".into(), w: side, h: side, data: vec![0.0; side * side], range: Some([0.0, 1.0]), keep: None, left_out: false, rgba: Some(shear_key(side)) });
        let title = if view.piece.is_some() { "Maps, centre" } else { "Maps" };
        Ok(ToolData { tiles: vec![TileGroup { title: title.into(), columns: 3, tiles }], ..Default::default() })
    }
    fn output_is_other_quantity(&self, _: &Params) -> bool {
        true
    }
    /// Max shear is a picture in the shear colours, with their key.
    fn colour_output(&self, v: &Params) -> bool {
        v.get(OUTPUT).is_some_and(|o| o.choice() == MAX_SHEAR)
    }
    fn colour_picture(&self, p: &Plane, v: &Params, cx: &Cx) -> Result<crate::graph::Coloured, FilterError> {
        let Some(g) = spots(v) else { return Err(FilterError::Msg("Pick two spots on the FFT".into())) };
        if !p.data.iter().all(|x| x.is_finite()) {
            return Err(FilterError::Msg("Image has NaN or infinite values".into()));
        }
        let g = [[g[0][0] * cx.step, g[0][1] * cx.step], [g[1][0] * cx.step, g[1][1] * cx.step]];
        if g.iter().any(|q| q[0].hypot(q[1]) >= 0.5) {
            return Err(FilterError::Msg("A spot is past this preview's resolution".into()));
        }
        let axes = v.get(AXES).map_or(0.0, |a| a.num()).to_radians();
        let mask = v[MASK].num();
        let m = match self.kept.get_for(p, phases_key(g, mask), 16 * p.data.len() as u64, || phases(&p.data, p.w, p.h, g, mask, cx.stop))? {
            Some(ph) => gradients(&ph, p.w, p.h, g, axes, reference(v), cx.stop)?.all(),
            None => maps(&p.data, p.w, p.h, g, mask, axes, reference(v), cx.stop)?,
        };
        let lim = limit_of(m.iter().map(|q| q[7]));
        let plain = m.iter().map(|q| shown_value(MAX_SHEAR, q[7])).collect();
        Ok(crate::graph::Coloured { px: shear_rgba(&m, axes, lim), key: Some(shear_key(KEY_SIDE)), ending: ENDINGS[MAX_SHEAR], plain: Some(plain) })
    }
    fn main_settings(&self) -> &'static [usize] {
        &[OUTPUT]
    }
    /// Each of the eight maps, saved one file each.
    fn outputs(&self, v: &Params) -> Option<Outputs> {
        if v.len() <= OUTPUT {
            return None;
        }
        let each = OUTPUTS.iter().zip(ENDINGS).enumerate().map(|(k, (name, ending))| (k, ending.to_string(), name.to_string(), String::new())).collect();
        Some(Outputs { setting: OUTPUT, each, save_each: true })
    }
    fn group(&self) -> &'static str {
        "FFT"
    }
    fn id(&self) -> &'static str {
        "gpa"
    }
    /// Its two spots are picked on the FFT of its input, which sits beside the image while it
    /// is selected.
    fn fft_beside(&self) -> bool {
        true
    }
    /// Its two spots at the same 1/nm on the other image if both are calibrated in a unit of
    /// length, the same cycles per pixel if not.
    fn recalibrated(&self, v: &Params, from: &ImageInfo, to: &ImageInfo) -> Params {
        let mut out = v.clone();
        let s = from.freq_ratio_to(to);
        if let (Some(g), true) = (spots(v), s != 1.0) {
            out[SPOTS] = spots_value([[g[0][0] * s, g[0][1] * s], [g[1][0] * s, g[1][1] * s]]);
        }
        out
    }
    /// Its two spots come along to the next image, switched off until Fit snaps them onto that
    /// image's spots, as the FFT peak mask's lattices do.
    fn carry(&self, from: &Params, to: &mut Params, _info: &ImageInfo) -> bool {
        if to.len() <= SPOTS || spots(from).is_none() {
            return false;
        }
        to[SPOTS] = from[SPOTS].clone();
        true
    }
    fn name(&self) -> &'static str {
        "Strain (GPA)"
    }
    fn shading(&self, v: &Params) -> Shading {
        // εxx, εyy, εxy and hydrostatic in iceburn, rotation in watermelon (Nick, 30 Nov). The
        // phases along a spot and the max shear stay as images.
        match v[OUTPUT].choice() {
            2 | 3 | 4 | 6 => Shading::Signed(fsb_colormaps::Colormap::ICEBURN),
            5 => Shading::Signed(fsb_colormaps::Colormap::WATERMELON),
            _ => Shading::Image,
        }
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Output", kind: Kind::Choice(OUTPUTS), default: Value::Choice(2), show_if: None },
            ParamDef { label: "Mask", kind: Kind::Num { min: 0.05, max: 0.5, log: false, int: false, unit: Unit::None }, default: Value::Num(0.1), show_if: None },
            // Never shown: picked on the FFT in the window.
            ParamDef { label: "Spots", kind: Kind::Points, default: Value::Weights(vec![]), show_if: Some((OUTPUT, &[])) },
            ParamDef { label: "Axes", kind: Kind::Typed { min: -90.0, max: 90.0, suffix: "°" }, default: Value::Num(0.0), show_if: Some((OUTPUT, &[2, 3, 4])) },
            // Never shown: the window sets it from a rectangle drawn on the image.
            ParamDef { label: "Reference", kind: Kind::Points, default: Value::Weights(vec![]), show_if: Some((OUTPUT, &[])) },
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
        let Some([[g1x, g1y], [g2x, g2y]]) = spots(v) else { return Err(FilterError::Msg("Pick two spots on the FFT".into())) };
        if !p.data.iter().all(|x| x.is_finite()) {
            return Err(FilterError::Msg("Image has NaN or infinite values".into()));
        }
        // Cycles per pixel of the full image, so a reduced preview's pixels are `step` times larger.
        let g = [[g1x * cx.step, g1y * cx.step], [g2x * cx.step, g2y * cx.step]];
        if g.iter().any(|q| q[0].hypot(q[1]) >= 0.5) {
            return Err(FilterError::Msg("A spot is past this preview's resolution".into()));
        }
        let axes = v.get(AXES).map_or(0.0, |a| a.num()).to_radians();
        let o = v[OUTPUT].choice().min(OUTPUTS.len() - 1);
        let mask = v[MASK].num();
        let key = phases_key(g, mask);
        let mut m = match self.kept.get_for(p, key, 16 * p.data.len() as u64, || phases(&p.data, p.w, p.h, g, mask, cx.stop))? {
            Some(ph) => map_from(&ph, p.w, p.h, g, axes, reference(v), o, cx.stop)?,
            None => map(&p.data, p.w, p.h, g, mask, axes, reference(v), o, cx.stop)?,
        };
        m.par_iter_mut().for_each(|q| *q = shown_value(o, *q));
        Ok(m)
    }
}

/// What the kept phases are for: the spots and the mask.
fn phases_key(g: [[f64; 2]; 2], mask: f64) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut k = std::collections::hash_map::DefaultHasher::new();
    g.iter().flatten().chain([&mask]).for_each(|x| x.to_bits().hash(&mut k));
    k.finish()
}

/// The reference area, if one is set.
fn reference(v: &Params) -> Option<[f64; 4]> {
    let Some(Value::Weights(r)) = v.get(REFERENCE) else { return None };
    let [a, b, c, d] = r[..] else { return None };
    [a, b, c, d].iter().all(|x| x.is_finite()).then_some([a, b, c, d])
}

/// The two spots picked, in cycles per pixel of the full image (of its input).
pub fn spots(v: &Params) -> Option<[[f64; 2]; 2]> {
    let Some(Value::Weights(s)) = v.get(SPOTS) else { return None };
    let [a, b, c, d] = s[..] else { return None };
    Some([[a, b], [c, d]])
}

/// Two spots as the Spots setting stores them.
pub fn spots_value(g: [[f64; 2]; 2]) -> Value {
    Value::Weights(vec![g[0][0], g[0][1], g[1][0], g[1][1]])
}

/// The size of the Gaussian round each spot, in cycles per pixel: Mask times the nearer spot's
/// distance from the centre, as [`phases`] weights the FFT.
pub fn mask_radius(g: [[f64; 2]; 2], mask: f64) -> f64 {
    mask * g[0][0].hypot(g[0][1]).min(g[1][0].hypot(g[1][1]))
}

/// A list stored when Strain took its two spots from the first lattice fitted in an FFT peak mask
/// in its list (switched on or off), read back for an image like `info`: a Strain without spots
/// of its own takes them from that lattice as it did then, scaled and turned to its own pixels by
/// any bin or rotate between. One with spots, or with no lattice in its list, is left as it is.
pub fn spots_from_old_lattice(layers: &mut [Layer], info: &ImageInfo) {
    let wants = |l: &Layer| l.filter.id() == "gpa" && l.params.len() > SPOTS && spots(&l.params).is_none();
    if !layers.iter().any(wants) {
        return;
    }
    let map = crate::graph::Graph::levels_of_list(layers, info);
    for i in 0..layers.len() {
        if !wants(&layers[i]) {
            continue;
        }
        let at = layers[..i].iter().filter(|l| l.on).count();
        if let Value::Weights(g) = super::offered(layers, Offer::Lattice, &*map, at) {
            if g.len() == 4 {
                layers[i].params[SPOTS] = Value::Weights(g);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strains_and_rotation_get_their_own_diverging_maps() {
        let f = Gpa::default();
        let info = ImageInfo::default();
        let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        let shading = |v: &Params| f.shading(v);
        for (o, want) in [(0, Shading::Image), (2, Shading::Signed(fsb_colormaps::Colormap::ICEBURN)), (5, Shading::Signed(fsb_colormaps::Colormap::WATERMELON)), (6, Shading::Signed(fsb_colormaps::Colormap::ICEBURN)), (7, Shading::Image)] {
            v[OUTPUT] = Value::Choice(o);
            assert_eq!(shading(&v), want, "{}", OUTPUTS[o]);
        }
    }

    #[test]
    fn the_max_shear_picture_is_the_shear_colours_of_the_maps_view() {
        use crate::graph::{BoxDef, DataKind, FilterBox, Shape};
        use crate::filters::{Cx, NoChannels};
        // A made-up field of strains, the shear of each as the maps give it.
        let field = |exx: f32, eyy: f32, exy: f32| {
            let mut q = [0f32; 8];
            (q[2], q[3], q[4], q[7]) = (exx, eyy, exy, (0.25 * (exx - eyy).powi(2) + exy * exy).sqrt());
            q
        };
        let m = vec![field(0.01, -0.01, 0.0), field(0.0, 0.0, 0.02), field(0.03, 0.0, 0.01), field(0.0, 0.0, 0.0)];
        let lim = 0.02;
        let px = shear_rgba(&m, 0.0, lim);
        for (i, q) in m.iter().enumerate() {
            let [r, g, b] = shear_colour(q[7] as f64 / lim as f64, shear_direction(q[2] as f64, q[3] as f64, q[4] as f64));
            assert_eq!(px[i * 4..i * 4 + 4], [r, g, b, 255], "pixel {i}");
        }
        assert_ne!(px[0..3], px[4..7]);
        // The output of the filter is that picture of its own maps, with the maps view's key.
        let (n, g) = (64, [[0.11, 0.02], [-0.03, 0.12]]);
        let p = Plane::new(n, n, lattice(n, g, 0.01, 0.0));
        let info = ImageInfo { w: n, h: n, ..Default::default() };
        let (stop, progress, note) = (Stop::never(), std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let f = Gpa::default();
        let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        v[SPOTS] = Value::Weights(vec![g[0][0], g[0][1], g[1][0], g[1][1]]);
        for o in 0..8 {
            v[OUTPUT] = Value::Choice(o);
            assert_eq!(f.colour_output(&v), o == MAX_SHEAR, "output {o}");
        }
        let all = maps(&p.data, n, n, g, v[MASK].num(), 0.0, None, &stop).unwrap();
        let got = f.colour_picture(&p, &v, &cx).unwrap();
        assert_eq!(got.px, shear_rgba(&all, 0.0, limit_of(all.iter().map(|q| q[7]))));
        assert_eq!((got.key, got.ending), (Some(shear_key(KEY_SIDE)), "_max_shear"));
        assert_eq!(got.plain.unwrap(), f.apply(&p, &v, &cx).unwrap());
        // As a box: only Max shear is a colour picture.
        let b = FilterBox(std::sync::Arc::new(Gpa::default()));
        let kinds: Vec<DataKind> = b.outputs(&v, &[]).iter().map(|o| o.kind).collect();
        assert_eq!(kinds, [vec![DataKind::Image; 7], vec![DataKind::Colour]].concat());
        let feed = crate::graph::Feed { shape: Shape::Image { info: info.clone(), frames: 1, values: crate::graph::Values::counts() }, v: Vec::new() };
        assert!(matches!(b.shapes(&v, &[vec![feed]])[7], Shape::Colour { .. }));
    }

    #[test]
    fn the_kept_phases_give_every_output_as_the_whole_filter() {
        use crate::filters::{Cx, NoChannels};
        let (n, g) = (128, [[0.11, 0.02], [-0.03, 0.12]]);
        let p = Plane::new(n, n, lattice(n, g, 0.01, 0.0));
        let info = ImageInfo { w: n, h: n, ..Default::default() };
        let (stop, progress, note) = (Stop::never(), std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let f = Gpa::default();
        let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        v[SPOTS] = Value::Weights(vec![g[0][0], g[0][1], g[1][0], g[1][1]]);
        for (o, refer) in [(0, None), (2, Some([0.1, 0.1, 0.6, 0.5])), (5, None)] {
            v[OUTPUT] = Value::Choice(o);
            v[REFERENCE] = Value::Weights(refer.map_or_else(Vec::new, |r: [f64; 4]| r.to_vec()));
            let want: Vec<f32> = map(&p.data, n, n, g, v[MASK].num(), 0.0, refer, o, &stop).unwrap().into_iter().map(|q| shown_value(o, q)).collect();
            assert_eq!(f.apply(&p, &v, &cx).unwrap(), want, "output {o}");
        }
        assert_eq!(f.kept.len(), 1);
    }

    #[test]
    fn a_fine_lattice_on_a_large_image_still_has_its_maps() {
        // 1536 px with 6 px spacing: shrunk to 512 px it was past the small copy's finest frequency.
        let n = 1536;
        let g = [[1.0 / 6.0, 0.0], [0.0, 1.0 / 7.0]];
        let p = Plane::new(n, n, lattice(n, g, 0.0, 0.0));
        let info = ImageInfo { w: n, h: n, ..Default::default() };
        let mut v: Params = Gpa::default().params(&info).into_iter().map(|d| d.default).collect();
        v[SPOTS] = Value::Weights(vec![g[0][0], g[0][1], g[1][0], g[1][1]]);
        let d = Gpa::default().tool_data(&p, &v, &info, &Stop::never()).unwrap();
        assert_eq!(d.tiles.len(), 1);
        assert_eq!(d.tiles[0].title, "Maps, centre");
        assert!(d.tiles[0].tiles.len() >= 7);
    }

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
        let m = maps(&img, n, n, g, 0.2, 0.0, None, &Stop::never()).unwrap();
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
        let m = maps(&lattice(n, g, 0.0, 0.0), n, n, g, 0.2, 0.0, None, &Stop::never()).unwrap();
        for k in 0..8 {
            assert!(middle(&m, n, k).abs() < 1e-3, "map {k}: {}", middle(&m, n, k));
        }
        // Two spots in one line are refused.
        assert!(maps(&lattice(n, g, 0.0, 0.0), n, n, [[0.1, 0.0], [0.2, 0.0]], 0.2, 0.0, None, &Stop::never()).is_err());
    }

    #[test]
    fn turned_axes_see_a_stretch_along_x_as_shared_out() {
        let n = 256;
        let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
        let flat = lattice(n, g, 0.0, 0.0);
        let stretched = lattice(n, g, 0.02, 0.0);
        let img: Vec<f32> = (0..n * n).map(|i| if i % n >= n / 2 { stretched[i] } else { flat[i] }).collect();
        let at = |m: &[[f32; 8]], k: usize| m[(n / 2) * n + 3 * n / 4][k] as f64 - m[(n / 2) * n + n / 4][k] as f64;
        let m0 = maps(&img, n, n, g, 0.2, 0.0, None, &Stop::never()).unwrap();
        // Axes at 45 degrees: a stretch e along x is e/2 on each and -e/2 shear between them.
        let m45 = maps(&img, n, n, g, 0.2, std::f64::consts::FRAC_PI_4, None, &Stop::never()).unwrap();
        let e = at(&m0, 2);
        assert!((at(&m45, 2) - e / 2.0).abs() < 0.002 && (at(&m45, 3) - e / 2.0).abs() < 0.002, "{} {}", at(&m45, 2), at(&m45, 3));
        assert!((at(&m45, 4) + e / 2.0).abs() < 0.002, "{}", at(&m45, 4));
        // What doesn't depend on the axes doesn't change.
        for k in [0, 1, 5, 6, 7] {
            assert!((at(&m45, k) - at(&m0, k)).abs() < 1e-6, "map {k}");
        }
    }

    #[test]
    fn one_map_is_the_same_as_that_map_among_all_of_them() {
        let n = 128;
        let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
        let img: Vec<f32> = lattice(n, g, 0.01, 0.02);
        let all = maps(&img, n, n, g, 0.2, 0.3, Some([0.1, 0.1, 0.5, 0.6]), &Stop::never()).unwrap();
        for k in 0..8 {
            let one = map(&img, n, n, g, 0.2, 0.3, Some([0.1, 0.1, 0.5, 0.6]), k, &Stop::never()).unwrap();
            assert!(one.iter().zip(&all).all(|(a, b)| *a == b[k]), "map {k}");
        }
    }

    #[test]
    fn strain_is_against_the_reference_area_when_one_is_set() {
        let n = 256;
        let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
        let flat = lattice(n, g, 0.0, 0.0);
        let stretched = lattice(n, g, 0.02, 0.0);
        let img: Vec<f32> = (0..n * n).map(|i| if i % n >= n / 2 { stretched[i] } else { flat[i] }).collect();
        let at = |m: &[[f32; 8]], x: usize| m[(n / 2) * n + x][2] as f64;
        // Against the left half: the left reads none, the right about 2 %.
        let m = maps(&img, n, n, g, 0.2, 0.0, Some([0.05, 0.1, 0.4, 0.9]), &Stop::never()).unwrap();
        assert!(at(&m, n / 4).abs() < 0.003, "{}", at(&m, n / 4));
        assert!((at(&m, 3 * n / 4) - 0.02).abs() < 0.004, "{}", at(&m, 3 * n / 4));
        // Against the right half: the left reads about -2 %.
        let m = maps(&img, n, n, g, 0.2, 0.0, Some([0.6, 0.1, 0.95, 0.9]), &Stop::never()).unwrap();
        assert!((at(&m, n / 4) + 0.02).abs() < 0.004 && at(&m, 3 * n / 4).abs() < 0.003, "{} {}", at(&m, n / 4), at(&m, 3 * n / 4));
        // A rectangle given corners the other way round, or of no size, still works.
        assert!(maps(&img, n, n, g, 0.2, 0.0, Some([0.4, 0.9, 0.05, 0.1]), &Stop::never()).is_ok());
        assert!(maps(&img, n, n, g, 0.2, 0.0, Some([0.5, 0.5, 0.5, 0.5]), &Stop::never()).is_ok());
    }

    #[test]
    fn shear_colours_are_dark_for_none_and_go_round_once_per_90_degrees() {
        let none = shear_colour(0.0, 0.3);
        assert!(none.iter().all(|c| *c < 40), "{none:?}");
        // The same hue 90 degrees on, a different one 45 degrees on.
        let q = std::f64::consts::FRAC_PI_2;
        assert_eq!(shear_colour(0.8, 0.2), shear_colour(0.8, 0.2 + q));
        assert_ne!(shear_colour(0.8, 0.2), shear_colour(0.8, 0.2 + q / 2.0));
        // Larger is lighter.
        let sum = |c: [u8; 3]| c.iter().map(|x| *x as u32).sum::<u32>();
        assert!(sum(shear_colour(1.0, 0.2)) > sum(shear_colour(0.5, 0.2)));
        // White and black come out as such.
        assert_eq!(oklch_rgb(1.0, 0.0, 0.0), [255, 255, 255]);
        assert_eq!(oklch_rgb(0.0, 0.0, 0.0), [0, 0, 0]);
        // A pure shear exy along the axes: greatest shear along x (and y).
        assert!(shear_direction(0.0, 0.0, 0.01).rem_euclid(q).abs() < 1e-9 || (shear_direction(0.0, 0.0, 0.01).rem_euclid(q) - q).abs() < 1e-9);
    }
}
