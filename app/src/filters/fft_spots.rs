//! Placing spots on the FFT of a selected layer's input: what the FFT peak mask (Bragg,
//! `bragg_ui.rs`) and Strain (GPA, `gpa_ui.rs`) share. The FFT is worked out in the background
//! for snapping; a click snaps to the spot under it, to a fraction of a pixel; a hexagon is fitted
//! from one spot, a rectangle from two.
//!
//! Frequencies are in cycles per pixel of the layer's input.

use std::sync::Arc;

use fsb_engine::fmt_len;
use fsb_engine::lattice::{FftMap, FftOptions, FitOptions, LatticeKind, Peak, Seed, fit_lattice, kind_of_pair};
use fsb_engine::filters::{ImageInfo, Plane, Stop, WeakData};
use fsb_engine::measure::Scale;
use fsb_engine::task::{Poll, Task};
use eframe::egui::{self, Color32, Pos2, Rect};

use crate::picture::fft_pane::FftView;
use crate::tools::overlays::scene::{LabelBox, Mark, Place};

/// How far from a click to look for the spot it means, in screen points.
pub(super) const SNAP_REACH: f32 = 10.0;
/// A press this close to a spot's centre, in screen points, picks it up even if it is small.
pub(super) const HIT: f32 = 7.0;
/// A spot clicked by hand must stand this many times above its background to be snapped to.
pub(super) const CLICK_RATIO: f64 = 3.0;

/// Cycles per pixel to the screen and back, on one FFT pane.
pub(super) struct Frame<'a> {
    pub rect: Rect,
    pub view: &'a FftView,
    pub unit: f64,
}

impl Frame<'_> {
    pub(super) fn to_screen(&self, f: [f64; 2]) -> Pos2 {
        self.view.to_screen(self.rect, [f[0] * self.unit, f[1] * self.unit])
    }
    pub(super) fn at(&self, q: Pos2) -> [f64; 2] {
        let g = self.view.to_g(self.rect, q);
        [g[0] / self.unit, g[1] / self.unit]
    }
    /// Screen points per cycle per pixel.
    pub(super) fn per_freq(&self) -> f64 {
        self.unit / self.view.per_point(self.rect)
    }
}

/// Where the FFT used for snapping stands, for the layer's input this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MapState {
    /// Ready, of this input.
    Ready,
    /// Being worked out for this input.
    Working,
    /// This input's FFT couldn't be made, or it is of another image: clicks waiting for it
    /// no longer apply.
    Gone,
}

/// The FFT of a layer's input, for snapping, and the image it is of.
#[derive(Default)]
pub(crate) struct SnapMap {
    map: Option<(WeakData, Arc<FftMap>)>,
    job: Option<(WeakData, Task<Option<FftMap>>)>,
    /// The image whose FFT couldn't be made (under 16 px a side, or no numbers in it): not tried
    /// again every frame, which started a thread a frame and kept the window redrawing.
    failed: Option<WeakData>,
}

impl SnapMap {
    /// The FFT, if one is ready.
    pub(super) fn get(&self) -> Option<Arc<FftMap>> {
        self.map.as_ref().map(|m| m.1.clone())
    }

    /// It is being worked out (for the scripted checks).
    #[cfg(feature = "dev")]
    pub(super) fn busy(&self) -> bool {
        self.job.is_some()
    }

    /// Each frame: collect a finished FFT, and start one for `input` if it has none. `None`
    /// without an input.
    pub(super) fn keep_up(&mut self, ctx: &egui::Context, input: Option<&Plane>, name: &str) -> Option<MapState> {
        if let Some((k, t)) = &mut self.job {
            match t.poll() {
                Poll::Done(Some(map)) => {
                    self.map = Some((k.clone(), Arc::new(map)));
                    self.job = None;
                }
                Poll::Done(None) | Poll::Lost => {
                    self.failed = Some(k.clone());
                    self.job = None;
                }
                Poll::Running => {}
            }
        }
        let input = input?;
        let key = input.data.downgrade();
        let current = |k: &WeakData| *k == key;
        if self.map.as_ref().is_some_and(|m| current(&m.0)) {
            return Some(MapState::Ready);
        }
        if self.job.as_ref().is_some_and(|j| current(&j.0)) {
            return Some(MapState::Working);
        }
        if self.failed.as_ref().is_some_and(|f| current(f)) {
            return Some(MapState::Gone);
        }
        self.map = None;
        // The old image's still running: this one's starts when it ends.
        if self.job.is_some() {
            return Some(MapState::Gone);
        }
        let plane = input.clone();
        let spawned = Task::spawn_named(name, crate::repaint(ctx), move |_| {
            fsb_engine::background_priority(1);
            FftMap::from_image(&plane.data, plane.w, plane.h, &Scale::pixels(), FftOptions::default(), &Stop::never()).ok()
        });
        match spawned {
            Ok(t) => self.job = Some((key, t)),
            Err(_) => self.failed = Some(key),
        }
        Some(MapState::Gone)
    }
}

/// How far from a click on frame `f` to look for its spot, in spot half-widths.
pub(super) fn reach(map: Option<&FftMap>, f: &Frame) -> f64 {
    let rho = map.map_or(3.0, |map| {
        let w = map.spot_width();
        SNAP_REACH as f64 / (w[0].max(w[1]) * f.per_freq()).max(1e-9)
    });
    rho.max(1.0)
}

/// The spot a click at `q` would snap to.
pub(super) fn snap_under(map: &FftMap, f: &Frame, q: Pos2) -> Option<Peak> {
    map.snap(f.at(q), reach(Some(map), f), CLICK_RATIO)
}

/// The shortest basis of the lattice two spots make (Lagrange's reduction), or `None` if they are
/// in one line.
pub(super) fn reduced(a: [f64; 2], b: [f64; 2]) -> Option<[[f64; 2]; 2]> {
    if in_line(a, b) {
        return None;
    }
    let len2 = |v: [f64; 2]| v[0] * v[0] + v[1] * v[1];
    let (mut u, mut v) = if len2(a) <= len2(b) { (a, b) } else { (b, a) };
    for _ in 0..32 {
        let m = ((u[0] * v[0] + u[1] * v[1]) / len2(u)).round();
        v = [v[0] - m * u[0], v[1] - m * u[1]];
        if len2(v) >= len2(u) {
            break;
        }
        std::mem::swap(&mut u, &mut v);
    }
    Some([u, v])
}

/// Two spots too close to one line through the centre to make a lattice (or one at the centre).
pub(super) fn in_line(a: [f64; 2], b: [f64; 2]) -> bool {
    let len2 = |v: [f64; 2]| v[0] * v[0] + v[1] * v[1];
    let cross = a[0] * b[1] - a[1] * b[0];
    len2(a) <= 0.0 || len2(b) <= 0.0 || cross.abs() < 0.1 * (len2(a) * len2(b)).sqrt()
}

/// The angle between two vectors, 0 to 180 degrees.
pub(super) fn between_deg(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1]).abs().to_degrees()
}

pub(super) fn rotated(v: [f64; 2], deg: f64) -> [f64; 2] {
    let (s, c) = deg.to_radians().sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

/// A spacing in the image's units: nm when calibrated, pixels otherwise.
pub(super) fn spacing_text(d_px: f64, info: &ImageInfo) -> String {
    match info.nm_per_px() {
        Some(nm) => fmt_len(d_px * nm, "nm"),
        None => format!("{d_px:.2} px"),
    }
}

/// A spot's spacing and direction, by it on the FFT.
pub(super) fn spacing_label(at: [f64; 2], d: f64, angle_deg: f64, info: &ImageInfo) -> Mark {
    let text = format!("{}  {:.1}°", spacing_text(d, info), angle_deg);
    Mark::Label { at, text, size: 11.5, colour: Color32::WHITE, place: Place::UpRight { by: 12.0 }, frame: LabelBox { inset: [3.0, 1.0], grow: [6.0, 2.0], rounding: 3.0, shade: 160 } }
}

/// A lattice fitted to the FFT from a seed, as a basis, or why not.
pub(super) fn fitted(map: &FftMap, seed: &Seed, order: i32) -> Result<[[f64; 2]; 2], String> {
    let opts = FitOptions { max_order: order.max(2), min_ratio: 4.0, ..FitOptions::default() };
    fit_lattice(map, seed, &opts).map(|f| [f.g1, f.g2]).map_err(|e| e.reason)
}

/// A hexagon fitted from one spot `p`, taking in the other five at 60°: its basis, and why the
/// fit failed if it did (a perfect hexagon is given then).
pub(super) fn hexagon_from(map: &FftMap, p: [f64; 2]) -> ([[f64; 2]; 2], Option<String>) {
    match fitted(map, &Seed::new(LatticeKind::Hexagonal, vec![p]), 1) {
        Ok(g) => (g, None),
        Err(e) => ([p, rotated(p, 60.0)], Some(e)),
    }
}

/// The lattice two spots `a` and `b` make, from any two of its spots not in one line (01 and 11
/// do as well as 01 and 10): its kind, the shortest basis fitted to the FFT, and why the fit
/// failed if it did (the two spots' basis as it is is given then). `None` if they are in line.
pub(super) fn lattice_from_pair(map: &FftMap, a: [f64; 2], b: [f64; 2]) -> Option<(LatticeKind, [[f64; 2]; 2], Option<String>)> {
    let r = reduced(a, b)?;
    let kind = if (between_deg(r[0], r[1]) - 90.0).abs() < 8.0 { LatticeKind::Rectangular } else { kind_of_pair(r[0], r[1]) };
    Some(match fitted(map, &Seed::new(kind, vec![r[0], r[1]]), 1) {
        Ok(g) => (kind, g, None),
        Err(e) => (kind, r, Some(e)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_two_spots_of_a_rectangle_give_its_own_basis() {
        let (x, y) = ([0.1, 0.0], [0.0, 0.2]);
        let add = |a: [f64; 2], b: [f64; 2]| [a[0] + b[0], a[1] + b[1]];
        // 01 and 11 (y and x + y), or 10 and 21: the basis is x and y, up to sign.
        for (a, b) in [(y, add(x, y)), (x, add(add(x, x), y)), (x, y)] {
            let r = reduced(a, b).unwrap();
            let lens = [r[0][0].hypot(r[0][1]), r[1][0].hypot(r[1][1])];
            assert!((lens[0] - 0.1).abs() < 1e-12 && (lens[1] - 0.2).abs() < 1e-12, "{r:?}");
            assert!((between_deg(r[0], r[1]) - 90.0).abs() < 1e-9);
        }
        // Two spots in one line make no lattice.
        assert!(reduced(x, [0.2, 0.0]).is_none());
        assert!(in_line(x, [-0.3, 0.001]) && !in_line(x, y) && in_line(x, [0.0, 0.0]));
    }
}
