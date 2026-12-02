//! The virtual detectors drawn on the pattern: their shapes, the pixels they collect, and what a
//! press on the pattern takes hold of.

use eframe::egui::{Color32, Pos2};
use fsb_engine::fourd::{self, Detector};

use crate::tools::overlays::shapes::{self, ShapeKind};

/// Detector colours, in order.
pub(super) const COLOURS: [Color32; 6] = [
    Color32::from_rgb(255, 196, 0),
    Color32::from_rgb(0, 200, 255),
    Color32::from_rgb(255, 80, 160),
    Color32::from_rgb(120, 255, 90),
    Color32::from_rgb(255, 120, 40),
    Color32::from_rgb(190, 140, 255),
];

/// How near a rim or handle, in points, grabs it.
pub(super) const GRAB: f32 = 6.0;
/// A virtual detector's shape, in pattern pixels of the full patterns (x right, y down).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DetShape {
    /// Centre, inner and outer radius: a disc when the inner radius is 0.
    Ring { c: [f64; 2], r0: f64, r1: f64 },
    /// A rectangle or polygon, as the shape tools keep it.
    Region(ShapeKind, Vec<[f64; 2]>),
}

impl DetShape {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            DetShape::Ring { r0, .. } if *r0 <= 0.0 => "Disc",
            DetShape::Ring { .. } => "Ring",
            DetShape::Region(k, _) => k.name(),
        }
    }

    /// The pattern pixels it collects, on patterns `det` (binned `bin`) with `mask` pixels left out.
    pub(crate) fn pixels(&self, det: [usize; 2], bin: usize, mask: Option<&[bool]>) -> Detector {
        let b = bin.max(1) as f64;
        let mut d = match self {
            DetShape::Ring { c, r0, r1 } => Detector::ring(det, c[0] / b, c[1] / b, r0 / b, r1 / b),
            DetShape::Region(k, pts) => {
                let pts: Vec<[f64; 2]> = pts.iter().map(|p| [p[0] / b, p[1] / b]).collect();
                let bb = shapes::bounds(*k, &pts);
                let (x0, x1) = (bb[0].floor().max(0.0) as usize, (bb[2].ceil().max(0.0) as usize).min(det[1]));
                let (y0, y1) = (bb[1].floor().max(0.0) as usize, (bb[3].ceil().max(0.0) as usize).min(det[0]));
                let mut pixels = Vec::new();
                for y in y0..y1 {
                    for x in x0..x1 {
                        if shapes::contains(*k, &pts, [x as f64 + 0.5, y as f64 + 0.5]) {
                            pixels.push(((y * det[1] + x) as u32, 1.0));
                        }
                    }
                }
                Detector { pixels }
            }
        };
        if let Some(m) = mask {
            d.pixels.retain(|(p, _)| !m.get(*p as usize).copied().unwrap_or(false));
        }
        d
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Det {
    pub shape: DetShape,
    pub colour: usize,
    /// The ready-made detector it was placed as, which names it; it can be dragged after.
    pub preset: Option<Preset>,
}

impl Det {
    pub(crate) fn name(&self) -> &'static str {
        self.preset.map_or(self.shape.name(), Preset::name)
    }
}

/// A ready-made detector, placed on the bright disc by the convergence semi-angle (alpha), which
/// is the disc's edge whatever the camera length:
/// - BF: the whole bright disc, 0 to alpha;
/// - ABF: its outer half, alpha/2 to alpha (Findlay and others' annular bright field);
/// - ADF: from 1.2 alpha, just clear of the disc's soft edge, to 3 alpha;
/// - HAADF: 3 to 6 alpha, where the scattering is mostly incoherent.
///
/// The outer edge is cut at the pattern's farthest corner from the disc: a ring beyond the
/// nearest edge is cut by the camera's edges, and one starting beyond every corner isn't offered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Preset {
    Bf,
    Abf,
    Adf,
    Haadf,
}

impl Preset {
    pub(crate) const ALL: [Preset; 4] = [Preset::Bf, Preset::Abf, Preset::Adf, Preset::Haadf];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Preset::Bf => "BF",
            Preset::Abf => "ABF",
            Preset::Adf => "ADF",
            Preset::Haadf => "HAADF",
        }
    }

    /// Inner and outer edge, in convergence semi-angles.
    pub(crate) fn range(self) -> (f64, f64) {
        match self {
            Preset::Bf => (0.0, 1.0),
            Preset::Abf => (0.5, 1.0),
            Preset::Adf => (1.2, 3.0),
            Preset::Haadf => (3.0, 6.0),
        }
    }

    /// The ring on patterns of `full` pixels (rows, columns) whose bright disc is centred at `c`
    /// with radius `r` (full pattern pixels), or `None` if it would start beyond the pattern.
    pub(crate) fn shape(self, c: [f64; 2], r: f64, full: [usize; 2]) -> Option<DetShape> {
        let (a, b) = self.range();
        let far = [[0.0, 0.0], [full[1] as f64, 0.0], [0.0, full[0] as f64], [full[1] as f64, full[0] as f64]].iter().map(|p| (p[0] - c[0]).hypot(p[1] - c[1])).fold(0.0, f64::max);
        let (r0, r1) = (a * r, (b * r).min(far));
        (r > 0.0 && r0 < r1).then_some(DetShape::Ring { c, r0, r1 })
    }
}

/// A ring's range as text: in mrad when `mrad_per_px` is known, else in pattern pixels.
pub(crate) fn ring_text(r0: f64, r1: f64, mrad_per_px: Option<f64>) -> String {
    match mrad_per_px {
        Some(k) if r0 > 0.0 => format!("{:.0}–{:.0} mrad", r0 * k, r1 * k),
        Some(k) => format!("0–{:.1} mrad", r1 * k),
        None if r0 > 0.0 => format!("{r0:.1}–{r1:.1} px"),
        None => format!("0–{r1:.1} px"),
    }
}

/// What a click or drag on the pattern adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NewDet {
    Disc,
    Ring,
    Rect,
    Polygon,
}

impl NewDet {
    pub(crate) const ALL: [NewDet; 4] = [NewDet::Disc, NewDet::Ring, NewDet::Rect, NewDet::Polygon];
    pub(super) fn name(self) -> &'static str {
        match self {
            NewDet::Disc => "+ Disc",
            NewDet::Ring => "+ Ring",
            NewDet::Rect => "+ Rectangle",
            NewDet::Polygon => "+ Polygon",
        }
    }
}

/// What a drag on the pattern has hold of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Part {
    /// The whole detector, last at this pattern position.
    Move([f64; 2]),
    Inner,
    Outer,
    /// A ring being drawn out: its outer rim, with the hole at half its size.
    NewRing,
    /// A rectangle's or polygon's handle.
    Handle(usize),
}

/// The first detectors, BF and HAADF, on the mean pattern's bright disc (`fourd::bright_disc`),
/// as their buttons place them; ADF if HAADF would start beyond the pattern. Set aside: an unnamed
/// disc and a ring from 1.5 to 4 times the disc's radius, called Disc and Ring, which confused.
pub(super) fn first_detectors(mean: &[f32], det: [usize; 2], bin: usize) -> Vec<Det> {
    let (c, r) = fourd::bright_disc(mean, det).unwrap_or(([det[1] as f64 / 2.0, det[0] as f64 / 2.0], (det[0].min(det[1]) as f64 / 8.0).max(2.0)));
    let b = bin.max(1) as f64;
    let (c, r) = ([c[0] * b, c[1] * b], r.max(2.0) * b);
    let full = [det[0] * bin.max(1), det[1] * bin.max(1)];
    let mut out = Vec::new();
    for pr in [&[Preset::Bf][..], &[Preset::Haadf, Preset::Adf][..]] {
        if let Some((pr, shape)) = pr.iter().find_map(|&p| p.shape(c, r, full).map(|s| (p, s))) {
            out.push(Det { shape, colour: out.len(), preset: Some(pr) });
        }
    }
    out
}

/// The rectangle of held pattern pixels between pattern points `a` and `b` (full pattern pixels,
/// x then y, both included) on patterns `det` binned `bin`: [x0, y0, x1, y1] in full pattern
/// pixels, on the held pixels' edges.
pub(super) fn pattern_cells(a: [f64; 2], b: [f64; 2], det: [usize; 2], bin: usize) -> [f64; 4] {
    let s = bin.max(1) as f64;
    let cell = |v: f64, n: usize| ((v / s).floor().max(0.0) as usize).min(n.saturating_sub(1));
    let (x0, x1) = (cell(a[0].min(b[0]), det[1]), cell(a[0].max(b[0]), det[1]));
    let (y0, y1) = (cell(a[1].min(b[1]), det[0]), cell(a[1].max(b[1]), det[0]));
    [x0 as f64 * s, y0 as f64 * s, (x1 + 1) as f64 * s, (y1 + 1) as f64 * s]
}

/// The colour not yet used by a detector, or the next in turn.
pub(super) fn next_colour(dets: &[Det]) -> usize {
    (0..COLOURS.len()).find(|c| !dets.iter().any(|d| d.colour == *c)).unwrap_or(dets.len() % COLOURS.len())
}

/// The detector under screen point `q`, and which part: a rim or handle first, then inside.
pub(super) fn det_at(dets: &[Det], q: Pos2, to_scr: &dyn Fn([f64; 2]) -> Pos2, zoom: f32) -> Option<(usize, Part)> {
    // Rims and handles of every detector come before insides, so a small detector inside a
    // ring can still be reached; of those, the nearest.
    let mut best: Option<(f32, usize, Part)> = None;
    // A small detector's rims grab less, so its middle still moves it.
    let mut offer = |d: f32, band: f32, i: usize, part: Part| {
        if d <= band && best.is_none_or(|b| d < b.0) {
            best = Some((d, i, part));
        }
    };
    for (i, d) in dets.iter().enumerate() {
        match &d.shape {
            DetShape::Ring { c, r0, r1 } => {
                let dist = q.distance(to_scr(*c));
                let (s0, s1) = (*r0 as f32 * zoom, *r1 as f32 * zoom);
                offer((dist - s1).abs(), GRAB.min((s1 - s0) * 0.35).max(1.5), i, Part::Outer);
                if *r0 > 0.0 {
                    offer((dist - s0).abs(), GRAB.min((s1 - s0) * 0.35).max(1.5), i, Part::Inner);
                }
            }
            DetShape::Region(k, pts) => {
                for (h, p) in shapes::handles(*k, pts).iter().enumerate() {
                    offer(to_scr(*p).distance(q), GRAB, i, Part::Handle(h));
                }
            }
        }
    }
    if let Some((_, i, part)) = best {
        return Some((i, part));
    }
    for (i, d) in dets.iter().enumerate().rev() {
        let inside = match &d.shape {
            // A ring's hole isn't inside it: a press there reaches the disc within.
            DetShape::Ring { c, r0, r1 } => (*r0 as f32 * zoom..*r1 as f32 * zoom).contains(&q.distance(to_scr(*c))),
            DetShape::Region(k, pts) => {
                let s: Vec<[f64; 2]> = pts.iter().map(|p| {
                    let v = to_scr(*p);
                    [v.x as f64, v.y as f64]
                }).collect();
                s.len() >= 2 && shapes::contains(*k, &s, [q.x as f64, q.y as f64])
            }
        };
        if inside {
            return Some((i, Part::Move([0.0, 0.0])));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_detectors_sit_on_the_bright_disc() {
        // A 40 x 40 mean pattern with a bright disc of radius 5 at (25, 15).
        let det = [40, 40];
        let mean: Vec<f32> = (0..1600).map(|i| {
            let (x, y) = ((i % 40) as f64 + 0.5, (i / 40) as f64 + 0.5);
            if (x - 25.0).hypot(y - 15.0) < 5.0 { 100.0 } else { 1.0 }
        }).collect();
        let d = first_detectors(&mean, det, 2);
        let DetShape::Ring { c, r0, r1 } = d[0].shape else { panic!() };
        // In full pattern pixels: twice the binned ones. The faint background pulls the centre of
        // mass a little toward the middle.
        assert!((c[0] - 50.0).abs() < 4.0 && (c[1] - 30.0).abs() < 4.0, "{c:?}");
        assert!(r0 == 0.0 && (r1 - 10.0).abs() < 1.0, "{r1}");
        assert!(matches!(d[1].shape, DetShape::Ring { r0, .. } if r0 > r1));
    }


    #[test]
    fn presets_sit_on_the_bright_disc_in_mrad() {
        // A 256 x 256 mean pattern (binned 2 x 2 from 512 x 512) with a bright disc of radius 20
        // held pixels at (60, 70): 40 full pixels, so 25 mrad gives 0.625 mrad a full pixel.
        let det = [128, 128];
        let mean: Vec<f32> = (0..128 * 128).map(|i| {
            let (x, y) = ((i % 128) as f64 + 0.5, (i / 128) as f64 + 0.5);
            if (x - 30.0).hypot(y - 35.0) < 20.0 { 50.0 } else { 0.5 }
        }).collect();
        let (c, r) = fourd::bright_disc(&mean, det).unwrap();
        let (c, r) = ([c[0] * 2.0, c[1] * 2.0], r * 2.0);
        assert!((r - 40.0).abs() < 1.0, "{r}");
        let k = 25.0 / r;
        // Cut to 160 x 160 pixels, so that HAADF reaches past the far corner.
        let full = [160, 160];
        let ring = |p: Preset| match p.shape(c, r, full) {
            Some(DetShape::Ring { r0, r1, .. }) => (r0 * k, r1 * k),
            _ => panic!("{p:?}"),
        };
        let near = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 0.01 && (a.1 - b.1).abs() < 0.01;
        assert!(near(ring(Preset::Bf), (0.0, 25.0)), "{:?}", ring(Preset::Bf));
        assert!(near(ring(Preset::Abf), (12.5, 25.0)));
        assert!(near(ring(Preset::Adf), (30.0, 75.0)));
        // HAADF would reach 150 mrad: cut at the farthest corner, (160, 160) from about (60, 70).
        let far = (160.0 - c[0]).hypot(160.0 - c[1]) * k;
        assert!(far < 150.0);
        assert!(near(ring(Preset::Haadf), (75.0, far)), "{:?} {far}", ring(Preset::Haadf));
        assert_eq!(ring_text(30.0 / k, 75.0 / k, Some(k)), "30–75 mrad");
        assert_eq!(ring_text(0.0, 40.0, None), "0–40.0 px");
        // A disc so large that HAADF would start off the pattern isn't offered.
        assert!(Preset::Haadf.shape([128.0, 128.0], 100.0, full).is_none());
        let named = Det { shape: Preset::Adf.shape(c, r, full).unwrap(), colour: 0, preset: Some(Preset::Adf) };
        assert_eq!(named.name(), "ADF");
    }

    #[test]
    fn detectors_collect_the_pixels_inside_and_leave_masked_ones_out() {
        let det = [10, 10];
        let rect = DetShape::Region(ShapeKind::Rect, vec![[2.0, 3.0], [5.0, 5.0]]);
        // Pixel centres from 2.5 to 4.5 across, 3.5 and 4.5 down: 3 x 2.
        assert_eq!(rect.pixels(det, 1, None).pixels.len(), 6);
        let mut mask = vec![false; 100];
        mask[3 * 10 + 2] = true;
        assert_eq!(rect.pixels(det, 1, Some(&mask)).pixels.len(), 5);
        // Binned 2 x 2, the same rectangle covers fewer, larger pixels.
        let disc = DetShape::Ring { c: [10.0, 10.0], r0: 0.0, r1: 4.0 };
        assert_eq!(disc.pixels([10, 10], 2, None), Detector::ring([10, 10], 5.0, 5.0, 0.0, 2.0));
    }


    #[test]
    fn rims_are_grabbed_before_insides() {
        let dets = vec![Det { shape: DetShape::Ring { c: [50.0, 50.0], r0: 10.0, r1: 30.0 }, colour: 0, preset: None }, Det { shape: DetShape::Ring { c: [50.0, 50.0], r0: 0.0, r1: 5.0 }, colour: 1, preset: None }];
        let to_scr = |p: [f64; 2]| Pos2::new(p[0] as f32, p[1] as f32);
        assert_eq!(det_at(&dets, Pos2::new(80.0, 50.0), &to_scr, 1.0), Some((0, Part::Outer)));
        assert_eq!(det_at(&dets, Pos2::new(60.0, 50.0), &to_scr, 1.0), Some((0, Part::Inner)));
        assert_eq!(det_at(&dets, Pos2::new(52.0, 50.0), &to_scr, 1.0), Some((1, Part::Move([0.0, 0.0]))));
        assert_eq!(det_at(&dets, Pos2::new(70.0, 50.0), &to_scr, 1.0), Some((0, Part::Move([0.0, 0.0]))));
        // In a ring's hole, away from its rim and outside the disc: neither.
        let wide = vec![Det { shape: DetShape::Ring { c: [50.0, 50.0], r0: 20.0, r1: 40.0 }, colour: 0, preset: None }, dets[1].clone()];
        assert_eq!(det_at(&wide, Pos2::new(61.0, 50.0), &to_scr, 1.0), None);
        assert_eq!(det_at(&wide, Pos2::new(52.0, 50.0), &to_scr, 1.0), Some((1, Part::Move([0.0, 0.0]))));
        assert_eq!(det_at(&dets, Pos2::new(95.0, 50.0), &to_scr, 1.0), None);
    }
}
