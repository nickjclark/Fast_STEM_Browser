//! The virtual detectors drawn on the pattern: their shapes, the pixels they collect, and what a
//! press on the pattern takes hold of.

use eframe::egui::{Color32, Pos2};
use fsb_engine::fourd::{self, Detector};

use crate::overlays::shapes::{self, ShapeKind};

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

/// A first bright-field disc and annular dark-field ring from the mean pattern's bright disc
/// (`fourd::bright_disc`): the disc on it, the ring from 1.5 to 4 times its radius.
pub(super) fn first_detectors(mean: &[f32], det: [usize; 2], bin: usize) -> Vec<Det> {
    let (c, r) = fourd::bright_disc(mean, det).unwrap_or(([det[1] as f64 / 2.0, det[0] as f64 / 2.0], (det[0].min(det[1]) as f64 / 8.0).max(2.0)));
    let b = bin.max(1) as f64;
    let (c, r) = ([c[0] * b, c[1] * b], r.max(2.0) * b);
    vec![Det { shape: DetShape::Ring { c, r0: 0.0, r1: r }, colour: 0 }, Det { shape: DetShape::Ring { c, r0: r * 1.5, r1: r * 4.0 }, colour: 1 }]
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
        let dets = vec![Det { shape: DetShape::Ring { c: [50.0, 50.0], r0: 10.0, r1: 30.0 }, colour: 0 }, Det { shape: DetShape::Ring { c: [50.0, 50.0], r0: 0.0, r1: 5.0 }, colour: 1 }];
        let to_scr = |p: [f64; 2]| Pos2::new(p[0] as f32, p[1] as f32);
        assert_eq!(det_at(&dets, Pos2::new(80.0, 50.0), &to_scr, 1.0), Some((0, Part::Outer)));
        assert_eq!(det_at(&dets, Pos2::new(60.0, 50.0), &to_scr, 1.0), Some((0, Part::Inner)));
        assert_eq!(det_at(&dets, Pos2::new(52.0, 50.0), &to_scr, 1.0), Some((1, Part::Move([0.0, 0.0]))));
        assert_eq!(det_at(&dets, Pos2::new(70.0, 50.0), &to_scr, 1.0), Some((0, Part::Move([0.0, 0.0]))));
        // In a ring's hole, away from its rim and outside the disc: neither.
        let wide = vec![Det { shape: DetShape::Ring { c: [50.0, 50.0], r0: 20.0, r1: 40.0 }, colour: 0 }, dets[1].clone()];
        assert_eq!(det_at(&wide, Pos2::new(61.0, 50.0), &to_scr, 1.0), None);
        assert_eq!(det_at(&wide, Pos2::new(52.0, 50.0), &to_scr, 1.0), Some((1, Part::Move([0.0, 0.0]))));
        assert_eq!(det_at(&dets, Pos2::new(95.0, 50.0), &to_scr, 1.0), None);
    }
}
