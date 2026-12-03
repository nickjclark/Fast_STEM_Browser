//! Virtual detectors' shapes: where a ring, rectangle or polygon sits on the patterns, the pixels
//! it collects, and the ready-made ones (BF, ABF, ADF, HAADF) placed on the bright disc.

use super::{Detector, bright_disc};

/// The two shapes drawn with corners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionKind {
    /// Two opposite corners.
    Rect,
    /// Any number of corners, closed.
    Polygon,
}

impl RegionKind {
    pub fn name(self) -> &'static str {
        match self {
            RegionKind::Rect => "Rectangle",
            RegionKind::Polygon => "Polygon",
        }
    }

    /// The corners' bounding box: x0, y0, x1, y1.
    pub fn bounds(self, pts: &[[f64; 2]]) -> [f64; 4] {
        pts.iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])])
    }

    /// The point is inside (or on the edge of) the shape.
    pub fn contains(self, pts: &[[f64; 2]], p: [f64; 2]) -> bool {
        match self {
            RegionKind::Rect => {
                let b = self.bounds(pts);
                p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3]
            }
            RegionKind::Polygon => {
                // Crossings of a ray to the right: odd means inside.
                let n = pts.len();
                if n < 3 {
                    return false;
                }
                let mut inside = false;
                let mut j = n - 1;
                for i in 0..n {
                    let (a, b) = (pts[i], pts[j]);
                    if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
                        inside = !inside;
                    }
                    j = i;
                }
                inside
            }
        }
    }
}

/// A virtual detector's shape, in pattern pixels of the full patterns (x right, y down).
#[derive(Clone, Debug, PartialEq)]
pub enum DetShape {
    /// Centre, inner and outer radius: a disc when the inner radius is 0.
    Ring { c: [f64; 2], r0: f64, r1: f64 },
    /// A rectangle or polygon, by its corners.
    Region(RegionKind, Vec<[f64; 2]>),
}

impl DetShape {
    pub fn name(&self) -> &'static str {
        match self {
            DetShape::Ring { r0, .. } if *r0 <= 0.0 => "Disc",
            DetShape::Ring { .. } => "Ring",
            DetShape::Region(k, _) => k.name(),
        }
    }

    /// The pattern pixels it collects, on patterns `det` (binned `bin`) with `mask` pixels left out.
    pub fn pixels(&self, det: [usize; 2], bin: usize, mask: Option<&[bool]>) -> Detector {
        let b = bin.max(1) as f64;
        let mut d = match self {
            DetShape::Ring { c, r0, r1 } => Detector::ring(det, c[0] / b, c[1] / b, r0 / b, r1 / b),
            DetShape::Region(k, pts) => {
                let pts: Vec<[f64; 2]> = pts.iter().map(|p| [p[0] / b, p[1] / b]).collect();
                let bb = k.bounds(&pts);
                let (x0, x1) = (bb[0].floor().max(0.0) as usize, (bb[2].ceil().max(0.0) as usize).min(det[1]));
                let (y0, y1) = (bb[1].floor().max(0.0) as usize, (bb[3].ceil().max(0.0) as usize).min(det[0]));
                let mut pixels = Vec::new();
                for y in y0..y1 {
                    for x in x0..x1 {
                        if k.contains(&pts, [x as f64 + 0.5, y as f64 + 0.5]) {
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
pub enum Preset {
    Bf,
    Abf,
    Adf,
    Haadf,
}

impl Preset {
    pub const ALL: [Preset; 4] = [Preset::Bf, Preset::Abf, Preset::Adf, Preset::Haadf];

    pub fn name(self) -> &'static str {
        match self {
            Preset::Bf => "BF",
            Preset::Abf => "ABF",
            Preset::Adf => "ADF",
            Preset::Haadf => "HAADF",
        }
    }

    /// Inner and outer edge, in convergence semi-angles.
    pub fn range(self) -> (f64, f64) {
        match self {
            Preset::Bf => (0.0, 1.0),
            Preset::Abf => (0.5, 1.0),
            Preset::Adf => (1.2, 3.0),
            Preset::Haadf => (3.0, 6.0),
        }
    }

    /// The ring on patterns of `full` pixels (rows, columns) whose bright disc is centred at `c`
    /// with radius `r` (full pattern pixels), or `None` if it would start beyond the pattern.
    pub fn shape(self, c: [f64; 2], r: f64, full: [usize; 2]) -> Option<DetShape> {
        let (a, b) = self.range();
        let far = [[0.0, 0.0], [full[1] as f64, 0.0], [0.0, full[0] as f64], [full[1] as f64, full[0] as f64]].iter().map(|p| (p[0] - c[0]).hypot(p[1] - c[1])).fold(0.0, f64::max);
        let (r0, r1) = (a * r, (b * r).min(far));
        (r > 0.0 && r0 < r1).then_some(DetShape::Ring { c, r0, r1 })
    }
}

/// A ring's range as text: in mrad when `mrad_per_px` is known, else in pattern pixels.
pub fn ring_text(r0: f64, r1: f64, mrad_per_px: Option<f64>) -> String {
    match mrad_per_px {
        Some(k) if r0 > 0.0 => format!("{:.0}–{:.0} mrad", r0 * k, r1 * k),
        Some(k) => format!("0–{:.1} mrad", r1 * k),
        None if r0 > 0.0 => format!("{r0:.1}–{r1:.1} px"),
        None => format!("0–{r1:.1} px"),
    }
}

/// The bright disc of the mean pattern `mean` (patterns `det` binned `bin`): its centre and
/// radius in full pattern pixels. When no disc is found, the pattern's middle and an eighth of
/// its size.
pub fn disc_on(mean: &[f32], det: [usize; 2], bin: usize) -> ([f64; 2], f64) {
    let (c, r) = bright_disc(mean, det).unwrap_or(([det[1] as f64 / 2.0, det[0] as f64 / 2.0], (det[0].min(det[1]) as f64 / 8.0).max(2.0)));
    let b = bin.max(1) as f64;
    ([c[0] * b, c[1] * b], r.max(2.0) * b)
}

/// The preset on the mean pattern's bright disc, or `None` if it would start beyond the pattern.
pub fn placed(preset: Preset, mean: &[f32], det: [usize; 2], bin: usize) -> Option<DetShape> {
    let (c, r) = disc_on(mean, det, bin);
    preset.shape(c, r, [det[0] * bin.max(1), det[1] * bin.max(1)])
}

/// The first detectors, BF and HAADF, on the mean pattern's bright disc, as their buttons place
/// them; ADF if HAADF would start beyond the pattern.
pub fn first_placed(mean: &[f32], det: [usize; 2], bin: usize) -> Vec<(Preset, DetShape)> {
    let (c, r) = disc_on(mean, det, bin);
    let full = [det[0] * bin.max(1), det[1] * bin.max(1)];
    [&[Preset::Bf][..], &[Preset::Haadf, Preset::Adf][..]].iter().filter_map(|pr| pr.iter().find_map(|&p| p.shape(c, r, full).map(|s| (p, s)))).collect()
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
        let d = first_placed(&mean, det, 2);
        let DetShape::Ring { c, r0, r1 } = d[0].1 else { panic!() };
        // In full pattern pixels: twice the binned ones. The faint background pulls the centre of
        // mass a little toward the middle.
        assert!((c[0] - 50.0).abs() < 4.0 && (c[1] - 30.0).abs() < 4.0, "{c:?}");
        assert!(r0 == 0.0 && (r1 - 10.0).abs() < 1.0, "{r1}");
        assert!(matches!(d[1].1, DetShape::Ring { r0, .. } if r0 > r1));
        assert_eq!((d[0].0, d[1].0), (Preset::Bf, Preset::Haadf));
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
        let (c, r) = bright_disc(&mean, det).unwrap();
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
    }

    #[test]
    fn detectors_collect_the_pixels_inside_and_leave_masked_ones_out() {
        let det = [10, 10];
        let rect = DetShape::Region(RegionKind::Rect, vec![[2.0, 3.0], [5.0, 5.0]]);
        // Pixel centres from 2.5 to 4.5 across, 3.5 and 4.5 down: 3 x 2.
        assert_eq!(rect.pixels(det, 1, None).pixels.len(), 6);
        let mut mask = vec![false; 100];
        mask[3 * 10 + 2] = true;
        assert_eq!(rect.pixels(det, 1, Some(&mask)).pixels.len(), 5);
        // Binned 2 x 2, the same rectangle covers fewer, larger pixels.
        let disc = DetShape::Ring { c: [10.0, 10.0], r0: 0.0, r1: 4.0 };
        assert_eq!(disc.pixels([10, 10], 2, None), Detector::ring([10, 10], 5.0, 5.0, 0.0, 2.0));
        // A triangle's pixels are those whose centres are inside it.
        let tri = DetShape::Region(RegionKind::Polygon, vec![[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]]);
        let n = tri.pixels(det, 1, None).pixels.len();
        assert!(n > 20 && n < 40, "{n}");
    }
}
