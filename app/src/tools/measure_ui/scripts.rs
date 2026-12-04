//! The measurements' part of the dev build's checks: `--measure-demo`, and what the scripted check
//! of the layers reads and does (`graph/scripts.rs`). Kept here because it reads the
//! measurements' own state.

use super::*;

impl Measure {
    /// Test switch `--measure-demo` (dev build): one of each measurement on the image `s`, if it
    /// is the one on screen. Returns whether it was set up, and then the file and channel to put
    /// two spot marks on when `colours`.
    pub(crate) fn demo(&mut self, a: &Around, s: &Loaded, colours: bool) -> bool {
        let Some(image) = a.line.filter(|k| k.0 == s.key && k.1.start == Start::Channel(s.channel)) else { return false };
        let (w, h) = (s.meta.w as f64, s.meta.h as f64);
        let at = |x: f64, y: f64| [x * w, y * h];
        let item = |tool, pts: Vec<[f64; 2]>, width| Item { tool, pts, colour: None, width, result: None, other: None, fft: false, spans: Vec::new() };
        self.sets.insert(
            (image, ON_IMAGE),
            vec![
                item(Tool::Distance, vec![at(0.1, 0.1), at(0.35, 0.2)], 1),
                item(Tool::Angle, vec![at(0.15, 0.8), at(0.4, 0.8), at(0.25, 0.55)], 1),
                item(Tool::Profile, vec![at(0.5, 0.5), at(0.9, 0.62)], 5),
                item(Tool::Region(ShapeKind::Rect), vec![at(0.55, 0.1), at(0.85, 0.35)], 1),
            ]
            .into_iter()
            .take(if colours { 3 } else { 4 })
            .collect(),
        );
        self.chosen = Some(2);
        true
    }

    /// For the scripted check (dev build): each measurement of the image on screen, and its points.
    pub(crate) fn list(&self, a: &Around) -> Vec<(Tool, Vec<[f64; 2]>)> {
        self.measurements(a).iter().map(|it| (it.tool, it.pts.clone())).collect()
    }

    /// For the scripted check (dev build): each region's shape and how many pixels its statistics counted.
    pub(crate) fn region_counts(&self, a: &Around) -> Vec<(ShapeKind, Vec<[f64; 2]>, Option<u64>)> {
        self.measurements(a)
            .iter()
            .filter_map(|it| match (it.tool, &it.result) {
                (Tool::Region(k), Some((_, pts, _, Ok(Worked::Stats(st))))) if *pts == it.pts => Some((k, it.pts.clone(), Some(st.count))),
                (Tool::Region(k), _) => Some((k, it.pts.clone(), None)),
                _ => None,
            })
            .collect()
    }

}
