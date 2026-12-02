//! The measurements' part of the dev build's checks: `--measure-demo`, and what the scripted check
//! of the layers reads and does (`filters/scripts.rs`). Kept here because it reads the
//! measurements' own state.

use super::*;

impl App {
    /// Test switch `--measure-demo` (dev build): one of each measurement on the first image shown.
    pub(crate) fn measure_demo_step(&mut self) {
        if !(self.args.dev.measure_demo || self.args.dev.colour_demo) {
            return;
        }
        let Some(s) = self.shown.clone() else { return };
        let Some(image) = self.measure_image().filter(|k| k.0 == s.key && k.1.start == Start::Channel(s.channel)) else { return };
        let colours = self.args.dev.colour_demo;
        self.args.dev.measure_demo = false;
        self.args.dev.colour_demo = false;
        let (w, h) = (s.meta.w as f64, s.meta.h as f64);
        let at = |x: f64, y: f64| [x * w, y * h];
        let item = |tool, pts: Vec<[f64; 2]>, width| Item { tool, pts, colour: None, width, result: None, other: None, fft: false, spans: Vec::new() };
        self.measure.sets.insert(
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
        if colours {
            self.marks.add((s.key, s.channel), [0.081, 0.012]);
            self.marks.add((s.key, s.channel), [0.036, -0.074]);
        }
        self.measure.chosen = Some(2);
    }

    /// For the scripted check (dev build): each measurement of the image on screen, and its points.
    pub(crate) fn measure_list(&self) -> Vec<(Tool, Vec<[f64; 2]>)> {
        self.measurements().iter().map(|it| (it.tool, it.pts.clone())).collect()
    }

    /// For the scripted check (dev build): each region's shape and how many pixels its statistics counted.
    pub(crate) fn measure_region_counts(&self) -> Vec<(ShapeKind, Vec<[f64; 2]>, Option<u64>)> {
        self.measurements()
            .iter()
            .filter_map(|it| match (it.tool, &it.result) {
                (Tool::Region(k), Some((_, pts, _, Ok(Worked::Stats(st))))) if *pts == it.pts => Some((k, it.pts.clone(), Some(st.count))),
                (Tool::Region(k), _) => Some((k, it.pts.clone(), None)),
                _ => None,
            })
            .collect()
    }

    /// For the scripted check (dev build): start from no measurements on this image.
    pub(crate) fn measure_clear_for_script(&mut self) {
        self.measure_clear();
    }
}
