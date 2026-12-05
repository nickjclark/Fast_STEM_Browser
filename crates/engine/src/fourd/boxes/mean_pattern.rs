//! The mean pattern box: the patterns of a scan, or of an area of it, added up into one, the
//! pixels left out filled from their kept neighbours.

use std::sync::Arc;

use super::detector::data_of;
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, In, InputDef, Job, Made, OutputDef, Part, Shape, Values};
use crate::filters::{FilterError, ImageInfo, Kind, ParamDef, Params, Quality, Value};
use crate::ResultId;

/// The mean of the patterns over a rectangle of scan positions, or over every position.
pub struct MeanPattern;

impl MeanPattern {
    pub const SCAN: &'static str = "scan";
    pub const IMAGE: &'static str = "image";
    pub const AREA: usize = 0;

    /// The area as scan rows and columns, `[row0, col0, row1, col1]`, held to the scan; None for
    /// every position.
    fn area(v: &Params, scan: [usize; 2]) -> Option<[usize; 4]> {
        let Some(Value::Weights(p)) = v.get(Self::AREA) else { return None };
        if p.len() < 4 || p.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let at = |lo: f64, hi: f64, n: usize| (lo.min(hi).floor().max(0.0) as usize).min(n)..(lo.max(hi).ceil().max(0.0) as usize).min(n);
        let (cols, rows) = (at(p[0], p[2], scan[1]), at(p[1], p[3], scan[0]));
        Some([rows.start, cols.start, rows.end, cols.end])
    }

    /// The pattern's image: its size at the finest copy there is, its pixel size, and how many of
    /// those pixels each of this copy's stands for.
    fn info(det: [usize; 2], step: Option<(f64, String)>) -> ImageInfo {
        let (scale, unit) = step.map_or((None, String::new()), |(s, u)| (Some(s), u));
        ImageInfo { w: det[1], h: det[0], scale, unit, channels: vec!["Mean pattern".to_string()], channel: 0, timing: Default::default() }
    }
}

/// The last area's sums of the patterns, so that an area dragged out adds only what it gains.
struct Last {
    held: ResultId,
    area: [usize; 4],
    sums: Arc<Vec<f64>>,
}

impl BoxDef for MeanPattern {
    fn id(&self) -> &'static str {
        "mean_pattern"
    }
    fn name(&self) -> &'static str {
        "Mean pattern"
    }
    fn group(&self) -> &'static str {
        "4D"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SCAN, name: "4D scan", kind: DataKind::FourD, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::IMAGE.to_string(), name: "Pattern".to_string(), kind: DataKind::Image }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![ParamDef { label: "Area", kind: Kind::Points, default: Value::Weights(Vec::new()), show_if: None }]
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::FourD { det, det_step, .. }) => Shape::Image { info: Self::info(*det, det_step.clone()), frames: 1, values: Values::counts() },
            _ => Shape::Unknown(DataKind::Image),
        }]
    }

    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(In::One(Data::FourD(scan))) = job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if !job.wanted.first().copied().unwrap_or(false) {
            return Ok(vec![None]);
        }
        job.stop.check()?;
        let (held, mask, full_size) = data_of(scan, job.pass);
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let mean: Vec<f32> = match Self::area(job.v, held.scan) {
            // Every position: the mean the patterns were held with.
            None => held.mean.clone(),
            Some(area) => {
                let count = (area[2] - area[0]) * (area[3] - area[1]);
                if count == 0 {
                    return Err(FilterError::Msg("No positions".into()));
                }
                let sums: Arc<Vec<f64>> = if full_size {
                    Arc::new(held.patterns_sum_while(area, job.stop).map_err(failed)?)
                } else {
                    let last = job.kept.get::<Last>();
                    let from = last.as_ref().filter(|l| l.held == held.id()).map(|l| (l.area, l.sums.as_slice()));
                    let sums = Arc::new(held.patterns_sum(area, from));
                    job.kept.put(8 * sums.len() as u64, Last { held: held.id(), area, sums: sums.clone() });
                    sums
                };
                sums.iter().map(|s| (*s / count as f64) as f32).collect()
            }
        };
        // The pixels left out are filled from their kept neighbours: what is made from the
        // pattern (its profiles) does not see them.
        let mean = crate::fourd::mask::mean_without(&mean, held.det, mask);
        job.stop.check()?;
        // Its size is that of the finest copy the scan has, as its shape says; this copy's pixels
        // stand for as many of those as it is binned further.
        let finest = scan.full.as_ref().unwrap_or(&scan.held);
        let step = scan.cube.det_step.as_ref().map(|s| (s.size * finest.bin as f64, s.unit.clone()));
        let info = Self::info(finest.det, step);
        let by = (finest.det[1] / held.det[1].max(1)).max(1);
        let part = Part { rect: [0, 0, info.w, info.h], step: by };
        let made = Image { data: mean.into(), w: held.det[1], h: held.det[0], frames: 1, part, info: Arc::new(info), values: Values::counts() };
        Ok(vec![Some(Data::Image(made))])
    }

    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        match v.get(Self::AREA) {
            Some(Value::Weights(p)) if p.len() >= 4 => "Area".to_string(),
            _ => "Every position".to_string(),
        }
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
    fn quick_differs(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use crate::graph::Scan;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU32;

    use super::*;
    use crate::fourd::boxes::made_up::{read_scan, tiny_file};
    use crate::graph::{Boxes, Pass, Slot, Wired};
    use crate::filters::{NoChannels, Stop};

    fn run_on(scan: &Scan, area: &[f64], pass: Pass, kept: &Slot) -> Image {
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let v = vec![Value::Weights(area.to_vec())];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let made = MeanPattern.run(&Job { inputs: &wired, v: &v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept, room: &|_| true }, &mut |_, _| {}).unwrap();
        match made.into_iter().next().flatten() {
            Some(Data::Image(i)) => i,
            _ => panic!("no image"),
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn every_position_is_the_held_mean_and_an_area_is_its_own_mean() {
        let path = tiny_file("mean");
        let scan = read_scan(&path);
        let held = scan.held.clone();
        let kept = Slot::default();
        let whole = run_on(&scan, &[], Pass::Full, &kept);
        assert_eq!((whole.w, whole.h, whole.info.w, whole.part.step), (16, 16, 16, 1));
        // The hot pixel the scan leaves out is filled from its neighbours.
        let mask = scan.left_out.as_ref().map(|m| m.as_slice());
        let filled = |v: Vec<f32>| crate::fourd::mask::mean_without(&v, held.det, mask);
        assert_eq!(bits(&whole.data), bits(&filled(held.mean.clone())));
        assert!(whole.data[3 * 16 + 2] < 100.0 && held.mean[3 * 16 + 2] > 1e4);
        // An area of 3 x 2 positions: the sum of those patterns over their count.
        let want = |held: &Held, r: [usize; 4]| filled(held.patterns_sum_while(r, &Stop::never()).unwrap().iter().map(|s| (*s / 6.0) as f32).collect::<Vec<_>>());
        use crate::fourd::Held;
        let area = run_on(&scan, &[1.0, 2.0, 4.0, 4.0], Pass::Quick, &kept);
        assert_eq!(bits(&area.data), bits(&want(&held, [2, 1, 4, 4])));
        // Dragged on: only what it gains is added, and it comes to the same.
        assert!(kept.bytes() > 0);
        let moved = run_on(&scan, &[1.0, 2.0, 5.0, 4.0], Pass::Quick, &kept);
        let fresh = run_on(&scan, &[1.0, 2.0, 5.0, 4.0], Pass::Quick, &Slot::default());
        assert_eq!(bits(&moved.data), bits(&fresh.data));
        // Corners in either order; the full pass agrees.
        let flipped = run_on(&scan, &[4.0, 4.0, 1.0, 2.0], Pass::Full, &kept);
        assert_eq!(bits(&flipped.data), bits(&area.data));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn binned_patterns_say_how_many_pixels_each_stands_for() {
        let path = tiny_file("meanbin");
        let one = read_scan(&path);
        let raw = one.held.clone();
        let binned = Arc::new(raw.binned(2));
        let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out: None, left_out_full: None, ..one };
        let quick = run_on(&scan, &[], Pass::Quick, &Slot::default());
        assert_eq!((quick.w, quick.info.w, quick.part.step, quick.part.rect), (8, 16, 2, [0, 0, 16, 16]));
        assert_eq!(bits(&quick.data), bits(&binned.mean));
        let full = run_on(&scan, &[], Pass::Full, &Slot::default());
        assert_eq!((full.w, full.part.step), (16, 1));
        assert_eq!(bits(&full.data), bits(&raw.mean));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn its_names_and_settings() {
        let b = Boxes::builtin().get("mean_pattern").expect("registered");
        assert_eq!((b.name(), b.group(), b.follows(), b.quick_differs()), ("Mean pattern", "4D", Some(0), true));
        assert_eq!(b.outputs(&Vec::new(), &[])[0].kind, DataKind::Image);
        assert_eq!(b.summary(&vec![Value::Weights(Vec::new())], &[]), "Every position");
        assert_eq!(b.summary(&vec![Value::Weights(vec![1.0, 1.0, 3.0, 3.0])], &[]), "Area");
        let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: None, det_step: Some((0.2, "mrad".into())), convergence: None, kv: None, quad: false }, v: Vec::new() }]];
        let Shape::Image { info, .. } = &b.shapes(&vec![Value::Weights(Vec::new())], &feed)[0] else { panic!("not an image") };
        assert_eq!((info.w, info.h, info.scale, info.unit.as_str()), (16, 16, Some(0.2), "mrad"));
    }
}
