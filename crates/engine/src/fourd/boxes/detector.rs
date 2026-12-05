//! The virtual detector box: a 4D scan's image for a detector on the patterns.

use std::sync::Arc;

use super::reporting;
use super::upsample::{self, Up};
use crate::fourd::shapes::{DetShape, Preset, RegionKind, disc_on, ring_text};
use crate::fourd::{Detector, Held, bright_disc};
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, In, InputDef, Job, Made, OutputDef, Part, Pass, Runs, Scan, Shape, Values};
use crate::filters::{FilterError, ImageInfo, Kind, ParamDef, Params, Quality, Value};
use crate::ResultId;

/// A scan's image for a detector: the sum of the pattern pixels it covers, at each scan position.
///
/// Upsample (2 or 4) gives a detector inside the bright disc (BF, ABF, a disc or ring drawn there)
/// on a grid that many times finer than the scan, each pixel's image moved back by its parallax
/// shift (`upsample`). It then runs in the background. Sum, ADF and HAADF lie outside the disc,
/// where there are no shifts: Upsample does nothing for them.
///
/// Its Shape holds the detector's pattern pixels (full-size patterns, x then y): a disc's centre
/// and radius, a ring's centre and two radii, a rectangle's two corners, a polygon's corners. For
/// a preset (BF, ABF, ADF, HAADF) and for Sum it is empty: the preset is placed on the bright disc
/// of the scan's mean pattern each time, so carried to another scan it sits on that scan's disc.
pub struct VirtualDetector;

impl VirtualDetector {
    pub const SCAN: &'static str = "scan";
    pub const IMAGE: &'static str = "image";
    /// The places of its settings. Outside the engine they are read and written through `choice`,
    /// `points`, `set_choice` and `set_shape`.
    pub(crate) const DETECTOR: usize = 0;
    pub(crate) const SHAPE: usize = 1;
    pub const UPSAMPLE: usize = 2;
    /// What the Detector setting offers, in order.
    pub const DETECTORS: &'static [&'static str] = &["Sum", "BF", "ABF", "ADF", "HAADF", "Disc", "Ring", "Rectangle", "Polygon"];
    const DISC: usize = 5;
    const RING: usize = 6;
    const RECT: usize = 7;
    const POLYGON: usize = 8;

    /// The upsampling the settings give: 1 for Sum, ADF and HAADF, which lie outside the bright disc.
    pub fn upsampling(v: &Params) -> usize {
        if matches!(Self::choice(v), 0 | 3 | 4) { 1 } else { upsample::factor(v, Self::UPSAMPLE) }
    }

    /// The Upsample setting's choices.
    pub const UPSAMPLE_CHOICES: &'static [&'static str] = upsample::CHOICES;

    /// Sets the Upsample choice (an index into `UPSAMPLE_CHOICES`).
    pub fn set_upsample(v: &mut Params, choice: usize) {
        while v.len() <= Self::UPSAMPLE {
            v.push(Value::Choice(0));
        }
        v[Self::UPSAMPLE] = Value::Choice(choice);
    }

    /// Whether Upsample can do anything for the detector the settings choose.
    pub fn can_upsample(v: &Params) -> bool {
        !matches!(Self::choice(v), 0 | 3 | 4)
    }

    /// Which Detector choice is a ready-made one.
    pub fn preset(choice: usize) -> Option<Preset> {
        Some(match choice {
            1 => Preset::Bf,
            2 => Preset::Abf,
            3 => Preset::Adf,
            4 => Preset::Haadf,
            _ => return None,
        })
    }

    /// The Detector choice that is a ready-made one.
    pub fn choice_of_preset(p: Preset) -> usize {
        match p {
            Preset::Bf => 1,
            Preset::Abf => 2,
            Preset::Adf => 3,
            Preset::Haadf => 4,
        }
    }

    /// The Detector choice and the Shape setting that hold a drawn detector.
    pub fn settings_of(shape: &DetShape) -> (usize, Vec<f64>) {
        match shape {
            DetShape::Ring { c, r0, r1 } if *r0 <= 0.0 => (Self::DISC, vec![c[0], c[1], *r1]),
            DetShape::Ring { c, r0, r1 } => (Self::RING, vec![c[0], c[1], *r0, *r1]),
            DetShape::Region(RegionKind::Rect, pts) => (Self::RECT, pts.iter().flatten().copied().collect()),
            DetShape::Region(RegionKind::Polygon, pts) => (Self::POLYGON, pts.iter().flatten().copied().collect()),
        }
    }

    /// The drawn detector a Detector choice and Shape setting hold; None for Sum and the presets,
    /// and for a Shape too short to make that detector.
    pub fn drawn(choice: usize, pts: &[f64]) -> Option<DetShape> {
        if pts.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let corners = || pts.chunks_exact(2).map(|p| [p[0], p[1]]).collect::<Vec<_>>();
        match choice {
            Self::DISC if pts.len() >= 3 => Some(DetShape::Ring { c: [pts[0], pts[1]], r0: 0.0, r1: pts[pts.len() - 1] }),
            Self::RING if pts.len() >= 4 => Some(DetShape::Ring { c: [pts[0], pts[1]], r0: pts[2], r1: pts[3] }),
            Self::RECT if pts.len() >= 4 => Some(DetShape::Region(RegionKind::Rect, corners()[..2].to_vec())),
            Self::POLYGON if pts.len() >= 6 => Some(DetShape::Region(RegionKind::Polygon, corners())),
            _ => None,
        }
    }

    pub fn choice(v: &Params) -> usize {
        v.get(Self::DETECTOR).map_or(0, |v| v.choice()).min(Self::DETECTORS.len() - 1)
    }

    pub fn points(v: &Params) -> &[f64] {
        match v.get(Self::SHAPE) {
            Some(Value::Weights(w)) => w,
            _ => &[],
        }
    }

    /// Sets the Detector choice: Sum or a ready-made one, with no drawn shape.
    pub fn set_choice(v: &mut Params, choice: usize) {
        v[Self::DETECTOR] = Value::Choice(choice);
        v[Self::SHAPE] = Value::Weights(Vec::new());
    }

    /// Sets the settings to hold a drawn detector. Whether they changed.
    pub fn set_shape(v: &mut Params, shape: &DetShape) -> bool {
        let (choice, pts) = Self::settings_of(shape);
        let (kind, points) = (Value::Choice(choice), Value::Weights(pts));
        if v[Self::DETECTOR] == kind && v[Self::SHAPE] == points {
            return false;
        }
        v[Self::DETECTOR] = kind;
        v[Self::SHAPE] = points;
        true
    }

    /// The detector on the patterns of `scan` (its held mean pattern, the pixels left out filled,
    /// places a preset), or None for Sum, which is the whole pattern.
    pub fn placed(v: &Params, scan: &Scan) -> Result<Option<DetShape>, FilterError> {
        let choice = Self::choice(v);
        if choice == 0 {
            return Ok(None);
        }
        if let Some(p) = Self::preset(choice) {
            let held = &scan.held;
            let mean = scan.disc_mean();
            if bright_disc(&mean, held.det).is_none() {
                return Err(FilterError::Msg("No bright disc".into()));
            }
            let (c, r) = disc_on(&mean, held.det, held.bin);
            let full = [held.det[0] * held.bin, held.det[1] * held.bin];
            return p.shape(c, r, full).map(Some).ok_or_else(|| FilterError::Msg("Beyond the pattern".into()));
        }
        Self::drawn(choice, Self::points(v)).map(Some).ok_or_else(|| FilterError::Msg("No shape".into()))
    }

    /// The scan image's calibration, from what the scan knows of its step.
    pub(super) fn info(scan: [usize; 2], step: Option<(f64, String)>, name: &str) -> ImageInfo {
        let (scale, unit) = step.map_or((None, String::new()), |(s, u)| (Some(s), u));
        ImageInfo { w: scan[1], h: scan[0], scale, unit, channels: vec![name.to_string()], channel: 0, timing: Default::default() }
    }
}

/// The scan's step between positions, as the scan's output says it (`fourd::scan_step`).
pub(super) fn step_of(scan: &Scan) -> Option<(f64, String)> {
    crate::fourd::scan_step(&scan.cube, &scan.microscope)
}

/// What the box keeps for itself: for each of the patterns it has worked on (the binned ones and
/// the full-size ones), the last detector and its image, so that a detector moved a little reads
/// only the pixels it gains and loses; and the totals, once a big detector needed them.
#[derive(Default)]
struct Last(Vec<Made1>);

struct Made1 {
    held: ResultId,
    det: Detector,
    image: Arc<Vec<f32>>,
    totals: Option<Arc<Vec<f32>>>,
}

impl Last {
    fn of(&self, held: &Held) -> Option<&Made1> {
        self.0.iter().find(|m| m.held == held.id())
    }
    fn bytes(&self) -> u64 {
        self.0.iter().map(|m| 4 * (m.image.len() + m.totals.as_ref().map_or(0, |t| t.len())) as u64 + 8 * m.det.pixels.len() as u64).sum()
    }
}

/// What an upsampled detector keeps: for each of the patterns (the binned ones and the full-size
/// ones), the detector, the upsampling, and its image and note.
#[derive(Default)]
struct UpLast(Vec<(ResultId, Detector, usize, Arc<Vec<f32>>, String)>);

impl VirtualDetector {
    /// The detector's image upsampled `u` times: from the binned patterns first, handed over, then
    /// from the full-size ones. The note says how much of the detector was outside the bright
    /// disc, or why nothing was upsampled.
    fn run_upsampled(&self, job: &Job, scan: &Scan, shape: &DetShape, u: usize, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let passes: &[bool] = if upsample::two_passes(scan) { &[false, true] } else { &[true] };
        let name = Self::DETECTORS[Self::choice(job.v)];
        let step = step_of(scan).map(|(s, unit)| (s / u as f64, unit));
        let [h, w] = scan.held.scan;
        let info = Arc::new(Self::info([h * u, w * u], step, name));
        let mut last = job.kept.get::<UpLast>().map(|l| UpLast(l.0.clone())).unwrap_or_default();
        let mut made = Vec::new();
        for (i, &full) in passes.iter().enumerate() {
            job.stop.check()?;
            let (held, mask, _) = data_of(scan, if full { Pass::Full } else { Pass::Quick });
            let det = shape.pixels(held.det, held.bin, mask);
            let kept = last.0.iter().find(|k| k.0 == held.id() && k.1 == det && k.2 == u).map(|k| (k.3.clone(), k.4.clone()));
            let (image, note) = match kept {
                Some(k) => k,
                None => {
                    let up = reporting(job.progress, job.note, || upsample::upsampled(scan, full, &det, None, u, job.stop)).map_err(failed)?;
                    let (image, note) = match up {
                        Up::Done(up, outside) => (up.image, upsample::outside_note(outside).unwrap_or_default()),
                        Up::Not(why) => {
                            let plain = held.images_while(&[&det.pixels], job.stop).map_err(failed)?.remove(0);
                            (upsample::enlarged(&plain, held.scan, u), why)
                        }
                    };
                    let image = Arc::new(image);
                    last.0.retain(|k| k.0 != held.id());
                    last.0.insert(0, (held.id(), det, u, image.clone(), note.clone()));
                    last.0.truncate(2);
                    let bytes = last.0.iter().map(|k| 4 * k.3.len() as u64 + 8 * k.1.pixels.len() as u64).sum();
                    job.kept.put(bytes, UpLast(last.0.clone()));
                    (image, note)
                }
            };
            if let Some(s) = job.slow {
                s.lock().unwrap().text = upper_first(&note);
            }
            made = vec![Some(Data::Image(Image { data: image.to_vec().into(), w: info.w, h: info.h, frames: 1, part: Part::whole(info.w, info.h, 1), info: info.clone(), values: Values::counts() }))];
            if i + 1 < passes.len() {
                emit(made.clone(), Quality::Interim);
            }
        }
        Ok(made)
    }
}

/// A note's text with its first letter a capital.
pub(super) fn upper_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}

/// What the detector's image is made from: the patterns, and which of the scan's masks go with them.
pub(super) fn data_of(scan: &Scan, pass: Pass) -> (&Arc<Held>, Option<&[bool]>, bool) {
    match (&scan.full, pass) {
        (Some(full), Pass::Full) => (full, scan.left_out_full.as_ref().map(|m| m.as_slice()), true),
        _ => (&scan.held, scan.left_out.as_ref().map(|m| m.as_slice()), false),
    }
}

impl BoxDef for VirtualDetector {
    fn id(&self) -> &'static str {
        "virtual_detector"
    }
    fn name(&self) -> &'static str {
        "Virtual detector"
    }
    fn group(&self) -> &'static str {
        "4D"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SCAN, name: "4D scan", kind: DataKind::FourD, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::IMAGE.to_string(), name: "Image".to_string(), kind: DataKind::Image }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Detector", kind: Kind::Choice(Self::DETECTORS), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Shape", kind: Kind::Points, default: Value::Weights(Vec::new()), show_if: None },
            ParamDef { label: "Upsample", kind: Kind::Choice(upsample::CHOICES), default: Value::Choice(0), show_if: None },
        ]
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        let u = Self::upsampling(v);
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::FourD { scan, scan_step, .. }) => Shape::Image { info: Self::info([scan[0] * u, scan[1] * u], scan_step.clone().map(|(s, unit)| (s / u as f64, unit)), Self::DETECTORS[Self::choice(v)]), frames: 1, values: Values::counts() },
            _ => Shape::Unknown(DataKind::Image),
        }]
    }

    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(In::One(Data::FourD(scan))) = job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if !job.wanted.first().copied().unwrap_or(false) {
            return Ok(vec![None]);
        }
        job.stop.check()?;
        let shape = Self::placed(job.v, scan)?;
        if let (u @ 2.., Some(shape)) = (Self::upsampling(job.v), &shape) {
            return self.run_upsampled(job, scan, shape, u, emit);
        }
        let (held, mask, full_size) = data_of(scan, job.pass);
        let all = held.det[0] * held.det[1];
        let det = match &shape {
            Some(s) => s.pixels(held.det, held.bin, mask),
            None => Detector { pixels: (0..all as u32).map(|p| (p, 1.0)).collect() }.without(mask),
        };
        let last = job.kept.get::<Last>();
        let before = last.as_ref().and_then(|l| l.of(held));
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        // A detector over most of the pattern is quickest from the totals less what it leaves out.
        let wide = det.pixels.len() * 2 > all && det.pixels.iter().all(|(_, w)| *w == 1.0);
        let mut totals = before.and_then(|m| m.totals.clone());
        if wide && totals.is_none() {
            totals = Some(Arc::new(held.totals_while(job.stop).map_err(failed)?));
        }
        let image: Arc<Vec<f32>> = match before.filter(|m| m.det == det) {
            // The same detector on the same patterns: the image kept, as it is.
            Some(m) => m.image.clone(),
            None if full_size => {
                let img = if wide {
                    let totals = totals.as_ref().expect("totals were made");
                    if det.pixels.len() == all {
                        totals.to_vec()
                    } else {
                        let mut inside = vec![false; all];
                        for (p, _) in &det.pixels {
                            inside[*p as usize] = true;
                        }
                        let out: Vec<(u32, f32)> = (0..all as u32).filter(|p| !inside[*p as usize]).map(|p| (p, 1.0)).collect();
                        let left = held.images_while(&[&out], job.stop).map_err(failed)?.remove(0);
                        totals.iter().zip(&left).map(|(t, l)| t - l).collect()
                    }
                } else {
                    held.images_while(&[&det.pixels], job.stop).map_err(failed)?.remove(0)
                };
                Arc::new(img)
            }
            None => {
                let from = before.map(|m| (&m.det, m.image.as_slice()));
                Arc::new(held.image_of(&det, from, totals.as_ref().filter(|_| wide).map(|t| t.as_slice())))
            }
        };
        job.stop.check()?;
        // Keep it, and the other patterns' last one.
        let mut keep: Vec<Made1> = last.iter().flat_map(|l| l.0.iter()).filter(|m| m.held != held.id()).map(|m| Made1 { held: m.held, det: m.det.clone(), image: m.image.clone(), totals: m.totals.clone() }).collect();
        keep.insert(0, Made1 { held: held.id(), det, image: image.clone(), totals });
        keep.truncate(2);
        let last = Last(keep);
        job.kept.put(last.bytes(), last);
        let name = shape.as_ref().map_or("Sum", |_| Self::DETECTORS[Self::choice(job.v)]);
        let step = step_of(scan);
        let info = Self::info(scan.held.scan, step, name);
        let (w, h) = (info.w, info.h);
        let made = Image { data: image.to_vec().into(), w, h, frames: 1, part: Part::whole(w, h, 1), info: Arc::new(info), values: Values::counts() };
        Ok(vec![Some(Data::Image(made))])
    }

    fn summary(&self, v: &Params, inputs: &[Vec<Feed>]) -> String {
        let choice = Self::choice(v);
        let name = Self::DETECTORS[choice];
        let alpha = match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::FourD { convergence, .. }) => *convergence,
            _ => None,
        };
        let text = match (Self::preset(choice), Self::drawn(choice, Self::points(v))) {
            (Some(p), _) => alpha.map(|a| {
                let (r0, r1) = p.range();
                ring_text(r0, r1, Some(a))
            }),
            (_, Some(DetShape::Ring { r0, r1, .. })) => Some(ring_text(r0, r1, None)),
            _ => None,
        };
        let s = match text {
            Some(t) => format!("{name} {t}"),
            None => name.to_string(),
        };
        match Self::upsampling(v) {
            u @ 2.. => format!("{s}, Upsample {u}"),
            _ => s,
        }
    }
    /// Upsampled, in the background: the parallax alignment it needs takes seconds.
    fn runs(&self, v: &Params) -> Runs {
        if Self::upsampling(v) > 1 { Runs::Background } else { Runs::WithRequest }
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
    fn image_of(&self) -> Option<DataKind> {
        Some(DataKind::FourD)
    }
    fn bar(&self) -> bool {
        true
    }
    fn edit_label(&self) -> Option<&'static str> {
        Some("Edit detector")
    }
    fn quick_differs(&self) -> bool {
        true
    }
    /// A preset and Sum go to the next scan as they are, to be placed on its own disc. A drawn
    /// detector goes if it lies on the next scan's patterns, and otherwise becomes Sum.
    fn carry(&self, _from: &Params, to: &mut Params, inputs: &[Vec<Feed>]) -> bool {
        let choice = Self::choice(to);
        if choice == 0 || Self::preset(choice).is_some() {
            return false;
        }
        let fits = match (inputs.first().and_then(|w| w.first()).map(|f| &f.shape), Self::drawn(choice, Self::points(to))) {
            (Some(Shape::FourD { det, .. }), Some(DetShape::Ring { c, r1, .. })) => c[0] - r1 >= 0.0 && c[1] - r1 >= 0.0 && c[0] + r1 <= det[1] as f64 && c[1] + r1 <= det[0] as f64,
            (Some(Shape::FourD { det, .. }), Some(DetShape::Region(_, pts))) => pts.iter().all(|p| p[0] >= 0.0 && p[1] >= 0.0 && p[0] <= det[1] as f64 && p[1] <= det[0] as f64),
            _ => false,
        };
        if !fits {
            to[Self::DETECTOR] = Value::Choice(0);
            to[Self::SHAPE] = Value::Weights(Vec::new());
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32};

    use super::*;
    use crate::graph::{Boxes, FileId, Files, OnDisk, Read, Slot, Wired};
    use crate::filters::{NoChannels, Stop};

    /// A Merlin file of an 8 x 8 scan of 16 x 16 patterns, each a bright disc of radius 4 at the
    /// middle on a faint background.
    fn tiny_file(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("stem_detector_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scan.mib");
        let mut bytes = Vec::new();
        for f in 0..64u32 {
            let mut h = format!("MQ1,{:06},00064,01,0016,0016,U16,   1x1", f + 1).into_bytes();
            h.resize(64, b' ');
            bytes.extend(h);
            for p in 0..256u32 {
                let (x, y) = ((p % 16) as f64 + 0.5, (p / 16) as f64 + 0.5);
                let v: u16 = if (x - 8.0).hypot(y - 8.0) < 4.0 { 1000 + (f % 7) as u16 * 10 } else { 5 + ((p + f) % 3) as u16 };
                bytes.extend(v.to_be_bytes());
            }
        }
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn read_scan(path: &std::path::Path) -> Scan {
        let file = FileId { key: 1, path: path.to_path_buf(), version: 0 };
        OnDisk::new().scan(&file, "4D scan", &Read::new(Arc::new(AtomicBool::new(false)), 64)).unwrap()
    }

    fn settings(choice: usize, pts: &[f64]) -> Params {
        vec![Value::Choice(choice), Value::Weights(pts.to_vec())]
    }

    fn run_on(scan: &Scan, v: &Params, pass: Pass, kept: &Slot) -> Result<Vec<f32>, FilterError> {
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let made = VirtualDetector.run(&Job { inputs: &wired, v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept, room: &|_| true }, &mut |_, _| {})?;
        match made.into_iter().next().flatten() {
            Some(Data::Image(i)) => {
                assert_eq!((i.w, i.h, i.info.w, i.info.h), (8, 8, 8, 8));
                Ok(i.data.to_vec())
            }
            _ => panic!("no image"),
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn sum_and_a_preset_are_the_maths_images() {
        let path = tiny_file("images");
        let scan = read_scan(&path);
        let held = scan.held.clone();
        // Sum: the totals.
        let sum = run_on(&scan, &settings(0, &[]), Pass::Full, &Slot::default()).unwrap();
        assert_eq!(bits(&sum), bits(&held.totals()));
        // BF: the ring placed on the bright disc, summed by the same call.
        let (c, r) = disc_on(&held.mean, held.det, held.bin);
        let Some(DetShape::Ring { c, r0, r1 }) = Preset::Bf.shape(c, r, [16, 16]) else { panic!("no ring") };
        let want = held.images(&[Detector::ring(held.det, c[0], c[1], r0, r1)]).remove(0);
        let bf = run_on(&scan, &settings(1, &[]), Pass::Full, &Slot::default()).unwrap();
        assert_eq!(bits(&bf), bits(&want));
        assert!(bf.iter().zip(&sum).all(|(a, b)| a < b));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_detector_moved_through_the_slot_is_the_one_made_from_scratch() {
        let path = tiny_file("drag");
        let scan = read_scan(&path);
        let kept = Slot::default();
        run_on(&scan, &settings(5, &[8.0, 8.0, 3.0]), Pass::Quick, &kept).unwrap();
        assert!(kept.bytes() > 0);
        let moved = run_on(&scan, &settings(5, &[9.0, 8.0, 3.0]), Pass::Quick, &kept).unwrap();
        let fresh = run_on(&scan, &settings(5, &[9.0, 8.0, 3.0]), Pass::Quick, &Slot::default()).unwrap();
        assert_eq!(bits(&moved), bits(&fresh));
        // Another shape, then a ring, through the same slot.
        let ring = run_on(&scan, &settings(6, &[8.0, 8.0, 2.0, 6.0]), Pass::Full, &kept).unwrap();
        assert_eq!(bits(&ring), bits(&run_on(&scan, &settings(6, &[8.0, 8.0, 2.0, 6.0]), Pass::Full, &Slot::default()).unwrap()));
        // The same detector again gives the same image.
        assert_eq!(bits(&run_on(&scan, &settings(6, &[8.0, 8.0, 2.0, 6.0]), Pass::Full, &kept).unwrap()), bits(&ring));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn quick_is_from_the_binned_patterns_and_full_from_the_full_size_ones() {
        let path = tiny_file("binned");
        let one = read_scan(&path);
        let raw = one.held.clone();
        let binned = Arc::new(raw.binned(2));
        let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out: None, left_out_full: None, ..one };
        let kept = Slot::default();
        for (choice, pts) in [(5usize, vec![8.0, 8.0, 5.0]), (6, vec![8.0, 8.0, 2.0, 6.0]), (7, vec![1.0, 1.0, 15.0, 15.0]), (8, vec![2.0, 2.0, 14.0, 3.0, 8.0, 13.0])] {
            let v = settings(choice, &pts);
            let shape = VirtualDetector::drawn(choice, &pts).unwrap();
            let quick = run_on(&scan, &v, Pass::Quick, &kept).unwrap();
            assert_eq!(bits(&quick), bits(&binned.images(&[shape.pixels(binned.det, binned.bin, None)]).remove(0)), "quick {choice}");
            let full = run_on(&scan, &v, Pass::Full, &kept).unwrap();
            assert_eq!(bits(&full), bits(&raw.images(&[shape.pixels(raw.det, raw.bin, None)]).remove(0)), "full {choice}");
        }
        // Sum, and a detector over most of the pattern, at full size, from the totals.
        let sum = run_on(&scan, &settings(0, &[]), Pass::Full, &kept).unwrap();
        assert_eq!(bits(&sum), bits(&raw.totals()));
        let sum = run_on(&scan, &settings(0, &[]), Pass::Quick, &kept).unwrap();
        assert_eq!(bits(&sum), bits(&binned.totals()));
        // A preset is placed on each pattern's own disc.
        let bf = run_on(&scan, &settings(1, &[]), Pass::Quick, &kept).unwrap();
        let (c, r) = disc_on(&binned.mean, binned.det, binned.bin);
        let Some(DetShape::Ring { c, r0, r1 }) = Preset::Bf.shape(c, r, [16, 16]) else { panic!("no ring") };
        assert_eq!(bits(&bf), bits(&binned.images(&[Detector::ring(binned.det, c[0] / 2.0, c[1] / 2.0, r0 / 2.0, r1 / 2.0)]).remove(0)));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn the_scan_step_in_the_record_beside_the_file_is_the_images_scale() {
        // A Merlin file says nothing of its scan step; Diamond's ePSIC record beside it does.
        let path = tiny_file("record");
        let f = rust_hdf5::H5File::create(path.with_file_name("scan.hdf")).unwrap();
        let g = f.create_group("metadata").unwrap();
        g.new_dataset::<f64>().shape([1]).create("step_size(m)").unwrap().write_raw(&[4e-11f64]).unwrap();
        g.new_dataset::<f64>().shape([1]).create("convergence_semi-angle(rad)").unwrap().write_raw(&[0.03174f64]).unwrap();
        f.close().unwrap();
        let file = FileId { key: 1, path: path.clone(), version: 0 };
        let step = |disk: &OnDisk| match &disk.outputs(&file)[0].1 {
            Shape::FourD { scan_step, convergence, .. } => (scan_step.clone(), *convergence),
            _ => panic!("not a scan"),
        };
        let near = |a: Option<(f64, String)>, nm: f64| a.is_some_and(|(s, u)| (s - nm).abs() < 1e-9 && u == "nm");
        // The scan as the graph knows it, the image made from it, and the rough first picture.
        let (s, alpha) = step(&OnDisk::new());
        assert!(near(s.clone(), 0.04), "{s:?}");
        assert!(alpha.is_some_and(|a| (a - 31.74).abs() < 1e-9));
        let b = Boxes::builtin().get("virtual_detector").unwrap();
        let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: s, det_step: None, convergence: alpha, kv: None, quad: false }, v: Vec::new() }]];
        let Shape::Image { info, .. } = &b.shapes(&settings(0, &[]), &feed)[0] else { panic!("not an image") };
        assert!(near(info.scale.map(|s| (s, info.unit.clone())), 0.04));
        assert!(near(step_of(&read_scan(&path)), 0.04));
        let first = crate::reader::open(&path, 0).unwrap();
        assert!(near(first.scale.map(|s| (s, first.unit.clone())), 0.04));
        // A size set by hand is put over it, in the graph and the image made alike.
        let mut disk = OnDisk::new();
        disk.set_pixel_size(&path, 0.05, (8, 8));
        assert!(near(step(&disk).0, 0.05));
        let by_hand = disk.scan(&file, "4D scan", &Read::new(Arc::new(AtomicBool::new(false)), 64)).unwrap();
        assert!(near(step_of(&by_hand), 0.05));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_detector_that_cannot_be_placed_says_why() {
        let path = tiny_file("why");
        let scan = read_scan(&path);
        assert!(matches!(run_on(&scan, &settings(7, &[]), Pass::Full, &Slot::default()), Err(FilterError::Msg(m)) if m == "No shape"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn its_settings_summary_and_carrying() {
        let b = Boxes::builtin().get("virtual_detector").expect("registered");
        assert_eq!((b.name(), b.group(), b.follows(), b.main_input(), b.quick_differs()), ("Virtual detector", "4D", Some(0), None, true));
        let outs = b.outputs(&settings(0, &[]), &[]);
        assert_eq!((outs[0].key.as_str(), outs[0].kind), ("image", DataKind::Image));
        assert_eq!(b.inputs()[0].kind, DataKind::FourD);
        let feed = |convergence| vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: Some((0.5, "nm".into())), det_step: None, convergence, kv: None, quad: false }, v: Vec::new() }]];
        assert_eq!(b.summary(&settings(0, &[]), &feed(None)), "Sum");
        assert_eq!(b.summary(&settings(1, &[]), &feed(Some(31.7))), "BF 0–31.7 mrad");
        assert_eq!(b.summary(&settings(4, &[]), &feed(Some(10.0))), "HAADF 30–60 mrad");
        assert_eq!(b.summary(&settings(1, &[]), &feed(None)), "BF");
        let Shape::Image { info, frames, .. } = &b.shapes(&settings(0, &[]), &feed(None))[0] else { panic!("not an image") };
        assert_eq!((info.w, info.h, info.scale, info.unit.as_str(), *frames), (8, 8, Some(0.5), "nm", 1));
        // What a drawn detector is written as, and read back.
        for shape in [DetShape::Ring { c: [8.0, 7.0], r0: 0.0, r1: 3.0 }, DetShape::Ring { c: [8.0, 7.0], r0: 2.0, r1: 3.0 }, DetShape::Region(RegionKind::Rect, vec![[1.0, 2.0], [5.0, 6.0]]), DetShape::Region(RegionKind::Polygon, vec![[1.0, 2.0], [5.0, 6.0], [2.0, 9.0]])] {
            let (choice, pts) = VirtualDetector::settings_of(&shape);
            assert_eq!(VirtualDetector::drawn(choice, &pts), Some(shape.clone()));
            assert_eq!(VirtualDetector::DETECTORS[choice], shape.name());
            let mut v = settings(0, &[]);
            assert!(VirtualDetector::set_shape(&mut v, &shape));
            assert_eq!((VirtualDetector::choice(&v), VirtualDetector::points(&v)), (choice, pts.as_slice()));
            assert!(!VirtualDetector::set_shape(&mut v, &shape), "the same shape again is no change");
        }
        // A ready-made one leaves no drawn shape.
        let mut v = settings(5, &[8.0, 8.0, 3.0]);
        VirtualDetector::set_choice(&mut v, 3);
        assert_eq!((VirtualDetector::choice(&v), VirtualDetector::points(&v)), (3, &[][..]));
        // Carried: a preset stays; a drawn detector that lies on the patterns stays, else Sum.
        let mut to = settings(2, &[]);
        assert!(!b.carry(&settings(2, &[]), &mut to, &feed(None)));
        assert_eq!(to[0].choice(), 2);
        let mut to = settings(7, &[1.0, 1.0, 5.0, 5.0]);
        b.carry(&to.clone(), &mut to, &feed(None));
        assert_eq!(to[0].choice(), 7);
        let mut to = settings(7, &[1.0, 1.0, 50.0, 5.0]);
        b.carry(&to.clone(), &mut to, &feed(None));
        assert_eq!((to[0].choice(), to[1].clone()), (0, Value::Weights(Vec::new())));
    }
}
