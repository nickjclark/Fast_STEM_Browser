//! The centre of mass and DPC boxes and the one that integrates them: a 4D scan's field of
//! pattern shifts, turned into the scan's axes, and the phase it is the gradient of.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::detector::{VirtualDetector, data_of, step_of, upper_first};
use super::upsample::{self, Up};
use super::{optics, reporting};
use crate::fourd::shapes::DetShape;
use crate::fourd::{Detector, Held, bright_disc, com};
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, In, InputDef, Job, Made, OutputDef, Part, Pass, Runs, Scan, Shape, Values};
use crate::filters::{FilterError, ImageInfo, Kind, ParamDef, Params, Quality, Shading, Unit, Value};
use crate::ResultId;

/// A scan's centre of mass (or DPC, by quadrants) over an area of the patterns, at each scan
/// position: X and Y turned into the scan's axes, their size, and their integral.
///
/// Upsample (2 or 4) gives them on a grid that many times finer than the scan: each bright-disc
/// pixel's image is moved back by its parallax shift before the weighted sums are made (see
/// `upsample`). It then runs in the background. ADF and HAADF lie outside the disc, where there
/// are no shifts: Upsample does nothing for them.
pub struct CentreOfMass {
    quadrants: bool,
}

impl CentreOfMass {
    pub const SCAN: &'static str = "scan";
    /// The places of its settings: the Area is a Virtual detector's Detector and Shape.
    pub const AREA: usize = VirtualDetector::DETECTOR;
    pub const SHAPE: usize = VirtualDetector::SHAPE;
    pub const TURN: usize = 2;
    pub const MIRROR: usize = 3;
    pub const UPSAMPLE: usize = 4;
    /// What the Area setting offers, in the places of the Virtual detector's list.
    pub const AREAS: &'static [&'static str] = &["Whole pattern", "BF", "ABF", "ADF", "HAADF", "Disc", "Ring", "Rectangle", "Polygon"];
    /// The keys of its outputs, in order.
    pub const OUTPUTS: [&'static str; 4] = ["x", "y", "size", "integrated"];

    pub fn centre() -> Self {
        CentreOfMass { quadrants: false }
    }
    pub fn dpc() -> Self {
        CentreOfMass { quadrants: true }
    }

    fn names(&self) -> [&'static str; 4] {
        ["X", "Y", "Size", if self.quadrants { "iDPC" } else { "iCoM" }]
    }

    /// What each output's numbers are: pattern pixels, X and Y either side of zero.
    fn values(&self, output: usize) -> Values {
        match output {
            0 | 1 => Values { unit: "px".into(), look: Shading::Signed(fsb_colormaps::Colormap::ICEBURN) },
            2 => Values { unit: "px".into(), look: Shading::Image },
            _ => Values::counts(),
        }
    }

    /// The turn the setting gives in degrees, NaN for Auto, and whether it mirrors.
    fn turn(v: &Params) -> (f64, bool) {
        (v.get(Self::TURN).map_or(f64::NAN, |v| v.num()), v.get(Self::MIRROR).is_some_and(|v| v.choice() & 1 == 1))
    }

    fn info(scan: [usize; 2], step: Option<(f64, String)>, name: &str) -> ImageInfo {
        VirtualDetector::info(scan, step, name)
    }

    /// The upsampling the settings give: 1 for ADF and HAADF, which lie outside the bright disc.
    pub fn upsampling(v: &Params) -> usize {
        if matches!(VirtualDetector::choice(v), 3 | 4) { 1 } else { upsample::factor(v, Self::UPSAMPLE) }
    }

    /// The area on patterns `held` (with `mask` left out), and the point the quadrants meet at.
    fn area_on(&self, shape: &Option<DetShape>, held: &Held, mask: Option<&[bool]>) -> (Detector, [f64; 2]) {
        let area = match shape {
            Some(s) => s.pixels(held.det, held.bin, mask),
            None => Detector { pixels: (0..(held.det[0] * held.det[1]) as u32).map(|p| (p, 1.0)).collect() }.without(mask),
        };
        // The quadrants meet at the area's centre if it is a ring, else at the bright disc's.
        let b = held.bin as f64;
        let centre = match shape {
            Some(DetShape::Ring { c, .. }) => [c[0] / b, c[1] / b],
            _ => bright_disc(&crate::fourd::mask::mean_without(&held.mean, held.det, mask), held.det).map_or([held.det[1] as f64 / 2.0, held.det[0] as f64 / 2.0], |(c, _)| c),
        };
        (area, centre)
    }

    /// The turn: as typed, else the one the 4D boxes share for the scan (see `optics`), else the
    /// least curl of the field (`x`, `y`, on a grid `size`).
    fn turn_for(job: &Job, scan: &Scan, full: bool, x: &[f32], y: &[f32], size: [usize; 2]) -> Result<(f64, bool), FilterError> {
        let (deg, mirror) = Self::turn(job.v);
        if !deg.is_nan() {
            return Ok((deg, mirror));
        }
        match reporting(job.progress, job.note, || optics::found(scan, full, false, job.stop)) {
            Ok((f, _)) => Ok(f.turn()),
            Err(_) if job.stop.stale() => Err(FilterError::Cancelled),
            Err(_) => Ok(com::best_turn(x, y, size)),
        }
    }

    /// The four outputs from a field (`x`, `y` on a grid `size`, `u` times finer than the scan),
    /// turned by `turn`: X, Y, their size, and their integral (on the finer grid, in the scan's
    /// pixels, so that it reads as the plain one); each made `grow` times bigger after.
    #[allow(clippy::too_many_arguments)]
    fn outputs_of(&self, job: &Job, scan: &Scan, x: &[f32], y: &[f32], size: [usize; 2], u: usize, turn: (f64, bool), grow: usize) -> Made {
        let (x, y) = com::turned(x, y, turn.0, turn.1);
        let names = self.names();
        let step = step_of(scan).map(|(s, unit)| (s / (u * grow) as f64, unit));
        let big = [size[0] * grow, size[1] * grow];
        let image = |o: usize, data: Vec<f32>| {
            let info = Self::info(big, step.clone(), names[o]);
            let (w, h) = (info.w, info.h);
            Some(Data::Image(Image { data: upsample::enlarged(&data, size, grow).into(), w, h, frames: 1, part: Part::whole(w, h, 1), info: Arc::new(info), values: self.values(o) }))
        };
        let want = |o: usize| job.wanted.get(o).copied().unwrap_or(false);
        let sz = want(2).then(|| x.iter().zip(&y).map(|(a, b)| a.hypot(*b)).collect::<Vec<f32>>());
        let integrated = want(3).then(|| {
            let k = 1.0 / u as f32;
            com::integrate(&x, &y, size).into_iter().map(|v| v * k).collect::<Vec<f32>>()
        });
        vec![want(0).then(|| image(0, x.clone())).flatten(), want(1).then(|| image(1, y.clone())).flatten(), sz.and_then(|d| image(2, d)), integrated.and_then(|d| image(3, d))]
    }

    /// The outputs upsampled `u` times: from the binned patterns first, handed over, then from the
    /// full-size ones. The note says how much of the area's counts were outside the bright disc,
    /// or why nothing was upsampled.
    fn run_upsampled(&self, job: &Job, scan: &Scan, shape: &Option<DetShape>, u: usize, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let passes: &[bool] = if upsample::two_passes(scan) { &[false, true] } else { &[true] };
        let mut made = Vec::new();
        for (i, &full) in passes.iter().enumerate() {
            job.stop.check()?;
            let (held, mask, _) = data_of(scan, if full { Pass::Full } else { Pass::Quick });
            let (area, centre) = self.area_on(shape, held, mask);
            let (w, b) = (held.det[1], held.bin as f64);
            let side = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
            let fx = |p: usize| if self.quadrants { side((p % w) as f64 + 0.5 - centre[0]) } else { ((p % w) as f64 + 0.5) * b };
            let fy = |p: usize| if self.quadrants { side((p / w) as f64 + 0.5 - centre[1]) } else { ((p / w) as f64 + 0.5) * b };
            let up = reporting(job.progress, job.note, || upsample::upsampled(scan, full, &area, Some((&fx, &fy)), u, job.stop)).map_err(failed)?;
            job.stop.check()?;
            let (outs, note) = match up {
                Up::Done(up, outside) => {
                    let [mut x, mut y] = up.com.expect("asked with moments");
                    centred(&mut x);
                    centred(&mut y);
                    let turn = Self::turn_for(job, scan, full, &x, &y, up.size)?;
                    if let Some(s) = job.slow {
                        s.lock().unwrap().values = vec![(Self::TURN, turn.0), (Self::MIRROR, turn.1 as u8 as f64)];
                    }
                    (self.outputs_of(job, scan, &x, &y, up.size, u, turn, 1), upsample::outside_note(outside).unwrap_or_default())
                }
                Up::Not(why) => {
                    let f = if self.quadrants { com::dpc_while(held, &area, centre, job.stop) } else { com::com_while(held, &area, job.stop) }.map_err(failed)?;
                    let turn = Self::turn_for(job, scan, full, &f.x, &f.y, held.scan)?;
                    if let Some(s) = job.slow {
                        s.lock().unwrap().values = vec![(Self::TURN, turn.0), (Self::MIRROR, turn.1 as u8 as f64)];
                    }
                    (self.outputs_of(job, scan, &f.x, &f.y, held.scan, 1, turn, u), why)
                }
            };
            if let Some(s) = job.slow {
                s.lock().unwrap().text = upper_first(&note);
            }
            job.progress.store(1000, Ordering::Relaxed);
            made = outs;
            if i + 1 < passes.len() {
                emit(made.clone(), Quality::Interim);
            }
        }
        Ok(made)
    }
}

/// A field less its mean, where it is known; 0 where it is not (no counts fell there).
fn centred(v: &mut [f32]) {
    let good: Vec<f64> = v.iter().filter(|a| a.is_finite()).map(|a| *a as f64).collect();
    let m = (good.iter().sum::<f64>() / good.len().max(1) as f64) as f32;
    for a in v.iter_mut() {
        *a = if a.is_finite() { *a - m } else { 0.0 };
    }
}

/// What the box keeps for itself: for the last patterns it worked on, the area and the three
/// sums made over it, so that a new turn only turns and integrates them again.
struct Kept {
    held: ResultId,
    area: Detector,
    centre: [u64; 2],
    field: Arc<com::Com>,
}

#[derive(Default)]
struct Last(Vec<Kept>);

impl Last {
    fn bytes(&self) -> u64 {
        self.0.iter().map(|k| 4 * 3 * k.field.x.len() as u64 + 8 * k.area.pixels.len() as u64).sum()
    }
}

impl BoxDef for CentreOfMass {
    fn id(&self) -> &'static str {
        if self.quadrants { "dpc" } else { "centre_of_mass" }
    }
    fn name(&self) -> &'static str {
        if self.quadrants { "DPC" } else { "Centre of mass" }
    }
    fn group(&self) -> &'static str {
        "4D"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SCAN, name: "4D scan", kind: DataKind::FourD, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        Self::OUTPUTS.iter().zip(self.names()).map(|(k, n)| OutputDef { key: k.to_string(), name: n.to_string(), kind: DataKind::Image }).collect()
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Area", kind: Kind::Choice(Self::AREAS), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Shape", kind: Kind::Points, default: Value::Weights(Vec::new()), show_if: None },
            ParamDef { label: "Turn", kind: Kind::Auto { min: 0.0, max: 360.0, log: false, int: false, unit: Unit::None }, default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Mirror", kind: Kind::Flags(&["Mirror"]), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Upsample", kind: Kind::Choice(upsample::CHOICES), default: Value::Choice(0), show_if: None },
        ]
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        let names = self.names();
        let u = Self::upsampling(v);
        (0..4)
            .map(|o| match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
                Some(Shape::FourD { scan, scan_step, .. }) => Shape::Image { info: Self::info([scan[0] * u, scan[1] * u], scan_step.clone().map(|(s, unit)| (s / u as f64, unit)), names[o]), frames: 1, values: self.values(o) },
                _ => Shape::Unknown(DataKind::Image),
            })
            .collect()
    }

    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(In::One(Data::FourD(scan))) = job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if !job.wanted.iter().any(|w| *w) {
            return Ok(vec![None; 4]);
        }
        job.stop.check()?;
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let shape = VirtualDetector::placed(job.v, scan)?;
        if let u @ 2.. = Self::upsampling(job.v) {
            return self.run_upsampled(job, scan, &shape, u, emit);
        }
        let (held, mask, full) = data_of(scan, job.pass);
        let (area, centre) = self.area_on(&shape, held, mask);
        let centre_bits = if self.quadrants { [centre[0].to_bits(), centre[1].to_bits()] } else { [0, 0] };
        let last = job.kept.get::<Last>();
        let field = match last.as_ref().and_then(|l| l.0.iter().find(|k| k.held == held.id() && k.area == area && k.centre == centre_bits)) {
            Some(k) => k.field.clone(),
            None => {
                let f = if self.quadrants { com::dpc_while(held, &area, centre, job.stop) } else { com::com_while(held, &area, job.stop) };
                let field = Arc::new(f.map_err(failed)?);
                let mut keep: Vec<Kept> = last.iter().flat_map(|l| l.0.iter()).filter(|k| k.held != held.id()).map(|k| Kept { held: k.held, area: k.area.clone(), centre: k.centre, field: k.field.clone() }).collect();
                keep.insert(0, Kept { held: held.id(), area, centre: centre_bits, field: field.clone() });
                keep.truncate(2);
                let last = Last(keep);
                job.kept.put(last.bytes(), last);
                field
            }
        };
        job.stop.check()?;
        // The turn: as typed, else the one the 4D boxes share for the scan (see `optics`), else
        // the least curl of this field.
        let (deg, mirror) = Self::turn(job.v);
        let (deg, flip) = if deg.is_nan() {
            match reporting(job.progress, job.note, || optics::found(scan, full, false, job.stop)) {
                Ok((f, _)) => f.turn(),
                Err(e) if job.stop.stale() => return Err(failed(e)),
                Err(_) => com::best_turn(&field.x, &field.y, held.scan),
            }
        } else {
            (deg, mirror)
        };
        if let Some(s) = job.slow {
            s.lock().unwrap().values = vec![(Self::TURN, deg), (Self::MIRROR, flip as u8 as f64)];
        }
        let (x, y) = com::turned(&field.x, &field.y, deg, flip);
        let step = step_of(scan);
        let names = self.names();
        let image = |o: usize, data: Vec<f32>| {
            let info = Self::info(held.scan, step.clone(), names[o]);
            let (w, h) = (info.w, info.h);
            Some(Data::Image(Image { data: data.into(), w, h, frames: 1, part: Part::whole(w, h, 1), info: Arc::new(info), values: self.values(o) }))
        };
        let want = |o: usize| job.wanted.get(o).copied().unwrap_or(false);
        let size = want(2).then(|| x.iter().zip(&y).map(|(a, b)| a.hypot(*b)).collect::<Vec<f32>>());
        let integrated = want(3).then(|| com::integrate(&x, &y, held.scan));
        job.progress.store(1000, Ordering::Relaxed);
        Ok(vec![want(0).then(|| image(0, x.clone())).flatten(), want(1).then(|| image(1, y.clone())).flatten(), size.and_then(|d| image(2, d)), integrated.and_then(|d| image(3, d))])
    }

    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        let area = Self::AREAS[VirtualDetector::choice(v).min(Self::AREAS.len() - 1)];
        let (deg, mirror) = Self::turn(v);
        let mut s = area.to_string();
        if !deg.is_nan() {
            s += &format!(", Turn {deg:.0}°");
            if mirror {
                s += ", Mirror";
            }
        }
        if let u @ 2.. = Self::upsampling(v) {
            s += &format!(", Upsample {u}");
        }
        s
    }
    /// Upsampled, in the background: the parallax alignment it needs takes seconds.
    fn runs(&self, v: &Params) -> Runs {
        if Self::upsampling(v) > 1 { Runs::Background } else { Runs::WithRequest }
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
    fn bar(&self) -> bool {
        true
    }
    fn quick_differs(&self) -> bool {
        true
    }
    /// A drawn area goes to the next scan as the detector does.
    fn carry(&self, from: &Params, to: &mut Params, inputs: &[Vec<Feed>]) -> bool {
        VirtualDetector.carry(from, to, inputs)
    }
}

/// The phase whose gradient is a field: the iDPC or iCoM image from X and Y.
pub struct Integrate;

impl Integrate {
    pub const X: &'static str = "x";
    pub const Y: &'static str = "y";
    pub const IMAGE: &'static str = "image";

    fn image_in<'a>(job: &'a Job, input: usize) -> Option<&'a Image> {
        match &job.inputs.get(input)?.first()?.data {
            In::One(Data::Image(i)) => Some(i),
            _ => None,
        }
    }
}

impl BoxDef for Integrate {
    fn id(&self) -> &'static str {
        "integrate"
    }
    fn name(&self) -> &'static str {
        "iDPC"
    }
    fn group(&self) -> &'static str {
        "Combine"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![
            InputDef { key: Self::X, name: "X", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() },
            InputDef { key: Self::Y, name: "Y", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() },
        ]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::IMAGE.to_string(), name: "Integrated".to_string(), kind: DataKind::Image }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::Image { info, .. }) => Shape::Image { info: info.clone(), frames: 1, values: Values::counts() },
            _ => Shape::Unknown(DataKind::Image),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let (Some(x), Some(y)) = (Self::image_in(job, 0), Self::image_in(job, 1)) else { return Err(FilterError::Msg("Not wired".into())) };
        if (x.info.w, x.info.h, x.w, x.h, x.part) != (y.info.w, y.info.h, y.w, y.h, y.part) {
            return Err(FilterError::Msg("sizes differ".into()));
        }
        job.stop.check()?;
        let data = com::integrate(&x.data, &y.data, [x.h, x.w]);
        job.stop.check()?;
        let made = Image { data: data.into(), w: x.w, h: x.h, frames: 1, part: x.part, info: x.info.clone(), values: Values::counts() };
        Ok(job.wanted.iter().map(|w| w.then(|| Data::Image(made.clone()))).collect())
    }
    fn summary(&self, _: &Params, _: &[Vec<Feed>]) -> String {
        String::new()
    }
    /// The whole field is needed: a reduced copy of it integrates to another image.
    fn full_only(&self, _: &Params) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU32;

    use super::*;
    use crate::fourd::boxes::made_up::{read_scan, tiny_file};
    use crate::graph::{Boxes, Pass, Scan, Slot, Wired};
    use crate::filters::{NoChannels, SlowReport, Stop};

    fn settings(area: usize, pts: &[f64], turn: f64, mirror: bool) -> Params {
        vec![Value::Choice(area), Value::Weights(pts.to_vec()), Value::Num(turn), Value::Choice(mirror as usize)]
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn run_on(def: &CentreOfMass, scan: &Scan, v: &Params, pass: Pass, kept: &Slot, report: Option<&Mutex<SlowReport>>) -> Vec<Vec<f32>> {
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let made = def.run(&Job { inputs: &wired, v, wanted: &[true; 4], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: report, channels: &NoChannels, kept, room: &|_| true }, &mut |_, _| {}).unwrap();
        made.into_iter()
            .map(|d| match d {
                Some(Data::Image(i)) => {
                    assert_eq!((i.w, i.h, i.info.w, i.info.h), (8, 8, 8, 8));
                    i.data.to_vec()
                }
                _ => panic!("no image"),
            })
            .collect()
    }

    /// What the maths makes of a field: turned, its size, and its integral.
    fn by_hand(c: &com::Com, deg: f64, flip: bool) -> Vec<Vec<f32>> {
        let (x, y) = com::turned(&c.x, &c.y, deg, flip);
        let size = x.iter().zip(&y).map(|(a, b)| a.hypot(*b)).collect();
        let int = com::integrate(&x, &y, [8, 8]);
        vec![x, y, size, int]
    }

    #[test]
    fn the_four_outputs_are_the_centre_of_mass_and_dpc_calls() {
        let path = tiny_file("com");
        let scan = read_scan(&path);
        let held = scan.held.clone();
        let all = Detector { pixels: (0..256u32).map(|p| (p, 1.0)).collect() };
        let ring = Detector::ring(held.det, 8.0, 8.0, 2.0, 6.0);
        for (def, quadrants) in [(CentreOfMass::centre(), false), (CentreOfMass::dpc(), true)] {
            let field = |d: &Detector, centre: [f64; 2]| if quadrants { com::dpc(&held, d, centre) } else { com::com(&held, d) };
            let disc = bright_disc(&held.mean, held.det).unwrap().0;
            // The whole pattern, the turn found and set by hand, and mirrored.
            let c = field(&all.clone().without(scan.left_out.as_ref().map(|m| m.as_slice())), disc);
            // Auto: the turn the 4D boxes share for the scan.
            let (deg, flip) = optics::found(&scan, false, false, &Stop::never()).unwrap().0.turn();
            let report = Mutex::new(SlowReport::default());
            let got = run_on(&def, &scan, &settings(0, &[], f64::NAN, false), Pass::Full, &Slot::default(), Some(&report));
            for (g, w) in got.iter().zip(by_hand(&c, deg, flip)) {
                assert_eq!(bits(g), bits(&w));
            }
            assert_eq!(report.lock().unwrap().values, vec![(CentreOfMass::TURN, deg), (CentreOfMass::MIRROR, flip as u8 as f64)]);
            for (turn, mirror) in [(30.0, false), (115.0, true)] {
                let got = run_on(&def, &scan, &settings(0, &[], turn, mirror), Pass::Full, &Slot::default(), None);
                for (g, w) in got.iter().zip(by_hand(&c, turn, mirror)) {
                    assert_eq!(bits(g), bits(&w));
                }
            }
            // A ring: the quadrants meet at its centre.
            let c = field(&ring, [8.0, 8.0]);
            let got = run_on(&def, &scan, &settings(6, &[8.0, 8.0, 2.0, 6.0], 10.0, false), Pass::Full, &Slot::default(), None);
            for (g, w) in got.iter().zip(by_hand(&c, 10.0, false)) {
                assert_eq!(bits(g), bits(&w));
            }
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_new_turn_reuses_the_sums_and_the_quick_pass_is_from_the_binned_patterns() {
        let path = tiny_file("comturn");
        let one = read_scan(&path);
        let raw = one.held.clone();
        let binned = Arc::new(raw.binned(2));
        let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out: None, left_out_full: None, ..one };
        let def = CentreOfMass::centre();
        let kept = Slot::default();
        let quick = run_on(&def, &scan, &settings(0, &[], 20.0, false), Pass::Quick, &kept, None);
        assert!(kept.bytes() > 0);
        let again = run_on(&def, &scan, &settings(0, &[], 50.0, false), Pass::Quick, &kept, None);
        let fresh = run_on(&def, &scan, &settings(0, &[], 50.0, false), Pass::Quick, &Slot::default(), None);
        assert_eq!(bits(&again[0]), bits(&fresh[0]));
        let all = Detector { pixels: (0..(binned.det[0] * binned.det[1]) as u32).map(|p| (p, 1.0)).collect() };
        assert_eq!(bits(&quick[0]), bits(&by_hand(&com::com(&binned, &all), 20.0, false)[0]));
        let full = run_on(&def, &scan, &settings(0, &[], 20.0, false), Pass::Full, &kept, None);
        let all = Detector { pixels: (0..256u32).map(|p| (p, 1.0)).collect() };
        assert_eq!(bits(&full[1]), bits(&by_hand(&com::com(&raw, &all), 20.0, false)[1]));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn integrating_two_images_is_the_integral_of_the_field() {
        let path = tiny_file("int");
        let scan = read_scan(&path);
        let def = CentreOfMass::centre();
        let out = run_on(&def, &scan, &settings(0, &[], 10.0, false), Pass::Full, &Slot::default(), None);
        let info = Arc::new(CentreOfMass::info([8, 8], None, "X"));
        let image = |d: &Vec<f32>| Data::Image(Image { data: d.clone().into(), w: 8, h: 8, frames: 1, part: Part::whole(8, 8, 1), info: info.clone(), values: Values::counts() });
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(image(&out[0])), v: &none }], vec![Wired { data: In::One(image(&out[1])), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let slot = Slot::default();
        let made = Integrate.run(&Job { inputs: &wired, v: &Vec::new(), wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &slot, room: &|_| true }, &mut |_, _| {}).unwrap();
        let Some(Some(Data::Image(i))) = made.into_iter().next() else { panic!("no image") };
        assert_eq!(bits(&i.data), bits(&out[3]));
        // A field of another size is refused.
        let small = Data::Image(Image { data: vec![0.0; 16].into(), w: 4, h: 4, frames: 1, part: Part::whole(4, 4, 1), info: Arc::new(CentreOfMass::info([4, 4], None, "X")), values: Values::counts() });
        let wired = vec![vec![Wired { data: In::One(image(&out[0])), v: &none }], vec![Wired { data: In::One(small), v: &none }]];
        let r = Integrate.run(&Job { inputs: &wired, v: &Vec::new(), wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &slot, room: &|_| true }, &mut |_, _| {});
        assert!(matches!(r, Err(FilterError::Msg(m)) if m == "sizes differ"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn their_names_outputs_and_settings() {
        let boxes = Boxes::builtin();
        let c = boxes.get("centre_of_mass").expect("registered");
        let d = boxes.get("dpc").expect("registered");
        let i = boxes.get("integrate").expect("registered");
        assert_eq!((c.name(), c.group(), c.follows(), c.main_input(), c.quick_differs(), c.default_output(&Vec::new())), ("Centre of mass", "4D", Some(0), None, true, 0));
        assert_eq!((d.name(), i.name(), i.group(), i.inputs()[0].kind, i.full_only(&Vec::new())), ("DPC", "iDPC", "Combine", DataKind::Image, true));
        let names = |b: &Arc<dyn BoxDef>| b.outputs(&Vec::new(), &[]).into_iter().map(|o| o.name).collect::<Vec<_>>();
        assert_eq!(names(&c), ["X", "Y", "Size", "iCoM"]);
        assert_eq!(names(&d), ["X", "Y", "Size", "iDPC"]);
        assert_eq!(c.summary(&settings(0, &[], f64::NAN, false), &[]), "Whole pattern");
        assert_eq!(c.summary(&settings(1, &[], 30.0, true), &[]), "BF, Turn 30°, Mirror");
        let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: Some((0.5, "nm".into())), det_step: None, convergence: None, kv: None, quad: false }, v: Vec::new() }]];
        let shapes = c.shapes(&settings(0, &[], f64::NAN, false), &feed);
        let Shape::Image { info, values, .. } = &shapes[0] else { panic!("not an image") };
        assert_eq!((info.w, info.scale, values.unit.as_str(), matches!(values.look, Shading::Signed(_))), (8, Some(0.5), "px", true));
        let Shape::Image { values, .. } = &shapes[3] else { panic!("not an image") };
        assert_eq!((values.unit.as_str(), values.look), ("", Shading::Image));
    }
}
