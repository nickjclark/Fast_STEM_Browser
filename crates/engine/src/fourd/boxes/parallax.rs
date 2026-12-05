//! The Parallax box: tilt-corrected bright field, the bright disc's pixels' images moved back by
//! the shifts the defocus gives them and added, on a grid finer than the scan.

use std::sync::Arc;

use super::detector::{VirtualDetector, data_of, step_of};
use super::reporting;
use crate::fourd::parallax::{self, Aligned};
use crate::fourd::bright_disc;
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, In, InputDef, Job, Made, OutputDef, Part, Pass, Runs, Scan, Shape, Values};
use crate::filters::{FilterError, ImageInfo, Kind, ParamDef, Params, Quality, Value};
use crate::ResultId;

/// A scan's bright field corrected for the beam's tilt across the disc, upsampled.
pub struct Parallax;

impl Parallax {
    pub const SCAN: &'static str = "scan";
    pub const IMAGE: &'static str = "image";
    /// The places of its settings.
    pub const UPSAMPLE: usize = 0;
    const FACTORS: [usize; 3] = [1, 2, 4];

    fn upsample(v: &Params) -> usize {
        Self::FACTORS[v.get(Self::UPSAMPLE).map_or(1, |v| v.choice()).min(Self::FACTORS.len() - 1)]
    }

    /// The image's calibration: the scan's, its step divided by the upsampling.
    fn info(scan: [usize; 2], step: Option<(f64, String)>, u: usize) -> ImageInfo {
        VirtualDetector::info([scan[0] * u, scan[1] * u], step.map(|(s, unit)| (s / u as f64, unit)), "Parallax")
    }

    /// What the fitted shifts say, for the box's note: the defocus and astigmatism when the
    /// convergence angle and scan step are known, and the turn.
    fn note(a: &Aligned, scan: &Scan) -> String {
        let step_nm = step_of(scan).and_then(|(s, unit)| match unit.as_str() {
            "nm" => Some(s),
            "pm" => Some(s * 1e-3),
            "Å" => Some(s * 0.1),
            "µm" | "um" => Some(s * 1e3),
            _ => None,
        });
        let semi = scan.microscope.semi_angle;
        let (rad_per_px, step) = (semi.map(|s| s / a.radius), step_nm.unwrap_or(1.0));
        let f = a.found(rad_per_px.unwrap_or(1.0), step);
        let mirror = if f.mirror { ", mirrored" } else { "" };
        match (rad_per_px, step_nm) {
            (Some(_), Some(_)) => format!("Defocus {:.1} nm, astigmatism {:.1} nm, turn {:.0}°{mirror}", f.defocus, f.astig, f.turn),
            _ => format!("Turn {:.0}°{mirror}; defocus needs the convergence angle and scan step", f.turn),
        }
    }
}

/// The alignment for one copy of the patterns, with what it was made from.
struct First {
    held: ResultId,
    mask: Option<Vec<bool>>,
    aligned: Arc<Aligned>,
}

/// What the box keeps: the alignment of the binned patterns and of the full-size ones, so a new
/// upsampling only adds the images again.
#[derive(Default)]
struct Last {
    first: [Option<Arc<First>>; 2],
}

impl Last {
    fn bytes(&self) -> u64 {
        self.first.iter().flatten().map(|f| f.aligned.bytes()).sum()
    }
}

impl Parallax {
    /// The alignment of one copy of the patterns: the one kept if it is for these patterns and
    /// pixels left out, else made.
    /// For the full-size patterns, the binned ones' shifts start the search.
    fn first_step(&self, job: &Job, scan: &Scan, full: bool, last: &Last) -> Result<Arc<First>, FilterError> {
        let (held, mask, _) = data_of(scan, if full { Pass::Full } else { Pass::Quick });
        if let Some(f) = last.first[full as usize].as_ref().filter(|f| f.held == held.id() && f.mask.as_deref() == mask) {
            return Ok(f.clone());
        }
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let (c, r) = bright_disc(&crate::fourd::mask::mean_without(&held.mean, held.det, mask), held.det).ok_or_else(|| FilterError::Msg("No bright disc".into()))?;
        let (stop, progress, note) = (job.stop, job.progress, job.note);
        let seed = last.first[0].as_ref().filter(|_| full).map(|q| {
            let k = held.bin as f64 / scan.held.bin as f64;
            q.aligned.m.map(|row| row.map(|v| v * k))
        });
        let aligned = reporting(progress, note, || parallax::align(held, c, r, mask, seed, stop)).map_err(failed)?;
        Ok(Arc::new(First { held: held.id(), mask: mask.map(|m| m.to_vec()), aligned: Arc::new(aligned) }))
    }

    fn made(&self, job: &Job, scan: &Scan, first: &First, u: usize) -> Made {
        let a = &first.aligned;
        let info = Arc::new(Self::info(a.scan, step_of(scan), u));
        let (w, h) = (info.w, info.h);
        let data = a.render(u);
        if let Some(s) = job.slow {
            s.lock().unwrap().text = Self::note(a, scan);
        }
        vec![Some(Data::Image(Image { data: data.into(), w, h, frames: 1, part: Part::whole(w, h, 1), info, values: Values::counts() }))]
    }
}

impl BoxDef for Parallax {
    fn id(&self) -> &'static str {
        "parallax"
    }
    fn name(&self) -> &'static str {
        "Parallax"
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
        vec![ParamDef { label: "Upsample", kind: Kind::Choice(&["1", "2", "4"]), default: Value::Choice(1), show_if: None }]
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::FourD { scan, scan_step, .. }) => Shape::Image { info: Self::info(*scan, scan_step.clone(), Self::upsample(v)), frames: 1, values: Values::counts() },
            _ => Shape::Unknown(DataKind::Image),
        }]
    }

    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(In::One(Data::FourD(scan))) = job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if !job.wanted.first().copied().unwrap_or(false) {
            return Ok(vec![None]);
        }
        job.stop.check()?;
        let u = Self::upsample(job.v);
        let mut last = Last::default();
        if let Some(l) = job.kept.get::<Last>() {
            last.first = l.first.clone();
        }
        let first = self.first_step(job, scan, false, &last)?;
        last.first[0] = Some(first.clone());
        job.kept.put(last.bytes(), Last { first: last.first.clone() });
        job.stop.check()?;
        let made = self.made(job, scan, &first, u);
        let two = job.pass == Pass::Full && scan.full.as_ref().is_some_and(|f| f.det != scan.held.det);
        if !two {
            return Ok(made);
        }
        emit(made, Quality::Interim);
        job.stop.check()?;
        let full = self.first_step(job, scan, true, &last)?;
        last.first[1] = Some(full.clone());
        job.kept.put(last.bytes(), Last { first: last.first.clone() });
        let made = self.made(job, scan, &full, u);
        emit(made.clone(), Quality::Complete);
        Ok(made)
    }

    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        match Self::upsample(v) {
            1 => String::new(),
            u => format!("Upsample {u}"),
        }
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
    fn runs(&self, _: &Params) -> Runs {
        Runs::Background
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU32;

    use super::*;
    use crate::fourd::boxes::made_up::{read_scan, tiny_file};
    use crate::fourd::parallax::tests::made_up;
    use crate::graph::{Boxes, Slot, Wired};
    use crate::filters::{NoChannels, SlowReport, Stop};

    fn run_on(scan: &Scan, u: usize, pass: Pass, kept: &Slot, report: Option<&Mutex<SlowReport>>) -> (Result<Made, FilterError>, Vec<(Quality, Made)>) {
        let v: Params = vec![Value::Choice(Parallax::FACTORS.iter().position(|f| *f == u).unwrap())];
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let mut seen = Vec::new();
        let made = Parallax.run(&Job { inputs: &wired, v: &v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: report, channels: &NoChannels, kept, room: &|_| true }, &mut |m, q| seen.push((q, m)));
        (made, seen)
    }

    fn image(made: Made) -> Image {
        match made.into_iter().next().flatten() {
            Some(Data::Image(i)) => i,
            _ => panic!("no image"),
        }
    }

    #[test]
    fn the_box_gives_the_upsampled_image_and_says_the_defocus_and_turn() {
        let path = tiny_file("parallax1");
        let one = read_scan(&path);
        // 2.5 mrad a pattern pixel (a disc of 8 pixels at 20 mrad), a step of 0.1 nm.
        let mic = crate::fourd::Microscope { volts: Some(80e3), semi_angle: Some(0.02), step_m: Some(1e-10), defocus_m: None };
        let held = Arc::new(made_up(0.5, 30.0, &[]));
        let scan = Scan { held: held.clone(), full: None, left_out: None, left_out_full: None, microscope: Arc::new(mic), ..one };
        let kept = Slot::default();
        let report = Mutex::new(SlowReport::default());
        let (made, seen) = run_on(&scan, 2, Pass::Full, &kept, Some(&report));
        assert!(seen.is_empty());
        let got = image(made.unwrap());
        assert_eq!((got.w, got.h), (96, 96));
        assert!((got.info.scale.unwrap() - 0.05).abs() < 1e-12 && got.info.unit == "nm");
        let (c, r) = bright_disc(&held.mean, held.det).unwrap();
        let a = parallax::align(&held, c, r, None, None, &Stop::never()).unwrap();
        let want = a.render(2);
        assert!(got.data.iter().zip(&want).all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0)));
        let f = a.found(0.02 / r, 0.1);
        assert!((f.defocus - 20.0).abs() < 1.5 && (f.turn - 30.0).abs() < 1.0, "{f:?}");
        assert_eq!(report.lock().unwrap().text, format!("Defocus {:.1} nm, astigmatism {:.1} nm, turn {:.0}°", f.defocus, f.astig, f.turn));
        // Another upsampling: the alignment is the one kept.
        let kept_one = kept.get::<Last>().unwrap().first[0].clone().unwrap();
        let (made, _) = run_on(&scan, 4, Pass::Full, &kept, None);
        assert!(Arc::ptr_eq(&kept_one, kept.get::<Last>().unwrap().first[0].as_ref().unwrap()));
        assert_eq!(image(made.unwrap()).w, 192);
        // Binned with the full-size patterns: the binned image first, then the full-size one.
        let two = Scan { held: Arc::new(held.binned(2)), full: Some(held.clone()), ..scan.clone() };
        let (made, seen) = run_on(&two, 1, Pass::Full, &Slot::default(), None);
        assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), vec![Quality::Interim, Quality::Complete]);
        // The full-size search starts from the binned one's shifts and ends near the full-size
        // search's own.
        let got = image(made.unwrap());
        let full = a.render(1);
        let worst = got.data.iter().zip(&full).map(|(x, y)| ((x - y) / y).abs()).fold(0f32, f32::max);
        assert!(got.w == 48 && worst < 0.02, "worst {worst}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn its_names_outputs_and_settings() {
        let b = Boxes::builtin().get("parallax").expect("registered");
        assert_eq!((b.name(), b.group(), b.follows(), b.main_input(), b.runs(&Vec::new())), ("Parallax", "4D", Some(0), None, Runs::Background));
        assert_eq!(b.outputs(&Vec::new(), &[])[0].name, "Image");
        assert_eq!(b.params(&[]).iter().map(|d| d.label).collect::<Vec<_>>(), ["Upsample"]);
        let v: Params = b.params(&[]).into_iter().map(|d| d.default).collect();
        assert_eq!(b.summary(&v, &[]), "Upsample 2");
        let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: Some((0.5, "nm".into())), det_step: None, convergence: None, kv: None, quad: false }, v: Vec::new() }]];
        let Shape::Image { info, .. } = &b.shapes(&v, &feed)[0] else { panic!("not an image") };
        assert_eq!((info.w, info.h, info.scale), (16, 16, Some(0.25)));
    }
}
