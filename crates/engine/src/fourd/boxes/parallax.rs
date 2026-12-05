//! The Parallax box: tilt-corrected bright field, the bright disc's pixels' images moved back by
//! the shifts the defocus gives them and added, on a grid finer than the scan. The shifts are
//! fitted (Standard or Sharpest), and given as the optics SSB uses: defocus, astigmatism, turn and
//! mirroring, each of which can be typed in place of the fitted one.

use std::sync::Arc;

use super::detector::{VirtualDetector, data_of, step_of};
use super::reporting;
use crate::fourd::parallax::{self, Aligned, Method};
use crate::fourd::ssb::{self, Optics};
use crate::fourd::{Detector, bright_disc, com};
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, In, InputDef, Job, Made, OutputDef, Part, Pass, Runs, Scan, Shape, Values};
use crate::filters::{FilterError, ImageInfo, Kind, ParamDef, Params, Quality, Unit, Value};
use crate::ResultId;

/// A scan's bright field corrected for the beam's tilt across the disc, upsampled.
pub struct Parallax;

impl Parallax {
    pub const SCAN: &'static str = "scan";
    pub const IMAGE: &'static str = "image";
    /// The places of its settings.
    pub const UPSAMPLE: usize = 0;
    pub const METHOD: usize = 1;
    pub const SMOOTH: usize = 2;
    pub const DEFOCUS: usize = 3;
    pub const A1: usize = 4;
    pub const A1_ANGLE: usize = 5;
    pub const TURN: usize = 6;
    pub const MIRROR: usize = 7;
    /// The standard method's smoothing of the cross-correlation, pm: it keeps the alignment off
    /// the lattice's own spacings, where the shifts read wrong (two thin WS2 scans: 10 and 3 nm
    /// without it, 22 and 6 with it, 19.5 and 6 to 9 by ptychography), at the cost of reading a
    /// small defocus a little high (5 nm as 6 on simulations).
    const SMOOTH_PM: f64 = 80.0;
    /// The standard method's shifts, median pixels from the fit, past which the note says they
    /// don't fit (simulations 0.1 to 0.2 and thin WS2 1.4 and 2.3, fitted well; a simulated
    /// lattice alone 3.3 and thick MoS2 11 to 97, fitted wrong).
    const SCATTERED: f64 = 3.0;
    const FACTORS: [usize; 3] = [1, 2, 4];
    const METHODS: &'static [&'static str] = &["Standard", "Sharpest"];

    fn method(v: &Params) -> Method {
        if v.get(Self::METHOD).is_some_and(|v| v.choice() == 1) { Method::Sharpest } else { Method::Standard }
    }

    /// The standard method's settings: the smoothing in scan pixels (2 when the step is not
    /// known), and the shifts fitted with those astray weighted down.
    fn standard(v: &Params, scan: &Scan) -> parallax::Standard {
        let pm = v.get(Self::SMOOTH).map_or(Self::SMOOTH_PM, |v| v.num()).max(0.0);
        let px = match Self::base(scan) {
            Some(b) => pm * 1e-3 / b.step,
            None => pm / 40.0,
        };
        parallax::Standard { smooth: px, smooth_finest: px, robust: true, ..Default::default() }
    }

    /// A setting typed in, or None when it is Auto.
    fn typed(v: &Params, i: usize) -> Option<f64> {
        v.get(i).map(|v| v.num()).filter(|n| !n.is_nan())
    }

    fn upsample(v: &Params) -> usize {
        Self::FACTORS[v.get(Self::UPSAMPLE).map_or(1, |v| v.choice()).min(Self::FACTORS.len() - 1)]
    }

    /// The image's calibration: the scan's, its step divided by the upsampling.
    fn info(scan: [usize; 2], step: Option<(f64, String)>, u: usize) -> ImageInfo {
        VirtualDetector::info([scan[0] * u, scan[1] * u], step.map(|(s, unit)| (s / u as f64, unit)), "Parallax")
    }

    /// The optics SSB would use for the scan, without aberrations: None without the convergence
    /// angle and scan step.
    fn base(scan: &Scan) -> Option<Optics> {
        let step_nm = step_of(scan).and_then(|(s, unit)| crate::nm_per_unit(&unit).map(|k| s * k)).filter(|s| *s > 0.0)?;
        let semi = scan.microscope.semi_angle?;
        let volts = scan.microscope.volts.unwrap_or(200e3);
        Some(Optics { wavelength: ssb::wavelength_nm(volts), semi_angle: semi, step: step_nm, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 })
    }

    /// The shift matrix to use and the optics it says: the fitted ones, with any typed setting in
    /// place of the fitted value; and the settings that were Auto with the values they took.
    fn chosen(v: &Params, first: &First, scan: &Scan) -> Result<([[f64; 2]; 2], Option<Optics>, Vec<(usize, f64)>), FilterError> {
        let a = &first.aligned;
        let typed: Vec<(usize, f64)> = [Self::DEFOCUS, Self::A1, Self::A1_ANGLE, Self::TURN].into_iter().filter_map(|i| Self::typed(v, i).map(|n| (i, n))).collect();
        let Some(base) = Self::base(scan) else {
            if !typed.is_empty() {
                return Err(FilterError::Msg("Needs the convergence angle and scan step".into()));
            }
            return Ok((a.m, None, Vec::new()));
        };
        let fitted = a.optics(&base);
        // Written with the centre of mass's turn when the two are mirrored alike.
        let fitted = if fitted.turn.1 == first.com.1 { parallax::near_turn(fitted, first.com.0) } else { fitted };
        let mut o = fitted;
        let mut told = Vec::new();
        for (i, now) in [(Self::DEFOCUS, &mut o.defocus), (Self::A1, &mut o.astig.0), (Self::A1_ANGLE, &mut o.astig.1), (Self::TURN, &mut o.turn.0)] {
            match Self::typed(v, i) {
                Some(n) => *now = n,
                None => told.push((i, *now)),
            }
        }
        if Self::typed(v, Self::TURN).is_some() {
            o.turn.1 = v.get(Self::MIRROR).is_some_and(|v| v.choice() & 1 == 1);
        } else {
            told.push((Self::MIRROR, o.turn.1 as u8 as f64));
        }
        let m = if typed.is_empty() { a.m } else { parallax::shifts_of(&o, base.semi_angle / a.radius) };
        Ok((m, Some(o), told))
    }

    /// The optics for the box's note, as SSB's settings name them; and, when the standard
    /// method's shifts are scattered far from the fit (thick crystals, where each part of the disc
    /// sees a different image), how far.
    fn note(o: Option<&Optics>, a: &Aligned) -> String {
        let spread = a.rounds.last().filter(|_| a.method == Method::Standard).map_or(0.0, |r| r.score);
        let warn = if spread > Self::SCATTERED { format!("; shifts don't fit ({spread:.0} px)") } else { String::new() };
        let text = match o {
            Some(o) => format!("Defocus {:.1} nm, A1 {:.1} nm at {:.0}°, turn {:.0}°{}", o.defocus, o.astig.0, o.astig.1, o.turn.0, if o.turn.1 { ", mirrored" } else { "" }),
            None => {
                let o = parallax::optics_of(a.m, 1.0, &Optics { wavelength: 1.0, semi_angle: 1.0, step: 1.0, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 });
                format!("Turn {:.0}°{}; defocus needs the convergence angle and scan step", o.turn.0, if o.turn.1 { ", mirrored" } else { "" })
            }
        };
        text + &warn
    }
}

/// The alignment for one copy of the patterns, with what it was made from.
struct First {
    held: ResultId,
    mask: Option<Vec<bool>>,
    method: Method,
    settings: parallax::Standard,
    aligned: Arc<Aligned>,
    /// The centre of mass's turn and mirroring over the bright disc of the binned patterns, as
    /// SSB takes it: the fitted turn is given near it.
    com: (f64, bool),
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
        let (method, settings) = (Self::method(job.v), Self::standard(job.v, scan));
        let same = |f: &&Arc<First>| f.method == method && (method == Method::Sharpest || f.settings == settings);
        if let Some(f) = last.first[full as usize].as_ref().filter(|f| f.held == held.id() && f.mask.as_deref() == mask && same(f)) {
            return Ok(f.clone());
        }
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let (c, r) = bright_disc(&crate::fourd::mask::mean_without(&held.mean, held.det, mask), held.det).ok_or_else(|| FilterError::Msg("No bright disc".into()))?;
        let (stop, progress, note) = (job.stop, job.progress, job.note);
        let seed = last.first[0].as_ref().filter(|q| full && same(q)).map(|q| {
            let k = held.bin as f64 / scan.held.bin as f64;
            q.aligned.m.map(|row| row.map(|v| v * k))
        });
        let aligned = reporting(progress, note, || parallax::align_with(held, c, r, mask, method, &settings, seed, stop)).map_err(failed)?;
        let com = match last.first[0].as_ref().filter(|_| full) {
            Some(q) => q.com,
            None => {
                let cm = com::com_while(held, &Detector::ring(held.det, c[0], c[1], 0.0, r), stop).map_err(failed)?;
                com::best_turn(&cm.x, &cm.y, held.scan)
            }
        };
        Ok(Arc::new(First { held: held.id(), mask: mask.map(|m| m.to_vec()), method, settings, aligned: Arc::new(aligned), com }))
    }

    fn made(&self, job: &Job, scan: &Scan, first: &First, u: usize) -> Result<Made, FilterError> {
        let a = &first.aligned;
        let (m, optics, told) = Self::chosen(job.v, first, scan)?;
        let info = Arc::new(Self::info(a.scan, step_of(scan), u));
        let (w, h) = (info.w, info.h);
        let data = a.render_by(m, u);
        if let Some(s) = job.slow {
            let mut s = s.lock().unwrap();
            s.text = Self::note(optics.as_ref(), a);
            s.values = told;
        }
        Ok(vec![Some(Data::Image(Image { data: data.into(), w, h, frames: 1, part: Part::whole(w, h, 1), info, values: Values::counts() }))])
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
        let auto = |min: f64, max: f64, unit: &'static str| Kind::Auto { min, max, log: false, int: false, unit: Unit::Text(unit) };
        vec![
            ParamDef { label: "Upsample", kind: Kind::Choice(&["1", "2", "4"]), default: Value::Choice(1), show_if: None },
            ParamDef { label: "Method", kind: Kind::Choice(Self::METHODS), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Smoothing", kind: Kind::Num { min: 0.0, max: 1000.0, log: false, int: false, unit: Unit::Text("pm") }, default: Value::Num(Self::SMOOTH_PM), show_if: Some((Self::METHOD, &[0])) },
            ParamDef { label: "Defocus", kind: auto(-1000.0, 1000.0, "nm"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "A1", kind: auto(0.0, 1000.0, "nm"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "A1 angle", kind: auto(-180.0, 180.0, "°"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Turn", kind: auto(0.0, 360.0, "°"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Mirror", kind: Kind::Flags(&["Mirror"]), default: Value::Choice(0), show_if: None },
        ]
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
        let made = self.made(job, scan, &first, u)?;
        let two = job.pass == Pass::Full && scan.full.as_ref().is_some_and(|f| f.det != scan.held.det);
        if !two {
            return Ok(made);
        }
        emit(made, Quality::Interim);
        job.stop.check()?;
        let full = self.first_step(job, scan, true, &last)?;
        last.first[1] = Some(full.clone());
        job.kept.put(last.bytes(), Last { first: last.first.clone() });
        let made = self.made(job, scan, &full, u)?;
        emit(made.clone(), Quality::Complete);
        Ok(made)
    }

    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        let mut s: Vec<String> = Vec::new();
        if Self::method(v) == Method::Sharpest {
            s.push("Sharpest".into());
        }
        if let u @ 2.. = Self::upsample(v) {
            s.push(format!("Upsample {u}"));
        }
        if let Some(d) = Self::typed(v, Self::DEFOCUS) {
            s.push(format!("Defocus {d:.1} nm"));
        }
        if let Some(t) = Self::typed(v, Self::TURN) {
            s.push(format!("Turn {t:.0}°{}", if v.get(Self::MIRROR).is_some_and(|v| v.choice() & 1 == 1) { ", Mirror" } else { "" }));
        }
        s.join(", ")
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
        let mut v: Params = Parallax.params(&[]).into_iter().map(|d| d.default).collect();
        v[Parallax::UPSAMPLE] = Value::Choice(Parallax::FACTORS.iter().position(|f| *f == u).unwrap());
        run_with(scan, &v, pass, kept, report)
    }

    fn run_with(scan: &Scan, v: &Params, pass: Pass, kept: &Slot, report: Option<&Mutex<SlowReport>>) -> (Result<Made, FilterError>, Vec<(Quality, Made)>) {
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let mut seen = Vec::new();
        let made = Parallax.run(&Job { inputs: &wired, v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: report, channels: &NoChannels, kept, room: &|_| true }, &mut |m, q| seen.push((q, m)));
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
        let a = parallax::align_with(&held, c, r, None, Method::Standard, &Parallax::standard(&Parallax.params(&[]).into_iter().map(|d| d.default).collect(), &scan), None, &Stop::never()).unwrap();
        let want = a.render(2);
        assert!(got.data.iter().zip(&want).all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0)));
        // The fitted optics, the turn given as the fit's or 180 degrees on, near the centre of
        // mass's, the settings left on Auto told what they took, and the note saying them.
        let f = a.optics(&Parallax::base(&scan).unwrap());
        assert!((f.defocus.abs() - 20.0).abs() < 1.5 && (f.turn.0 - 30.0).abs() < 1.0 && !f.turn.1, "{f:?}");
        let told = report.lock().unwrap().values.clone();
        let flipped = (told[3].1 - f.turn.0 - 180.0).abs() < 1e-9;
        let f = if flipped { parallax::near_turn(f, f.turn.0 + 180.0) } else { f };
        assert_eq!(told, vec![(Parallax::DEFOCUS, f.defocus), (Parallax::A1, f.astig.0), (Parallax::A1_ANGLE, f.astig.1), (Parallax::TURN, f.turn.0), (Parallax::MIRROR, 0.0)]);
        assert_eq!(report.lock().unwrap().text, format!("Defocus {:.1} nm, A1 {:.1} nm at {:.0}°, turn {:.0}°", f.defocus, f.astig.0, f.astig.1, f.turn.0));
        // A defocus typed in is used in place of the fitted one: the image is the one its shifts
        // give, and the other settings still say what was fitted.
        let mut v: Params = Parallax.params(&[]).into_iter().map(|d| d.default).collect();
        v[Parallax::DEFOCUS] = Value::Num(0.5 * f.defocus);
        let report = Mutex::new(SlowReport::default());
        let (made, _) = run_with(&scan, &v, Pass::Full, &kept, Some(&report));
        let typed = parallax::shifts_of(&Optics { defocus: 0.5 * f.defocus, ..f }, 0.02 / r);
        assert!((typed[0][0] + typed[1][1] - 0.5 * (a.m[0][0] + a.m[1][1])).abs() < 1e-9);
        let want = a.render_by(typed, 2);
        assert!(image(made.unwrap()).data.iter().zip(&want).all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0)));
        assert!(!report.lock().unwrap().values.iter().any(|q| q.0 == Parallax::DEFOCUS));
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
        assert_eq!(b.params(&[]).iter().map(|d| d.label).collect::<Vec<_>>(), ["Upsample", "Method", "Smoothing", "Defocus", "A1", "A1 angle", "Turn", "Mirror"]);
        let v: Params = b.params(&[]).into_iter().map(|d| d.default).collect();
        assert_eq!(b.summary(&v, &[]), "Upsample 2");
        let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: Some((0.5, "nm".into())), det_step: None, convergence: None, kv: None, quad: false }, v: Vec::new() }]];
        let Shape::Image { info, .. } = &b.shapes(&v, &feed)[0] else { panic!("not an image") };
        assert_eq!((info.w, info.h, info.scale), (16, 16, Some(0.25)));
    }
}
