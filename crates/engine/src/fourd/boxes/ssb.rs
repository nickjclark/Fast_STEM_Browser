//! The SSB box: the phase of the specimen from a 4D scan's bright disc, with the probe's optics
//! as the settings say or as a guess at them finds. On Auto, the turn is the one the 4D boxes
//! share, and the defocus and two-fold astigmatism are the parallax fit's refined by SSB's own
//! signal (the standard practice), the note showing both.

use std::sync::Arc;

use super::detector::{VirtualDetector, data_of, step_of};
use super::{optics, reporting};
use crate::fourd::bright_disc;
use crate::fourd::ssb::{self, Optics, Prepared};
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, In, InputDef, Job, Made, OutputDef, Part, Pass, Runs, Scan, Shape, Values};
use crate::filters::{FilterError, Kind, ParamDef, Params, Quality, Unit, Value};
use crate::ResultId;

/// A scan's phase by single sideband ptychography.
pub struct Ssb;

impl Ssb {
    pub const SCAN: &'static str = "scan";
    pub const PHASE: &'static str = "phase";
    /// The places of its settings.
    pub const BEAM: usize = 0;
    pub const CONVERGENCE: usize = 1;
    pub const STEP: usize = 2;
    pub const DEFOCUS: usize = 3;
    pub const A1: usize = 4;
    pub const A1_ANGLE: usize = 5;
    pub const A2: usize = 6;
    pub const A2_ANGLE: usize = 7;
    pub const CS: usize = 8;
    pub const TURN: usize = 9;
    pub const MIRROR: usize = 10;
    /// How many times Guess has been asked for; a guess is made when it is not the one last run.
    pub const GUESS: usize = 11;
    /// What the beam energy, scan step and defocus are when the scan does not say (kV, pm).
    const BEAM_KV: f64 = 200.0;
    const STEP_PM: f64 = 50.0;

    fn num(v: &Params, i: usize) -> f64 {
        v.get(i).map_or(0.0, |v| v.num())
    }

    fn guesses(v: &Params) -> u64 {
        match v.get(Self::GUESS) {
            Some(Value::Weights(w)) => w.first().copied().filter(|c| c.is_finite() && *c > 0.0).map_or(0, |c| c as u64),
            _ => 0,
        }
    }

    /// The beam energy in kV, the convergence semi-angle in mrad and the scan step in pm: as typed,
    /// else the scan's own.
    fn facts(v: &Params, scan: &Scan) -> Result<(f64, f64, f64), FilterError> {
        let typed = |i: usize| Some(Self::num(v, i)).filter(|n| !n.is_nan());
        let kv = typed(Self::BEAM).or(scan.microscope.volts.map(|v| v / 1e3)).unwrap_or(Self::BEAM_KV);
        let mrad = typed(Self::CONVERGENCE).or(scan.microscope.semi_angle.map(|a| a * 1e3)).ok_or_else(|| FilterError::Msg("No convergence angle".into()))?;
        let own_step = scan.microscope.step_m.or(scan.cube.scan_step.as_ref().filter(|s| s.unit == "nm").map(|s| s.size * 1e-9)).map(|m| m * 1e12);
        let pm = typed(Self::STEP).or(own_step).unwrap_or(Self::STEP_PM);
        Ok((kv, mrad, pm))
    }

    fn values() -> Values {
        Values { unit: "rad".into(), look: crate::filters::Shading::Image }
    }

    /// The note under the box: the defocus and A1 refined, beside the shared ones.
    fn note(shared: &Optics, refined: &Optics) -> String {
        format!("Defocus {:.1} nm (shared {:.1}), A1 {:.1} nm at {:.0}° (shared {:.1} nm at {:.0}°)", refined.defocus, shared.defocus, refined.astig.0, refined.astig.1, shared.astig.0, shared.astig.1)
    }
}

/// SSB's first step for one copy of the patterns, with what it was made from.
struct First {
    held: ResultId,
    mask: Option<Vec<bool>>,
    prep: Arc<Prepared>,
    /// The bright disc's centre and radius in the copy's own pixels.
    disc: ([f64; 2], f64),
    scan: [usize; 2],
}

impl First {
    fn bytes(&self) -> u64 {
        let pixels = (std::f64::consts::PI * self.disc.1 * self.disc.1).min(ssb::MOST_DISC as f64);
        (8.0 * (self.scan[0] * self.scan[1]) as f64 * pixels) as u64
    }
}

/// What the box keeps: the first step for the binned patterns and for the full-size ones, the
/// count of guesses the last run went with, and the last refining: the binned patterns, the
/// optics it started from and what it found.
#[derive(Default)]
struct Last {
    first: [Option<Arc<First>>; 2],
    guessed: Option<u64>,
    refined: Option<(ResultId, Optics, Optics)>,
}

impl Last {
    fn bytes(&self) -> u64 {
        self.first.iter().flatten().map(|f| f.bytes()).sum()
    }
}

impl Ssb {
    /// The first step on one copy of the patterns: the one kept if it is for these patterns and
    /// pixels left out, else made.
    fn first_step(&self, job: &Job, scan: &Scan, full: bool, last: &Last) -> Result<Arc<First>, FilterError> {
        let (held, mask, _) = data_of(scan, if full { Pass::Full } else { Pass::Quick });
        if let Some(f) = last.first[full as usize].as_ref().filter(|f| f.held == held.id() && f.mask.as_deref() == mask) {
            return Ok(f.clone());
        }
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let (c, r) = bright_disc(&crate::fourd::mask::mean_without(&held.mean, held.det, mask), held.det).ok_or_else(|| FilterError::Msg("No bright disc".into()))?;
        let b = held.bin as f64;
        let (stop, progress, note) = (job.stop, job.progress, job.note);
        let prep = reporting(progress, note, || ssb::prepare(held, [c[0] * b, c[1] * b], r * b, mask, stop)).map_err(failed)?;
        Ok(Arc::new(First { held: held.id(), mask: mask.map(|m| m.to_vec()), prep: Arc::new(prep), disc: (c, r), scan: held.scan }))
    }

    fn phase(&self, job: &Job, scan: &Scan, first: &First, optics: &Optics) -> Result<Made, FilterError> {
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let (stop, progress, note) = (job.stop, job.progress, job.note);
        let object = reporting(progress, note, || ssb::run(&first.prep, optics, stop)).map_err(failed)?;
        let info = Arc::new(VirtualDetector::info(first.scan, step_of(scan), "Phase"));
        let (w, h) = (info.w, info.h);
        let data: Vec<f32> = object.iter().map(|v| v.arg()).collect();
        Ok(vec![Some(Data::Image(Image { data: data.into(), w, h, frames: 1, part: Part::whole(w, h, 1), info, values: Self::values() }))])
    }
}

impl BoxDef for Ssb {
    fn id(&self) -> &'static str {
        "ssb"
    }
    fn name(&self) -> &'static str {
        "SSB"
    }
    fn group(&self) -> &'static str {
        "4D"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SCAN, name: "4D scan", kind: DataKind::FourD, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::PHASE.to_string(), name: "Phase".to_string(), kind: DataKind::Image }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        let auto = |min: f64, max: f64, unit: &'static str| Kind::Auto { min, max, log: false, int: false, unit: Unit::Text(unit) };
        vec![
            ParamDef { label: "Beam energy", kind: auto(10.0, 1000.0, "kV"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Convergence", kind: auto(1.0, 100.0, "mrad"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Scan step", kind: auto(1.0, 10000.0, "pm"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Defocus", kind: auto(-1000.0, 1000.0, "nm"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "A1", kind: auto(-1000.0, 1000.0, "nm"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "A1 angle", kind: auto(-180.0, 180.0, "°"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "A2", kind: auto(-10000.0, 10000.0, "nm"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "A2 angle", kind: auto(-180.0, 180.0, "°"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Cs", kind: auto(-10000.0, 10000.0, "µm"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Turn", kind: Kind::Auto { min: 0.0, max: 360.0, log: false, int: false, unit: Unit::Text("°") }, default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Mirror", kind: Kind::Flags(&["Mirror"]), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Guess", kind: Kind::Points, default: Value::Weights(Vec::new()), show_if: None },
        ]
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::FourD { scan, scan_step, .. }) => Shape::Image { info: VirtualDetector::info(*scan, scan_step.clone(), "Phase"), frames: 1, values: Self::values() },
            _ => Shape::Unknown(DataKind::Image),
        }]
    }

    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(In::One(Data::FourD(scan))) = job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if !job.wanted.first().copied().unwrap_or(false) {
            return Ok(vec![None]);
        }
        job.stop.check()?;
        let v = job.v;
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let (kv, mrad, pm) = Self::facts(v, scan)?;
        let mut last = Last::default();
        if let Some(l) = job.kept.get::<Last>() {
            last.first = l.first.clone();
            last.guessed = l.guessed;
            last.refined = l.refined;
        }
        let first = self.first_step(job, scan, false, &last)?;
        last.first[0] = Some(first.clone());
        job.kept.put(last.bytes(), Last { first: last.first.clone(), guessed: last.guessed, refined: last.refined });
        // The optics: each as typed, else the ones the 4D boxes share for the scan (see `optics`),
        // SSB's guess made for them when the parallax fit does not fit. Where it fits, SSB's
        // defocus and A1 are refined from the fit's (below).
        let (stop, progress, note) = (job.stop, job.progress, job.note);
        let typed = |i: usize| Some(Self::num(v, i)).filter(|n| !n.is_nan());
        let base = Optics {
            wavelength: ssb::wavelength_nm(kv * 1e3),
            semi_angle: mrad * 1e-3,
            step: pm * 1e-3,
            turn: (0.0, false),
            defocus: 0.0,
            astig: (0.0, 0.0),
            trefoil: (typed(Self::A2).unwrap_or(0.0), typed(Self::A2_ANGLE).unwrap_or(0.0)),
            cs: typed(Self::CS).unwrap_or(0.0) * 1e3,
        };
        // The shared optics, and whether they are the parallax fit's.
        let shared = |full: bool| -> Result<(Optics, bool), FilterError> {
            let (f, _) = reporting(progress, note, || optics::found(scan, full, false, stop)).map_err(failed)?;
            if f.needs_guess(&base) {
                reporting(progress, note, || f.guess_with(&first.prep, &base, stop, &|fr| crate::fourd::report(fr, "Guessing the probe"))).map_err(failed)?;
            }
            Ok((f.optics(&base), f.fits))
        };
        // With every setting typed, nothing is shared.
        let all_typed = [Self::TURN, Self::DEFOCUS, Self::A1, Self::A1_ANGLE].iter().all(|i| typed(*i).is_some());
        let chosen = |s: Option<Optics>| -> (Optics, Vec<(usize, f64)>) {
            let s = s.unwrap_or(base);
            let mut o = base;
            let mut told = Vec::new();
            for (i, now, auto) in [(Self::DEFOCUS, &mut o.defocus, s.defocus), (Self::A1, &mut o.astig.0, s.astig.0), (Self::A1_ANGLE, &mut o.astig.1, s.astig.1)] {
                *now = typed(i).unwrap_or(auto);
                if typed(i).is_none() {
                    told.push((i, auto));
                }
            }
            match typed(Self::TURN) {
                Some(t) => o.turn = (t, v.get(Self::MIRROR).is_some_and(|v| v.choice() & 1 == 1)),
                None => {
                    o.turn = s.turn;
                    told.extend([(Self::TURN, s.turn.0), (Self::MIRROR, s.turn.1 as u8 as f64)]);
                }
            }
            (o, told)
        };
        let quick = if all_typed { None } else { Some(shared(false)?) };
        let (mut optics, mut auto) = chosen(quick.map(|s| s.0));
        // Defocus and A1 on Auto, from the parallax fit: refined by SSB's own signal (A2 and Cs too
        // when they are on Auto), from the
        // fit's and with the turn as used (the one kept if made from the same).
        let refines = quick.is_some_and(|s| s.1) && [Self::DEFOCUS, Self::A1, Self::A1_ANGLE].iter().all(|i| typed(*i).is_none());
        let higher_auto = [Self::A2, Self::A2_ANGLE, Self::CS].iter().all(|i| typed(*i).is_none());
        let mut refined: Option<(Optics, Optics)> = None;
        if refines {
            let start = optics;
            let r = match last.refined.filter(|r| r.0 == first.held && r.1 == start) {
                Some(r) => r.2,
                // A2 and Cs on Auto too: every term fitted, as Guess does; else they are held.
                None if higher_auto => reporting(progress, note, || ssb::guess(&first.prep, &start, stop, &|fr| crate::fourd::report(fr, "Refining the probe"))).map_err(failed)?,
                None => reporting(progress, note, || ssb::refine(&first.prep, &start, stop, &|fr| crate::fourd::report(fr, "Refining the probe"))).map_err(failed)?,
            };
            last.refined = Some((first.held, start, r));
            optics = Optics { defocus: r.defocus, astig: r.astig, trefoil: r.trefoil, cs: r.cs, ..optics };
            for t in auto.iter_mut() {
                t.1 = match t.0 {
                    Self::DEFOCUS => r.defocus,
                    Self::A1 => r.astig.0,
                    Self::A1_ANGLE => r.astig.1,
                    _ => t.1,
                };
            }
            if higher_auto {
                auto.extend([(Self::A2, r.trefoil.0), (Self::A2_ANGLE, r.trefoil.1), (Self::CS, r.cs * 1e-3)]);
            }
            refined = Some((start, r));
        }
        // What Auto chose, and what a guess found, go back to the settings.
        let mut told: Vec<(usize, f64)> = Vec::new();
        for (i, now) in [(Self::BEAM, kv), (Self::CONVERGENCE, mrad), (Self::STEP, pm)] {
            if Self::num(v, i).is_nan() {
                told.push((i, now));
            }
        }
        told.extend(auto);
        let count = Self::guesses(v);
        if last.guessed.is_some_and(|g| g != count) {
            // Started from the turn as used with no aberrations, and from the shared defocus and
            // astigmatism too; the one SSB's signal is strongest with kept.
            let plain = Optics { defocus: 0.0, astig: (0.0, 0.0), ..optics };
            let starts = if all_typed { vec![plain] } else { vec![plain, Optics { turn: optics.turn, ..shared(false)?.0 }] };
            let found = reporting(progress, note, || ssb::guess_from(&first.prep, &starts, stop, &|fr| crate::fourd::report(fr, "Guessing the probe"))).map_err(failed)?;
            optics = Optics { defocus: found.defocus, astig: found.astig, trefoil: found.trefoil, cs: found.cs, ..optics };
            told.retain(|t| ![Self::DEFOCUS, Self::A1, Self::A1_ANGLE].contains(&t.0));
            told.extend([(Self::GUESS, count as f64), (Self::DEFOCUS, found.defocus), (Self::A1, found.astig.0), (Self::A1_ANGLE, found.astig.1), (Self::A2, found.trefoil.0), (Self::A2_ANGLE, found.trefoil.1), (Self::CS, found.cs * 1e-3)]);
        }
        last.guessed = Some(count);
        job.kept.put(last.bytes(), Last { first: last.first.clone(), guessed: last.guessed, refined: last.refined });
        let guessed = told.iter().any(|t| t.0 == Self::GUESS);
        if let Some(s) = job.slow {
            let mut s = s.lock().unwrap();
            s.values = told.clone();
            s.text = refined.filter(|_| !guessed).map_or_else(String::new, |(from, to)| Self::note(&from, &to));
        }
        job.stop.check()?;
        let made = self.phase(job, scan, &first, &optics)?;
        let two = job.pass == Pass::Full && scan.full.as_ref().is_some_and(|f| f.det != scan.held.det);
        if !two {
            return Ok(made);
        }
        emit(made, Quality::Interim);
        job.stop.check()?;
        let full = self.first_step(job, scan, true, &last)?;
        last.first[1] = Some(full.clone());
        job.kept.put(last.bytes(), Last { first: last.first.clone(), guessed: last.guessed, refined: last.refined });
        // The full-size patterns' shared optics, unless a guess was made just now; the defocus and
        // A1 refined on the binned ones kept.
        if !all_typed && !guessed {
            let (o, mut auto) = chosen(Some(shared(true)?.0));
            optics = o;
            if let Some((_, r)) = refined {
                optics = Optics { defocus: r.defocus, astig: r.astig, ..optics };
                auto.retain(|a| ![Self::DEFOCUS, Self::A1, Self::A1_ANGLE].contains(&a.0));
            }
            told.retain(|t| !auto.iter().any(|a| a.0 == t.0));
            told.extend(auto);
            if let Some(s) = job.slow {
                s.lock().unwrap().values = told.clone();
            }
        }
        let made = self.phase(job, scan, &full, &optics)?;
        emit(made.clone(), Quality::Complete);
        Ok(made)
    }

    /// The beam energy, convergence and scan step go back to Auto: the next scan has its own.
    fn carry(&self, _from: &Params, to: &mut Params, _inputs: &[Vec<Feed>]) -> bool {
        for at in [Self::BEAM, Self::CONVERGENCE, Self::STEP] {
            if let Some(slot) = to.get_mut(at) {
                *slot = Value::Num(f64::NAN);
            }
        }
        false
    }
    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        let (turn, mirror) = (Self::num(v, Self::TURN), v.get(Self::MIRROR).is_some_and(|v| v.choice() & 1 == 1));
        let mut s = String::new();
        if !Self::num(v, Self::DEFOCUS).is_nan() {
            s += &format!("Defocus {:.1} nm", Self::num(v, Self::DEFOCUS));
        }
        if !turn.is_nan() {
            s += &format!("{}Turn {turn:.0}°{}", if s.is_empty() { "" } else { ", " }, if mirror { ", Mirror" } else { "" });
        }
        s
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
    fn runs(&self, _: &Params) -> Runs {
        Runs::Background
    }
    fn bar(&self) -> bool {
        true
    }
    fn button(&self) -> Option<(usize, &'static str)> {
        Some((Self::GUESS, "Guess"))
    }
    /// Guess writes what it found: the aberrations, Defocus and A1 among them though on Auto.
    fn button_writes(&self, i: usize, kind: &Kind) -> bool {
        matches!(kind, Kind::Num { .. }) || [Self::DEFOCUS, Self::A1, Self::A1_ANGLE].contains(&i)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU32;

    use super::*;
    use crate::fourd::boxes::made_up::{read_scan, tiny_file};
    use crate::graph::{Boxes, Slot, Wired};
    use crate::filters::{NoChannels, SlowReport, Stop};

    /// A scan of the simulated weak phase object: the tiny file's facts, the simulation's patterns.
    fn simulated(name: &str) -> (Scan, std::path::PathBuf) {
        let path = tiny_file(name);
        let one = read_scan(&path);
        let (held, _, _) = ssb::tests::simulated();
        let mic = crate::fourd::Microscope { volts: Some(1.5042e0), semi_angle: Some(0.25), step_m: Some(1e-9), defocus_m: None };
        (Scan { held: Arc::new(held), full: None, left_out: None, left_out_full: None, microscope: Arc::new(mic), ..one }, path)
    }

    fn settings(turn: f64, defocus: f64, guess: u64) -> Params {
        let mut v: Params = vec![Value::Num(f64::NAN), Value::Num(f64::NAN), Value::Num(f64::NAN), Value::Num(defocus), Value::Num(0.0), Value::Num(0.0), Value::Num(0.0), Value::Num(0.0), Value::Num(0.0), Value::Num(turn), Value::Choice(0), Value::Weights(Vec::new())];
        v[Ssb::GUESS] = Value::Weights(vec![guess as f64]);
        v
    }

    type Seen = Vec<(Quality, Made)>;

    fn run_on(scan: &Scan, v: &Params, pass: Pass, kept: &Slot, report: Option<&Mutex<SlowReport>>) -> (Result<Made, FilterError>, Seen) {
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let mut seen = Vec::new();
        let made = Ssb.run(&Job { inputs: &wired, v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: report, channels: &NoChannels, kept, room: &|_| true }, &mut |m, q| seen.push((q, m)));
        (made, seen)
    }

    fn phase(made: Made) -> Image {
        match made.into_iter().next().flatten() {
            Some(Data::Image(i)) => i,
            _ => panic!("no image"),
        }
    }

    fn optics(scan: &Scan, defocus: f64) -> Optics {
        let m = &scan.microscope;
        Optics { wavelength: ssb::wavelength_nm(m.volts.unwrap()), semi_angle: m.semi_angle.unwrap(), step: m.step_m.unwrap() * 1e9, turn: (0.0, false), defocus, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 }
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(worst <= 1e-5, "worst difference {worst}");
    }

    #[test]
    fn the_phase_is_what_the_maths_makes_and_a_new_defocus_runs_only_the_second_step() {
        let (scan, path) = simulated("ssb1");
        let held = scan.held.clone();
        let (c, r) = bright_disc(&held.mean, held.det).unwrap();
        let prep = ssb::prepare(&held, [c[0], c[1]], r, None, &Stop::never()).unwrap();
        let kept = Slot::default();
        let report = Mutex::new(SlowReport::default());
        let (made, seen) = run_on(&scan, &settings(0.0, 0.0, 0), Pass::Full, &kept, Some(&report));
        // Turn as typed.
        assert!(seen.is_empty());
        let got = phase(made.unwrap());
        assert_eq!((got.w, got.h, got.values.unit.as_str()), (32, 32, "rad"));
        let want: Vec<f32> = ssb::run(&prep, &optics(&scan, 0.0), &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
        close(&got.data.to_vec(), &want);
        // What Auto chose goes back: the beam, the convergence and the step, not the turn.
        let told = report.lock().unwrap().values.clone();
        assert_eq!(told.iter().map(|t| t.0).collect::<Vec<_>>(), vec![Ssb::BEAM, Ssb::CONVERGENCE, Ssb::STEP]);
        assert!((told[1].1 - 250.0).abs() < 1e-9);
        // Another defocus: the first step is the one kept.
        let step_one = kept.get::<Last>().unwrap().first[0].clone().unwrap();
        assert!(kept.bytes() > 0);
        let (made, _) = run_on(&scan, &settings(0.0, 3.0, 0), Pass::Full, &kept, None);
        assert!(Arc::ptr_eq(&step_one, kept.get::<Last>().unwrap().first[0].as_ref().unwrap()));
        let want: Vec<f32> = ssb::run(&prep, &optics(&scan, 3.0), &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
        close(&phase(made.unwrap()).data.to_vec(), &want);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn an_auto_turn_is_the_shared_one_and_is_reported() {
        let (scan, path) = simulated("ssb2");
        let held = scan.held.clone();
        let (c, r) = bright_disc(&held.mean, held.det).unwrap();
        let report = Mutex::new(SlowReport::default());
        let (made, _) = run_on(&scan, &settings(f64::NAN, 0.0, 0), Pass::Full, &Slot::default(), Some(&report));
        let got = phase(made.unwrap());
        // The probe is in focus: the parallax shifts are too small to say the turn, which is the
        // centre of mass's, or that and half a turn, whichever the dark field says.
        let (found, _) = optics::found(&scan, false, false, &Stop::never()).unwrap();
        let cm = crate::fourd::com::com(&held, &crate::fourd::Detector::ring(held.det, c[0], c[1], 0.0, r));
        let best = crate::fourd::com::best_turn(&cm.x, &cm.y, held.scan);
        let off = (found.turn().0 - best.0).rem_euclid(180.0);
        assert!(!found.fits && found.turn().1 == best.1 && (off < 1e-9 || off > 180.0 - 1e-9), "{:?} {best:?}", found.turn());
        let turn = found.turn();
        let prep = ssb::prepare(&held, [c[0], c[1]], r, None, &Stop::never()).unwrap();
        let want: Vec<f32> = ssb::run(&prep, &Optics { turn, ..optics(&scan, 0.0) }, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
        close(&got.data.to_vec(), &want);
        let told = report.lock().unwrap().values.clone();
        assert!(told.contains(&(Ssb::TURN, turn.0)) && told.contains(&(Ssb::MIRROR, turn.1 as u8 as f64)));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn guess_reports_the_optics_the_probe_guess_finds_when_its_count_changes() {
        let (scan, path) = simulated("ssb3");
        let held = scan.held.clone();
        let (c, r) = bright_disc(&held.mean, held.det).unwrap();
        let prep = ssb::prepare(&held, [c[0], c[1]], r, None, &Stop::never()).unwrap();
        let kept = Slot::default();
        run_on(&scan, &settings(0.0, 0.0, 0), Pass::Full, &kept, None).0.unwrap();
        // The same count: no guess.
        let report = Mutex::new(SlowReport::default());
        run_on(&scan, &settings(0.0, 0.0, 0), Pass::Full, &kept, Some(&report)).0.unwrap();
        assert!(!report.lock().unwrap().values.iter().any(|t| t.0 == Ssb::DEFOCUS));
        // A new count: the guess, its optics reported and used.
        let start = Optics { defocus: 0.0, astig: (0.0, 0.0), ..optics(&scan, 0.0) };
        let want = ssb::guess(&prep, &start, &Stop::never(), &|_| {}).unwrap();
        let (made, _) = run_on(&scan, &settings(0.0, 0.0, 1), Pass::Full, &kept, Some(&report));
        let told = report.lock().unwrap().values.clone();
        let at = |i: usize| told.iter().find(|t| t.0 == i).map(|t| t.1).expect("reported");
        let near = |a: f64, b: f64| assert!((a - b).abs() <= 1e-3 * (1.0 + b.abs()), "{a} against {b}");
        near(at(Ssb::DEFOCUS), want.defocus);
        near(at(Ssb::A1), want.astig.0);
        near(at(Ssb::A2), want.trefoil.0);
        near(at(Ssb::CS), want.cs * 1e-3);
        // The run that guessed says which guess it was.
        assert_eq!(at(Ssb::GUESS), 1.0);
        let got = phase(made.unwrap());
        let object = ssb::run(&prep, &Optics { defocus: at(Ssb::DEFOCUS), astig: (at(Ssb::A1), at(Ssb::A1_ANGLE)), trefoil: (at(Ssb::A2), at(Ssb::A2_ANGLE)), cs: at(Ssb::CS) * 1e3, ..optics(&scan, 0.0) }, &Stop::never()).unwrap();
        close(&got.data.to_vec(), &object.iter().map(|v| v.arg()).collect::<Vec<f32>>());
        // A fresh box with a count already set makes no guess.
        let report = Mutex::new(SlowReport::default());
        run_on(&scan, &settings(0.0, 0.0, 4), Pass::Full, &Slot::default(), Some(&report)).0.unwrap();
        assert!(!report.lock().unwrap().values.iter().any(|t| t.0 == Ssb::DEFOCUS));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_binned_scan_gives_the_binned_phase_first_and_the_full_size_one_after() {
        let (scan, path) = simulated("ssb4");
        let raw = scan.held.clone();
        let binned = Arc::new(raw.binned(2));
        let two = Scan { held: binned.clone(), full: Some(raw.clone()), ..scan.clone() };
        let (made, seen) = run_on(&two, &settings(0.0, 0.0, 0), Pass::Full, &Slot::default(), None);
        assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), vec![Quality::Interim, Quality::Complete]);
        let (c, r) = bright_disc(&raw.mean, raw.det).unwrap();
        let prep = ssb::prepare(&raw, [c[0], c[1]], r, None, &Stop::never()).unwrap();
        let want: Vec<f32> = ssb::run(&prep, &optics(&scan, 0.0), &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
        close(&phase(made.unwrap()).data.to_vec(), &want);
        let (cb, rb) = bright_disc(&binned.mean, binned.det).unwrap();
        let prep = ssb::prepare(&binned, [cb[0] * 2.0, cb[1] * 2.0], rb * 2.0, None, &Stop::never()).unwrap();
        let want: Vec<f32> = ssb::run(&prep, &optics(&scan, 0.0), &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
        close(&phase(seen[0].1.clone()).data.to_vec(), &want);
        let (_, seen) = run_on(&two, &settings(0.0, 0.0, 0), Pass::Quick, &Slot::default(), None);
        assert!(seen.is_empty());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn without_a_convergence_angle_it_says_so() {
        let path = tiny_file("ssbnone");
        let scan = read_scan(&path);
        let (made, _) = run_on(&scan, &settings(0.0, 0.0, 0), Pass::Full, &Slot::default(), None);
        assert!(matches!(made, Err(FilterError::Msg(m)) if m == "No convergence angle"));
        // Typed, it goes on (this scan's disc is too small to say more than that).
        let mut v = settings(0.0, 0.0, 0);
        v[Ssb::CONVERGENCE] = Value::Num(20.0);
        let (made, _) = run_on(&scan, &v, Pass::Full, &Slot::default(), None);
        assert!(!matches!(made, Err(FilterError::Msg(m)) if m == "No convergence angle"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn its_names_outputs_and_settings() {
        let b = Boxes::builtin().get("ssb").expect("registered");
        assert_eq!((b.name(), b.group(), b.follows(), b.main_input(), b.runs(&Vec::new())), ("SSB", "4D", Some(0), None, Runs::Background));
        assert_eq!(b.outputs(&Vec::new(), &[])[0].name, "Phase");
        let labels = b.params(&[]).iter().map(|d| d.label).collect::<Vec<_>>();
        assert_eq!(labels, ["Beam energy", "Convergence", "Scan step", "Defocus", "A1", "A1 angle", "A2", "A2 angle", "Cs", "Turn", "Mirror", "Guess"]);
        assert_eq!(b.params(&[]).len(), b.params(&[]).iter().map(|d| d.key()).collect::<std::collections::HashSet<_>>().len());
        let units: Vec<&str> = b.params(&[]).iter().map(|d| match d.kind { Kind::Num { unit: Unit::Text(t), .. } | Kind::Auto { unit: Unit::Text(t), .. } => t, _ => "" }).collect();
        assert_eq!(units, ["kV", "mrad", "pm", "nm", "nm", "°", "nm", "°", "µm", "°", "", ""]);
        assert_eq!((b.bar(), b.button()), (true, Some((Ssb::GUESS, "Guess"))));
        // Guess writes the aberrations it found, Defocus and A1 though they are on Auto, and not
        // the turn or the beam's settings that Auto took.
        let writes: Vec<usize> = b.params(&[]).iter().enumerate().filter(|(i, d)| b.button_writes(*i, &d.kind)).map(|(i, _)| i).collect();
        assert_eq!(writes, [Ssb::DEFOCUS, Ssb::A1, Ssb::A1_ANGLE, Ssb::A2, Ssb::A2_ANGLE, Ssb::CS]);
        assert_eq!(b.summary(&b.params(&[]).into_iter().map(|d| d.default).collect(), &[]), "");
        assert_eq!(b.summary(&settings(30.0, 2.5, 0), &[]), "Defocus 2.5 nm, Turn 30°");
        let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: Some((0.5, "nm".into())), det_step: None, convergence: None, kv: None, quad: false }, v: Vec::new() }]];
        let Shape::Image { info, values, .. } = &b.shapes(&settings(0.0, 0.0, 0), &feed)[0] else { panic!("not an image") };
        assert_eq!((info.w, info.scale, values.unit.as_str()), (8, Some(0.5), "rad"));
    }
}
