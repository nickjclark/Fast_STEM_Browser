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
#[path = "ssb_tests.rs"]
mod tests;
