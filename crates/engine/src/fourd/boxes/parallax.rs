//! The Parallax box: tilt-corrected bright field, the bright disc's pixels' images moved back by
//! the shifts the defocus gives them and added, on a grid finer than the scan. The shifts are
//! fitted (Standard or Sharpest), and given as the optics SSB uses: defocus, astigmatism, turn and
//! mirroring, each of which can be typed in place of the fitted one. Its second output is the
//! image made phase-like by those optics (py4DSTEM's `aberration_correct`, `parallax::corrected`).
//!
//! Where the standard method's shifts don't fit (a thick crystal) or are too small (near focus),
//! and nothing is typed in, the image is not upsampled: the scan's own grid, enlarged, and the
//! note says so.

use std::sync::Arc;

use super::detector::{VirtualDetector, data_of, step_of};
use super::{optics, reporting, upsample};
use crate::fourd::bright_disc;
use crate::fourd::parallax::{self, Aligned, Method};
use crate::fourd::ssb::Optics;
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, In, InputDef, Job, Made, OutputDef, Part, Pass, Runs, Scan, Shape, Values};
use crate::filters::{FilterError, ImageInfo, Kind, ParamDef, Params, Quality, Unit, Value};
use crate::ResultId;

/// A scan's bright field corrected for the beam's tilt across the disc, upsampled.
pub struct Parallax;

impl Parallax {
    pub const SCAN: &'static str = "scan";
    pub const IMAGE: &'static str = "image";
    pub const CORRECTED: &'static str = "corrected";
    /// The places of its settings.
    pub const UPSAMPLE: usize = 0;
    pub const METHOD: usize = 1;
    pub const SMOOTH: usize = 2;
    pub const DEFOCUS: usize = 3;
    pub const A1: usize = 4;
    pub const A1_ANGLE: usize = 5;
    pub const TURN: usize = 6;
    pub const MIRROR: usize = 7;
    const FACTORS: [usize; 3] = [1, 2, 4];
    const METHODS: &'static [&'static str] = &["Standard", "Sharpest"];

    fn method(v: &Params) -> Method {
        if v.get(Self::METHOD).is_some_and(|v| v.choice() == 1) { Method::Sharpest } else { Method::Standard }
    }

    fn smoothing(v: &Params) -> f64 {
        v.get(Self::SMOOTH).map_or(optics::SMOOTH_PM, |v| v.num()).max(0.0)
    }

    /// Whether the settings are those the 4D boxes share the alignment of (see `optics`).
    fn shared(v: &Params) -> bool {
        Self::method(v) == Method::Standard && Self::smoothing(v) == optics::SMOOTH_PM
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

    /// The shift matrix to use and the optics it says: with the shared settings, the optics the 4D
    /// boxes share; else the box's own fit; with any typed setting in place of those. And the
    /// settings that were Auto with the values they took.
    fn chosen(v: &Params, first: &First, scan: &Scan) -> Result<([[f64; 2]; 2], Option<Optics>, Vec<(usize, f64)>), FilterError> {
        let a = &first.aligned;
        let typed: Vec<(usize, f64)> = [Self::DEFOCUS, Self::A1, Self::A1_ANGLE, Self::TURN].into_iter().filter_map(|i| Self::typed(v, i).map(|n| (i, n))).collect();
        let Some(base) = optics::base(scan) else {
            if !typed.is_empty() {
                return Err(FilterError::Msg("Needs the convergence angle and scan step".into()));
            }
            return Ok((first.shared.as_ref().filter(|f| f.fits).map_or(a.m, |f| f.m), None, Vec::new()));
        };
        let auto = match &first.shared {
            Some(f) => f.optics(&base),
            None => a.optics(&base),
        };
        let mut o = auto;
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
        let own = typed.is_empty() && first.shared.as_ref().is_none_or(|f| f.fits);
        let m = if own { first.shared.as_ref().map_or(a.m, |f| f.m) } else { parallax::shifts_of(&o, base.semi_angle / a.radius) };
        Ok((m, Some(o), told))
    }

    /// The optics for the box's note, as SSB's settings name them; and, when the standard
    /// method's shifts are scattered far from the fit (thick crystals, where each part of the disc
    /// sees a different image), how far, and where the optics came from instead.
    fn note(o: Option<&Optics>, first: &First) -> String {
        let a = &first.aligned;
        let warn = match &first.shared {
            Some(f) if !f.fits && f.close() => "; shifts too small to give the turn: turn from the centre of mass, defocus from SSB's guess".to_string(),
            Some(f) if !f.fits => format!("; shifts don't fit ({:.0} px): turn from the centre of mass, defocus from SSB's guess", f.spread),
            None if a.method == Method::Standard => {
                let (spread, fits) = a.fits();
                if fits { String::new() } else { format!("; shifts don't fit ({spread:.0} px)") }
            }
            _ => String::new(),
        };
        // The dark field too weak to say which half turn (see `com::half_turn`).
        let warn = match &first.shared {
            Some(f) if !f.half_sure() => warn + "; turn may be 180° out",
            _ => warn,
        };
        let text = match o {
            Some(o) => format!("Defocus {:.1} nm, A1 {:.1} nm at {:.0}°, turn {:.0}°{}", o.defocus, o.astig.0, o.astig.1, o.turn.0, if o.turn.1 { ", mirrored" } else { "" }),
            None => {
                let m = first.shared.as_ref().filter(|f| f.fits).map_or(a.m, |f| f.m);
                let o = parallax::optics_of(m, 1.0, &Optics { wavelength: 1.0, semi_angle: 1.0, step: 1.0, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 });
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
    /// With the shared settings, the optics the 4D boxes share for these patterns.
    shared: Option<Arc<optics::Found>>,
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
    /// pixels left out, else made: with the shared settings, the one the 4D boxes share (with
    /// SSB's guess made when its shifts don't fit); else its own, the full-size search starting
    /// from the binned one's shifts.
    fn first_step(&self, job: &Job, scan: &Scan, full: bool, last: &Last) -> Result<Arc<First>, FilterError> {
        let (held, mask, _) = data_of(scan, if full { Pass::Full } else { Pass::Quick });
        let (method, settings) = (Self::method(job.v), optics::standard(scan, Self::smoothing(job.v)));
        let shared = Self::shared(job.v);
        let same = |f: &&Arc<First>| f.method == method && (method == Method::Sharpest || f.settings == settings) && f.shared.is_some() == shared;
        if let Some(f) = last.first[full as usize].as_ref().filter(|f| f.held == held.id() && f.mask.as_deref() == mask && same(f)) {
            return Ok(f.clone());
        }
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let (stop, progress, note) = (job.stop, job.progress, job.note);
        if shared {
            let (found, aligned) = reporting(progress, note, || optics::found(scan, full, true, stop)).map_err(failed)?;
            let aligned = aligned.ok_or_else(|| FilterError::Msg(found.failed.clone().unwrap_or_else(|| "No alignment".into())))?;
            if let Some(base) = optics::base(scan).filter(|b| found.needs_guess(b)) {
                reporting(progress, note, || {
                    let prep = optics::prepare_quick(scan, stop)?;
                    found.guess_with(&prep, &base, stop, &|fr| crate::fourd::report(fr, "Guessing the probe"))
                })
                .map_err(failed)?;
            }
            return Ok(Arc::new(First { held: held.id(), mask: mask.map(|m| m.to_vec()), method, settings, aligned, shared: Some(found) }));
        }
        let (c, r) = bright_disc(&crate::fourd::mask::mean_without(&held.mean, held.det, mask), held.det).ok_or_else(|| FilterError::Msg("No bright disc".into()))?;
        let seed = last.first[0].as_ref().filter(|q| full && same(q)).map(|q| {
            let k = held.bin as f64 / scan.held.bin as f64;
            q.aligned.m.map(|row| row.map(|v| v * k))
        });
        let aligned = reporting(progress, note, || parallax::align_with(held, c, r, mask, method, &settings, seed, stop)).map_err(failed)?;
        Ok(Arc::new(First { held: held.id(), mask: mask.map(|m| m.to_vec()), method, settings, aligned: Arc::new(aligned), shared: None }))
    }

    /// Whether the shifts used can be trusted to place the images on a finer grid: any typed in, or
    /// the sharpest method's, or the standard method's where they fit.
    fn trusted(v: &Params, first: &First) -> bool {
        let typed = [Self::DEFOCUS, Self::A1, Self::A1_ANGLE, Self::TURN].into_iter().any(|i| Self::typed(v, i).is_some());
        typed || first.aligned.method != Method::Standard || first.shared.as_ref().map_or_else(|| first.aligned.fits().1, |f| f.fits)
    }

    fn made(&self, job: &Job, scan: &Scan, first: &First, u: usize) -> Result<Made, FilterError> {
        let a = &first.aligned;
        let (m, optics, told) = Self::chosen(job.v, first, scan)?;
        let info = Arc::new(Self::info(a.scan, step_of(scan), u));
        let (w, h) = (info.w, info.h);
        // Shifts that don't fit are not used to place the images on a finer grid.
        let up = Self::trusted(job.v, first);
        let (data, grid) = if up || u == 1 { (a.render_by(m, u), u) } else { (upsample::enlarged(&a.render_by(m, 1), a.scan, u), 1) };
        let want = |o: usize| job.wanted.get(o).copied().unwrap_or(false);
        let corrected = match (want(1), &optics) {
            (false, _) => None,
            (true, Some(o)) => Some(if grid == u { parallax::corrected(&data, [h, w], u, o) } else {
                let plain = a.render_by(m, 1);
                upsample::enlarged(&parallax::corrected(&plain, a.scan, 1, o), a.scan, u)
            }),
            (true, None) => return Err(FilterError::Msg("Corrected needs the convergence angle and scan step".into())),
        };
        if let Some(s) = job.slow {
            let mut s = s.lock().unwrap();
            s.text = Self::note(optics.as_ref(), first) + if up || u == 1 { "" } else { "; not upsampled" };
            s.values = told;
        }
        let image = |d: Vec<f32>| Some(Data::Image(Image { data: d.into(), w, h, frames: 1, part: Part::whole(w, h, 1), info: info.clone(), values: Values::counts() }));
        Ok(vec![want(0).then(|| image(data)).flatten(), corrected.and_then(image)])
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
        vec![
            OutputDef { key: Self::IMAGE.to_string(), name: "Image".to_string(), kind: DataKind::Image },
            OutputDef { key: Self::CORRECTED.to_string(), name: "Corrected".to_string(), kind: DataKind::Image },
        ]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        let auto = |min: f64, max: f64, unit: &'static str| Kind::Auto { min, max, log: false, int: false, unit: Unit::Text(unit) };
        vec![
            ParamDef { label: "Upsample", kind: Kind::Choice(&["1", "2", "4"]), default: Value::Choice(1), show_if: None },
            ParamDef { label: "Method", kind: Kind::Choice(Self::METHODS), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Smoothing", kind: Kind::Num { min: 0.0, max: 1000.0, log: false, int: false, unit: Unit::Text("pm") }, default: Value::Num(optics::SMOOTH_PM), show_if: Some((Self::METHOD, &[0])) },
            ParamDef { label: "Defocus", kind: auto(-1000.0, 1000.0, "nm"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "A1", kind: auto(0.0, 1000.0, "nm"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "A1 angle", kind: auto(-180.0, 180.0, "°"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Turn", kind: auto(0.0, 360.0, "°"), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Mirror", kind: Kind::Flags(&["Mirror"]), default: Value::Choice(0), show_if: None },
        ]
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        let one = match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::FourD { scan, scan_step, .. }) => Shape::Image { info: Self::info(*scan, scan_step.clone(), Self::upsample(v)), frames: 1, values: Values::counts() },
            _ => Shape::Unknown(DataKind::Image),
        };
        vec![one.clone(), one]
    }

    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(In::One(Data::FourD(scan))) = job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if !job.wanted.iter().any(|w| *w) {
            return Ok(vec![None, None]);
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
#[path = "parallax_tests.rs"]
mod tests;
