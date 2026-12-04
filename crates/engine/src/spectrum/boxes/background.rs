//! A spectrum image with the background under an edge taken off.

use std::sync::Arc;

use super::{controlled, failed, fed, signal_in};
use crate::graph::{BoxDef, Data, DataKind, Feed, InputDef, Job, Made, OutputDef, Runs, Shape, SpectrumMarks};
use crate::filters::{FilterError, Kind, ParamDef, Params, Quality, Unit, Value};
use crate::spectrum::edges::{EDGE_NAMES, ELEMENT_CHOICES};
use crate::spectrum::{EnergyAxis, fit_power_law, power_law_channels};

/// The spectrum image with a power law, fitted at each pixel to the window From to To, taken off
/// and extrapolated above the window; the channels below the window are zero. With an Element and
/// an Edge set, an Auto window ends 5 eV before the edge's onset and is a tenth of the onset long
/// (not under 20 eV or over 60 eV). It runs in the background, the spectrum image being read
/// through once for the fit; the result is read through the original afterwards.
pub struct Background;

impl Background {
    pub const SPECTRUM_IMAGE: &'static str = "spectrum_image";
    /// The places of its settings.
    pub const FROM: usize = 0;
    pub const TO: usize = 1;
    pub const ELEMENT: usize = 2;
    pub const EDGE: usize = 3;
    /// Where an Auto window ends, before the onset.
    const BEFORE: f64 = 5.0;

    fn bound(v: &Params, at: usize) -> f64 {
        v.get(at).map_or(f64::NAN, |v| v.num())
    }

    /// The onset of the edge chosen, if one is and the table has it.
    pub fn onset(v: &Params) -> Option<f64> {
        let element = ELEMENT_CHOICES.get(v.get(Self::ELEMENT)?.choice()).filter(|e| **e != "None")?;
        crate::spectrum::edge_onset(element, EDGE_NAMES.get(v.get(Self::EDGE)?.choice())?)
    }

    /// The window the settings stand for, in eV: what is set, and for an end left Auto what the
    /// edge gives.
    pub fn window(v: &Params) -> Option<(f64, f64)> {
        let (from, to) = (Self::bound(v, Self::FROM), Self::bound(v, Self::TO));
        let onset = Self::onset(v);
        let end = onset.map(|o| o - Self::BEFORE);
        let to = if to.is_nan() { end? } else { to };
        let from = if from.is_nan() { to - onset.map_or(0.0, |o| (o * 0.1).clamp(20.0, 60.0)) } else { from };
        (from < to).then_some((from, to))
    }

    /// The window as the box is named: "Power law 640–700 eV".
    fn name(from: f64, to: f64, unit: &str) -> String {
        let n = |x: f64| if (x - x.round()).abs() < 0.05 { format!("{x:.0}") } else { format!("{x:.1}") };
        format!("Power law {}–{} {unit}", n(from), n(to))
    }

    /// Why the settings give no window on this axis.
    fn why(v: &Params, axis: &EnergyAxis) -> &'static str {
        match Self::window(v) {
            None => "Set From and To",
            Some((from, to)) if power_law_channels(axis, from, to).is_none() => "Window off the axis",
            _ => "",
        }
    }
}

impl BoxDef for Background {
    fn id(&self) -> &'static str {
        "background"
    }
    fn name(&self) -> &'static str {
        "Background"
    }
    fn group(&self) -> &'static str {
        "Spectrum"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SPECTRUM_IMAGE, name: "Spectrum image", kind: DataKind::SpectrumImage, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::SPECTRUM_IMAGE.to_string(), name: "Spectrum image".to_string(), kind: DataKind::SpectrumImage }]
    }
    fn params(&self, inputs: &[Vec<Feed>]) -> Vec<ParamDef> {
        let (min, max) = fed(inputs).map_or((-1e6, 1e6), |(_, _, e, _)| (e.offset.min(e.end()), e.offset.max(e.end())));
        let kind = Kind::Auto { min, max, log: false, int: false, unit: Unit::None };
        vec![
            ParamDef { label: "From", kind: kind.clone(), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "To", kind, default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "Element", kind: Kind::Choice(ELEMENT_CHOICES), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Edge", kind: Kind::Choice(EDGE_NAMES), default: Value::Choice(4), show_if: None },
        ]
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(s @ Shape::SpectrumImage { .. }) => s.clone(),
            _ => Shape::Unknown(DataKind::SpectrumImage),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let sig = signal_in(job)?;
        let why = Self::why(job.v, &sig.energy);
        if !why.is_empty() {
            return Err(FilterError::Msg(why.into()));
        }
        let (from, to) = Self::window(job.v).unwrap();
        let window = power_law_channels(&sig.energy, from, to).unwrap();
        let fit = controlled(job, |ctl| fit_power_law(&sig, window, ctl)).map_err(failed)?;
        let first = fit.channels.start;
        let made = Arc::new(sig.background_removed(fit.a, fit.r, first));
        Ok(job.wanted.iter().map(|wanted| wanted.then(|| Data::SpectrumImage(made.clone()))).collect())
    }
    fn main_input(&self) -> Option<usize> {
        Some(0)
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
    fn runs(&self, _: &Params) -> Runs {
        Runs::Background
    }
    fn spectrum_marks(&self, v: &Params) -> SpectrumMarks {
        let name = |v: &Params| {
            let (el, edge) = (ELEMENT_CHOICES.get(v.get(Self::ELEMENT)?.choice())?, EDGE_NAMES.get(v.get(Self::EDGE)?.choice())?);
            Some(format!("{el} {edge}"))
        };
        SpectrumMarks { window: Self::window(v), lines: Self::onset(v).zip(name(v)).into_iter().collect(), ..Default::default() }
    }
    fn summary(&self, v: &Params, inputs: &[Vec<Feed>]) -> String {
        match (Self::window(v), fed(inputs)) {
            (Some((from, to)), Some((_, _, axis, _))) => Self::name(from, to, &axis.unit),
            (Some((from, to)), None) => Self::name(from, to, "eV"),
            _ => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::made_up::{run, signal};
    use super::*;
    use crate::graph::Pass;
    use crate::spectrum::store::{Backing, Store};
    use crate::spectrum::{EelsSignal, EnergyAxis, LossKind};

    /// A 6 x 4 scan of 400-channel spectra from 1000 eV in 1 eV steps: at each pixel a power law
    /// (whose size and exponent change over the scan) and above 1300 eV an edge, a step of 300
    /// counts that falls away, and nothing else.
    fn cube() -> (EelsSignal, Vec<f64>, Vec<f64>) {
        let (nx, ny, ne) = (6usize, 4usize, 400usize);
        let (mut data, mut a, mut r) = (Vec::new(), Vec::new(), Vec::new());
        for y in 0..ny {
            for x in 0..nx {
                let (pa, pr) = ((1.0 + 0.3 * x as f64 + 0.2 * y as f64) * 1e11, 2.5 + 0.1 * x as f64 + 0.05 * y as f64);
                a.push(pa);
                r.push(pr);
                for e in 0..ne {
                    let ev = 1000.0 + e as f64;
                    let edge = if ev >= 1300.0 { 300.0 * (-(ev - 1300.0) / 80.0).exp() } else { 0.0 };
                    data.extend(((pa * ev.powf(-pr) + edge) as f32).to_le_bytes());
                }
            }
        }
        let mut s = signal();
        s.kind = LossKind::CoreLoss;
        s.nx = nx;
        s.ny = ny;
        s.ne = ne;
        s.energy = EnergyAxis { offset: 1000.0, dispersion: 1.0, unit: "eV".into(), channels: ne, calibrated: true };
        s.store = Store { px: crate::reader::Px::F32, nx, ne, data: Backing::Dense(data) };
        (s, a, r)
    }

    fn settings(from: f64, to: f64, element: usize, edge: usize) -> Params {
        vec![Value::Num(from), Value::Num(to), Value::Choice(element), Value::Choice(edge)]
    }

    fn spectrum_image(made: Result<Made, FilterError>) -> Arc<EelsSignal> {
        match made.unwrap().into_iter().next().flatten() {
            Some(Data::SpectrumImage(s)) => s,
            _ => panic!("a spectrum image"),
        }
    }

    #[test]
    fn the_power_law_is_taken_off_and_the_edge_is_left() {
        let (s, _, _) = cube();
        let sig = Arc::new(s);
        let (made, _) = run(&Background, &sig, &settings(1200.0, 1290.0, 0, 0), Pass::Full, &Default::default());
        let out = spectrum_image(made);
        assert_eq!((out.nx, out.ny, out.ne), (6, 4, 400));
        for (x, y) in [(0, 0), (3, 2), (5, 3)] {
            let (before, after) = (sig.spectrum(x, y).unwrap(), out.spectrum(x, y).unwrap());
            // Zero below the window.
            assert!(after[..200].iter().all(|&v| v == 0.0));
            for e in 200..400 {
                let edge = if e >= 300 { 300.0 * (-((e - 300) as f64) / 80.0).exp() } else { 0.0 };
                // The two-area fit of a power law is close, not exact: within 0.3 % of the signal.
                let tol = 0.003 * before[e] as f64 + 0.5;
                assert!((after[e] - edge).abs() <= tol, "pixel {x},{y} channel {e}: {} for {edge} (was {})", after[e], before[e]);
            }
        }
    }

    #[test]
    fn an_edge_places_the_window_before_it() {
        // Fe L2,3 is at 708 eV: the window is the 70.8 eV (kept to 60) before 703 eV.
        let fe = crate::spectrum::edges::ELEMENT_CHOICES.iter().position(|e| *e == "Fe").unwrap();
        let (from, to) = Background::window(&settings(f64::NAN, f64::NAN, fe, 4)).unwrap();
        assert!((from - 643.0).abs() < 1e-9 && (to - 703.0).abs() < 1e-9, "{from} {to}");
        // What is set stays.
        assert_eq!(Background::window(&settings(600.0, f64::NAN, fe, 4)), Some((600.0, 703.0)));
        assert_eq!(Background::window(&settings(f64::NAN, 690.0, fe, 4)), Some((630.0, 690.0)));
        // Nothing to go on.
        assert_eq!(Background::window(&settings(f64::NAN, f64::NAN, 0, 4)), None);
        assert_eq!(Background::window(&settings(f64::NAN, 100.0, 0, 4)), None);
    }

    #[test]
    fn a_window_the_data_cannot_have_says_so() {
        let (s, _, _) = cube();
        let sig = Arc::new(s);
        let (made, _) = run(&Background, &sig, &settings(f64::NAN, f64::NAN, 0, 4), Pass::Full, &Default::default());
        assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Set From and To"));
        let (made, _) = run(&Background, &sig, &settings(5000.0, 5100.0, 0, 4), Pass::Full, &Default::default());
        assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Window off the axis"));
    }

    #[test]
    fn it_is_named_by_its_window_and_runs_in_the_background() {
        let feed = vec![vec![Feed { shape: Shape::SpectrumImage { nx: 2, ny: 2, energy: EnergyAxis { offset: 500.0, dispersion: 0.5, unit: "eV".into(), channels: 1000, calibrated: true }, step: None }, v: Vec::new() }]];
        assert_eq!(Background.summary(&settings(640.0, 700.0, 0, 4), &feed), "Power law 640–700 eV");
        assert_eq!(Background.summary(&settings(f64::NAN, f64::NAN, 0, 4), &feed), "");
        assert_eq!((Background.runs(&Vec::new()), Background.follows()), (Runs::Background, Some(0)));
    }
}
