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
#[path = "background_tests.rs"]
mod tests;
