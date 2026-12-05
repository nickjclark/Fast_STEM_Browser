//! The map of one element from an EDS spectrum image: the counts in the window round its X-ray line.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use super::{controlled, failed, fed, signal_in, EnergyWindow};
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, InputDef, Job, Made, OutputDef, Part, Shape, SpectrumMarks, Values};
use crate::filters::{FilterError, Kind, ParamDef, Params, Quality, Value};
use crate::spectrum::xray_lines::{Element, XrayLine, ELEMENTS, LINE_NAMES};
use crate::spectrum::{limit, EnergyAxis, Rect};

/// The map of an element: the counts at each pixel in a window of energies round its line. Line
/// Auto is the strongest line inside the energy range; Width Auto is exspy's default window, twice
/// the line's width at half maximum (a detector resolving Mn Ka to 130 eV, widening with energy).
pub struct ElementMap;

/// The line of the element Mn Ka the detector's resolution is quoted at, in keV, and that
/// resolution in eV.
const MN_KA: f64 = 5.8987;
const RESOLUTION_MN_KA: f64 = 130.0;
/// The window's width as a multiple of the line's width at half maximum.
const WINDOW_FWHMS: f64 = 2.0;

/// What the settings stand for on one energy axis.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub element: &'static str,
    pub line: &'static str,
    /// The line's energy in keV.
    pub energy: f64,
    /// The window in keV.
    pub window: (f64, f64),
    pub channels: Range<usize>,
}

/// The width of a detector's peak at half its height, in keV, at a line of this energy in keV.
pub fn fwhm_kev(energy: f64) -> f64 {
    (2.5 * (energy - MN_KA) * 1000.0 + RESOLUTION_MN_KA * RESOLUTION_MN_KA).max(1.0).sqrt() / 1000.0
}

/// How many of the axis' units make a keV; None when the axis is in neither.
fn per_kev(axis: &EnergyAxis) -> Option<f64> {
    match axis.unit.trim() {
        "keV" => Some(1.0),
        "eV" => Some(1000.0),
        _ => None,
    }
}

impl ElementMap {
    pub const SPECTRUM_IMAGE: &'static str = "spectrum_image";
    pub const IMAGE: &'static str = "image";
    /// The places of its settings.
    pub const ELEMENT: usize = 0;
    pub const LINE: usize = 1;
    pub const WIDTH: usize = 2;

    /// The names the Element setting offers: None, then every element.
    fn element_names() -> &'static [&'static str] {
        static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
        NAMES.get_or_init(|| std::iter::once("None").chain(ELEMENTS.iter().map(|e| e.symbol)).collect())
    }

    /// The names the Line setting offers: Auto, then every line.
    fn line_names() -> &'static [&'static str] {
        static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
        NAMES.get_or_init(|| std::iter::once("Auto").chain(LINE_NAMES.iter().copied()).collect())
    }

    /// The element the setting names.
    fn element(v: &Params) -> Option<&'static Element> {
        ELEMENTS.get(v.get(Self::ELEMENT)?.choice().checked_sub(1)?)
    }

    /// The line the setting names, or None for Auto.
    fn named_line(v: &Params) -> Option<&'static str> {
        LINE_NAMES.get(v.get(Self::LINE)?.choice().checked_sub(1)?).copied()
    }

    /// The window width set in keV; None for Auto.
    fn width(v: &Params) -> Option<f64> {
        v.get(Self::WIDTH).map(|w| w.num()).filter(|w| !w.is_nan() && *w > 0.0)
    }

    /// The channels from the window as HyperSpy slices them: the channel nearest each end, the
    /// last one left out; at least one.
    fn channels(axis: &EnergyAxis, lo: f64, hi: f64) -> Range<usize> {
        let at = |e: f64| (((e - axis.offset) / axis.dispersion).round().max(0.0) as usize).min(axis.channels);
        let (a, b) = (at(lo), at(hi));
        let a = a.min(axis.channels.saturating_sub(1));
        a..b.max(a + 1)
    }

    /// The element's lines that lie inside the axis.
    pub fn lines_in_range(element: &'static Element, axis: &EnergyAxis) -> Vec<&'static XrayLine> {
        let Some(k) = per_kev(axis) else { return Vec::new() };
        let (lo, hi) = (axis.offset.min(axis.end()), axis.offset.max(axis.end()));
        element.lines.iter().filter(|l| l.energy * k >= lo && l.energy * k <= hi).collect()
    }

    /// The line and window the settings give on this axis, or what is wrong.
    pub fn plan(v: &Params, axis: &EnergyAxis) -> Result<Plan, &'static str> {
        let element = Self::element(v).ok_or("No element")?;
        let k = per_kev(axis).ok_or("Energy axis not in eV or keV")?;
        let in_range = Self::lines_in_range(element, axis);
        let line = match Self::named_line(v) {
            Some(name) => element.lines.iter().find(|l| l.name == name).ok_or("No such line")?,
            // The strongest; the higher of equals, which is the K line of an element with K and L.
            None => in_range.iter().copied().max_by(|a, b| a.weight.total_cmp(&b.weight).then(a.energy.total_cmp(&b.energy))).ok_or("No line in range")?,
        };
        if !in_range.contains(&line) {
            return Err("Line out of range");
        }
        let width = Self::width(v).unwrap_or(WINDOW_FWHMS * fwhm_kev(line.energy));
        let window = (line.energy - width / 2.0, line.energy + width / 2.0);
        let channels = Self::channels(axis, window.0 * k, window.1 * k);
        Ok(Plan { element: element.symbol, line: line.name, energy: line.energy, window, channels })
    }
}

impl BoxDef for ElementMap {
    fn id(&self) -> &'static str {
        "element_map"
    }
    fn name(&self) -> &'static str {
        "Element map"
    }
    fn group(&self) -> &'static str {
        "Spectrum"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SPECTRUM_IMAGE, name: "Spectrum image", kind: DataKind::SpectrumImage, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::IMAGE.to_string(), name: "Image".to_string(), kind: DataKind::Image }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Element", kind: Kind::Choice(Self::element_names()), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Line", kind: Kind::Choice(Self::line_names()), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Width", kind: Kind::Auto { min: 0.001, max: 5.0, log: true, int: false, unit: crate::filters::Unit::Text("keV") }, default: Value::Num(f64::NAN), show_if: None },
        ]
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match fed(inputs) {
            Some((nx, ny, _, step)) => Shape::Image { info: EnergyWindow::info(nx, ny, step), frames: 1, values: Values::counts() },
            None => Shape::Unknown(DataKind::Image),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let sig = signal_in(job)?;
        let plan = Self::plan(job.v, &sig.energy).map_err(|e| FilterError::Msg(e.into()))?;
        let values = controlled(job, |ctl| sig.window_image(Rect::full(sig.nx, sig.ny), plan.channels.clone(), limit(), ctl)).map_err(failed)?;
        let step = (sig.spatial.unit == "nm").then(|| (sig.spatial.dx, sig.spatial.unit.clone()));
        let info = EnergyWindow::info(sig.nx, sig.ny, &step);
        let data: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        let made = Image { data: data.into(), w: sig.nx, h: sig.ny, frames: 1, part: Part::whole(sig.nx, sig.ny, 1), info: Arc::new(info), values: Values::counts() };
        Ok(job.wanted.iter().map(|wanted| wanted.then(|| Data::Image(made.clone()))).collect())
    }
    fn summary(&self, v: &Params, inputs: &[Vec<Feed>]) -> String {
        let Some(element) = Self::element(v) else { return "None".into() };
        let line = match fed(inputs) {
            Some((_, _, axis, _)) => Self::plan(v, axis).ok().map(|p| p.line),
            None => Self::named_line(v),
        };
        match line {
            Some(l) => format!("{} {l}", element.symbol),
            None => element.symbol.to_string(),
        }
    }
    fn spectrum_marks_on(&self, v: &Params, axis: &EnergyAxis) -> SpectrumMarks {
        let (Ok(plan), Some(element), Some(k)) = (Self::plan(v, axis), Self::element(v), per_kev(axis)) else { return SpectrumMarks::default() };
        let faint = Self::lines_in_range(element, axis).into_iter().filter(|l| l.name != plan.line).map(|l| (l.energy * k, format!("{} {}", plan.element, l.name))).collect();
        SpectrumMarks { window: Some((plan.window.0 * k, plan.window.1 * k)), lines: vec![(plan.energy * k, format!("{} {}", plan.element, plan.line))], faint }
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
    fn image_of(&self) -> Option<DataKind> {
        Some(DataKind::SpectrumImage)
    }
    /// The settings stay as they are on the next spectrum image: a line it does not reach says so.
    fn carry(&self, _: &Params, _: &mut Params, _: &[Vec<Feed>]) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "element_map_tests.rs"]
mod tests;
