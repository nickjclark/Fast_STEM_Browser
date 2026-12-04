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
    fn first_row_of(&self) -> Option<DataKind> {
        Some(DataKind::SpectrumImage)
    }
    /// The settings stay as they are on the next spectrum image: a line it does not reach says so.
    fn carry(&self, _: &Params, _: &mut Params, _: &[Vec<Feed>]) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::super::made_up::{run, signal};
    use super::*;
    use crate::graph::{Pass, Slot};
    use crate::spectrum::EelsSignal;

    fn index_of(symbol: &str) -> usize {
        ELEMENTS.iter().position(|e| e.symbol == symbol).unwrap() + 1
    }

    fn line_index(name: &str) -> usize {
        LINE_NAMES.iter().position(|l| *l == name).unwrap() + 1
    }

    fn settings(symbol: &str, line: Option<&str>, width: f64) -> Params {
        vec![Value::Choice(index_of(symbol)), Value::Choice(line.map_or(0, line_index)), Value::Num(width)]
    }

    /// A spectrum image in keV, 0 to 10 in 10 eV channels, whose pixels hold a peak at Fe Ka
    /// (6.4039) as high as the pixel's number plus one, and a flat background of 1.
    fn eds() -> EelsSignal {
        let mut s = signal();
        let (ne, dispersion) = (1000, 0.01);
        s.ne = ne;
        s.energy = EnergyAxis { offset: 0.0, dispersion, unit: "keV".into(), channels: ne, calibrated: true };
        let mut data = Vec::new();
        for p in 0..s.nx * s.ny {
            for c in 0..ne {
                let at = c as f64 * dispersion;
                let peak = (-((at - 6.4039) / 0.05).powi(2)).exp();
                data.extend((1.0 + (p + 1) as f32 * peak as f32).to_le_bytes());
            }
        }
        s.store = crate::spectrum::store::Store { px: crate::reader::Px::F32, nx: s.nx, ne, data: crate::spectrum::store::Backing::Dense(data) };
        s
    }

    fn map_of(sig: &Arc<EelsSignal>, v: &Params) -> Result<Image, FilterError> {
        match run(&ElementMap, sig, v, Pass::Full, &Slot::default()).0?.into_iter().next().flatten() {
            Some(Data::Image(i)) => Ok(i),
            _ => panic!("no image"),
        }
    }

    #[test]
    fn a_peak_at_a_line_gives_that_elements_map() {
        let sig = Arc::new(eds());
        let v = settings("Fe", None, f64::NAN);
        let plan = ElementMap::plan(&v, &sig.energy).unwrap();
        assert_eq!((plan.element, plan.line), ("Fe", "Ka"));
        let img = map_of(&sig, &v).unwrap();
        // Each pixel: the channels' background plus its peak, so the map rises with the pixel's number.
        let n = plan.channels.len() as f32;
        assert!(n > 5.0);
        for (p, v) in img.data.iter().enumerate() {
            assert!(*v >= n + (p + 1) as f32 * 2.0, "pixel {p}: {v}");
        }
        assert!(img.data.windows(2).all(|w| w[1] > w[0]));
        // An element with no peak is flat: the background alone.
        let img = map_of(&sig, &settings("Cu", None, f64::NAN)).unwrap();
        let flat = ElementMap::plan(&settings("Cu", None, f64::NAN), &sig.energy).unwrap().channels.len() as f32;
        assert!(img.data.iter().all(|v| (*v - flat).abs() < 1e-3));
    }

    #[test]
    fn auto_takes_the_strongest_line_in_range_and_a_named_line_its_own() {
        let axis = eds().energy;
        let at = |v: &Params| ElementMap::plan(v, &axis);
        assert_eq!(at(&settings("Fe", None, f64::NAN)).unwrap().line, "Ka");
        assert_eq!(at(&settings("Pt", None, f64::NAN)).unwrap().line, "La");
        let kb = at(&settings("Fe", Some("Kb"), f64::NAN)).unwrap();
        assert_eq!((kb.line, kb.energy), ("Kb", 7.058));
        // A line the element has not, one outside the axis, and no element.
        assert!(at(&settings("Fe", Some("Ma"), f64::NAN)).is_err());
        assert_eq!(at(&settings("Au", Some("Ka"), f64::NAN)), Err("Line out of range"));
        assert_eq!(at(&vec![Value::Choice(0), Value::Choice(0), Value::Num(f64::NAN)]), Err("No element"));
    }

    #[test]
    fn the_default_window_is_exspys_and_a_width_replaces_it() {
        // Mn Ka resolves to 130 eV, and 2 x that is the window.
        assert!((fwhm_kev(MN_KA) - 0.130).abs() < 1e-12);
        let axis = eds().energy;
        let p = ElementMap::plan(&settings("Fe", None, f64::NAN), &axis).unwrap();
        let w = 2.0 * fwhm_kev(6.4039);
        assert!((p.window.1 - p.window.0 - w).abs() < 1e-12 && (w - 0.2696).abs() < 1e-3);
        let p = ElementMap::plan(&settings("Fe", None, 0.5), &axis).unwrap();
        assert!((p.window.1 - p.window.0 - 0.5).abs() < 1e-12);
        // Channels as HyperSpy slices them: each end's nearest channel, the last one left out.
        let eds_ev = EnergyAxis { offset: 0.0, dispersion: 10.0, unit: "eV".into(), channels: 1000, calibrated: true };
        assert_eq!(ElementMap::plan(&settings("Fe", None, f64::NAN), &eds_ev).unwrap().channels, p_channels(6.4039 - w / 2.0, 6.4039 + w / 2.0));
    }

    fn p_channels(lo: f64, hi: f64) -> Range<usize> {
        ((lo * 100.0).round() as usize)..((hi * 100.0).round() as usize)
    }

    #[test]
    fn the_marks_are_the_window_the_line_and_the_other_lines_in_range() {
        let axis = eds().energy;
        let m = ElementMap.spectrum_marks_on(&settings("Fe", None, f64::NAN), &axis);
        let (a, b) = m.window.unwrap();
        let w = 2.0 * fwhm_kev(6.4039);
        assert!((a - (6.4039 - w / 2.0)).abs() < 1e-9 && (b - (6.4039 + w / 2.0)).abs() < 1e-9);
        assert_eq!(m.lines, vec![(6.4039, "Fe Ka".to_string())]);
        assert!(m.faint.contains(&(7.058, "Fe Kb".to_string())) && m.faint.contains(&(0.7045, "Fe La".to_string())) && m.faint.iter().all(|f| f.1 != "Fe Ka"));
        // On an axis in eV the energies are in eV, and a named line is the one marked.
        let ev = EnergyAxis { offset: 0.0, dispersion: 10.0, unit: "eV".into(), channels: 1000, calibrated: true };
        let m = ElementMap.spectrum_marks_on(&settings("Fe", Some("Kb"), 0.5), &ev);
        assert!(m.lines.len() == 1 && m.lines[0].1 == "Fe Kb" && (m.lines[0].0 - 7058.0).abs() < 1e-6);
        assert!(m.faint.iter().any(|f| f.1 == "Fe Ka" && (f.0 - 6403.9).abs() < 1e-6) && m.faint.iter().all(|f| f.1 != "Fe Kb"));
        assert!((m.window.unwrap().1 - m.window.unwrap().0 - 500.0).abs() < 1e-6);
        // No element, or a line out of range: nothing.
        assert_eq!(ElementMap.spectrum_marks_on(&vec![Value::Choice(0), Value::Choice(0), Value::Num(f64::NAN)], &axis), SpectrumMarks::default());
        assert_eq!(ElementMap.spectrum_marks_on(&settings("Au", Some("Ka"), f64::NAN), &axis), SpectrumMarks::default());
    }

    #[test]
    fn the_summary_names_the_line() {
        let sig = eds();
        let feeds = vec![vec![Feed { shape: Shape::SpectrumImage { nx: sig.nx, ny: sig.ny, energy: sig.energy.clone(), step: None }, v: Vec::new() }]];
        assert_eq!(ElementMap.summary(&settings("Fe", None, f64::NAN), &feeds), "Fe Ka");
        assert_eq!(ElementMap.summary(&settings("Fe", Some("Kb"), f64::NAN), &[]), "Fe Kb");
        assert_eq!(ElementMap.summary(&settings("Fe", None, f64::NAN), &[]), "Fe");
        assert_eq!(ElementMap.summary(&vec![Value::Choice(0), Value::Choice(0), Value::Num(f64::NAN)], &feeds), "None");
    }
}
