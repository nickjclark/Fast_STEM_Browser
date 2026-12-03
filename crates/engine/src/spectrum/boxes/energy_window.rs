//! The image of a spectrum image summed over an energy window.

use std::ops::Range;
use std::sync::{Arc, Weak};

use super::{controlled, failed, fed, signal_in};
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, InputDef, Job, Made, OutputDef, Part, Pass, Shape, Values};
use crate::layers::{FilterError, ImageInfo, Kind, ParamDef, Params, Quality, Unit, Value};
use crate::spectrum::session::limit;
use crate::spectrum::{EelsSignal, EnergyAxis, EnergyIndex, Rect};

/// The image of the energy window From to To. Both left Auto is every channel, which is called
/// Sum. Its quick pass takes the window from the energy table, whose nearest stored channels may
/// differ from the ones asked for; the full pass is exact.
pub struct EnergyWindow;

/// The table a box keeps, with the spectrum image it was built from; None when it could not be
/// built, so that windows are read from the file.
struct Table {
    of: Weak<EelsSignal>,
    ix: Option<Arc<EnergyIndex>>,
}

impl EnergyWindow {
    pub const SPECTRUM_IMAGE: &'static str = "spectrum_image";
    pub const IMAGE: &'static str = "image";
    /// The places of its settings.
    pub const FROM: usize = 0;
    pub const TO: usize = 1;

    /// From and To as set; NaN for Auto.
    fn bounds(v: &Params) -> (f64, f64) {
        let at = |i: usize| v.get(i).map_or(f64::NAN, |v| v.num());
        (at(Self::FROM), at(Self::TO))
    }

    /// The channels the settings stand for: all of them when both are Auto, and the ends of the
    /// axis where only one is.
    pub(super) fn channels(v: &Params, axis: &EnergyAxis) -> Range<usize> {
        let (from, to) = Self::bounds(v);
        if from.is_nan() && to.is_nan() {
            return 0..axis.channels;
        }
        let last = axis.energy(axis.channels.saturating_sub(1));
        axis.channels_between(if from.is_nan() { axis.offset } else { from }, if to.is_nan() { last } else { to })
    }

    /// The window as the image is named: "1830–1900 eV", or "Sum" for every channel.
    fn name(channels: &Range<usize>, axis: &EnergyAxis) -> String {
        if *channels == (0..axis.channels) {
            return "Sum".into();
        }
        let (a, b) = (axis.energy(channels.start), axis.energy(channels.end));
        let d = if axis.dispersion < 0.1 { 2 } else if axis.dispersion < 1.0 { 1 } else { 0 };
        format!("{a:.d$}–{b:.d$} {}", axis.unit)
    }

    /// The image's size and pixel size: the scan's, in nm when it has that.
    pub(super) fn info(nx: usize, ny: usize, step: &Option<(f64, String)>) -> ImageInfo {
        let (scale, unit) = match step {
            Some((dx, unit)) if unit == "nm" => (Some(*dx), "nm".to_string()),
            _ => (None, String::new()),
        };
        ImageInfo { w: nx, h: ny, scale, unit, ..Default::default() }
    }
}

impl BoxDef for EnergyWindow {
    fn id(&self) -> &'static str {
        "energy_window"
    }
    fn name(&self) -> &'static str {
        "Energy window"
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
    fn params(&self, inputs: &[Vec<Feed>]) -> Vec<ParamDef> {
        let (min, max) = fed(inputs).map_or((-1e6, 1e6), |(_, _, e, _)| (e.offset.min(e.end()), e.offset.max(e.end())));
        let kind = Kind::Auto { min, max, log: false, int: false, unit: Unit::None };
        vec![
            ParamDef { label: "From", kind: kind.clone(), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "To", kind, default: Value::Num(f64::NAN), show_if: None },
        ]
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match fed(inputs) {
            Some((nx, ny, _, step)) => Shape::Image { info: Self::info(nx, ny, step), frames: 1, values: Values::counts() },
            None => Shape::Unknown(DataKind::Image),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let sig = signal_in(job)?;
        let channels = Self::channels(job.v, &sig.energy);
        // The table, made on the first run and kept for as long as the box is, unless windows are
        // quick without one. One made for another spectrum image is made again.
        let ix = if sig.quick_windows() {
            None
        } else {
            let kept = job.kept.get::<Table>().filter(|t| Weak::ptr_eq(&t.of, &Arc::downgrade(&sig)));
            match kept {
                Some(t) => t.ix.clone(),
                None => {
                    let built = controlled(job, |ctl| EnergyIndex::build(&sig, limit() / 2, ctl));
                    let ix = match built {
                        Ok(ix) => Some(Arc::new(ix)),
                        Err(crate::spectrum::SpectrumError::Cancelled) => return Err(FilterError::Cancelled),
                        // Windows are read from the file instead: slower, but they work.
                        Err(_) => None,
                    };
                    job.kept.put(ix.as_ref().map_or(0, |i| i.memory_bytes() as u64), Table { of: Arc::downgrade(&sig), ix: ix.clone() });
                    ix
                }
            }
        };
        let quick = job.pass == Pass::Quick;
        let (values, exact) = match &ix {
            Some(ix) if quick || ix.step() == 1 => ix.window(channels.clone()).map(|(img, info)| (img, info.exact)).map_err(failed)?,
            Some(ix) => (controlled(job, |ctl| ix.exact_window(&sig, channels.clone(), limit(), ctl)).map_err(failed)?, true),
            None => (controlled(job, |ctl| sig.window_image(Rect::full(sig.nx, sig.ny), channels.clone(), limit(), ctl)).map_err(failed)?, true),
        };
        if !exact {
            *job.note.lock().unwrap() = Some(format!("≈ {}", Self::name(&channels, &sig.energy)));
        }
        let step = (sig.spatial.unit == "nm").then(|| (sig.spatial.dx, sig.spatial.unit.clone()));
        let info = Self::info(sig.nx, sig.ny, &step);
        let data: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        let made = Image { data: data.into(), w: sig.nx, h: sig.ny, frames: 1, part: Part::whole(sig.nx, sig.ny, 1), info: Arc::new(info), values: Values::counts() };
        Ok(job.wanted.iter().map(|wanted| wanted.then(|| Data::Image(made.clone()))).collect())
    }
    fn summary(&self, v: &Params, inputs: &[Vec<Feed>]) -> String {
        match fed(inputs) {
            Some((_, _, axis, _)) => Self::name(&Self::channels(v, axis), axis),
            None => match Self::bounds(v) {
                (a, b) if a.is_nan() && b.is_nan() => "Sum".into(),
                (a, b) => format!("{}–{}", if a.is_nan() { "start".into() } else { a.to_string() }, if b.is_nan() { "end".into() } else { b.to_string() }),
            },
        }
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
    fn first_row_of(&self) -> Option<DataKind> {
        Some(DataKind::SpectrumImage)
    }
    fn edit_label(&self) -> Option<&'static str> {
        Some("Edit energy window")
    }
    fn quick_differs(&self) -> bool {
        true
    }
    /// The window as it was is kept where the next spectrum image has those energies, and is
    /// Auto where it does not.
    fn carry(&self, from: &Params, to: &mut Params, inputs: &[Vec<Feed>]) -> bool {
        let Some((_, _, axis, _)) = fed(inputs) else { return false };
        let (lo, hi) = (axis.offset.min(axis.end()), axis.offset.max(axis.end()));
        for at in [Self::FROM, Self::TO] {
            let x = from.get(at).map_or(f64::NAN, |v| v.num());
            if let Some(slot) = to.get_mut(at) {
                *slot = Value::Num(if x >= lo && x <= hi { x } else { f64::NAN });
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::super::made_up::{run, signal};
    use super::*;
    use crate::graph::Slot;

    /// Each scan position's sum over `channels`.
    fn window_sums(channels: Range<usize>) -> Vec<f32> {
        let s = signal();
        let mut out = Vec::new();
        for y in 0..s.ny {
            for x in 0..s.nx {
                out.push(s.spectrum(x, y).unwrap()[channels.clone()].iter().sum::<f64>() as f32);
            }
        }
        out
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-3 * y.abs().max(1.0))
    }

    fn image_of(made: Result<Made, FilterError>) -> Image {
        match made.unwrap().into_iter().next().flatten() {
            Some(Data::Image(i)) => i,
            _ => panic!("no image"),
        }
    }

    fn window(from: f64, to: f64) -> Params {
        vec![Value::Num(from), Value::Num(to)]
    }

    fn feeds(sig: &EelsSignal) -> Vec<Vec<Feed>> {
        vec![vec![Feed { shape: Shape::SpectrumImage { nx: sig.nx, ny: sig.ny, energy: sig.energy.clone(), step: Some((0.25, "nm".into())) }, v: Vec::new() }]]
    }

    #[test]
    fn the_image_follows_the_energy_window() {
        let sig = Arc::new(signal());
        let kept = Slot::default();
        // Both Auto: every channel, called Sum.
        let (made, note) = run(&EnergyWindow, &sig, &window(f64::NAN, f64::NAN), Pass::Full, &kept);
        let img = image_of(made);
        assert!(close(&img.data, &window_sums(0..40)));
        assert_eq!((img.w, img.h, img.frames, note), (8, 6, 1, None));
        assert_eq!((img.info.scale, img.info.unit.as_str(), img.values.unit.as_str()), (Some(0.25), "nm", ""));
        assert_eq!(EnergyWindow.summary(&window(f64::NAN, f64::NAN), &feeds(&sig)), "Sum");
        // A window: the image of its channels, named by their energies. The table is kept.
        let v = window(104.0, 107.0);
        let img = image_of(run(&EnergyWindow, &sig, &v, Pass::Full, &kept).0);
        assert!(close(&img.data, &window_sums(8..15)));
        assert!(kept.bytes() > 0);
        assert_eq!(EnergyWindow.summary(&v, &feeds(&sig)), "104.0–107.5 eV");
        // The quick pass of a table that stores every channel is exact too, and says nothing.
        let (made, note) = run(&EnergyWindow, &sig, &v, Pass::Quick, &kept);
        assert!(close(&image_of(made).data, &window_sums(8..15)) && note.is_none());
        // One end Auto runs to the end of the axis.
        let img = image_of(run(&EnergyWindow, &sig, &window(115.0, f64::NAN), Pass::Full, &kept).0);
        assert!(close(&img.data, &window_sums(30..40)));
    }

    #[test]
    fn a_table_that_skips_gives_a_rough_quick_image_and_an_exact_full_one() {
        let sig = Arc::new(signal());
        let table = (1500..20000).step_by(100).find_map(|lim| EnergyIndex::build(&sig, lim, &crate::spectrum::Control::none()).ok().filter(|ix| ix.step() > 1)).expect("a limit that skips channels");
        let (step, stored) = (table.step(), table.window(8..15).unwrap());
        assert!(!stored.1.exact);
        let kept = Slot::default();
        kept.put(table.memory_bytes() as u64, Table { of: Arc::downgrade(&sig), ix: Some(Arc::new(table)) });
        let v = window(104.0, 107.0);
        let (made, note) = run(&EnergyWindow, &sig, &v, Pass::Quick, &kept);
        let quick: Vec<f32> = stored.0.iter().map(|&x| x as f32).collect();
        assert!(close(&image_of(made).data, &quick), "step {step}");
        assert_eq!(note.as_deref(), Some("≈ 104.0–107.5 eV"));
        let (made, note) = run(&EnergyWindow, &sig, &v, Pass::Full, &kept);
        assert!(close(&image_of(made).data, &window_sums(8..15)) && note.is_none());
        // The table is not made again.
        assert!(kept.get::<Table>().is_some_and(|t| t.ix.as_ref().is_some_and(|i| i.step() == step)));
    }

    #[test]
    fn the_window_is_kept_where_the_next_file_has_its_energies() {
        let sig = signal();
        let feeds = feeds(&sig);
        let mut to = window(f64::NAN, f64::NAN);
        assert!(!EnergyWindow.carry(&window(104.0, 107.0), &mut to, &feeds));
        assert_eq!(to[0].num(), 104.0);
        assert_eq!(to[1].num(), 107.0);
        EnergyWindow.carry(&window(1830.0, 1900.0), &mut to, &feeds);
        assert!(to[0].num().is_nan() && to[1].num().is_nan());
        EnergyWindow.carry(&window(110.0, 1900.0), &mut to, &feeds);
        assert!(to[0].num() == 110.0 && to[1].num().is_nan());
    }
}
