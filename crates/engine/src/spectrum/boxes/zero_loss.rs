//! Where the zero-loss peak sits at every pixel of a low-loss spectrum image, and how wide it is.

use std::sync::Arc;

use super::{controlled, failed, fed, signal_in, EnergyWindow};
use crate::graph::{BoxDef, Data, DataKind, Feed, Image, InputDef, Job, Made, OutputDef, Part, Runs, Shape, Values};
use crate::filters::{FilterError, ParamDef, Params, Quality, Shading};
use crate::spectrum::zero_loss;

/// The zero-loss peak at every pixel: its place in eV (Shift) and its width at half the maximum
/// (Width). It runs in the background, the spectrum image being read through once.
pub struct ZeroLossPeak;

impl ZeroLossPeak {
    pub const SPECTRUM_IMAGE: &'static str = "spectrum_image";
    pub const SHIFT: &'static str = "shift";
    pub const WIDTH: &'static str = "width";

    fn values(output: usize) -> Values {
        match output {
            0 => Values { unit: "eV".into(), look: Shading::Signed(fsb_colormaps::Colormap::ICEBURN) },
            _ => Values { unit: "eV".into(), look: Shading::Image },
        }
    }
}

impl BoxDef for ZeroLossPeak {
    fn id(&self) -> &'static str {
        "zero_loss_peak"
    }
    fn name(&self) -> &'static str {
        "Zero-loss peak"
    }
    fn group(&self) -> &'static str {
        "Spectrum"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SPECTRUM_IMAGE, name: "Spectrum image", kind: DataKind::SpectrumImage, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![
            OutputDef { key: Self::SHIFT.to_string(), name: "Shift".to_string(), kind: DataKind::Image },
            OutputDef { key: Self::WIDTH.to_string(), name: "Width".to_string(), kind: DataKind::Image },
        ]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        (0..2)
            .map(|o| match fed(inputs) {
                Some((nx, ny, _, step)) => Shape::Image { info: EnergyWindow::info(nx, ny, step), frames: 1, values: Self::values(o) },
                None => Shape::Unknown(DataKind::Image),
            })
            .collect()
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let sig = signal_in(job)?;
        let (shift, width) = controlled(job, |ctl| zero_loss(&sig, ctl)).map_err(failed)?;
        let step = (sig.spatial.unit == "nm").then(|| (sig.spatial.dx, sig.spatial.unit.clone()));
        let info = Arc::new(EnergyWindow::info(sig.nx, sig.ny, &step));
        let image = |data: Vec<f32>, o: usize| Image { data: data.into(), w: sig.nx, h: sig.ny, frames: 1, part: Part::whole(sig.nx, sig.ny, 1), info: info.clone(), values: Self::values(o) };
        let (shift, width) = (image(shift, 0), image(width, 1));
        Ok(job.wanted.iter().enumerate().map(|(o, wanted)| wanted.then(|| Data::Image(if o == 0 { shift.clone() } else { width.clone() }))).collect())
    }
    fn available(&self, inputs: &[Vec<Feed>]) -> bool {
        fed(inputs).is_none_or(|(_, _, e, _)| e.offset.min(e.end()) <= 0.0 && e.offset.max(e.end()) >= 0.0)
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
    use super::super::made_up::signal;
    use super::*;
    use crate::graph::Slot;
    use crate::spectrum::store::{Backing, Store};
    use crate::spectrum::{EelsSignal, EnergyAxis, LossKind};

    /// An 8 x 6 scan of 200-channel spectra: a Gaussian zero-loss peak whose place and width
    /// change from pixel to pixel, on a small floor.
    pub(crate) fn cube() -> (EelsSignal, Vec<f64>, Vec<f64>) {
        let (nx, ny, ne) = (8usize, 6usize, 200usize);
        let (mut data, mut at, mut fwhm) = (Vec::new(), Vec::new(), Vec::new());
        for y in 0..ny {
            for x in 0..nx {
                let c = 100.0 + 0.37 * x as f64 - 0.52 * y as f64 + 0.11 * ((x * y) % 3) as f64;
                let w = 3.0 + 0.2 * x as f64 + 0.15 * y as f64;
                at.push(c);
                fwhm.push(w * 2.0 * (2.0 * 2f64.ln()).sqrt());
                for e in 0..ne {
                    let g = 5000.0 * (-((e as f64 - c) / w).powi(2) / 2.0).exp() + 20.0;
                    data.extend((g as f32).to_le_bytes());
                }
            }
        }
        let energy = EnergyAxis { offset: -50.0, dispersion: 0.5, unit: "eV".into(), channels: ne, calibrated: true };
        let mut s = signal();
        s.kind = LossKind::LowLoss;
        s.nx = nx;
        s.ny = ny;
        s.ne = ne;
        s.energy = energy;
        s.store = Store { px: crate::reader::Px::F32, nx, ne, data: Backing::Dense(data) };
        (s, at, fwhm)
    }

    fn images(made: Result<Made, FilterError>) -> (Image, Image) {
        let mut it = made.unwrap().into_iter();
        match (it.next().flatten(), it.next().flatten()) {
            (Some(Data::Image(a)), Some(Data::Image(b))) => (a, b),
            _ => panic!("two images"),
        }
    }

    #[test]
    fn peaks_at_known_places_and_widths_are_found() {
        let (s, at, fwhm) = cube();
        let sig = Arc::new(s);
        let none = Vec::new();
        let inputs = [vec![crate::graph::Wired { data: crate::graph::In::One(Data::SpectrumImage(sig.clone())), v: &none }]];
        let (stop, progress, note) = (crate::filters::Stop::never(), std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
        let job = Job { inputs: &inputs, v: &none, wanted: &[true, true], pass: crate::graph::Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &crate::filters::NoChannels, kept: &Slot::default(), room: &|_| true };
        let (shift, width) = images(ZeroLossPeak.run(&job, &mut |_: Made, _: Quality| {}));
        assert_eq!((shift.w, shift.h, shift.values.unit.as_str(), width.values.unit.as_str()), (8, 6, "eV", "eV"));
        for i in 0..48 {
            // Shift is the highest channel's energy: on the axis, within half a channel of the peak.
            let want = -50.0 + at[i] * 0.5;
            let on_axis = (shift.data[i] as f64 + 50.0) / 0.5;
            assert!((on_axis - on_axis.round()).abs() < 1e-4 && (shift.data[i] as f64 - want).abs() <= 0.25 + 1e-4, "shift {i}: {} for {want}", shift.data[i]);
            let w = fwhm[i] * 0.5;
            assert!((width.data[i] as f64 - w).abs() <= 0.02 * w, "width {i}: {} for {w}", width.data[i]);
        }
    }

    #[test]
    fn the_places_set_aside_find_a_fraction_of_a_channel() {
        let (s, at, _) = cube();
        for i in 0..48 {
            let spectrum: Vec<f32> = s.spectrum(i % 8, i / 8).unwrap().iter().map(|&v| v as f32).collect();
            let p = crate::spectrum::peak_of(&spectrum, 0, 200).unwrap();
            assert!((p.at(crate::spectrum::Place::Parabola) - at[i]).abs() <= 0.02, "parabola {i}: {} for {}", p.parabola, at[i]);
            assert!((p.at(crate::spectrum::Place::Mass) - at[i]).abs() <= 0.03, "mass {i}: {} for {}", p.mass, at[i]);
            assert_eq!(p.at(crate::spectrum::Place::Channel), at[i].round());
        }
    }

    #[test]
    fn it_is_offered_for_an_axis_that_includes_zero() {
        let feed = |offset: f64| vec![vec![Feed { shape: Shape::SpectrumImage { nx: 2, ny: 2, energy: EnergyAxis { offset, dispersion: 0.5, unit: "eV".into(), channels: 100, calibrated: true }, step: None }, v: Vec::new() }]];
        assert!(ZeroLossPeak.available(&feed(-10.0)));
        assert!(!ZeroLossPeak.available(&feed(100.0)));
        assert!(ZeroLossPeak.available(&[]));
        assert_eq!((ZeroLossPeak.runs(&Vec::new()), ZeroLossPeak.follows(), ZeroLossPeak.default_output(&Vec::new())), (Runs::Background, Some(0), 0));
    }

    #[test]
    fn spectra_that_are_not_peaked_give_nothing() {
        let flat = vec![1.0f32; 200];
        assert!(crate::spectrum::peak_of(&flat, 0, 200).is_some_and(|p| p.width.is_nan()));
        assert!(crate::spectrum::peak_of(&vec![0.0; 200], 0, 200).is_none());
    }
}
