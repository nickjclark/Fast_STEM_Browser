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
#[path = "zero_loss_tests.rs"]
mod tests;
