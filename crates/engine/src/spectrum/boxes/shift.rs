//! A spectrum image with each spectrum moved along the energy axis by the amount a map gives.

use std::sync::Arc;

use super::{fed, signal_in};
use crate::graph::{BoxDef, Data, DataKind, Feed, In, InputDef, Job, Made, OutputDef, Shape};
use crate::filters::{FilterError, ParamDef, Params, Quality};

/// The spectrum image with the spectrum at each pixel moved down the energy axis by the
/// Shift map's value there, in eV: a pixel whose zero-loss peak sat at +2 eV has its spectrum
/// moved down by 2 eV. The energy axis stays the input's. Making the result is instant; the
/// numbers are worked out as they are read.
pub struct ShiftEnergy;

impl ShiftEnergy {
    pub const SPECTRUM_IMAGE: &'static str = "spectrum_image";
    pub const SHIFT: &'static str = "shift";
}

impl BoxDef for ShiftEnergy {
    fn id(&self) -> &'static str {
        "shift_energy"
    }
    fn name(&self) -> &'static str {
        "Shift energy"
    }
    fn group(&self) -> &'static str {
        "Spectrum"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![
            InputDef { key: Self::SPECTRUM_IMAGE, name: "Spectrum image", kind: DataKind::SpectrumImage, optional: false, many: false, per_wire: Vec::new() },
            InputDef { key: Self::SHIFT, name: "Shift", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() },
        ]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::SPECTRUM_IMAGE.to_string(), name: "Spectrum image".to_string(), kind: DataKind::SpectrumImage }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(s @ Shape::SpectrumImage { .. }) => s.clone(),
            _ => Shape::Unknown(DataKind::SpectrumImage),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let sig = signal_in(job)?;
        let Some(In::One(Data::Image(map))) = job.inputs.get(1).and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if (map.w, map.h) != (sig.nx, sig.ny) || map.frames != 1 {
            return Err(FilterError::Msg("sizes differ".into()));
        }
        let per_channel = sig.energy.dispersion;
        let by: Vec<f32> = map.data.iter().map(|&e| if e.is_finite() { (e as f64 / per_channel) as f32 } else { 0.0 }).collect();
        let made = Arc::new(sig.shifted(by));
        Ok(job.wanted.iter().map(|wanted| wanted.then(|| Data::SpectrumImage(made.clone()))).collect())
    }
    fn main_input(&self) -> Option<usize> {
        Some(0)
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
    /// A reduced copy of the map would shift every pixel by the wrong amount.
    fn full_only(&self, _: &Params) -> bool {
        true
    }
    fn summary(&self, _: &Params, inputs: &[Vec<Feed>]) -> String {
        match (fed(inputs), inputs.get(1).and_then(|w| w.first()).map(|f| &f.shape)) {
            (Some((nx, ny, ..)), Some(Shape::Image { info, .. })) if (info.w, info.h) != (nx, ny) => "sizes differ".into(),
            _ => String::new(),
        }
    }
}

#[cfg(test)]
#[path = "shift_tests.rs"]
mod tests;
