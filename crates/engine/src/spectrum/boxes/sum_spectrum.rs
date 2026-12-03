//! The summed spectrum of a spectrum image, or of a rectangle of it.

use std::sync::Arc;

use super::{controlled, failed, fed, signal_in};
use crate::graph::{BoxDef, Curves, Data, DataKind, Feed, InputDef, Job, Made, OutputDef, Shape};
use crate::layers::{FilterError, Kind, ParamDef, Params, Quality, Value};
use crate::spectrum::session::limit;
use crate::spectrum::Rect;

/// The spectrum summed over Area, two corners in scan pixels; left empty it is the whole image.
pub struct SumSpectrum;

impl SumSpectrum {
    pub const SPECTRUM_IMAGE: &'static str = "spectrum_image";
    pub const SPECTRUM: &'static str = "spectrum";
    /// The place of its setting.
    pub const AREA: usize = 0;

    /// The rectangle of scan pixels the corners lie in, both included, held to the scan. None
    /// when Area is empty.
    pub(super) fn area(v: &Params, nx: usize, ny: usize) -> Option<Rect> {
        let Some(Value::Weights(w)) = v.get(Self::AREA) else { return None };
        let [x0, y0, x1, y1] = w.get(..4)?.try_into().ok()?;
        let at = |a: f64, n: usize| (a.floor().max(0.0) as usize).min(n.saturating_sub(1));
        let (xa, xb, ya, yb) = (at(x0.min(x1), nx), at(x0.max(x1), nx), at(y0.min(y1), ny), at(y0.max(y1), ny));
        Some(Rect { x: xa, y: ya, w: xb - xa + 1, h: yb - ya + 1 })
    }
}

impl BoxDef for SumSpectrum {
    fn id(&self) -> &'static str {
        "sum_spectrum"
    }
    fn name(&self) -> &'static str {
        "Sum spectrum"
    }
    fn group(&self) -> &'static str {
        "Spectrum"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SPECTRUM_IMAGE, name: "Spectrum image", kind: DataKind::SpectrumImage, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::SPECTRUM.to_string(), name: "Spectrum".to_string(), kind: DataKind::Spectrum }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![ParamDef { label: "Area", kind: Kind::Points, default: Value::Weights(Vec::new()), show_if: None }]
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match fed(inputs) {
            Some((_, _, e, _)) => Shape::Spectrum { n: e.channels, curves: 1, unit: e.unit.clone() },
            None => Shape::Unknown(DataKind::Spectrum),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let sig = signal_in(job)?;
        let rect = Self::area(job.v, sig.nx, sig.ny).unwrap_or(Rect::full(sig.nx, sig.ny));
        let sum = controlled(job, |ctl| sig.sum_spectrum(rect, limit(), ctl)).map_err(failed)?;
        let made = Arc::new(Curves { start: sig.energy.offset, step: sig.energy.dispersion, unit: sig.energy.unit.clone(), value_unit: "counts".into(), each: vec![("Sum".to_string(), sum)] });
        Ok(job.wanted.iter().map(|wanted| wanted.then(|| Data::Spectrum(made.clone()))).collect())
    }
    fn summary(&self, v: &Params, inputs: &[Vec<Feed>]) -> String {
        let (nx, ny) = fed(inputs).map_or((usize::MAX, usize::MAX), |(nx, ny, ..)| (nx, ny));
        match Self::area(v, nx, ny) {
            Some(r) => format!("{} × {} at ({}, {})", r.w, r.h, r.x, r.y),
            None => "Whole image".into(),
        }
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
}

#[cfg(test)]
mod tests {
    use super::super::made_up::{run, signal};
    use super::*;
    use crate::graph::Slot;
    use crate::layers::Params;
    use crate::spectrum::EelsSignal;

    fn curves(sig: &Arc<EelsSignal>, v: &Params) -> Arc<Curves> {
        match run(&SumSpectrum, sig, v, crate::graph::Pass::Full, &Slot::default()).0.unwrap().into_iter().next().flatten() {
            Some(Data::Spectrum(c)) => c,
            _ => panic!("no spectrum"),
        }
    }

    #[test]
    fn a_rectangle_sums_as_a_picked_one_does() {
        let sig = Arc::new(signal());
        // The whole image.
        let all = curves(&sig, &vec![Value::Weights(Vec::new())]);
        assert_eq!((all.start, all.step, all.unit.as_str(), all.each.len(), all.each[0].1.len()), (100.0, 0.5, "eV", 1, 40));
        let want: f64 = (0..6).flat_map(|y| (0..8).map(move |x| (x, y))).map(|(x, y)| sig.spectrum(x, y).unwrap()[10]).sum();
        assert!((all.each[0].1[10] - want).abs() < 1e-6 * want);
        // Three by two at (1, 1), from two corners in any order.
        for corners in [vec![1.2, 1.7, 3.5, 2.1], vec![3.0, 2.0, 1.0, 1.0]] {
            let c = curves(&sig, &vec![Value::Weights(corners)]);
            let want: f64 = (1..3).flat_map(|y| (1..4).map(move |x| (x, y))).map(|(x, y)| sig.spectrum(x, y).unwrap()[10]).sum();
            assert!((c.each[0].1[10] - want).abs() < 1e-6 * want);
        }
        assert_eq!(SumSpectrum.summary(&vec![Value::Weights(vec![1.0, 1.0, 3.0, 2.0])], &[]), "3 × 2 at (1, 1)");
    }
}
