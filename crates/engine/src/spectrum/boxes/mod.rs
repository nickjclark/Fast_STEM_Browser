//! The spectrum image's boxes for the node graph: an energy window, a summed spectrum, the zero-loss
//! peak, a shift of the energy axis, the background under an edge, and PCA and NMF.

mod element_map;
mod background;
mod energy_window;
mod reduce;
mod shift;
mod sum_spectrum;
mod zero_loss;

pub use element_map::ElementMap;
pub use background::Background;
pub use energy_window::EnergyWindow;
pub use reduce::SpectrumReduce;
pub use shift::ShiftEnergy;
pub use sum_spectrum::SumSpectrum;
pub use zero_loss::ZeroLossPeak;

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{Control, EelsSignal, SpectrumError};
use crate::graph::{Data, Feed, In, Job, Shape};
use crate::filters::FilterError;

/// The spectrum image wired into input 0 of a box.
fn signal_in(job: &Job) -> Result<Arc<EelsSignal>, FilterError> {
    match job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) {
        Some(In::One(Data::SpectrumImage(s))) => Ok(s.clone()),
        _ => Err(FilterError::Msg("no spectrum image".into())),
    }
}

/// What is known of the spectrum image wired into a box: its scan size and energy axis.
fn fed(inputs: &[Vec<Feed>]) -> Option<(usize, usize, &super::EnergyAxis, &Option<(f64, String)>)> {
    match inputs.first()?.first().map(|f| &f.shape)? {
        Shape::SpectrumImage { nx, ny, energy, step } => Some((*nx, *ny, energy, step)),
        _ => None,
    }
}

/// A spectrum call's failure as a box's.
fn failed(e: SpectrumError) -> FilterError {
    match e {
        SpectrumError::Cancelled => FilterError::Cancelled,
        e => FilterError::Msg(e.to_string()),
    }
}

/// Run `f` with a control that stops with the job and reports to its bar.
fn controlled<T>(job: &Job, f: impl FnOnce(&Control) -> T) -> T {
    let stop = || job.stop.stale();
    let report = |_: &'static str, frac: f64| job.progress.store((frac.clamp(0.0, 1.0) * 1000.0) as u32, Ordering::Relaxed);
    f(&Control::new(&stop, &report))
}

/// What the boxes' tests are given: an 8 x 6 scan of 40-channel spectra, held in memory, and a
/// way to run a box on it.
#[cfg(test)]
pub(super) mod made_up {
    use std::sync::atomic::AtomicU32;
    use std::sync::{Arc, Mutex};

    use crate::graph::{BoxDef, Data, In, Job, Made, Pass, Slot, Wired};
    use crate::filters::{NoChannels, Params, Quality, Stop};
    use crate::spectrum::store::{Backing, Store};
    use crate::spectrum::{Acquisition, EelsSignal, EnergyAxis, LossKind, Spatial, SpatialSource};

    /// Two peaks, whose heights change across the scan, on a flat background.
    pub fn signal() -> EelsSignal {
        let (nx, ny, ne) = (8, 6, 40);
        let mut data = Vec::with_capacity(nx * ny * ne * 4);
        for y in 0..ny {
            for x in 0..nx {
                for e in 0..ne {
                    let peak = |c: f64, w: f64| (-((e as f64 - c) / w).powi(2)).exp();
                    let v = 10.0 + (5.0 + x as f64) * 20.0 * peak(10.0, 2.0) + (3.0 + y as f64) * 30.0 * peak(28.0, 3.0);
                    data.extend((v as f32).to_le_bytes());
                }
            }
        }
        let energy = EnergyAxis { offset: 100.0, dispersion: 0.5, unit: "eV".into(), channels: ne, calibrated: true };
        EelsSignal {
            id: "test".into(),
            title: "test".into(),
            kind: LossKind::CoreLoss,
            nx,
            ny,
            ne,
            px: crate::reader::Px::F32,
            energy,
            spatial: Spatial { dx: 0.25, dy: 0.25, unit: "nm".into(), source: SpatialSource::None, field_over_size: None },
            acquisition: Acquisition::default(),
            missing_rows: 0,
            notes: Vec::new(),
            metadata: Arc::new(serde_json::Value::Null),
            store: Store { px: crate::reader::Px::F32, nx, ne, data: Backing::Dense(data) },
        }
    }

    /// What a box makes (first output) from a spectrum image with these settings, its kept slot,
    /// and the note it left.
    pub fn run(def: &dyn BoxDef, sig: &Arc<EelsSignal>, v: &Params, pass: Pass, kept: &Slot) -> (Result<Made, crate::filters::FilterError>, Option<String>) {
        let none = Vec::new();
        let inputs = [vec![Wired { data: In::One(Data::SpectrumImage(sig.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let job = Job { inputs: &inputs, v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept, room: &|_| true };
        let made = def.run(&job, &mut |_: Made, _: Quality| {});
        (made, note.into_inner().unwrap())
    }
}
