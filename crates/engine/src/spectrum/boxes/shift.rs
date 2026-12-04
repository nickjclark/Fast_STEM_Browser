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
mod tests {
    use std::sync::atomic::AtomicU32;
    use std::sync::Mutex;

    use super::super::made_up::signal;
    use super::*;
    use crate::graph::{Image, Part, Pass, Slot, Values, Wired};
    use crate::filters::{ImageInfo, NoChannels, Stop};
    use crate::spectrum::{EelsSignal, EnergyIndex, Rect};

    fn map(w: usize, h: usize, data: Vec<f32>) -> Image {
        Image { data: data.into(), w, h, frames: 1, part: Part::whole(w, h, 1), info: Arc::new(ImageInfo { w, h, ..Default::default() }), values: Values::counts() }
    }

    fn shifted_by(sig: &Arc<EelsSignal>, m: Image) -> Result<Arc<EelsSignal>, FilterError> {
        let none = Vec::new();
        let inputs = [vec![Wired { data: In::One(Data::SpectrumImage(sig.clone())), v: &none }], vec![Wired { data: In::One(Data::Image(m)), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let job = Job { inputs: &inputs, v: &none, wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &Slot::default(), room: &|_| true };
        match ShiftEnergy.run(&job, &mut |_: Made, _: Quality| {})?.into_iter().next().flatten() {
            Some(Data::SpectrumImage(s)) => Ok(s),
            _ => panic!("no spectrum image"),
        }
    }

    /// The input's spectrum at a pixel moved by `d` channels by hand: linear, zero outside.
    fn by_hand(sig: &EelsSignal, x: usize, y: usize, d: f64) -> Vec<f64> {
        let s = sig.spectrum(x, y).unwrap();
        (0..s.len())
            .map(|c| {
                let at = c as f64 + d;
                if at < 0.0 || at > (s.len() - 1) as f64 {
                    return 0.0;
                }
                let i = at.floor() as usize;
                if i + 1 < s.len() { s[i] + (s[i + 1] - s[i]) * (at - i as f64) } else { s[i] }
            })
            .collect()
    }

    #[test]
    fn each_pixel_moves_by_its_own_amount() {
        let sig = Arc::new(signal());
        // 0.5 eV a channel: 1 eV is two channels, 0.25 eV half a channel, a negative amount the other way.
        let amounts: Vec<f32> = (0..48).map(|i| [1.0, 0.25, -0.75, 0.0, 2.5, -1.0][i % 6]).collect();
        let out = shifted_by(&sig, map(8, 6, amounts.clone())).unwrap();
        assert_eq!((out.nx, out.ny, out.ne, out.energy.offset, out.energy.dispersion), (8, 6, 40, 100.0, 0.5));
        for (x, y) in [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (7, 5), (3, 4)] {
            let want = by_hand(&sig, x, y, amounts[y * 8 + x] as f64 / 0.5);
            let got = out.spectrum(x, y).unwrap();
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-4 * b.abs().max(1.0)), "pixel {x},{y}");
        }
        assert_eq!(out.memory_bytes(), 48 * 4);
        assert!(!out.quick_windows());
    }

    #[test]
    fn whole_channels_move_the_spectrum_exactly() {
        let sig = Arc::new(signal());
        // 1 eV is two channels at every pixel: a peak at channel 10 is at channel 8.
        let out = shifted_by(&sig, map(8, 6, vec![1.0; 48])).unwrap();
        let (a, b) = (sig.spectrum(2, 3).unwrap(), out.spectrum(2, 3).unwrap());
        for c in 0..38 {
            assert!((b[c] - a[c + 2]).abs() < 1e-4, "channel {c}");
        }
        assert_eq!((b[38], b[39]), (0.0, 0.0));
    }

    #[test]
    fn a_map_of_another_size_is_refused() {
        let sig = Arc::new(signal());
        match shifted_by(&sig, map(4, 6, vec![0.0; 24])) {
            Err(FilterError::Msg(m)) => assert_eq!(m, "sizes differ"),
            _ => panic!("should refuse"),
        }
    }

    #[test]
    fn an_energy_window_after_it_matches_one_on_a_cube_shifted_by_hand() {
        let sig = Arc::new(signal());
        let amounts: Vec<f32> = (0..48).map(|i| [1.0, 0.25, -0.75, 0.0, 2.5, -1.0][i % 6]).collect();
        let out = shifted_by(&sig, map(8, 6, amounts.clone())).unwrap();
        let index = EnergyIndex::build(&out, 1 << 20, &crate::spectrum::Control::none()).unwrap();
        let (window, _) = index.window(8..15).unwrap();
        let direct = out.window_image(Rect::full(8, 6), 8..15, 1 << 20, &crate::spectrum::Control::none()).unwrap();
        for y in 0..6 {
            for x in 0..8 {
                let hand: f64 = by_hand(&sig, x, y, amounts[y * 8 + x] as f64 / 0.5)[8..15].iter().sum();
                let i = y * 8 + x;
                assert!((window[i] - hand).abs() <= 1e-3 * hand.abs().max(1.0), "pixel {x},{y}: {} {}", window[i], hand);
                assert!((direct[i] - hand).abs() <= 1e-3 * hand.abs().max(1.0));
            }
        }
    }
}
