//! The PCA and NMF boxes for a spectrum image: components of its spectra, their maps over the
//! scan, and the spectrum image rebuilt from those ticked, or with those ticked taken away.

use std::sync::{Arc, Weak};

use super::energy_window::EnergyWindow;
use super::sum_spectrum::SumSpectrum;
use super::{controlled, fed, signal_in};
use crate::fourd::boxes::{WAYS, rebuild_of, rebuild_text, reporting, upgrade_rebuild};
use crate::fourd::reduce::Method;
use crate::graph::{BoxDef, Curves, Data, DataKind, Feed, Frames, Image, InputDef, Job, Made, OutputDef, Part, Runs, Shape, Values};
use crate::filters::{FilterError, Kind, ParamDef, Params, Quality, SlowReport, Unit, Value};
use crate::spectrum::{Comps, MOST_COMPS, rebuilt, removed, run_nmf, run_pca, whole_map};
use crate::spectrum::{EelsSignal, PcaRegion, Rect};

/// PCA or NMF of a spectrum image's spectra: all of them, or those In the rectangle and In the
/// energy window.
pub struct SpectrumReduce {
    method: Method,
}

/// What a box keeps: the components last found, and what they were found from and with.
struct Last {
    of: Weak<EelsSignal>,
    region: PcaRegion,
    method: Method,
    /// NMF's count of components; PCA finds the same whatever the count shown.
    k: usize,
    poisson: bool,
    /// The zero level, as its bits.
    level: Option<u32>,
    comps: Arc<Comps>,
}

impl SpectrumReduce {
    pub const SPECTRUM_IMAGE: &'static str = "spectrum_image";
    pub const MAPS: &'static str = "maps";
    pub const SPECTRA: &'static str = "spectra";
    pub const REBUILT: &'static str = "rebuilt";
    /// The places of its settings.
    pub const COMPONENTS: usize = 0;
    pub const IN_RECTANGLE: usize = 1;
    pub const RECTANGLE: usize = 2;
    pub const IN_WINDOW: usize = 3;
    pub const FROM: usize = 4;
    pub const TO: usize = 5;
    /// Rebuild from and First components, as earlier versions stored them: read into the ticks.
    pub const OLD_REBUILD: usize = 6;
    pub const OLD_FIRST: usize = 7;
    pub const POISSON: usize = 8;
    pub const ZERO_LEVEL: usize = 9;
    pub const LEVEL: usize = 10;
    /// Rebuild on or off, Keep or Remove, and the components ticked (from 1).
    pub const REBUILD: usize = 11;
    pub const WAY: usize = 12;
    pub const TICKED: usize = 13;

    pub fn pca() -> Self {
        SpectrumReduce { method: Method::Pca }
    }
    pub fn nmf() -> Self {
        SpectrumReduce { method: Method::Nmf }
    }

    /// How many components are asked for.
    fn components(v: &Params) -> usize {
        v.get(Self::COMPONENTS).map_or(4.0, |v| v.num()).round().clamp(1.0, MOST_COMPS as f64) as usize
    }

    fn ticked(v: &Params, at: usize) -> bool {
        v.get(at).is_some_and(|v| v.choice() & 1 == 1)
    }

    /// Whether the data is Poisson-weighted first: by default for NMF, not for PCA.
    fn poisson(&self, v: &Params) -> bool {
        v.get(Self::POISSON).map_or(self.method == Method::Nmf, |v| v.choice() & 1 == 1)
    }

    /// The zero level taken off every value, when Zero level is ticked.
    pub fn level(v: &Params) -> Option<f32> {
        Self::ticked(v, Self::ZERO_LEVEL).then(|| v.get(Self::LEVEL).map_or(0.0, |v| v.num()) as f32).filter(|l| l.is_finite())
    }

    /// Whether the ticked components are taken away, and those ticked (from 1), if the spectrum
    /// image is rebuilt.
    fn rebuild(v: &Params) -> Option<(bool, Vec<usize>)> {
        rebuild_of(v, Self::REBUILD, Self::WAY, Self::TICKED)
    }

    /// The scan positions and channels the settings leave for the decomposition. A rectangle
    /// of fewer than two positions across either way is the whole scan.
    fn region(v: &Params, sig: &EelsSignal) -> PcaRegion {
        let rect = Self::ticked(v, Self::IN_RECTANGLE).then(|| SumSpectrum::area(&v.get(Self::RECTANGLE).cloned().into_iter().collect(), sig.nx, sig.ny).filter(|r| r.w >= 2 && r.h >= 2)).flatten().unwrap_or(Rect::full(sig.nx, sig.ny));
        let channels = if Self::ticked(v, Self::IN_WINDOW) { EnergyWindow::channels(&shifted(v), &sig.energy) } else { 0..sig.ne };
        PcaRegion { rect, channels }
    }

    /// The components of `region` of `sig`: those kept where they were found for these settings,
    /// else found.
    fn found(&self, job: &Job, sig: &Arc<EelsSignal>, region: &PcaRegion, k: usize) -> Result<Arc<Comps>, FilterError> {
        let wanted_k = if self.method == Method::Nmf { k } else { 0 };
        let (poisson, level) = (self.poisson(job.v), Self::level(job.v));
        if let Some(l) = job.kept.get::<Last>() {
            if Weak::ptr_eq(&l.of, &Arc::downgrade(sig)) && l.region == *region && l.method == self.method && l.k == wanted_k && l.poisson == poisson && l.level == level.map(f32::to_bits) {
                return Ok(l.comps.clone());
            }
        }
        let made = match self.method {
            Method::Pca => controlled(job, |ctl| run_pca(sig, region, poisson, level, ctl)),
            Method::Nmf => reporting(job.progress, job.note, || run_nmf(sig, region, k, poisson, level, job.stop)),
        };
        let comps = Arc::new(made.map_err(|e| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) })?);
        let bytes = 4 * comps.spectra.iter().chain(&comps.maps).map(|m| m.len()).sum::<usize>() as u64;
        job.kept.put(bytes, Last { of: Arc::downgrade(sig), region: region.clone(), method: self.method, k: wanted_k, poisson, level: level.map(f32::to_bits), comps: comps.clone() });
        Ok(comps)
    }

    /// The channels and curves in the spectra, for the settings on a spectrum image of `channels`.
    fn spectra_size(v: &Params, axis: &crate::spectrum::EnergyAxis, k: usize) -> (usize, usize) {
        let n = if Self::ticked(v, Self::IN_WINDOW) { EnergyWindow::channels(&shifted(v), axis).len() } else { axis.channels };
        (n / n.div_ceil(2048).max(1), k)
    }
}

/// The settings with From and To in the places an energy window has them.
fn shifted(v: &Params) -> Params {
    vec![v.get(SpectrumReduce::FROM).cloned().unwrap_or(Value::Num(f64::NAN)), v.get(SpectrumReduce::TO).cloned().unwrap_or(Value::Num(f64::NAN))]
}

impl BoxDef for SpectrumReduce {
    fn id(&self) -> &'static str {
        if self.method == Method::Pca { "spectrum_pca" } else { "spectrum_nmf" }
    }
    fn name(&self) -> &'static str {
        if self.method == Method::Pca { "PCA" } else { "NMF" }
    }
    fn group(&self) -> &'static str {
        "Spectrum"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SPECTRUM_IMAGE, name: "Spectrum image", kind: DataKind::SpectrumImage, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![
            OutputDef { key: Self::MAPS.to_string(), name: "Maps".to_string(), kind: DataKind::Image },
            OutputDef { key: Self::SPECTRA.to_string(), name: "Spectra".to_string(), kind: DataKind::Spectrum },
            OutputDef { key: Self::REBUILT.to_string(), name: "Rebuilt".to_string(), kind: DataKind::SpectrumImage },
        ]
    }
    fn params(&self, inputs: &[Vec<Feed>]) -> Vec<ParamDef> {
        let (min, max) = fed(inputs).map_or((-1e6, 1e6), |(_, _, e, _)| (e.offset.min(e.end()), e.offset.max(e.end())));
        let energy = Kind::Auto { min, max, log: false, int: false, unit: Unit::None };
        let count = Kind::Num { min: 1.0, max: MOST_COMPS as f64, log: false, int: true, unit: Unit::None };
        vec![
            ParamDef { label: "Components", kind: count.clone(), default: Value::Num(4.0), show_if: None },
            ParamDef { label: "In the rectangle", kind: Kind::Flags(&["In the rectangle"]), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Rectangle", kind: Kind::Points, default: Value::Weights(Vec::new()), show_if: Some((Self::IN_RECTANGLE, &[1])) },
            ParamDef { label: "In the energy window", kind: Kind::Flags(&["In the energy window"]), default: Value::Choice(0), show_if: None },
            ParamDef { label: "From", kind: energy.clone(), default: Value::Num(f64::NAN), show_if: Some((Self::IN_WINDOW, &[1])) },
            ParamDef { label: "To", kind: energy, default: Value::Num(f64::NAN), show_if: Some((Self::IN_WINDOW, &[1])) },
            ParamDef { label: "Rebuild from", kind: Kind::Flags(&["Rebuild from"]), default: Value::Choice(0), show_if: Some((Self::OLD_REBUILD, &[])) },
            ParamDef { label: "First components", kind: count, default: Value::Num(1.0), show_if: Some((Self::OLD_REBUILD, &[])) },
            ParamDef { label: "Poisson", kind: Kind::Flags(&["Poisson"]), default: Value::Choice((self.method == Method::Nmf) as usize), show_if: None },
            ParamDef { label: "Zero level", kind: Kind::Flags(&["Zero level"]), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Level", kind: Kind::Typed { min: -1e12, max: 1e12, suffix: "" }, default: Value::Num(0.0), show_if: Some((Self::ZERO_LEVEL, &[1])) },
            ParamDef { label: "Rebuild", kind: Kind::Flags(&["Rebuild"]), default: Value::Choice(0), show_if: Some((Self::REBUILD, &[])) },
            ParamDef { label: "Keep or remove", kind: Kind::Choice(WAYS), default: Value::Choice(0), show_if: Some((Self::REBUILD, &[])) },
            ParamDef { label: "Rebuild components", kind: Kind::Points, default: Value::Weights(Vec::new()), show_if: None },
        ]
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(shape @ Shape::SpectrumImage { nx, ny, energy, step }) => {
                let (n, curves) = Self::spectra_size(v, energy, Self::components(v));
                vec![
                    Shape::Image { info: EnergyWindow::info(*nx, *ny, step), frames: curves, values: Values::counts() },
                    Shape::Spectrum { n, curves, unit: energy.unit.clone() },
                    shape.clone(),
                ]
            }
            _ => vec![Shape::Unknown(DataKind::Image), Shape::Unknown(DataKind::Spectrum), Shape::Unknown(DataKind::SpectrumImage)],
        }
    }

    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let sig = signal_in(job)?;
        if !job.wanted.iter().any(|w| *w) {
            return Ok(vec![None; 3]);
        }
        job.stop.check()?;
        let want = |o: usize| job.wanted.get(o).copied().unwrap_or(false);
        let region = Self::region(job.v, &sig);
        let k = Self::components(job.v);
        let comps = self.found(job, &sig, &region, k)?;
        // PCA keeps every component it found; the count asked for is how many are shown.
        let shown = if self.method == Method::Pca { k.min(comps.spectra.len()) } else { comps.spectra.len() };
        if let Some(s) = job.slow {
            *s.lock().unwrap() = SlowReport { scree: comps.scree.clone(), used: shown, suggested: comps.suggested.as_ref().map_or(0, |s| s.0), text: comps.notes.join("  ·  "), ..SlowReport::default() };
        }
        let maps = want(0).then(|| {
            let step = (sig.spatial.unit == "nm").then(|| (sig.spatial.dx, sig.spatial.unit.clone()));
            let info = EnergyWindow::info(sig.nx, sig.ny, &step);
            let data: Vec<f32> = comps.maps[..shown].iter().flat_map(|m| whole_map(m, comps.rect, sig.nx, sig.ny)).collect();
            Data::Image(Image { data: data.into(), w: sig.nx, h: sig.ny, frames: shown, part: Part::whole(sig.nx, sig.ny, 1), info: Arc::new(info), values: Values::counts() })
        });
        let spectra = want(1).then(|| {
            let each = comps.spectra[..shown].iter().enumerate().map(|(i, s)| (format!("{} {}", comps.method, i + 1), s.iter().map(|&x| x as f64).collect())).collect();
            Data::Spectrum(Arc::new(Curves { start: comps.energy.offset, step: comps.energy.dispersion, unit: comps.energy.unit.clone(), value_unit: String::new(), each }))
        });
        let rebuilt_data = if want(2) {
            let picked = Self::rebuild(job.v).map(|(remove, t)| (remove, t.iter().map(|c| c - 1).filter(|&c| c < shown).collect::<Vec<usize>>())).filter(|(_, t)| !t.is_empty());
            Some(match picked {
                Some((false, p)) if comps.rect == Rect::full(sig.nx, sig.ny) => Data::SpectrumImage(Arc::new(rebuilt(&sig, &comps, &p).map_err(FilterError::Msg)?)),
                Some((true, p)) if comps.rect == Rect::full(sig.nx, sig.ny) => Data::SpectrumImage(Arc::new(removed(&sig, &comps, &p, region.channels.clone()).map_err(FilterError::Msg)?)),
                Some(_) => {
                    *job.note.lock().unwrap() = Some("Only components of the whole image can be rebuilt".into());
                    Data::SpectrumImage(sig.clone())
                }
                None => Data::SpectrumImage(sig.clone()),
            })
        } else {
            None
        };
        Ok(vec![maps, spectra, rebuilt_data])
    }

    /// The energy range is kept where the next spectrum image has those energies, and is Auto
    /// where it does not. A decomposition waits for Run.
    fn carry(&self, from: &Params, to: &mut Params, inputs: &[Vec<Feed>]) -> bool {
        let mut window = shifted(to);
        EnergyWindow.carry(&shifted(from), &mut window, inputs);
        for (at, v) in [Self::FROM, Self::TO].into_iter().zip(window) {
            if let Some(slot) = to.get_mut(at) {
                *slot = v;
            }
        }
        false
    }
    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        let k = Self::components(v);
        let mut s = format!("{k} {}", if k == 1 { "component" } else { "components" });
        if Self::ticked(v, Self::IN_RECTANGLE) {
            s += ", In the rectangle";
        }
        if Self::ticked(v, Self::IN_WINDOW) {
            s += ", In the energy window";
        }
        if self.poisson(v) {
            s += ", Poisson";
        }
        if let Some(l) = Self::level(v) {
            s += &format!(", Zero level {l}");
        }
        if let Some(t) = Self::rebuild(v) {
            s += &format!(", {}", rebuild_text(t.0, &t.1));
        }
        s
    }
    fn main_input(&self) -> Option<usize> {
        Some(0)
    }
    fn frames(&self, _: &Params, _: &[Vec<Feed>]) -> Frames {
        Frames::Series { all_at_once: true }
    }
    fn runs(&self, _: &Params) -> Runs {
        Runs::OnRun
    }
    /// The rebuilt spectrum image is made from the components kept.
    fn readout_settings(&self, _: &Params) -> &'static [usize] {
        &[Self::REBUILD, Self::WAY, Self::TICKED]
    }
    fn rebuild_settings(&self) -> Option<(usize, usize, usize, usize)> {
        Some((Self::REBUILD, Self::WAY, Self::TICKED, Self::OLD_REBUILD))
    }
    /// Rebuild from the first N, as stored before, is the first N ticked.
    fn upgrade(&self, v: &mut Params) {
        upgrade_rebuild(v, (Self::OLD_REBUILD, Self::OLD_FIRST), (Self::REBUILD, Self::TICKED));
    }
    fn components(&self) -> Option<(&'static str, &'static str)> {
        Some((Self::MAPS, Self::SPECTRA))
    }
    fn zero_level(&self) -> Option<(usize, usize)> {
        Some((Self::ZERO_LEVEL, Self::LEVEL))
    }
    fn bar(&self) -> bool {
        true
    }
    /// A row that rebuilds leaves by the rebuilt spectrum image.
    fn default_output(&self, v: &Params) -> usize {
        if Self::rebuild(v).is_some() { 2 } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::super::made_up::{run, signal};
    use super::*;
    use crate::graph::{Boxes, Pass, Slot};
    use crate::spectrum::{Control, Floor, decompose_binned, nmf};
    use crate::filters::Stop;

    /// The settings, rebuilt from the first `rebuild` if given.
    fn settings(k: usize, rect: Option<[f64; 4]>, window: Option<(f64, f64)>, rebuild: Option<usize>) -> Params {
        let v = vec![
            Value::Num(k as f64),
            Value::Choice(rect.is_some() as usize),
            Value::Weights(rect.map_or(Vec::new(), |r| r.to_vec())),
            Value::Choice(window.is_some() as usize),
            Value::Num(window.map_or(f64::NAN, |w| w.0)),
            Value::Num(window.map_or(f64::NAN, |w| w.1)),
        ];
        match rebuild {
            Some(n) => ticks(v, &(1..=n).collect::<Vec<_>>(), false),
            None => v,
        }
    }

    /// `v` with the settings after it at PCA's defaults, up to `n` of them.
    fn padded(mut v: Params, n: usize) -> Params {
        let d = SpectrumReduce::pca().params(&[]);
        while v.len() < n {
            v.push(d[v.len()].default.clone());
        }
        v
    }

    /// `v` rebuilt from the components `t` (from 1), kept or taken away.
    fn ticks(v: Params, t: &[usize], remove: bool) -> Params {
        let mut v = padded(v, SpectrumReduce::TICKED + 1);
        v[SpectrumReduce::REBUILD] = Value::Choice(1);
        v[SpectrumReduce::WAY] = Value::Choice(remove as usize);
        v[SpectrumReduce::TICKED] = Value::Weights(t.iter().map(|c| *c as f64).collect());
        v
    }

    /// The settings with Poisson and the zero level as given.
    fn with(v: Params, poisson: bool, level: Option<f64>) -> Params {
        let mut v = padded(v, SpectrumReduce::LEVEL + 1);
        v[SpectrumReduce::POISSON] = Value::Choice(poisson as usize);
        v[SpectrumReduce::ZERO_LEVEL] = Value::Choice(level.is_some() as usize);
        v[SpectrumReduce::LEVEL] = Value::Num(level.unwrap_or(0.0));
        v
    }

    fn made(def: &SpectrumReduce, sig: &Arc<EelsSignal>, v: &Params, kept: &Slot) -> Made {
        // `run` asks for the first output only: ask for all three.
        let none = Vec::new();
        let inputs = [vec![crate::graph::Wired { data: crate::graph::In::One(Data::SpectrumImage(sig.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
        let job = Job { inputs: &inputs, v, wanted: &[true; 3], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &crate::filters::NoChannels, kept, room: &|_| true };
        def.run(&job, &mut |_: Made, _: Quality| {}).unwrap()
    }

    fn maps_of(m: &Made) -> &Image {
        match &m[0] {
            Some(Data::Image(i)) => i,
            _ => panic!("no maps"),
        }
    }

    fn curves_of(m: &Made) -> &Arc<Curves> {
        match &m[1] {
            Some(Data::Spectrum(c)) => c,
            _ => panic!("no spectra"),
        }
    }

    fn same(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        let range = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(worst <= 1e-5 * range, "worst difference {worst} of a range {range}");
    }

    /// What the maths finds for a region, by the same call.
    fn maths_pca(sig: &EelsSignal, region: &PcaRegion) -> Comps {
        run_pca(sig, region, false, None, &Control::none()).unwrap()
    }

    #[test]
    fn pca_gives_the_maths_maps_and_spectra() {
        let sig = Arc::new(signal());
        let want = maths_pca(&sig, &PcaRegion::full(&sig));
        let m = made(&SpectrumReduce::pca(), &sig, &settings(3, None, None, None), &Slot::default());
        let (maps, curves) = (maps_of(&m), curves_of(&m));
        assert_eq!((maps.w, maps.h, maps.frames, curves.each.len(), curves.each[0].1.len()), (8, 6, 3, 3, 40));
        assert_eq!((curves.start, curves.step, curves.unit.as_str(), curves.each[1].0.as_str()), (100.0, 0.5, "eV", "PCA 2"));
        same(&maps.data.to_vec(), &want.maps[..3].concat());
        for (i, (_, c)) in curves.each.iter().enumerate() {
            same(&c.iter().map(|&x| x as f32).collect::<Vec<_>>(), &want.spectra[i]);
        }
        // Not ticked, the data goes through.
        assert!(matches!(&m[2], Some(Data::SpectrumImage(s)) if Arc::ptr_eq(s, &sig)));
    }

    #[test]
    fn a_rectangle_and_an_energy_window_decompose_only_those() {
        let sig = Arc::new(signal());
        let region = PcaRegion { rect: Rect { x: 1, y: 1, w: 4, h: 3 }, channels: 4..30 };
        let want = maths_pca(&sig, &region);
        let v = settings(2, Some([1.0, 1.0, 4.5, 3.5]), Some((102.0, 114.5)), None);
        assert_eq!(SpectrumReduce::region(&v, &sig), region);
        let m = made(&SpectrumReduce::pca(), &sig, &v, &Slot::default());
        // The maps of a rectangle are placed in the whole image, as the image shows them.
        same(&maps_of(&m).data.to_vec()[..48], &whole_map(&want.maps[0], want.rect, 8, 6));
        let curves = curves_of(&m);
        assert_eq!((curves.each[0].1.len(), curves.start), (26, 102.0));
        // A rectangle under two across is the whole scan.
        assert_eq!(SpectrumReduce::region(&settings(2, Some([1.0, 1.0, 1.5, 3.5]), None, None), &sig).rect, Rect::full(8, 6));
    }

    #[test]
    fn nmf_finds_the_count_asked_for() {
        let sig = Arc::new(signal());
        let region = PcaRegion::full(&sig);
        let want = nmf(&sig, &region, 1, 3, true, Floor::none(), crate::spectrum::limit(), &Stop::never()).unwrap();
        let m = made(&SpectrumReduce::nmf(), &sig, &settings(3, None, None, None), &Slot::default());
        let (maps, curves) = (maps_of(&m), curves_of(&m));
        assert_eq!((maps.frames, curves.each.len(), curves.each[0].0.as_str()), (3, 3, "NMF 1"));
        assert_eq!(maps.data.len(), want.maps.concat().len());
        // Which component is which may differ between runs: the share each takes does not.
        let (mut a, mut b) = (want.share.clone(), made_share(&sig));
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-3), "{a:?} {b:?}");
    }

    fn made_share(sig: &Arc<EelsSignal>) -> Vec<f64> {
        run_nmf(sig, &PcaRegion::full(sig), 3, true, None, &Stop::never()).unwrap().share
    }

    #[test]
    fn the_data_rebuilds_from_the_first_components_and_only_for_the_whole_image() {
        let sig = Arc::new(signal());
        let kept = Slot::default();
        let want = {
            let c = maths_pca(&sig, &PcaRegion::full(&sig));
            rebuilt(&sig, &c, &[0, 1]).unwrap()
        };
        let m = made(&SpectrumReduce::pca(), &sig, &settings(3, None, None, Some(2)), &kept);
        let Some(Data::SpectrumImage(r)) = &m[2] else { panic!("no spectrum image") };
        assert!(!Arc::ptr_eq(r, &sig));
        for (x, y) in [(0, 0), (5, 3), (7, 5)] {
            same(&r.spectrum(x, y).unwrap().iter().map(|&v| v as f32).collect::<Vec<_>>(), &want.spectrum(x, y).unwrap().iter().map(|&v| v as f32).collect::<Vec<_>>());
        }
        // The components of a rectangle cannot rebuild it: the data goes through, with a note.
        let (made_rect, note) = run(&SpectrumReduce::pca(), &sig, &settings(3, Some([1.0, 1.0, 4.0, 4.0]), None, None), Pass::Full, &Slot::default());
        assert!(made_rect.is_ok() && note.is_none());
        let none = Vec::new();
        let inputs = [vec![crate::graph::Wired { data: crate::graph::In::One(Data::SpectrumImage(sig.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
        let v = settings(3, Some([1.0, 1.0, 4.0, 4.0]), None, Some(2));
        let job = Job { inputs: &inputs, v: &v, wanted: &[true; 3], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &crate::filters::NoChannels, kept: &Slot::default(), room: &|_| true };
        let out = SpectrumReduce::pca().run(&job, &mut |_: Made, _: Quality| {}).unwrap();
        assert!(matches!(&out[2], Some(Data::SpectrumImage(s)) if Arc::ptr_eq(s, &sig)));
        assert!(note.lock().unwrap().is_some());
    }

    #[test]
    fn a_rebuild_from_a_set_is_the_sum_of_its_maps_times_spectra_and_remove_is_the_rest() {
        let sig = Arc::new(signal());
        for (def, window) in [(SpectrumReduce::pca(), None), (SpectrumReduce::nmf(), None), (SpectrumReduce::pca(), Some((102.0, 114.5)))] {
            let kept = Slot::default();
            let keep = made(&def, &sig, &ticks(settings(3, None, window, None), &[1, 3], false), &kept);
            let c = found(&kept);
            let Some(Data::SpectrumImage(keep)) = &keep[2] else { panic!("no spectrum image") };
            let rest = made(&def, &sig, &ticks(settings(3, None, window, None), &[1, 3], true), &kept);
            let Some(Data::SpectrumImage(rest)) = &rest[2] else { panic!("no spectrum image") };
            assert_eq!(rest.ne, sig.ne);
            // The channels the components were found in, from the first.
            let start = if window.is_some() { SpectrumReduce::region(&settings(3, None, window, None), &sig).channels.start } else { 0 };
            for (x, y) in [(0, 0), (5, 3), (7, 5)] {
                let i = y * sig.nx + x;
                let part: Vec<f64> = (0..c.energy.channels).map(|j| c.maps[0][i] as f64 * c.spectra[0][j] as f64 + c.maps[2][i] as f64 * c.spectra[2][j] as f64).collect();
                let (got, data, left) = (keep.spectrum(x, y).unwrap(), sig.spectrum(x, y).unwrap(), rest.spectrum(x, y).unwrap());
                for j in 0..c.energy.channels {
                    assert!((got[j] - part[j]).abs() < 1e-4 * part[j].abs().max(1.0), "rebuilt {} against {}", got[j], part[j]);
                    assert!((left[start + j] - (data[start + j] - part[j])).abs() < 1e-3 * data[start + j].abs().max(1.0), "removed {} against {}", left[start + j], data[start + j] - part[j]);
                }
                // Outside the channels they were found in, the data as it was.
                for e in (0..sig.ne).filter(|e| *e < start || *e >= start + c.energy.channels) {
                    assert_eq!(left[e], data[e]);
                }
            }
        }
    }

    #[test]
    fn an_old_rebuild_from_the_first_n_loads_as_those_ticked() {
        let def: Arc<dyn BoxDef> = Arc::new(SpectrumReduce::nmf());
        let mut v = padded(settings(4, None, None, None), SpectrumReduce::TICKED + 1);
        v[SpectrumReduce::OLD_REBUILD] = Value::Choice(1);
        v[SpectrumReduce::OLD_FIRST] = Value::Num(2.0);
        def.upgrade(&mut v);
        assert_eq!((v[SpectrumReduce::REBUILD].choice(), v[SpectrumReduce::TICKED].numbers()), (1, vec![1, 2]));
        assert_eq!(def.default_output(&v), 2);
    }

    #[test]
    fn the_components_are_kept_until_the_region_or_the_data_changes() {
        let sig = Arc::new(signal());
        let (def, kept) = (SpectrumReduce::pca(), Slot::default());
        made(&def, &sig, &settings(3, None, None, None), &kept);
        let first = kept.get::<Last>().unwrap().comps.clone();
        assert!(kept.bytes() > 0);
        // Another count shown, and a rebuild, use the same components.
        made(&def, &sig, &settings(2, None, None, Some(2)), &kept);
        assert!(Arc::ptr_eq(&kept.get::<Last>().unwrap().comps, &first));
        // Another region makes new ones.
        made(&def, &sig, &settings(2, None, Some((102.0, 110.0)), None), &kept);
        assert!(!Arc::ptr_eq(&kept.get::<Last>().unwrap().comps, &first));
        // NMF finds new ones for another count.
        let (nmf_def, kept) = (SpectrumReduce::nmf(), Slot::default());
        made(&nmf_def, &sig, &settings(2, None, None, None), &kept);
        let two = kept.get::<Last>().unwrap().comps.clone();
        made(&nmf_def, &sig, &settings(3, None, None, None), &kept);
        assert!(!Arc::ptr_eq(&kept.get::<Last>().unwrap().comps, &two));
    }

    /// The spectra as a matrix, positions by channels, each value as `f` makes it.
    fn dense(sig: &EelsSignal, f: impl Fn(f64) -> f64) -> Vec<Vec<f64>> {
        (0..sig.ny).flat_map(|y| (0..sig.nx).map(move |x| (x, y))).map(|(x, y)| sig.spectrum(x, y).unwrap().into_iter().map(&f).collect()).collect()
    }

    /// Each value divided by the square roots of its position's and its channel's totals, and those
    /// factors.
    fn scaled(a: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>) {
        let p = a[0].len();
        let rows: Vec<f64> = a.iter().map(|r| r.iter().sum::<f64>()).collect();
        let cols: Vec<f64> = (0..p).map(|j| a.iter().map(|r| r[j]).sum::<f64>()).collect();
        let inv = |t: f64| if t > 0.0 { 1.0 / t.sqrt() } else { 0.0 };
        (a.iter().enumerate().map(|(i, r)| r.iter().enumerate().map(|(j, v)| v * inv(rows[i]) * inv(cols[j])).collect()).collect(), cols.iter().map(|c| inv(*c)).collect())
    }

    /// The eigenvalues of A^T A, largest first, and the first eigenvector.
    fn eigen(a: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
        let p = a[0].len();
        let mut g = faer::Mat::<f64>::zeros(p, p);
        for r in a {
            for j in 0..p {
                for k in 0..p {
                    g[(j, k)] += r[j] * r[k];
                }
            }
        }
        let e = g.self_adjoint_eigen(faer::Side::Lower).unwrap();
        ((0..p).rev().map(|c| e.S().column_vector()[c]).collect(), (0..p).map(|j| e.U()[(j, p - 1)]).collect())
    }

    fn cosine(a: &[f64], b: &[f64]) -> f64 {
        let d: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        d.abs() / (a.iter().map(|x| x * x).sum::<f64>() * b.iter().map(|y| y * y).sum::<f64>()).sqrt()
    }

    /// The components the box last found.
    fn found(kept: &Slot) -> Arc<Comps> {
        kept.get::<Last>().unwrap().comps.clone()
    }

    /// PCA's shares and first spectrum against the eigenvalues and first eigenvector of `a` (scaled
    /// back by `back` on each channel).
    fn pca_is(c: &Comps, a: &[Vec<f64>], back: Option<&[f64]>) {
        let (vals, first) = eigen(a);
        let total: f64 = vals.iter().map(|v| v.max(0.0)).sum();
        for k in 0..3 {
            let want = vals[k] / total;
            assert!((c.share[k] - want).abs() < 1e-4 * want.max(1e-3), "component {k}: {} against {want}", c.share[k]);
        }
        let got: Vec<f64> = c.spectra[0].iter().enumerate().map(|(j, v)| *v as f64 * back.map_or(1.0, |b| b[j])).collect();
        assert!(cosine(&got, &first) > 0.9999, "first spectrum {}", cosine(&got, &first));
    }

    /// How far `c`'s fit is from `a`, as a share of `a`'s size, each value scaled by `f` (position, channel).
    fn misfit(c: &Comps, a: &[Vec<f64>], f: impl Fn(usize, usize) -> f64) -> f64 {
        let (mut err, mut size) = (0f64, 0f64);
        for (i, r) in a.iter().enumerate() {
            for (j, v) in r.iter().enumerate() {
                let m: f64 = (0..c.maps.len()).map(|k| c.maps[k][i] as f64 * c.spectra[k][j] as f64).sum();
                err += ((v - m) * f(i, j)).powi(2);
                size += (v * f(i, j)).powi(2);
            }
        }
        (err / size).sqrt()
    }

    #[test]
    fn poisson_on_and_off_give_what_the_dense_maths_gives() {
        let sig = Arc::new(signal());
        let a = dense(&sig, |v| v);
        let (s, colf) = scaled(&a);
        // PCA: not centred, of the data as it is or Poisson-weighted.
        for poisson in [false, true] {
            let kept = Slot::default();
            made(&SpectrumReduce::pca(), &sig, &with(settings(3, None, None, None), poisson, None), &kept);
            if poisson { pca_is(&found(&kept), &s, Some(&colf)) } else { pca_is(&found(&kept), &a, None) }
        }
        // NMF of two components of data made of three: each fits best by its own measure, the
        // data as it is or Poisson-weighted.
        let rows: Vec<f64> = a.iter().map(|r| r.iter().sum::<f64>()).collect();
        let weighted = |i: usize, j: usize| colf[j] / rows[i].sqrt();
        let fits = [false, true].map(|poisson| {
            let kept = Slot::default();
            made(&SpectrumReduce::nmf(), &sig, &with(settings(2, None, None, None), poisson, None), &kept);
            let c = found(&kept);
            (misfit(&c, &a, |_, _| 1.0), misfit(&c, &a, weighted))
        });
        assert!(fits[0].0 < fits[1].0 && fits[1].1 < fits[0].1, "plain {:?}, Poisson {:?}", fits[0], fits[1]);
    }

    #[test]
    fn the_zero_level_clips_shifts_and_is_added_back_where_the_data_is_rebuilt() {
        let sig = Arc::new(signal());
        // The background is 10 counts: a level of 15 takes every value up to it.
        let level = 15.0;
        let a = dense(&sig, |v| (v - level).max(0.0));
        let kept = Slot::default();
        let m = made(&SpectrumReduce::pca(), &sig, &with(settings(32, None, None, Some(32)), false, Some(level)), &kept);
        let c = found(&kept);
        pca_is(&c, &a, None);
        assert_eq!(c.level, level as f32);
        // The share below it, in the notes.
        let below = dense(&sig, |v| v).iter().flatten().filter(|v| **v < level).count();
        let share = format!("{:.1} % of the values were below the zero level", 100.0 * below as f64 / (48 * 40) as f64);
        assert!(below > 0 && c.notes.iter().any(|n| n.starts_with(&share)), "{:?} {share}", c.notes);
        // Rebuilt from every component, the data comes back in counts: each value as it was, or the
        // level where it was below it.
        let Some(Data::SpectrumImage(r)) = &m[2] else { panic!("no spectrum image") };
        for (x, y) in [(0, 0), (5, 3), (7, 5)] {
            for (got, was) in r.spectrum(x, y).unwrap().iter().zip(sig.spectrum(x, y).unwrap()) {
                assert!((got - was.max(level)).abs() < 1e-3 * was.max(1.0), "({x}, {y}): {got} against {was}");
            }
        }
        // From the first: the level added to that component.
        let m = made(&SpectrumReduce::pca(), &sig, &with(settings(3, None, None, Some(1)), false, Some(level)), &kept);
        let Some(Data::SpectrumImage(r)) = &m[2] else { panic!("no spectrum image") };
        let (i, (x, y)) = (21, (5, 2));
        for (j, got) in r.spectrum(x, y).unwrap().iter().enumerate() {
            let want = level + c.maps[0][i] as f64 * c.spectra[0][j] as f64;
            assert!((got - want).abs() < 1e-4 * want, "{got} against {want}");
        }
        // NMF and Poisson PCA take the level off too: what they fit is the data less it.
        let kept = Slot::default();
        made(&SpectrumReduce::nmf(), &sig, &with(settings(3, None, None, None), false, Some(level)), &kept);
        let raw = dense(&sig, |v| v);
        let (off, on) = (misfit(&found(&kept), &a, |_, _| 1.0), misfit(&found(&kept), &raw, |_, _| 1.0));
        assert!(off < 0.05 && on > 3.0 * off, "{off} {on}");
        let kept = Slot::default();
        made(&SpectrumReduce::pca(), &sig, &with(settings(3, None, None, None), true, Some(level)), &kept);
        let (s, colf) = scaled(&a);
        pca_is(&found(&kept), &s, Some(&colf));
        // Another level finds the components again.
        let before = found(&kept);
        made(&SpectrumReduce::pca(), &sig, &with(settings(3, None, None, None), true, Some(12.0)), &kept);
        assert!(!Arc::ptr_eq(&found(&kept), &before));
    }

    #[test]
    fn the_scree_goes_out_through_the_report() {
        let sig = Arc::new(signal());
        let none = Vec::new();
        let inputs = [vec![crate::graph::Wired { data: crate::graph::In::One(Data::SpectrumImage(sig.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
        let slow = std::sync::Mutex::new(SlowReport::default());
        let v = settings(3, None, None, None);
        let job = Job { inputs: &inputs, v: &v, wanted: &[true; 3], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: Some(&slow), channels: &crate::filters::NoChannels, kept: &Slot::default(), room: &|_| true };
        SpectrumReduce::pca().run(&job, &mut |_: Made, _: Quality| {}).unwrap();
        let want = decompose_binned(&sig, &PcaRegion::full(&sig), 1, &crate::spectrum::SpectrumSettings { poisson: crate::spectrum::Setting::Value(false), memory_limit: crate::spectrum::limit(), ..Default::default() }, &Control::none()).unwrap();
        let s = slow.lock().unwrap();
        assert_eq!((s.used, s.scree.len()), (3, want.explained_ratio().len()));
        assert!(s.suggested >= 1);
    }

    #[test]
    fn their_names_outputs_and_settings() {
        let boxes = Boxes::builtin();
        let (p, n) = (boxes.get("spectrum_pca").expect("registered"), boxes.get("spectrum_nmf").expect("registered"));
        assert_eq!((p.name(), n.name(), p.group(), p.main_input(), p.runs(&Vec::new()), p.frames(&Vec::new(), &[])), ("PCA", "NMF", "Spectrum", Some(0), Runs::OnRun, Frames::Series { all_at_once: true }));
        let outs = p.outputs(&Vec::new(), &[]).into_iter().map(|o| (o.name, o.kind)).collect::<Vec<_>>();
        assert_eq!(outs, [("Maps".to_string(), DataKind::Image), ("Spectra".to_string(), DataKind::Spectrum), ("Rebuilt".to_string(), DataKind::SpectrumImage)]);
        let labels = p.params(&[]).iter().map(|d| d.label).collect::<Vec<_>>();
        assert_eq!(labels, ["Components", "In the rectangle", "Rectangle", "In the energy window", "From", "To", "Rebuild from", "First components", "Poisson", "Zero level", "Level", "Rebuild", "Keep or remove", "Rebuild components"]);
        // NMF is Poisson-weighted and PCA not, unless the setting says otherwise; no zero level.
        let defaults = |d: &Arc<dyn BoxDef>| d.params(&[]).into_iter().map(|p| p.default).collect::<Vec<_>>();
        assert_eq!((defaults(&p)[SpectrumReduce::POISSON].choice(), defaults(&n)[SpectrumReduce::POISSON].choice(), defaults(&n)[SpectrumReduce::ZERO_LEVEL].choice()), (0, 1, 0));
        assert_eq!((p.zero_level(), SpectrumReduce::level(&with(settings(4, None, None, None), false, Some(2.5)))), (Some((SpectrumReduce::ZERO_LEVEL, SpectrumReduce::LEVEL)), Some(2.5)));
        assert_eq!(p.summary(&with(settings(4, None, None, None), true, Some(2.5)), &[]), "4 components, Poisson, Zero level 2.5");
        assert_eq!((p.components(), n.components(), p.bar()), (Some(("maps", "spectra")), Some(("maps", "spectra")), true));
        assert_eq!(p.summary(&settings(4, None, None, None), &[]), "4 components");
        assert_eq!(n.summary(&settings(1, Some([0.0; 4]), Some((1.0, 2.0)), None), &[]), "1 component, In the rectangle, In the energy window, Poisson");
        assert_eq!(p.summary(&settings(4, None, None, Some(2)), &[]), "4 components, Rebuild from 1, 2");
        assert_eq!(p.summary(&ticks(settings(4, None, None, None), &[4, 1, 2, 3], true), &[]), "4 components, Remove 1–4");
        assert_eq!((p.default_output(&settings(4, None, None, None)), p.default_output(&settings(4, None, None, Some(3))), p.leaves_by(&settings(4, None, None, Some(3)))), (0, 2, "rebuilt".to_string()));
        let sig = signal();
        let feed = vec![vec![Feed { shape: Shape::SpectrumImage { nx: sig.nx, ny: sig.ny, energy: sig.energy.clone(), step: Some((0.25, "nm".into())) }, v: Vec::new() }]];
        let shapes = p.shapes(&settings(5, None, None, None), &feed);
        let (Shape::Image { info, frames, .. }, Shape::Spectrum { n, curves, unit }, Shape::SpectrumImage { .. }) = (&shapes[0], &shapes[1], &shapes[2]) else { panic!("wrong shapes") };
        assert_eq!(((info.w, info.h, info.scale), frames, (n, curves, unit.as_str())), ((8, 6, Some(0.25)), &5, (&40, &5, "eV")));
        let shapes = p.shapes(&settings(5, None, Some((102.0, 110.5)), None), &feed);
        assert!(matches!(&shapes[1], Shape::Spectrum { n: 18, .. }));
        assert!(matches!(p.shapes(&settings(5, None, None, None), &[])[0], Shape::Unknown(DataKind::Image)));
    }
}
