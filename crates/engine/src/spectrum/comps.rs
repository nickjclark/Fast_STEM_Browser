//! What the PCA and NMF boxes and the spectrum picks share: the components found, a curve, the
//! working memory a background call may use, a spectrum image's name, and the placing of a
//! rectangle's map in the whole image.

use std::sync::Arc;

use super::{Control, EelsSignal, EnergyAxis, LossKind, PcaRegion, Rect, Setting, SpectrumError, SpectrumSettings};
use crate::lanes::Lane;
use crate::filters::Stop;
use crate::task::Cx;

/// Working memory for one background call: half of what is free, at most 8 GB.
pub(crate) fn limit() -> usize {
    crate::memory_room(0).map_or(2 << 30, |r| (r / 2) as usize).clamp(256 << 20, 8 << 30)
}

/// Run `f` in `lane` with a control wired to the task's stop and progress.
pub(crate) fn with_control<T: Send>(lane: Lane, cx: &Cx, f: impl FnOnce(&Control) -> T + Send) -> T {
    crate::lanes::install(lane, || {
        let stop = || cx.stopped();
        let report = |what: &'static str, frac: f64| cx.report(frac as f32, what);
        let ctl = Control::new(&stop, &report);
        f(&ctl)
    })
}

/// A curve on the spectrum pane: values on an energy axis.
#[derive(Clone)]
pub struct Curve {
    pub axis: EnergyAxis,
    pub v: Arc<Vec<f64>>,
}

/// Components found by PCA or NMF, over `rect` and on `energy`.
pub struct Comps {
    pub method: &'static str,
    pub rect: Rect,
    pub energy: EnergyAxis,
    pub spectra: Vec<Vec<f32>>,
    pub maps: Vec<Vec<f32>>,
    /// Each component's share: of the variance (PCA) or of the fitted counts (NMF).
    pub share: Vec<f64>,
    /// PCA: every component's share, for the scree plot.
    pub scree: Vec<f64>,
    /// PCA: the suggested count and how far to trust it.
    pub suggested: Option<(usize, String)>,
    pub notes: Vec<String>,
}

/// The most components kept for the strip and for rebuilding.
pub const MOST_COMPS: usize = 32;

/// The PCA of `region` of `s`, as components (Poisson weighting unless the data has negative
/// values; many channels, as EDS has, binned to at most 2048).
pub fn run_pca(s: &EelsSignal, region: &PcaRegion, ctl: &Control) -> Result<Comps, String> {
    let bin = region.channels.len().div_ceil(2048).max(1);
    let lim = limit();
    let run = |poisson: bool| {
        let settings = SpectrumSettings { poisson: Setting::Value(poisson), memory_limit: lim, ..SpectrumSettings::default() };
        super::decompose_binned(s, region, bin, &settings, ctl)
    };
    let d = match run(true) {
        Err(SpectrumError::Invalid(_)) => run(false).map(|mut d| {
            d.notes.push("Without Poisson weighting: the data has negative values.".into());
            d
        }),
        r => r,
    }
    .map_err(|e| e.to_string())?;
    let kept = d.kept().min(MOST_COMPS);
    let scree = d.explained_ratio();
    let mut notes = d.notes.clone();
    if d.bin > 1 {
        notes.push(format!("Every {} channels added into one.", d.bin));
    }
    Ok(Comps {
        method: "PCA",
        rect: d.region.rect,
        energy: d.energy.clone(),
        spectra: (0..kept).map(|k| d.component(k).unwrap_or_default()).collect(),
        maps: (0..kept).map(|k| d.loading(k).unwrap_or_default()).collect(),
        share: scree.iter().take(kept).copied().collect(),
        scree,
        suggested: Some((d.advice.count.clamp(1, kept), d.advice.note.clone())),
        notes,
    })
}

/// NMF with `k` components of `region` of `s` (many channels binned to at most 2048).
pub(crate) fn run_nmf(s: &EelsSignal, region: &PcaRegion, k: usize, stop: &Stop) -> Result<Comps, String> {
    let bin = region.channels.len().div_ceil(2048).max(1);
    let r = super::nmf(s, region, bin, k, limit(), stop).map_err(|e| e.to_string())?;
    let mut notes = r.notes;
    if let Some(m) = r.misfit {
        notes.push(format!("Misfit {:.2} % of the data, on the {}, {:.1} s.", m * 100.0, r.on, r.secs));
    }
    if r.bin > 1 {
        notes.push(format!("Every {} channels added into one.", r.bin));
    }
    Ok(Comps { method: "NMF", rect: r.rect, energy: r.energy, spectra: r.spectra, maps: r.maps, share: r.share, scree: Vec::new(), suggested: None, notes })
}

/// What kind of spectrum image it is, as the list names it.
pub(crate) fn kind_label(kind: LossKind) -> &'static str {
    match kind {
        LossKind::LowLoss => "EELS low-loss",
        LossKind::CoreLoss => "EELS core-loss",
        LossKind::Eds => "EDS",
    }
}

/// A spectrum image's name in the list: EELS by its energy range.
pub(crate) fn item_name(s: &EelsSignal) -> String {
    match s.kind {
        LossKind::Eds => "EDS".to_string(),
        k => format!("{} ({:.0}–{:.0} {})", kind_label(k), s.energy.offset, s.energy.end(), s.energy.unit),
    }
}

/// The cube rebuilt from the first `n` of `c` (made over the whole scan of `orig`).
pub(crate) fn rebuilt(orig: &EelsSignal, c: &Comps, n: usize) -> Result<EelsSignal, String> {
    if c.rect != Rect::full(orig.nx, orig.ny) {
        return Err("Only components of the whole image can be rebuilt".into());
    }
    let n = n.clamp(1, c.spectra.len());
    orig.from_components(c.energy.clone(), c.spectra[..n].to_vec(), c.maps[..n].to_vec(), &format!("rebuilt from {n}")).map_err(|e| e.to_string())
}

/// A map of `rect` as an image of the whole scan, the rest at the map's lowest value.
pub(crate) fn whole_map(m: &[f32], rect: Rect, nx: usize, ny: usize) -> Vec<f32> {
    if rect == Rect::full(nx, ny) {
        return m.to_vec();
    }
    let lo = m.iter().copied().fold(f32::INFINITY, f32::min);
    let mut out = vec![if lo.is_finite() { lo } else { 0.0 }; nx * ny];
    for (r, row) in m.chunks(rect.w).enumerate().take(rect.h) {
        let at = (rect.y + r) * nx + rect.x;
        out[at..at + rect.w].copy_from_slice(row);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rectangle_map_sits_in_its_place() {
        let m = [5.0, 6.0, 7.0, 8.0];
        let r = Rect { x: 1, y: 1, w: 2, h: 2 };
        assert_eq!(whole_map(&m, r, 4, 3), [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 6.0, 5.0, 5.0, 7.0, 8.0, 5.0]);
        assert_eq!(whole_map(&m, Rect::full(2, 2), 2, 2), m);
    }
}
