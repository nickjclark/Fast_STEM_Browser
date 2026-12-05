//! What the PCA and NMF boxes and the spectrum picks share: the components found, a curve, the
//! working memory a background call may use, a spectrum image's name, and the placing of a
//! rectangle's map in the whole image.

use std::sync::Arc;

use super::decompose::Floor;
use super::{Control, EelsSignal, EnergyAxis, LossKind, PcaRegion, Rect, Setting, SpectrumSettings};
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

/// A curve on the spectrum pane: values on an energy axis, the sum of `spectra` spectra (0 for a
/// component's spectrum).
#[derive(Clone)]
pub struct Curve {
    pub axis: EnergyAxis,
    pub v: Arc<Vec<f64>>,
    pub spectra: usize,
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
    /// The zero level taken off every value, as it is on each channel of `energy` (times the
    /// channels added into one): added back where the data is rebuilt.
    pub level: f32,
}

/// The most components kept for the strip and for rebuilding.
pub const MOST_COMPS: usize = 32;

/// What is done to the values before a decomposition: the zero level `level` taken off and what
/// is then below zero taken as zero; without one, values below zero taken as zero where `clip`
/// (Poisson weighting and NMF need counts that aren't negative).
fn floor_of(level: Option<f32>, clip: bool) -> Floor {
    Floor { level: level.unwrap_or(0.0), clip: clip || level.is_some() }
}

/// The note for `below` values taken up to the zero level (or zero) out of `all`.
fn below_note(below: usize, all: usize, level: Option<f32>) -> Option<String> {
    let share = 100.0 * below as f64 / all.max(1) as f64;
    (below > 0).then(|| match level {
        Some(_) => format!("{share:.1} % of the values were below the zero level and taken as it."),
        None => format!("{below} values ({share:.1} %) below zero were taken as zero."),
    })
}

/// The PCA of `region` of `s`, as components: of the Poisson-weighted data if `poisson`, with the
/// zero level `level` taken off every value first if there is one (many channels, as EDS has,
/// binned to at most 2048).
pub fn run_pca(s: &EelsSignal, region: &PcaRegion, poisson: bool, level: Option<f32>, ctl: &Control) -> Result<Comps, String> {
    let bin = region.channels.len().div_ceil(2048).max(1);
    let settings = SpectrumSettings { poisson: Setting::Value(poisson), memory_limit: limit(), ..SpectrumSettings::default() };
    let (d, below) = super::decompose::decompose_floored(s, region, bin, floor_of(level, poisson), &settings, ctl).map_err(|e| e.to_string())?;
    let kept = d.kept().min(MOST_COMPS);
    let scree = d.explained_ratio();
    let mut notes = d.notes.clone();
    notes.extend(below_note(below, d.region.rect.pixels() * d.region.channels.len(), level));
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
        level: level.unwrap_or(0.0) * d.bin as f32,
    })
}

/// NMF with `k` components of `region` of `s`: of the Poisson-scaled data if `poisson`, with the
/// zero level `level` taken off every value first if there is one (many channels binned to at
/// most 2048).
pub(crate) fn run_nmf(s: &EelsSignal, region: &PcaRegion, k: usize, poisson: bool, level: Option<f32>, stop: &Stop) -> Result<Comps, String> {
    let bin = region.channels.len().div_ceil(2048).max(1);
    let r = super::nmf(s, region, bin, k, poisson, floor_of(level, true), limit(), stop).map_err(|e| e.to_string())?;
    let mut notes = r.notes;
    notes.extend(below_note(r.below, r.rect.pixels() * r.channels.len(), level));
    if let Some(m) = r.misfit {
        notes.push(format!("Misfit {:.2} % of the data, on the {}, {:.1} s.", m * 100.0, r.on, r.secs));
    }
    if r.bin > 1 {
        notes.push(format!("Every {} channels added into one.", r.bin));
    }
    Ok(Comps { method: "NMF", rect: r.rect, energy: r.energy, spectra: r.spectra, maps: r.maps, share: r.share, scree: Vec::new(), suggested: None, notes, level: level.unwrap_or(0.0) * r.bin as f32 })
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

/// The cube rebuilt from the components `picked` (from 0) of `c` (made over the whole scan of
/// `orig`), in counts: with the zero level added back to every value.
pub(crate) fn rebuilt(orig: &EelsSignal, c: &Comps, picked: &[usize]) -> Result<EelsSignal, String> {
    if c.rect != Rect::full(orig.nx, orig.ny) {
        return Err("Only components of the whole image can be rebuilt".into());
    }
    let picked: Vec<usize> = picked.iter().copied().filter(|&k| k < c.spectra.len()).collect();
    if picked.is_empty() {
        return Err("No components ticked".into());
    }
    let mut spectra: Vec<Vec<f32>> = picked.iter().map(|&k| c.spectra[k].clone()).collect();
    let mut maps: Vec<Vec<f32>> = picked.iter().map(|&k| c.maps[k].clone()).collect();
    // The level as one more component: the same on every channel, one at every position.
    if c.level != 0.0 {
        spectra.push(vec![c.level; c.energy.channels]);
        maps.push(vec![1.0; orig.nx * orig.ny]);
    }
    let names: Vec<usize> = picked.iter().map(|k| k + 1).collect();
    orig.from_components(c.energy.clone(), spectra, maps, &format!("rebuilt from {}", crate::fourd::boxes::list_text(&names))).map_err(|e| e.to_string())
}

/// The cube `orig` less the components `picked` (from 0) of `c`, found in its `channels` (binned
/// as `c`'s energy axis is) over the whole scan: everything else stays. A binned channel's value
/// is shared evenly between the channels added into it.
pub(crate) fn removed(orig: &std::sync::Arc<EelsSignal>, c: &Comps, picked: &[usize], channels: std::ops::Range<usize>) -> Result<EelsSignal, String> {
    if c.rect != Rect::full(orig.nx, orig.ny) {
        return Err("Only components of the whole image can be rebuilt".into());
    }
    let picked: Vec<usize> = picked.iter().copied().filter(|&k| k < c.spectra.len()).collect();
    if picked.is_empty() {
        return Err("No components ticked".into());
    }
    let bin = (channels.len() / c.energy.channels.max(1)).max(1);
    let whole = |s: &Vec<f32>| -> Vec<f32> {
        let mut out = vec![0.0f32; orig.ne];
        for (j, v) in s.iter().enumerate() {
            for q in 0..bin {
                if let Some(o) = out.get_mut(channels.start + j * bin + q) {
                    *o = v / bin as f32;
                }
            }
        }
        out
    };
    let spectra = picked.iter().map(|&k| whole(&c.spectra[k])).collect();
    let maps = picked.iter().map(|&k| c.maps[k].clone()).collect();
    let names: Vec<usize> = picked.iter().map(|k| k + 1).collect();
    Ok(orig.less(spectra, maps, &format!("less {}", crate::fourd::boxes::list_text(&names))))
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
