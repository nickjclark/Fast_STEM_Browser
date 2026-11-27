//! PCA of a spectrum image or a region of one, through the existing `pca_core` code.

use std::ops::Range;

use pca_core::decomp::RowSource;
use pca_core::spectrum::{self, SpectrumPca, SpectrumSettings};
use rayon::prelude::*;

use super::access::to_f32;
use super::velox::EelsSignal;
use super::{Control, EnergyAxis, Rect, Result, SpectrumError as E};

/// The part of a cube to decompose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcaRegion {
    pub rect: Rect,
    pub channels: Range<usize>,
}

impl PcaRegion {
    pub fn full(signal: &EelsSignal) -> Self {
        PcaRegion { rect: Rect::full(signal.nx, signal.ny), channels: 0..signal.ne }
    }
}

/// Spectra of a region, read from the file in scan order.
struct RegionRows<'a> {
    signal: &'a EelsSignal,
    rect: Rect,
    channels: Range<usize>,
}

impl RowSource for RegionRows<'_> {
    fn n_rows(&self) -> usize {
        self.rect.pixels()
    }
    fn n_cols(&self) -> usize {
        self.channels.len()
    }
    fn read(&self, start: usize, out: &mut [f32]) -> std::result::Result<(), String> {
        let (w, nc) = (self.rect.w, self.channels.len());
        // Split the output at scan-row boundaries.
        let mut pieces: Vec<(usize, usize, &mut [f32])> = Vec::new();
        let (mut rest, mut i) = (out, start);
        while !rest.is_empty() {
            let (row, col) = (i / w, i % w);
            let take = (w - col).min(rest.len() / nc);
            let (head, tail) = rest.split_at_mut(take * nc);
            pieces.push((row, col, head));
            rest = tail;
            i += take;
        }
        pieces.into_par_iter().try_for_each(|(row, col, part)| self.read_piece(row, col, part)).map_err(|e| e.to_string())
    }
}

impl RegionRows<'_> {
    fn read_piece(&self, row: usize, col: usize, out: &mut [f32]) -> Result<()> {
        let nc = self.channels.len();
        let take = out.len() / nc;
        let store = &self.signal.store;
        let (b, sb) = (self.signal.px.bytes(), store.spectrum_bytes());
        let mut buf = vec![0u8; take * sb];
        store.read(self.rect.y + row, self.rect.x + col, take, &mut buf)?;
        for (o, sp) in out.chunks_exact_mut(nc).zip(buf.chunks_exact(sb)) {
            to_f32(self.signal.px, &sp[self.channels.start * b..self.channels.end * b], o);
        }
        Ok(())
    }
}

/// Where the automatic component count came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountSource {
    /// Components above the expected end of the noise.
    NoiseEdge,
    /// The noise-edge count wasn't believable, so the elbow of the scree curve was used.
    ElbowFallback,
}

/// The automatic number of components, and how far to trust it.
///
/// This count is known to fail on real EELS, so it is a starting point only. Show `note` with
/// it, and let the user choose from the scree plot and the component maps.
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentAdvice {
    pub count: usize,
    pub source: CountSource,
    /// True when the noise-edge estimate was rejected and the elbow used instead.
    pub fell_back: bool,
    /// What the noise-edge estimate said, believable or not.
    pub noise_edge_count: usize,
    /// The elbow of the scree curve.
    pub elbow_count: usize,
    /// A plain sentence for the user.
    pub note: String,
}

fn advice(p: &SpectrumPca) -> ComponentAdvice {
    let s = &p.suggestion;
    let (source, note) = if s.from_noise_edge {
        (
            CountSource::NoiseEdge,
            format!(
                "Suggested {} components, from where the noise should end. This estimate has not been validated on real EELS: check the scree plot and the component maps.",
                s.k
            ),
        )
    } else {
        (
            CountSource::ElbowFallback,
            format!(
                "Suggested {} components from the bend in the scree plot, as a fallback: the noise estimate gave {}, which isn't believable for this data. Neither has been validated on real EELS: check the scree plot and the component maps.",
                s.k, s.above_noise_edge
            ),
        )
    };
    ComponentAdvice { count: s.k, source, fell_back: !s.from_noise_edge, noise_edge_count: s.above_noise_edge, elbow_count: s.elbow, note }
}

/// A finished PCA of a region of a cube. Positions and channels are relative to the region.
pub struct SpectrumDecomposition {
    pub region: PcaRegion,
    /// The energy axis of the region's channels.
    pub energy: EnergyAxis,
    pub pca: SpectrumPca,
    pub advice: ComponentAdvice,
    /// Things the user should know about how this result was made.
    pub notes: Vec<String>,
}

/// Decompose a cube or a region of one, within `settings.memory_limit`. The cube is read a block
/// at a time and is never held in memory.
pub fn decompose(signal: &EelsSignal, region: &PcaRegion, settings: &SpectrumSettings, ctl: &Control) -> Result<SpectrumDecomposition> {
    region.rect.check(signal.nx, signal.ny)?;
    signal.check_channels(&region.channels)?;
    if region.rect.pixels() < 2 || region.channels.len() < 2 {
        return Err(E::Invalid("PCA needs at least 2 spectra of at least 2 channels".into()));
    }
    let src = RegionRows { signal, rect: region.rect, channels: region.channels.clone() };
    let pca = spectrum::fit(&src, region.rect.w, region.rect.h, settings, ctl)?;
    let mut notes = Vec::new();
    if !pca.decomposition.exact {
        notes.push(
            "The approximate solver was used, because the exact one doesn't fit the memory limit. On real spectrum images it has been up to 11.5% off: raise the limit or use a smaller energy range for an exact result."
                .to_string(),
        );
    }
    if signal.missing_rows > 0 {
        notes.push(format!("{} scan rows of this cube were never recorded and count as empty spectra.", signal.missing_rows));
    }
    let advice = advice(&pca);
    Ok(SpectrumDecomposition { region: region.clone(), energy: signal.energy.crop(&region.channels), pca, advice, notes })
}

impl SpectrumDecomposition {
    /// Singular values, largest first (the scree plot).
    pub fn scree(&self) -> &[f64] {
        self.pca.singular_values()
    }

    /// Share of the variance held by each component.
    pub fn explained_ratio(&self) -> Vec<f64> {
        self.pca.explained_ratio()
    }

    /// How many components have a stored spectrum and map.
    pub fn kept(&self) -> usize {
        self.pca.scores.k
    }

    /// Component `k` along energy, in data units (HyperSpy's factor).
    pub fn component(&self, k: usize) -> Result<Vec<f32>> {
        self.check_k(k)?;
        Ok(self.pca.spectrum(k))
    }

    /// Component `k` over the scan, `h` rows of `w` (HyperSpy's loading).
    pub fn loading(&self, k: usize) -> Result<Vec<f32>> {
        self.check_k(k)?;
        Ok(self.pca.map(k))
    }

    fn check_k(&self, k: usize) -> Result<()> {
        if k < self.kept() { Ok(()) } else { Err(E::Invalid(format!("component {k} wasn't kept: there are {}", self.kept()))) }
    }

    fn first(&self, count: usize) -> Result<Vec<usize>> {
        if count == 0 || count > self.kept() {
            return Err(E::Invalid(format!("choose between 1 and {} components", self.kept())));
        }
        Ok((0..count).collect())
    }

    /// The spectrum at a region position, rebuilt from the first `count` components.
    pub fn rebuild_spectrum(&self, x: usize, y: usize, count: usize) -> Result<Vec<f32>> {
        Rect { x, y, w: 1, h: 1 }.check(self.region.rect.w, self.region.rect.h)?;
        Ok(self.pca.rebuild_spectrum(x, y, &self.first(count)?))
    }

    /// Rebuild `out.len() / channels` spectra in scan order from region index `start`, from the
    /// first `count` components. Call it block by block to write a large cube without holding it.
    pub fn rebuild_block(&self, start: usize, count: usize, out: &mut [f32]) -> Result<()> {
        let comps = self.first(count)?;
        let ne = self.region.channels.len();
        if out.len() % ne != 0 || start + out.len() / ne > self.region.rect.pixels() {
            return Err(E::Invalid("the block doesn't fit the region".into()));
        }
        self.pca.rebuild_block(start, &comps, out);
        Ok(())
    }

    /// An energy-window image of the cube rebuilt from the first `count` components. `channels`
    /// are relative to the region. Costs one multiply per pixel per component, whatever the width.
    pub fn rebuild_window(&self, channels: Range<usize>, count: usize) -> Result<Vec<f64>> {
        self.first(count)?;
        if channels.start >= channels.end || channels.end > self.region.channels.len() {
            return Err(E::Invalid("those channels are outside this region".into()));
        }
        let d = &self.pca.decomposition;
        let weights: Vec<f64> = (0..count)
            .map(|c| {
                let v = &d.component(c)[channels.clone()];
                match &d.col_scale {
                    Some(s) => v.iter().zip(&s[channels.clone()]).map(|(&x, &m)| x as f64 * m).sum(),
                    None => v.iter().map(|&x| x as f64).sum(),
                }
            })
            .collect();
        let base: f64 = match &d.mean {
            Some(m) => match &d.col_scale {
                Some(s) => m[channels.clone()].iter().zip(&s[channels.clone()]).map(|(&x, &c)| x as f64 * c).sum(),
                None => m[channels.clone()].iter().map(|&x| x as f64).sum(),
            },
            None => 0.0,
        };
        let k = self.pca.scores.k;
        let mut out = vec![0.0f64; self.region.rect.pixels()];
        out.par_iter_mut().zip(self.pca.scores.data.par_chunks(k)).enumerate().for_each(|(i, (o, sc))| {
            let v: f64 = base + sc[..count].iter().zip(&weights).map(|(&a, &w)| a as f64 * w).sum::<f64>();
            *o = match &d.row_scale {
                Some(r) => v * r[i],
                None => v,
            };
        });
        Ok(out)
    }
}
