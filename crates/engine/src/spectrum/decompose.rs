//! PCA of a spectrum image or a region of one, through the existing `fsb_pca` code.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fsb_pca::decomp::RowSource;
use fsb_pca::spectrum::{self, SpectrumPca, SpectrumSettings};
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

/// What is done to every value of a cube before it is decomposed: `level` taken off, and, if
/// `clip`, what is then below zero taken as zero. The default leaves the values as they are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Floor {
    pub level: f32,
    pub clip: bool,
}

impl Floor {
    /// Nothing done to the values.
    pub fn none() -> Floor {
        Floor::default()
    }

    /// The value as it is decomposed.
    pub fn apply(&self, v: f32) -> f32 {
        let v = v - self.level;
        if self.clip { v.max(0.0) } else { v }
    }
}

/// Spectra of a region, read from the file in scan order, `bin` channels added into one, each
/// value with `floor` applied first.
pub(super) struct RegionRows<'a> {
    pub signal: &'a EelsSignal,
    pub rect: Rect,
    pub channels: Range<usize>,
    pub bin: usize,
    pub floor: Floor,
    /// The values `floor` took up to zero, each counted once however often its spectrum is read.
    pub below: AtomicUsize,
    /// Which positions of the region have been counted.
    pub counted: Vec<AtomicBool>,
}

impl<'a> RegionRows<'a> {
    pub fn new(signal: &'a EelsSignal, rect: Rect, channels: Range<usize>, bin: usize, floor: Floor) -> Self {
        let counted = if floor.clip { (0..rect.pixels()).map(|_| AtomicBool::new(false)).collect() } else { Vec::new() };
        RegionRows { signal, rect, channels, bin, floor, below: AtomicUsize::new(0), counted }
    }

    /// How many values were taken up to zero.
    pub fn below(&self) -> usize {
        self.below.load(Ordering::Relaxed)
    }
}

impl RowSource for RegionRows<'_> {
    fn n_rows(&self) -> usize {
        self.rect.pixels()
    }
    fn n_cols(&self) -> usize {
        self.channels.len() / self.bin
    }
    fn read(&self, start: usize, out: &mut [f32]) -> std::result::Result<(), String> {
        let (w, nc) = (self.rect.w, self.n_cols());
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
        let nc = self.n_cols();
        let take = out.len() / nc;
        let store = &self.signal.store;
        let (b, sb) = (self.signal.px.bytes(), store.spectrum_bytes());
        let mut buf = vec![0u8; take * sb];
        store.read(self.rect.y + row, self.rect.x + col, take, &mut buf)?;
        let mut one = vec![0.0f32; nc * self.bin];
        let a = self.channels.start * b;
        let plain = self.floor == Floor::none();
        for (s, (o, sp)) in out.chunks_exact_mut(nc).zip(buf.chunks_exact(sb)).enumerate() {
            to_f32(self.signal.px, &sp[a..a + nc * self.bin * b], &mut one);
            if !plain {
                let i = row * self.rect.w + col + s;
                if self.floor.clip && !self.counted[i].swap(true, Ordering::Relaxed) {
                    self.below.fetch_add(one.iter().filter(|v| **v < self.floor.level).count(), Ordering::Relaxed);
                }
                one.iter_mut().for_each(|v| *v = self.floor.apply(*v));
            }
            if self.bin == 1 {
                o.copy_from_slice(&one);
            } else {
                for (v, g) in o.iter_mut().zip(one.chunks_exact(self.bin)) {
                    *v = g.iter().sum();
                }
            }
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
    /// Channels added into one before the PCA (1: none); `energy` is the binned axis.
    pub bin: usize,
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
    decompose_binned(signal, region, 1, settings, ctl)
}

/// As [`decompose`], with every `bin` channels added into one first (the region's channels are
/// cut to a whole number of bins). For many channels, such as the 4096 of EDS, it makes the PCA
/// much quicker.
pub fn decompose_binned(signal: &EelsSignal, region: &PcaRegion, bin: usize, settings: &SpectrumSettings, ctl: &Control) -> Result<SpectrumDecomposition> {
    decompose_floored(signal, region, bin, Floor::none(), settings, ctl).map(|d| d.0)
}

/// As [`decompose_binned`], with `floor` applied to every value before the channels are added;
/// with how many values it took up to zero.
pub fn decompose_floored(signal: &EelsSignal, region: &PcaRegion, bin: usize, floor: Floor, settings: &SpectrumSettings, ctl: &Control) -> Result<(SpectrumDecomposition, usize)> {
    region.rect.check(signal.nx, signal.ny)?;
    signal.check_channels(&region.channels)?;
    let bin = bin.max(1);
    let mut region = region.clone();
    region.channels.end = region.channels.start + region.channels.len() / bin * bin;
    let region = &region;
    if region.rect.pixels() < 2 || region.channels.len() / bin < 2 {
        return Err(E::Invalid("PCA needs at least 2 spectra of at least 2 channels".into()));
    }
    let src = RegionRows::new(signal, region.rect, region.channels.clone(), bin, floor);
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
    Ok((SpectrumDecomposition { region: region.clone(), bin, energy: binned_axis(&signal.energy, &region.channels, bin), pca, advice, notes }, src.below()))
}

/// The energy axis of `channels` with every `bin` added into one, each bin at its middle.
pub fn binned_axis(e: &EnergyAxis, channels: &Range<usize>, bin: usize) -> EnergyAxis {
    let c = e.crop(channels);
    let bin = bin.max(1);
    EnergyAxis { offset: c.offset + (bin - 1) as f64 / 2.0 * c.dispersion, dispersion: c.dispersion * bin as f64, channels: c.channels / bin, ..c }
}

impl EelsSignal {
    /// A spectrum image made of components: the sum of each of `spectra` (on `energy`) times its
    /// map (one value per scan position of this cube), as rebuilt from PCA or NMF. It is read like
    /// any spectrum image, worked out where it is read.
    pub fn from_components(&self, energy: EnergyAxis, spectra: Vec<Vec<f32>>, maps: Vec<Vec<f32>>, what: &str) -> Result<EelsSignal> {
        let n = self.nx * self.ny;
        if spectra.len() != maps.len() || spectra.is_empty() || spectra.iter().any(|s| s.len() != energy.channels) || maps.iter().any(|m| m.len() != n) {
            return Err(E::Invalid("the components don't match this spectrum image".into()));
        }
        let ne = energy.channels;
        Ok(EelsSignal {
            id: self.id.clone(),
            title: format!("{} {what}", self.title),
            kind: self.kind,
            nx: self.nx,
            ny: self.ny,
            ne,
            px: crate::reader::Px::F32,
            energy,
            spatial: self.spatial.clone(),
            acquisition: self.acquisition.clone(),
            missing_rows: 0,
            notes: Vec::new(),
            metadata: self.metadata.clone(),
            store: super::store::Store { px: crate::reader::Px::F32, nx: self.nx, ne, data: super::store::Backing::Rank { spectra, maps } },
        })
    }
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

    /// The cube rebuilt from the first `count` components, read like any spectrum image. The PCA
    /// must cover the whole scan of `signal`, the cube it was made from.
    pub fn rebuilt(&self, signal: &EelsSignal, count: usize) -> Result<EelsSignal> {
        let comps = self.first(count)?;
        if self.region.rect != Rect::full(signal.nx, signal.ny) {
            return Err(E::Invalid("only a PCA of the whole scan can be rebuilt".into()));
        }
        // The spectrum PCA is not centred: the cube is the sum of each map times its spectrum,
        // both already in data units (the Poisson weighting undone).
        if self.pca.decomposition.mean.is_some() {
            return Err(E::Invalid("a centred PCA can't be rebuilt as components".into()));
        }
        let spectra = comps.iter().map(|&k| self.pca.spectrum(k)).collect();
        let maps = comps.iter().map(|&k| self.pca.map(k)).collect();
        signal.from_components(self.energy.clone(), spectra, maps, &format!("rebuilt from {count}"))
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
        let ne = self.energy.channels;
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
        if channels.start >= channels.end || channels.end > self.energy.channels {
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
