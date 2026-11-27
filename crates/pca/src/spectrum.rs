//! PCA of a spectrum image (x, y, energy), read a block at a time within a memory limit.
//!
//! With Poisson weighting this is the decomposition of HyperSpy's
//! `decomposition(normalize_poissonian_noise=True)`. Names here: a **map** is a component's
//! value at each scan position (HyperSpy "loadings"), and a **spectrum** is its shape along
//! energy (HyperSpy "factors").

use crate::decomp::{self, Decomposition, Method, Options, RowSource, Scaling, Scores, elbow_count, noise_edge_count};
use crate::{Control, Error, Setting};

/// Largest noise-edge count `Auto` will accept.
const MAX_NOISE_EDGE_K: usize = 64;

/// The controls. Each is a value or `Auto`.
#[derive(Clone, Debug)]
pub struct SpectrumSettings {
    /// Components used by the reconstruction. Auto: see [`Suggestion`].
    pub components: Setting<usize>,
    /// Poisson weighting. Auto: on. Data with negative values then gives an error, so the user
    /// can switch it off knowingly.
    pub poisson: Setting<bool>,
    /// Maps and spectra to keep. Auto: 64, or fewer if the memory limit requires it.
    pub keep: Setting<usize>,
    /// Exact or randomized solver. Auto: exact whenever it fits the memory limit.
    pub exact: Setting<bool>,
    /// Limit on working memory, in bytes.
    pub memory_limit: usize,
}

impl Default for SpectrumSettings {
    fn default() -> Self {
        SpectrumSettings { components: Setting::Auto, poisson: Setting::Auto, keep: Setting::Auto, exact: Setting::Auto, memory_limit: 4 << 30 }
    }
}

/// A cube in memory, ordered scan row, scan column, energy.
pub struct CubeSlice<'a, T> {
    pub data: &'a [T],
    pub nx: usize,
    pub ny: usize,
    pub ne: usize,
}

impl<T: Copy + Into<f64> + Sync> RowSource for CubeSlice<'_, T> {
    fn n_rows(&self) -> usize {
        self.nx * self.ny
    }
    fn n_cols(&self) -> usize {
        self.ne
    }
    fn read(&self, start: usize, out: &mut [f32]) -> Result<(), String> {
        let a = start * self.ne;
        let n = out.len();
        for (o, &v) in out.iter_mut().zip(&self.data[a..a + n]) {
            *o = v.into() as f32;
        }
        Ok(())
    }
}

/// The suggested number of components, with the evidence for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Suggestion {
    /// What `Auto` uses: `above_noise_edge` when that count is believable, otherwise `elbow`.
    pub k: usize,
    /// True when `k` came from the noise edge.
    pub from_noise_edge: bool,
    /// Components above the expected end of the noise. On real EELS this count can be far too
    /// high, because the noise is not the uniform noise the edge assumes.
    pub above_noise_edge: usize,
    /// Where the noise's singular values are expected to end.
    pub noise_edge: f64,
    /// The elbow of the log scree curve, as HyperSpy estimates it.
    pub elbow: usize,
}

/// A fitted spectrum-image PCA.
#[derive(Clone, Debug)]
pub struct SpectrumPca {
    pub nx: usize,
    pub ny: usize,
    pub ne: usize,
    pub decomposition: Decomposition,
    pub scores: Scores,
    pub suggestion: Suggestion,
    /// Components the reconstruction uses by default.
    pub used_k: usize,
    pub poisson: bool,
}

/// Fit the PCA. `src` delivers spectra in scan order (`ny * nx` rows of `ne` values).
pub fn fit(src: &dyn RowSource, nx: usize, ny: usize, s: &SpectrumSettings, ctl: &Control) -> Result<SpectrumPca, Error> {
    let (n, ne) = (src.n_rows(), src.n_cols());
    if n != nx * ny || n == 0 || ne == 0 {
        return Err(Error::Invalid(format!("expected {} spectra of a {nx} x {ny} scan, the data has {n}", nx * ny)));
    }
    let poisson = s.poisson.or_auto(|| true);
    let max_rank = n.min(ne);
    // Score maps get at most a quarter of the memory limit.
    let affordable = (s.memory_limit / 4 / (n * 4)).max(1);
    let keep = s.keep.or_auto(|| 64.min(affordable)).clamp(1, max_rank);
    let exact_fits = 24usize.saturating_mul(ne).saturating_mul(ne) <= s.memory_limit / 2;
    let method = match s.exact {
        Setting::Value(true) => Method::Exact,
        Setting::Value(false) => Method::Randomized,
        Setting::Auto if exact_fits => Method::Exact,
        Setting::Auto => Method::Randomized,
    };
    let opts = Options {
        components: keep,
        centre: false,
        scaling: if poisson { Scaling::Poisson } else { Scaling::None },
        method,
        memory_limit: s.memory_limit,
        ..Options::default()
    };
    let mut d = decomp::decompose(src, &opts, &ctl.part(0.0, 0.85))?;
    let scores = d.project(src, keep, s.memory_limit / 2, &ctl.part(0.85, 1.0))?;
    let (k, noise_edge) = noise_edge_count(&d.singular_values, d.total_energy, n, ne, 0.05);
    let elbow = elbow_count(&d.explained_ratio(), 20);
    // A count this high, or one using up the computed values, means the noise model does not fit.
    let believable = k >= 1 && k <= MAX_NOISE_EDGE_K && k * 2 <= d.singular_values.len();
    let suggestion = Suggestion { k: if believable { k } else { elbow.max(1) }, from_noise_edge: believable, above_noise_edge: k, noise_edge, elbow };
    let used_k = s.components.or_auto(|| suggestion.k).clamp(1, keep);
    ctl.report("done", 1.0);
    Ok(SpectrumPca { nx, ny, ne, decomposition: d, scores, suggestion, used_k, poisson })
}

impl SpectrumPca {
    /// Singular values, largest first (the scree plot).
    pub fn singular_values(&self) -> &[f64] {
        &self.decomposition.singular_values
    }

    /// Share of the variance held by each component.
    pub fn explained_ratio(&self) -> Vec<f64> {
        self.decomposition.explained_ratio()
    }

    /// HyperSpy's `explained_variance`: squared singular values over the number of spectra.
    pub fn explained_variance(&self) -> Vec<f64> {
        let n = (self.nx * self.ny) as f64;
        self.decomposition.singular_values.iter().map(|s| s * s / n).collect()
    }

    /// Component `k` along energy, in data units (HyperSpy's factor).
    pub fn spectrum(&self, k: usize) -> Vec<f32> {
        let v = self.decomposition.component(k);
        match &self.decomposition.col_scale {
            Some(c) => v.iter().zip(c).map(|(&x, &s)| (x as f64 * s) as f32).collect(),
            None => v.to_vec(),
        }
    }

    /// Component `k` over the scan, `ny` rows of `nx` (HyperSpy's loading).
    pub fn map(&self, k: usize) -> Vec<f32> {
        let n = self.nx * self.ny;
        let (s, m) = (&self.scores.data, self.scores.k);
        match &self.decomposition.row_scale {
            Some(r) => (0..n).map(|i| (s[i * m + k] as f64 * r[i]) as f32).collect(),
            None => (0..n).map(|i| s[i * m + k]).collect(),
        }
    }

    /// One spectrum rebuilt from chosen components (0-based).
    pub fn rebuild_spectrum(&self, x: usize, y: usize, comps: &[usize]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.ne];
        self.decomposition.reconstruct_row(&self.scores, y * self.nx + x, comps, &mut out);
        out
    }

    /// Rebuild `out.len() / ne` spectra starting at scan index `start`. Call it block by block
    /// to write out a large cube without holding it.
    pub fn rebuild_block(&self, start: usize, comps: &[usize], out: &mut [f32]) {
        use rayon::prelude::*;
        out.par_chunks_mut(self.ne).enumerate().for_each(|(i, row)| {
            self.decomposition.reconstruct_row(&self.scores, start + i, comps, row);
        });
    }

    /// The components the default reconstruction uses.
    pub fn default_components(&self) -> Vec<usize> {
        (0..self.used_k).collect()
    }
}
