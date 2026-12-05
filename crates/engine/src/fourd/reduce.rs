//! Dimensionality reduction of held 4D-STEM data: PCA and NMF, with every scan position a sample
//! and every pattern pixel a feature.
//!
//! The large products run on the graphics card when there is one (`fsb_gpu`): the matrix is
//! put on it once, when it is prepared, and kept there (what doesn't fit is sent across for each
//! product). Without a card, or for more columns than the card's shaders take, they run on the
//! processor. Full-size frames packed beside a binned copy go on the card the first time
//! (`Table::frames_to_card`), as many pixels as fit; the processor does the rest from the frames.
//!
//! The held data is already the matrix they need: one pattern pixel's values over the scan sit
//! together, so each pixel is one column (scan positions x pixels, column-major). At the held
//! binning the matrix is the held data itself, read where it lies; binned further, it is made
//! once (counts as 16-bit integers); held 8-bit counts are binned as they are sent to the card,
//! and made on the processor only if the card hasn't taken them all. Masked pixels are left out. All the work is a handful of large matrix products, spread over every core.
//!
//! - PCA: a randomised SVD of the data less its mean pattern (Halko, Martinsson and Tropp 2011),
//!   with power iterations, on the column side. Of Poisson-scaled data if asked ([`run_with`]).
//! - NMF: of the data Poisson-scaled unless asked not to ([`Scale`]: Keenan and Kotula 2004, as
//!   HyperSpy's `normalize_poissonian_noise`), the scaling undone on the maps and patterns. Hierarchical
//!   alternating least squares (HALS, Cichocki and Phan 2009), randomised (Erichson, Mendible,
//!   Wihlborn and Kutz 2018): the scaled data is compressed onto a basis for its range found
//!   from a random start with one power pass (four passes over the matrix, and one more for its
//!   size), and every HALS pass then works on the small compressed copy. Passing over the full
//!   matrix every time made it memory-bound: 90 s for 8 components of a 17 GB scan, against
//!   seconds this way. It starts from the compressed data's SVD made positive (NNDSVDa), so it
//!   begins near a good answer.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Side};
use rayon::prelude::*;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{Cell, Held, HeldData, full};
use crate::task::Stop;

/// The most of a matrix kept on the graphics card: as much as the card has room for.
fn card_budget() -> u64 {
    #[cfg(test)]
    if let Some((c, _)) = *TEST_BUDGETS.lock().unwrap() {
        return c;
    }
    u64::MAX
}

/// Main memory the card's copy of the matrix may take (the parts waiting to be sent across, and
/// everything on a card that shares main memory): what is free less a quarter of the computer's
/// memory (at least 2 GB), so nothing is pushed out to disk. `held` is the data's own size.
fn host_budget(held: u64) -> u64 {
    #[cfg(test)]
    if let Some((_, h)) = *TEST_BUDGETS.lock().unwrap() {
        return h;
    }
    let ram = crate::system_ram().unwrap_or(8 << 30);
    crate::memory_free(held).map_or(ram / 4, |free| free.saturating_sub((ram / 4).max(2 << 30)))
}

/// Test switch: the card's and main memory's budgets, in bytes.
#[cfg(test)]
pub(crate) static TEST_BUDGETS: std::sync::Mutex<Option<(u64, u64)>> = std::sync::Mutex::new(None);
/// Held by a test while it sets them, so tests setting them take turns.
#[cfg(test)]
pub(crate) static BUDGETS_SET: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The graphics card for the products, found once; `None` without one (or with `STEM_NO_GPU`
/// set). Anything that goes wrong on the card falls back to the processor.
pub fn card() -> Option<Arc<fsb_gpu::Gpu>> {
    static CARD: std::sync::OnceLock<Option<Arc<fsb_gpu::Gpu>>> = std::sync::OnceLock::new();
    CARD.get_or_init(|| if std::env::var_os("STEM_NO_GPU").is_some() { None } else { fsb_gpu::Gpu::new().ok() }).clone()
}

/// Pattern pixels the matrix is binned down to, at most.
pub const MOST_PIXELS: usize = 128 * 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Pca,
    Nmf,
}

/// Components found in the data.
pub struct Reduced {
    /// These components' own number: what is made from them is kept under it.
    pub id: crate::ResultId,
    pub method: Method,
    pub scan: [usize; 2],
    /// The component patterns' size, and their binning from the full patterns.
    pub det: [usize; 2],
    pub bin: usize,
    /// Each component's pattern, `det` rows x columns (masked pixels 0), and its scan map.
    pub patterns: Vec<Vec<f32>>,
    pub maps: Vec<Vec<f32>>,
    /// PCA: the share of the variance each component explains. NMF: each component's share of
    /// the fitted counts.
    pub weight: Vec<f64>,
    /// NMF: how far the fit is from the data (Poisson-scaled), as a share of its size (Frobenius).
    pub misfit: Option<f64>,
    /// NMF: the passes it made before the misfit settled.
    pub passes: usize,
    /// PCA: the mean pattern the components are added to (on `det`); NMF has none.
    pub mean: Option<Vec<f32>>,
    /// Where the large products ran: the graphics card's name, or "processor".
    pub on: String,
    pub secs: f64,
}

impl Reduced {
    /// The data rebuilt from the first `k` components, as held data.
    pub fn rebuilt(&self, k: usize) -> Held {
        self.rebuilt_from(&(0..k.min(self.patterns.len())).collect::<Vec<_>>())
    }

    /// The data rebuilt from the components `picked` (from 0), with PCA's mean pattern.
    pub fn rebuilt_from(&self, picked: &[usize]) -> Held {
        let picked: Vec<usize> = picked.iter().copied().filter(|&c| c < self.patterns.len()).collect();
        let mean = self.mean.clone().unwrap_or_else(|| vec![0.0; self.det[0] * self.det[1]]);
        Held::rank(self.scan, self.det, self.bin, mean, picked.iter().map(|&c| self.patterns[c].clone()).collect(), picked.iter().map(|&c| self.maps[c].clone()).collect())
    }

    /// `held` (the data these components were found in, binned the same or more) less the
    /// components `picked` (from 0): everything else stays, PCA's mean pattern included. None if
    /// the patterns do not bin down to `held`'s.
    pub fn removed_from(&self, held: &Held, picked: &[usize]) -> Option<Held> {
        if held.scan != self.scan || held.bin % self.bin.max(1) != 0 {
            return None;
        }
        let f = held.bin / self.bin.max(1);
        if self.det[0] / f != held.det[0] || self.det[1] / f != held.det[1] {
            return None;
        }
        let (h, w, dw) = (held.det[0], held.det[1], self.det[1]);
        let binned = |pat: &Vec<f32>| -> Vec<f32> { (0..h * w).map(|p| (0..f * f).map(|k| pat[((p / w) * f + k / f) * dw + (p % w) * f + k % f]).sum()).collect() };
        let picked: Vec<usize> = picked.iter().copied().filter(|&c| c < self.patterns.len()).collect();
        let patterns: Vec<Vec<f32>> = picked.iter().map(|&c| binned(&self.patterns[c])).collect();
        let maps: Vec<Vec<f32>> = picked.iter().map(|&c| self.maps[c].clone()).collect();
        Some(held.less(&patterns, &maps))
    }
}

/// The data as a matrix: scan positions x kept pixels, column-major. Counts are kept as 16-bit
/// integers when they fit (binned 8-bit counts always do), which halves what every pass over the
/// matrix reads from memory.
struct Table {
    data: TableData,
    /// The same matrix on the graphics card, when there is one: its first `card_cols` columns
    /// (all of them, except for full-size frames on a card without room for every pixel, whose
    /// other columns the processor does from the frames alongside). Shared by the runs of
    /// [`Table::for_run`].
    card: Option<Arc<fsb_gpu::Matrix>>,
    card_cols: usize,
    /// Full-size frames on the card: each position's total and the sum of every value squared,
    /// over the card's columns, added up while the frames were sent.
    card_sums: Option<Arc<(Vec<f32>, f64)>>,
    card_name: Option<String>,
    /// A product went to the processor after all (the card refused it): the result doesn't name
    /// the card then.
    off_card: AtomicBool,
    /// Where each column starts in the data.
    starts: Vec<usize>,
    n: usize,
    /// For each column, its pixel on the binned patterns.
    cols: Vec<u32>,
    det: [usize; 2],
    bin: usize,
}

enum TableData {
    U16(Vec<u16>),
    F32(Vec<f32>),
    /// The held data itself, at its own binning.
    Held(Arc<Held>),
    /// Full-size frames read one at a time (`HeldData::Full`), binned as the table is: each
    /// product is one pass over them, which `Stop` ends part-way (its result then thrown away).
    Full(Arc<Held>, Stop),
    /// Held 8-bit counts binned further, as 16-bit counts: binned column by column as they are
    /// sent to the graphics card, and made on the processor only if it needs them.
    Binned(Box<Binned>),
}

/// Held 8-bit counts binned `extra` x `extra` further ([`TableData::Binned`]).
struct Binned {
    held: Arc<Held>,
    extra: usize,
    /// The binned patterns' width.
    dw: usize,
    /// The table on the processor, column after column, once made.
    made: std::sync::OnceLock<Vec<u16>>,
    /// Each column's total and sum of squares, kept as it is sent to the card; `ready` once
    /// every column has been.
    sums: Vec<[std::sync::atomic::AtomicU64; 2]>,
    ready: AtomicBool,
}

/// Run `$f` on the table's numbers, whatever their type.
macro_rules! on_data {
    ($t:expr, $d:ident => $f:expr) => {
        match &$t.data {
            TableData::U16($d) => $f,
            TableData::F32($d) => $f,
            TableData::Held(h) => match &h.data {
                HeldData::U8($d) => $f,
                HeldData::U16($d) => $f,
                HeldData::F32($d) => $f,
                HeldData::Rank(_) => unreachable!("rebuilt data is copied into a table"),
                HeldData::Full(_) => unreachable!("full-size frames are held as TableData::Full"),
            },
            TableData::Full(..) => unreachable!("full-size frames are read by the passes in `frames`"),
            TableData::Binned(b) => {
                let $d = b.made(&$t.cols, $t.n);
                $f
            }
        }
    };
}

/// Scan positions per block in `Table::mul`, and per stretch in `Table::mul_t`.
const ROWS: usize = 2048;
/// Columns per block in `Table::mul_t`, and columns turned into floats at a time in `Table::mul`,
/// where each is one matrix product (`mul_block_gemm`, `mul_t_block_gemm`).
const GEMM_COLS_T: usize = 64;
const GEMM_COLS: usize = 256;

/// Apple's Accelerate on a Mac (the PCA crate's bindings): on an M4 Pro the 4D products' blocks
/// took 47 and 44 ms through it, 73 and 72 ms through faer.
#[cfg(target_os = "macos")]
use fsb_pca::decomp::accelerate;

/// An SVD, largest first: the singular values, the right vectors (pixels x k) and the left
/// vectors (positions x k).
struct Svd {
    sv: Vec<f64>,
    right: Mat<f32>,
    left: Mat<f32>,
}

/// What PCA gives: components (pixels x k), scores (positions x k), each one's share of the
/// variance, and the mean pattern.
struct Pca {
    comps: Mat<f32>,
    scores: Mat<f32>,
    share: Vec<f64>,
    mean: Vec<f32>,
}

/// Poisson scaling (Keenan and Kotula 2004), as HyperSpy's `normalize_poissonian_noise`: the
/// table divided by the square root of each position's total and of each pixel's total, so that
/// counts with Poisson noise have noise of about the same size everywhere. Kept as factors,
/// never as a scaled copy of the table: `row` and `col` are 1 / sqrt(total) (0 for a total of 0
/// or less, whose values are all 0 in counts), `row_back` and `col_back` sqrt(total), which undo
/// it.
struct Scale {
    row: Vec<f32>,
    col: Vec<f32>,
    row_back: Vec<f32>,
    col_back: Vec<f32>,
}

/// The table (Poisson-scaled, with `scale`) as A' ~ Q B: Q (positions x l) an orthonormal basis
/// for its range, found from a random start with `power` power passes (Halko, Martinsson and
/// Tropp 2011), and B^T = A'^T Q (pixels x l). Not centred. With it, |A'|^2.
struct Range {
    q: Mat<f32>,
    bt: Mat<f32>,
    norm2: f64,
    scale: Option<Scale>,
}

/// The held data as the matrix PCA and NMF work on, made once for any number of runs.
pub struct Prepared {
    t: Table,
    scan: [usize; 2],
    pub secs: f64,
    /// Of `secs`, the time putting it on the graphics card.
    pub card_secs: f64,
    /// What it was made from: the held data, the binning asked for, the pixels left out.
    from: (std::sync::Weak<Held>, usize, Option<Vec<bool>>),
}

impl Prepared {
    /// Whether this is the matrix [`prepare`] would make from these.
    pub fn made_from(&self, held: &Arc<Held>, bin: usize, mask: Option<&[bool]>) -> bool {
        self.from.0.upgrade().is_some_and(|h| Arc::ptr_eq(&h, held)) && self.from.1 == bin && self.from.2.as_deref() == mask
    }

    /// Where the products run: the graphics card's name and the columns it has, of all of them;
    /// `None` on the processor.
    pub fn card(&self) -> Option<(String, usize, usize)> {
        self.t.card_name.clone().map(|name| (name, self.t.card_cols, self.t.p()))
    }
}

/// The matrix of the held data, its patterns binned `bin` x `bin` from the full patterns (no
/// finer than the held data; 0 bins to at most `MOST_PIXELS`), leaving out the pattern pixels
/// `mask` (on the held patterns) marks.
pub fn prepare(held: &Arc<Held>, bin: usize, mask: Option<&[bool]>, stop: &Stop) -> Result<Prepared, String> {
    let t0 = std::time::Instant::now();
    super::report(0.0, "Making the matrix");
    let extra = if bin == 0 { extra_bin(held.det) } else { (bin / held.bin.max(1)).max(1) };
    // The graphics card is found (the first time) while the table is made.
    let (t, _) = rayon::join(|| table(held, extra, mask, stop), card);
    let mut t = t?;
    if t.cols.is_empty() || t.n < 2 {
        return Err("nothing to decompose".into());
    }
    let t1 = std::time::Instant::now();
    t.send_to_card(stop)?;
    // Stopped while going on the card, it is on the processor: not to be kept.
    stop.check().map_err(|_| "stopped".to_string())?;
    Ok(Prepared { t, scan: held.scan, secs: t0.elapsed().as_secs_f64(), card_secs: t1.elapsed().as_secs_f64(), from: (Arc::downgrade(held), bin, mask.map(|m| m.to_vec())) })
}

/// `k` components of the held data by `method`. See [`prepare`].
pub fn reduce(held: &Arc<Held>, method: Method, k: usize, mask: Option<&[bool]>, stop: &Stop) -> Result<Reduced, String> {
    reduce_with(held, method, k, method == Method::Nmf, mask, stop)
}

/// As [`reduce`], of the Poisson-scaled data if `poisson` (see [`run_with`]).
pub fn reduce_with(held: &Arc<Held>, method: Method, k: usize, poisson: bool, mask: Option<&[bool]>, stop: &Stop) -> Result<Reduced, String> {
    let prep = prepare(held, 0, mask, stop)?;
    let mut r = run_with(&prep, method, k, poisson, stop)?;
    r.secs += prep.secs;
    Ok(r)
}

/// `k` components of prepared data by `method`: NMF of the Poisson-scaled data, PCA of the data
/// as it is (see [`run_with`]).
pub fn run(prep: &Prepared, method: Method, k: usize, stop: &Stop) -> Result<Reduced, String> {
    run_with(prep, method, k, method == Method::Nmf, stop)
}

/// `k` components of prepared data by `method`, of the Poisson-scaled data if `poisson` (see
/// [`Scale`]): the maps and patterns are in counts again, scaled back. PCA of scaled data is not
/// centred (as HyperSpy's): its mean pattern is 0, and its first component is the data's
/// average.
pub fn run_with(prep: &Prepared, method: Method, k: usize, poisson: bool, stop: &Stop) -> Result<Reduced, String> {
    let t0 = std::time::Instant::now();
    let k = k.max(1);
    let own = prep.t.for_run(stop);
    let t = own.as_ref().unwrap_or(&prep.t);
    let (n, p) = (t.n, t.cols.len());
    let unpack = |v: &mut dyn Iterator<Item = f32>| -> Vec<f32> {
        let mut out = vec![0f32; t.det[0] * t.det[1]];
        for (c, x) in t.cols.iter().zip(v) {
            out[*c as usize] = x;
        }
        out
    };
    let mut nmf_passes = 0;
    let (patterns, maps, weight, misfit, mean) = match (method, poisson) {
        (Method::Pca, false) => {
            let pc = pca(t, k, stop)?;
            let patterns = (0..pc.comps.ncols()).map(|c| unpack(&mut pc.comps.col(c).iter().copied())).collect();
            let maps = (0..pc.scores.ncols()).map(|c| pc.scores.col(c).iter().copied().collect()).collect();
            (patterns, maps, pc.share, None, Some(unpack(&mut pc.mean.iter().copied())))
        }
        (Method::Pca, true) => {
            let l = (k + 10).min(p).min(n).max(1);
            let r = range(t, l, true, 2, stop, "PCA", (0.05, 0.9))?;
            let Svd { sv, right, left } = svd_of(&r.q, &r.bt, k)?;
            let s = r.scale.as_ref().expect("scaled");
            let patterns = (0..sv.len()).map(|c| unpack(&mut right.col(c).iter().zip(&s.col_back).map(|(v, b)| v * b))).collect();
            let maps = (0..sv.len()).map(|c| left.col(c).iter().zip(&s.row_back).map(|(v, b)| v * sv[c] as f32 * b).collect()).collect();
            let share = sv.iter().map(|v| v * v / r.norm2.max(1e-300)).collect();
            (patterns, maps, share, None, Some(vec![0.0; t.det[0] * t.det[1]]))
        }
        (Method::Nmf, _) => {
            // l a whole number of the card's widths (8) with the column of ones beside it.
            let l = ((k + 11).next_multiple_of(8) - 1).min(p).min(n).max(1);
            let r = range(t, l, poisson, 1, stop, "NMF", (0.05, 0.75))?;
            let Svd { sv, right, left } = svd_of(&r.q, &r.bt, k)?;
            // The data's mean: 1^T Q B 1 / (n p).
            let qs: Vec<f64> = (0..l).map(|c| r.q.col(c).iter().map(|v| *v as f64).sum()).collect();
            let bs: Vec<f64> = (0..l).map(|c| r.bt.col(c).iter().map(|v| *v as f64).sum()).collect();
            let avg = (qs.iter().zip(&bs).map(|(a, b)| a * b).sum::<f64>() / (n * p) as f64).max(0.0) as f32;
            let (mut w, mut h) = nndsvda(&sv, &left, &right, k, avg);
            let (misfit, passes) = hals(&r.q, &r.bt, &mut w, &mut h, k, 300, r.norm2, stop)?;
            nmf_passes = passes;
            // Scaled back to counts: each position's values times sqrt of its total, each pixel's
            // times sqrt of its.
            if let Some(s) = &r.scale {
                w.par_chunks_mut(k).zip(&s.row_back).for_each(|(wi, b)| wi.iter_mut().for_each(|v| *v *= b));
                h.par_chunks_mut(k).zip(&s.col_back).for_each(|(hj, b)| hj.iter_mut().for_each(|v| *v *= b));
            }
            // Each component's patterns summing to 1, its map carrying the counts.
            let mut patterns = Vec::with_capacity(k);
            let mut maps = Vec::with_capacity(k);
            let mut weight = Vec::with_capacity(k);
            for c in 0..k {
                let s: f32 = (0..p).map(|j| h[j * k + c]).sum::<f32>().max(1e-30);
                patterns.push(unpack(&mut (0..p).map(|j| h[j * k + c] / s)));
                let m: Vec<f32> = (0..n).map(|i| w[i * k + c] * s).collect();
                weight.push(m.iter().map(|v| *v as f64).sum::<f64>());
                maps.push(m);
            }
            let total: f64 = weight.iter().sum::<f64>().max(1e-300);
            let weight = weight.iter().map(|v| v / total).collect();
            (patterns, maps, weight, Some(misfit), None)
        }
    };
    Ok(Reduced { id: crate::ResultId::fresh(), method, scan: prep.scan, det: t.det, bin: t.bin, patterns, maps, weight, misfit, passes: nmf_passes, mean, on: match t.card_name.clone().filter(|_| !t.off_card.load(Ordering::Relaxed)) {
        Some(name) if t.card_cols < p => format!("{name} and the processor"),
        Some(name) => name,
        None => "processor".into(),
    }, secs: t0.elapsed().as_secs_f64() })
}

/// NMF stops when the projected gradient (how far W and H are from a best answer, the size of
/// each value's step) has fallen to this share of the start's, as scikit-learn's does...
const NMF_TOL: f64 = 1e-4;
/// ... or to this share, with the misfit changed by less than `NMF_LEVEL` of itself in the last
/// 10 passes. At full size most of the data is noise that no components fit: there the gradient
/// went on falling slowly (to 5e-3 in 300 passes) for no change in the misfit to speak of.
/// Against HyperSpy's NMF (scikit-learn's, Poisson-scaled) on a 64 x 64 scan binned to 128 x 128
/// patterns, 4 to 12 components, the misfit came within 0.1 % of HyperSpy's.
const NMF_NEAR: f64 = 1e-2;
const NMF_LEVEL: f64 = 1e-5;

mod table;
mod pca;
mod nmf;
pub use table::*;
use {pca::*, nmf::*};

/// The table's products and sums over full-size frames, each one pass over them: every core
/// takes its own stretch of frames, `R` at a time, and each block of `R` frames' kept pixels
/// (frames by rows) is one matrix product.
mod frames;

#[cfg(test)]
#[path = "reduce_tests.rs"]
mod tests;
