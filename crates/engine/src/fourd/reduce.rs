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

/// The most of a matrix kept on the graphics card: as much as the card has room for. Test
/// switch: `STEM_CARD_GB` sets it, to try what a smaller card would do.
fn card_budget() -> u64 {
    #[cfg(test)]
    if let Some((c, _)) = *TEST_BUDGETS.lock().unwrap() {
        return c;
    }
    std::env::var("STEM_CARD_GB").ok().and_then(|v| v.parse::<f64>().ok()).map_or(u64::MAX, |g| (g * (1u64 << 30) as f64) as u64)
}

/// Main memory the card's copy of the matrix may take (the parts waiting to be sent across, and
/// everything on a card that shares main memory): what is free less a quarter of the computer's
/// memory (at least 2 GB), so nothing is pushed out to disk. `held` is the data's own size.
fn host_budget(held: u64) -> u64 {
    #[cfg(test)]
    if let Some((_, h)) = *TEST_BUDGETS.lock().unwrap() {
        return h;
    }
    // Test switch: `STEM_CARD_HOST_GB` sets it.
    if let Some(g) = std::env::var("STEM_CARD_HOST_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
        return (g * (1u64 << 30) as f64) as u64;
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

/// Timing switch: `STEM_REDUCE_TIMES` set prints how long each step took.
pub(crate) fn times() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STEM_REDUCE_TIMES").is_some())
}

/// With [`times`] on, prints `what` and the time since `t`, and starts `t` again.
pub(crate) fn lap(what: &str, t: &mut std::time::Instant) {
    if times() {
        eprintln!("  {what}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    *t = std::time::Instant::now();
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

impl Binned {
    /// Binned pixel `p`'s counts over the scan, into `out`.
    fn column(&self, p: u32, out: &mut [u16]) {
        let HeldData::U8(d) = &self.held.data else { unreachable!("binned on the way are 8-bit counts") };
        bin_u8(d, out.len(), self.held.det[1], self.dw, self.extra, p, out);
    }

    /// The table on the processor, made now if it isn't yet.
    fn made(&self, cols: &[u32], n: usize) -> &[u16] {
        self.made.get_or_init(|| self.make(cols, n, &Stop::never()).unwrap_or_default())
    }

    fn make(&self, cols: &[u32], n: usize, stop: &Stop) -> Result<Vec<u16>, String> {
        let mut d = vec![0u16; n * cols.len()];
        d.par_chunks_mut(n.max(1)).zip(cols.par_iter()).try_for_each(|(col, &p)| -> Result<(), String> {
            stop.check().map_err(|_| "stopped".to_string())?;
            self.column(p, col);
            Ok(())
        })?;
        Ok(d)
    }
}

/// Binned pixel `p` (on patterns `dw` wide, binned `extra` x `extra` from the held 8-bit data `d`,
/// whose patterns are `det_w` wide) over the `out.len()` scan positions: the sum of the held runs
/// it bins. At most 255 x 16 x 16 a value, so the sums fit.
fn bin_u8(d: &[u8], n: usize, det_w: usize, dw: usize, extra: usize, p: u32, out: &mut [u16]) {
    let (oy, ox) = (p as usize / dw, p as usize % dw);
    let mut first = true;
    for y in oy * extra..(oy + 1) * extra {
        for x in ox * extra..(ox + 1) * extra {
            let run = &d[(y * det_w + x) * n..(y * det_w + x + 1) * n];
            if first {
                out.iter_mut().zip(run).for_each(|(o, v)| *o = *v as u16);
                first = false;
            } else {
                out.iter_mut().zip(run).for_each(|(o, v)| *o += *v as u16);
            }
        }
    }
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

/// Each block of the products is turned into floats and handed to a matrix product (faer's, which
/// has fast code for each processor, or Accelerate on a Mac). On a Ryzen 9 9950X this beat the
/// AVX2 loops it replaced: the 094941 scan at full size, PCA 6.7 to 4.7 s, NMF 9.1 to 6.7 s (all
/// threads), PCA 19.7 to 14.1 s on 4; on an M4 Pro twice the plain loops' speed.
///
/// `Table::mul`'s block as matrix products: `GEMM_COLS` columns of A at a time turned into
/// floats, times their rows of x.
fn mul_block_gemm<T: Cell>(d: &[T], starts: &[usize], xr: &[f32], l: usize, i0: usize, i1: usize) -> Vec<f32> {
    let (len, p) = (i1 - i0, starts.len());
    let mut o = vec![0f32; len * l];
    let mut af = vec![0f32; len * GEMM_COLS.min(p)];
    for j0 in (0..p).step_by(GEMM_COLS) {
        let j1 = (j0 + GEMM_COLS).min(p);
        for j in j0..j1 {
            for (f, v) in af[(j - j0) * len..(j - j0 + 1) * len].iter_mut().zip(&d[starts[j] + i0..starts[j] + i1]) {
                *f = v.f();
            }
        }
        #[cfg(target_os = "macos")]
        {
            // o (len x l, by columns) += a (len x jb, by columns) x (x by rows, which by columns
            // is its transpose).
            let jb = j1 - j0;
            // SAFETY: the sizes and strides below are those of the slices passed.
            unsafe { accelerate::cblas_sgemm(accelerate::COL_MAJOR, accelerate::NO_TRANS, accelerate::TRANS, len as i32, l as i32, jb as i32, 1.0, af.as_ptr(), len as i32, xr[j0 * l..].as_ptr(), l as i32, 1.0, o.as_mut_ptr(), len as i32) };
        }
        #[cfg(not(target_os = "macos"))]
        {
            let a = MatRef::from_column_major_slice(&af[..len * (j1 - j0)], len, j1 - j0);
            let x = MatRef::from_row_major_slice(&xr[j0 * l..j1 * l], j1 - j0, l);
            matmul(faer::MatMut::from_column_major_slice_mut(&mut o, len, l), Accum::Add, a, x, 1.0, faer::Par::Seq);
        }
    }
    o
}

/// `Table::mul_t`'s block as matrix products: for each stretch of `ROWS` positions, the block's
/// columns as floats (squared, with `squares`), transposed, times that stretch of y; the
/// stretches added in 64-bit floats.
#[allow(clippy::too_many_arguments)]
fn mul_t_block_gemm<T: Cell>(d: &[T], starts: &[usize], yc: &[f32], n: usize, l: usize, j0: usize, j1: usize, squares: bool) -> Vec<f64> {
    let jb = j1 - j0;
    let mut acc = vec![0f64; jb * l];
    let mut af = vec![0f32; jb * ROWS.min(n)];
    let mut t = vec![0f32; jb * l];
    let y = MatRef::from_column_major_slice(yc, n, l);
    for i0 in (0..n).step_by(ROWS) {
        let i1 = (i0 + ROWS).min(n);
        let len = i1 - i0;
        for j in j0..j1 {
            for (f, v) in af[(j - j0) * len..(j - j0 + 1) * len].iter_mut().zip(&d[starts[j] + i0..starts[j] + i1]) {
                *f = v.f();
            }
        }
        if squares {
            af.iter_mut().for_each(|v| *v *= *v);
        }
        // `t` by rows, as `acc` is: column j's l values together.
        #[cfg(target_os = "macos")]
        {
            // t by rows is t^T (l x jb) by columns = (y's stretch, len x l by columns, stride n)^T x a.
            let _ = &y;
            // SAFETY: the sizes and strides below are those of the slices passed.
            unsafe { accelerate::cblas_sgemm(accelerate::COL_MAJOR, accelerate::TRANS, accelerate::NO_TRANS, l as i32, jb as i32, len as i32, 1.0, yc[i0..].as_ptr(), n as i32, af.as_ptr(), len as i32, 0.0, t.as_mut_ptr(), l as i32) };
        }
        #[cfg(not(target_os = "macos"))]
        {
            let a = MatRef::from_column_major_slice(&af[..len * jb], len, jb);
            matmul(faer::MatMut::from_row_major_slice_mut(&mut t, jb, l), Accum::Replace, a.transpose(), y.subrows(i0, len), 1.0, faer::Par::Seq);
        }
        for (s, v) in acc.iter_mut().zip(&t) {
            *s += *v as f64;
        }
    }
    acc
}

/// Apple's Accelerate on a Mac (the PCA crate's bindings): on an M4 Pro the 4D products' blocks
/// took 47 and 44 ms through it, 73 and 72 ms through faer.
#[cfg(target_os = "macos")]
use fsb_pca::decomp::accelerate;

/// A product on the graphics card, `most` columns at a time (the most its shaders take): from 23
/// components PCA needed more, and every product ran on the processor though the result named
/// the card. `part(c0, c1)` gives columns c0..c1, each `len` values; `None` if one failed.
fn on_card(l: usize, len: usize, part: impl Fn(usize, usize) -> Result<Vec<f32>, String>) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity(l * len);
    for c0 in (0..l).step_by(fsb_gpu::MOST_L) {
        let c1 = (c0 + fsb_gpu::MOST_L).min(l);
        out.extend_from_slice(part(c0, c1).ok()?.get(..(c1 - c0) * len)?);
    }
    Some(out)
}

impl Table {
    fn p(&self) -> usize {
        self.cols.len()
    }

    /// A times `x` (pixels x l): positions x l. Blocks of positions each go to one core, which
    /// adds every column's stretch into its own small block of the result.
    fn mul(&self, x: &Mat<f32>) -> Mat<f32> {
        let mut t0 = std::time::Instant::now();
        let r = self.mul_(x);
        lap(&format!("A x, {} columns", x.ncols()), &mut t0);
        r
    }

    fn mul_(&self, x: &Mat<f32>) -> Mat<f32> {
        if self.frames().is_some() {
            return self.mul_frames(x, None).0;
        }
        if let Some(m) = &self.card {
            let (p, l) = (x.nrows(), x.ncols());
            let xs = cols_of(x);
            if let Some(y) = on_card(l, self.n, |c0, c1| m.mul(&xs[c0 * p..c1 * p], c1 - c0, Some(&|j, out| self.fill(j, out)))) {
                return from_cols(&y, self.n, l);
            }
            self.off_card.store(true, Ordering::Relaxed);
        }
        on_data!(self, d => self.mul_as(d, x))
    }

    fn mul_as<T: Cell>(&self, d: &[T], x: &Mat<f32>) -> Mat<f32> {
        let (n, p, l) = (self.n, self.p(), x.ncols());
        let xr: Vec<f32> = (0..p * l).map(|t| x[(t / l, t % l)]).collect();
        // At least four blocks a core, so a core held up by another program delays a small part
        // (a 254 x 255 scan was 32 blocks for 32 cores).
        let rows = (n / (4 * rayon::current_num_threads().max(1))).clamp(256, ROWS) / 8 * 8;
        let blocks: Vec<(usize, Vec<f32>)> = (0..n.div_ceil(rows))
            .into_par_iter()
            .map(|b| {
                let (i0, i1) = (b * rows, ((b + 1) * rows).min(n));
                (i0, mul_block_gemm(d, &self.starts[..p], &xr, l, i0, i1))
            })
            .collect();
        let mut out = Mat::<f32>::zeros(n, l);
        for (i0, o) in blocks {
            let len = o.len() / l.max(1);
            for c in 0..l {
                for (ii, v) in o[c * len..(c + 1) * len].iter().enumerate() {
                    out[(i0 + ii, c)] = *v;
                }
            }
        }
        out
    }

    /// A^T times `y` (positions x l): pixels x l. Blocks of columns each go to one core, which
    /// goes down them a stretch of positions at a time so that stretch of `y` stays in its cache.
    fn mul_t(&self, y: &Mat<f32>) -> Mat<f32> {
        let mut t0 = std::time::Instant::now();
        let r = self.mul_t_(y);
        lap(&format!("A^T y, {} columns", y.ncols()), &mut t0);
        r
    }

    fn mul_t_(&self, y: &Mat<f32>) -> Mat<f32> {
        self.mul_t_of(y, false)
    }

    /// (A o A)^T y: as [`Table::mul_t`], every value squared.
    fn mul_t_squares(&self, y: &Mat<f32>) -> Mat<f32> {
        let mut t0 = std::time::Instant::now();
        let r = self.mul_t_of(y, true);
        lap(&format!("(A o A)^T y, {} columns", y.ncols()), &mut t0);
        r
    }

    fn mul_t_of(&self, y: &Mat<f32>, squares: bool) -> Mat<f32> {
        if self.frames().is_some() {
            return self.mul_t_frames(y, squares);
        }
        if let Some(m) = &self.card {
            let (n, l) = (y.nrows(), y.ncols());
            let ys = cols_of(y);
            let p = self.p();
            let fill = |j: usize, out: &mut [u8]| self.fill(j, out);
            if let Some(z) = on_card(l, p, |c0, c1| if squares { m.mul_t_squares(&ys[c0 * n..c1 * n], c1 - c0, Some(&fill)) } else { m.mul_t(&ys[c0 * n..c1 * n], c1 - c0, Some(&fill)) }) {
                return from_cols(&z, p, l);
            }
            self.off_card.store(true, Ordering::Relaxed);
        }
        on_data!(self, d => self.mul_t_as(d, y, squares))
    }

    /// A x over full-size frames, and with `mean` the sum of squares of A less `mean` (see
    /// [`frames::mul`]): the card's columns on the card while the processor reads the frames for
    /// the rest, if any; all on the processor without a card, or if the card fails.
    fn mul_frames(&self, x: &Mat<f32>, mean: Option<&[f32]>) -> (Mat<f32>, f64) {
        let (f, st) = self.frames().expect("full-size frames");
        let (n, p, l) = (self.n, self.p(), x.ncols());
        if let (Some(m), Some(sums)) = (&self.card, &self.card_sums) {
            let c = self.card_cols;
            let xs: Vec<f32> = (0..c * l).map(|t| x[(t % c, t / c)]).collect();
            let (on, rest) = rayon::join(
                || on_card(l, n, |c0, c1| m.mul(&xs[c0 * c..c1 * c], c1 - c0, None)),
                || (c < p).then(|| frames::mul(f, &self.cols[c..], n, &x.subrows(c, p - c).to_owned(), mean.map(|m| &m[c..]), st)),
            );
            if let Some(y) = on {
                let mut out = Mat::from_fn(n, l, |i, cc| y[cc * n + i]);
                // The sum of squares about the mean pattern from the plain one: |a - m|^2 summed
                // over the positions is |a|^2 - n m^2 for each pixel, m being its mean.
                let mut spread = mean.map_or(0.0, |m| sums.1 - n as f64 * m[..c].iter().map(|v| *v as f64 * *v as f64).sum::<f64>());
                if let Some((y2, s2)) = rest {
                    for cc in 0..l {
                        for i in 0..n {
                            out[(i, cc)] += y2[(i, cc)];
                        }
                    }
                    spread += s2;
                }
                return (out, spread);
            }
            self.off_card.store(true, Ordering::Relaxed);
        }
        frames::mul(f, &self.cols, n, x, mean, st)
    }

    /// A^T y over full-size frames (or (A o A)^T y with `squares`): as [`Table::mul_frames`].
    fn mul_t_frames(&self, y: &Mat<f32>, squares: bool) -> Mat<f32> {
        let (f, st) = self.frames().expect("full-size frames");
        let (n, p, l) = (self.n, self.p(), y.ncols());
        if let Some(m) = &self.card {
            let c = self.card_cols;
            let ys: Vec<f32> = (0..n * l).map(|t| y[(t % n, t / n)]).collect();
            let (on, rest) = rayon::join(
                || on_card(l, c, |c0, c1| if squares { m.mul_t_squares(&ys[c0 * n..c1 * n], c1 - c0, None) } else { m.mul_t(&ys[c0 * n..c1 * n], c1 - c0, None) }),
                || (c < p).then(|| frames::mul_t(f, &self.cols[c..], n, y, squares, st)),
            );
            if let Some(z) = on {
                return Mat::from_fn(p, l, |j, cc| if j < c { z[cc * c + j] } else { rest.as_ref().map_or(0.0, |r| r[(j - c, cc)]) });
            }
            self.off_card.store(true, Ordering::Relaxed);
        }
        frames::mul_t(f, &self.cols, n, y, squares, st)
    }

    /// The table for one run of PCA or NMF, stopped by that run's `stop`: a table of full-size
    /// frames passes over them, and the stop it was made with may be an earlier run's. Shares
    /// the card's copy. `None` for any other table, which the run uses as it is.
    fn for_run(&self, stop: &Stop) -> Option<Table> {
        let TableData::Full(h, _) = &self.data else { return None };
        Some(Table {
            data: TableData::Full(h.clone(), stop.clone()),
            card: self.card.clone(),
            card_cols: self.card_cols,
            card_sums: self.card_sums.clone(),
            card_name: self.card_name.clone(),
            off_card: AtomicBool::new(false),
            starts: Vec::new(),
            n: self.n,
            cols: self.cols.clone(),
            det: self.det,
            bin: self.bin,
        })
    }

    /// Full-size frames put on the graphics card, as many of their kept pixels as it has room
    /// for and main memory can keep to send across (the processor does the rest from the
    /// frames): the frames read once, each core unpacking a block of them at a time and sending
    /// it across. Not on a card that shares main memory (a Mac's, built-in graphics), where the
    /// copy would take the main memory the packed frames save, and the processor is as fast.
    fn frames_to_card(&mut self, gpu: &Arc<fsb_gpu::Gpu>) {
        let Some((f, stop)) = self.frames() else { return };
        if gpu.shared_memory {
            return;
        }
        let (n, p) = (self.n, self.p());
        let elem = match f.whole_bytes() {
            Some(1) => fsb_gpu::Elem::U8,
            Some(_) => fsb_gpu::Elem::U16,
            None => fsb_gpu::Elem::F32,
        };
        let es = elem.bytes();
        let host = host_budget(0);
        let byte_frames = f.byte_frames();
        // Each position's total and the sum of squares, over the columns sent.
        let sums = std::sync::Mutex::new((vec![0f32; n], 0f64));
        let cols = &self.cols;
        let rows = |i0: usize, i1: usize, c: usize, out: &mut [u8]| -> Result<(), String> {
            stop.check().map_err(|_| "stopped".to_string())?;
            let mut r = full::Reader::new();
            let mut tot = Vec::with_capacity(i1 - i0);
            let mut sq = 0f64;
            for i in i0..i1 {
                let row = &mut out[(i - i0) * c * es..(i - i0 + 1) * c * es];
                if byte_frames {
                    let fr = f.bytes(i, &mut r).ok_or("full-size frames unreadable")?;
                    // The kept pixels are the first c of the frame (none left out before them):
                    // copied whole, and summed along the bytes.
                    let (t, q) = if c > 0 && cols[c - 1] as usize == c - 1 {
                        row.copy_from_slice(&fr[..c]);
                        frames::total_and_squares_of(row)
                    } else {
                        for (o, col) in row.iter_mut().zip(&cols[..c]) {
                            *o = fr[*col as usize];
                        }
                        frames::total_and_squares(&cols[..c], fr)
                    };
                    tot.push(t as f32);
                    sq += q as f64;
                    continue;
                }
                let fr = f.frame(i, &mut r);
                let (mut t, mut q) = (0f64, 0f64);
                for (k, col) in cols[..c].iter().enumerate() {
                    let v = fr[*col as usize];
                    t += v as f64;
                    q += v as f64 * v as f64;
                    match elem {
                        fsb_gpu::Elem::U8 => row[k] = v as u8,
                        fsb_gpu::Elem::U16 => row[2 * k..2 * k + 2].copy_from_slice(&(v as u16).to_le_bytes()),
                        fsb_gpu::Elem::F32 => row[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes()),
                    }
                }
                tot.push(t as f32);
                sq += q;
            }
            let mut g = sums.lock().unwrap();
            g.0[i0..i1].copy_from_slice(&tot);
            g.1 += sq;
            Ok(())
        };
        let done = |fr: f64| super::report(fr as f32, "Putting the full-size data on the graphics card");
        if let Ok(m) = fsb_gpu::Matrix::from_rows(gpu, n, p, elem, card_budget(), host, &rows, &done) {
            self.card_cols = m.cols();
            self.card_sums = Some(Arc::new(sums.into_inner().unwrap()));
            self.card = Some(Arc::new(m));
            self.card_name = Some(gpu.name.clone());
        }
    }

    /// The matrix put on the graphics card, if there is one. Binned on the way, it is made on
    /// the processor too if the card hasn't taken all of it (or there is none).
    fn send_to_card(&mut self, stop: &Stop) -> Result<(), String> {
        self.put_on_card();
        if let TableData::Binned(b) = &self.data {
            let whole = self.card.as_ref().is_some_and(|m| m.sizes().2 == 0);
            if !whole && b.made.get().is_none() {
                let d = b.make(&self.cols, self.n, stop)?;
                let _ = b.made.set(d);
            }
        }
        Ok(())
    }

    fn put_on_card(&mut self) {
        let Some(gpu) = card() else { return };
        let elem = match &self.data {
            TableData::Full(..) => return self.frames_to_card(&gpu),
            TableData::Binned(_) => fsb_gpu::Elem::U16,
            TableData::U16(_) => fsb_gpu::Elem::U16,
            TableData::F32(_) => fsb_gpu::Elem::F32,
            TableData::Held(h) => match &h.data {
                HeldData::U8(_) => fsb_gpu::Elem::U8,
                HeldData::U16(_) => fsb_gpu::Elem::U16,
                _ => fsb_gpu::Elem::F32,
            },
        };
        let size = (self.n * self.p()) as u64 * match elem {
            fsb_gpu::Elem::U8 => 1,
            fsb_gpu::Elem::U16 => 2,
            fsb_gpu::Elem::F32 => 4,
        };
        let host = host_budget(size);
        // A card sharing main memory (a Mac's) that can't keep the whole matrix makes it again
        // for every product. On an M4 Pro that was 3 to 7 times slower than the processor, whose
        // products are as fast as the card's there.
        if gpu.shared_memory && size > host {
            return;
        }
        let done = |f: f64| super::report(f as f32, "Putting the data on the graphics card");
        if let Ok(m) = fsb_gpu::Matrix::new(&gpu, self.n, self.p(), elem, card_budget(), host, &|j, out| self.fill(j, out), &done) {
            // Every column's sums are kept only if every column was sent (none left to be made
            // again for each product).
            if let TableData::Binned(b) = &self.data
                && m.sizes().2 == 0
            {
                b.ready.store(true, Ordering::Relaxed);
            }
            self.card = Some(Arc::new(m));
            self.card_cols = self.p();
            self.card_name = Some(gpu.name.clone());
        }
    }

    /// Column j's values as bytes (little-endian), for the card. Binned on the way, its total
    /// and sum of squares are kept.
    fn fill(&self, j: usize, out: &mut [u8]) {
        if let TableData::Binned(b) = &self.data
            && b.made.get().is_none()
        {
            let n = self.n;
            let keep = |col: &[u16]| {
                let (mut s, mut q) = (0u64, 0u64);
                for v in col {
                    s += *v as u64;
                    q += *v as u64 * *v as u64;
                }
                b.sums[j][0].store(s, Ordering::Relaxed);
                b.sums[j][1].store(q, Ordering::Relaxed);
            };
            // Straight into `out` when its bytes are lined up for 16-bit numbers (and the
            // computer stores them as the card does).
            if cfg!(target_endian = "little")
                && let Ok(col) = bytemuck::try_cast_slice_mut::<u8, u16>(&mut out[..2 * n])
            {
                b.column(self.cols[j], col);
                keep(col);
            } else {
                let mut col = vec![0u16; n];
                b.column(self.cols[j], &mut col);
                keep(&col);
                for (o, v) in out.chunks_exact_mut(2).zip(&col) {
                    o.copy_from_slice(&v.to_le_bytes());
                }
            }
            return;
        }
        on_data!(self, d => {
            let col = &d[self.starts[j]..self.starts[j] + self.n];
            let bytes: &[u8] = bytemuck::cast_slice(col);
            out[..bytes.len()].copy_from_slice(bytes);
        })
    }

    fn mul_t_as<T: Cell>(&self, d: &[T], y: &Mat<f32>, squares: bool) -> Mat<f32> {
        let (n, p, l) = (self.n, self.p(), y.ncols());
        let yc: Vec<f32> = (0..n * l).map(|t| y[(t % n, t / n)]).collect();
        let cols = GEMM_COLS_T;
        let blocks: Vec<Vec<f64>> = (0..p.div_ceil(cols))
            .into_par_iter()
            .map(|b| {
                let (j0, j1) = (b * cols, ((b + 1) * cols).min(p));
                mul_t_block_gemm(d, &self.starts, &yc, n, l, j0, j1, squares)
            })
            .collect();
        let mut out = Mat::<f32>::zeros(p, l);
        for (b, acc) in blocks.into_iter().enumerate() {
            for (t, v) in acc.into_iter().enumerate() {
                out[(b * cols + t / l, t % l)] = v as f32;
            }
        }
        out
    }

    /// Each column's sum, and each column's sum of squares about `mean` (if given).
    fn col_sums(&self, mean: Option<&[f32]>) -> Vec<f64> {
        if let Some((f, st)) = self.frames() {
            return frames::col_sums(f, &self.cols, self.n, mean, st);
        }
        // Binned on the way to the card: from each column's total and sum of squares, whole
        // numbers, so as from the table but for its rounding (|a - m|^2 summed is |a|^2 - 2 m sum
        // + n m^2).
        if let TableData::Binned(b) = &self.data
            && b.ready.load(Ordering::Relaxed)
        {
            let n = self.n as f64;
            return b.sums.iter().enumerate().map(|(j, s)| {
                let (t, q) = (s[0].load(Ordering::Relaxed) as f64, s[1].load(Ordering::Relaxed) as f64);
                match mean {
                    None => t,
                    Some(m) => {
                        let m = m[j] as f64;
                        q - 2.0 * m * t + n * m * m
                    }
                }
            }).collect();
        }
        fn go<T: Cell>(d: &[T], starts: &[usize], n: usize, mean: Option<&[f32]>) -> Vec<f64> {
            starts.par_iter().enumerate().map(|(j, s)| {
                let c = &d[*s..*s + n];
                match mean {
                    None => c.iter().map(|v| v.f() as f64).sum(),
                    Some(m) => c.iter().map(|v| (v.f() - m[j]) as f64).map(|v| v * v).sum(),
                }
            }).collect()
        }
        on_data!(self, d => go(d, &self.starts, self.n, mean))
    }

    /// The value at position `i` of column `j`.
    #[cfg(test)]
    fn at(&self, i: usize, j: usize) -> f32 {
        if let TableData::Full(h, _) = &self.data {
            return h.pattern(i / h.scan[1], i % h.scan[1])[self.cols[j] as usize];
        }
        on_data!(self, d => d[self.starts[j] + i].f())
    }

    /// The full-size frames the table reads, when it is made of them, and what stops a pass.
    fn frames(&self) -> Option<(&full::Full, &Stop)> {
        match &self.data {
            TableData::Full(h, stop) => match &h.data {
                HeldData::Full(f) => Some((f, stop)),
                _ => None,
            },
            _ => None,
        }
    }
}

/// The table's products and sums over full-size frames, each one pass over them: every core
/// takes its own stretch of frames, `R` at a time, and each block of `R` frames' kept pixels
/// (frames by rows) is one matrix product.
mod frames {
    use super::*;

    /// Frames in each block: fewer made the products slower, more gained nothing (M4 Pro).
    const R: usize = 32;

    /// One core's block of frames being filled: their kept pixels, by rows, and their positions.
    struct Block {
        a: Vec<f32>,
        at: Vec<usize>,
    }

    impl Block {
        fn new(p: usize) -> Block {
            Block { a: vec![0f32; R * p], at: Vec::with_capacity(R) }
        }

        /// Where the next frame's kept pixels go.
        fn next(&mut self, p: usize) -> &mut [f32] {
            let k = self.at.len();
            &mut self.a[k * p..(k + 1) * p]
        }

        /// The row just written: frame `i`'s.
        fn last(&self, p: usize) -> &[f32] {
            let k = self.at.len() - 1;
            &self.a[k * p..(k + 1) * p]
        }
    }

    /// c (m x n, by columns) += a (m x k, by columns, stride lda) x b (k x n, by columns, stride ldb).
    #[allow(clippy::too_many_arguments)]
    fn gemm_add(m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, c: &mut [f32], ldc: usize) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: the sizes and strides are those of the slices passed.
            unsafe { accelerate::cblas_sgemm(accelerate::COL_MAJOR, accelerate::NO_TRANS, accelerate::NO_TRANS, m as i32, n as i32, k as i32, 1.0, a.as_ptr(), lda as i32, b.as_ptr(), ldb as i32, 1.0, c.as_mut_ptr(), ldc as i32) };
        }
        #[cfg(not(target_os = "macos"))]
        {
            let a = MatRef::from_column_major_slice_with_stride(&a[..lda * (k - 1) + m], m, k, lda);
            let b = MatRef::from_column_major_slice_with_stride(&b[..ldb * (n - 1) + k], k, n, ldb);
            matmul(faer::MatMut::from_column_major_slice_with_stride_mut(&mut c[..ldc * (n - 1) + m], m, n, ldc), Accum::Add, a, b, 1.0, faer::Par::Seq);
        }
    }

    /// Frames in a block of 8-bit frames, and kept pixels turned into numbers at a time: the
    /// numbers (32 x 4096 floats, 512 KB) stay in the core's cache for their product, where
    /// floats for whole frames went out to memory and back (69 GB a pass on a 17 GB scan).
    const RB: usize = 32;
    const PS: usize = 4096;

    /// One core's block of 8-bit frames: their bytes, their positions, and room for a slice of
    /// their kept pixels as numbers.
    struct Bytes {
        b: Vec<u8>,
        at: Vec<usize>,
        a: Vec<f32>,
    }

    impl Bytes {
        fn new(len: usize) -> Bytes {
            Bytes { b: vec![0u8; RB * len], at: Vec::with_capacity(RB), a: vec![0f32; RB * PS] }
        }

        /// Kept pixels `cols[j0..j1]` of the block's frames as numbers, frame by frame (by
        /// columns, `j1 - j0` x rows).
        fn slice(&mut self, len: usize, cols: &[u32], j0: usize, j1: usize) -> &[f32] {
            let w = j1 - j0;
            for r in 0..self.at.len() {
                let src = &self.b[r * len..(r + 1) * len];
                for (o, c) in self.a[r * w..(r + 1) * w].iter_mut().zip(&cols[j0..j1]) {
                    *o = src[*c as usize] as f32;
                }
            }
            &self.a[..w * self.at.len()]
        }

        /// Pixels `j0..j1` of the block's frames as numbers, all of them (see [`dense`]).
        fn slice_all(&mut self, len: usize, j0: usize, j1: usize) -> &[f32] {
            let w = j1 - j0;
            for r in 0..self.at.len() {
                for (o, v) in self.a[r * w..(r + 1) * w].iter_mut().zip(&self.b[r * len + j0..r * len + j1]) {
                    *o = *v as f32;
                }
            }
            &self.a[..w * self.at.len()]
        }
    }

    /// Whether to take every pixel of 8-bit frames, the ones left out times 0 (in `mul`) or
    /// dropped from the result (in `mul_t`), rather than picking out the kept ones: when nearly
    /// all are kept (none left out, or hot pixels), the bytes are turned into numbers a run at a
    /// time instead of one by one through the list of kept pixels.
    fn dense(cols: &[u32], len: usize) -> bool {
        cols.len() * 10 >= len * 9
    }

    /// A frame's sum of squares about `mean`, its kept pixel `j` being `at(j)`, in 8 lanes (one
    /// chain of adds in 64-bit floats took a second a pass on a 17 GB scan).
    #[inline(always)]
    fn squares_about(mean: &[f32], at: impl Fn(usize) -> f32) -> f64 {
        let (m, rest) = mean.as_chunks::<8>();
        let mut acc = [0f32; 8];
        for (k, mm) in m.iter().enumerate() {
            for (l, (a, mu)) in acc.iter_mut().zip(mm).enumerate() {
                let d = at(8 * k + l) - mu;
                *a += d * d;
            }
        }
        let tail = 8 * m.len();
        acc.iter().map(|v| *v as f64).sum::<f64>() + rest.iter().enumerate().map(|(l, mu)| ((at(tail + l) - mu) as f64).powi(2)).sum::<f64>()
    }

    /// A frame's kept pixels' total and sum of squares, in 8 lanes of whole numbers.
    pub(super) fn total_and_squares(cols: &[u32], fr: &[u8]) -> (u64, u64) {
        let (c, rest) = cols.as_chunks::<8>();
        let (mut t, mut q) = ([0u32; 8], [0u64; 8]);
        for cc in c {
            for ((a, b), col) in t.iter_mut().zip(q.iter_mut()).zip(cc) {
                let v = fr[*col as usize] as u32;
                *a += v;
                *b += (v * v) as u64;
            }
        }
        let (mut tt, mut qq) = (t.iter().map(|v| *v as u64).sum::<u64>(), q.iter().sum::<u64>());
        for col in rest {
            let v = fr[*col as usize] as u64;
            tt += v;
            qq += v * v;
        }
        (tt, qq)
    }

    /// Every value's total and sum of squares, in 32 lanes of whole numbers.
    pub(super) fn total_and_squares_of(v: &[u8]) -> (u64, u64) {
        let (c, rest) = v.as_chunks::<32>();
        let (mut t, mut q) = ([0u32; 32], [0u32; 32]);
        // At most 255 x 255 a value: a lane's squares stay within 32 bits for 66,000 chunks.
        let (mut tt, mut qq) = (0u64, 0u64);
        for part in c.chunks(60_000) {
            for cc in part {
                for ((a, b), v) in t.iter_mut().zip(q.iter_mut()).zip(cc) {
                    let v = *v as u32;
                    *a += v;
                    *b += v * v;
                }
            }
            tt += t.iter().map(|v| *v as u64).sum::<u64>();
            qq += q.iter().map(|v| *v as u64).sum::<u64>();
            (t, q) = ([0; 32], [0; 32]);
        }
        for v in rest {
            tt += *v as u64;
            qq += (*v as u64) * (*v as u64);
        }
        (tt, qq)
    }

    /// `mul` over 8-bit frames as they are: each block of frames' bytes, a slice of pixels at a
    /// time as numbers, times that slice of x.
    fn mul_bytes(f: &full::Full, cols: &[u32], n: usize, x: &Mat<f32>, mean: Option<&[f32]>, stop: &Stop) -> (Mat<f32>, f64) {
        let (p, l) = (cols.len(), x.ncols());
        let len = f.det()[0] * f.det()[1];
        // x by rows; over every pixel when dense, the left-out ones 0.
        let all = dense(cols, len);
        let width = if all { len } else { p };
        let mut xr = vec![0f32; width * l];
        for j in 0..p {
            let at = if all { cols[j] as usize } else { j };
            for c in 0..l {
                xr[at * l + c] = x[(j, c)];
            }
        }
        let mut y = vec![0f32; n * l];
        let yo = super::super::SharedOut(y.as_mut_ptr());
        let flush = |b: &mut Bytes| {
            let rows = b.at.len();
            if rows == 0 {
                return;
            }
            let mut out = vec![0f32; l * rows];
            for j0 in (0..width).step_by(PS) {
                let j1 = (j0 + PS).min(width);
                let a = if all { b.slice_all(len, j0, j1) } else { b.slice(len, cols, j0, j1) };
                // y^T (l x rows) += x^T's slice (l x w) A_slice^T (w x rows).
                gemm_add(l, rows, j1 - j0, &xr[j0 * l..], l, a, j1 - j0, &mut out, l);
            }
            for (r, i) in b.at.iter().enumerate() {
                // SAFETY: each position's row is written by the block holding it alone.
                let dst = unsafe { std::slice::from_raw_parts_mut(yo.at(i * l), l) };
                dst.copy_from_slice(&out[r * l..(r + 1) * l]);
            }
            b.at.clear();
        };
        let parts = f
            .pass_with(n, stop, &|| (Bytes::new(len), 0f64), &|(b, spread), i, r| {
                let Some(fr) = f.bytes(i, r) else { return };
                let k = b.at.len();
                b.b[k * len..(k + 1) * len].copy_from_slice(fr);
                if let Some(m) = mean {
                    *spread += squares_about(m, |j| fr[cols[j] as usize] as f32);
                }
                b.at.push(i);
                if b.at.len() == RB {
                    flush(b);
                }
            }, &|(b, _)| flush(b))
            .unwrap_or_default();
        (Mat::from_fn(n, l, |i, c| y[i * l + c]), parts.iter().map(|(_, s)| s).sum())
    }

    /// `mul_t` over 8-bit frames as they are, as [`mul_bytes`].
    fn mul_t_bytes(f: &full::Full, cols: &[u32], n: usize, y: &Mat<f32>, squares: bool, stop: &Stop) -> Mat<f32> {
        let (p, l) = (cols.len(), y.ncols());
        let len = f.det()[0] * f.det()[1];
        // Over every pixel when dense, the kept ones picked out at the end.
        let all = dense(cols, len);
        let width = if all { len } else { p };
        let flush = |b: &mut Bytes, acc: &mut Vec<f32>| {
            let k = b.at.len();
            if k == 0 {
                return;
            }
            let yb: Vec<f32> = (0..k * l).map(|t| y[(b.at[t % k], t / k)]).collect();
            for j0 in (0..width).step_by(PS) {
                let j1 = (j0 + PS).min(width);
                let a = if all { b.slice_all(len, j0, j1) } else { b.slice(len, cols, j0, j1) };
                let sq: Vec<f32>;
                let a = if squares {
                    sq = a.iter().map(|v| v * v).collect();
                    &sq[..]
                } else {
                    a
                };
                // The sum's slice (w x l, stride width) += A_slice^T (w x rows) y_block (rows x l).
                gemm_add(j1 - j0, l, k, a, j1 - j0, &yb, k, &mut acc[j0..], width);
            }
            b.at.clear();
        };
        let parts = f
            .pass_with(n, stop, &|| (Bytes::new(len), vec![0f32; width * l]), &|(b, acc), i, r| {
                let Some(fr) = f.bytes(i, r) else { return };
                let k = b.at.len();
                b.b[k * len..(k + 1) * len].copy_from_slice(fr);
                b.at.push(i);
                if b.at.len() == RB {
                    flush(b, acc);
                }
            }, &|(b, acc)| flush(b, acc))
            .unwrap_or_default();
        let accs: Vec<&Vec<f32>> = parts.iter().map(|(_, a)| a).collect();
        let mut z = vec![0f32; width * l];
        z.par_chunks_mut(4096).enumerate().for_each(|(c, out)| {
            for (k, o) in out.iter_mut().enumerate() {
                *o = accs.iter().map(|a| a[c * 4096 + k] as f64).sum::<f64>() as f32;
            }
        });
        Mat::from_fn(p, l, |j, c| z[c * width + if all { cols[j] as usize } else { j }])
    }

    /// A times `x` (pixels x l): positions x l; and, when `mean` is given, the sum of squares
    /// of A less `mean`, from the same pass (PCA's total variance, which took a pass of its own).
    pub(super) fn mul(f: &full::Full, cols: &[u32], n: usize, x: &Mat<f32>, mean: Option<&[f32]>, stop: &Stop) -> (Mat<f32>, f64) {
        if f.byte_frames() {
            return mul_bytes(f, cols, n, x, mean, stop);
        }
        let (p, l) = (cols.len(), x.ncols());
        // x by rows is x^T (l x p) by columns.
        let xr: Vec<f32> = (0..p * l).map(|t| x[(t / l, t % l)]).collect();
        let mut y = vec![0f32; n * l];
        let yo = super::super::SharedOut(y.as_mut_ptr());
        // A block's rows: y^T (l x rows) = x^T (l x p) A_block^T (p x rows), A_block by rows
        // being A_block^T by columns.
        let flush = |b: &mut Block| {
            let rows = b.at.len();
            if rows == 0 {
                return;
            }
            let mut out = vec![0f32; l * rows];
            gemm_add(l, rows, p, &xr, l, &b.a, p, &mut out, l);
            for (r, i) in b.at.iter().enumerate() {
                // SAFETY: each position's row is written by the block holding it alone.
                let dst = unsafe { std::slice::from_raw_parts_mut(yo.at(i * l), l) };
                dst.copy_from_slice(&out[r * l..(r + 1) * l]);
            }
            b.at.clear();
        };
        let parts = f
            .pass_rows(n, cols, stop, &|| (Block::new(p), 0f64), &|(b, _)| b.next(p), &|(b, spread), i| {
                b.at.push(i);
                if let Some(m) = mean {
                    let row = b.last(p);
                    *spread += squares_about(m, |j| row[j]);
                }
                if b.at.len() == R {
                    flush(b);
                }
            }, &|(b, _)| flush(b))
            .unwrap_or_default();
        (Mat::from_fn(n, l, |i, c| y[i * l + c]), parts.iter().map(|(_, s)| s).sum())
    }

    /// A^T times `y` (positions x l): pixels x l, or with `squares` (A o A)^T y. Each core adds
    /// its stretch's products into a sum of its own, pixels x l; the cores' sums are added at the
    /// end.
    pub(super) fn mul_t(f: &full::Full, cols: &[u32], n: usize, y: &Mat<f32>, squares: bool, stop: &Stop) -> Mat<f32> {
        if f.byte_frames() {
            return mul_t_bytes(f, cols, n, y, squares, stop);
        }
        let (p, l) = (cols.len(), y.ncols());
        // The sum (p x l, by columns) += A_block^T (p x rows: A_block by rows) y_block (rows x l).
        let flush = |b: &mut Block, acc: &mut Vec<f32>| {
            let k = b.at.len();
            if k == 0 {
                return;
            }
            let yb: Vec<f32> = (0..k * l).map(|t| y[(b.at[t % k], t / k)]).collect();
            if squares {
                b.a[..k * p].iter_mut().for_each(|v| *v *= *v);
            }
            gemm_add(p, l, k, &b.a, p, &yb, k, acc, p);
            b.at.clear();
        };
        let parts = f
            .pass_rows(n, cols, stop, &|| (Block::new(p), vec![0f32; p * l]), &|(b, _)| b.next(p), &|(b, acc), i| {
                b.at.push(i);
                if b.at.len() == R {
                    flush(b, acc);
                }
            }, &|(b, acc)| flush(b, acc))
            .unwrap_or_default();
        let accs: Vec<&Vec<f32>> = parts.iter().map(|(_, a)| a).collect();
        // The cores' sums added on every core.
        let mut z = vec![0f32; p * l];
        z.par_chunks_mut(4096).enumerate().for_each(|(c, out)| {
            for (k, o) in out.iter_mut().enumerate() {
                *o = accs.iter().map(|a| a[c * 4096 + k] as f64).sum::<f64>() as f32;
            }
        });
        Mat::from_fn(p, l, |j, c| z[c * p + j])
    }

    /// Each column's sum, or its sum of squares about `mean`.
    pub(super) fn col_sums(f: &full::Full, cols: &[u32], n: usize, mean: Option<&[f32]>, stop: &Stop) -> Vec<f64> {
        let p = cols.len();
        let parts = f
            .pass_rows(n, cols, stop, &|| (vec![0f64; p], vec![0f32; p]), &|(_, row)| row, &|(s, row), _| match mean {
                None => s.iter_mut().zip(row.iter()).for_each(|(a, v)| *a += *v as f64),
                Some(m) => s.iter_mut().zip(row.iter()).zip(m).for_each(|((a, v), mu)| {
                    let d = (v - mu) as f64;
                    *a += d * d;
                }),
            }, &|_| {})
            .unwrap_or_default();
        let mut out = vec![0f64; p];
        for (s, _) in parts {
            out.iter_mut().zip(s).for_each(|(a, b)| *a += b);
        }
        out
    }
}

/// The binning, on top of full-size frames' own, for PCA or NMF of `k` components over them
/// that leaves every core's sums and blocks (each about pixels x (k + 10 + 32) floats, plus 32
/// frames' bytes) within a quarter of the free memory: 1 for a 515 x 515 detector on any
/// computer here, more for a 1024 x 1024 one on many cores.
pub fn full_size_bin(held: &Held, k: usize) -> usize {
    let room = crate::memory_free(0).unwrap_or(8 << 30) / 4;
    let cores = rayon::current_num_threads().max(1) as u64;
    let raw = (held.det[0] * held.det[1]) as u64;
    let mut b = 1usize;
    while b < 16 && cores * (raw / (b * b) as u64 * 4 * (k as u64 + 42) + raw * 32) > room {
        b *= 2;
    }
    b
}

/// The binning on top of the held one that brings the pixels down to `MOST_PIXELS`.
fn extra_bin(det: [usize; 2]) -> usize {
    let mut b = 1;
    while (det[0] / b) * (det[1] / b) > MOST_PIXELS {
        b *= 2;
    }
    b
}

/// The held data as a table, binned `extra` x `extra` further, leaving out pixels `mask` (on the
/// held patterns) marks. Not binned further, the table is the held data itself.
fn table(held: &Arc<Held>, extra: usize, mask: Option<&[bool]>, stop: &Stop) -> Result<Table, String> {
    let n = held.scan[0] * held.scan[1];
    let (dh, dw) = (held.det[0] / extra, held.det[1] / extra);
    let masked = |oy: usize, ox: usize| {
        mask.is_some_and(|m| (oy * extra..(oy + 1) * extra).any(|y| (ox * extra..(ox + 1) * extra).any(|x| m[y * held.det[1] + x])))
    };
    let cols: Vec<u32> = (0..dh * dw).filter(|&p| !masked(p / dw, p % dw)).map(|p| p as u32).collect();
    if let HeldData::Full(_) = held.data {
        let h = if extra > 1 { Arc::new(held.binned(extra)) } else { held.clone() };
        return Ok(Table { data: TableData::Full(h, stop.clone()), card: None, card_cols: 0, card_sums: None, card_name: None, off_card: AtomicBool::new(false), starts: Vec::new(), n, cols, det: [dh, dw], bin: held.bin * extra });
    }
    if extra == 1 && !held.is_rebuilt() {
        let starts = cols.iter().map(|p| *p as usize * n).collect();
        return Ok(Table { data: TableData::Held(held.clone()), card: None, card_cols: 0, card_sums: None, card_name: None, off_card: AtomicBool::new(false), starts, n, cols, det: [dh, dw], bin: held.bin });
    }
    let starts = (0..cols.len()).map(|j| j * n).collect();
    // 8-bit counts are binned as they go to the card; made here only if they don't.
    if matches!(held.data, HeldData::U8(_)) && extra * extra * 255 <= 65535 {
        let sums = (0..cols.len()).map(|_| [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)]).collect();
        let b = Binned { held: held.clone(), extra, dw, made: std::sync::OnceLock::new(), sums, ready: AtomicBool::new(false) };
        return Ok(Table { data: TableData::Binned(Box::new(b)), card: None, card_cols: 0, card_sums: None, card_name: None, off_card: AtomicBool::new(false), starts, n, cols, det: [dh, dw], bin: held.bin * extra });
    }
    // One column: the sum of the held runs of the pixels it bins.
    let fill = |p: u32, col: &mut [f32]| {
        let (oy, ox) = (p as usize / dw, p as usize % dw);
        for y in oy * extra..(oy + 1) * extra {
            for x in ox * extra..(ox + 1) * extra {
                held.add_run(y * held.det[1] + x, col);
            }
        }
    };
    let small = matches!(held.data, HeldData::U16(_)) && extra == 1;
    let data = if small {
        let mut d = vec![0u16; n * cols.len()];
        d.par_chunks_mut(n.max(1)).zip(cols.par_iter()).try_for_each_init(|| vec![0f32; n], |buf, (col, &p)| -> Result<(), String> {
            stop.check().map_err(|_| "stopped".to_string())?;
            buf.fill(0.0);
            fill(p, buf);
            for (o, v) in col.iter_mut().zip(buf.iter()) {
                *o = *v as u16;
            }
            Ok(())
        })?;
        TableData::U16(d)
    } else {
        let mut d = vec![0f32; n * cols.len()];
        d.par_chunks_mut(n.max(1)).zip(cols.par_iter()).try_for_each(|(col, &p)| -> Result<(), String> {
            stop.check().map_err(|_| "stopped".to_string())?;
            fill(p, col);
            Ok(())
        })?;
        TableData::F32(d)
    };
    Ok(Table { data, card: None, card_cols: 0, card_sums: None, card_name: None, off_card: AtomicBool::new(false), starts, n, cols, det: [dh, dw], bin: held.bin * extra })
}

/// Gaussian numbers from a fixed seed (Box-Muller on a 64-bit LCG), for the random start.
/// Made 4096 at a time on every core, each run from its own seed (a single run took 0.1 s for
/// a start 23 wide at full size).
fn gaussian(seed: u64, len: usize) -> Vec<f32> {
    let mut out = vec![0f32; len];
    out.par_chunks_mut(4096).enumerate().for_each(|(b, part)| {
        let mut s = (seed ^ (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        part.iter_mut().for_each(|v| *v = ((-2.0 * next().ln()).sqrt() * (std::f64::consts::TAU * next()).cos()) as f32);
    });
    out
}

/// A matrix's values, column after column.
fn cols_of(m: &Mat<f32>) -> Vec<f32> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for c in 0..m.ncols() {
        out.extend(m.col(c).iter().copied());
    }
    out
}

/// A matrix from its values column after column.
fn from_cols(v: &[f32], rows: usize, cols: usize) -> Mat<f32> {
    MatRef::from_column_major_slice(&v[..rows * cols], rows, cols).to_owned()
}

fn thin_q(z: &Mat<f32>) -> Mat<f32> {
    fsb_pca::par::thin_q(z)
}

/// PCA of the table less its column means: `k` components (pixels), their scores (positions),
/// each component's share of the variance.
fn pca(t: &Table, k: usize, stop: &Stop) -> Result<Pca, String> {
    let (n, p) = (t.n, t.cols.len());
    super::report(0.05, "PCA");
    // The mean pattern: the held data has it already when the table is the held data itself.
    let mean: Vec<f32> = match &t.data {
        TableData::Held(h) | TableData::Full(h, _) if h.mean.len() == h.det[0] * h.det[1] => t.cols.iter().map(|c| h.mean[*c as usize]).collect(),
        _ => t.col_sums(None).iter().map(|s| (s / n.max(1) as f64) as f32).collect(),
    };
    let l = (k + 10).min(p).min(n).max(1);
    // A_c x: the table less its means, times x (p x l), without making the centred table.
    let centred = |mut y: Mat<f32>, x: &Mat<f32>| -> Mat<f32> {
        for c in 0..x.ncols() {
            let s: f32 = (0..p).map(|j| mean[j] * x[(j, c)]).sum();
            for i in 0..n {
                y[(i, c)] -= s;
            }
        }
        y
    };
    let times = |x: &Mat<f32>| centred(t.mul(x), x);
    let spread = std::sync::Mutex::new(0f64);
    // A_c^T y (n x l).
    let times_t = |y: &Mat<f32>| -> Mat<f32> {
        let mut z = t.mul_t(y);
        for c in 0..y.ncols() {
            let s: f32 = (0..n).map(|i| y[(i, c)]).sum();
            for j in 0..p {
                z[(j, c)] -= mean[j] * s;
            }
        }
        z
    };
    // The passes over the data; the total variance alongside, on the processor, while the card
    // (if there is one) does the products.
    let passes = || -> Result<(Mat<f32>, Mat<f32>), String> {
        let g = gaussian(7, p * l);
        let omega = Mat::<f32>::from_fn(p, l, |i, j| g[j * p + i]);
        // Six passes over the data in all, each about as long: reported after each (it stopped at
        // 45 % with a third of the work still to go).
        // Over full-size frames the total variance comes from this first pass.
        let first = match t.frames() {
            Some(_) => {
                let (y, s) = t.mul_frames(&omega, Some(&mean));
                *spread.lock().unwrap() = s;
                centred(y, &omega)
            }
            None => times(&omega),
        };
        let mut q = thin_q(&first);
        super::report(0.2, "PCA");
        for pass in 0..2 {
            stop.check().map_err(|_| "stopped".to_string())?;
            let z = thin_q(&times_t(&q));
            super::report(0.2 + 0.15 * (2 * pass + 1) as f32, "PCA");
            q = thin_q(&times(&z));
            super::report(0.2 + 0.15 * (2 * pass + 2) as f32, "PCA");
        }
        stop.check().map_err(|_| "stopped".to_string())?;
        // B^T = A_c^T Q; its small Gram matrix gives the singular values and right vectors.
        let z = times_t(&q);
        // A pass over full-size frames ended part-way gives nothing to use.
        stop.check().map_err(|_| "stopped".to_string())?;
        super::report(0.9, "PCA");
        Ok((q, z))
    };
    // The total variance: |A|^2 less n |mean|^2, each pixel's |a - m|^2 summed over the positions
    // being |a|^2 - n m^2. A table all on the card squares its values there after the passes (one
    // more pass, a tenth of the time the processor took alongside them); kept sums of binned
    // counts are whole numbers, kept exactly.
    let on_card = t.card.is_some() && t.card_cols == p && !matches!(&t.data, TableData::Binned(b) if b.ready.load(Ordering::Relaxed));
    let (done, total) = match t.frames() {
        Some(_) => {
            let d = passes();
            (d, *spread.lock().unwrap())
        }
        None if on_card => {
            let d = passes();
            let all = t.mul_t_squares(&Mat::<f32>::from_fn(n, 1, |_, _| 1.0));
            let s = (0..p).map(|j| all[(j, 0)] as f64 - n as f64 * mean[j] as f64 * mean[j] as f64).sum::<f64>();
            (d, s.max(0.0))
        }
        None => rayon::join(passes, || {
            let mut t0 = std::time::Instant::now();
            let s = t.col_sums(Some(&mean)).iter().sum::<f64>();
            lap("total variance on the processor", &mut t0);
            s
        }),
    };
    let (q, z) = done?;
    let Svd { sv, right: comps, left } = svd_of(&q, &z, k)?;
    let scores = Mat::<f32>::from_fn(n, sv.len(), |i, c| left[(i, c)] * sv[c] as f32);
    // The share of the total variance.
    let share = sv.iter().map(|s| s * s / total.max(1e-300)).collect();
    Ok(Pca { comps, scores, share, mean })
}

/// An SVD, largest first: the singular values, the right vectors (pixels x k) and the left
/// vectors (positions x k).
struct Svd {
    sv: Vec<f64>,
    right: Mat<f32>,
    left: Mat<f32>,
}

/// The SVD of Q B (Q positions x l with orthonormal columns, B^T = `bt` pixels x l), `k` of it
/// at most. From B's small Gram matrix.
fn svd_of(q: &Mat<f32>, bt: &Mat<f32>, k: usize) -> Result<Svd, String> {
    let (n, p, l) = (q.nrows(), bt.nrows(), bt.ncols());
    // The small products below in 64-bit floats through faer on every core: as plain loops on
    // one core they were about a billion multiply-adds at full size with 32 components.
    let par = faer::Par::rayon(0);
    let z64 = Mat::<f64>::from_fn(p, l, |i, j| bt[(i, j)] as f64);
    let mut gram = Mat::<f64>::zeros(l, l);
    matmul(gram.as_mut(), Accum::Replace, z64.transpose(), z64.as_ref(), 1.0, par);
    let evd = gram.self_adjoint_eigen(Side::Lower).map_err(|e| format!("eigen-solve failed: {e:?}"))?;
    let vals = evd.S().column_vector();
    let w = evd.U();
    let k = k.min(l);
    let sv: Vec<f64> = (0..k).map(|c| vals[l - 1 - c].max(0.0).sqrt()).collect();
    // Right vectors: B^T w / s (p x k); left: Q w.
    let wk = Mat::<f64>::from_fn(l, k, |r, c| w[(r, l - 1 - c)]);
    let mut zw = Mat::<f64>::zeros(p, k);
    matmul(zw.as_mut(), Accum::Replace, z64.as_ref(), wk.as_ref(), 1.0, par);
    drop(z64);
    let right = Mat::<f32>::from_fn(p, k, |j, c| (zw[(j, c)] / sv[c].max(1e-30)) as f32);
    let q64 = Mat::<f64>::from_fn(n, l, |i, j| q[(i, j)] as f64);
    let mut qw = Mat::<f64>::zeros(n, k);
    matmul(qw.as_mut(), Accum::Replace, q64.as_ref(), wk.as_ref(), 1.0, par);
    let left = Mat::<f32>::from_fn(n, k, |i, c| qw[(i, c)] as f32);
    Ok(Svd { sv, right, left })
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

impl Scale {
    fn new(rows: &[f64], cols: &[f64]) -> Scale {
        let inv = |v: &[f64]| v.iter().map(|t| if *t > 0.0 { (1.0 / t.sqrt()) as f32 } else { 0.0 }).collect();
        let back = |v: &[f64]| v.iter().map(|t| t.max(0.0).sqrt() as f32).collect();
        Scale { row: inv(rows), col: inv(cols), row_back: back(rows), col_back: back(cols) }
    }
}

/// Each row of `m` times its factor in `f`.
fn scale_rows(m: &mut Mat<f32>, f: &[f32]) {
    for c in 0..m.ncols() {
        for (v, s) in m.col_mut(c).iter_mut().zip(f) {
            *v *= s;
        }
    }
}

/// A' x, A' being the table scaled by `s` (or the table itself).
fn smul(t: &Table, s: Option<&Scale>, x: &Mat<f32>) -> Mat<f32> {
    let Some(s) = s else { return t.mul(x) };
    let mut xs = x.clone();
    scale_rows(&mut xs, &s.col);
    let mut y = t.mul(&xs);
    scale_rows(&mut y, &s.row);
    y
}

/// A'^T y, as [`smul`].
fn smul_t(t: &Table, s: Option<&Scale>, y: &Mat<f32>) -> Mat<f32> {
    let Some(s) = s else { return t.mul_t(y) };
    let mut ys = y.clone();
    scale_rows(&mut ys, &s.row);
    let mut z = t.mul_t(&ys);
    scale_rows(&mut z, &s.col);
    z
}

/// Each pixel's total over the scan: from the held data's mean pattern, the sums kept as binned
/// counts went to the card, the card, or the processor, whichever comes first.
fn col_totals(t: &Table) -> Vec<f64> {
    match &t.data {
        TableData::Held(h) | TableData::Full(h, _) if h.mean.len() == h.det[0] * h.det[1] => return t.cols.iter().map(|c| h.mean[*c as usize] as f64 * t.n as f64).collect(),
        TableData::Binned(b) if b.ready.load(Ordering::Relaxed) => return t.col_sums(None),
        _ => {}
    }
    if t.card.is_some() && t.card_cols == t.p() {
        let z = t.mul_t(&Mat::<f32>::from_fn(t.n, 1, |_, _| 1.0));
        return (0..t.p()).map(|j| z[(j, 0)] as f64).collect();
    }
    t.col_sums(None)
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

/// [`Range`] of the table, `l` wide, Poisson-scaled if `poisson`: 2 + 2 `power` passes over the
/// data, and one more for |A'|^2 (every value squared). Each position's total comes from the
/// first pass, a column of ones beside the random start. `what` and `at` are for the progress
/// shown.
fn range(t: &Table, l: usize, poisson: bool, power: usize, stop: &Stop, what: &str, at: (f32, f32)) -> Result<Range, String> {
    let (n, p) = (t.n, t.p());
    let steps = (3 + 2 * power) as f32;
    let report = |s: usize| super::report(at.0 + (at.1 - at.0) * s as f32 / steps, what);
    let stopped = || stop.check().map_err(|_| "stopped".to_string());
    let cols = poisson.then(|| col_totals(t));
    let inv = |v: f64| if v > 0.0 { (1.0 / v.sqrt()) as f32 } else { 0.0 };
    let g = gaussian(7, p * l);
    let extra = poisson as usize;
    let x = Mat::<f32>::from_fn(p, l + extra, |j, c| if c < l { g[c * p + j] * cols.as_ref().map_or(1.0, |cc| inv(cc[j])) } else { 1.0 });
    let y = t.mul(&x);
    stopped()?;
    let scale = cols.map(|c| Scale::new(&(0..n).map(|i| y[(i, l)] as f64).collect::<Vec<_>>(), &c));
    let s = scale.as_ref();
    let mut y0 = y.subcols(0, l).to_owned();
    if let Some(s) = s {
        scale_rows(&mut y0, &s.row);
    }
    let mut q = thin_q(&y0);
    report(1);
    for pass in 0..power {
        stopped()?;
        let z = thin_q(&smul_t(t, s, &q));
        report(2 + 2 * pass);
        q = thin_q(&smul(t, s, &z));
        report(3 + 2 * pass);
    }
    stopped()?;
    let bt = smul_t(t, s, &q);
    report(2 + 2 * power);
    // |A'|^2: each pixel's squares, each weighted by its position's 1 / total, and by its own.
    let w = Mat::<f32>::from_fn(n, 1, |i, _| s.map_or(1.0, |s| s.row[i] * s.row[i]));
    let sq = t.mul_t_squares(&w);
    let norm2 = (0..p).map(|j| sq[(j, 0)] as f64 * s.map_or(1.0, |s| s.col[j] as f64 * s.col[j] as f64)).sum::<f64>();
    // A pass over full-size frames ended part-way gives nothing to use.
    stopped()?;
    report(3 + 2 * power);
    Ok(Range { q, bt, norm2, scale })
}

/// HALS's step for each row x of a block of W (or H), `m` x `k` by rows: the rows of
/// `a` - X G, `a` being A' H^T (or W^T A') and G H H^T (or W^T W), k x k by rows, so that each
/// row's coordinates can be updated one at a time from it (see [`update`]).
fn gradient(a: &[f32], x: &[f32], g: &[f32], m: usize, k: usize) -> Vec<f32> {
    let mut out = a.to_vec();
    matmul(faer::MatMut::from_row_major_slice_mut(&mut out, m, k), Accum::Add, MatRef::from_row_major_slice(x, m, k), MatRef::from_row_major_slice(g, k, k), -1.0, faer::Par::Seq);
    out
}

/// HALS's update of one row x of W (or H), one coordinate after another: each the
/// least-squares best with the others held, `floor` at least, `r` (from [`gradient`]) kept
/// equal to a - x G as it goes, so each costs k multiply-adds that run side by side (a dot
/// product of x with a row of G for each, added up one after another, was slower). Going over
/// the coordinates twice a pass took fewer passes but longer in all.
///
/// Returns the size of the projected gradient before each step, summed: how far from a best
/// answer the row was (0 at one).
fn update(x: &mut [f32], r: &mut [f32], g: &[f32], k: usize, floor: f32) -> f64 {
    let mut off = 0f64;
    for c in 0..k {
        // r is minus the gradient; at the floor only a gradient that goes up from it counts.
        if x[c] > floor || r[c] > 0.0 {
            off += r[c].abs() as f64;
        }
        let d = g[c * k + c];
        if d <= 0.0 {
            continue;
        }
        let new = (x[c] + r[c] / d).max(floor);
        let step = new - x[c];
        if step != 0.0 {
            x[c] = new;
            for (rr, gg) in r.iter_mut().zip(&g[c * k..(c + 1) * k]) {
                *rr -= step * gg;
            }
        }
    }
    off
}

/// The NMF start from the SVD (NNDSVDa: Boutsidis and Gallopoulos 2008, as scikit-learn makes
/// it): each singular pair split into its positive and negative parts, the larger kept; zeros
/// (and components past the SVD's) filled with `avg`, the data's mean. W positions x k and H
/// pixels x k, each by rows.
fn nndsvda(sv: &[f64], left: &Mat<f32>, right: &Mat<f32>, k: usize, avg: f32) -> (Vec<f32>, Vec<f32>) {
    let (n, p) = (left.nrows(), right.nrows());
    let mut w = vec![0f32; n * k];
    let mut h = vec![0f32; p * k];
    let norm = |it: &mut dyn Iterator<Item = f32>| it.map(|x| x * x).sum::<f32>().sqrt();
    for c in 0..k.min(sv.len()) {
        let (u, v) = (left.col(c), right.col(c));
        let (up, un) = (norm(&mut u.iter().map(|x| x.max(0.0))), norm(&mut u.iter().map(|x| (-x).max(0.0))));
        let (vp, vn) = (norm(&mut v.iter().map(|x| x.max(0.0))), norm(&mut v.iter().map(|x| (-x).max(0.0))));
        let sign = if up * vp >= un * vn { 1.0 } else { -1.0 };
        let (nu, nv) = if sign > 0.0 { (up, vp) } else { (un, vn) };
        let lbd = (sv[c] as f32 * nu * nv).sqrt();
        for i in 0..n {
            w[i * k + c] = lbd * (sign * u[i]).max(0.0) / nu.max(1e-30);
        }
        for j in 0..p {
            h[j * k + c] = lbd * (sign * v[j]).max(0.0) / nv.max(1e-30);
        }
    }
    w.iter_mut().chain(h.iter_mut()).filter(|v| **v == 0.0).for_each(|v| *v = avg);
    (w, h)
}

/// NMF of A' ~ Q B (`q` positions x l, `bt` = B^T pixels x l), A' ~ W H with W (positions x k)
/// and H (k x pixels) not negative, by randomised HALS (hierarchical alternating least squares:
/// Cichocki and Phan 2009; on compressed data, Erichson, Mendible, Wihlborn and Kutz 2018), from
/// `w` and `h` (each by rows: a position's k values together, a pixel's together), for at most
/// `iters` passes or until it is near enough a best answer (see [`NMF_TOL`]). `norm2` is |A'|^2.
/// Returns the misfit to A' as a share of its size, and the passes made.
///
/// Each half of a pass is one sweep over every core, a block of pixels (or positions) each:
/// its rows of W^T A' (or A' H^T) as one product, its HALS updates, and its share of H H^T and
/// B H^T (or W^T W and Q^T W) for the other half.
#[allow(clippy::too_many_arguments)]
fn hals(q: &Mat<f32>, bt: &Mat<f32>, w: &mut [f32], h: &mut [f32], k: usize, iters: usize, norm2: f64, stop: &Stop) -> Result<(f64, usize), String> {
    let (n, p, l) = (q.nrows(), bt.nrows(), q.ncols());
    let threads = rayon::current_num_threads().max(1);
    let block = |len: usize| len.div_ceil(4 * threads).clamp(256, 4096);
    let (bn, bp) = (block(n), block(p));
    const EPS: f32 = 1e-12;
    let seq = faer::Par::Seq;
    // A k x k matrix by rows, from blocks' shares added in 64-bit floats.
    let add = |parts: &[Vec<f32>], len: usize| -> Vec<f32> { (0..len).map(|t| parts.iter().map(|v| v[t] as f64).sum::<f64>() as f32).collect() };
    // The W half: with `update`, W's HALS updates against A' H^T = Q (B H^T) (`bht` l x k by
    // rows) and H H^T; then its share of Q^T W (l x k) and W^T W, and of tr(W^T A' H^T).
    let w_half = |w: &mut [f32], bht: Option<(&[f32], &[f32])>| -> (Vec<f32>, Vec<f32>, f64, f64) {
        let parts: Vec<(Vec<f32>, Vec<f32>, f64, f64)> = w
            .par_chunks_mut(bn * k)
            .enumerate()
            .map(|(b, wb)| {
                let m = wb.len() / k;
                let qb = q.as_ref().subrows(b * bn, m);
                let (mut cross, mut off) = (0f64, 0f64);
                if let Some((bht, hht)) = bht {
                    let mut aht = vec![0f32; m * k];
                    matmul(faer::MatMut::from_row_major_slice_mut(&mut aht, m, k), Accum::Replace, qb, MatRef::from_row_major_slice(bht, l, k), 1.0, seq);
                    let mut g = gradient(&aht, wb, hht, m, k);
                    for (wi, gi) in wb.chunks_mut(k).zip(g.chunks_exact_mut(k)) {
                        off += update(wi, gi, hht, k, EPS);
                    }
                    cross += wb.iter().zip(&aht).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
                }
                let wv = MatRef::from_row_major_slice(wb, m, k);
                let mut wq = vec![0f32; l * k];
                matmul(faer::MatMut::from_row_major_slice_mut(&mut wq, l, k), Accum::Replace, qb.transpose(), wv, 1.0, seq);
                let mut wtw = vec![0f32; k * k];
                matmul(faer::MatMut::from_row_major_slice_mut(&mut wtw, k, k), Accum::Replace, wv.transpose(), wv, 1.0, seq);
                (wq, wtw, cross, off)
            })
            .collect();
        let (wq, wtw): (Vec<Vec<f32>>, Vec<Vec<f32>>) = parts.iter().map(|(a, b, _, _)| (a.clone(), b.clone())).unzip();
        (add(&wq, l * k), add(&wtw, k * k), parts.iter().map(|x| x.2).sum(), parts.iter().map(|x| x.3).sum())
    };
    let (mut wq, mut wtw, _, _) = w_half(w, None);
    // |B|^2 = |Q B|^2: A' less what Q B leaves out.
    let inside: f64 = (0..l).map(|c| bt.col(c).iter().map(|v| *v as f64 * *v as f64).sum::<f64>()).sum();
    let mut offs: Option<f64> = None;
    let mut errs: Vec<f64> = Vec::new();
    let (mut misfit, mut passes) = (1.0, 0);
    for it in 0..iters {
        stop.check().map_err(|_| "stopped".to_string())?;
        super::report(0.8 + 0.2 * it as f32 / iters as f32, &format!("NMF pass {}", it + 1));
        passes = it + 1;
        // H: W^T A' ~ (Q^T W)^T B, and W^T W; then H H^T and B H^T.
        let (wq_r, wtw_r) = (&wq, &wtw);
        let parts: Vec<(Vec<f32>, Vec<f32>, f64)> = h
            .par_chunks_mut(bp * k)
            .enumerate()
            .map(|(b, hb)| {
                let m = hb.len() / k;
                let btb = bt.as_ref().subrows(b * bp, m);
                let mut wta = vec![0f32; m * k];
                matmul(faer::MatMut::from_row_major_slice_mut(&mut wta, m, k), Accum::Replace, btb, MatRef::from_row_major_slice(wq_r, l, k), 1.0, seq);
                let mut g = gradient(&wta, hb, wtw_r, m, k);
                let mut off = 0f64;
                for (hc, gc) in hb.chunks_mut(k).zip(g.chunks_exact_mut(k)) {
                    off += update(hc, gc, wtw_r, k, 0.0);
                }
                let hv = MatRef::from_row_major_slice(hb, m, k);
                let mut hht = vec![0f32; k * k];
                matmul(faer::MatMut::from_row_major_slice_mut(&mut hht, k, k), Accum::Replace, hv.transpose(), hv, 1.0, seq);
                let mut bht = vec![0f32; l * k];
                matmul(faer::MatMut::from_row_major_slice_mut(&mut bht, l, k), Accum::Replace, btb.transpose(), hv, 1.0, seq);
                (hht, bht, off)
            })
            .collect();
        let off_h: f64 = parts.iter().map(|x| x.2).sum();
        let (hhts, bhts): (Vec<Vec<f32>>, Vec<Vec<f32>>) = parts.into_iter().map(|(a, b, _)| (a, b)).unzip();
        let (hht, bht) = (add(&hhts, k * k), add(&bhts, l * k));
        // W: A' H^T ~ Q (B H^T), and H H^T.
        let (wq2, wtw2, cross, off_w) = w_half(w, Some((&bht, &hht)));
        (wq, wtw) = (wq2, wtw2);
        // How well it fits: |A'|^2 - 2 tr(W^T A' H^T) + tr(W^T W H H^T).
        let quad: f64 = wtw.iter().zip(&hht).map(|(a, b)| *a as f64 * *b as f64).sum();
        let err = (inside - 2.0 * cross + quad).max(0.0);
        misfit = ((norm2 - inside + err).max(0.0) / norm2.max(1e-300)).sqrt();
        // How far from a best answer, as a share of how far the start was.
        let off = off_h + off_w;
        let first = *offs.get_or_insert(off);
        errs.push(norm2 - inside + err);
        if times() {
            eprintln!("    pass {}: misfit {misfit:.6}, to Q B {:.6}, gradient {:.2e}", it + 1, (err / inside.max(1e-300)).sqrt(), off / first.max(1e-300));
        }
        let level = it >= 10 && (errs[it - 10] - errs[it]).abs() <= NMF_LEVEL * errs[it];
        if off <= NMF_TOL * first || off <= NMF_NEAR * first && level {
            break;
        }
    }
    Ok((misfit, passes))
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
    let mut tl = std::time::Instant::now();
    let mut nmf_passes = 0;
    let (patterns, maps, weight, misfit, mean) = match (method, poisson) {
        (Method::Pca, false) => {
            let pc = pca(t, k, stop)?;
            lap("PCA", &mut tl);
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
            lap("range", &mut tl);
            let Svd { sv, right, left } = svd_of(&r.q, &r.bt, k)?;
            // The data's mean: 1^T Q B 1 / (n p).
            let qs: Vec<f64> = (0..l).map(|c| r.q.col(c).iter().map(|v| *v as f64).sum()).collect();
            let bs: Vec<f64> = (0..l).map(|c| r.bt.col(c).iter().map(|v| *v as f64).sum()).collect();
            let avg = (qs.iter().zip(&bs).map(|(a, b)| a * b).sum::<f64>() / (n * p) as f64).max(0.0) as f32;
            let (mut w, mut h) = nndsvda(&sv, &left, &right, k, avg);
            lap("start", &mut tl);
            let (misfit, passes) = hals(&r.q, &r.bt, &mut w, &mut h, k, 300, r.norm2, stop)?;
            lap(&format!("HALS, {passes} passes"), &mut tl);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Held data made of two patterns mixed in two maps, with a little noise: a disc and a ring.
    fn two_parts() -> Held {
        two_parts_with(0.05, 0.3)
    }

    /// [`two_parts`] with noise of `noise` (as a share of the brightest value, 10), the disc's
    /// map rising from `floor` to 1 across the scan.
    fn two_parts_with(noise: f32, floor: f32) -> Held {
        let (scan, det) = ([24, 30], [16, 16]);
        let n = scan[0] * scan[1];
        let disc: Vec<f32> = (0..256).map(|i| if ((i % 16) as f32 - 7.5).hypot((i / 16) as f32 - 7.5) < 3.0 { 10.0 } else { 0.0 }).collect();
        let ring: Vec<f32> = (0..256).map(|i| {
            let r = ((i % 16) as f32 - 7.5).hypot((i / 16) as f32 - 7.5);
            if (5.0..7.0).contains(&r) { 6.0 } else { 0.0 }
        }).collect();
        let g = gaussian(3, n * 256);
        let mut data = vec![0f32; 256 * n];
        for i in 0..n {
            let (y, x) = (i / scan[1], i % scan[1]);
            let (a, b) = (x as f32 / 29.0, y as f32 / 23.0);
            for p in 0..256 {
                data[p * n + i] = (a * disc[p] + (1.0 - a) * floor * disc[p] + b * ring[p] + noise * g[p * n + i]).max(0.0);
            }
        }
        Held::from_f32(scan, det, data)
    }

    #[test]
    fn rebuilt_data_reads_like_the_data_it_came_from() {
        let h = Arc::new(two_parts());
        let r = reduce(&h, Method::Pca, 4, None, &Stop::never()).unwrap();
        // All components back: the same patterns, near enough (only noise is left out).
        let rb = r.rebuilt(4);
        assert!(rb.is_rebuilt());
        let (a, b) = (h.pattern(5, 7), rb.pattern(5, 7));
        let err: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.iter().sum::<f32>();
        assert!(err < 0.05, "{err}");
        // A detector over rebuilt data, by its sums, against adding up its rebuilt runs.
        let d = super::super::Detector::ring(h.det, 8.0, 8.0, 0.0, 5.0);
        let img = rb.images(std::slice::from_ref(&d)).remove(0);
        let mut by_runs = vec![0f32; img.len()];
        for (p, w) in &d.pixels {
            let mut run = vec![0f32; img.len()];
            rb.add_run(*p as usize, &mut run);
            for (o, v) in by_runs.iter_mut().zip(&run) {
                *o += w * v;
            }
        }
        for (x, y) in img.iter().zip(&by_runs) {
            assert!((x - y).abs() < 1e-2 * y.abs().max(1.0), "{x} {y}");
        }
    }

    #[test]
    fn every_run_and_every_copy_of_the_data_has_its_own_number() {
        // The window keeps what it made from components and held data under these numbers, so a
        // run made again, even of the same data into the same place in memory, must not share one.
        let h = Arc::new(two_parts());
        let first = reduce(&h, Method::Pca, 2, None, &Stop::never()).unwrap();
        let id = first.id;
        drop(first);
        let again = reduce(&h, Method::Pca, 2, None, &Stop::never()).unwrap();
        assert_ne!(again.id, id);
        let made = [again.rebuilt(2).id(), again.rebuilt(2).id(), h.binned(2).id(), h.shifted(&[]).id(), h.id()];
        let distinct: std::collections::HashSet<_> = made.iter().collect();
        assert_eq!(distinct.len(), made.len());
    }

    #[test]
    fn pca_and_nmf_find_the_two_parts() {
        let h = Arc::new(two_parts());
        let pca = reduce(&h, Method::Pca, 4, None, &Stop::never()).unwrap();
        // Two parts that change: two components hold nearly all the variance.
        assert!(pca.weight[0] + pca.weight[1] > 0.98, "{:?}", pca.weight);
        assert!(pca.weight[2] < 0.01);
        let nmf = reduce(&h, Method::Nmf, 2, None, &Stop::never()).unwrap();
        // Poisson-scaled, the noise alone in the pixels off the disc and ring counts for much.
        assert!(nmf.misfit.unwrap() < 0.2, "{:?}", nmf.misfit);
        assert!(nmf.maps.iter().chain(&nmf.patterns).flatten().all(|v| *v >= 0.0));
        // In counts it fits within the noise.
        let (n, p) = (24 * 30, 256);
        let (mut err, mut size) = (0f64, 0f64);
        for i in 0..n {
            let a = h.pattern(i / 30, i % 30);
            for j in 0..p {
                let fit: f32 = (0..2).map(|c| nmf.maps[c][i] * nmf.patterns[c][j]).sum();
                err += ((a[j] - fit) as f64).powi(2);
                size += (a[j] as f64).powi(2);
            }
        }
        assert!((err / size).sqrt() < 0.05, "{}", (err / size).sqrt());
        // One component is the ring: its pattern is on the ring and its map rises down the scan.
        let ring_px = 16 * 8 + 14; // row 8, column 14: on the ring
        let disc_px = 16 * 8 + 8;
        let r = (0..2).max_by(|a, b| (nmf.patterns[*a][ring_px] - nmf.patterns[*a][disc_px]).total_cmp(&(nmf.patterns[*b][ring_px] - nmf.patterns[*b][disc_px]))).unwrap();
        let m = &nmf.maps[r];
        assert!(m[23 * 30 + 5] > 5.0 * m[30 + 5].max(1e-3), "{} {}", m[23 * 30 + 5], m[30 + 5]);
    }

    #[test]
    fn the_products_match_plain_sums() {
        // A 70 x 37 table of small counts, as 16-bit and as f32: both products, against loops.
        let (n, p, l) = (70, 37, 3);
        let v: Vec<f32> = (0..n * p).map(|i| ((i * 7919) % 23) as f32).collect();
        let x = Mat::<f32>::from_fn(p, l, |j, c| (j as f32 - c as f32 * 2.0) * 0.1);
        let y = Mat::<f32>::from_fn(n, l, |i, c| (i as f32 + c as f32) * 0.01);
        for data in [TableData::F32(v.clone()), TableData::U16(v.iter().map(|a| *a as u16).collect())] {
            let t = Table { data, card: None, card_cols: 0, card_sums: None, card_name: None, off_card: AtomicBool::new(false), starts: (0..p).map(|j| j * n).collect(), n, cols: (0..p as u32).collect(), det: [1, p], bin: 1 };
            let (ax, aty) = (t.mul(&x), t.mul_t(&y));
            for c in 0..l {
                for i in 0..n {
                    let want: f32 = (0..p).map(|j| v[j * n + i] * x[(j, c)]).sum();
                    assert!((ax[(i, c)] - want).abs() < 1e-3 * want.abs().max(1.0));
                }
                for j in 0..p {
                    let want: f32 = (0..n).map(|i| v[j * n + i] * y[(i, c)]).sum();
                    assert!((aty[(j, c)] - want).abs() < 1e-3 * want.abs().max(1.0));
                }
            }
        }
    }

    #[test]
    fn the_products_match_plain_sums_past_every_block_edge() {
        // More positions than a stretch, more columns than a block, and columns that skip some of
        // the data (as masked pixels do).
        let (n, p, l) = (ROWS + 37, GEMM_COLS + 9, 5);
        let stored = p * 7 / 6 + 7;
        let v: Vec<f32> = (0..n * stored).map(|i| ((i * 7919) % 23) as f32).collect();
        let keep: Vec<usize> = (0..stored).filter(|j| j % 7 != 3).take(p).collect();
        let x = Mat::<f32>::from_fn(p, l, |j, c| ((j * 31 + c * 17) % 13) as f32 * 0.1 - 0.6);
        let y = Mat::<f32>::from_fn(n, l, |i, c| ((i * 29 + c * 11) % 17) as f32 * 0.01 - 0.08);
        for data in [TableData::F32(v.clone()), TableData::U16(v.iter().map(|a| *a as u16).collect())] {
            let t = Table { data, card: None, card_cols: 0, card_sums: None, card_name: None, off_card: AtomicBool::new(false), starts: keep.iter().map(|j| j * n).collect(), n, cols: (0..p as u32).collect(), det: [1, p], bin: 1 };
            let (ax, aty) = (t.mul(&x), t.mul_t(&y));
            for c in 0..l {
                for i in 0..n {
                    let want: f64 = (0..p).map(|j| v[keep[j] * n + i] as f64 * x[(j, c)] as f64).sum();
                    assert!((ax[(i, c)] as f64 - want).abs() < 1e-3 * want.abs().max(1.0), "A x at ({i}, {c}): {} against {want}", ax[(i, c)]);
                }
                for j in 0..p {
                    let want: f64 = (0..n).map(|i| v[keep[j] * n + i] as f64 * y[(i, c)] as f64).sum();
                    assert!((aty[(j, c)] as f64 - want).abs() < 1e-3 * want.abs().max(1.0), "A^T y at ({j}, {c}): {} against {want}", aty[(j, c)]);
                }
            }
        }
    }

    #[test]
    fn the_matrix_bins_and_masks_its_pixels() {
        let h = Arc::new(two_parts());
        let mut mask = vec![false; 256];
        mask[0] = true;
        let t = table(&h, 2, Some(&mask), &Stop::never()).unwrap();
        // 8 x 8 binned pixels, the first left out.
        assert_eq!((t.det, t.cols.len(), t.cols[0]), ([8, 8], 63, 1));
        let p = h.pattern(3, 4);
        assert_eq!(t.at(3 * 30 + 4, 0), p[2] + p[3] + p[18] + p[19]);
        assert_eq!(extra_bin([515, 515]), 4);
        assert_eq!(extra_bin([128, 128]), 1);
    }

    #[test]
    fn counts_binned_on_the_way_to_the_card_are_those_binned_here() {
        // 8-bit counts binned 2 x 2: sent to the card (binned as they go, when there is one) and
        // made on the processor give the same sums, products and PCA.
        let f = two_parts();
        let bytes: Vec<u8> = match &f.data {
            HeldData::F32(d) => d.iter().map(|v| (v * 20.0).round().min(255.0) as u8).collect(),
            _ => unreachable!(),
        };
        let h = Arc::new(f.with(HeldData::U8(bytes)));
        let mut mask = vec![false; 256];
        mask[17] = true;
        let mut sent = table(&h, 2, Some(&mask), &Stop::never()).unwrap();
        sent.send_to_card(&Stop::never()).unwrap();
        let here = table(&h, 2, Some(&mask), &Stop::never()).unwrap();
        assert!(matches!(here.data, TableData::Binned(_)));
        // Every value against the held runs added up.
        for (j, c) in here.cols.iter().enumerate() {
            let mut run = vec![0f32; here.n];
            let (oy, ox) = (*c as usize / 8, *c as usize % 8);
            for y in 2 * oy..2 * oy + 2 {
                for x in 2 * ox..2 * ox + 2 {
                    h.add_run(y * 16 + x, &mut run);
                }
            }
            for (i, v) in run.iter().enumerate() {
                assert_eq!(here.at(i, j), *v);
            }
        }
        let p = here.p();
        assert_eq!(sent.col_sums(None), here.col_sums(None));
        let mean: Vec<f32> = here.col_sums(None).iter().map(|s| (s / here.n as f64) as f32).collect();
        for (a, b) in sent.col_sums(Some(&mean)).iter().zip(here.col_sums(Some(&mean))) {
            // Here each value less the mean is rounded to 32 bits first.
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{a} {b}");
        }
        let x = Mat::<f32>::from_fn(p, 3, |j, c| ((j * 31 + c * 17) % 13) as f32 * 0.1 - 0.6);
        let y = Mat::<f32>::from_fn(here.n, 3, |i, c| ((i * 29 + c * 11) % 17) as f32 * 0.01 - 0.08);
        let (ax, bx) = (sent.mul(&x), here.mul(&x));
        let (aty, bty) = (sent.mul_t(&y), here.mul_t(&y));
        assert!((0..here.n).all(|i| (0..3).all(|c| (ax[(i, c)] - bx[(i, c)]).abs() <= 1e-3 * bx[(i, c)].abs().max(1.0))));
        assert!((0..p).all(|j| (0..3).all(|c| (aty[(j, c)] - bty[(j, c)]).abs() <= 1e-3 * bty[(j, c)].abs().max(1.0))));
        let (a, b) = (pca(&sent, 3, &Stop::never()).unwrap(), pca(&here, 3, &Stop::never()).unwrap());
        for (u, v) in a.share.iter().zip(&b.share) {
            assert!((u - v).abs() < 1e-4, "{:?} {:?}", a.share, b.share);
        }
        // No room on the card or in main memory to send from: the columns are made again for
        // each product, and the sums come from the table.
        let _turn = BUDGETS_SET.lock().unwrap_or_else(|e| e.into_inner());
        *TEST_BUDGETS.lock().unwrap() = Some((0, 0));
        let mut again = table(&h, 2, Some(&mask), &Stop::never()).unwrap();
        again.send_to_card(&Stop::never()).unwrap();
        *TEST_BUDGETS.lock().unwrap() = None;
        assert_eq!(again.col_sums(None), here.col_sums(None));
        let c = pca(&again, 3, &Stop::never()).unwrap();
        for (u, v) in c.share.iter().zip(&b.share) {
            assert!((u - v).abs() < 1e-4, "{:?} {:?}", c.share, b.share);
        }
    }

    /// The table of held data, on the card if `card` (and there is one).
    fn prepared(h: &Arc<Held>, card: bool) -> Prepared {
        let mut t = table(h, 1, None, &Stop::never()).unwrap();
        if card {
            t.send_to_card(&Stop::never()).unwrap();
        }
        Prepared { t, scan: h.scan, secs: 0.0, card_secs: 0.0, from: (std::sync::Weak::new(), 1, None) }
    }

    #[test]
    fn poisson_scaling_matches_the_scaled_table_made_in_full() {
        // 50 positions x 30 pixels of counts of rank 11 at most (each a function of 7 i + 13 j
        // modulo 11), with a position and a pixel all 0.
        let (n, p) = (50, 30);
        let v: Vec<f32> = (0..n * p).map(|t| {
            let (j, i) = (t / n, t % n);
            if i == 7 || j == 4 { 0.0 } else { ((i * 7 + j * 13) % 11) as f32 }
        }).collect();
        let rows: Vec<f64> = (0..n).map(|i| (0..p).map(|j| v[j * n + i] as f64).sum()).collect();
        let cols: Vec<f64> = (0..p).map(|j| (0..n).map(|i| v[j * n + i] as f64).sum()).collect();
        let scaled = |i: usize, j: usize| if rows[i] > 0.0 && cols[j] > 0.0 { v[j * n + i] as f64 / (rows[i] * cols[j]).sqrt() } else { 0.0 };
        let norm2: f64 = (0..n).flat_map(|i| (0..p).map(move |j| (i, j))).map(|(i, j)| scaled(i, j).powi(2)).sum();
        let h = Arc::new(Held::from_f32([5, 10], [5, 6], v.clone()));
        for card in [false, true] {
            let prep = prepared(&h, card);
            let r = range(&prep.t, 12, true, 1, &Stop::never(), "test", (0.0, 1.0)).unwrap();
            let s = r.scale.as_ref().unwrap();
            for i in 0..n {
                let want = if rows[i] > 0.0 { 1.0 / rows[i].sqrt() } else { 0.0 };
                assert!((s.row[i] as f64 - want).abs() < 1e-5 * want.max(1e-3), "position {i}: {} against {want}", s.row[i]);
                assert!((s.row_back[i] as f64 - rows[i].sqrt()).abs() < 1e-4 * rows[i].sqrt().max(1.0));
            }
            for j in 0..p {
                let want = if cols[j] > 0.0 { 1.0 / cols[j].sqrt() } else { 0.0 };
                assert!((s.col[j] as f64 - want).abs() < 1e-5 * want.max(1e-3), "pixel {j}: {} against {want}", s.col[j]);
            }
            assert!((r.norm2 - norm2).abs() < 1e-4 * norm2, "|A'|^2 {} against {norm2}", r.norm2);
            // The scaled products, and Q B is the scaled table (its rank is under 12).
            let x = Mat::<f32>::from_fn(p, 3, |j, c| ((j * 5 + c * 3) % 7) as f32 - 3.0);
            let y = smul(&prep.t, Some(s), &x);
            for i in 0..n {
                for c in 0..3 {
                    let want: f64 = (0..p).map(|j| scaled(i, j) * x[(j, c)] as f64).sum();
                    assert!((y[(i, c)] as f64 - want).abs() < 1e-4, "A' x ({i}, {c}): {} against {want}", y[(i, c)]);
                }
            }
            let mut err = 0f64;
            for i in 0..n {
                for j in 0..p {
                    let qb: f64 = (0..12).map(|c| r.q[(i, c)] as f64 * r.bt[(j, c)] as f64).sum();
                    err += (qb - scaled(i, j)).powi(2);
                }
            }
            assert!(err.sqrt() < 1e-4 * norm2.sqrt(), "Q B against A': {} of {}", err.sqrt(), norm2.sqrt());
        }
    }

    #[test]
    fn nmf_finds_the_parts_of_data_made_of_them() {
        // Without noise the data is two patterns times two maps: NMF finds those maps, and fits
        // the data all but exactly, on the card and on the processor alike. (Each map 0 at one
        // edge of the scan, so that these are the only parts that fit: with the disc's map at
        // least 0.3, the disc's component could take a share of the ring's map and the ring's
        // pattern a share of the disc.)
        let h = Arc::new(two_parts_with(0.0, 0.0));
        let (n, scan_w) = (24 * 30, 30);
        let disc_map: Vec<f32> = (0..n).map(|i| (i % scan_w) as f32 / 29.0).collect();
        let ring_map: Vec<f32> = (0..n).map(|i| (i / scan_w) as f32 / 23.0).collect();
        let corr = |a: &[f32], b: &[f32]| {
            let (ma, mb) = (a.iter().sum::<f32>() / a.len() as f32, b.iter().sum::<f32>() / b.len() as f32);
            let ab: f32 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
            ab / (a.iter().map(|x| (x - ma).powi(2)).sum::<f32>() * b.iter().map(|y| (y - mb).powi(2)).sum::<f32>()).sqrt()
        };
        let mut got = Vec::new();
        for card in [false, true] {
            let r = run(&prepared(&h, card), Method::Nmf, 2, &Stop::never()).unwrap();
            assert!(r.misfit.unwrap() < 0.01, "{card}: misfit {:?}", r.misfit);
            assert!(r.maps.iter().chain(&r.patterns).flatten().all(|v| *v >= 0.0));
            let best = |want: &[f32]| r.maps.iter().map(|m| corr(m, want)).fold(f32::MIN, f32::max);
            assert!(best(&disc_map) > 0.999 && best(&ring_map) > 0.999, "{card}: {} {}", best(&disc_map), best(&ring_map));
            // Each pattern sums to 1; the maps carry the counts.
            assert!(r.patterns.iter().all(|p| (p.iter().sum::<f32>() - 1.0).abs() < 1e-4));
            got.push(r);
        }
        assert!((got[0].misfit.unwrap() - got[1].misfit.unwrap()).abs() < 1e-3);
        // Noisy, the card and the processor still agree.
        let h = Arc::new(two_parts());
        let (a, b) = (run(&prepared(&h, false), Method::Nmf, 3, &Stop::never()).unwrap(), run(&prepared(&h, true), Method::Nmf, 3, &Stop::never()).unwrap());
        assert!((a.misfit.unwrap() - b.misfit.unwrap()).abs() < 1e-3 * a.misfit.unwrap(), "{:?} {:?}", a.misfit, b.misfit);
        for pa in &a.patterns {
            assert!(b.patterns.iter().map(|pb| corr(pa, pb)).fold(f32::MIN, f32::max) > 0.99);
        }
    }

    #[test]
    fn pca_of_poisson_scaled_data_rebuilds_the_data() {
        // Not centred: the components with the rest of the data's variance in them rebuild it.
        let h = Arc::new(two_parts());
        let r = run_with(&prepared(&h, true), Method::Pca, 4, true, &Stop::never()).unwrap();
        assert!(r.mean.as_ref().unwrap().iter().all(|v| *v == 0.0));
        // Two parts: two components hold nearly all of the scaled data.
        assert!(r.weight[0] + r.weight[1] > 0.95 && r.weight.iter().sum::<f64>() <= 1.0 + 1e-6, "{:?}", r.weight);
        let rb = r.rebuilt(4);
        let (a, b) = (h.pattern(5, 7), rb.pattern(5, 7));
        let err: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.iter().sum::<f32>();
        assert!(err < 0.05, "{err}");
    }
}