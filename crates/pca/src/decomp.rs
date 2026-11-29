//! The decomposition engine shared by patch-PCA and spectrum-image PCA.
//!
//! Data is a table of rows (patches or spectra) read through [`RowSource`] a block at a time,
//! so the table itself never has to be in memory. Two methods:
//!
//! - **Exact:** one pass builds the `cols x cols` scatter matrix, then a symmetric eigen-solve
//!   gives every component. Used when `cols` is small enough (a spectrum, a small patch).
//! - **Randomized:** block power iteration on the column side, one pass per step. Memory is a
//!   few `cols x (components + 12)` blocks, for very long rows. Its products are in 32-bit floats,
//!   summed over blocks in 64-bit (Nick, 28 Nov: speed over an exact match). Each product is split
//!   into runs of its result's columns, one core each, so no core waits for another and nothing is
//!   added up across cores.

use faer::linalg::matmul::{matmul, triangular};
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};
use rayon::prelude::*;

use crate::{Control, Error};

/// A table of rows delivered in blocks.
pub trait RowSource: Sync {
    fn n_rows(&self) -> usize;
    fn n_cols(&self) -> usize;
    /// Fill `out` with whole rows, starting at row `start`, in reading order.
    fn read(&self, start: usize, out: &mut [f32]) -> Result<(), String>;
    /// Fill `out` with the rows listed, in that order.
    fn read_rows(&self, rows: &[usize], out: &mut [f32]) -> Result<(), String> {
        let f = self.n_cols();
        for (i, &r) in rows.iter().enumerate() {
            self.read(r, &mut out[i * f..(i + 1) * f])?;
        }
        Ok(())
    }
}

/// A table already in memory, row after row.
pub struct SliceRows<'a> {
    pub data: &'a [f32],
    pub cols: usize,
}

impl RowSource for SliceRows<'_> {
    fn n_rows(&self) -> usize {
        self.data.len() / self.cols
    }
    fn n_cols(&self) -> usize {
        self.cols
    }
    fn read(&self, start: usize, out: &mut [f32]) -> Result<(), String> {
        let a = start * self.cols;
        out.copy_from_slice(&self.data[a..a + out.len()]);
        Ok(())
    }
}

/// How the table is scaled before the decomposition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scaling {
    None,
    /// Poisson scaling as in HyperSpy: each value is divided by the square roots of its row and
    /// column sums. Negative values are refused; empty rows and columns stay zero.
    Poisson,
    /// Poisson scaling as in the Python patch-PCA: negative values count as zero in the sums,
    /// and sums have a floor of 1e-6.
    PoissonClipped,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// Whichever needs the least arithmetic and fits the memory limit.
    Auto,
    Exact,
    Randomized,
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Components to keep.
    pub components: usize,
    /// Subtract the mean row after scaling.
    pub centre: bool,
    pub scaling: Scaling,
    pub method: Method,
    /// Limit on the working memory of the decomposition, in bytes.
    pub memory_limit: usize,
    /// Fit on every n-th row only (1 = all). Used for quick previews.
    pub fit_every: usize,
    /// Seed of the random start (randomized method), so results repeat.
    pub seed: u64,
    pub oversample: usize,
    pub power_iters: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            components: 80,
            centre: false,
            scaling: Scaling::None,
            method: Method::Auto,
            memory_limit: 4 << 30,
            fit_every: 1,
            seed: 0x5EED_0F_FACE,
            oversample: 12,
            power_iters: 2,
        }
    }
}

/// A fitted decomposition. Scores are computed separately by [`Decomposition::project`].
#[derive(Clone, Debug)]
pub struct Decomposition {
    pub n_rows: usize,
    pub n_cols: usize,
    /// Every singular value computed, largest first.
    pub singular_values: Vec<f64>,
    /// `n_components` components of `n_cols` values, one after another.
    pub components: Vec<f32>,
    pub n_components: usize,
    pub mean: Option<Vec<f32>>,
    /// Square root of each row's sum, when scaled.
    pub row_scale: Option<Vec<f64>>,
    /// Square root of each column's sum, when scaled.
    pub col_scale: Option<Vec<f64>>,
    /// Sum of squares of the scaled, centred table.
    pub total_energy: f64,
    /// True when every singular value was computed.
    pub exact: bool,
    /// Scores of every row on every component, worked out during the fit (randomized method,
    /// every row fitted): `project` then needs no pass over the data.
    pub fit_scores: Option<Vec<f32>>,
}

/// Coordinates of each row on the components: `n_rows x k`, row after row.
#[derive(Clone, Debug)]
pub struct Scores {
    pub k: usize,
    pub data: Vec<f32>,
}

fn check_finite(raw: &[f32]) -> Result<(), Error> {
    if raw.par_iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid("the data contains NaN or infinite values".into()));
    }
    Ok(())
}

/// Row and column factors worked out in the first pass.
struct Scan {
    row_inv: Option<Vec<f64>>,
    col_inv: Option<Vec<f64>>,
    row_scale: Option<Vec<f64>>,
    col_scale: Option<Vec<f64>>,
    mean: Option<Vec<f64>>,
}

/// Block size in rows: small enough for the memory limit and for a quick response to cancel.
fn block_rows(n_rows: usize, n_cols: usize, limit: usize) -> usize {
    let per_row = n_cols.max(1) * 12; // float32 as read plus float64 as scaled
    (limit / 4 / per_row).clamp(1, 4096).min(n_rows.max(1))
}

fn scan(src: &dyn RowSource, opts: &Options, block: usize, ctl: &Control) -> Result<Scan, Error> {
    let (n, f) = (src.n_rows(), src.n_cols());
    let poisson = opts.scaling != Scaling::None;
    if !poisson && !opts.centre {
        return Ok(Scan { row_inv: None, col_inv: None, row_scale: None, col_scale: None, mean: None });
    }
    let clipped = opts.scaling == Scaling::PoissonClipped;
    let mut row_scale = vec![1.0f64; if poisson { n } else { 0 }];
    let mut row_inv = vec![1.0f64; if poisson { n } else { 0 }];
    let mut col_sum = vec![0.0f64; f];
    let mut mean_sum = vec![0.0f64; f];
    let mut raw = vec![0.0f32; block * f];
    let mut start = 0;
    while start < n {
        ctl.check()?;
        let m = block.min(n - start);
        let buf = &mut raw[..m * f];
        src.read(start, buf).map_err(Error::Source)?;
        check_finite(buf)?;
        if poisson && !clipped && buf.par_iter().any(|&v| v < 0.0) {
            return Err(Error::Invalid("Poisson scaling needs counts, but the data has negative values".into()));
        }
        let per_row: Vec<(f64, f64)> = buf
            .par_chunks(f)
            .map(|r| {
                if !poisson {
                    return (1.0, 1.0);
                }
                let sum: f64 = if clipped { r.iter().map(|&v| v.max(0.0) as f64).sum() } else { r.iter().map(|&v| v as f64).sum() };
                let s = if clipped { sum.max(1e-6).sqrt() } else { sum.sqrt() };
                (s, if s > 0.0 { 1.0 / s } else { 0.0 })
            })
            .collect();
        if poisson {
            for (i, &(s, inv)) in per_row.iter().enumerate() {
                row_scale[start + i] = s;
                row_inv[start + i] = inv;
            }
        }
        // Column sums, a run of columns per core, so nothing is added up across cores (a sum per
        // piece of work, then added together, took 0.9 s on 32 threads for 34759 rows of 15625,
        // three times as long as on 4).
        const COLS: usize = 1024;
        col_sum.par_chunks_mut(COLS).zip(mean_sum.par_chunks_mut(COLS)).enumerate().for_each(|(c, (cs, ms))| {
            let j0 = c * COLS;
            for (r, &(_, inv)) in buf.chunks_exact(f).zip(&per_row) {
                let r = &r[j0..j0 + cs.len()];
                if clipped {
                    cs.iter_mut().zip(r).for_each(|(c, &v)| *c += v.max(0.0) as f64);
                } else {
                    cs.iter_mut().zip(r).for_each(|(c, &v)| *c += v as f64);
                }
                ms.iter_mut().zip(r).for_each(|(c, &v)| *c += v as f64 * inv);
            }
        });
        start += m;
        ctl.report("measuring", start as f64 / n as f64);
    }
    let (col_scale, col_inv) = if poisson {
        let s: Vec<f64> = col_sum.iter().map(|&c| if clipped { c.max(1e-6).sqrt() } else { c.sqrt() }).collect();
        let i: Vec<f64> = s.iter().map(|&v| if v > 0.0 { 1.0 / v } else { 0.0 }).collect();
        (Some(s), Some(i))
    } else {
        (None, None)
    };
    let mean = opts.centre.then(|| {
        let nf = n as f64;
        match &col_inv {
            Some(ci) => mean_sum.iter().zip(ci).map(|(m, c)| m * c / nf).collect(),
            None => mean_sum.iter().map(|m| m / nf).collect(),
        }
    });
    Ok(Scan {
        row_inv: poisson.then_some(row_inv),
        col_inv,
        row_scale: poisson.then_some(row_scale),
        col_scale,
        mean,
    })
}

/// The number type rows are prepared in: 64-bit for the exact method's scatter matrix, 32-bit for
/// the randomized method's products.
trait Num: faer::traits::RealField + Copy + Send + Sync + 'static {
    fn of(v: f64) -> Self;
    fn fin(self) -> bool;
}
impl Num for f64 {
    fn of(v: f64) -> Self {
        v
    }
    fn fin(self) -> bool {
        self.is_finite()
    }
}
impl Num for f32 {
    fn of(v: f64) -> Self {
        v as f32
    }
    fn fin(self) -> bool {
        self.is_finite()
    }
}

/// Scale and centre rows into `out` (one row per column of the faer matrix). False if any value
/// is NaN or infinite (checked on the output, which is non-finite wherever the input is).
fn prepare<T: Num>(raw: &[f32], rows: &[usize], f: usize, s: &Scan, out: &mut [T]) -> bool {
    out.par_chunks_mut(f).zip(raw.par_chunks(f)).zip(rows.par_iter()).all(|((o, r), &row)| {
        let ri = s.row_inv.as_ref().map_or(1.0, |v| v[row]);
        match (&s.col_inv, &s.mean) {
            (Some(ci), Some(m)) => o.iter_mut().zip(r).zip(ci).zip(m).for_each(|(((o, &v), &c), &m)| *o = T::of(v as f64 * ri * c - m)),
            (Some(ci), None) => o.iter_mut().zip(r).zip(ci).for_each(|((o, &v), &c)| *o = T::of(v as f64 * ri * c - 0.0)),
            (None, Some(m)) => o.iter_mut().zip(r).zip(m).for_each(|((o, &v), &m)| *o = T::of(v as f64 - m)),
            (None, None) => o.iter_mut().zip(r).for_each(|(o, &v)| *o = T::of(v as f64 - 0.0)),
        }
        o.iter().fold(true, |a, v| a & v.fin())
    })
}

/// Calls `f` with each block of prepared rows (as columns of an `n_cols x m` matrix).
fn for_blocks<T: Num>(
    src: &dyn RowSource,
    s: &Scan,
    block: usize,
    every: usize,
    stage: &'static str,
    ctl: &Control,
    mut f: impl FnMut(MatRef<'_, T>, &[usize]) -> Result<(), Error>,
) -> Result<(), Error> {
    let (n, cols) = (src.n_rows(), src.n_cols());
    let mut raw = vec![0.0f32; block * cols];
    let mut buf = vec![T::of(0.0); block * cols];
    let mut rows: Vec<usize> = Vec::with_capacity(block);
    let mut next = 0usize;
    while next < n {
        ctl.check()?;
        rows.clear();
        if every <= 1 {
            let m = block.min(n - next);
            src.read(next, &mut raw[..m * cols]).map_err(Error::Source)?;
            rows.extend(next..next + m);
            next += m;
        } else {
            while rows.len() < block && next < n {
                rows.push(next);
                next += every;
            }
            // Read together, so a source can read them on every core (Patch-PCA's preview read its
            // sampled patches one at a time).
            src.read_rows(&rows, &mut raw[..rows.len() * cols]).map_err(Error::Source)?;
        }
        let m = rows.len();
        if !prepare(&raw[..m * cols], &rows, cols, s, &mut buf[..m * cols]) {
            return Err(Error::Invalid("the data contains NaN or infinite values".into()));
        }
        f(MatRef::from_column_major_slice(&buf[..m * cols], cols, m), &rows)?;
        ctl.report(stage, next.min(n) as f64 / n as f64);
    }
    Ok(())
}

/// Columns of a product's result one core works out at a time.
const RUN: usize = 64;

/// The big products through Apple's Accelerate on a Mac: its matrix units did these shapes at
/// 2.1 to 2.2 TFLOPS against faer's 0.75 on an M4 Pro. Elsewhere faer.
fn use_accel() -> bool {
    cfg!(target_os = "macos")
}

/// C (m x n) = A (m x k) B (k x n), all by columns, on this thread.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, c: &mut [f32], ldc: usize) {
    if k == 0 || m == 0 || n == 0 {
        c.fill(0.0);
        return;
    }
    if use_accel() {
        sgemm(false, false, m, n, k, a.as_ptr(), lda, b.as_ptr(), ldb, c.as_mut_ptr(), ldc);
        return;
    }
    let a = faer::MatRef::from_column_major_slice_with_stride(a, m, k, lda);
    let b = faer::MatRef::from_column_major_slice_with_stride(b, k, n, ldb);
    matmul(MatMut::from_column_major_slice_with_stride_mut(c, m, n, ldc), Accum::Replace, a, b, 1.0, Par::Seq);
}

/// Apple's Accelerate, part of macOS: its matrix products use the processor's matrix units. Also
/// used by the 4D PCA and NMF (`engine/src/fourd/reduce.rs`).
#[cfg(target_os = "macos")]
pub mod accelerate {
    pub const COL_MAJOR: i32 = 102;
    pub const NO_TRANS: i32 = 111;
    pub const TRANS: i32 = 112;
    pub const LOWER: i32 = 122;
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn cblas_sgemm(o: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32);
        #[allow(clippy::too_many_arguments)]
        pub fn cblas_dsyrk(o: i32, uplo: i32, t: i32, n: i32, k: i32, alpha: f64, a: *const f64, lda: i32, beta: f64, c: *mut f64, ldc: i32);
    }
}

/// C (m x n, col-major, ldc) = op(A) op(B), f32; A, B col-major with given strides.
#[allow(clippy::too_many_arguments)]
fn sgemm(ta: bool, tb: bool, m: usize, n: usize, k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize) {
    #[cfg(target_os = "macos")]
    unsafe {
        use accelerate::*;
        cblas_sgemm(COL_MAJOR, if ta { TRANS } else { NO_TRANS }, if tb { TRANS } else { NO_TRANS }, m as i32, n as i32, k as i32, 1.0, a, lda as i32, b, ldb as i32, 0.0, c, ldc as i32);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (ta, tb, m, n, k, a, lda, b, ldb, c, ldc);
        unreachable!()
    }
}

/// A repeatable stream of standard normal numbers.
struct Normal {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Normal {
    fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Normal { s: [next(), next(), next(), next()], spare: None }
    }
    fn uniform(&mut self) -> f64 {
        let s = &mut self.s;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        (r >> 11) as f64 / (1u64 << 53) as f64
    }
    fn sample(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        loop {
            let (a, b) = (2.0 * self.uniform() - 1.0, 2.0 * self.uniform() - 1.0);
            let q = a * a + b * b;
            if q > 0.0 && q < 1.0 {
                let m = (-2.0 * q.ln() / q).sqrt();
                self.spare = Some(b * m);
                return a * m;
            }
        }
    }
}

fn orthonormal(z: &Mat<f64>) -> Mat<f64> {
    crate::par::tsqr(z)
}

fn fit_exact(src: &dyn RowSource, s: &Scan, opts: &Options, block: usize, keep: usize, ctl: &Control) -> Result<(Vec<f64>, Mat<f64>, f64), Error> {
    let f = src.n_cols();
    let mut c = Mat::<f64>::zeros(f, f);
    // Each block's product on the cores its size is worth (`par_for`): asking for every core
    // waits for the busiest each time.
    let par = crate::par::par_for(block * f * f / 2);
    for_blocks::<f64>(src, s, block, opts.fit_every, "building covariance", &ctl.part(0.0, 0.8), |b, _| {
        #[cfg(target_os = "macos")]
        if use_accel() {
            let ldc = c.col_stride() as usize;
            unsafe { accelerate::cblas_dsyrk(accelerate::COL_MAJOR, accelerate::LOWER, accelerate::NO_TRANS, f as i32, b.ncols() as i32, 1.0, b.as_ptr(), b.col_stride() as i32, 1.0, c.as_ptr_mut(), ldc as i32) };
            return Ok(());
        }
        triangular::matmul(
            c.as_mut(),
            triangular::BlockStructure::TriangularLower,
            Accum::Add,
            b,
            triangular::BlockStructure::Rectangular,
            b.transpose(),
            triangular::BlockStructure::Rectangular,
            1.0,
            par,
        );
        Ok(())
    })?;
    let total: f64 = (0..f).map(|i| c[(i, i)]).sum();
    ctl.check()?;
    ctl.report("solving", 0.8);
    let evd = c.self_adjoint_eigen(Side::Lower).map_err(|e| Error::Invalid(format!("eigen-solve failed: {e:?}")))?;
    let vals = evd.S().column_vector();
    let u = evd.U();
    let sv: Vec<f64> = (0..f).rev().map(|i| vals[i].max(0.0).sqrt()).collect();
    let mut v = Mat::<f64>::zeros(f, keep);
    for k in 0..keep {
        let col = u.col(f - 1 - k);
        for j in 0..f {
            v[(j, k)] = col[j];
        }
    }
    ctl.report("solving", 1.0);
    Ok((sv, v, total))
}

fn fit_randomized(src: &dyn RowSource, s: &Scan, opts: &Options, block: usize, keep: usize, ctl: &Control, fit_scores: &mut Option<Vec<f32>>) -> Result<(Vec<f64>, Mat<f64>, f64), Error> {
    let (n, f) = (src.n_rows(), src.n_cols());
    let fit_rows = n.div_ceil(opts.fit_every.max(1));
    let l = (keep + opts.oversample).min(fit_rows).min(f).max(1);
    let mut rng = Normal::new(opts.seed);
    let g = Mat::<f64>::from_fn(f, l, |_, _| rng.sample());
    let mut q = orthonormal(&g);
    let steps = opts.power_iters + 1;
    let mut total = 0.0f64;
    // Before (both products on the whole block, 64-bit, faer spreading each over every core), 34759
    // patches of 125 x 125 took 3.4 s on 4 threads and 8.1 s on 32.
    let qt = |q: &Mat<f64>| Mat::<f32>::from_fn(l, f, |i, j| q[(j, i)] as f32);
    // Q' B of every row in the last pass (l x n), kept when every row is read and it is small.
    let keep_t = opts.fit_every <= 1 && l * n * 4 <= opts.memory_limit / 8;
    let mut t_all: Vec<f32> = Vec::new();
    let mut apply = |q: &Mat<f64>, stage: &'static str, part: Control, want_total: bool| -> Result<Mat<f64>, Error> {
        let qt = qt(q);
        // Z transposed (l x f), summed over the blocks.
        let mut zt = vec![0.0f64; l * f];
        let mut zb = vec![0.0f32; l * f];
        let mut tt: Vec<f32> = Vec::new();
        let mut per_block = |b: MatRef<'_, f32>| -> Result<(), Error> {
            let m = b.ncols();
            tt.resize(l * m, 0.0);
            if use_accel() {
                let ldb = b.col_stride() as usize;
                sgemm(false, false, l, m, f, qt.as_ptr(), qt.col_stride() as usize, b.as_ptr(), ldb, tt.as_mut_ptr(), l);
                if want_total && keep_t {
                    t_all.extend_from_slice(&tt);
                }
                sgemm(false, true, l, f, m, tt.as_ptr(), l, b.as_ptr(), ldb, zb.as_mut_ptr(), l);
                zt.par_iter_mut().zip(zb.par_iter()).for_each(|(a, &v)| *a += v as f64);
                if want_total {
                    total += (0..m).into_par_iter().map(|c| b.col(c).iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).sum::<f64>();
                }
                return Ok(());
            }
            // T' = Q' B: a run of the block's rows (its columns here) per core.
            tt.par_chunks_mut(l * RUN).enumerate().for_each(|(c, o)| {
                let len = o.len() / l;
                matmul(MatMut::from_column_major_slice_mut(o, l, len), Accum::Replace, qt.as_ref(), b.subcols(c * RUN, len), 1.0, Par::Seq);
            });
            if want_total && keep_t {
                t_all.extend_from_slice(&tt);
            }
            let t = MatRef::from_column_major_slice(&tt, l, m);
            // Z' += T' B': a run of the row's values per core.
            zb.par_chunks_mut(l * RUN).enumerate().for_each(|(c, o)| {
                let len = o.len() / l;
                matmul(MatMut::from_column_major_slice_mut(o, l, len), Accum::Replace, t, b.subrows(c * RUN, len).transpose(), 1.0, Par::Seq);
            });
            zt.par_iter_mut().zip(zb.par_iter()).for_each(|(a, &v)| *a += v as f64);
            if want_total {
                total += (0..m).into_par_iter().map(|c| b.col(c).iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).sum::<f64>();
            }
            Ok(())
        };
        for_blocks::<f32>(src, s, block, opts.fit_every, stage, &part, |b, _| per_block(b))?;
        Ok(Mat::<f64>::from_fn(f, l, |i, j| zt[i * l + j]))
    };
    for i in 0..steps {
        let part = ctl.part(i as f64 / (steps + 1) as f64, (i + 1) as f64 / (steps + 1) as f64);
        let z = apply(&q, "refining components", part, false)?;
        q = orthonormal(&z);
    }
    let z = apply(&q, "refining components", ctl.part(steps as f64 / (steps + 1) as f64, 1.0), true)?;
    let m = q.transpose() * &z;
    let m = Mat::<f64>::from_fn(l, l, |i, j| 0.5 * (m[(i, j)] + m[(j, i)]));
    let evd = m.self_adjoint_eigen(Side::Lower).map_err(|e| Error::Invalid(format!("eigen-solve failed: {e:?}")))?;
    let vals = evd.S().column_vector();
    let sv: Vec<f64> = (0..l).rev().map(|i| vals[i].max(0.0).sqrt()).collect();
    let w = evd.U();
    let mut wk = Mat::<f64>::zeros(l, keep.min(l));
    for k in 0..keep.min(l) {
        for i in 0..l {
            wk[(i, k)] = w[(i, l - 1 - k)];
        }
    }
    let v = &q * &wk;
    if keep_t && t_all.len() == l * n {
        // Scores (keep x n by columns) = Wk' (keep x l) T' (l x n).
        let kk = wk.ncols();
        let wkt: Vec<f32> = (0..l).flat_map(|i| (0..kk).map(move |c| (i, c))).map(|(i, c)| wk[(i, c)] as f32).collect(); // kk x l by columns
        let mut sc = vec![0f32; kk * n];
        sc.par_chunks_mut(kk * 1024).zip(t_all.par_chunks(l * 1024)).for_each(|(o, t)| {
            let cols = t.len() / l;
            gemm_f32(kk, cols, l, &wkt, kk, t, l, o, kk);
        });
        *fit_scores = Some(sc);
    }
    Ok((sv, v, total))
}

/// The first pass's measurements (row and column sums, mean), to reuse for another fit on the
/// same rows with the same scaling.
pub struct ScanCache(Scan, Scaling, bool);

/// Fit the decomposition. Reads the source once or a few times, never holding it all.
pub fn decompose(src: &dyn RowSource, opts: &Options, ctl: &Control) -> Result<Decomposition, Error> {
    decompose_reusing(src, opts, ctl, &mut None)
}

/// As [`decompose`], with the first pass's measurements taken from `cache` when it holds them for
/// the same scaling (the rows must be the same), and left there for the next fit.
pub fn decompose_reusing(src: &dyn RowSource, opts: &Options, ctl: &Control, cache: &mut Option<ScanCache>) -> Result<Decomposition, Error> {
    let (n, f) = (src.n_rows(), src.n_cols());
    if n == 0 || f == 0 {
        return Err(Error::Invalid("no data to decompose".into()));
    }
    let every = opts.fit_every.max(1);
    let fit_rows = n.div_ceil(every);
    let keep = opts.components.clamp(1, fit_rows.min(f));
    let block = block_rows(n, f, opts.memory_limit);
    // The scatter matrix and its eigenvectors take about three f x f matrices.
    let exact_bytes = 24usize.saturating_mul(f).saturating_mul(f);
    let exact_fits = exact_bytes <= opts.memory_limit / 2;
    let use_exact = match opts.method {
        Method::Exact => {
            if !exact_fits {
                return Err(Error::Invalid(format!(
                    "the exact method needs about {} MB for rows of {f} values, over the memory limit",
                    exact_bytes >> 20
                )));
            }
            true
        }
        Method::Randomized => false,
        Method::Auto => {
            let (nf, ff, l) = (fit_rows as f64, f as f64, (keep + opts.oversample) as f64);
            let exact_cost = nf * ff * ff + 10.0 * ff * ff * ff;
            let rand_cost = 2.0 * (opts.power_iters + 2) as f64 * nf * ff * l;
            exact_fits && exact_cost <= rand_cost
        }
    };
    let s = match cache.take().filter(|c| c.1 == opts.scaling && c.2 == opts.centre) {
        Some(c) => c.0,
        None => scan(src, opts, block, &ctl.part(0.0, 0.15))?,
    };
    let fit = ctl.part(0.15, 1.0);
    let mut fit_scores = None;
    let (singular_values, v, total_energy) = if use_exact { fit_exact(src, &s, opts, block, keep, &fit)? } else { fit_randomized(src, &s, opts, block, keep, &fit, &mut fit_scores)? };
    let n_components = v.ncols();
    let s_keep = Scan { row_inv: s.row_inv.clone(), col_inv: s.col_inv.clone(), row_scale: s.row_scale.clone(), col_scale: s.col_scale.clone(), mean: s.mean.clone() };
    *cache = Some(ScanCache(s_keep, opts.scaling, opts.centre));
    let mut components = vec![0.0f32; n_components * f];
    components.par_chunks_mut(f).enumerate().for_each(|(k, c)| {
        let col = v.col(k);
        for (j, o) in c.iter_mut().enumerate() {
            *o = col[j] as f32;
        }
    });
    Ok(Decomposition {
        n_rows: n,
        n_cols: f,
        singular_values,
        components,
        n_components,
        mean: s.mean.as_ref().map(|m| m.iter().map(|&v| v as f32).collect()),
        row_scale: s.row_scale.clone(),
        col_scale: s.col_scale.clone(),
        total_energy,
        exact: use_exact,
        fit_scores,
    })
}

impl Decomposition {
    /// One component, `n_cols` values.
    pub fn component(&self, k: usize) -> &[f32] {
        &self.components[k * self.n_cols..(k + 1) * self.n_cols]
    }

    /// Share of the total variance held by each computed component.
    pub fn explained_ratio(&self) -> Vec<f64> {
        let total = if self.total_energy > 0.0 { self.total_energy } else { 1.0 };
        self.singular_values.iter().map(|s| s * s / total).collect()
    }

    /// Scores of every row on the first `k` components.
    ///
    /// Signs are fixed as HyperSpy fixes them: the largest score of each component is positive.
    pub fn project(&mut self, src: &dyn RowSource, k: usize, memory_limit: usize, ctl: &Control) -> Result<Scores, Error> {
        let (n, f) = (self.n_rows, self.n_cols);
        if src.n_rows() != n || src.n_cols() != f {
            return Err(Error::Invalid("the data does not match this decomposition".into()));
        }
        let k = k.min(self.n_components);
        let bytes = n.saturating_mul(k).saturating_mul(4);
        if bytes > memory_limit {
            return Err(Error::Invalid(format!("{k} score maps of {n} points need {} MB, over the memory limit", bytes >> 20)));
        }
        let s = Scan {
            row_inv: self.row_scale.as_ref().map(|v| v.iter().map(|&x| if x > 0.0 { 1.0 / x } else { 0.0 }).collect()),
            col_inv: self.col_scale.as_ref().map(|v| v.iter().map(|&x| if x > 0.0 { 1.0 / x } else { 0.0 }).collect()),
            row_scale: None,
            col_scale: None,
            mean: self.mean.as_ref().map(|m| m.iter().map(|&x| x as f64).collect()),
        };
        let mut out = vec![0.0f32; n * k];
        let pre = self.fit_scores.take();
        if let Some(sc) = pre.as_ref().filter(|_| k == self.n_components) {
            out.copy_from_slice(sc);
        } else {
        // V' (k x f), in 32-bit like the fit.
        let vt = Mat::<f32>::from_fn(k, f, |c, j| self.components[c * f + j]);
        let block = block_rows(n, f, memory_limit);
        for_blocks::<f32>(src, &s, block, 1, "computing maps", ctl, |b, rows| {
            // Every row is read (every = 1), so a block's rows follow one another, and their maps
            // (row after row of k) are the columns of V' B: a run of them per core.
            let dst = &mut out[rows[0] * k..(rows[0] + rows.len()) * k];
            if use_accel() {
                sgemm(false, false, k, rows.len(), f, vt.as_ptr(), vt.col_stride() as usize, b.as_ptr(), b.col_stride() as usize, dst.as_mut_ptr(), k);
                return Ok(());
            }
            dst.par_chunks_mut(RUN * k).enumerate().for_each(|(c, o)| {
                let len = o.len() / k;
                matmul(MatMut::from_column_major_slice_mut(o, k, len), Accum::Replace, vt.as_ref(), b.subcols(c * RUN, len), 1.0, Par::Seq);
            });
            Ok(())
        })?;
        }
        // Fix the signs.
        for c in 0..k {
            let (mut best, mut sign) = (0.0f32, 1.0f32);
            for r in 0..n {
                let x = out[r * k + c];
                if x.abs() > best {
                    best = x.abs();
                    sign = if x < 0.0 { -1.0 } else { 1.0 };
                }
            }
            if sign < 0.0 {
                for r in 0..n {
                    out[r * k + c] = -out[r * k + c];
                }
                for x in &mut self.components[c * f..(c + 1) * f] {
                    *x = -*x;
                }
            }
        }
        Ok(Scores { k, data: out })
    }

    /// Add the mean to a row already rebuilt from components and undo the scaling.
    pub fn finish_row(&self, row: usize, out: &mut [f32]) {
        if let Some(m) = &self.mean {
            out.iter_mut().zip(m).for_each(|(o, &m)| *o += m);
        }
        if let (Some(rs), Some(cs)) = (&self.row_scale, &self.col_scale) {
            let r = rs[row];
            out.iter_mut().zip(cs).for_each(|(o, &c)| *o = (*o as f64 * r * c) as f32);
        }
    }

    /// Rebuild one row from chosen components (0-based), undoing centring and scaling.
    pub fn reconstruct_row(&self, scores: &Scores, row: usize, comps: &[usize], out: &mut [f32]) {
        let f = self.n_cols;
        match &self.mean {
            Some(m) => out.copy_from_slice(m),
            None => out.fill(0.0),
        }
        let sc = &scores.data[row * scores.k..(row + 1) * scores.k];
        for &c in comps {
            if c < scores.k {
                let a = sc[c];
                let v = &self.components[c * f..(c + 1) * f];
                out.iter_mut().zip(v).for_each(|(o, &x)| *o += a * x);
            }
        }
        if let (Some(rs), Some(cs)) = (&self.row_scale, &self.col_scale) {
            let r = rs[row];
            out.iter_mut().zip(cs).for_each(|(o, &c)| *o = (*o as f64 * r * c) as f32);
        }
    }
}

/// Number of components above the noise, from the singular values.
///
/// After Poisson scaling the noise has about the same variance everywhere, so its singular
/// values end at a known edge (Marchenko-Pastur): `sigma * (sqrt(rows) + sqrt(cols))`. The noise
/// level `sigma` is measured from what the kept components leave over, and the count is updated
/// until it stops changing. `margin` is the headroom above the edge (0.05 = 5%).
pub fn noise_edge_count(singular: &[f64], total_energy: f64, n_rows: usize, n_cols: usize, margin: f64) -> (usize, f64) {
    let max_k = singular.len().min(n_rows.saturating_sub(2)).min(n_cols.saturating_sub(2));
    if max_k == 0 {
        return (singular.len().min(1), 0.0);
    }
    let mut prefix = Vec::with_capacity(max_k + 1);
    let mut acc = 0.0;
    prefix.push(0.0);
    for s in &singular[..max_k] {
        acc += s * s;
        prefix.push(acc);
    }
    let mut r = 0usize;
    let mut edge = 0.0;
    for _ in 0..64 {
        let (nn, ff) = ((n_rows - r) as f64, (n_cols - r) as f64);
        let rest = (total_energy - prefix[r]).max(0.0);
        let sigma = (rest / (nn * ff)).sqrt();
        edge = sigma * (nn.sqrt() + ff.sqrt()) * (1.0 + margin);
        let count = singular[..max_k].iter().take_while(|&&s| s > edge).count();
        if count == r {
            break;
        }
        r = count;
    }
    (r, edge)
}

/// HyperSpy's `estimate_elbow_position`, plus one: the number of components before the elbow
/// of the log scree curve, looking at the first `max_points` values.
pub fn elbow_count(ratio: &[f64], max_points: usize) -> usize {
    if ratio.len() < 2 {
        return ratio.len();
    }
    let m = max_points.min(ratio.len() - 1);
    let y: Vec<f64> = ratio.iter().map(|&v| v.max(1e-30).ln()).collect();
    let (x2, y1, y2) = (m as f64, y[0], y[m]);
    let denom = (x2 * x2 + (y2 - y1) * (y2 - y1)).sqrt();
    let (mut best, mut at) = (f64::MIN, 0usize);
    for (i, &yi) in y[..m].iter().enumerate() {
        let numer = (x2 * (y1 - yi) - (0.0 - i as f64) * (y2 - y1)).abs();
        let d = numer / denom;
        let d = if d.is_finite() { d } else { 0.0 };
        if d > best {
            best = d;
            at = i;
        }
    }
    at + 1
}
