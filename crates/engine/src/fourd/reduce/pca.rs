//! PCA by a randomised range and SVD.

use super::*;

/// Gaussian numbers from a fixed seed (Box-Muller on a 64-bit LCG), for the random start.
/// Made 4096 at a time on every core, each run from its own seed (a single run took 0.1 s for
/// a start 23 wide at full size).
pub(super) fn gaussian(seed: u64, len: usize) -> Vec<f32> {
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
pub(super) fn cols_of(m: &Mat<f32>) -> Vec<f32> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for c in 0..m.ncols() {
        out.extend(m.col(c).iter().copied());
    }
    out
}

/// A matrix from its values column after column.
pub(super) fn from_cols(v: &[f32], rows: usize, cols: usize) -> Mat<f32> {
    MatRef::from_column_major_slice(&v[..rows * cols], rows, cols).to_owned()
}

pub(super) fn thin_q(z: &Mat<f32>) -> Mat<f32> {
    fsb_pca::par::thin_q(z)
}

/// PCA of the table less its column means: `k` components (pixels), their scores (positions),
/// each component's share of the variance.
pub(super) fn pca(t: &Table, k: usize, stop: &Stop) -> Result<Pca, String> {
    let (n, p) = (t.n, t.cols.len());
    super::super::report(0.05, "PCA");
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
        super::super::report(0.2, "PCA");
        for pass in 0..2 {
            stop.check().map_err(|_| "stopped".to_string())?;
            let z = thin_q(&times_t(&q));
            super::super::report(0.2 + 0.15 * (2 * pass + 1) as f32, "PCA");
            q = thin_q(&times(&z));
            super::super::report(0.2 + 0.15 * (2 * pass + 2) as f32, "PCA");
        }
        stop.check().map_err(|_| "stopped".to_string())?;
        // B^T = A_c^T Q; its small Gram matrix gives the singular values and right vectors.
        let z = times_t(&q);
        // A pass over full-size frames ended part-way gives nothing to use.
        stop.check().map_err(|_| "stopped".to_string())?;
        super::super::report(0.9, "PCA");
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
        None => rayon::join(passes, || t.col_sums(Some(&mean)).iter().sum::<f64>()),
    };
    let (q, z) = done?;
    let Svd { sv, right: comps, left } = svd_of(&q, &z, k)?;
    let scores = Mat::<f32>::from_fn(n, sv.len(), |i, c| left[(i, c)] * sv[c] as f32);
    // The share of the total variance.
    let share = sv.iter().map(|s| s * s / total.max(1e-300)).collect();
    Ok(Pca { comps, scores, share, mean })
}

/// The SVD of Q B (Q positions x l with orthonormal columns, B^T = `bt` pixels x l), `k` of it
/// at most. From B's small Gram matrix.
pub(super) fn svd_of(q: &Mat<f32>, bt: &Mat<f32>, k: usize) -> Result<Svd, String> {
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

/// [`Range`] of the table, `l` wide, Poisson-scaled if `poisson`: 2 + 2 `power` passes over the
/// data, and one more for |A'|^2 (every value squared). Each position's total comes from the
/// first pass, a column of ones beside the random start. `what` and `at` are for the progress
/// shown.
pub(super) fn range(t: &Table, l: usize, poisson: bool, power: usize, stop: &Stop, what: &str, at: (f32, f32)) -> Result<Range, String> {
    let (n, p) = (t.n, t.p());
    let steps = (3 + 2 * power) as f32;
    let report = |s: usize| super::super::report(at.0 + (at.1 - at.0) * s as f32 / steps, what);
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
