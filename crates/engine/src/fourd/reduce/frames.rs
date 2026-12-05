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
