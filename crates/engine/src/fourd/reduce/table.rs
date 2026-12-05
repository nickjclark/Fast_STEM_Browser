//! The matrix of the patterns (positions x pixels), binned, and its products on the processor
//! and the graphics card.

use super::*;

impl Binned {
    /// Binned pixel `p`'s counts over the scan, into `out`.
    pub(super) fn column(&self, p: u32, out: &mut [u16]) {
        let HeldData::U8(d) = &self.held.data else { unreachable!("binned on the way are 8-bit counts") };
        bin_u8(d, out.len(), self.held.det[1], self.dw, self.extra, p, out);
    }

    /// The table on the processor, made now if it isn't yet.
    pub(super) fn made(&self, cols: &[u32], n: usize) -> &[u16] {
        self.made.get_or_init(|| self.make(cols, n, &Stop::never()).unwrap_or_default())
    }

    pub(super) fn make(&self, cols: &[u32], n: usize, stop: &Stop) -> Result<Vec<u16>, String> {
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
pub(super) fn bin_u8(d: &[u8], n: usize, det_w: usize, dw: usize, extra: usize, p: u32, out: &mut [u16]) {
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

/// Each block of the products is turned into floats and handed to a matrix product (faer's, which
/// has fast code for each processor, or Accelerate on a Mac). On a Ryzen 9 9950X this beat the
/// AVX2 loops it replaced: the 094941 scan at full size, PCA 6.7 to 4.7 s, NMF 9.1 to 6.7 s (all
/// threads), PCA 19.7 to 14.1 s on 4; on an M4 Pro twice the plain loops' speed.
///
/// `Table::mul`'s block as matrix products: `GEMM_COLS` columns of A at a time turned into
/// floats, times their rows of x.
pub(super) fn mul_block_gemm<T: Cell>(d: &[T], starts: &[usize], xr: &[f32], l: usize, i0: usize, i1: usize) -> Vec<f32> {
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
pub(super) fn mul_t_block_gemm<T: Cell>(d: &[T], starts: &[usize], yc: &[f32], n: usize, l: usize, j0: usize, j1: usize, squares: bool) -> Vec<f64> {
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

/// A product on the graphics card, `most` columns at a time (the most its shaders take): from 23
/// components PCA needed more, and every product ran on the processor though the result named
/// the card. `part(c0, c1)` gives columns c0..c1, each `len` values; `None` if one failed.
pub(super) fn on_card(l: usize, len: usize, part: impl Fn(usize, usize) -> Result<Vec<f32>, String>) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity(l * len);
    for c0 in (0..l).step_by(fsb_gpu::MOST_L) {
        let c1 = (c0 + fsb_gpu::MOST_L).min(l);
        out.extend_from_slice(part(c0, c1).ok()?.get(..(c1 - c0) * len)?);
    }
    Some(out)
}

impl Table {
    pub(super) fn p(&self) -> usize {
        self.cols.len()
    }

    /// A times `x` (pixels x l): positions x l. Blocks of positions each go to one core, which
    /// adds every column's stretch into its own small block of the result.
    pub(super) fn mul(&self, x: &Mat<f32>) -> Mat<f32> {
        self.mul_(x)
    }

    pub(super) fn mul_(&self, x: &Mat<f32>) -> Mat<f32> {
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

    pub(super) fn mul_as<T: Cell>(&self, d: &[T], x: &Mat<f32>) -> Mat<f32> {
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
    pub(super) fn mul_t(&self, y: &Mat<f32>) -> Mat<f32> {
        self.mul_t_(y)
    }

    pub(super) fn mul_t_(&self, y: &Mat<f32>) -> Mat<f32> {
        self.mul_t_of(y, false)
    }

    /// (A o A)^T y: as [`Table::mul_t`], every value squared.
    pub(super) fn mul_t_squares(&self, y: &Mat<f32>) -> Mat<f32> {
        self.mul_t_of(y, true)
    }

    pub(super) fn mul_t_of(&self, y: &Mat<f32>, squares: bool) -> Mat<f32> {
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
    pub(super) fn mul_frames(&self, x: &Mat<f32>, mean: Option<&[f32]>) -> (Mat<f32>, f64) {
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
    pub(super) fn mul_t_frames(&self, y: &Mat<f32>, squares: bool) -> Mat<f32> {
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
    pub(super) fn for_run(&self, stop: &Stop) -> Option<Table> {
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
    pub(super) fn frames_to_card(&mut self, gpu: &Arc<fsb_gpu::Gpu>) {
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
        let done = |fr: f64| super::super::report(fr as f32, "Putting the full-size data on the graphics card");
        if let Ok(m) = fsb_gpu::Matrix::from_rows(gpu, n, p, elem, card_budget(), host, &rows, &done) {
            self.card_cols = m.cols();
            self.card_sums = Some(Arc::new(sums.into_inner().unwrap()));
            self.card = Some(Arc::new(m));
            self.card_name = Some(gpu.name.clone());
        }
    }

    /// The matrix put on the graphics card, if there is one. Binned on the way, it is made on
    /// the processor too if the card hasn't taken all of it (or there is none).
    pub(super) fn send_to_card(&mut self, stop: &Stop) -> Result<(), String> {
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

    pub(super) fn put_on_card(&mut self) {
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
        let done = |f: f64| super::super::report(f as f32, "Putting the data on the graphics card");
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
    pub(super) fn fill(&self, j: usize, out: &mut [u8]) {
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

    pub(super) fn mul_t_as<T: Cell>(&self, d: &[T], y: &Mat<f32>, squares: bool) -> Mat<f32> {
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
    pub(super) fn col_sums(&self, mean: Option<&[f32]>) -> Vec<f64> {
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
    pub(super) fn at(&self, i: usize, j: usize) -> f32 {
        if let TableData::Full(h, _) = &self.data {
            return h.pattern(i / h.scan[1], i % h.scan[1])[self.cols[j] as usize];
        }
        on_data!(self, d => d[self.starts[j] + i].f())
    }

    /// The full-size frames the table reads, when it is made of them, and what stops a pass.
    pub(super) fn frames(&self) -> Option<(&full::Full, &Stop)> {
        match &self.data {
            TableData::Full(h, stop) => match &h.data {
                HeldData::Full(f) => Some((f, stop)),
                _ => None,
            },
            _ => None,
        }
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
pub(super) fn extra_bin(det: [usize; 2]) -> usize {
    let mut b = 1;
    while (det[0] / b) * (det[1] / b) > MOST_PIXELS {
        b *= 2;
    }
    b
}

/// The held data as a table, binned `extra` x `extra` further, leaving out pixels `mask` (on the
/// held patterns) marks. Not binned further, the table is the held data itself.
pub(super) fn table(held: &Arc<Held>, extra: usize, mask: Option<&[bool]>, stop: &Stop) -> Result<Table, String> {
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

impl Scale {
    pub(super) fn new(rows: &[f64], cols: &[f64]) -> Scale {
        let inv = |v: &[f64]| v.iter().map(|t| if *t > 0.0 { (1.0 / t.sqrt()) as f32 } else { 0.0 }).collect();
        let back = |v: &[f64]| v.iter().map(|t| t.max(0.0).sqrt() as f32).collect();
        Scale { row: inv(rows), col: inv(cols), row_back: back(rows), col_back: back(cols) }
    }
}

/// Each row of `m` times its factor in `f`.
pub(super) fn scale_rows(m: &mut Mat<f32>, f: &[f32]) {
    for c in 0..m.ncols() {
        for (v, s) in m.col_mut(c).iter_mut().zip(f) {
            *v *= s;
        }
    }
}

/// A' x, A' being the table scaled by `s` (or the table itself).
pub(super) fn smul(t: &Table, s: Option<&Scale>, x: &Mat<f32>) -> Mat<f32> {
    let Some(s) = s else { return t.mul(x) };
    let mut xs = x.clone();
    scale_rows(&mut xs, &s.col);
    let mut y = t.mul(&xs);
    scale_rows(&mut y, &s.row);
    y
}

/// A'^T y, as [`smul`].
pub(super) fn smul_t(t: &Table, s: Option<&Scale>, y: &Mat<f32>) -> Mat<f32> {
    let Some(s) = s else { return t.mul_t(y) };
    let mut ys = y.clone();
    scale_rows(&mut ys, &s.row);
    let mut z = t.mul_t(&ys);
    scale_rows(&mut z, &s.col);
    z
}

/// Each pixel's total over the scan: from the held data's mean pattern, the sums kept as binned
/// counts went to the card, the card, or the processor, whichever comes first.
pub(super) fn col_totals(t: &Table) -> Vec<f64> {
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
