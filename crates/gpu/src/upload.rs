//! Sending a matrix to the card: in pieces that fit its memory, through staging buffers, laid
//! out by columns for the products.

use super::*;

/// Columns `col0` to `col0 + ncols`, each `wpc` words, written by `fill` straight into `to`
/// (memory the card copies from), on every core. Each column is made in a buffer of its own and
/// copied in whole: that memory is for writing only.
pub(super) fn fill_into(to: wgpu::WriteOnly<'_, [u8]>, fill: Fill, col0: usize, ncols: usize, wpc: usize) {
    /// One core's share of `to`. A write-only view of bytes is as safe to send to another thread
    /// as `&mut [u8]`; wgpu doesn't say so only because the view's type is unsized.
    struct Share<'a>(wgpu::WriteOnly<'a, [u8]>);
    // SAFETY: as for `&mut [u8]`, which is `Send`: the view is the only way to its bytes.
    unsafe impl Send for Share<'_> {}
    let col_bytes = wpc * 4;
    let chunk = ncols.div_ceil(rayon::current_num_threads()).max(1);
    let mut shares = Vec::new();
    let mut rest = to;
    for c0 in (0..ncols).step_by(chunk) {
        let k = chunk.min(ncols - c0);
        let (a, b) = rest.split_at(k * col_bytes);
        shares.push((c0, k, Share(a)));
        rest = b;
    }
    std::thread::scope(|s| {
        for (c0, k, share) in shares {
            s.spawn(move || {
                let mut share = share;
                let mut col = vec![0u8; col_bytes];
                for c in 0..k {
                    col.fill(0);
                    fill(col0 + c0 + c, &mut col);
                    share.0.slice(c * col_bytes..(c + 1) * col_bytes).copy_from_slice(&col);
                }
            });
        }
    });
}

/// `src` copied into `to` (memory the card copies from), a stretch on each core.
pub(super) fn write_on_every_core(to: wgpu::WriteOnly<'_, [u8]>, src: &[u8]) {
    struct Share<'a>(wgpu::WriteOnly<'a, [u8]>);
    // SAFETY: as for `&mut [u8]`, which is `Send`: the view is the only way to its bytes.
    unsafe impl Send for Share<'_> {}
    let chunk = src.len().div_ceil(rayon::current_num_threads()).max(1);
    let mut rest = to;
    std::thread::scope(|s| {
        for c in src.chunks(chunk) {
            let (a, b) = rest.split_at(c.len());
            rest = b;
            let a = Share(a);
            s.spawn(move || {
                let mut a = a;
                a.0.copy_from_slice(c);
            });
        }
    });
}

/// The card's pieces for `spans` (first column, columns), made empty first while it has room
/// (and the budgets last), so finding how much fits costs nothing: the buffers, the bytes on the
/// card, and the main memory they take (only on a card that shares it).
pub(super) fn card_pieces(gpu: &Gpu, spans: &[(usize, usize)], size_of: &dyn Fn(usize) -> u64, budget: u64, host: u64) -> (Vec<wgpu::Buffer>, u64, u64) {
    let shared = gpu.shared_memory;
    let mut on_card: Vec<wgpu::Buffer> = Vec::new();
    let (mut used, mut host_used) = (0u64, 0u64);
    for &(_, ncols) in spans {
        let size = size_of(ncols);
        if used + size > budget || shared && host_used + size > host {
            break;
        }
        let Some(b) = gpu.try_storage("matrix piece", size) else {
            // The card is full: pieces come off again until a quarter of it is free (at least
            // one piece). Filled to the brim, Windows moves some of it out to main memory, and
            // the products slow fourfold.
            let keep = used / 4 * 3;
            while used > keep {
                let Some(b) = on_card.pop() else { break };
                used -= b.size();
                if shared {
                    host_used -= b.size();
                }
            }
            break;
        };
        used += size;
        if shared {
            host_used += size;
        }
        on_card.push(b);
    }
    (on_card, used, host_used)
}

/// A sending buffer mapped for writing again, once the card has done submission `i` (its copy
/// from it).
pub(super) fn map_for_writing(gpu: &Gpu, st: &wgpu::Buffer, i: wgpu::SubmissionIndex) -> Result<(), String> {
    gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).map_err(|e| format!("graphics card: {e}"))?;
    let (tx, rx) = std::sync::mpsc::channel();
    st.map_async(wgpu::MapMode::Write, .., move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("graphics card: {e}"))?;
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("graphics card: {e}"))
}

/// One block of `nr` rows (`buf`, row after row of `c` values of `es` bytes) into a piece's tile:
/// columns `c0..c0 + ncols`, each `stride` bytes, its rows one after another (the rest 0).
#[allow(clippy::too_many_arguments)]
pub(super) fn transpose(buf: &[u8], nr: usize, c: usize, c0: usize, ncols: usize, es: usize, stride: usize, tile: &mut [u8]) {
    if nr * es < stride {
        tile.fill(0);
    }
    fn go<const ES: usize>(buf: &[u8], nr: usize, c: usize, c0: usize, ncols: usize, stride: usize, tile: &mut [u8]) {
        // 64 columns at a time: every row's stretch of them read (one line each), and the 64
        // columns written (128 bytes each) stay in the core's first cache.
        const CB: usize = 64;
        assert!(buf.len() >= nr * c * ES && c0 + ncols <= c && tile.len() >= ncols * stride && nr * ES <= stride);
        for j0 in (0..ncols).step_by(CB) {
            let j1 = (j0 + CB).min(ncols);
            for r in 0..nr {
                let src = (r * c + c0) * ES;
                for j in j0..j1 {
                    // SAFETY: inside both, by the assert above.
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr().add(src + j * ES), tile.as_mut_ptr().add(j * stride + r * ES), ES);
                    }
                }
            }
        }
    }
    match es {
        1 => go::<1>(buf, nr, c, c0, ncols, stride, tile),
        2 => go::<2>(buf, nr, c, c0, ncols, stride, tile),
        _ => go::<4>(buf, nr, c, c0, ncols, stride, tile),
    }
}

/// How A^T y splits a column's `words` (those holding rows) for `ncols` columns: the number of
/// stretches, enough for `BUSY` workgroups but none under 128 words, and the words in each (whole
/// tiles of the shader's 16).
pub(super) fn stretches(ncols: usize, words: usize) -> (usize, usize) {
    let wgs = ncols.div_ceil(64).max(1);
    let count = BUSY.div_ceil(wgs).clamp(1, words.div_ceil(128).max(1));
    let each = words.div_ceil(count).next_multiple_of(16).max(16);
    (words.div_ceil(each).max(1), each)
}

impl Matrix {
    /// A matrix of `n` rows and `p` columns of `elem` values; `fill(j, bytes)` writes column j's
    /// values (little-endian) into `bytes`, which is already zero. As many pieces as fit in
    /// `budget` bytes go on the card, and as many of the rest as fit in `host` bytes are kept in
    /// main memory; the products need `fill` again for any left over. `done` hears the fraction
    /// written so far.
    #[allow(clippy::too_many_arguments)]
    pub fn new(gpu: &Arc<Gpu>, n: usize, p: usize, elem: Elem, budget: u64, host: u64, fill: Fill, done: &dyn Fn(f64)) -> Result<Matrix, String> {
        gpu.check()?;
        let wpc = n.div_ceil(elem.per_word());
        let col_bytes = (wpc * 4) as u64;
        let per_piece = ((PIECE_BYTES / col_bytes.max(1)) as usize).max(1).min(p.max(1));
        let whole = col_bytes * p as u64;
        // The working buffers first.
        let groups = per_piece.div_ceil(GROUP_COLS as usize);
        let want = |label: &str, size: u64| gpu.try_storage(label, size).ok_or_else(|| "the graphics card hasn't room for the products".to_string());
        let stretches = stretches(per_piece, n.div_ceil(elem.per_word())).0;
        let partial = want("groups", (groups * n).max(stretches * per_piece) as u64 * (MOST_L * 4) as u64)?;
        let total = want("total", (n * MOST_L * 4) as u64)?;
        let out = want("out", (p * MOST_L * 4) as u64)?;
        let x = want("x", (p * MOST_L * 4) as u64)?;
        let y = want("y", (n * MOST_L * 4) as u64)?;
        let spare = if whole > budget.min(PIECE_BYTES * 4) { Some(want("spare piece", (per_piece * wpc * 4) as u64)?) } else { None };
        let spans: Vec<(usize, usize)> = (0..p).step_by(per_piece).map(|c0| (c0, per_piece.min(p - c0))).collect();
        let size_of = |ncols: usize| (ncols * wpc * 4) as u64;
        let (on_card, _, mut host_used) = card_pieces(gpu, &spans, &size_of, budget, host);
        // Then every piece written: the card's a stretch of columns at a time into one of two
        // sending buffers, which the card copies from while the next stretch goes into the other;
        // the next ones into transfer buffers while main memory allows; the rest are made again
        // for each product. The queue's own writes (a new sending buffer for each piece, its
        // memory touched for the first time) went at 4 GB/s, against 30 GB/s this way (RTX 5090).
        let mut pieces = Vec::new();
        let stage_cols = ((STAGE_SEND / col_bytes.max(1)) as usize).clamp(1, per_piece);
        let stages: Vec<wgpu::Buffer> = if on_card.is_empty() {
            Vec::new()
        } else {
            let k = if p > stage_cols { 2 } else { 1 };
            (0..k).map(|_| gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("columns to send"), size: stage_cols as u64 * col_bytes, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true })).collect()
        };
        let mut in_flight: Vec<Option<wgpu::SubmissionIndex>> = vec![None; stages.len()];
        let mut turn = 0usize;
        let mut card = on_card.into_iter();
        let whole_size: u64 = spans.iter().map(|s| size_of(s.1)).sum();
        let mut written = 0u64;
        for &(col0, ncols) in &spans {
            let size = size_of(ncols);
            let mut piece = Piece { col0, ncols, on_card: None, here: None };
            if let Some(b) = card.next() {
                for c0 in (col0..col0 + ncols).step_by(stage_cols) {
                    let k = stage_cols.min(col0 + ncols - c0);
                    let si = turn % stages.len();
                    turn += 1;
                    let st = &stages[si];
                    // A sending buffer used before is mapped again once the card has copied from it.
                    if let Some(i) = in_flight[si].take() {
                        map_for_writing(gpu, st, i)?;
                    }
                    let mut view = st.get_mapped_range_mut(..).map_err(|e| format!("graphics card: {e:?}"))?;
                    fill_into(view.slice(..k * wpc * 4), fill, c0, k, wpc);
                    drop(view);
                    st.unmap();
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    enc.copy_buffer_to_buffer(st, 0, &b, ((c0 - col0) * wpc * 4) as u64, (k * wpc * 4) as u64);
                    in_flight[si] = Some(gpu.queue.submit([enc.finish()]));
                    done((written + ((c0 + k - col0) * wpc * 4) as u64) as f64 / whole_size.max(1) as f64);
                }
                piece.on_card = Some(b);
            } else if host_used + size <= host {
                let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                let b = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("piece to send"), size, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true });
                if pollster::block_on(scope.pop()).is_some() {
                    return Err("not enough memory for the matrix".into());
                }
                let mut view = b.get_mapped_range_mut(..).map_err(|e| format!("graphics card: {e:?}"))?;
                fill_into(view.slice(..), fill, col0, ncols, wpc);
                drop(view);
                b.unmap();
                host_used += size;
                piece.here = Some(b);
            }
            pieces.push(piece);
            written += size;
            done(written as f64 / whole_size.max(1) as f64);
        }
        // Pieces kept here need the spare buffer to be sent across in.
        let spare = match spare {
            Some(s) => Some(s),
            None if pieces.iter().any(|pc| pc.on_card.is_none()) => Some(want("spare piece", (per_piece * wpc * 4) as u64)?),
            None => None,
        };
        gpu.queue.submit([]);
        for i in in_flight.into_iter().flatten() {
            gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).map_err(|e| format!("graphics card: {e}"))?;
        }
        gpu.check()?;
        Ok(Matrix { gpu: gpu.clone(), n, p, elem, wpc, bw: wpc, pieces, spare, partial, total, out, x, y })
    }

    /// A matrix of `n` rows and up to `p` columns sent a block of rows at a time, for data that
    /// comes a row at a time (a 4D scan's frames, unpacked as they are read): only as many
    /// columns as fit on the card (`budget`) and in main memory to send across (`host`), from the
    /// first; see [`Matrix::cols`]. `rows(i0, i1, c, bytes)` writes rows i0..i1 of the first `c`
    /// columns into `bytes`, row after row, each value little-endian; an error ends it. Every core
    /// takes blocks of rows, and each block is written into every piece as it is made, so the
    /// data is read once. `done` hears the fraction written so far.
    #[allow(clippy::too_many_arguments)]
    pub fn from_rows(gpu: &Arc<Gpu>, n: usize, p: usize, elem: Elem, budget: u64, host: u64, rows: Rows, done: &dyn Fn(f64)) -> Result<Matrix, String> {
        gpu.check()?;
        let (es, bw) = (elem.bytes(), BLOCK_WORDS);
        let brows = bw * elem.per_word();
        let blocks = n.div_ceil(brows).max(1);
        let wpc = blocks * bw;
        let col_bytes = (wpc * 4) as u64;
        let piece = ROW_PIECE_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        let per_piece = ((piece / col_bytes.max(1)) as usize).max(1).min(p.max(1));
        let groups = per_piece.div_ceil(GROUP_COLS as usize);
        let want = |label: &str, size: u64| gpu.try_storage(label, size).ok_or_else(|| "the graphics card hasn't room for the products".to_string());
        let stretches = stretches(per_piece, n.div_ceil(elem.per_word())).0;
        let partial = want("groups", (groups * n).max(stretches * per_piece) as u64 * (MOST_L * 4) as u64)?;
        let total = want("total", (n * MOST_L * 4) as u64)?;
        let out = want("out", (p * MOST_L * 4) as u64)?;
        let x = want("x", (p * MOST_L * 4) as u64)?;
        let y = want("y", (n * MOST_L * 4) as u64)?;
        let spans: Vec<(usize, usize)> = (0..p).step_by(per_piece).map(|c0| (c0, per_piece.min(p - c0))).collect();
        let size_of = |ncols: usize| (ncols * wpc * 4) as u64;
        let (on_card, _, mut host_used) = card_pieces(gpu, &spans, &size_of, budget, host);
        // Then pieces in main memory to send across, while it allows; the rest are left out.
        let mut here = Vec::new();
        for &(_, ncols) in &spans[on_card.len()..] {
            let size = size_of(ncols);
            if host_used + size > host {
                break;
            }
            let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let b = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("piece to send"), size, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true });
            if pollster::block_on(scope.pop()).is_some() {
                break;
            }
            host_used += size;
            here.push(b);
        }
        let kept = on_card.len() + here.len();
        if kept == 0 {
            return Err("no room for the matrix on the graphics card".into());
        }
        let held = &spans[..kept];
        let c: usize = held.iter().map(|s| s.1).sum();
        // The pieces kept here, each split into its blocks, for the cores to write into.
        struct Share<'a>(wgpu::WriteOnly<'a, [u8]>);
        // SAFETY: as for `&mut [u8]`, which is `Send`: the view is the only way to its bytes.
        unsafe impl Send for Share<'_> {}
        let mut views = Vec::with_capacity(here.len());
        for b in &here {
            views.push(b.get_mapped_range_mut(..).map_err(|e| format!("graphics card: {e:?}"))?);
        }
        let mut per_block: Vec<std::sync::Mutex<Vec<Share>>> = (0..blocks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        for (v, &(_, ncols)) in views.iter_mut().zip(&held[on_card.len()..]) {
            let mut rest = v.slice(..);
            for slot in per_block.iter_mut() {
                let (a, r) = rest.split_at(ncols * bw * 4);
                slot.get_mut().unwrap().push(Share(a));
                rest = r;
            }
        }
        let threads = rayon::current_num_threads().min(blocks).max(1);
        let failed: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let wait = |i: wgpu::SubmissionIndex| gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).map(|_| ()).map_err(|e| format!("graphics card: {e}"));
        // Blocks in waves. The card's part of a wave is written by the cores into one of two
        // sending buffers in main memory, which the card copies from while the next wave goes
        // into the other: the queue's own writes (a copy of each block's pieces made and handed
        // over, one at a time) took most of the time.
        let n_card = on_card.len();
        let block_card: usize = held[..n_card].iter().map(|s| s.1 * bw * 4).sum();
        // Two blocks a core in a wave, so no core waits long for the last ones; fewer when the
        // two sending buffers would take more than a quarter of the main memory allowed (at least
        // `STAGE_BYTES`). Smaller with the test switch's pieces, so a small matrix goes in several.
        let room = (host / 4).max(STAGE_BYTES).min(piece * 2);
        let wave = if block_card > 0 { ((room / 2 / block_card as u64) as usize).clamp(1, threads * 2) } else { threads * 2 };
        let stages: Vec<wgpu::Buffer> = if block_card > 0 {
            (0..blocks.div_ceil(wave).min(2)).map(|_| gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("blocks to send"), size: (wave * block_card) as u64, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true })).collect()
        } else {
            Vec::new()
        };
        let mut in_flight: Vec<Option<wgpu::SubmissionIndex>> = vec![None; stages.len()];
        for (wi, w0) in (0..blocks).step_by(wave).enumerate() {
            let w1 = (w0 + wave).min(blocks);
            let si = wi % stages.len().max(1);
            let stage = stages.get(si);
            // A sending buffer used before is mapped again once the card has copied from it.
            if let (Some(st), Some(i)) = (stage, in_flight.get_mut(si).and_then(|f| f.take())) {
                map_for_writing(gpu, st, i)?;
            }
            let mut sview = match stage {
                Some(st) => Some(st.get_mapped_range_mut(..).map_err(|e| format!("graphics card: {e:?}"))?),
                None => None,
            };
            let mut card_shares: Vec<std::sync::Mutex<Option<Share>>> = Vec::new();
            if let Some(v) = sview.as_mut() {
                let mut rest = v.slice(..);
                for _ in w0..w1 {
                    let (a, r) = rest.split_at(block_card);
                    card_shares.push(std::sync::Mutex::new(Some(Share(a))));
                    rest = r;
                }
            }
            let next = std::sync::atomic::AtomicUsize::new(w0);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let mut buf = vec![0u8; brows * c * es];
                        let mut tile = vec![0u8; per_piece * bw * 4];
                        loop {
                            let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if b >= w1 || failed.lock().unwrap().is_some() {
                                return;
                            }
                            let (i0, i1) = (b * brows, ((b + 1) * brows).min(n));
                            if let Err(e) = rows(i0, i1, c, &mut buf[..(i1 - i0) * c * es]) {
                                failed.lock().unwrap().get_or_insert(e);
                                return;
                            }
                            let mut to_send = card_shares.get(b - w0).and_then(|m| m.lock().unwrap().take());
                            let mut shares = per_block[b].lock().unwrap();
                            let mut shares = shares.iter_mut();
                            let mut at = 0;
                            for (k, &(c0, ncols)) in held.iter().enumerate() {
                                let len = ncols * bw * 4;
                                let t = &mut tile[..len];
                                transpose(&buf, i1 - i0, c, c0, ncols, es, bw * 4, t);
                                if k < n_card {
                                    if let Some(sh) = to_send.as_mut() {
                                        sh.0.slice(at..at + len).copy_from_slice(t);
                                    }
                                    at += len;
                                } else if let Some(sh) = shares.next() {
                                    sh.0.copy_from_slice(t);
                                }
                            }
                        }
                    });
                }
            });
            drop(card_shares);
            drop(sview);
            if let Some(e) = failed.lock().unwrap().take() {
                return Err(e);
            }
            if let Some(st) = stage {
                st.unmap();
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                for b in w0..w1 {
                    let mut at = ((b - w0) * block_card) as u64;
                    for (k, dst) in on_card.iter().enumerate() {
                        let len = (held[k].1 * bw * 4) as u64;
                        enc.copy_buffer_to_buffer(st, at, dst, b as u64 * len, len);
                        at += len;
                    }
                }
                in_flight[si] = Some(gpu.queue.submit([enc.finish()]));
            }
            done(w1 as f64 / blocks as f64);
        }
        for i in in_flight.into_iter().flatten() {
            wait(i)?;
        }
        drop(per_block);
        drop(views);
        let mut card = on_card.into_iter();
        let mut kept_here = here.into_iter();
        let mut pieces = Vec::with_capacity(kept);
        for &(col0, ncols) in held {
            let mut piece = Piece { col0, ncols, on_card: card.next(), here: None };
            if piece.on_card.is_none() {
                let b = kept_here.next().ok_or("a piece of the matrix is missing")?;
                b.unmap();
                piece.here = Some(b);
            }
            pieces.push(piece);
        }
        let spare = if pieces.iter().any(|pc| pc.on_card.is_none()) { Some(want("spare piece", (per_piece * wpc * 4) as u64)?) } else { None };
        gpu.queue.submit([]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("graphics card: {e}"))?;
        gpu.check()?;
        Ok(Matrix { gpu: gpu.clone(), n, p: c, elem, wpc, bw, pieces, spare, partial, total, out, x, y })
    }

    /// The piece's buffer on the card: its own, or the spare one, the piece copied into it by
    /// `enc` first (from main memory, or made again by `fill`).
    pub(super) fn piece_buffer<'a>(&'a self, pc: &'a Piece, enc: &mut wgpu::CommandEncoder, fill: Option<Fill>) -> Result<&'a wgpu::Buffer, String> {
        match (&pc.on_card, &pc.here, &self.spare) {
            (Some(b), _, _) => Ok(b),
            (None, Some(src), Some(spare)) => {
                enc.copy_buffer_to_buffer(src, 0, spare, 0, src.size());
                Ok(spare)
            }
            (None, None, Some(spare)) => {
                let fill = fill.ok_or("the matrix's data is needed again for this product")?;
                // Queued writes happen before the next commands sent, after those sent already.
                let len = wgpu::BufferSize::new((pc.ncols * self.wpc * 4) as u64).ok_or("an empty piece of the matrix")?;
                let mut view = self.gpu.queue.write_buffer_with(spare, 0, len).ok_or("graphics card: no room to send the matrix")?;
                fill_into(view.slice(..), fill, pc.col0, pc.ncols, self.wpc);
                Ok(spare)
            }
            _ => Err("a piece of the matrix is missing".into()),
        }
    }
}
