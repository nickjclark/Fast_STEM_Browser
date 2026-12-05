//! NMF: the NNDSVDa start and HALS passes.

use super::*;

/// HALS's step for each row x of a block of W (or H), `m` x `k` by rows: the rows of
/// `a` - X G, `a` being A' H^T (or W^T A') and G H H^T (or W^T W), k x k by rows, so that each
/// row's coordinates can be updated one at a time from it (see [`update`]).
pub(super) fn gradient(a: &[f32], x: &[f32], g: &[f32], m: usize, k: usize) -> Vec<f32> {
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
pub(super) fn update(x: &mut [f32], r: &mut [f32], g: &[f32], k: usize, floor: f32) -> f64 {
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
pub(super) fn nndsvda(sv: &[f64], left: &Mat<f32>, right: &Mat<f32>, k: usize, avg: f32) -> (Vec<f32>, Vec<f32>) {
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
pub(super) fn hals(q: &Mat<f32>, bt: &Mat<f32>, w: &mut [f32], h: &mut [f32], k: usize, iters: usize, norm2: f64, stop: &Stop) -> Result<(f64, usize), String> {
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
        super::super::report(0.8 + 0.2 * it as f32 / iters as f32, &format!("NMF pass {}", it + 1));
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
        let level = it >= 10 && (errs[it - 10] - errs[it]).abs() <= NMF_LEVEL * errs[it];
        if off <= NMF_TOL * first || off <= NMF_NEAR * first && level {
            break;
        }
    }
    Ok((misfit, passes))
}
