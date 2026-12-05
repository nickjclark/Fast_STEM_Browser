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
