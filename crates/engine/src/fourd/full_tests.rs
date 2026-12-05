use super::super::{Data, Detector, Frames, com, reduce};
use super::*;
use std::sync::atomic::AtomicUsize;

/// A Merlin-like file of 12 x 12 frames on a 5 x 6 scan, `elem` bytes a pixel big-endian
/// behind 64-byte headers: mostly small counts, now and then a large one, and a bright disc
/// that drifts across the scan.
fn file(name: &str, elem: usize) -> (std::path::PathBuf, Arc<Cube>) {
    let dir = std::env::temp_dir().join(format!("stem_full_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("scan.mib");
    let (sh, sw, side) = (5usize, 6usize, 12usize);
    let mut bytes = Vec::new();
    let mut s = 11u64;
    for f in 0..sh * sw {
        bytes.extend([b'H'; 64]);
        let (cx, cy) = (4 + f % sw / 2, 5 + f / sw / 2);
        for p in 0..side * side {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let (x, y) = (p % side, p / side);
            let disc = if x.abs_diff(cx) <= 1 && y.abs_diff(cy) <= 1 { 40 } else { 0 };
            let big = if elem > 1 && s >> 58 == 0 { 3000 } else { 0 };
            let v = ((s >> 33) % 3) as u32 + disc + big;
            if elem == 1 {
                bytes.push(v.min(255) as u8);
            } else {
                bytes.extend((v as u16).to_be_bytes());
            }
        }
    }
    std::fs::write(&path, bytes).unwrap();
    let px = if elem == 1 { Px::U8 } else { Px::U16 };
    let c = Cube { scan: [sh, sw], det: [side, side], px, scan_step: None, det_step: None, mask: None, quad: false, data: Data::open(&path).unwrap(), frames: Frames::Strided { first: 64, stride: 64 + (side * side * elem) as u64, big: true, skip: 0, row: sw } };
    (dir, Arc::new(c))
}

fn close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= 1e-3 * (1.0 + x.abs().max(y.abs())), "{what} [{i}]: {x} against {y}");
    }
}

#[test]
fn full_size_frames_read_like_the_scan_held_as_it_is() {
    for (name, elem, room) in [("u8", 1usize, u64::MAX), ("u16", 2, u64::MAX), ("file", 1, 0)] {
        let (dir, cube) = file(name, elem);
        let n = cube.frames();
        let (binned, parts) = cube.hold_keeping(2, &Stop::never(), &AtomicUsize::new(0), None, Some(room)).unwrap();
        assert_eq!(binned.det, [6, 6]);
        let parts = parts.expect("kept");
        assert_eq!(parts.packed.is_none(), room == 0, "{name}");
        let fullh = Held::full(cube.clone(), parts);
        assert_eq!(fullh.full_from_file(), Some(room == 0));
        let held = cube.hold(1, &Stop::never(), &AtomicUsize::new(0)).unwrap();
        close(&fullh.mean, &held.mean, "mean");
        for y in 0..5 {
            for x in 0..6 {
                assert_eq!(fullh.pattern(y, x), held.pattern(y, x), "{name} pattern ({y}, {x})");
            }
        }
        let ring = Detector::ring([12, 12], 6.0, 6.0, 2.0, 5.0);
        let disc = Detector::ring([12, 12], 5.0, 6.0, 0.0, 3.0);
        let (a, b) = (fullh.images(&[ring.clone(), disc.clone()]), held.images_one_by_one(&[ring.clone(), disc.clone()]));
        close(&a[0], &b[0], "ring");
        close(&a[1], &b[1], "disc");
        close(&fullh.image_of(&ring, None, None), &b[0], "image_of");
        close(&fullh.totals(), &held.totals(), "totals");
        // Noted as the frames were read: as a pass over the full-size frames gives them.
        let HeldData::Full(f) = &fullh.data else { panic!("full-size") };
        assert!(fullh.totals.is_some(), "{name}: kept from the hold");
        assert_eq!(fullh.totals(), totals(f, n, &Stop::never()).unwrap(), "{name}");
        for r in [[1, 2, 4, 5], [0, 0, 5, 6], [2, 3, 3, 4]] {
            let (s1, s2) = (fullh.patterns_sum(r, None), held.patterns_sum(r, None));
            close(&s1.iter().map(|v| *v as f32).collect::<Vec<_>>(), &s2.iter().map(|v| *v as f32).collect::<Vec<_>>(), "rectangle");
        }
        let groups = vec![vec![0, 13, 14], vec![77], vec![]];
        close(&fullh.runs_of(&groups, &Stop::never()).unwrap(), &held.runs_of(&groups, &Stop::never()).unwrap(), "runs");
        let mut r1 = vec![0f32; n];
        let mut r2 = vec![0f32; n];
        fullh.add_run(50, &mut r1);
        held.add_run(50, &mut r2);
        close(&r1, &r2, "run");
        // Centred, then binned: as the copies made from the scan held as it is.
        let shift: Vec<(f64, f64)> = (0..n).map(|i| ((i % 6) as f64 / 2.0 - 1.2, (i / 6) as f64 / 2.0 - 1.0)).collect();
        let (fs, hs) = (fullh.shifted(&shift), held.shifted(&shift));
        close(&fs.mean, &hs.mean, "centred mean");
        // 8-bit runs added as whole numbers: the same to the bit as every frame added as read.
        let HeldData::Full(g) = &fs.data else { panic!("full-size") };
        for g in [g.clone(), g.binned(2)] {
            let mut sum = vec![0f64; g.det()[0] * g.det()[1]];
            let mut r = Reader::new();
            for i in 0..n {
                for (a, v) in sum.iter_mut().zip(g.frame(i, &mut r)) {
                    *a += *v as f64;
                }
            }
            assert_eq!(mean(&g, n, &Stop::never()).unwrap(), sum.iter().map(|s| (s / n as f64) as f32).collect::<Vec<_>>(), "{name} mean");
            let mut part = vec![0f64; sum.len()];
            add_patterns(&g, 6, &mut part, [1, 2, 4, 5], -1.0, &Stop::never()).unwrap();
            let mut want = vec![0f64; sum.len()];
            for y in 1..4 {
                for x in 2..5 {
                    for (a, v) in want.iter_mut().zip(g.frame(y * 6 + x, &mut r)) {
                        *a -= *v as f64;
                    }
                }
            }
            assert_eq!(part, want, "{name} rectangle");
        }
        for (y, x) in [(0, 0), (4, 5), (2, 3)] {
            assert_eq!(fs.pattern(y, x), hs.pattern(y, x), "{name} centred ({y}, {x})");
        }
        let (fb, hb) = (fs.binned(2), hs.binned(2));
        assert_eq!((fb.det, fb.bin), (hb.det, hb.bin));
        close(&fb.mean, &hb.mean, "binned mean");
        assert_eq!(fb.pattern(3, 1), hb.pattern(3, 1), "{name} binned");
        let (c1, c2) = (com::com(&fullh, &disc), com::com(&held, &disc));
        close(&c1.x, &c2.x, "CoM x");
        close(&c1.y, &c2.y, "CoM y");
        // PCA and NMF: the same components (up to sign) and shares.
        for method in [reduce::Method::Pca, reduce::Method::Nmf] {
            let (rf, rh) = (reduce::reduce(&Arc::new(fs.clone_full()), method, 3, None, &Stop::never()).unwrap(), reduce::reduce(&Arc::new(hs.clone_held()), method, 3, None, &Stop::never()).unwrap());
            assert_eq!(rf.det, rh.det);
            if method == reduce::Method::Nmf {
                // NMF on this small random scan has many equally good answers, and full-size
                // passes add their sums in an order that changes from run to run: how well
                // it fits is what must agree.
                let (a, b) = (rf.misfit.unwrap(), rh.misfit.unwrap());
                assert!((a - b).abs() < 1e-3 * b.max(1e-6) + 1e-4, "{name} NMF misfit {a} against {b}");
                continue;
            }
            for (a, b) in rf.weight.iter().zip(&rh.weight) {
                assert!((a - b).abs() < 1e-3, "{name} {method:?} share {a} against {b}");
            }
            let m = rf.maps[0].iter().zip(&rh.maps[0]).map(|(a, b)| a * b).sum::<f32>().signum();
            close(&rf.maps[0].iter().map(|v| v * m).collect::<Vec<_>>(), &rh.maps[0], "first map");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn full_size_pca_and_nmf_on_the_card_match_the_scan_held_as_it_is() {
    // Full-size frames go only on a card with memory of its own (not a Mac's, nor built-in
    // graphics, which share main memory).
    let Some(_) = reduce::card().filter(|g| !g.shared_memory) else {
        eprintln!("no graphics card with its own memory: skipped");
        return;
    };
    let (dir, cube) = file("card", 1);
    let n = cube.frames();
    let (_, parts) = cube.hold_keeping(2, &Stop::never(), &AtomicUsize::new(0), None, Some(u64::MAX)).unwrap();
    let fullh = Held::full(cube.clone(), parts.unwrap());
    let held = cube.hold(1, &Stop::never(), &AtomicUsize::new(0)).unwrap();
    let shift: Vec<(f64, f64)> = (0..n).map(|i| ((i % 6) as f64 / 2.0 - 1.2, (i / 6) as f64 / 2.0 - 1.0)).collect();
    let (fs, hs) = (fullh.shifted(&shift), held.shifted(&shift));
    let (fb, hb) = (fs.binned(2), hs.binned(2));
    // A few pixels left out, as hot pixels are.
    let mask = |len: usize| (0..len).map(|j| j % 17 == 3).collect::<Vec<bool>>();
    // Every pixel on the card; then 10 to a piece (128 bytes each), one piece on the card
    // and one in main memory, the processor doing the rest.
    let _turn = reduce::BUDGETS_SET.lock().unwrap_or_else(|e| e.into_inner());
    for part in [false, true] {
        if part {
            fsb_gpu::set_piece_bytes(10 * 128);
            *reduce::TEST_BUDGETS.lock().unwrap() = Some((10 * 128, 10 * 128));
        }
        // As read (bytes as they are, every pixel kept or a few left out), centred (moved),
        // centred and binned (16-bit).
        for (what, f, h, left_out) in [("as read", fullh.clone_full(), held.clone_held(), false), ("as read", fullh.clone_full(), held.clone_held(), true), ("centred", fs.clone_full(), hs.clone_held(), true), ("binned", fb.clone_full(), hb.clone_held(), true)] {
            let (f, h) = (Arc::new(f), Arc::new(h));
            let m = left_out.then(|| mask(f.det[0] * f.det[1]));
            let m = m.as_deref();
            let prep = reduce::prepare(&f, f.bin, m, &Stop::never()).unwrap();
            let (_, c, p) = prep.card().expect("on the card");
            assert_eq!(c < p, part, "{what}: {c} of {p} on the card");
            assert!(prep.made_from(&f, f.bin, m) && !prep.made_from(&f, f.bin * 2, m));
            for method in [reduce::Method::Pca, reduce::Method::Nmf] {
                let rf = reduce::run(&prep, method, 3, &Stop::never()).unwrap();
                let rh = reduce::reduce(&h, method, 3, m, &Stop::never()).unwrap();
                assert!(rf.on != "processor", "{what}");
                if method == reduce::Method::Nmf {
                    let (a, b) = (rf.misfit.unwrap(), rh.misfit.unwrap());
                    assert!((a - b).abs() < 1e-3 * b.max(1e-6) + 1e-4, "{what} {part} NMF misfit {a} against {b}");
                    continue;
                }
                for (a, b) in rf.weight.iter().zip(&rh.weight) {
                    assert!((a - b).abs() < 1e-3, "{what} {part} PCA share {a} against {b}");
                }
                let s = rf.maps[0].iter().zip(&rh.maps[0]).map(|(a, b)| a * b).sum::<f32>().signum();
                close(&rf.maps[0].iter().map(|v| v * s).collect::<Vec<_>>(), &rh.maps[0], "first map");
                let s = rf.patterns[1].iter().zip(&rh.patterns[1]).map(|(a, b)| a * b).sum::<f32>().signum();
                close(&rf.patterns[1].iter().map(|v| v * s).collect::<Vec<_>>(), &rh.patterns[1], "second pattern");
            }
        }
    }
    fsb_gpu::set_piece_bytes(u64::MAX);
    *reduce::TEST_BUDGETS.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_binning_is_chosen_that_leaves_room_for_the_packed_frames() {
    let (dir, cube) = file("choose", 1);
    // 30 frames of 144 bytes: held as it is 4320 bytes.
    let p = cube.packed_size(8).unwrap();
    assert!(p > 0 && p < 4320, "{p}");
    assert_eq!(cube.bin_with_full(10_000, Some(p)), Some((1, false)));
    // The least binning that leaves room for both.
    let (h2, h4) = (cube.held_size(2), cube.held_size(4));
    assert!(h4 < h2 && h2 < 4320);
    assert_eq!(cube.bin_with_full(h2 + 100, Some(100)), Some((2, true)));
    assert_eq!(cube.bin_with_full(h2 + 99, Some(100)), Some((4, true)));
    // No room for the packed frames at any binning: the least that fits, packed if it can.
    assert_eq!(cube.bin_with_full(h2 + 10, Some(5000)), Some((2, true)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn packing_gives_up_once_the_frames_take_more_than_their_room() {
    let (dir, cube) = file("room", 1);
    let (_, parts) = cube.hold_keeping(2, &Stop::never(), &AtomicUsize::new(0), None, Some(200)).unwrap();
    let parts = parts.unwrap();
    assert!(parts.packed.is_none());
    assert_eq!(parts.mean.len(), 144);
    let _ = std::fs::remove_dir_all(&dir);
}
