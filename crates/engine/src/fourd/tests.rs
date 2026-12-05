use super::*;
use super::mib::{mib_header, mib_rows, mib_time};

#[test]
fn progress_reported_from_a_parallel_loop_reaches_the_job() {
    use rayon::prelude::*;
    let p = Progress::new();
    in_background_with(Some(p.clone()), || {
        let rep = reporter();
        (0..64).into_par_iter().for_each(|i| {
            if i == 63 {
                rep(0.75, "Testing");
            }
        });
    });
    assert_eq!(p.get(), (0.75, "Testing".to_string()));
}

#[test]
fn a_bright_disc_over_half_the_pattern_is_found() {
    let (n, r) = (64usize, 26.0);
    let mean: Vec<f32> = (0..n * n).map(|i| if ((i % n) as f64 + 0.5 - 30.0).hypot((i / n) as f64 + 0.5 - 33.0) < r { 100.0 } else { 1.0 }).collect();
    assert!(mean.iter().filter(|v| **v > 50.0).count() > n * n / 2);
    let (c, got) = bright_disc(&mean, [n, n]).expect("found");
    assert!((c[0] - 30.0).abs() < 0.5 && (c[1] - 33.0).abs() < 0.5, "{c:?}");
    assert!((got - r).abs() < 0.5, "{got}");
    // A small one still is.
    let small: Vec<f32> = (0..n * n).map(|i| if ((i % n) as f64 + 0.5 - 32.0).hypot((i / n) as f64 + 0.5 - 32.0) < 8.0 { 50.0 } else { 2.0 }).collect();
    assert!((bright_disc(&small, [n, n]).unwrap().1 - 8.0).abs() < 0.5);
        // The bright disc is found past a hot pixel.
    {
        // A 60 x 60 pattern: background 1, a disc of radius 10 at (35, 25) at 50, one pixel at 900.
        let mut m: Vec<f32> = (0..3600).map(|i| {
            let (x, y) = ((i % 60) as f64 + 0.5, (i / 60) as f64 + 0.5);
            if (x - 35.0).hypot(y - 25.0) < 10.0 { 50.0 } else { 1.0 }
        }).collect();
        m[5 * 60 + 5] = 900.0;
        let (c, r) = bright_disc(&m, [60, 60]).unwrap();
        assert!((c[0] - 35.0).abs() < 0.3 && (c[1] - 25.0).abs() < 0.3, "{c:?}");
        assert!((r - 10.0).abs() < 0.3, "{r}");

    }
}

#[test]
fn a_detector_leaves_out_the_masked_pixels() {
    let disc = Detector::ring([4, 4], 2.0, 2.0, 0.0, 3.0);
    let n = disc.pixels.len();
    let mut mask = vec![false; 16];
    mask[5] = true;
    mask[6] = true;
    let kept = disc.clone().without(Some(&mask));
    assert_eq!(kept.pixels.len(), n - 2);
    assert!(kept.pixels.iter().all(|(i, _)| *i != 5 && *i != 6));
    assert_eq!(disc.clone().without(None).pixels.len(), n);
}

#[test]
fn a_damaged_or_missing_side_file_is_no_record() {
    let dir = std::env::temp_dir().join(format!("stem_side_file_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data = dir.join("scan_data.mib");
    std::fs::write(&data, b"x").unwrap();
    assert_eq!(microscope(&data), Microscope::default());
    std::fs::write(dir.join("scan.hdf"), b"\x89HDF\r\n\x1a\n not really").unwrap();
    assert_eq!(microscope(&data), Microscope::default());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_coarse_image_reads_no_more_patterns_than_asked() {
    for (sh, sw) in [(254, 255), (1, 65_000), (1, 262_144), (3, 50_000), (64, 64), (1, 1)] {
        let step = coarse_step(sh, sw, 4096);
        let reads = sh.div_ceil(step) * sw.div_ceil(step);
        assert!(reads <= 4096, "{sh} x {sw}: {reads}");
        // And not far fewer: one step less would be too many.
        assert!(step == 1 || sh.div_ceil(step - 1) * sw.div_ceil(step - 1) > 4096, "{sh} x {sw}: step {step}");
    }
}

#[test]
fn an_image_is_the_same_however_it_is_made() {
    // 5 x 7 scan positions of 6 x 6 patterns.
    let (scan, det) = ([5, 7], [6, 6]);
    let n = 35;
    let data: Vec<f32> = (0..36 * n).map(|t| ((t * 37) % 23) as f32).collect();
    let held = Held::from_f32(scan, det, data);
    let totals = held.totals();
    let direct = |d: &Detector| held.images(std::slice::from_ref(d)).remove(0);
    let small = Detector::ring(det, 3.0, 3.0, 0.0, 1.5);
    let mut big = Detector::ring(det, 3.0, 3.0, 0.5, 9.0);
    big.pixels[3].1 = 0.25;
    for (to, from) in [(&small, None), (&big, None), (&big, Some(&small)), (&small, Some(&big))] {
        let want = direct(to);
        let from_img = from.map(|f| direct(f));
        let got = held.image_of(to, from.zip(from_img.as_deref()), Some(&totals));
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }
}

#[test]
fn counts_are_summed_exactly() {
    // Whole-number counts add up as integers: the same as one after another in f32 while the
    // total stays within f32's whole numbers, exact beyond (where f32 rounded).
    let small: Vec<u16> = (0..1000).map(|i| (i * 7 % 300) as u16).collect();
    let f32_sum = small.iter().map(|v| *v as f32).sum::<f32>() as f64;
    assert_eq!(<u16 as Cell>::run_sum(&small), f32_sum);
    let bytes: Vec<u8> = (0..1000).map(|i| (i * 13 % 256) as u8).collect();
    assert_eq!(<u8 as Cell>::run_sum(&bytes), bytes.iter().map(|v| *v as f64).sum::<f64>());
    let large = vec![65535u16; 4097];
    assert_eq!(<u16 as Cell>::run_sum(&large), 65535.0 * 4097.0);
}

#[test]
fn a_region_s_patterns_sum_the_same_however_it_is_made() {
    // 6 x 9 scan positions of 4 x 5 patterns, held as read and rebuilt from two components.
    let (scan, det) = ([6, 9], [4, 5]);
    let n = 54;
    let data: Vec<f32> = (0..20 * n).map(|t| ((t * 37) % 23) as f32).collect();
    let held = Held::from_f32(scan, det, data);
    let maps: Vec<Vec<f32>> = (0..2).map(|k| (0..n).map(|i| ((i * (k + 3)) % 7) as f32 - 2.0).collect()).collect();
    let pats: Vec<Vec<f32>> = (0..2).map(|k| (0..20).map(|p| ((p * (k + 5)) % 9) as f32 * 0.5).collect()).collect();
    let rank = Held::rank(scan, det, 1, (0..20).map(|p| p as f32).collect(), pats, maps);
    for h in [&held, &rank] {
        let brute = |r: [usize; 4]| -> Vec<f64> {
            let mut s = vec![0f64; 20];
            for y in r[0]..r[2].min(6) {
                for x in r[1]..r[3].min(9) {
                    for (a, v) in s.iter_mut().zip(h.pattern(y, x)) {
                        *a += v as f64;
                    }
                }
            }
            s
        };
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3 * (1.0 + y.abs()));
        // One position, a small region (directly), most of the scan (from the whole), past the
        // edge, and empty.
        for r in [[2, 3, 3, 4], [1, 1, 3, 4], [0, 0, 6, 8], [4, 7, 20, 20], [3, 3, 3, 5]] {
            assert!(close(&h.patterns_sum(r, None), &brute(r)), "{r:?}");
        }
        // A region dragged out a strip at a time, each from the last.
        let mut last = ([1, 1, 2, 2], brute([1, 1, 2, 2]));
        for r in [[1, 1, 3, 2], [1, 1, 3, 4], [1, 1, 5, 7], [2, 1, 5, 6], [0, 0, 1, 1]] {
            let got = h.patterns_sum(r, Some((last.0, &last.1)));
            assert!(close(&got, &brute(r)), "{r:?}");
            last = (r, got);
        }
    }
    assert_eq!(minus([0, 0, 4, 4], [1, 1, 3, 3]).iter().map(|r| area(*r)).sum::<usize>(), 12);
    assert_eq!(minus([0, 0, 4, 4], [5, 5, 6, 6]), vec![[0, 0, 4, 4]]);
    assert!(minus([1, 1, 3, 3], [0, 0, 4, 4]).is_empty());
}

#[test]
fn merlin_rows_are_found_from_the_frame_times() {
    // 21 frames, then rows of 6 frames 0.6 ms apart, each followed by a 40 ms flyback.
    let mut t = Vec::new();
    let mut now = 0.0;
    for i in 0..21 {
        t.push(Some(now));
        now += if i == 9 || i == 20 { 0.04 } else { 0.0006 };
    }
    for _ in 0..5 {
        for k in 0..6 {
            t.push(Some(now));
            now += if k == 5 { 0.04 } else { 0.0006 };
        }
    }
    assert_eq!(mib_rows(&t), Some((21, 6)));
    // Evenly spaced: no rows found.
    assert_eq!(mib_rows(&(0..50).map(|i| Some(i as f64 * 0.001)).collect::<Vec<_>>()), None);
    assert_eq!(mib_time(b"MQ1,000001,00768,04,0512,0512,U08,   2x2,0F,2024-01-26 09:49:54.409794,0.0006"), Some(9.0 * 3600.0 + 49.0 * 60.0 + 54.409794));
}

#[test]
fn a_merlin_scan_with_flyback_frames_is_held_binned_as_its_frames_say() {
    // 8-bit 8 x 8 frames behind 64-byte headers: 3 frames before the scan, then 5 rows of 6
    // with one flyback frame each, so a row's frames are read together and never past it.
    let dir = std::env::temp_dir().join(format!("stem_mib_rows_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rows.mib");
    let (skip, row, sw, sh, side) = (3usize, 7usize, 6usize, 5usize, 8usize);
    let n = skip + sh * row;
    let px = |f: usize, p: usize| ((f * 31 + p * 7 + f * p) % 256) as u8;
    let mut bytes = Vec::new();
    for f in 0..n {
        bytes.extend([b'H'; 64]);
        bytes.extend((0..side * side).map(|p| px(f, p)));
    }
    std::fs::write(&path, bytes).unwrap();
    let c = Cube { scan: [sh, sw], det: [side, side], px: Px::U8, scan_step: None, det_step: None, mask: None, quad: false, data: Data::open(&path).unwrap(), frames: Frames::Strided { first: 64, stride: 64 + 64, big: true, skip, row } };
    for bin in [1, 2, 3, 4, 8] {
        let held = c.hold(bin, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
        let d = side / bin;
        for y in 0..sh {
            for x in 0..sw {
                let f = skip + y * row + x;
                let want: Vec<f32> = (0..d * d)
                    .map(|q| {
                        let (oy, ox) = (q / d, q % d);
                        (0..bin * bin).map(|k| px(f, (oy * bin + k / bin) * side + ox * bin + k % bin) as f32).sum()
                    })
                    .collect();
                assert_eq!(held.pattern(y, x), want, "bin {bin}, scan ({y}, {x})");
            }
        }
    }
    drop(c);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_merlin_file_that_grows_is_read_again() {
    // 8-bit 2 x 2 frames without times: a square scan of them.
    let dir = std::env::temp_dir().join(format!("stem_mib_grow_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("grow.mib");
    let frames = |n: usize| -> Vec<u8> {
        let mut b = Vec::new();
        for f in 0..n {
            let mut h = format!("MQ1,{:06},00064,01,0002,0002,U08,   1x1", f + 1).into_bytes();
            h.resize(64, b' ');
            b.extend(h);
            b.extend([f as u8; 4]);
        }
        b
    };
    std::fs::write(&path, frames(36)).unwrap();
    assert_eq!(open(&path).unwrap().scan, [6, 6]);
    assert_eq!(open(&path).unwrap().scan, [6, 6]);
    std::fs::write(&path, frames(49)).unwrap();
    assert_eq!(open(&path).unwrap().scan, [7, 7]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_merlin_file_reads_frame_by_frame() {
    // Four 3 x 2 frames of big-endian 16-bit pixels, each behind a 64-byte header.
    let dir = std::env::temp_dir().join(format!("stem_mib_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test.mib");
    let mut bytes = Vec::new();
    for f in 0..4u16 {
        let mut h = format!("MQ1,{:06},00064,01,0002,0003,U16,   1x1,01,2024-01-26", f + 1).into_bytes();
        h.resize(64, b' ');
        bytes.extend(h);
        for p in 0..6u16 {
            bytes.extend((f * 100 + p * 300).to_be_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    let c = open(&path).unwrap();
    assert_eq!((c.scan, c.det, c.px.bytes(), c.quad), ([2, 2], [3, 2], 2, false));
    // Read through file handles, then from a map of the file where it is made (Windows, an
    // internal disk), and with handles only, as from a network share: the same frames.
    let frames: Vec<Vec<f32>> = (0..4).map(|i| c.frame(i).unwrap()).collect();
    c.map_now();
    assert_eq!(c.mapped(), c.data.map.is_some());
    set_handles_only(true);
    let h = open(&path);
    set_handles_only(false);
    let h = h.unwrap();
    h.map_now();
    assert!(!h.mapped());
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(&c.frame(i).unwrap(), f);
        assert_eq!(&h.frame(i).unwrap(), f);
    }
    // The cross with a half-width of 1: on these 3 x 2 patterns, rows 0 and 1 and both
    // columns, so every pixel.
    let m = c.mask_binned(1, Some(1)).unwrap();
    assert_eq!(m, vec![true, true, true, true, true, true]);
    assert!(c.mask_binned(1, None).is_none());
    assert_eq!(c.pattern(1, 0).unwrap(), vec![200.0, 500.0, 800.0, 1100.0, 1400.0, 1700.0]);
    // Cut short, as when the drive goes: through the handles, an error, not the end of the
    // program. (A file mapped on Windows can't be cut short.)
    drop(c);
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(64 + 12 + 30).unwrap();
    assert!(h.frame(3).is_err());
    // Held anyway: the frames that can't be read are left at 0 and counted.
    let held = h.hold(1, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
    assert_eq!(held.unread.0, 3);
    assert_eq!(held.pattern(0, 0), frames[0]);
    assert!(held.pattern(1, 1).iter().all(|v| *v == 0.0));
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(mib_header(b"HDR,").is_err());
}

#[test]
fn held_data_gives_the_same_images_and_patterns_as_the_file() {
    // A 3 x 5 scan of 4 x 6 patterns, in a Merlin file: every value different.
    let dir = std::env::temp_dir().join(format!("stem_held_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("held.mib");
    let mut bytes = Vec::new();
    for f in 0..15u32 {
        let mut h = format!("MQ1,{:06},00064,01,0006,0004,U16,   1x1", f + 1).into_bytes();
        h.resize(64, b' ');
        bytes.extend(h);
        for p in 0..24u32 {
            bytes.extend(((f * 31 + p * 7) % 1000).to_be_bytes()[2..].to_vec());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    let mut c = open(&path).unwrap();
    c.set_scan(3, 5, 0);
    let held = c.hold(1, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
    for (y, x) in [(0, 0), (1, 3), (2, 4)] {
        assert_eq!(held.pattern(y, x), c.pattern(y, x).unwrap());
    }
    let d = Detector::ring(c.det, 3.0, 2.0, 0.0, 1.6);
    let pass = c.pass(std::slice::from_ref(&d), &Stop::never()).unwrap();
    let sums = c.sums(&Stop::never()).unwrap();
    assert_eq!(sums[7], c.frame(7).unwrap().iter().sum::<f32>());
    // Coarse: from one pattern in each 2 x 2 square, the middle one.
    let coarse = c.coarse_sums(4, &Stop::never()).unwrap();
    assert_eq!((coarse[0], coarse[6]), (sums[6], sums[6]));
    // Holding writes the exact totals.
    let live: Vec<std::sync::atomic::AtomicU32> = (0..15).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
    c.hold_with(1, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0), Some(&live)).unwrap();
    assert_eq!(f32::from_bits(live[7].load(std::sync::atomic::Ordering::Relaxed)), sums[7]);
    assert_eq!(held.images(std::slice::from_ref(&d))[0], pass.images[0]);
    for (a, b) in held.mean.iter().zip(&pass.mean) {
        assert!((a - b).abs() < 1e-3, "{a} {b}");
    }
    // Moving the detector by its change gives the moved detector's image.
    let moved = Detector::ring(c.det, 3.5, 2.5, 0.5, 2.0);
    let mut img = held.images(std::slice::from_ref(&d))[0].clone();
    held.add_pixels(&mut img, &change(&d, &moved));
    assert_eq!(img, held.images(&[moved])[0]);
    // Binned 2 x 2: each pattern pixel is the sum of four.
    let b2 = c.hold(2, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
    let full = c.pattern(1, 2).unwrap();
    assert_eq!(b2.det, [2, 3]);
    assert_eq!(b2.pattern(1, 2)[0], full[0] + full[1] + full[6] + full[7]);
    // The totals and mean added up while holding: as passes over the held data give them.
    for h in [&held, &b2] {
        let pats: Vec<Vec<f32>> = (0..15).map(|i| h.pattern(i / 5, i % 5)).collect();
        let totals: Vec<f32> = pats.iter().map(|p| p.iter().fold(0f32, |a, v| a + v)).collect();
        assert_eq!(h.totals(), totals);
        let mean: Vec<f32> = (0..h.det[0] * h.det[1]).map(|q| (pats.iter().map(|p| p[q] as f64).sum::<f64>() / 15.0) as f32).collect();
        assert_eq!(h.mean, mean);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shuffled_bytes_go_back_in_order() {
    // Two 16-bit numbers, 0x0201 and 0x0403, shuffled: low bytes first, then high bytes.
    assert_eq!(unshuffle(&[1, 3, 2, 4], 2), vec![1, 2, 3, 4]);
}

#[test]
fn a_disc_and_a_ring_collect_the_right_pixels() {
    let disc = Detector::ring([10, 10], 5.0, 5.0, 0.0, 2.0);
    // Centres within 2 of (5, 5): the 4 x 4 block from 3.5 to 6.5, less its corners at 2.12.
    assert_eq!(disc.pixels.len(), 12);
    let ring = Detector::ring([10, 10], 5.0, 5.0, 2.0, 3.0);
    assert!(ring.pixels.iter().all(|(p, _)| !disc.pixels.iter().any(|(q, _)| q == p)));
    // Off the edge, only the pixels inside count.
    let corner = Detector::ring([10, 10], 0.0, 0.0, 0.0, 2.0);
    assert_eq!(corner.pixels.len(), 3);
}

#[test]
fn blosc_frames_read_with_every_codec_and_shuffle() {
    // Made by c-blosc through h5py and hdf5plugin (verify/engine/blosc_files.py): 2 x 3 patterns
    // of 16 x 20, a disc different at each position on a low background.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/blosc");
    let files = [
        ("u8_blosclz_byte", Px::U8, 1.0), ("u16_blosclz_byte", Px::U16, 307.0), ("u16_lz4_bit", Px::U16, 307.0),
        ("u16_lz4hc_none", Px::U16, 307.0), ("u16_snappy_byte", Px::U16, 307.0), ("u16_zlib_byte", Px::U16, 307.0),
        ("u32_zstd_bit", Px::U32, 80021.0),
    ];
    for (name, px, k) in files {
        let cube = open(&dir.join(format!("blosc_{name}.hdf5"))).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((cube.scan, cube.det, cube.px), ([2, 3], [16, 20], px), "{name}");
        for (y, x) in (0..2).flat_map(|y| (0..3).map(move |x| (y, x))) {
            let want: Vec<f32> = (0..16 * 20).map(|i| {
                let (r, c) = ((i / 20) as i64, (i % 20) as i64);
                let d2 = (r - 8).pow(2) + (c - 10).pow(2);
                let v = if d2 < 36 { 50 + 3 * y as i64 + x as i64 + d2 } else { (r * c + y as i64) % 3 };
                v as f32 * k
            }).collect();
            assert_eq!(cube.pattern(y, x).unwrap(), want, "{name} at {y}, {x}");
        }
        // Read by every core at once, as a pass does.
        let sums = cube.sums(&Stop::never()).unwrap();
        let want = cube.pattern(1, 2).unwrap().iter().map(|v| *v as f64).sum::<f64>();
        assert!((sums[5] as f64 - want).abs() <= want * 1e-6, "{name}: {} {want}", sums[5]);
    }
}

#[test]
fn blosc_codecs_that_cannot_be_read_are_named() {
    // A Blosc header: version, codec version, flags (the codec in the top three bits), type size.
    assert!(blosc_codec_check(&[2, 1, 4 << 5 | 1, 2, 0, 0, 0, 0]).is_ok());
    assert_eq!(blosc_codec_check(&[2, 1, 6 << 5, 2]).unwrap_err(), "4D data compressed with Blosc's codec number 6, which can't be read");
    assert!(blosc_codec_check(&[4, 1, 0, 2]).unwrap_err().contains("Blosc 2"));
}

#[test]
fn the_record_beside_a_4d_hdf5_file_is_found() {
    // `scan_metadata.hdf` beside `scan_4D.hdf5`, as Diamond's ePSIC writes them.
    let dir = std::env::temp_dir().join(format!("stem_record_4d_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data = dir.join("scan_4D.hdf5");
    std::fs::write(&data, b"x").unwrap();
    let f = rust_hdf5::H5File::create(dir.join("scan_metadata.hdf")).unwrap();
    let g = f.create_group("metadata").unwrap();
    g.new_dataset::<f64>().shape([1]).create("ht_value(V)").unwrap().write_raw(&[80000.0f64]).unwrap();
    g.new_dataset::<f64>().shape([1]).create("step_size(m)").unwrap().write_raw(&[5.2e-11f64]).unwrap();
    g.new_dataset::<f64>().shape([1]).create("convergence_semi-angle(rad)").unwrap().write_raw(&[0.03174f64]).unwrap();
    f.close().unwrap();
    let m = microscope(&data);
    assert_eq!((m.volts, m.step_m, m.semi_angle), (Some(80000.0), Some(5.2e-11), Some(0.03174)));
    let _ = std::fs::remove_dir_all(&dir);
}
