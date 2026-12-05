use super::*;

#[test]
fn centring_and_binning_stop_when_asked() {
    let held = Held::from_f32([3, 4], [4, 4], (0..16 * 12).map(|v| v as f32).collect());
    let stopped = Stop::flag(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)));
    assert!(held.binned_while(2, &stopped).is_none());
    assert!(held.shifted_while(&[(1.0, 0.0); 12], &stopped).is_none());
    let b = held.binned_while(2, &Stop::never()).unwrap();
    assert_eq!((b.det, b.bin), ([2, 2], 2));
}

#[test]
fn centring_and_binning_in_one_pass_gives_what_two_give() {
    let (scan, det) = ([5, 6], [9, 8]);
    let n = scan[0] * scan[1];
    let shift: Vec<(f64, f64)> = (0..n).map(|i| ((i % 5) as f64 - 2.2, (i % 3) as f64 - 1.4)).collect();
    let bytes: Vec<u8> = (0..det[0] * det[1] * n).map(|i| ((i * 7919) % 251) as u8).collect();
    let floats: Vec<f32> = bytes.iter().map(|v| *v as f32 * 0.5 - 3.0).collect();
    for held in [Held::made(scan, det, 1, HeldData::U8(bytes)), Held::from_f32(scan, det, floats)] {
        for b in [1, 2, 3] {
            let stop = Stop::never();
            let one = held.shifted_binned_while(&shift, b, &stop).unwrap();
            let two = held.shifted_while(&shift, &stop).unwrap().binned_while(b, &stop).unwrap();
            assert_eq!((one.det, one.bin), (two.det, two.bin));
            assert_eq!(one.mean, two.mean);
            assert_eq!(one.runs(), two.runs(), "bin {b}");
        }
    }
}

#[test]
fn a_hot_pixel_is_found_and_its_neighbours_are_not() {
    let mut m = vec![10f32; 400];
    for (i, v) in m.iter_mut().enumerate() {
        *v += (i % 7) as f32;
    }
    m[5 * 20 + 7] = 500.0;
    let hot = hot_pixels(&m, [20, 20], 5.0);
    assert_eq!(hot.iter().filter(|h| **h).count(), 1);
    assert!(hot[5 * 20 + 7]);
}

#[test]
fn patterns_drifting_across_the_scan_are_centred_again() {
    // A 6 x 7 scan of 16 x 16 patterns, each a bright 3 x 3 square that drifts one pixel
    // right with each scan column.
    let (scan, det) = ([6usize, 7usize], [16usize, 16usize]);
    let n = 42;
    let mut data = vec![0f32; 256 * n];
    for i in 0..n {
        let x0 = 3 + i % 7;
        for y in 6..9 {
            for x in x0..x0 + 3 {
                data[(y * 16 + x) * n + i] = 100.0;
            }
        }
    }
    let held = Held::from_f32(scan, det, data);
    let region = Detector::ring(det, 8.0, 8.0, 0.0, 7.0);
    let shift = descan(&held, &region);
    let centred = held.shifted(&shift);
    // Every pattern's square now sits in the same place: the first and last columns agree.
    let a = centred.pattern(2, 0);
    let b = centred.pattern(2, 6);
    let diff: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum();
    assert!(diff < 1.0, "{diff}");
    // Binned 2 x 2, each binned pixel is the sum of four.
    let b2 = held.binned(2);
    assert_eq!(b2.det, [8, 8]);
    let (full, small) = (held.pattern(1, 1), b2.pattern(1, 1));
    assert_eq!(small[3 * 8 + 3], full[6 * 16 + 6] + full[6 * 16 + 7] + full[7 * 16 + 6] + full[7 * 16 + 7]);
}
