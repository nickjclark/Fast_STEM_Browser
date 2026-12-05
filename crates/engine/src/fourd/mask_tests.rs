use super::*;

/// A mean pattern 64 x 64: a background falling off from the middle, a bright disc, and
/// a cross of two columns and two rows through (32, 32) that read 2.5 times higher.
fn quad_mean(cross: bool) -> Vec<f32> {
    (0..64 * 64)
        .map(|i| {
            let (x, y) = ((i % 64) as f64 + 0.5, (i / 64) as f64 + 0.5);
            let r = (x - 30.0).hypot(y - 34.0);
            let v = if r < 8.0 { 500.0 } else { 40.0 / (1.0 + r / 10.0) };
            let wide = cross && ((i % 64) / 2 == 15 + 1 || (i / 64) / 2 == 16);
            (v * if wide { 2.5 } else { 1.0 }) as f32
        })
        .collect()
}

#[test]
fn the_cross_is_found_where_it_is_and_nowhere_without_one() {
    let c = find_cross(&quad_mean(true), [64, 64], 1).expect("found");
    assert_eq!(c, Cross { x: 33.0, y: 33.0, width: 2.0, height: 2.0 });
    assert_eq!(find_cross(&quad_mean(false), [64, 64], 1), None);
    // Found on patterns binned 2 x 2, in full pattern pixels.
    let m = quad_mean(true);
    let binned: Vec<f32> = (0..32 * 32).map(|p| (0..4).map(|k| m[((p / 32) * 2 + k / 2) * 64 + (p % 32) * 2 + k % 2]).sum()).collect();
    let c = find_cross(&binned, [32, 32], 2).expect("found binned");
    assert_eq!((c.x, c.y, c.width, c.height), (33.0, 33.0, 2.0, 2.0));
    // A cross of zeros (a gap) is found too.
    let gap: Vec<f32> = quad_mean(false).iter().enumerate().map(|(i, v)| if i % 64 == 20 { 0.0 } else { *v }).collect();
    let c = find_cross(&gap, [64, 64], 1).expect("gap");
    assert_eq!((c.x, c.width, c.height), (20.5, 1.0, 0.0));
}

#[test]
fn the_cross_covers_its_columns_and_rows_and_its_settings_fill_in_auto() {
    let c = Cross { x: 4.0, y: 3.5, width: 2.0, height: 1.0 };
    let m = c.covers([8, 8], 1);
    let cols: Vec<usize> = (0..8).filter(|x| m[7 * 8 + x]).collect();
    let rows: Vec<usize> = (0..8).filter(|y| m[y * 8]).collect();
    assert_eq!((cols, rows), (vec![3, 4], vec![3]));
    // Binned 2 x 2: columns 1 and 2 hold full columns 3 and 4.
    let b = c.covers([4, 4], 2);
    assert_eq!((0..4).filter(|x| b[3 * 4 + x]).collect::<Vec<_>>(), vec![1, 2]);
    let found = Some(Cross { x: 256.0, y: 256.0, width: 2.0, height: 2.0 });
    let det = [512, 512];
    let auto = MaskSettings::default();
    assert_eq!(auto.cross_of(found, det), found);
    assert_eq!(auto.cross_of(None, det), None);
    assert_eq!(MaskSettings { cross: CrossMode::Off, ..auto }.cross_of(found, det), None);
    assert_eq!(MaskSettings { cross: CrossMode::On, ..auto }.cross_of(None, det), Some(Cross::middle(det)));
    let moved = MaskSettings { x: 250.0, height: 4.0, ..auto };
    assert_eq!(moved.cross_of(found, det), Some(Cross { x: 250.0, y: 256.0, width: 2.0, height: 4.0 }));
    // Set by hand, Auto with nothing found still has it.
    assert_eq!(moved.cross_of(None, det), Some(Cross { x: 250.0, y: 256.0, width: 2.0, height: 4.0 }));
    assert_eq!(auto.key(), 0);
    assert_ne!(moved.key(), 0);
    assert_ne!(moved.key(), MaskSettings { x: 251.0, ..moved }.key());
}

#[test]
fn blinking_pixels_are_found_and_the_bright_disc_is_not() {
    let (h, w) = (40, 40);
    // Largest values: a disc of 90 (its edge beside a background of 3), and two pixels that
    // flash to 60 and 200 in the background.
    let mut most: Vec<f32> = (0..h * w).map(|i| if ((i % w) as f64 - 20.0).hypot((i / w) as f64 - 20.0) < 9.0 { 90.0 } else { 3.0 }).collect();
    most[5 * w + 5] = 60.0;
    most[33 * w + 30] = 200.0;
    let none = vec![false; h * w];
    let b = blinking(&most, [h, w], &none);
    let found: Vec<usize> = (0..h * w).filter(|i| b[*i]).collect();
    assert_eq!(found, vec![5 * w + 5, 33 * w + 30]);
    // One already left out is not found again.
    let mut already = none.clone();
    already[5 * w + 5] = true;
    assert_eq!(blinking(&most, [h, w], &already).iter().filter(|v| **v).count(), 1);
}

#[test]
fn healing_fills_each_pixel_from_its_kept_neighbours() {
    // 5 x 5, values 10 y + x; the middle column (x = 2) and pixel (0, 0) left out.
    let det = [5, 5];
    let vals: Vec<f32> = (0..25).map(|p| (10 * (p / 5) + p % 5) as f32).collect();
    let mask: Vec<bool> = (0..25).map(|p| p % 5 == 2 || p == 0).collect();
    let fill = Fill::of(&mask, det);
    let got = fill.filled(&vals);
    // A column pixel: the mean of its kept neighbours either side (the row's own value, but
    // at the top and bottom, which have neighbours on one side only).
    for y in 1..4 {
        assert!((got[y * 5 + 2] - (10 * y + 2) as f32).abs() < 1e-4, "row {y}: {}", got[y * 5 + 2]);
    }
    assert!((got[2] - (1.0 + 3.0 + 11.0 + 13.0) / 4.0).abs() < 1e-4);
    // The corner: the mean of (0, 1), (1, 0), (1, 1).
    assert!((got[0] - (1.0 + 10.0 + 11.0) / 3.0).abs() < 1e-4);
    // Kept pixels are as they were.
    assert!((0..25).filter(|p| !mask[*p]).all(|p| got[p] == vals[p]));
    // A pixel two in from the kept ones is filled from the ring before it.
    let wide: Vec<bool> = (0..49).map(|p| (2..5).contains(&(p % 7))).collect();
    let g = Fill::of(&wide, [7, 7]).filled(&vec![4.0; 49]);
    assert!(g.iter().all(|v| (v - 4.0).abs() < 1e-5));
    // Held data healed: each pattern filled as one pattern is.
    let n = 6;
    let mut data = vec![0f32; 25 * n];
    for p in 0..25 {
        for i in 0..n {
            data[p * n + i] = vals[p] * (i + 1) as f32;
        }
    }
    data[2 * n + 3] = 1e6;
    let held = Held::from_f32([2, 3], det, data);
    let healed = held.healed_while(&Arc::new(fill.clone()), &Stop::never()).unwrap();
    for i in 0..n {
        let pat = healed.pattern(i / 3, i % 3);
        let want = fill.filled(&held.pattern(i / 3, i % 3));
        assert_eq!(pat, want);
        assert!(pat.iter().all(|v| *v < 1e5));
    }
    // Whole numbers are rounded.
    let bytes = Held::made([1, 1], [1, 3], 1, HeldData::U8(vec![1, 9, 2]));
    let f = Arc::new(Fill::of(&[false, true, false], [1, 3]));
    assert_eq!(bytes.healed_while(&f, &Stop::never()).unwrap().pattern(0, 0), vec![1.0, 2.0, 2.0]);
}

#[test]
fn marks_bin_move_and_count() {
    let mut kind = vec![0u8; 16];
    kind[5] = CROSS;
    kind[6] = HOT | CROSS;
    kind[15] = BLINKING;
    let m = Marks { det: [4, 4], bin: 1, kind };
    assert_eq!(m.counts(), [0, 2, 0, 1]);
    assert_eq!(m.on([2, 2], 2), Some(vec![true, true, false, true]));
    assert_eq!(m.on([4, 4], 1).unwrap().iter().filter(|v| **v).count(), 3);
    // Moved one pixel either way: each mark also one to the left.
    let moved = m.moved(&[(0, 0), (1, 0)]);
    assert_eq!(moved.on([4, 4], 1).unwrap().iter().filter(|v| **v).count(), 5);
    assert_eq!(m.with(CROSS, None).counts(), [0, 0, 1, 1]);
}
