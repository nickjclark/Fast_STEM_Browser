use super::*;
use crate::reader::Cal;

/// The image used for the reference numbers below.
fn test_image() -> (Vec<f32>, usize, usize) {
    let (w, h) = (64, 48);
    let mut d = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f64, y as f64);
            d.push((100.0 + 0.7 * fx - 0.4 * fy + 20.0 * (fx * 0.37).sin() * (fy * 0.23).cos() + 5.0 * (fx * fy * 0.011).sin()) as f32);
        }
    }
    (d, w, h)
}

// Worked out by the Python app's own sampling code (SciPy map_coordinates, order 1, mode
// nearest; gaussian_filter1d). Each case: line, width, smoothing, samples, and the values
// at the start, 1/4, 1/2, 3/4 and end.
const CASES: [([f64; 4], usize, f64, usize, [f64; 5]); 5] = [
    ([3.5, 4.5, 40.25, 31.75], 1, 0.0, 47, [112.010735, 122.759880, 91.792999, 101.203781, 129.867645]),
    ([10.2, 40.1, 55.7, 7.3], 5, 0.0, 57, [94.962090, 116.385849, 112.495010, 135.814163, 133.098663]),
    ([2.0, 2.0, 60.0, 2.0], 3, 1.5, 59, [113.853470, 103.430641, 108.202675, 120.302956, 148.246048]),
    ([20.3, 5.1, 22.9, 44.6], 8, 2.5, 41, [117.987366, 97.417770, 111.683846, 104.001350, 85.757385]),
    ([-6.0, 10.0, 30.0, 52.0], 4, 1.0, 56, [96.069557, 95.362267, 80.973671, 79.931725, 107.468254]),
];

#[test]
fn profile_matches_the_python_app() {
    let (d, w, h) = test_image();
    for (l, width, s, n, want) in CASES {
        let r = ProfileRequest { width, smooth: s, outside: Outside::Edge, ..ProfileRequest::new([l[0], l[1]], [l[2], l[3]]) };
        let p = line_profile(&d, w, h, &Scale::pixels(), &r).unwrap();
        assert_eq!(p.value.len(), n);
        let got = [p.value[0], p.value[n / 4], p.value[n / 2], p.value[3 * n / 4], p.value[n - 1]];
        for (a, b) in got.iter().zip(want) {
            // Python holds these in 32 bits.
            assert!((a - b).abs() < 2e-4, "{l:?}: {a} against {b}");
        }
    }
}

#[test]
fn profile_of_a_ramp_is_exact_and_calibrated() {
    let (w, h) = (20, 10);
    let d: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (2 * x + 3 * y) as f32)).collect();
    let p = line_profile(&d, w, h, &Scale::square(0.5, "nm"), &ProfileRequest { width: 3, ..ProfileRequest::new([2.5, 4.5], [12.5, 4.5]) }).unwrap();
    assert_eq!(p.value.len(), 11);
    assert_eq!(p.unit, "nm");
    assert!((p.length - 5.0).abs() < 1e-12);
    assert!((p.position[10] - 5.0).abs() < 1e-12);
    for (i, v) in p.value.iter().enumerate() {
        assert!((v - (4.0 + 2.0 * i as f64 + 12.0)).abs() < 1e-9, "{i} {v}");
    }
    assert_eq!(p.angle_deg, Some(0.0));
}

#[test]
fn bicubic_is_exact_on_a_ramp_and_passes_through_pixels() {
    let (w, h) = (20, 20);
    let d: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (x + 2 * y) as f32)).collect();
    assert!((bicubic(&d, w, h, 7.3, 9.6) - (7.3 + 19.2)).abs() < 1e-6);
    let (t, w2, h2) = test_image();
    assert!((bicubic(&t, w2, h2, 11.0, 13.0) - t[13 * w2 + 11] as f64).abs() < 1e-5);
}

#[test]
fn lines_off_the_image() {
    let d = vec![5f32; 100];
    // Partly off: blank there, real on the image.
    let p = line_profile(&d, 10, 10, &Scale::pixels(), &ProfileRequest::new([-5.0, 5.0], [5.0, 5.0])).unwrap();
    assert!(p.value[0].is_nan());
    assert_eq!(p.lines_used[0], 0);
    assert_eq!(*p.value.last().unwrap(), 5.0);
    assert_eq!(p.value.iter().filter(|v| v.is_nan()).count(), 5);
    // Wholly off: all blank, and no error.
    let p = line_profile(&d, 10, 10, &Scale::pixels(), &ProfileRequest::new([-20.0, -20.0], [-10.0, -10.0])).unwrap();
    assert!(p.value.iter().all(|v| v.is_nan()));
    // Repeating the edge, as Python does.
    let r = ProfileRequest { outside: Outside::Edge, ..ProfileRequest::new([-20.0, -20.0], [-10.0, -10.0]) };
    assert!(line_profile(&d, 10, 10, &Scale::pixels(), &r).unwrap().value.iter().all(|v| *v == 5.0));
    // Part of the width off the image: only the lines on it are averaged.
    let g: Vec<f32> = (0..100).map(|i| (i / 10) as f32).collect();
    let r = ProfileRequest { width: 5, ..ProfileRequest::new([2.0, 0.5], [8.0, 0.5]) };
    let p = line_profile(&g, 10, 10, &Scale::pixels(), &r).unwrap();
    assert_eq!(p.lines_used[0], 3);
    assert!((p.value[0] - 1.0).abs() < 1e-9);
}

#[test]
fn degenerate_lines() {
    let d: Vec<f32> = (0..100).map(|i| i as f32).collect();
    let s = Scale::square(2.0, "nm");
    let p = line_profile(&d, 10, 10, &s, &ProfileRequest { width: 7, smooth: 2.0, ..ProfileRequest::new([3.5, 2.5], [3.5, 2.5]) }).unwrap();
    assert_eq!((p.value.as_slice(), p.length, p.angle_deg), (&[23.0][..], 0.0, None));
    let off = line_profile(&d, 10, 10, &s, &ProfileRequest::new([-3.0, 2.5], [-3.0, 2.5])).unwrap();
    assert!(off.value[0].is_nan());
    assert_eq!(off.lines_used, vec![0]);
    // Shorter than a pixel: two samples.
    assert_eq!(line_profile(&d, 10, 10, &s, &ProfileRequest::new([3.5, 2.5], [3.6, 2.5])).unwrap().value.len(), 2);
    assert!(line_profile(&d, 10, 10, &s, &ProfileRequest::new([f64::NAN, 2.5], [3.6, 2.5])).is_err());
    assert!(line_profile(&d, 10, 10, &s, &ProfileRequest::new([-1e12, 0.0], [1e12, 0.0])).is_err());
    assert!(line_profile(&d, 10, 9, &s, &ProfileRequest::new([0.0, 0.0], [1.0, 0.0])).is_err());
    assert!(line_profile(&d, 10, 10, &Scale::square(0.0, "nm"), &ProfileRequest::new([0.0, 0.0], [1.0, 0.0])).is_err());
}

#[test]
fn nan_pixels_do_not_spread() {
    let mut d = vec![4f32; 400];
    d[10 * 20 + 10] = f32::NAN;
    // Along the row of the NaN: only samples that touch it are lost.
    let p = line_profile(&d, 20, 20, &Scale::pixels(), &ProfileRequest::new([2.5, 10.5], [18.5, 10.5])).unwrap();
    assert_eq!(p.value.iter().filter(|v| v.is_nan()).count(), 1);
    // Averaged across a width, the other lines fill in.
    let r = ProfileRequest { width: 3, ..ProfileRequest::new([2.5, 10.5], [18.5, 10.5]) };
    let p = line_profile(&d, 20, 20, &Scale::pixels(), &r).unwrap();
    assert!(p.value.iter().all(|v| *v == 4.0));
    assert_eq!(p.lines_used[8], 2);
    // Smoothing keeps a blank blank, and leaves it out of its neighbours.
    let r = ProfileRequest { smooth: 2.0, ..ProfileRequest::new([2.5, 10.5], [18.5, 10.5]) };
    let p = line_profile(&d, 20, 20, &Scale::pixels(), &r).unwrap();
    assert!(p.value[8].is_nan());
    assert!(p.value.iter().filter(|v| !v.is_nan()).all(|v| (*v - 4.0).abs() < 1e-12));
}

#[test]
fn different_x_and_y_pixel_sizes() {
    let s = Scale { x: 2.0, y: 0.5, unit: "nm".into() };
    assert!((distance([0.0, 0.0], [3.0, 8.0], &s) - 7.2111).abs() < 1e-3);
    // 4 pixels across and 16 down are the same distance, so the line runs at 45 degrees.
    assert!((direction_deg([0.0, 0.0], [4.0, -16.0], &s).unwrap() - 45.0).abs() < 1e-9);
    assert!((angle_at([0.0, 0.0], [4.0, 0.0], [0.0, 4.0], &s).unwrap() - 90.0).abs() < 1e-9);
    assert!((angle_at([0.0, 0.0], [4.0, 16.0], [4.0, -16.0], &s).unwrap() - 90.0).abs() < 1e-9);
    assert!((angle_between_lines([[0.0, 0.0], [4.0, 16.0]], [[9.0, 9.0], [13.0, -7.0]], &s).unwrap() - 90.0).abs() < 1e-9);
    assert_eq!(direction_deg([1.0, 1.0], [1.0, 1.0], &s), None);
    assert_eq!(angle_at([1.0, 1.0], [1.0, 1.0], [2.0, 2.0], &s), None);
    // Across the line is at right angles in nm: on this ramp in y only, a horizontal line in
    // nm has its width along y, so the average is still the centre value.
    let d: Vec<f32> = (0..30).flat_map(|y| (0..30).map(move |_| y as f32)).collect();
    let r = ProfileRequest { width: 5, ..ProfileRequest::new([5.0, 15.5], [25.0, 15.5]) };
    let p = line_profile(&d, 30, 30, &s, &r).unwrap();
    assert!(p.value.iter().all(|v| (*v - 15.0).abs() < 1e-9));
    assert!((p.length - 40.0).abs() < 1e-9);
}

#[test]
fn scale_from_a_file() {
    let cal = |sx: f64, ux: &str, sy: f64, uy: &str| Calibration {
        x: Cal { scale: sx, offset: 0.0, unit: ux.into() },
        y: Cal { scale: sy, offset: 0.0, unit: uy.into() },
        frame: Cal::default(),
    };
    let s = Scale::from_calibration(&cal(4e-12, "m", 5e-12, "m"));
    assert!((s.x - 0.004).abs() < 1e-12 && (s.y - 0.005).abs() < 1e-12 && s.unit == "nm");
    assert_eq!(Scale::from_calibration(&cal(0.01, "nm", 0.02, "nm")), Scale { x: 0.01, y: 0.02, unit: "nm".into() });
    let s = Scale::from_calibration(&cal(1.0, "nm", 2.0, "Å"));
    assert!((s.y - 0.2).abs() < 1e-12 && s.unit == "nm");
    assert_eq!(Scale::from_calibration(&cal(1.0, "", 1.0, "")), Scale::pixels());
    assert_eq!(Scale::from_calibration(&cal(1.0, "nm", 1.0, "eV")), Scale::pixels());
    assert_eq!(Scale::from_calibration(&cal(0.0, "nm", 1.0, "nm")), Scale::pixels());
    assert!(!Scale::pixels().is_calibrated());
}

#[test]
fn statistics() {
    let (d, w, h) = test_image();
    let s = stats(&d, w, h, None).unwrap();
    let n = (w * h) as f64;
    let mean = d.iter().map(|v| *v as f64).sum::<f64>() / n;
    let var = d.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n;
    assert_eq!(s.count, (w * h) as u64);
    assert!((s.mean.unwrap() - mean).abs() < 1e-9 && (s.std.unwrap() - var.sqrt()).abs() < 1e-9);
    assert_eq!(s.min.unwrap() as f32, d.iter().cloned().fold(f32::INFINITY, f32::min));
    assert_eq!(s.max.unwrap() as f32, d.iter().cloned().fold(f32::NEG_INFINITY, f32::max));

    // A rectangle reaching past the image is cut to it.
    let v: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let r = stats(&v, 4, 3, Some(Rect { x0: 2, y0: 1, x1: 9, y1: 9 })).unwrap();
    assert_eq!((r.count, r.mean, r.min, r.max), (4, Some(8.5), Some(6.0), Some(11.0)));
    assert!((r.std.unwrap() - 2.0615528).abs() < 1e-6);

    // NaN and infinity are counted separately.
    let v = [1.0, f32::NAN, 3.0, f32::INFINITY];
    let r = stats(&v, 2, 2, None).unwrap();
    assert_eq!((r.count, r.skipped, r.mean, r.std), (2, 2, Some(2.0), Some(1.0)));
    // Nothing to count.
    let r = stats(&[f32::NAN; 4], 2, 2, None).unwrap();
    assert_eq!((r.count, r.skipped, r.mean), (0, 4, None));
    let r = stats(&v, 2, 2, Some(Rect { x0: 5, y0: 0, x1: 9, y1: 2 })).unwrap();
    assert_eq!((r.count, r.skipped, r.min), (0, 0, None));
    assert!(stats(&v, 3, 2, None).is_err());
}

#[test]
fn statistics_of_a_shape_count_only_the_pixels_inside() {
    let (d, w, h) = test_image();
    let r = Rect { x0: 5, y0: 6, x1: 40, y1: 30 };
    assert_eq!(stats_where(&d, w, h, r, &|_, _| true).unwrap(), stats(&d, w, h, Some(r)).unwrap());
    // Every other column: half the pixels, and the mean of exactly those.
    let st = stats_where(&d, w, h, r, &|x, _| x % 2 == 0).unwrap();
    assert_eq!(st.count, 17 * 24);
    let mut sum = 0.0;
    for y in 6..30 {
        for x in (6..40).step_by(2) {
            sum += d[y * w + x] as f64;
        }
    }
    assert!((st.mean.unwrap() - sum / st.count as f64).abs() < 1e-6);
}
