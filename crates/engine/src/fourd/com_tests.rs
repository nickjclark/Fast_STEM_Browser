use super::*;

/// A smooth phase on a 48 x 64 grid, and its gradient.
fn phase() -> (Vec<f32>, Vec<f32>, Vec<f32>, [usize; 2]) {
    let scan = [48, 64];
    let f = |r: f32, c: f32| (c * 0.13).sin() * 3.0 + (r * 0.09).cos() * 2.0 + ((r - 24.0).powi(2) + (c - 30.0).powi(2)) * -0.002;
    let mut p = Vec::new();
    let (mut gx, mut gy) = (Vec::new(), Vec::new());
    for r in 0..48 {
        for c in 0..64 {
            let (rf, cf) = (r as f32, c as f32);
            p.push(f(rf, cf));
            gx.push((f(rf, cf + 0.01) - f(rf, cf - 0.01)) / 0.02);
            gy.push((f(rf + 0.01, cf) - f(rf - 0.01, cf)) / 0.02);
        }
    }
    (p, gx, gy, scan)
}

#[test]
fn dpc_reads_which_way_the_counts_lean() {
    // Two scan positions of 4 x 4 patterns: the first with its counts on the right half,
    // the second spread evenly.
    let n = 2;
    let mut data = vec![0f32; 16 * n];
    for p in 0..16 {
        data[p * n] = if p % 4 >= 2 { 2.0 } else { 0.0 };
        data[p * n + 1] = 1.0;
    }
    let held = Held::from_f32([1, 2], [4, 4], data);
    let region = Detector::ring([4, 4], 2.0, 2.0, 0.0, 3.0);
    let d = dpc(&held, &region, [2.0, 2.0]);
    // All on the right against half each side: +1 and 0, less their mean.
    assert!((d.x[0] - 0.5).abs() < 1e-6 && (d.x[1] + 0.5).abs() < 1e-6, "{:?}", d.x);
    assert!(d.y.iter().all(|v| v.abs() < 1e-6));
}

#[test]
fn a_gradient_integrates_back_to_its_phase() {
    let (p, gx, gy, scan) = phase();
    let got = integrate(&gx, &gy, scan);
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let (mp, mg) = (mean(&p), mean(&got));
    // Away from the edges, the same phase up to a constant.
    let mut worst = 0f32;
    for r in 4..44 {
        for c in 4..60 {
            let i = r * 64 + c;
            worst = worst.max(((got[i] - mg) - (p[i] - mp)).abs());
        }
    }
    let span = p.iter().fold(f32::MIN, |a, v| a.max(*v)) - p.iter().fold(f32::MAX, |a, v| a.min(*v));
    assert!(worst < 0.05 * span, "{worst} of {span}");
}

/// The search `best_turn` replaced: whole degrees, then tenths about the best.
fn searched_turn(x: &[f32], y: &[f32], scan: [usize; 2]) -> (f64, bool) {
    let at = |deg: f64, flip: bool| {
        let (a, b) = turned(x, y, deg, flip);
        curl(&a, &b, scan)
    };
    let mut best = (f64::INFINITY, 0.0, false);
    for flip in [false, true] {
        for d in 0..180 {
            let v = at(d as f64, flip);
            if v < best.0 {
                best = (v, d as f64, flip);
            }
        }
    }
    let (_, d0, flip) = best;
    for t in -10..=10 {
        let d = d0 + t as f64 * 0.1;
        let v = at(d, flip);
        if v < best.0 {
            best = (v, d, flip);
        }
    }
    (best.1.rem_euclid(180.0), best.2)
}

#[test]
fn the_turn_worked_out_at_once_is_the_one_the_search_found() {
    let (_, gx, gy, scan) = phase();
    // Several turns, mirrored or not, and some noise.
    for (k, deg) in [0.0f64, 12.5, 47.0, 90.0, 133.3, 171.0].into_iter().enumerate() {
        for mirror in [false, true] {
            let (s, c) = (deg.to_radians().sin() as f32, deg.to_radians().cos() as f32);
            let noise = |i: usize| (((i * 7919 + k * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.02;
            let (tx, ty): (Vec<f32>, Vec<f32>) = gx
                .iter()
                .zip(&gy)
                .enumerate()
                .map(|(i, (a, b))| (c * a - s * b + noise(i), s * a + c * b + noise(i + 1)))
                .map(|(a, b)| if mirror { (b, a) } else { (a, b) })
                .unzip();
            let (d1, f1) = best_turn(&tx, &ty, scan);
            let (d2, f2) = searched_turn(&tx, &ty, scan);
            let apart = (d1 - d2).rem_euclid(180.0).min((d2 - d1).rem_euclid(180.0));
            assert!(f1 == f2 && apart < 0.06, "turned {deg}, mirrored {mirror}: {d1} {f1} against {d2} {f2}");
            // And never more curl than the search's.
            let (a1, b1) = turned(&tx, &ty, d1, f1);
            let (a2, b2) = turned(&tx, &ty, d2, f2);
            assert!(curl(&a1, &b1, scan) <= curl(&a2, &b2, scan) * (1.0 + 1e-6) + 1e-9);
        }
    }
    // Too small a scan, or no field: no turn.
    assert_eq!(best_turn(&[0.0; 4], &[0.0; 4], [2, 2]), (0.0, false));
    assert_eq!(best_turn(&vec![0.0; 64], &vec![0.0; 64], [8, 8]), (0.0, false));
}

#[test]
fn the_half_turn_is_the_one_whose_integral_agrees_with_the_dark_field() {
    // Positive bumps (atoms) on a 64 x 64 grid: the field their gradient, the dark field the
    // bumps blurred, with a little noise.
    let scan = [64usize, 64usize];
    let atoms: Vec<(f32, f32)> = (0..40).map(|i| (((i * 37) % 61) as f32 + 1.5, ((i * 53) % 59) as f32 + 2.5)).collect();
    let v = |r: f32, c: f32, s: f32| atoms.iter().map(|(ar, ac)| (-((r - ar).powi(2) + (c - ac).powi(2)) / (2.0 * s * s)).exp()).sum::<f32>();
    let (mut gx, mut gy, mut dark) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..64 {
        for c in 0..64 {
            let (rf, cf) = (r as f32, c as f32);
            gx.push((v(rf, cf + 0.01, 1.5) - v(rf, cf - 0.01, 1.5)) / 0.02);
            gy.push((v(rf + 0.01, cf, 1.5) - v(rf - 0.01, cf, 1.5)) / 0.02);
            dark.push(0.02 + 0.01 * v(rf, cf, 2.0) + (((r * 7919 + c * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.004);
        }
    }
    let undark: Vec<f32> = dark.iter().map(|d| -d).collect();
    for deg in [0.0f64, 40.0, 135.0, 250.0, 330.0] {
        for mirror in [false, true] {
            // What the detector sees: the field turned by -deg, then swapped if mirrored.
            let (s, c) = ((-deg).to_radians().sin() as f32, (-deg).to_radians().cos() as f32);
            let (tx, ty): (Vec<f32>, Vec<f32>) = gx.iter().zip(&gy).map(|(a, b)| (c * a - s * b, s * a + c * b)).map(|(a, b)| if mirror { (b, a) } else { (a, b) }).unzip();
            let right = half_turn(&tx, &ty, &dark, scan, (deg, mirror));
            let wrong = half_turn(&tx, &ty, &dark, scan, (deg + 180.0, mirror));
            assert!(right > HALF_SURE && wrong < -HALF_SURE, "{deg} {mirror}: {right} {wrong}");
            // A dark field the other way round says the other half.
            assert!(half_turn(&tx, &ty, &undark, scan, (deg, mirror)) < -HALF_SURE);
        }
    }
    // Nothing to go on: not sure.
    let flat = vec![0.02f32; 64 * 64];
    assert_eq!(half_turn(&gx, &gy, &flat, scan, (0.0, false)), 0.0);
}

#[test]
fn the_turn_with_least_curl_undoes_the_microscopes() {
    let (_, gx, gy, scan) = phase();
    // The detector sees the field turned by -35 degrees and mirrored.
    let (s, c) = ((-35f64).to_radians().sin() as f32, (-35f64).to_radians().cos() as f32);
    let (tx, ty): (Vec<f32>, Vec<f32>) = gx.iter().zip(&gy).map(|(a, b)| (c * a - s * b, s * a + c * b)).map(|(a, b)| (b, a)).unzip();
    let (deg, flip) = best_turn(&tx, &ty, scan);
    assert!(flip);
    // Undoing it: swap back, then turn by +35 (or 215, the same up to sign).
    assert!((deg - 35.0).abs() < 0.6, "{deg}");
    let (bx, by) = turned(&tx, &ty, deg, flip);
    assert!(curl(&bx, &by, scan) < 0.05 * curl(&tx, &ty, scan).max(1e-6));
}
