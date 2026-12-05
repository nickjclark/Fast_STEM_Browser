use super::*;

#[test]
fn the_fast_log2_is_within_1e_9_everywhere() {
    let mut x = 1e-300f64;
    while x < 1e300 {
        for k in 0..64 {
            let v = x * (1.0 + k as f64 / 64.0);
            let d = (log2_fast(v) - v.log2()).abs();
            assert!(d < 1e-9, "{v}: {} against {}", log2_fast(v), v.log2());
        }
        x *= 1.7;
    }
    assert_eq!(log2_fast(1.0), 0.0);
    assert!((log2_fast(0.5) + 1.0).abs() < 1e-15);
}

#[test]
fn gaussian_entropy_matches_the_formula_worked_out_directly() {
    let (w, h, r) = (23, 17, 3);
    let src: Vec<f32> = (0..w * h).map(|i| ((i * 7919 + i * i * 31) % 997) as f32).collect();
    let got = entropy_shaped(&src, w, h, r, Shape::Gaussian, 64, &Stop::never()).unwrap();
    let (l, u) = robust_range(&src);
    let f = 64.0 / (u - l);
    let side = 2 * r + 1;
    let sigma = side as f64 / 4.0;
    for y in 0..h {
        for x in 0..w {
            let mut wt = [0f64; 64];
            for dy in -(r as isize)..=r as isize {
                for dx in -(r as isize)..=r as isize {
                    let (sx, sy) = (reflect(x as isize + dx, w), reflect(y as isize + dy, h));
                    let b = (((src[sy * w + sx] - l) * f) as i32).clamp(0, 63) as usize;
                    wt[b] += (-((dx * dx + dy * dy) as f64) / (2.0 * sigma * sigma)).exp();
                }
            }
            let t: f64 = wt.iter().sum();
            let e: f64 = wt.iter().filter(|&&v| v > 0.0).map(|&v| -(v / t) * (v / t).log2()).sum();
            assert!((got[y * w + x] as f64 - e).abs() < 2e-6, "({x}, {y}): {} against {e}", got[y * w + x]);
        }
    }
}
