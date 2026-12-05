use super::*;

fn spot(fx: f64, fy: f64, ratio: f64) -> Peak {
    Peak { freq: [fx, fy], d: 1.0 / fx.hypot(fy), ratio, angle_deg: 0.0 }
}

#[test]
fn the_finest_strong_spot_sets_the_spacing() {
    // A hexagonal lattice's three lowest spots, a strong (1 1), a second order and a faint spot.
    let g = 3.0;
    let a = [g, 0.0];
    let b = [g * 0.5, g * 3f64.sqrt() / 2.0];
    let c = [b[0] - a[0], b[1] - a[1]];
    let spots = vec![
        spot(a[0], a[1], 900.0),
        spot(b[0], b[1], 850.0),
        spot(-c[0], -c[1], 800.0),
        spot(a[0] + b[0], a[1] + b[1], 300.0),
        spot(2.0 * a[0], 0.0, 250.0),
        spot(9.0, 1.0, 100.0),
    ];
    let (d, marked) = choose(&spots).unwrap();
    // The (1 1) spot is used: columns showing as dots give it.
    assert!((d - 1.0 / (g * 3f64.sqrt())).abs() < 1e-9, "{d}");
    assert_eq!(marked.iter().map(|m| m.1).collect::<Vec<_>>(), vec![true, true, true, true, false, false]);
    // Without a strong (1 1), the lowest spots decide.
    let (d, _) = choose(&[spots[0], spots[1], spots[2], spots[4]]).unwrap();
    assert!((d - 1.0 / g).abs() < 1e-9, "{d}");
    assert_eq!(auto_distance(10.0), 6);
    assert_eq!(auto_distance(2.0), 2);
}

#[test]
fn spacing_from_a_real_fft_of_a_lattice() {
    // Square lattice of soft atoms 12 px apart, with some noise.
    let n = 256;
    let mut seed = 12345u32;
    let data: Vec<f32> = (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f32, (i / n) as f32);
            let t = std::f32::consts::TAU / 12.0;
            let bump = |u: f32| (0.5 + 0.5 * (u * t).cos()).powi(4);
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            100.0 + 60.0 * bump(x) * bump(y) + 8.0 * ((seed >> 16) as f32 / 65536.0 - 0.5)
        })
        .collect();
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let s = fft_spacing(&data, &info, &Stop::never()).unwrap().unwrap();
    // The (1 0) spacing, or the (1 1) when that spot is strong too.
    assert!((s.px - 12.0).abs() < 0.3 || (s.px - 12.0 / 2f64.sqrt()).abs() < 0.3, "{}", s.px);
    let flat = flatten(&data, n, n, s.px, &Stop::never()).unwrap();
    let peaks = find(&flat, n, n, s.distance(), 0.25, &Stop::never()).unwrap();
    // One column per lattice site: 22 per side, at 0, 12, ... 252.
    assert!((400..=500).contains(&peaks.len()), "{}", peaks.len());
}

#[test]
fn the_threshold_works_whatever_the_background_level() {
    // Two rows of columns, one bright and one faint, on a large constant level.
    let (w, h) = (96, 48);
    let mut data = vec![10_000.0f32; w * h];
    for k in 0..8 {
        data[12 * w + 6 + 12 * k] += 100.0;
        data[36 * w + 6 + 12 * k] += 20.0;
    }
    let flat = flatten(&data, w, h, 12.0, &Stop::never()).unwrap();
    let c = Candidates::find(&flat, w, h, 6, &Stop::never()).unwrap();
    let (all, bright) = (c.above(0.05), c.above(0.5));
    assert!(all.len() >= 16, "{}", all.len());
    assert_eq!(bright.len(), 8);
    assert!(bright.iter().all(|p| p[0] == 12));
    // A higher threshold never keeps more.
    let mut last = usize::MAX;
    for t in 0..=10 {
        let n = c.above(t as f64 / 10.0).len();
        assert!(n <= last);
        last = n;
    }
}
