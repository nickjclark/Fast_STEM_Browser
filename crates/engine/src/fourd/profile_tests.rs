use super::*;

/// A 64 x 64 pattern: a bright disc of radius 8 at (30, 34), a ring of 5 from 20 to 24 px, and
/// on the right half of the ring (angles within 90 degrees of 0) 3 more.
fn synthetic() -> Vec<f32> {
    (0..64 * 64)
        .map(|i| {
            let (x, y) = ((i % 64) as f64 + 0.5 - 30.0, (i / 64) as f64 + 0.5 - 34.0);
            let r = x.hypot(y);
            if r < 8.0 {
                100.0
            } else if (20.0..24.0).contains(&r) {
                if x > 0.0 { 8.0 } else { 5.0 }
            } else {
                1.0
            }
        })
        .collect()
}

#[test]
fn the_radial_profile_finds_the_disc_and_the_ring() {
    let p = polar(&synthetic(), [64, 64], 1.0, [30.0, 34.0], None);
    let r = p.radial_profile(None);
    assert_eq!(r[3], Some(100.0));
    assert_eq!(r[14], Some(1.0));
    // The ring: half at 8, half at 5.
    assert!((r[22].unwrap() - 6.5).abs() < 0.3, "{:?}", r[22]);
    // Over the right half only: 8.
    let right = p.radial_profile(Some((0.0, 80.0)));
    assert!((right[22].unwrap() - 8.0).abs() < 1e-9);
    assert!(p.radius_of(22) == 22.5);
}

#[test]
fn the_angle_profile_follows_the_band_and_the_scale() {
    let pat = synthetic();
    let p = polar(&pat, [64, 64], 1.0, [30.0, 34.0], None);
    let a = p.angle_profile(Some((20.5, 23.5)));
    assert_eq!(a.len(), ANGLES);
    // Right of the centre (0 degrees) 8, left (180) 5. A degree this near the centre holds a
    // pixel or two, and some none.
    let all = |r: std::ops::Range<usize>| a[r].iter().flatten().copied().collect::<Vec<f64>>();
    let (right, left) = (all(0..30), all(160..200));
    assert!(right.len() > 10 && right.iter().all(|v| *v == 8.0), "{right:?}");
    assert!(left.len() > 10 && left.iter().all(|v| *v == 5.0), "{left:?}");
    // Binned 2 x 2: the same pattern on half the pixels, each 2 full pixels wide, gives the
    // same profile at the same distances.
    let binned: Vec<f32> = (0..32 * 32).map(|i| {
        let (x, y) = (i % 32, i / 32);
        [(0, 0), (1, 0), (0, 1), (1, 1)].iter().map(|(a, b)| pat[(2 * y + b) * 64 + 2 * x + a]).sum::<f32>() / 4.0
    }).collect();
    let q = polar(&binned, [32, 32], 2.0, [30.0, 34.0], None);
    let r = q.radial_profile(None);
    assert_eq!(q.ring, 2.0);
    assert_eq!(r[1], Some(100.0));
    // Masked pixels are left out: the disc masked, its rings are empty.
    let mask: Vec<bool> = (0..64 * 64).map(|i| ((i % 64) as f64 + 0.5 - 30.0).hypot((i / 64) as f64 + 0.5 - 34.0) < 8.0).collect();
    let m = polar(&pat, [64, 64], 1.0, [30.0, 34.0], Some(&mask));
    assert_eq!(m.radial_profile(None)[2], None);
}
