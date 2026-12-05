use super::*;

fn harmonic(order: u32, usable: bool, h: usize, z: impl Fn(usize) -> Z) -> Harmonic {
    Harmonic {
        order,
        hz: 50.0 * order as f64,
        measured_hz: None,
        amp_px: 0.0,
        score: 9.0,
        usable,
        why: None,
        amp_v_px: 0.0,
        score_v: 0.0,
        usable_v: false,
        zx: (0..h).map(z).collect(),
        zy: vec![],
    }
}

fn measured(sync: bool) -> Measured {
    let (w, h) = (256, 200);
    let timing = Timing { dwell_s: 2e-5, line_s: 256.0 * 2e-5 + 3e-4, sync, mains_hz: 50.0 };
    let harmonics = vec![
        harmonic(1, true, h, |y| (0.4 + y as f64 * 1e-3, -0.2)),
        harmonic(2, true, h, |_| (0.1, 0.15)),
        harmonic(3, false, h, |_| (5.0, 5.0)),
    ];
    Measured { harmonics, timing, w, h, lattice_peaks: 0 }
}

#[test]
fn the_curve_is_the_shift_the_correction_uses() {
    for sync in [false, true] {
        let m = measured(sync);
        let c = m.wobble_curve(4001).unwrap();
        assert_eq!(c.parts.len(), 2, "a harmonic that isn't corrected is left out");
        let field = displacement_field(&m, 1.0, false);
        // Along the middle line the curve must match the shift applied to each pixel.
        let y = m.h / 2;
        for x in (0..m.w).step_by(17) {
            let ms = (x as f64 * m.timing.dwell_s * 1e3) as f32;
            let i = c.ms.partition_point(|t| *t < ms).min(c.ms.len() - 1);
            let dt = (c.ms[i] - ms).abs() as f64 * 1e-3;
            // The curve's samples are this far from the pixel's time; the slope is at most
            // the amplitude times the angular frequency.
            let tolerance = dt * TAU * 100.0 * 2.0 + 1e-3;
            assert!(((c.total[i] - field[y * m.w + x]) as f64).abs() < tolerance, "sync {sync}, x {x}: {} against {}", c.total[i], field[y * m.w + x]);
        }
    }
}

#[test]
fn the_total_adds_up_the_harmonics() {
    let c = measured(false).wobble_curve(50).unwrap();
    for i in 0..50 {
        assert!((c.total[i] - c.parts[0].1[i] - c.parts[1].1[i]).abs() < 1e-5);
    }
    assert!(c.ms[0] == 0.0 && (c.ms[49] - 60.0).abs() < 1e-3, "three cycles of 50 Hz");
}

#[test]
fn nothing_corrected_gives_no_curve() {
    let mut m = measured(false);
    m.harmonics.iter_mut().for_each(|g| g.usable = false);
    assert!(m.wobble_curve(50).is_none());
    assert!(m.size_along_scan(50).is_empty());
}

#[test]
fn the_size_along_the_scan_follows_each_line() {
    let m = measured(false);
    let s = m.size_along_scan(1000);
    assert_eq!(s.len(), 2);
    let (hz, line) = &s[0];
    assert_eq!((*hz, line.len()), (50.0, 200));
    let want = 2.0 * (0.4f64 + 120.0 * 1e-3).hypot(0.2);
    assert!((line[120][1] as f64 - want).abs() < 1e-5);
    assert!(m.size_along_scan(50)[0].1.len() <= 51);
}
