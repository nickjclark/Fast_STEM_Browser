use super::*;

const WS2: f64 = 0.3153;

fn rotated(v: [f64; 2], deg: f64) -> [f64; 2] {
    let (s, c) = deg.to_radians().sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

/// Reciprocal basis of a hexagonal lattice of side `a`, turned by `deg`.
fn hex(a: f64, deg: f64) -> Basis {
    let g = 2.0 / (3f64.sqrt() * a);
    [rotated([g, 0.0], deg), rotated([g, 0.0], deg + 60.0)]
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-12), self.next());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// An image made of each lattice's reflections up to `order`, with random phases, plus noise.
fn image(w: usize, h: usize, s: [f64; 2], lattices: &[(Basis, LatticeKind, f64)], order: i32, noise: f64, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed | 1);
    let mut waves: Vec<([f64; 2], f64, f64)> = Vec::new();
    for (g, kind, amp) in lattices {
        for hh in 0..=order {
            for k in -order..=order {
                if (hh == 0 && k <= 0) || order_of(*kind, hh, k) > order {
                    continue;
                }
                let q = point(g, hh, k);
                let fall = (-(len(q) / len(g[0])).powi(2) * 0.08).exp();
                waves.push((q, amp * fall, rng.next() * std::f64::consts::TAU));
            }
        }
    }
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let (px, py) = ((x as f64 + 0.5) * s[0], (y as f64 + 0.5) * s[1]);
            let mut v = 100.0;
            for (q, a, ph) in &waves {
                v += a * (std::f64::consts::TAU * (q[0] * px + q[1] * py) + ph).cos();
            }
            *o = v as f32;
        }
    });
    if noise > 0.0 {
        for o in out.iter_mut() {
            *o += (noise * rng.gauss()) as f32;
        }
    }
    out
}

fn map_of(d: &[f32], w: usize, h: usize, s: [f64; 2]) -> FftMap {
    FftMap::from_image(d, w, h, &Scale { x: s[0], y: s[1], unit: "nm".into() }, FftOptions::default(), &Stop::never()).unwrap()
}

fn one(kind: LatticeKind, spots: Vec<[f64; 2]>) -> Seed {
    Seed::new(kind, spots)
}

#[test]
fn a_click_snaps_to_the_spot_between_pixels() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 13.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 2, 0.5, 5);
    let m = map_of(&d, w, h, s);
    let off = [g[1][0] + 0.15, g[1][1] - 0.1];
    let p = m.snap(off, 3.0, 3.0).unwrap();
    assert!((p.freq[0] - g[1][0]).hypot(p.freq[1] - g[1][1]) < 0.01, "{p:?}");
    // Nothing but noise in reach, and never the centre.
    assert!(m.snap([0.5 * (g[0][0] + g[1][0]) * 0.7, 0.0], 0.8, 10.0).is_none());
    assert!(m.snap([0.0, 0.0], 1.0, 3.0).is_none());
}

#[test]
fn lattices_are_found_without_a_starting_spot() {
    // Two twisted lattices.
    let (w, h, s) = (640, 640, [0.02, 0.02]);
    let (ga, gb) = (hex(WS2, 11.0), hex(WS2, 18.3));
    let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 7.0)], 3, 0.5, 31);
    let m = map_of(&d, w, h, s);
    let t = std::time::Instant::now();
    let found = find_lattices(&m, 2);
    println!("two lattices: {} found in {:.0} ms", found.len(), t.elapsed().as_secs_f64() * 1e3);
    assert_eq!(found.len(), 2);
    for f in &found {
        assert!((f.cell.a - WS2).abs() < 3e-4, "{:?}", f.cell);
    }
    let tw = twist(&found[0], &found[1]);
    assert!((tw.angle_deg - 7.3).abs() < 0.1, "{tw:?}");
    // One lattice: one found.
    let d = image(512, 512, s, &[(hex(WS2, 4.0), LatticeKind::Hexagonal, 10.0)], 3, 0.5, 7);
    let found = find_lattices(&map_of(&d, 512, 512, s), 2);
    assert_eq!(found.len(), 1, "{:?}", found.iter().map(|f| f.cell).collect::<Vec<_>>());
    // A rectangular lattice is found as one.
    let g: Basis = [[1.0 / 0.4, 0.0], [0.0, 1.0 / 0.55]];
    let d = image(512, 512, s, &[(g, LatticeKind::Rectangular, 10.0)], 3, 0.5, 9);
    let found = find_lattices(&map_of(&d, 512, 512, s), 1);
    assert_eq!(found.len(), 1);
    assert!((found[0].cell.a - 0.4).abs() < 2e-3 || (found[0].cell.b - 0.4).abs() < 2e-3, "{:?}", found[0].cell);
    // Noise alone: nothing.
    let d = image(512, 512, s, &[], 0, 1.0, 3);
    assert!(find_lattices(&map_of(&d, 512, 512, s), 2).is_empty());
        // Two twisted lattices.
    {
        let (w, h, s) = (640, 640, [0.02, 0.02]);
        let (ga, gb) = (hex(WS2, 11.0), hex(WS2, 18.3));
        let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 7.0)], 3, 0.5, 31);
        let m = map_of(&d, w, h, s);
        let seeds = [one(LatticeKind::Hexagonal, vec![ga[0]]), one(LatticeKind::Hexagonal, vec![gb[0]])];
        let r = fit_lattices(&m, &seeds, &FitOptions::default());
        let (a, b) = (r.fits[0].as_ref().unwrap(), r.fits[1].as_ref().unwrap());
        for f in [a, b] {
            assert!((f.cell.a - WS2).abs() < 3e-4, "{:?}", f.cell);
            assert!(f.quality.used >= 9, "{:?}", f.quality);
        }
        // Each lattice's (1 0) is its own spot.
        let spot = |f: &LatticeFit| f.reflections.iter().find(|x| (x.h, x.k) == (1, 0)).unwrap().measured.unwrap();
        let (pa, pb) = (spot(a), spot(b));
        assert!((pa[0] - ga[0][0]).hypot(pa[1] - ga[0][1]) < 0.02);
        assert!((pb[0] - gb[0][0]).hypot(pb[1] - gb[0][1]) < 0.02);
        let (i, j, t) = r.twists[0];
        assert_eq!((i, j), (0, 1));
        assert!((t.angle_deg - 7.3).abs() < 0.05, "{t:?}");
        // y runs down the image, so a turn of +7.3 in array terms is clockwise on screen.
        assert!((t.signed_deg + 7.3).abs() < 0.05, "{t:?}");
        assert!(t.err_deg < 0.1 && t.period_deg == 60.0, "{t:?}");

    }
}

#[test]
fn a_lattices_spots_go_out_by_shells() {
    let g = hex(WS2, 0.0);
    let one = lattice_spots(LatticeKind::Hexagonal, g, 1, [100.0, 100.0]);
    assert_eq!(one.len(), 3, "one of each mirror pair of the six");
    assert_eq!(lattice_spots(LatticeKind::Hexagonal, g, 2, [100.0, 100.0]).len(), 9);
    assert_eq!(lattice_spots(LatticeKind::Rectangular, [[1.0, 0.0], [0.0, 2.0]], 1, [100.0, 100.0]).len(), 4);
    // Cut off at the edge of the FFT.
    assert!(lattice_spots(LatticeKind::Hexagonal, g, 3, [4.0, 4.0]).iter().all(|(_, _, q)| q[0].abs() < 4.0 && q[1].abs() < 4.0));
}

#[test]
fn the_moire_of_two_twisted_lattices() {
    let (a, b) = (hex(WS2, 10.0), hex(WS2, 12.0));
    let m = moire(a, b);
    // Two equal lattices twisted by theta give a moire of period a / (2 sin(theta / 2)).
    let want = WS2 / (2.0 * (1f64.to_radians()).sin());
    let side = 2.0 / (3f64.sqrt() * len(m[0]));
    assert!((side - want).abs() / want < 1e-6, "{side} {want}");
    assert!((between(m[0], m[1]) - 60.0).abs() < 1e-6);
    // However b's basis is labelled.
    let b2 = [[-b[1][0], -b[1][1]], [b[0][0] - b[1][0], b[0][1] - b[1][1]]];
    let m2 = moire(a, b2);
    assert!((len(m2[0]) - len(m[0])).abs() < 1e-9);
}

#[test]
fn hexagonal_lattice_with_known_spacing() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 17.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 11);
    let f = fit_lattice(&map_of(&d, w, h, s), &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
    assert!((f.cell.a - WS2).abs() < 2e-4 && (f.cell.b - WS2).abs() < 2e-4, "{:?}", f.cell);
    assert!((f.cell.gamma_deg - 120.0).abs() < 0.1, "{:?}", f.cell);
    assert_eq!(f.quality.verdict, Verdict::Good, "{:?}", f.quality);
    assert!(f.quality.used >= 9, "{:?}", f.quality);
    // Labels: the right spot gets the right (h k) and spacing.
    let r = f.reflections.iter().find(|r| (r.h, r.k) == (1, 1)).unwrap();
    assert_eq!(r.status, SpotStatus::Used);
    assert!((r.d - WS2 / 2.0).abs() < 2e-4);
    let m = r.measured.unwrap();
    let want = point(&g, 1, 1);
    assert!((m[0] - want[0]).hypot(m[1] - want[1]) < 0.01);
    let r10 = f.reflections.iter().find(|r| (r.h, r.k) == (1, 0)).unwrap();
    assert!((r10.d - WS2 * 3f64.sqrt() / 2.0).abs() < 3e-4);
    assert!((f.orientation_deg - (-17f64).rem_euclid(60.0)).abs() < 0.05, "{}", f.orientation_deg);
}

#[test]
fn a_rough_start_still_finds_the_right_spots() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 8.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 4, 0.5, 5);
    let m = map_of(&d, w, h, s);
    for (scale, turn) in [(1.03, 0.0), (0.97, 0.0), (1.0, 2.0), (1.0, -2.0), (1.02, 1.2)] {
        let start = rotated([g[0][0] * scale, g[0][1] * scale], turn);
        let f = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![start]), &FitOptions::default()).unwrap();
        assert!((f.cell.a - WS2).abs() < 3e-4, "{scale} {turn}: {:?}", f.cell);
        assert!(f.quality.used >= 12, "{scale} {turn}: {:?}", f.quality);
    }
}

#[test]
fn rectangular_and_oblique_lattices() {
    let (w, h, s) = (480, 512, [0.025, 0.025]);
    let (a, b) = (0.41, 0.57);
    let g = [rotated([1.0 / a, 0.0], 23.0), rotated([0.0, 1.0 / b], 23.0)];
    let d = image(w, h, s, &[(g, LatticeKind::Rectangular, 10.0)], 3, 0.5, 3);
    let m = map_of(&d, w, h, s);
    let f = fit_lattice(&m, &one(LatticeKind::Rectangular, vec![g[0], g[1]]), &FitOptions::default()).unwrap();
    assert!((f.cell.a - a).abs() < 5e-4 && (f.cell.b - b).abs() < 5e-4, "{:?}", f.cell);
    assert!((f.cell.gamma_deg - 90.0).abs() < 0.15);
    let c = fit_lattice(&m, &one(LatticeKind::Rectangular, vec![g[0], g[1]]), &FitOptions { constrain: true, ..Default::default() }).unwrap();
    assert!(c.constrained && (c.cell.gamma_deg - 90.0).abs() < 1e-6, "{:?}", c.cell);

    let g = [rotated([2.6, 0.0], 5.0), rotated([1.1, 2.1], 5.0)];
    let d = image(w, h, s, &[(g, LatticeKind::Oblique, 10.0)], 3, 0.5, 9);
    let m = map_of(&d, w, h, s);
    let f = fit_lattice(&m, &one(LatticeKind::Oblique, vec![g[0], g[1]]), &FitOptions::default()).unwrap();
    // The fit reports the shortest equivalent basis.
    let [ta, tb, tg] = cell_values(&reduce(g[0], g[1]));
    assert!((f.cell.a - ta).abs() < 1e-3 && (f.cell.b - tb).abs() < 1e-3 && (f.cell.gamma_deg - tg).abs() < 0.2, "{:?} vs {ta} {tb} {tg}", f.cell);
}

#[test]
fn distortion_is_measured_and_a_perfect_hexagon_shows_none() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 12.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.3, 21);
    let f = fit_lattice(&map_of(&d, w, h, s), &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
    let p = f.departure.unwrap();
    assert!(p.anisotropy_percent < 0.15, "{p:?}");

    // Stretch reciprocal space by 2% along x.
    let t = |v: [f64; 2]| [v[0] * 1.02, v[1]];
    let bent = [t(g[0]), t(g[1])];
    let d = image(w, h, s, &[(bent, LatticeKind::Oblique, 10.0)], 3, 0.3, 21);
    let m = map_of(&d, w, h, s);
    let f = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![bent[0]]), &FitOptions::default()).unwrap();
    let q = f.departure.unwrap();
    assert!((q.anisotropy_percent - 2.0).abs() < 0.2, "{q:?}");
    assert!(q.axis_deg < 8.0 || q.axis_deg > 172.0, "{q:?}");
    assert!(q.rms_px_if_perfect > 3.0 * f.quality.rms_px, "{q:?} {:?}", f.quality);
    // Forced to be perfect, it is a worse fit, and it says so.
    let c = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![bent[0]]), &FitOptions { constrain: true, ..Default::default() }).unwrap();
    assert!((c.cell.a - c.cell.b).abs() < 1e-9 && (c.cell.gamma_deg - 120.0).abs() < 1e-6);
    assert!(c.quality.rms_px > 3.0 * f.quality.rms_px);
}

#[test]
fn stated_uncertainty_is_realistic_under_noise() {
    let (w, h, s) = (384, 384, [0.02, 0.02]);
    let g = hex(WS2, 27.0);
    let mut z = Vec::new();
    for seed in 0..12u64 {
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 3.0)], 3, 6.0, 1000 + seed * 77);
        let m = map_of(&d, w, h, s);
        let Ok(f) = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()) else { continue };
        z.push((f.cell.a - WS2) / f.cell.a_err);
    }
    assert!(z.len() >= 10, "{z:?}");
    // A few standard errors at most, for every noise pattern.
    assert!(z.iter().all(|v| v.abs() < 4.0), "{z:?}");
    // And not hopelessly cautious either.
    let rms = (z.iter().map(|v| v * v).sum::<f64>() / z.len() as f64).sqrt();
    assert!(rms > 0.15, "{rms} {z:?}");
}

#[test]
fn a_small_twist_with_overlapping_low_orders() {
    // At 1.7 degrees the first-order spots overlap and the higher orders are resolved.
    let (w, h, s) = (1024, 1024, [0.0123, 0.0123]);
    let (ga, gb) = (hex(WS2, 20.0), hex(WS2, 21.7));
    let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 9.0)], 4, 0.5, 131);
    let m = map_of(&d, w, h, s);
    let seeds = [
        Seed::indexed(LatticeKind::Hexagonal, (point(&ga, 2, -1), (2, -1)), (point(&ga, 1, 1), (1, 1))),
        Seed::indexed(LatticeKind::Hexagonal, (point(&gb, 2, -1), (2, -1)), (point(&gb, 1, 1), (1, 1))),
    ];
    let r = fit_lattices(&m, &seeds, &FitOptions::default());
    let (a, b) = (r.fits[0].as_ref().unwrap(), r.fits[1].as_ref().unwrap());
    assert!(a.reflections.iter().any(|x| (x.h, x.k) == (1, 0) && x.status == SpotStatus::Shared), "{:?}", a.quality);
    for f in [a, b] {
        assert!((f.cell.a - WS2).abs() < 3e-4 && (f.cell.b - WS2).abs() < 3e-4, "{:?}", f.cell);
    }
    assert!((r.twists[0].2.angle_deg - 1.7).abs() < 0.03, "{:?}", r.twists);
}

#[test]
fn a_shared_distortion_does_not_change_the_twist() {
    let (w, h, s) = (800, 800, [0.0123, 0.0123]);
    let bend = |v: [f64; 2]| [1.03 * v[0] + 0.012 * v[1], 0.985 * v[1]];
    let warp = |g: Basis| [bend(g[0]), bend(g[1])];
    let (ga, gb) = (warp(hex(WS2, 10.0)), warp(hex(WS2, 17.3)));
    let d = image(w, h, s, &[(ga, LatticeKind::Oblique, 10.0), (gb, LatticeKind::Oblique, 8.0)], 3, 0.4, 151);
    let m = map_of(&d, w, h, s);
    let r = fit_lattices(&m, &[one(LatticeKind::Hexagonal, vec![ga[0]]), one(LatticeKind::Hexagonal, vec![gb[0]])], &FitOptions::default());
    assert!(r.fits.iter().all(|f| f.is_ok()), "{:?}", r.fits.iter().map(|f| f.as_ref().err().map(|e| e.reason.clone())).collect::<Vec<_>>());
    let t = r.twists[0].2;
    assert!((t.angle_deg - 7.3).abs() < 0.03, "{t:?}");
    // The direct difference of directions is measurably off under this distortion.
    let (a, b) = (r.fits[0].as_ref().unwrap(), r.fits[1].as_ref().unwrap());
    let naive = (b.orientation_deg - a.orientation_deg).abs();
    assert!((naive - 7.3).abs() > (t.angle_deg - 7.3).abs(), "{naive} against {t:?}");
}

#[test]
fn rotation_between_bases() {
    let a = hex(WS2, 11.0);
    for turn in [-25.0, -7.3, 0.0, 1.5, 29.0] {
        let b = hex(WS2, 11.0 + turn);
        assert!((rotation_between(&a, &b).unwrap() - turn).abs() < 1e-6, "{turn}");
        assert!((smallest_rotation(LatticeKind::Hexagonal, &a, &hex(WS2, 11.0 + turn + 120.0)).unwrap() - turn).abs() < 1e-6, "{turn}");
    }
    // Described with the opposite hand, it is the same lattice.
    let b = hex(WS2, 16.0);
    let flipped = [b[1], b[0]];
    assert!((smallest_rotation(LatticeKind::Hexagonal, &a, &flipped).unwrap() - 5.0).abs() < 1e-6);
}

#[test]
fn equal_area_spacing_ignores_a_stretch_and_squeeze() {
    let g = hex(WS2, 9.0);
    assert!((equal_area_a(&g) - WS2).abs() < 1e-9);
    let bent = [[g[0][0] * 1.02, g[0][1] / 1.02], [g[1][0] * 1.02, g[1][1] / 1.02]];
    assert!((equal_area_a(&bent) - WS2).abs() < 1e-9);
}

#[test]
fn a_twist_is_no_better_than_its_fits() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 5.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 141);
    let m = map_of(&d, w, h, s);
    let good = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
    let mut poor = good.clone();
    poor.quality.verdict = Verdict::Poor;
    assert_eq!(twist(&good, &good).verdict, Verdict::Good);
    assert_eq!(twist(&good, &poor).verdict, Verdict::Poor);
}

#[test]
fn twist_is_modulo_the_symmetry() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let (ga, gb) = (hex(WS2, 4.0), hex(WS2, 4.0 + 60.0 + 9.0));
    let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 8.0)], 2, 0.3, 41);
    let r = fit_lattices(&map_of(&d, w, h, s), &[one(LatticeKind::Hexagonal, vec![ga[0]]), one(LatticeKind::Hexagonal, vec![gb[0]])], &FitOptions::default());
    assert!(r.fits.iter().all(|f| f.is_ok()));
    assert!((r.twists[0].2.angle_deg - 9.0).abs() < 0.1, "{:?}", r.twists);
}

#[test]
fn shared_spots_are_flagged_and_left_out() {
    // At 21.79 degrees, (2 1) of one lattice lies on (1 2) of the other.
    let (w, h, s) = (640, 640, [0.02, 0.02]);
    let angle = (13.0f64 / 14.0).acos().to_degrees();
    let (ga, gb) = (hex(WS2, 3.0), hex(WS2, 3.0 - angle));
    let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 10.0)], 3, 0.3, 51);
    let r = fit_lattices(&map_of(&d, w, h, s), &[one(LatticeKind::Hexagonal, vec![ga[0]]), one(LatticeKind::Hexagonal, vec![gb[0]])], &FitOptions::default());
    let (a, b) = (r.fits[0].as_ref().unwrap(), r.fits[1].as_ref().unwrap());
    let shared: Vec<_> = a.reflections.iter().filter(|x| x.status == SpotStatus::Shared).collect();
    assert!(!shared.is_empty(), "{:?}", a.quality);
    assert!(shared.iter().all(|x| x.shared_with == vec![1]));
    assert!(b.reflections.iter().any(|x| x.status == SpotStatus::Shared && x.shared_with == vec![0]));
    assert!(a.quality.notes.iter().any(|n| n.contains("coincide")));
    assert!((a.cell.a - WS2).abs() < 3e-4 && (b.cell.a - WS2).abs() < 3e-4);
    assert!((r.twists[0].2.angle_deg - angle).abs() < 0.08, "{:?}", r.twists);
}

#[test]
fn noise_alone_is_not_a_lattice() {
    let (w, h, s) = (384, 384, [0.02, 0.02]);
    let mut rng = Rng(77);
    let d: Vec<f32> = (0..w * h).map(|_| (100.0 + 5.0 * rng.gauss()) as f32).collect();
    let m = map_of(&d, w, h, s);
    for deg in [0.0, 13.0, 37.0] {
        let g = hex(WS2, deg);
        match fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()) {
            Err(e) => {
                assert!(e.accepted < MIN_SPOTS, "{e:?}");
                assert!(e.reason.contains("needed") || e.reason.contains("line"), "{}", e.reason);
            }
            Ok(f) => assert_ne!(f.quality.verdict, Verdict::Good, "{:?}", f.quality),
        }
    }
}

#[test]
fn a_seed_off_the_lattice_is_not_called_good() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 0.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 61);
    let m = map_of(&d, w, h, s);
    let wrong = rotated([g[0][0] * 1.25, g[0][1] * 1.25], 30.0);
    if let Ok(f) = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![wrong]), &FitOptions::default()) {
        assert_ne!(f.quality.verdict, Verdict::Good, "{:?}", f.quality);
    }
}

#[test]
fn second_order_spots_chosen_as_first_are_flagged() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 6.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.3, 71);
    let m = map_of(&d, w, h, s);
    // (1 1) taken for (1 0): a lattice sqrt(3) too small, on real spots.
    let f = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![point(&g, 1, 1)]), &FitOptions::default()).unwrap();
    assert_ne!(f.quality.verdict, Verdict::Good, "{:?}", f.quality);
    assert!(f.quality.notes.iter().any(|n| n.contains("finer")), "{:?}", f.quality.notes);
}

#[test]
fn two_starting_spots_from_different_shells() {
    let g = hex(WS2, 14.0);
    let b = start_basis(&one(LatticeKind::Hexagonal, vec![point(&g, 1, 0), point(&g, 1, 1)])).unwrap();
    assert!((len(b[0]) - len(g[0])).abs() < 1e-6 && (between(b[0], b[1]) - 60.0).abs() < 1e-6, "{b:?}");
    assert!(start_basis(&one(LatticeKind::Hexagonal, vec![[1.0, 0.0], [2.0, 0.0]])).is_err());
    assert!(start_basis(&one(LatticeKind::Hexagonal, vec![[1.0, 0.0], [0.0, 1.73]])).is_ok());
    assert!(start_basis(&one(LatticeKind::Rectangular, vec![[1.0, 0.0]])).is_err());
    assert!(start_basis(&one(LatticeKind::Rectangular, vec![[1.0, 0.0], [1.0, 1.0]])).is_err());
    assert!(start_basis(&one(LatticeKind::Oblique, vec![[1.0, 0.0], [2.0, 0.0]])).is_err());
    assert!(start_basis(&one(LatticeKind::Hexagonal, vec![[0.0, 0.0]])).is_err());
    // Spots with known labels give the basis directly.
    let b = start_basis(&Seed::indexed(LatticeKind::Hexagonal, (point(&g, 2, -1), (2, -1)), (point(&g, 1, 1), (1, 1)))).unwrap();
    assert!((b[0][0] - g[0][0]).abs() < 1e-9 && (b[1][1] - g[1][1]).abs() < 1e-9, "{b:?}");
    assert!(start_basis(&Seed::indexed(LatticeKind::Hexagonal, ([1.0, 0.0], (1, 1)), ([2.0, 1.0], (2, 2)))).is_err());
}

#[test]
fn non_square_images_pixels_and_fft_options() {
    // Non-square image, and x and y pixels of different size.
    let (w, h, s) = (640, 400, [0.018, 0.024]);
    let g = hex(WS2, 33.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.4, 81);
    let scale = Scale { x: s[0], y: s[1], unit: "nm".into() };
    for (window, padding) in [(Window::Hann, Padding::Double), (Window::Hann, Padding::None), (Window::Hann, Padding::Quadruple), (Window::Blackman, Padding::Double)] {
        let m = FftMap::from_image(&d, w, h, &scale, FftOptions { window, padding }, &Stop::never()).unwrap();
        let f = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
        assert!((f.cell.a - WS2).abs() < 6e-4 && (f.cell.b - WS2).abs() < 6e-4, "{window:?} {padding:?} {:?}", f.cell);
        assert!((f.cell.gamma_deg - 120.0).abs() < 0.25, "{window:?} {padding:?} {:?}", f.cell);
    }
}

#[test]
fn the_mirror_spot_gives_the_same_lattice() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 19.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 91);
    let m = map_of(&d, w, h, s);
    let a = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
    let b = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![[-g[0][0], -g[0][1]]]), &FitOptions::default()).unwrap();
    assert!((a.cell.a - b.cell.a).abs() < 1e-5, "{:?} {:?}", a.cell, b.cell);
    assert!((a.orientation_deg - b.orientation_deg).abs() < 1e-3);
}

#[test]
fn from_a_magnitude_picture() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 2.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 101);
    let m = map_of(&d, w, h, s);
    let mag: Vec<f32> = m.power.iter().map(|p| p.sqrt()).collect();
    let again = FftMap::from_magnitude(&mag, m.nx, m.ny, m.df, m.lobe, "nm").unwrap();
    let f = fit_lattice(&again, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
    assert!((f.cell.a - WS2).abs() < 3e-4, "{:?}", f.cell);
    assert!(FftMap::from_magnitude(&mag, m.nx, m.ny - 1, m.df, m.lobe, "nm").is_err());
}

#[test]
fn strongest_spots_are_offered_once_each() {
    let (w, h, s) = (512, 512, [0.02, 0.02]);
    let g = hex(WS2, 10.0);
    let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 2, 0.5, 111);
    let m = map_of(&d, w, h, s);
    let first = 1.0 / (WS2 * 3f64.sqrt() / 2.0);
    let p = m.strongest(first * 0.9, first * 1.1, 8);
    assert_eq!(p.len(), 3, "{p:?}");
    for x in &p {
        assert!((x.d - WS2 * 3f64.sqrt() / 2.0).abs() < 1e-3, "{x:?}");
    }
}
