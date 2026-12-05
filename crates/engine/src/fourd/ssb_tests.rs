use super::*;

#[test]
fn the_real_grid_fft_matches_complex_ffts_throughout() {
    for (h, w) in [(6, 8), (7, 5), (254, 255), (1, 4), (9, 1)] {
        let v: Vec<f32> = (0..h * w).map(|i| ((i * 7919) % 101) as f32 * 0.1 - 3.0).collect();
        let (rf, cf) = (fft::complex_plan(w, false), fft::complex_plan(h, false));
        let mut want: Vec<Complex<f32>> = v.iter().map(|x| Complex::new(*x, 0.0)).collect();
        fft2_complex(&mut want, h, w, &*rf, &*cf);
        let got = fft2(&v, h, w, &*fft::real_plan(w).r2c, &*cf);
        let big = want.iter().map(|z| z.norm()).fold(0f32, f32::max);
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).norm() <= 1e-5 * big, "{h} x {w}: {a} against {b}");
        }
    }
}

/// A weak phase object scanned with a disc-aperture probe: the pattern at each position is
/// |FFT(probe x object)|^2 over a 32 x 32 window. The probe's disc has a radius of 8 pattern
/// pixels; with a wavelength of 1 and a scan step of 1, its semi-angle is 8 / 32.
pub(crate) fn simulated() -> (Held, Vec<f32>, Optics) {
    simulated_with(&plain())
}

/// The simulation's optics with no aberrations.
fn plain() -> Optics {
    Optics { wavelength: 1.0, semi_angle: 8.0 / 32.0, step: 1.0, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 }
}

/// As `simulated`, the probe aberrated as `aberr` says (lengths in scan steps, the wavelength
/// being 1).
fn simulated_with(aberr: &Optics) -> (Held, Vec<f32>, Optics) {
    let (m, scan) = (32usize, [32usize, 32usize]);
    let n = scan[0] * scan[1];
    // The object's phase: a few soft bumps, periodic over the scan.
    let phase: Vec<f32> = (0..n).map(|i| {
        let (y, x) = ((i / 32) as f32, (i % 32) as f32);
        let bump = |cx: f32, cy: f32| {
            let (dx, dy) = ((x - cx + 16.0).rem_euclid(32.0) - 16.0, (y - cy + 16.0).rem_euclid(32.0) - 16.0);
            (-(dx * dx + dy * dy) / 6.0).exp()
        };
        0.1 * (bump(8.0, 9.0) + bump(22.0, 12.0) + 0.7 * bump(14.0, 25.0))
    }).collect();
    // The probe: a disc of radius 8 in Fourier space, centred, transformed to real space.
    let (f, inv) = (fft::complex_plan(m, false), fft::complex_plan(m, true));
    let mut probe: Vec<Complex<f32>> = (0..m * m).map(|i| {
        let (ky, kx) = ((i / m) as f32, (i % m) as f32);
        let (ky, kx) = (if ky >= 16.0 { ky - 32.0 } else { ky }, if kx >= 16.0 { kx - 32.0 } else { kx });
        // The probe's aberration phase at the angle k x wavelength, k = pixels / 32.
        let chi = aberr.chi(kx as f64 / 32.0, ky as f64 / 32.0);
        if kx.hypot(ky) < 8.0 { Complex::from_polar(1.0, -chi as f32) } else { Complex::new(0.0, 0.0) }
    }).collect();
    fft2_complex(&mut probe, m, m, &*inv, &*inv);
    let mut data = vec![0f32; m * m * n];
    for i in 0..n {
        let (ry, rx) = (i / 32, i % 32);
        // Exit wave over the window, the probe centred on (ry, rx) of the periodic object.
        let mut ew: Vec<Complex<f32>> = (0..m * m).map(|j| {
            let (wy, wx) = (j / m, j % m);
            let (oy, ox) = ((ry + wy + 32 - 16) % 32, (rx + wx + 32 - 16) % 32);
            let pr = probe[((wy + 16) % m) * m + (wx + 16) % m];
            pr * Complex::from_polar(1.0, phase[oy * 32 + ox])
        }).collect();
        fft2_complex(&mut ew, m, m, &*f, &*f);
        for j in 0..m * m {
            // The pattern with its zero frequency in the middle, at pixel (16, 16).
            let (ky, kx) = (j / m, j % m);
            let p = ((ky + 16) % m) * m + (kx + 16) % m;
            data[p * n + i] = ew[j].norm_sqr();
        }
    }
    (Held::from_f32(scan, [m, m], data), phase, plain())
}

fn correlation(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().map(|v| *v as f64).sum::<f64>() / n, b.iter().map(|v| *v as f64).sum::<f64>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64 - ma, *y as f64 - mb);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}

#[test]
fn ssb_recovers_a_weak_phase_object() {
    let (held, phase, optics) = simulated();
    let obj = ssb(&held, [16.5, 16.5], 8.0, None, &optics, &Stop::never()).unwrap();
    let got: Vec<f32> = obj.iter().map(|v| v.arg()).collect();
    let c = correlation(&got, &phase);
    assert!(c > 0.8, "correlation {c}");
    assert!((wavelength_nm(80e3) - 0.004_176).abs() < 2e-6, "{}", wavelength_nm(80e3));
}

#[test]
fn a_defocused_probe_is_corrected_when_its_defocus_is_given() {
    // Defocus that turns the aperture's edge by 12 radians.
    let df = 12.0 / (std::f64::consts::PI * 64.0 / 1024.0);
    let (held, phase, mut optics) = simulated_with(&Optics { defocus: df, ..plain() });
    let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
    let corr = |o: &Optics| correlation(&run(&prep, o, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
    let plain = corr(&optics);
    optics.defocus = df;
    let fixed = corr(&optics);
    optics.defocus = -df;
    let wrong = corr(&optics);
    assert!(fixed > 0.95 && fixed > plain + 0.05 && fixed > wrong + 0.05, "corrected {fixed}, not {plain}, wrong sign {wrong}");
}

#[test]
fn the_guess_finds_the_defocus_and_astigmatism() {
    // Probes defocused and astigmatic; the guess starts from neither.
    let dof = 1.0 / (0.25f64 * 0.25);
    for truth in [Optics { defocus: 3.0 * dof, astig: (2.0 * dof, 45.0), ..plain() }, Optics { defocus: -2.0 * dof, astig: (1.0 * dof, -30.0), ..plain() }] {
        let (held, phase, optics) = simulated_with(&truth);
        let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
        let found = guess(&prep, &optics, &Stop::never(), &|_| {}).unwrap();
        let corr = correlation(&run(&prep, &found, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
        assert!(corr > 0.9, "found {found:?} for {truth:?}, correlation {corr}");
        assert!((found.defocus - truth.defocus).abs() < 0.5 * dof, "{found:?} for {truth:?}");
    }
}

#[test]
fn refining_brings_a_near_defocus_and_astigmatism_to_the_truth_and_keeps_the_rest() {
    let dof = 1.0 / (0.25f64 * 0.25);
    let truth = Optics { defocus: 3.0 * dof, astig: (1.5 * dof, 45.0), ..plain() };
    let (held, phase, optics) = simulated_with(&truth);
    let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
    let corr = |o: &Optics| correlation(&run(&prep, o, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
    // Started as a parallax fit might leave it: the defocus a depth of field out, the
    // astigmatism half its size and turned.
    let start = Optics { defocus: 4.0 * dof, astig: (0.75 * dof, 20.0), ..optics };
    let found = refine(&prep, &start, &Stop::never(), &|_| {}).unwrap();
    let (df, a1) = ((found.defocus - truth.defocus).abs(), (found.astig.0 - truth.astig.0).abs());
    let off = (found.astig.1 - truth.astig.1).rem_euclid(180.0);
    assert!(df < 0.3 * dof && a1 < 0.3 * dof && off.min(180.0 - off) < 10.0, "found {found:?} for {truth:?}");
    let (got, before) = (corr(&found), corr(&start));
    assert!(got > 0.95 && got > before + 0.05, "correlation {got}, from {before}");
    // Nothing else changed.
    assert_eq!(Optics { defocus: start.defocus, astig: start.astig, ..found }, start);
    // Started from the truth, it stays there.
    let found = refine(&prep, &truth, &Stop::never(), &|_| {}).unwrap();
    assert!((found.defocus - truth.defocus).abs() < 0.2 * dof && (found.astig.0 - truth.astig.0).abs() < 0.2 * dof, "found {found:?} for {truth:?}");
    // Three-fold astigmatism and spherical aberration given are kept as given.
    let start = Optics { trefoil: (2.0, 10.0), cs: 30.0, ..start };
    let found = refine(&prep, &start, &Stop::never(), &|_| {}).unwrap();
    assert_eq!((found.trefoil, found.cs, found.turn), (start.trefoil, start.cs, start.turn));
}

#[test]
fn the_guess_finds_three_fold_astigmatism_and_spherical_aberration() {
    // Each turning the aperture's edge by about 5 radians, beside some defocus.
    let edge: f64 = 8.0 / 32.0;
    let dof = 1.0 / (edge * edge);
    let a2 = 5.0 * 3.0 / (std::f64::consts::TAU * edge.powi(3));
    let c3 = 5.0 * 4.0 / (std::f64::consts::TAU * edge.powi(4));
    // (Defocus of the other sign would partly balance the spherical aberration.)
    for truth in [Optics { defocus: 1.0 * dof, trefoil: (a2, 20.0), ..plain() }, Optics { defocus: 1.0 * dof, cs: c3, ..plain() }] {
        let (held, phase, optics) = simulated_with(&truth);
        let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
        let corr = |o: &Optics| correlation(&run(&prep, o, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
        let found = guess(&prep, &optics, &Stop::never(), &|_| {}).unwrap();
        let (got, plain_c) = (corr(&found), corr(&optics));
        assert!(got > 0.95 && got > plain_c + 0.05, "found {found:?} for {truth:?}: correlation {got}, uncorrected {plain_c}");
        assert!((found.trefoil.0 - truth.trefoil.0).abs() < 0.15 * a2 && (found.cs - truth.cs).abs() < 0.15 * c3, "found {found:?} for {truth:?}");
        if truth.trefoil.0 > 0.0 {
            // Its angle repeats every 120 degrees.
            let off = (found.trefoil.1 - truth.trefoil.1).rem_euclid(120.0);
            assert!(off.min(120.0 - off) < 5.0, "found {found:?} for {truth:?}");
        }
    }
}

#[test]
fn astigmatism_three_fold_and_spherical_aberration_are_corrected() {
    // Each strong enough to turn the aperture's edge by about 8 radians.
    let edge: f64 = 8.0 / 32.0;
    let cases = [
        Optics { astig: (8.0 / (std::f64::consts::PI * edge * edge), 30.0), ..plain() },
        Optics { trefoil: (8.0 * 3.0 / (std::f64::consts::TAU * edge.powi(3)), 20.0), ..plain() },
        Optics { cs: 8.0 * 4.0 / (std::f64::consts::TAU * edge.powi(4)), ..plain() },
    ];
    for aberr in cases {
        let (held, phase, optics) = simulated_with(&aberr);
        let prep = prepare(&held, [16.5, 16.5], 8.0, None, &Stop::never()).unwrap();
        let corr = |o: &Optics| correlation(&run(&prep, o, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect::<Vec<f32>>(), &phase);
        let plain_c = corr(&optics);
        let fixed = corr(&Optics { astig: aberr.astig, trefoil: aberr.trefoil, cs: aberr.cs, ..optics });
        assert!(fixed > 0.95 && fixed > plain_c + 0.05, "{aberr:?}: corrected {fixed}, not {plain_c}");
    }
}

#[test]
fn with_the_detector_turned_the_centre_of_mass_finds_the_turn_for_ssb() {
    let (held, phase, mut optics) = simulated();
    // The same data seen by a detector turned a quarter turn: pattern pixel (x, y) shows what
    // (y, 31 - x) did.
    let (m, n) = (32, 1024);
    let mut data = vec![0f32; m * m * n];
    for y in 0..m {
        for x in 0..m {
            let mut run = vec![0f32; n];
            held.add_run(x * m + (m - 1 - y), &mut run);
            data[(y * m + x) * n..(y * m + x + 1) * n].copy_from_slice(&run);
        }
    }
    let turned = Held::from_f32([32, 32], [m, m], data);
    let disc = super::super::Detector::ring([m, m], 16.5, 16.5, 0.0, 8.0);
    let c = super::super::com::com(&turned, &disc);
    optics.turn = super::super::com::best_turn(&c.x, &c.y, [32, 32]);
    let obj = ssb(&turned, [16.5, 16.5], 8.0, None, &optics, &Stop::never()).unwrap();
    let got: Vec<f32> = obj.iter().map(|v| v.arg()).collect();
    // A turn found by least curl may be off by a half turn, which only changes the sign.
    let cor = correlation(&got, &phase);
    assert!(cor.abs() > 0.8, "correlation {cor} with turn {:?}", optics.turn);
}
