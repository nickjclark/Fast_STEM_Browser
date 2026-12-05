use super::*;

/// The specimen: soft bumps, and a point (a bump of 0.5 pixels) at (23.3, 20.6), away from them.
pub(crate) fn specimen(x: f64, y: f64) -> f64 {
    let bump = |cx: f64, cy: f64, s: f64| (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * s * s)).exp();
    bump(10.0, 12.0, 2.0) + 0.8 * bump(36.0, 9.0, 3.0) + 0.6 * bump(14.0, 37.0, 1.5) + 0.9 * bump(38.0, 34.0, 2.5) + 0.5 * bump(28.0, 41.0, 1.8) + bump(23.3, 20.6, 0.5)
}

/// A 48 x 48 scan of 24 x 24 patterns, a bright disc of radius 8 at (12, 12): each disc pixel
/// at k (pattern pixels from the centre) sees the specimen moved by `per_px` R(`turn`) k scan
/// pixels. Pixels in `left_out` are huge.
pub(crate) fn made_up(per_px: f64, turn: f64, left_out: &[usize]) -> Held {
    let (c, s) = (turn.to_radians().cos(), turn.to_radians().sin());
    made_up_by([[per_px * c, -per_px * s], [per_px * s, per_px * c]], left_out)
}

/// [`made_up`] with a dark field: the pixels outside the disc (from 9 pixels) count 10 times 1
/// plus `dark` times the specimen, so that it is where the specimen scatters (`dark` > 0) or
/// where it does not.
pub(crate) fn made_up_dark(per_px: f64, turn: f64, dark: f64) -> Held {
    let (c, s) = (turn.to_radians().cos(), turn.to_radians().sin());
    made_up_with([[per_px * c, -per_px * s], [per_px * s, per_px * c]], &[], dark)
}

/// [`made_up`] with each disc pixel's image moved by `m` k.
fn made_up_by(m: [[f64; 2]; 2], left_out: &[usize]) -> Held {
    made_up_with(m, left_out, 0.0)
}

fn made_up_with(m: [[f64; 2]; 2], left_out: &[usize], dark: f64) -> Held {
    let (scan, det) = ([48usize, 48usize], [24usize, 24usize]);
    let n = scan[0] * scan[1];
    let mut data = vec![1f32; det[0] * det[1] * n];
    for p in 0..det[0] * det[1] {
        let k = [(p % det[1]) as f64 + 0.5 - 12.0, (p / det[1]) as f64 + 0.5 - 12.0];
        if left_out.contains(&p) {
            data[p * n..(p + 1) * n].fill(1e7);
            continue;
        }
        if k[0].hypot(k[1]) >= 8.0 {
            if dark != 0.0 && k[0].hypot(k[1]) >= 9.0 {
                for i in 0..n {
                    let (x, y) = ((i % scan[1]) as f64, (i / scan[1]) as f64);
                    data[p * n + i] = (10.0 * (1.0 + dark * specimen(x, y))) as f32;
                }
            }
            continue;
        }
        let sh = apply(m, k);
        for i in 0..n {
            let (x, y) = ((i % scan[1]) as f64, (i / scan[1]) as f64);
            data[p * n + i] = (100.0 * (1.0 + 0.3 * specimen(x - sh[0], y - sh[1]))) as f32;
        }
    }
    Held::from_f32(scan, det, data)
}

/// The optics of the made-up scans: a pattern pixel 2.5 mrad (a disc of 8 pixels at 20 mrad),
/// the step 0.1 nm; so 0.5 scan pixels a pattern pixel is a defocus of 20 nm.
fn base() -> Optics {
    Optics { wavelength: 0.00418, semi_angle: 0.02, step: 0.1, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 }
}

/// The point's contrast: the most over its 3 x 3 scan pixels, over the mean of the image.
fn point(img: &[f32], u: usize) -> f64 {
    let (w, mean) = (48 * u, img.iter().map(|v| *v as f64).sum::<f64>() / img.len() as f64);
    let (cx, cy) = ((23.3 * u as f64 + (u as f64 - 1.0) / 2.0).round() as usize, (20.6 * u as f64 + (u as f64 - 1.0) / 2.0).round() as usize);
    let r = 2 * u;
    (cy - r..=cy + r).flat_map(|y| (cx - r..=cx + r).map(move |x| img[y * w + x] as f64 / mean - 1.0)).fold(f64::MIN, f64::max)
}

#[test]
fn the_defocus_and_turn_come_back_and_the_point_is_sharper() {
    for method in [Method::Standard, Method::Sharpest] {
        for (per_px, turn, want_df, want_turn) in [(0.5, 30.0, 20.0, 30.0), (-0.5, 120.0, -20.0, 120.0), (0.5, 250.0, -20.0, 70.0)] {
            let held = made_up(per_px, turn, &[]);
            let (c, r) = crate::fourd::bright_disc(&held.mean, held.det).unwrap();
            let a = align(&held, c, r, None, method, None, &Stop::never()).unwrap();
            let f = optics_of(a.m, 2.5e-3, &base());
            assert!((f.defocus - DEFOCUS_SIGN * want_df).abs() < 0.6, "{method:?}: defocus {} against {want_df}", f.defocus);
            assert!((f.turn.0 - want_turn).abs() < 1.0, "{method:?}: turn {} against {want_turn}", f.turn.0);
            assert!(f.astig.0 < 0.4 && !f.turn.1, "{method:?}: {f:?}");
            let (plain, one, two) = (point(&a.plain(), 1), point(&a.render(1), 1), point(&a.render(2), 2));
            assert!(one > 3.0 * plain && two > 3.0 * plain && two > one, "{method:?}: plain {plain}, corrected {one}, upsampled {two}");
        }
    }
}

#[test]
fn the_standard_method_finds_known_optics_mirrored_or_not() {
    // Defocus, astigmatism, turn and mirroring each made into shifts, found again from the
    // images alone.
    let cases = [(20.0, (0.0, 0.0), (35.0, false)), (-15.0, (4.0, 30.0), (100.0, false)), (20.0, (0.0, 0.0), (35.0, true)), (12.0, (3.0, -50.0), (160.0, true))];
    for (df, astig, turn) in cases {
        let want = Optics { defocus: df, astig, turn, ..base() };
        let held = made_up_by(shifts_of(&want, 2.5e-3), &[]);
        let a = align(&held, [12.0, 12.0], 8.0, None, Method::Standard, None, &Stop::never()).unwrap();
        let f = optics_of(a.m, 2.5e-3, &base());
        assert_eq!(f.turn.1, want.turn.1, "{f:?} against {want:?}");
        assert!((f.defocus - df).abs() < 0.5 && (f.turn.0 - turn.0).abs() < 1.5, "{f:?} against {want:?}");
        assert!((f.astig.0 - astig.0).abs() < 0.5, "{f:?} against {want:?}");
        if astig.0 > 0.0 {
            let d = (f.astig.1 - astig.1 + 90.0).rem_euclid(180.0) - 90.0;
            assert!(d.abs() < 5.0, "{f:?} against {want:?}");
        }
    }
}

#[test]
fn optics_and_shifts_go_both_ways() {
    for (df, astig, turn) in [(20.0, (0.0, 0.0), (0.0, true)), (-7.0, (2.0, 10.0), (40.0, false)), (5.0, (1.5, -70.0), (170.0, true))] {
        let o = Optics { defocus: df, astig, turn, ..base() };
        let back = optics_of(shifts_of(&o, 2.5e-3), 2.5e-3, &base());
        assert!((back.defocus - df).abs() < 1e-9 && (back.turn.0 - turn.0).abs() < 1e-9 && back.turn.1 == turn.1, "{back:?} against {o:?}");
        assert!((back.astig.0 - astig.0).abs() < 1e-9, "{back:?} against {o:?}");
        if astig.0 > 0.0 {
            assert!(((back.astig.1 - astig.1 + 90.0).rem_euclid(180.0) - 90.0).abs() < 1e-9, "{back:?} against {o:?}");
        }
    }
    // Mirrored: the pattern's axes swapped, then turned.
    let f = optics_of([[0.0, 0.5], [0.5, 0.0]], 2.5e-3, &base());
    assert!(f.turn.1 && (f.defocus - DEFOCUS_SIGN * 20.0).abs() < 1e-9 && f.turn.0.abs() < 1e-9, "{f:?}");
}

#[test]
fn smoothing_finds_the_peak_without_moving_it() {
    // A sharp spot moved by (2.25, -1.5), beside a faint broad one to one side: the
    // cross-correlation's peak is uneven. Smoothed, its top moves towards the broad side; the
    // shift found is still the plain peak's.
    let (ph, pw) = (64usize, 64usize);
    let (rf, cf, rb, cb) = (fft::complex_plan(pw, false), fft::complex_plan(ph, false), fft::complex_plan(pw, true), fft::complex_plan(ph, true));
    let spot = |x: f64, y: f64, cx: f64, cy: f64, s: f64| (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * s * s)).exp();
    let image = |f: &dyn Fn(f64, f64) -> f64| -> Vec<C> {
        let mut d: Vec<C> = (0..ph * pw).map(|i| Complex::new(f((i % pw) as f64, (i / pw) as f64) as f32, 0.0)).collect();
        fft2(&mut d, ph, pw, &*rf, &*cf);
        d
    };
    let reference = image(&|x, y| spot(x, y, 30.0, 30.0, 0.8));
    let moved = image(&|x, y| spot(x, y, 32.25, 28.5, 0.8));
    let uneven = image(&|x, y| spot(x, y, 32.25, 28.5, 0.8) + 0.1 * spot(x, y, 37.0, 28.5, 4.0));
    let back = (&*rb as &dyn rustfft::Fft<f32>, &*cb as &dyn rustfft::Fft<f32>);
    let truth = best_shift(&reference, &moved, ph, pw, 20, 0.0, back);
    assert!((truth[0].abs() - 2.25).abs() < 0.06 && (truth[1].abs() - 1.5).abs() < 0.06, "{truth:?}");
    let got = best_shift(&reference, &uneven, ph, pw, 20, 2.0, back);
    // The top of the smoothed cross-correlation: the reference smoothed, the peak then taken
    // as it is.
    let g = |i: usize, n: usize| (-2.0 * (std::f64::consts::PI * 2.0 * freq(i, n)).powi(2)).exp() as f32;
    let smoothed: Vec<C> = reference.iter().enumerate().map(|(i, v)| v * (g(i / pw, ph) * g(i % pw, pw))).collect();
    let top = best_shift(&smoothed, &uneven, ph, pw, 20, 0.0, back);
    let off = |a: [f64; 2]| (a[0] - truth[0]).hypot(a[1] - truth[1]);
    assert!(off(got) < 0.1 && off(top) > 0.3, "found {got:?}, smoothed top {top:?}, against {truth:?}");
}

#[test]
fn the_fit_fits_when_its_shifts_are_close_to_it_and_large_enough() {
    let fitted = |m: [[f64; 2]; 2], scores: [f64; 2], subsets: usize| {
        let round = |score: f64| Round { groups: subsets, m, score, found: Vec::new() };
        let stack = Stack { scan: [8, 8], images: Vec::new(), keys: Vec::new(), at: Vec::new(), weight: Vec::new(), level: 1.0, group: 1, moments: Vec::new(), outside: (0.0, 0.0) };
        Aligned { scan: [8, 8], stack, radius: 10.0, group: 1, m, method: Method::Standard, rounds: vec![round(9.0), round(scores[0]), round(scores[1])] }
    };
    // Half a scan pixel a pattern pixel: 5 at the disc's edge.
    let m = [[0.5, 0.0], [0.0, 0.5]];
    assert_eq!(fitted(m, [0.2, 0.1], 100).fits(), (0.2, true));
    // Thin WS2: 2 pixels from the fit, 4 at the edge.
    assert!(fitted([[0.4, 0.0], [0.0, 0.4]], [1.7, 2.1], 97).fits().1);
    // Scattered: a lattice alone, a thick crystal.
    assert!(!fitted(m, [3.3, 3.4], 177).fits().1 && !fitted(m, [12.0, 0.0], 256).fits().1);
    // Close to the fit, but too small to say which way they point (near focus).
    assert!(!fitted([[0.01, 0.0], [0.0, 0.01]], [0.5, 0.4], 177).fits().1);
    // A scan too coarse for the lattice: shifts within the limit, but as large as the fitted
    // shift at the edge (2.85 from a fit of 2.67).
    assert!(!fitted([[0.267, 0.0], [0.0, 0.267]], [2.6, 2.85], 177).fits().1);
    // The sharpest method has no shifts to fit.
    assert!(!Aligned { method: Method::Sharpest, ..fitted(m, [0.1, 0.1], 100) }.fits().1);
}

#[test]
fn pixels_left_out_are_not_used() {
    let left = [11 * 24 + 12, 13 * 24 + 9, 5 * 24 + 14];
    let held = made_up(0.5, 30.0, &left);
    let mut mask = vec![false; 24 * 24];
    for p in left {
        mask[p] = true;
    }
    for method in [Method::Standard, Method::Sharpest] {
        let a = align(&held, [12.0, 12.0], 8.0, Some(&mask), method, None, &Stop::never()).unwrap();
        let f = optics_of(a.m, 2.5e-3, &base());
        assert!((f.defocus - DEFOCUS_SIGN * 20.0).abs() < 0.6 && (f.turn.0 - 30.0).abs() < 1.0, "{method:?}: {f:?}");
        let img = a.render(2);
        let mean = img.iter().map(|v| *v as f64).sum::<f64>() / img.len() as f64;
        assert!(img.iter().all(|v| v.is_finite() && (*v as f64) < 2.0 * mean));
    }
}

/// Smooth fields for the centre of mass's tests: the specimen's own contrast, and the two
/// components of a field that tilts the beam.
fn soft(x: f64, y: f64) -> f64 {
    let bump = |cx: f64, cy: f64, s: f64| (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * s * s)).exp();
    bump(14.0, 15.0, 3.0) + 0.7 * bump(33.0, 30.0, 2.5) + 0.5 * bump(20.0, 34.0, 2.0)
}
fn tilt(x: f64, y: f64) -> [f64; 2] {
    [(x * 0.21).sin() * (y * 0.13).cos(), (x * 0.11 + 0.4).cos() * (y * 0.19).sin()]
}

/// A 48 x 48 scan of 24 x 24 patterns with a disc of radius 8 at (12, 12) whose pixel at k sees
/// the specimen moved by `m` k, its counts leaning by the field: 100 (1 + 0.3 soft + 0.04 k.tilt
/// / 8). Outside the disc 1 count.
fn leaning(m: [[f64; 2]; 2]) -> Held {
    let (scan, det) = ([48usize, 48usize], [24usize, 24usize]);
    let n = scan[0] * scan[1];
    let mut data = vec![1f32; det[0] * det[1] * n];
    for p in 0..det[0] * det[1] {
        let k = [(p % det[1]) as f64 + 0.5 - 12.0, (p / det[1]) as f64 + 0.5 - 12.0];
        if k[0].hypot(k[1]) >= 8.0 {
            continue;
        }
        let sh = apply(m, k);
        for i in 0..n {
            let (x, y) = ((i % scan[1]) as f64 - sh[0], (i / scan[1]) as f64 - sh[1]);
            let t = tilt(x, y);
            data[p * n + i] = (100.0 * (1.0 + 0.3 * soft(x, y) + 0.04 * (k[0] * t[0] + k[1] * t[1]) / 8.0)) as f32;
        }
    }
    Held::from_f32(scan, det, data)
}

/// The counts each pixel of `leaning` gives at scan point (x, y) once moved back: the same
/// for every shift.
fn leaning_at(p: usize, x: f64, y: f64) -> f64 {
    let k = [(p % 24) as f64 + 0.5 - 12.0, (p / 24) as f64 + 0.5 - 12.0];
    if k[0].hypot(k[1]) >= 8.0 {
        return 1.0;
    }
    let t = tilt(x, y);
    100.0 * (1.0 + 0.3 * soft(x, y) + 0.04 * (k[0] * t[0] + k[1] * t[1]) / 8.0)
}

#[test]
fn known_shifts_give_the_known_upsampled_image_and_centre_of_mass() {
    let m = [[0.45, -0.2], [0.2, 0.45]];
    let held = leaning(m);
    // A ring inside the disc, as a detector: its pixels.
    let area: Vec<bool> = (0..576).map(|p| {
        let k = [(p % 24) as f64 + 0.5 - 12.0, (p / 24) as f64 + 0.5 - 12.0];
        (2.0..6.5).contains(&k[0].hypot(k[1]))
    }).collect();
    let fx = |p: usize| (p % 24) as f64 + 0.5;
    let fy = |p: usize| (p / 24) as f64 + 0.5;
    let st = stack(&held, [12.0, 12.0], 8.0, None, &area, Some((&fx, &fy)), &Stop::never()).unwrap();
    assert_eq!((st.group, st.outside.0), (1, 0.0));
    let pixels: Vec<usize> = (0..576).filter(|p| area[*p]).collect();
    for u in [1usize, 2, 4] {
        for (shifts, plain) in [(m, false), ([[0.0; 2]; 2], true)] {
            let up = st.upsampled(shifts, u);
            let [cx, cy] = up.com.as_ref().unwrap();
            assert_eq!(up.size, [48 * u, 48 * u]);
            // Inside a margin, against the counts and centre of mass each fine point should
            // have: the images moved back all show the same point.
            let (mut worst_i, mut worst_c, mut scale_c) = (0f64, 0f64, 0f64);
            for fr in (10 * u..38 * u).step_by(u.max(1)) {
                for fc in (10 * u..38 * u).step_by(u.max(1)) {
                    let (y, x) = ((fr as f64 - (u as f64 - 1.0) / 2.0) / u as f64, (fc as f64 - (u as f64 - 1.0) / 2.0) / u as f64);
                    let counts: Vec<f64> = pixels.iter().map(|p| leaning_at(*p, x, y)).collect();
                    let sum: f64 = counts.iter().sum();
                    let mx = pixels.iter().zip(&counts).map(|(p, c)| fx(*p) * c).sum::<f64>() / sum;
                    let my = pixels.iter().zip(&counts).map(|(p, c)| fy(*p) * c).sum::<f64>() / sum;
                    let i = fr * 48 * u + fc;
                    worst_i = worst_i.max((up.image[i] as f64 / sum - 1.0).abs());
                    worst_c = worst_c.max((cx[i] as f64 - mx).abs().max((cy[i] as f64 - my).abs()));
                    scale_c = scale_c.max((mx - 12.0).abs().max((my - 12.0).abs()));
                }
            }
            if plain {
                // Not moved back, the pixels' images disagree.
                assert!(worst_i > 0.03 && worst_c > 0.1 * scale_c, "u {u}, not moved: image {worst_i}, com {worst_c} of {scale_c}");
            } else {
                assert!(worst_i < 0.01 && worst_c < 0.08 * scale_c, "u {u}: image {worst_i}, com {worst_c} of {scale_c}");
            }
        }
    }
    // Without shifts and on the scan's grid: exactly the detector's image and centre of mass.
    let held = leaning([[0.0; 2]; 2]);
    let st = stack(&held, [12.0, 12.0], 8.0, None, &area, Some((&fx, &fy)), &Stop::never()).unwrap();
    let up = st.upsampled([[0.0; 2]; 2], 1);
    let det = crate::fourd::Detector { pixels: pixels.iter().map(|p| (*p as u32, 1.0)).collect() };
    let want = held.images(std::slice::from_ref(&det)).remove(0);
    assert!(up.image.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-4 * b.abs()));
    let com = crate::fourd::com::com(&held, &det);
    let [cx, cy] = up.com.unwrap();
    let mean = |v: &[f32]| v.iter().map(|a| *a as f64).sum::<f64>() / v.len() as f64;
    let (mx, my) = (mean(&cx), mean(&cy));
    assert!(cx.iter().zip(&com.x).all(|(a, b)| (*a as f64 - mx - *b as f64).abs() < 1e-4));
    assert!(cy.iter().zip(&com.y).all(|(a, b)| (*a as f64 - my - *b as f64).abs() < 1e-4));
}

#[test]
fn pixels_of_a_detector_outside_the_disc_are_left_out_and_counted() {
    let held = leaning([[0.3, 0.0], [0.0, 0.3]]);
    // A disc of radius 11: the bright disc and a ring of dark pixels round it.
    let area: Vec<bool> = (0..576).map(|p| ((p % 24) as f64 + 0.5 - 12.0).hypot((p / 24) as f64 + 0.5 - 12.0) < 11.0).collect();
    let st = stack(&held, [12.0, 12.0], 8.0, None, &area, None, &Stop::never()).unwrap();
    let dark = (0..576).filter(|p| area[*p] && ((p % 24) as f64 + 0.5 - 12.0).hypot((p / 24) as f64 + 0.5 - 12.0) >= 8.5).count() as f64;
    assert!((st.outside.0 - dark).abs() < 1e-3 * dark && st.outside.1 > st.outside.0, "{:?} against {dark} dark pixels", st.outside);
    // A detector all outside: no image to make.
    let far: Vec<bool> = (0..576).map(|p| ((p % 24) as f64 + 0.5 - 12.0).hypot((p / 24) as f64 + 0.5 - 12.0) > 10.0).collect();
    assert!(stack(&held, [12.0, 12.0], 8.0, None, &far, None, &Stop::never()).is_err());
}

/// The probe's phase's sign at each frequency of a `size` grid mirrored both ways, as
/// `corrected` takes it, applied to `img` there: what the bright field does to a phase.
fn through_ctf(img: &[f64], size: [usize; 2], u: usize, o: &Optics, signed: bool) -> Vec<f64> {
    let [h, w] = size;
    let (h2, w2) = (2 * h, 2 * w);
    let mut d = vec![Complex::new(0f32, 0.0); h2 * w2];
    for r in 0..h2 {
        for c in 0..w2 {
            let (rr, cc) = (if r < h { r } else { h2 - 1 - r }, if c < w { c } else { w2 - 1 - c });
            d[r * w2 + c] = Complex::new(img[rr * w + cc] as f32, 0.0);
        }
    }
    let never = Stop::never();
    fft::fft2(&mut d, w2, h2, false, &never).unwrap();
    let step = o.step / u as f64;
    let (s, c) = ((-o.turn.0).to_radians().sin(), (-o.turn.0).to_radians().cos());
    for r in 0..h2 {
        for cx in 0..w2 {
            let (tx, ty) = (o.wavelength * freq(cx, w2) / step, o.wavelength * freq(r, h2) / step);
            let (ax, ay) = (c * tx - s * ty, s * tx + c * ty);
            let (ax, ay) = if o.turn.1 { (ay, ax) } else { (ax, ay) };
            let chi = o.chi(ax, ay);
            let t = if ax.hypot(ay) > 2.0 * o.semi_angle || (r == 0 && cx == 0) { 0.0 } else if signed { CTF_SIGN * chi.sin() } else { chi.sin().abs() };
            d[r * w2 + cx] *= t as f32;
        }
    }
    fft::fft2(&mut d, w2, h2, true, &never).unwrap();
    (0..h * w).map(|i| d[(i / w) * w2 + i % w].re as f64 / (h2 * w2) as f64).collect()
}

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += (x - ma) * (y - mb);
        aa += (x - ma).powi(2);
        bb += (y - mb).powi(2);
    }
    ab / (aa * bb).sqrt()
}

#[test]
fn the_correction_turns_back_what_the_defocus_turned_over() {
    // Atoms: sharp bumps on a 64 x 64 grid of 0.03 nm, upsampled 2 from a 0.06 nm scan; the
    // bright field's transfer has several zeros out to twice the semi-angle at these defoci.
    let size = [64usize, 64usize];
    let atoms: Vec<f64> = (0..64 * 64).map(|i| {
        let (x, y) = ((i % 64) as f64, (i / 64) as f64);
        [(20.0, 22.0), (31.5, 40.0), (44.0, 18.5), (12.0, 47.0), (50.0, 49.0)].iter().map(|(cx, cy)| (-((x - cx).powi(2) + (y - cy).powi(2)) / 2.0).exp()).sum()
    }).collect();
    for (df, astig, turn) in [(12.0, (0.0, 0.0), (0.0, false)), (-12.0, (0.0, 0.0), (0.0, false)), (8.0, (3.0, 25.0), (35.0, true))] {
        let o = Optics { wavelength: 0.00418, semi_angle: 0.03, step: 0.06, turn, defocus: df, astig, trefoil: (0.0, 0.0), cs: 0.0 };
        // The bright field the phase gives, as counts.
        let bf = through_ctf(&atoms, size, 2, &o, true);
        let image: Vec<f32> = bf.iter().map(|v| (100.0 * (1.0 + 0.05 * v)) as f32).collect();
        let got: Vec<f64> = corrected(&image, size, 2, &o).iter().map(|v| *v as f64).collect();
        let want = through_ctf(&atoms, size, 2, &o, false);
        // Away from the edges: there the image mirrored to join smoothly is not the atoms
        // mirrored, once a turned astigmatism makes the transfer lopsided.
        let inner = |v: &[f64]| (0..64 * 64).filter(|i| (12..52).contains(&(i % 64)) && (12..52).contains(&(i / 64))).map(|i| v[i]).collect::<Vec<f64>>();
        let c = correlation(&inner(&got), &inner(&want));
        assert!(c > 0.99, "{o:?}: {c}");
        // The atoms come out bright either side of focus, where the plain bright field has
        // them one way or the other.
        assert!(correlation(&got, &atoms) > 0.3, "{o:?}: {}", correlation(&got, &atoms));
        // The wrong defocus sign turns them over.
        let wrong: Vec<f64> = corrected(&image, size, 2, &Optics { defocus: -df, ..o }).iter().map(|v| *v as f64).collect();
        assert!(correlation(&wrong, &atoms) < correlation(&got, &atoms) - 0.3, "{o:?}");
    }
}
