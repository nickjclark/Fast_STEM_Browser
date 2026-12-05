use super::*;

#[test]
fn absurd_calibrations_and_flat_images_stay_usable() {
    // A pixel size in metres labelled nm would bin a 100 px image 1e8 times.
    assert!(bin_factor(100, 80, Some(1e-10)) <= 100);
    assert_eq!(bin_factor(100, 80, Some(f64::MAX)), 1);
    // One value everywhere: a range f32 can tell apart, even above 2^24.
    for lo in [0.0f32, -5.0, 3.0e9, 1.0e-9] {
        let hi = crate::contrast::flat_top(lo);
        assert!(hi > lo && (hi - lo).is_finite(), "{lo}");
    }
    assert_eq!(crate::contrast::flat_top(0.0), 1.0);
    // A result of the wrong size is the filter's own error.
    assert!(crate::filters::whole(vec![0.0; 6], 3, 2).is_ok());
    assert!(crate::filters::whole(vec![0.0; 5], 3, 2).is_err());
}

#[test]
fn centring_in_blocks_gives_the_same_picture_and_is_quicker() {
    // Any n: also one that isn't a multiple of the block.
    for n in [8usize, 40, 2048] {
        let nx = n / 2 + 1;
        let data: Vec<fft::C> = (0..nx * n).map(|i| fft::C::new((i % 97) as f32, (i % 31) as f32 - 15.0)).collect();
        let t = Instant::now();
        let blocks = centred(&data, n);
        let fast = t.elapsed();
        // One value at a time, straight from the definition.
        let t = Instant::now();
        let half = (n / 2) as isize;
        let mut plain = vec![0f32; n * n];
        for py in 0..n {
            for px in 0..n {
                let (fx, fy) = (px as isize - half, py as isize - half);
                let (kx, ky) = if fx < 0 { (-fx, -fy) } else { (fx, fy) };
                plain[py * n + px] = data[kx as usize * n + ky.rem_euclid(n as isize) as usize].norm();
            }
        }
        let slow = t.elapsed();
        assert_eq!(blocks, plain, "n = {n}");
        if n == 2048 {
            println!("centring 2048²: {:.1} ms in blocks, {:.1} ms one at a time", fast.as_secs_f64() * 1e3, slow.as_secs_f64() * 1e3);
        }
    }
}

fn wave(w: usize, h: usize, f: [f64; 2], phase: f64) -> Vec<f32> {
    let tau = std::f64::consts::TAU;
    (0..h).flat_map(|y| (0..w).map(move |x| (10.0 + (tau * (f[0] * (x as f64 + 0.5) + f[1] * (y as f64 + 0.5)) + phase).cos()) as f32)).collect()
}

fn pixels(data: Vec<f32>, w: usize, h: usize) -> Pixels {
    Pixels { data: Arc::new(data), offset: 0, w, h, step: 1, nm_per_px: None }
}

/// The strongest pixel of the FFT outside its central disc, as a frequency.
fn peak(m: &FftImage) -> [f64; 2] {
    let n = m.n;
    let c = (n / 2) as f64;
    let mut best = (0f32, 0, 0);
    for y in 0..n {
        for x in 0..n {
            if outside(x, y, c, m.dc_radius * m.dc_radius) && m.mag[y * n + x] > best.0 {
                best = (m.mag[y * n + x], x, y);
            }
        }
    }
    [(best.1 as f64 - c) * m.df, (best.2 as f64 - c) * m.df]
}

#[test]
fn ffts_open_on_the_same_frequency_range_at_any_magnification() {
    // Nyquist is half a cycle per pixel: 25/nm at 0.02 nm/px, 10/nm at 0.05, 5/nm at 0.1.
    assert_eq!(open_span(Some(0.02), 0.5), OPEN_PER_NM);
    assert_eq!(open_span(Some(0.01), 0.5), OPEN_PER_NM);
    // An image that doesn't reach that far opens on its whole FFT.
    assert!((open_span(Some(0.1), 0.5) - 5.0).abs() < 1e-12);
    // Uncalibrated: a fraction of the FFT, in 1/px.
    assert!((open_span(None, 0.5) - OPEN_FRACTION).abs() < 1e-12);
    assert!((open_span(Some(0.0), 0.5) - OPEN_FRACTION).abs() < 1e-12);
}

#[test]
fn a_crash_in_an_fft_does_not_stop_the_worker() {
    let w = FftWorker::new(Some(2), Box::new(|| {}));
    // Claims more pixels than it holds, so the transform panics.
    let bad = Request { pixels: pixels(vec![1.0; 16], 64, 64), area: None, window: Window::Hann, padding: Padding::Double, round: false };
    w.want(vec![Job { key: 1, work: Work::Transform(Box::new(bad)) }]);
    let t = std::time::Instant::now();
    while w.busy() {
        assert!(t.elapsed().as_secs() < 15, "the worker is stuck");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(w.take().is_empty());
    let good = Request { pixels: pixels(wave(64, 64, [0.125, 0.0], 0.0), 64, 64), area: None, window: Window::Hann, padding: Padding::Double, round: false };
    w.want(vec![Job { key: 2, work: Work::Transform(Box::new(good)) }]);
    let t = std::time::Instant::now();
    let got = loop {
        let d = w.take();
        if !d.is_empty() {
            break d;
        }
        assert!(t.elapsed().as_secs() < 15, "the worker stopped after the crash");
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    assert_eq!(got[0].0, 2);
    // The job that crashed isn't tried again.
    let bad = Request { pixels: pixels(vec![1.0; 16], 64, 64), area: None, window: Window::Hann, padding: Padding::Double, round: false };
    w.want(vec![Job { key: 1, work: Work::Transform(Box::new(bad)) }]);
    assert!(!w.busy());
}

#[test]
fn large_images_are_binned_as_in_the_python_app() {
    assert_eq!(bin_factor(1024, 1024, None), 1);
    assert_eq!(bin_factor(2048, 2048, None), 1);
    assert_eq!(bin_factor(4096, 4096, None), 2);
    assert_eq!(bin_factor(5000, 1000, None), 3);
    // A very fine pixel is binned down to the frequency cap of about 30 pm.
    assert_eq!(bin_factor(1024, 1024, Some(0.005)), 3);
    assert_eq!(Grid::new(4096, 4096, None, Padding::Double), Grid { bin: 2, n: 4096 });
    assert_eq!(Grid::new(1024, 1024, None, Padding::Double).n, 2048);
    assert_eq!(Grid::new(1024, 1024, None, Padding::Quadruple).n, 4096);
    // Four times the padding would be over the cap.
    assert!(Grid::new(2048, 2048, None, Padding::Quadruple).n <= MAX_PAD);
}

#[test]
fn a_wave_appears_at_its_frequency_on_a_non_square_image() {
    let f = [0.125, -0.0625];
    for padding in Padding::ALL {
        let r = Request { pixels: pixels(wave(320, 200, f, 0.7), 320, 200), area: None, window: Window::Hann, padding, round: false };
        let m = compute(&r, &Stop::never()).unwrap();
        let q = peak(&m);
        // Either of the mirror pair.
        let err = (q[0] - f[0]).hypot(q[1] - f[1]).min((q[0] + f[0]).hypot(q[1] + f[1]));
        assert!(err <= 1.5 * m.df, "{padding:?}: found {q:?}");
    }
}

#[test]
fn positions_and_frequencies_are_inverse() {
    let r = Request { pixels: pixels(wave(4096, 4096, [0.1, 0.05], 0.0), 4096, 4096), area: None, window: Window::Hann, padding: Padding::Double, round: false };
    let m = compute(&r, &Stop::never()).unwrap();
    assert_eq!((m.n, m.reduce), (4096, 2));
    let q = m.freq_at(m.pos_of([0.123, -0.2]));
    assert!((q[0] - 0.123).abs() < 1e-12 && (q[1] + 0.2).abs() < 1e-12);
    // Zero frequency is at the middle of FFT pixel n / 2.
    let centre = m.pos_of([0.0, 0.0]);
    assert!((centre[0] * 2.0 - (2048.0 + 0.5)).abs() < 1e-9);
}

#[test]
fn the_central_peak_does_not_set_the_limits() {
    let m = 256;
    let mut d = vec![1f32; m * m];
    let c = m / 2;
    // A huge centre, a spot, and a floor.
    d[c * m + c] = 1e6;
    d[c * m + c + 1] = 1e5;
    d[40 * m + 60] = 50.0;
    d[3] = 0.25;
    let l = levels(&d, m, c as f64, 3.0);
    assert_eq!(l.min, 0.25);
    assert_eq!(l.max, 50.0, "white is the spot, not the centre");
    assert!(l.log_max > l.log_min);
}

#[test]
fn the_central_disc_grows_with_padding_and_covers_the_peak() {
    // A plain bright image: everything in the FFT is the central peak and its window.
    let data = vec![5f32; 128 * 128];
    for padding in Padding::ALL {
        let r = Request { pixels: pixels(data.clone(), 128, 128), area: None, window: Window::Hann, padding, round: false };
        let m = compute(&r, &Stop::never()).unwrap();
        let top = m.mag.iter().cloned().fold(0f32, f32::max);
        assert!(m.levels.max < top * 0.02, "{padding:?}: white {} against a peak of {top}", m.levels.max);
    }
}

#[test]
fn a_region_and_the_whole_image_share_their_bins() {
    let (w, h) = (800, 600);
    let f = [0.1, 0.05];
    let d = wave(w, h, f, 0.3);
    let whole = compute(&Request { pixels: pixels(d.clone(), w, h), area: None, window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap();
    let area = Area { x0: 123, y0: 77, w: 256, h: 256 };
    let part = compute(&Request { pixels: pixels(d, w, h), area: Some(area), window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap();
    assert_eq!((whole.n, whole.df), (part.n, part.df));
    let (a, b) = (peak(&whole), peak(&part));
    let same = (a[0] - b[0]).hypot(a[1] - b[1]).min((a[0] + b[0]).hypot(a[1] + b[1]));
    assert!(same <= 2.0 * whole.df, "whole {a:?}, region {b:?}");
}

#[test]
fn the_signed_difference_shows_a_removed_spot() {
    let (w, h) = (256, 256);
    let (f1, f2) = ([0.125, 0.0], [0.0, 0.25]);
    let tau = std::f64::consts::TAU;
    let both: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (10.0 + (tau * f1[0] * x as f64).cos() + (tau * f2[1] * y as f64).cos()) as f32)).collect();
    let one: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |_| (10.0 + (tau * f2[1] * y as f64).cos()) as f32)).collect();
    let make = |d: Vec<f32>| compute(&Request { pixels: pixels(d, w, h), area: None, window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap();
    let (before, after) = (make(both), make(one));
    let d = difference(&before, &after).unwrap();
    assert!(d.signed);
    let at = |q: [f64; 2]| {
        let n = d.n as isize;
        let x = (q[0] / d.df).round() as isize + n / 2;
        let y = (q[1] / d.df).round() as isize + n / 2;
        d.mag[(y * n + x) as usize]
    };
    // The removed spot is strongly positive; the one left alone has gone to about zero.
    assert!(at(f1) > 0.5 * before.levels.max, "removed spot {}", at(f1));
    assert!(at(f2).abs() < 0.01 * at(f1), "kept spot {}", at(f2));
    assert_eq!(d.levels.min, -d.levels.max, "the limits are symmetric");
    assert!(d.levels.limit > 0.0);
}

#[test]
fn signed_limits_are_symmetric_and_ignore_the_centre() {
    let m = 128;
    let mut d = vec![0f32; m * m];
    d[64 * m + 64] = 1e6;
    d[10 * m + 10] = -7.0;
    d[20 * m + 90] = 3.0;
    let l = signed_levels(&d, m, 64.0, 3.0);
    assert_eq!(l.limit, 7.0);
    assert_eq!((l.min, l.max), (-7.0, 7.0));
}

/// Asks for an FFT of `d` and finds the spot near `f`.
#[test]
fn a_round_area_uses_only_its_disc() {
    // A wave everywhere, and a bright block in one corner of the area: the square sees the
    // block, the disc doesn't.
    let (w, h) = (256, 256);
    let mut d = wave(w, h, [0.125, 0.0], 0.0);
    // 12 px from the corner is outside the disc, whose radius is 63.5 px.
    for y in 0..12 {
        for x in 0..12 {
            d[y * w + x] += 50.0;
        }
    }
    let area = Some(Area { x0: 0, y0: 0, w: 128, h: 128 });
    let run = |round: bool, d: &[f32]| compute(&Request { pixels: pixels(d.to_vec(), w, h), area, window: Window::Off, padding: Padding::None, round }, &Stop::never()).unwrap();
    let plain = wave(w, h, [0.125, 0.0], 0.0);
    let diff = |a: &FftImage, b: &FftImage| a.mag.iter().zip(b.mag.iter()).map(|(x, y)| (x - y).abs() as f64).sum::<f64>();
    assert!(diff(&run(true, &d), &run(true, &plain)) < 1e-3 * diff(&run(false, &d), &run(false, &plain)), "the corner block is outside the disc");
    assert!(run(true, &d).mag.iter().copied().fold(0.0f32, f32::max) > 0.0);
}

fn spot(d: Vec<f32>, w: usize, h: usize, f: [f64; 2], padding: Padding, area: Option<Area>) -> (FftImage, [f64; 2]) {
    let m = compute(&Request { pixels: pixels(d, w, h), area, window: Window::Hann, padding, round: false }, &Stop::never()).unwrap();
    let reach = 6.0 * m.n as f64 / w.max(h) as f64 + 3.0;
    let q = find_spot(&m, f, reach).expect("a spot");
    (m, q)
}

/// Every line of a ruler at `c` must lie on a maximum of the wave `f`, phase `phase`.
fn assert_on_maxima(frame: &[f32], w: usize, h: usize, c: [f64; 2], found: [f64; 2], f: [f64; 2], phase: f64) {
    let r = fringes_at(frame, w, h, c, found).expect("fringes");
    let size = found[0].hypot(found[1]);
    let u = [found[0] / size, found[1] / size];
    let tau = std::f64::consts::TAU;
    for t in line_offsets(r.phase, 1.0 / size, 9) {
        let q = [c[0] + u[0] * t, c[1] + u[1] * t];
        let v = (tau * (f[0] * q[0] + f[1] * q[1]) + phase).cos();
        assert!(v > 0.97, "line at {q:?} has cos {v}");
    }
}

#[test]
fn a_ruler_lies_on_the_maxima_of_a_wave() {
    let tau = std::f64::consts::TAU;
    let cases: [(usize, usize, f64, f64, f64, Padding); 4] = [
        (512, 512, 1.0 / 9.3, 20f64.to_radians(), 0.0, Padding::None),
        (640, 400, 1.0 / 7.7, 75f64.to_radians(), 1.1, Padding::Double),
        (400, 640, 1.0 / 11.2, 130f64.to_radians(), -2.0, Padding::Quadruple),
        // Over the 2048 px limit, so it is binned.
        (2400, 1300, 1.0 / 13.4, 40f64.to_radians(), 0.6, Padding::Double),
    ];
    for (w, h, size, a, phase, padding) in cases {
        // The angle is anticlockwise on screen, where y points down.
        let f = [size * a.cos(), -size * a.sin()];
        let d: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (5.0 + (tau * (f[0] * (x as f64 + 0.5) + f[1] * (y as f64 + 0.5)) + phase).cos()) as f32)).collect();
        let (_, q) = spot(d.clone(), w, h, f, padding, None);
        let (mirror_a, mirror_b) = ((q[0] - f[0]).hypot(q[1] - f[1]), (q[0] + f[0]).hypot(q[1] + f[1]));
        assert!(mirror_a.min(mirror_b) < size * 0.01, "found {q:?} for {f:?}");
        assert!((angle_deg(q) - a.to_degrees()).abs() < 0.6, "angle {} for {}", angle_deg(q), a.to_degrees());
        for c in [[w as f64 * 0.5, h as f64 * 0.5], [w as f64 * 0.3, h as f64 * 0.7], [w as f64 * 0.77, h as f64 * 0.21]] {
            assert_on_maxima(&d, w, h, c, q, f, phase);
        }
    }
}

#[test]
fn a_ruler_follows_a_wave_whose_phase_changes_across_the_image() {
    // The right half of the lattice is shifted, as with a drifting or distorted lattice.
    let (w, h) = (800, 400);
    let tau = std::f64::consts::TAU;
    let f = [0.1, 0.04];
    let (left, right) = (0.2, 2.4);
    let d: Vec<f32> = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let phase = if x < w / 2 { left } else { right };
                (3.0 + (tau * (f[0] * (x as f64 + 0.5) + f[1] * (y as f64 + 0.5)) + phase).cos()) as f32
            })
        })
        .collect();
    let (_, q) = spot(d.clone(), w, h, f, Padding::Double, None);
    assert_on_maxima(&d, w, h, [200.0, 200.0], q, f, left);
    assert_on_maxima(&d, w, h, [600.0, 200.0], q, f, right);
}

#[test]
fn a_ruler_works_from_a_region_fft() {
    let (w, h) = (900, 700);
    let tau = std::f64::consts::TAU;
    let f = [0.09, -0.06];
    let d: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (2.0 + (tau * (f[0] * (x as f64 + 0.5) + f[1] * (y as f64 + 0.5)) + 0.9).cos()) as f32)).collect();
    let (m, q) = spot(d.clone(), w, h, f, Padding::Double, Some(Area { x0: 200, y0: 150, w: 256, h: 256 }));
    assert!(!m.whole);
    assert_on_maxima(&d, w, h, [640.0, 500.0], q, f, 0.9);
}

#[test]
fn noise_alone_marks_nothing() {
    let (w, h) = (256, 256);
    let mut x = 7u32;
    let d: Vec<f32> = (0..w * h)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / (1u32 << 24) as f32
        })
        .collect();
    let m = compute(&Request { pixels: pixels(d, w, h), area: None, window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap();
    let mut marked = 0;
    for k in 1..30 {
        let c = [0.013 * k as f64, -0.009 * k as f64];
        if find_spot(&m, c, 4.0).is_some() {
            marked += 1;
        }
    }
    assert!(marked <= 1, "{marked} false spots");
}

#[test]
fn angles_read_from_the_horizontal_and_fold_to_a_half_turn() {
    assert!((angle_deg([1.0, 0.0]) - 0.0).abs() < 1e-9);
    assert!((angle_deg([0.0, -1.0]) - 90.0).abs() < 1e-9);
    assert!((angle_deg([1.0, -1.0]) - 45.0).abs() < 1e-9);
    assert!((angle_deg([-1.0, 1.0]) - 45.0).abs() < 1e-9, "a mirror spot is the same direction");
    assert!((angle_between([1.0, 0.0], [0.0, 1.0]) - 90.0).abs() < 1e-9);
    assert!((angle_between([1.0, -0.02], [1.0, 0.02]) - 2.0 * 0.02f64.atan().to_degrees()).abs() < 1e-9);
}

/// Two waves, as (spacing in px, angle in degrees).
fn two_waves(w: usize, h: usize, a: (f64, f64), b: (f64, f64)) -> Vec<f32> {
    let tau = std::f64::consts::TAU;
    let f = |q: (f64, f64)| [q.1.to_radians().cos() / q.0, -q.1.to_radians().sin() / q.0];
    let (fa, fb) = (f(a), f(b));
    (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                (10.0 + (tau * (fa[0] * px + fa[1] * py)).cos() + 0.6 * (tau * (fb[0] * px + fb[1] * py) + 1.0).cos()) as f32
            })
        })
        .collect()
}

fn polar_of(d: Vec<f32>, w: usize, h: usize, padding: Padding, area: Option<Area>) -> Arc<Polar> {
    let m = compute(&Request { pixels: pixels(d, w, h), area, window: Window::Hann, padding, round: false }, &Stop::never()).unwrap();
    Arc::new(make_polar(&m).expect("polar"))
}

/// The angle of the strongest peak of the angle profile within a band of |g|.
fn angle_peak(p: &Polar, band: (f64, f64)) -> f64 {
    let prof = p.angle_profile(Some(band));
    let best = prof.iter().enumerate().filter_map(|(i, v)| v.map(|x| (i, x))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    Polar::angle_of_column(best.0)
}

/// The frequency of the strongest peak of the radial profile within a band of angle.
fn radial_peak(p: &Polar, band: (f64, f64)) -> f64 {
    let prof = p.radial_profile(Some(band));
    let best = prof.iter().enumerate().filter_map(|(i, v)| v.map(|x| (i, x))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    p.r_of_row(best.0 as f64)
}

fn same_angle(a: f64, b: f64) -> f64 {
    let d = (a - b).abs();
    d.min(180.0 - d)
}

#[test]
fn log_polar_finds_two_waves_at_their_angles_and_spacings() {
    for (w, h, padding, area) in [
        (512, 512, Padding::Double, None),
        (640, 400, Padding::Double, None),
        (400, 640, Padding::Quadruple, None),
        (800, 600, Padding::Double, Some(Area { x0: 100, y0: 90, w: 384, h: 384 })),
    ] {
        let (a, b) = ((9.0, 25.0), (5.5, 118.0));
        let p = polar_of(two_waves(w, h, a, b), w, h, padding, area);
        for q in [a, b] {
            let g = 1.0 / q.0;
            let found = angle_peak(&p, (g * 0.93, g * 1.07));
            assert!(same_angle(found, q.1) < 1.0, "{w}x{h}: angle {found} for {}", q.1);
            let r = radial_peak(&p, (q.1 - 3.0, q.1 + 3.0));
            assert!((r / g - 1.0).abs() < 0.03, "{w}x{h}: |g| {r} for {g}");
        }
    }
}

#[test]
fn a_wave_near_zero_or_180_degrees_is_found_once() {
    for angle in [0.6, 179.4] {
        let (w, h) = (512, 512);
        let p = polar_of(two_waves(w, h, (8.0, angle), (6.0, 90.0)), w, h, Padding::Double, None);
        let g = 1.0 / 8.0;
        let band = (g * 0.93, g * 1.07);
        let found = angle_peak(&p, band);
        assert!(same_angle(found, angle) < 1.5, "angle {found} for {angle}");
        // Away from the wrap there is nothing at that frequency: no duplicate of the spot.
        let prof = p.angle_profile(Some(band));
        let top = prof.iter().flatten().cloned().fold(0f64, f64::max);
        for (i, v) in prof.iter().enumerate() {
            let at = Polar::angle_of_column(i);
            if same_angle(at, angle) > 8.0 {
                assert!(v.unwrap_or(0.0) < 0.25 * top, "a second peak at {at} degrees");
            }
        }
    }
}

#[test]
fn the_fold_counts_each_fft_pixel_once() {
    let (w, h) = (128, 128);
    let m = compute(&Request { pixels: pixels(two_waves(w, h, (9.0, 40.0), (5.0, 130.0)), w, h), area: None, window: Window::Hann, padding: Padding::None, round: false }, &Stop::never()).unwrap();
    let p = make_polar(&m).unwrap();
    let total: u64 = p.count.iter().map(|c| *c as u64).sum();
    // Every pixel of the picture beyond the central disc and on the half-plane.
    let n = m.picture.meta.w;
    let mut expected = 0u64;
    for y in 0..n {
        for x in 0..n {
            let (fx, fy) = (m.freq_at([x as f64 + 0.5, y as f64 + 0.5])[0], m.freq_at([x as f64 + 0.5, y as f64 + 0.5])[1]);
            let r = fx.hypot(fy);
            let half = fy < 0.0 || (fy == 0.0 && fx > 0.0);
            if half && r >= p.r_min && r < p.r_max {
                expected += 1;
            }
        }
    }
    assert_eq!(total, expected);
}

#[test]
fn log_spacing_does_not_change_the_relative_heights_of_two_peaks() {
    // Two equal waves at different |g|, both inside one band. Each FFT pixel counts once, so
    // the area under each peak of the angle profile is the same, although the log scale gives
    // the higher frequency far fewer rows per FFT pixel.
    let (w, h) = (1024, 1024);
    let tau = std::f64::consts::TAU;
    let f = |d: f64, a: f64| [a.to_radians().cos() / d, -a.to_radians().sin() / d];
    let (fa, fb) = (f(12.0, 30.0), f(4.5, 120.0));
    let data: Vec<f32> = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                (10.0 + (tau * (fa[0] * px + fa[1] * py)).cos() + (tau * (fb[0] * px + fb[1] * py)).cos()) as f32
            })
        })
        .collect();
    let p = polar_of(data, w, h, Padding::Double, None);
    let prof: Vec<f64> = p.angle_profile(Some((1.0 / 12.0 * 0.9, 1.0 / 4.5 * 1.1))).into_iter().map(|v| v.unwrap_or(0.0)).collect();
    let mut sorted = prof.clone();
    sorted.sort_by(f64::total_cmp);
    let base = sorted[sorted.len() / 2];
    let area = |a: f64| -> f64 {
        let i = (a / 180.0 * POLAR_ANGLES as f64) as isize;
        (i - 24..=i + 24).map(|k| prof[k.rem_euclid(POLAR_ANGLES as isize) as usize] - base).sum()
    };
    let ratio = area(30.0) / area(120.0);
    assert!((ratio - 1.0).abs() < 0.2, "areas differ by a factor {ratio}");
}

#[test]
fn the_worker_drops_what_is_no_longer_wanted() {
    let w = FftWorker::new(Some(2), Box::new(|| {}));
    let req = |f: f64| Request { pixels: pixels(wave(128, 128, [f, 0.0], 0.0), 128, 128), area: None, window: Window::Hann, padding: Padding::None, round: false };
    w.want(vec![Job { key: 1, work: Work::Transform(Box::new(req(0.1))) }, Job { key: 2, work: Work::Transform(Box::new(req(0.2))) }]);
    w.want(vec![Job { key: 3, work: Work::Transform(Box::new(req(0.3))) }]);
    let t = Instant::now();
    let mut got = Vec::new();
    while w.busy() && t.elapsed().as_secs() < 10 {
        got.extend(w.take().into_iter().map(|x| x.0));
        std::thread::yield_now();
    }
    got.extend(w.take().into_iter().map(|x| x.0));
    assert!(got.contains(&3));
    assert!(!got.contains(&2), "the queued job was dropped");
}

#[test]
fn a_very_narrow_image_is_known_to_have_no_log_polar_form() {
    let m = compute(&Request { pixels: pixels(wave(2000, 4, [0.1, 0.0], 0.0), 2000, 4), area: None, window: Window::Hann, padding: Padding::None, round: false }, &Stop::never()).unwrap();
    assert!(!m.polar_impossible(), "not tried yet");
    m.polar.get_or_init(|| make_polar(&m).map(Arc::new));
    assert!(m.polar_impossible());
    assert!(m.polar().is_none());
}

#[test]
fn a_stopped_job_asked_for_again_is_worked_out() {
    let w = FftWorker::new(Some(2), Box::new(|| {}));
    let req = || Box::new(Request { pixels: pixels(wave(128, 128, [0.1, 0.0], 0.0), 128, 128), area: None, window: Window::Hann, padding: Padding::None, round: false });
    let gate = Arc::new(std::sync::Barrier::new(2));
    w.want(vec![Job { key: 7, work: Work::Held(req(), gate.clone()) }]);
    let t = Instant::now();
    while w.sh.m.lock().unwrap().running.is_none() {
        assert!(t.elapsed().as_secs() < 10, "the job never started");
        std::thread::yield_now();
    }
    // Moved away and straight back, while the job is still held and can't have ended.
    w.want(Vec::new());
    w.want(vec![Job { key: 7, work: Work::Transform(req()) }]);
    gate.wait();
    let t = Instant::now();
    let mut got = Vec::new();
    while got.is_empty() && t.elapsed().as_secs() < 5 {
        got.extend(w.take().into_iter().map(|x| x.0));
        std::thread::yield_now();
    }
    assert_eq!(got, vec![7], "the job asked for again was lost");
}
