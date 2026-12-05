use super::*;

#[test]
fn the_kept_part_gives_what_the_whole_filter_gives() {
    let (w, h) = (96, 80);
    let mut img = white(w, h, 1.0);
    for (i, v) in img.iter_mut().enumerate() {
        let (x, y) = ((i % w) as f32, (i / w) as f32);
        *v += 3.0 * (0.7 * x + 0.3 * y).sin();
    }
    let stop = Stop::never();
    let prep = fourier_prepare(&img, w, h, &stop).unwrap();
    for s in [0.5, 1.0, 2.0] {
        assert_eq!(wiener_with(&prep, &img, s, &stop).unwrap(), wiener(&img, w, h, s, &stop).unwrap());
        assert_eq!(absf_with(&prep, &img, s, &stop).unwrap(), absf(&img, w, h, s, &stop).unwrap());
    }
}

#[test]
fn borders_are_the_quickest_fft_sizes() {
    // 2048 px and its 64 px border each side: 2304, not 2250.
    assert_eq!(fft_size_even(2048 + 128), 2304);
    assert_eq!(fft_size_even(1024 + 128), 1152);
    // On Apple silicon 4096 is quicker than 3200 or 3840 though larger; on x86 it isn't.
    assert_eq!(fft_size_even(3000 + 128), if cfg!(target_arch = "aarch64") { 4096 } else { 3200 });
    assert_eq!(fft_size_even(4096 + 128), if cfg!(target_arch = "aarch64") { 4608 } else { 4320 });
    for n in [2, 3, 17, 100, 513, 2177, 5000] {
        let m = fft_size_even(n);
        assert!(m >= n && m % 2 == 0 && m < 2 * n.max(2), "{n} -> {m}");
    }
}

fn white(w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let mut x = 987654321u32;
    let mut uniform = move || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x as f32 / u32::MAX as f32
    };
    (0..w * h)
        .map(|_| {
            let (a, b) = (uniform().max(1e-6), uniform());
            sigma * (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        })
        .collect()
}

fn wave(w: usize, h: usize, bx: f32, by: f32) -> Vec<f32> {
    (0..w * h).map(|i| (std::f32::consts::TAU * (bx * (i % w) as f32 / w as f32 + by * (i / w) as f32 / h as f32)).cos()).collect()
}

#[test]
fn a_click_snaps_to_the_spot_and_gives_it_as_cycles_across_the_image() {
    for (w, h) in [(256usize, 256usize), (320, 180)] {
        let mut a = white(w, h, 0.2);
        for (o, v) in a.iter_mut().zip(wave(w, h, 31.0, -14.0)) {
            *o += v;
        }
        let map = SpotMap::new(&a, w, h, &Stop::never()).unwrap();
        assert_eq!(map.snap(33.0, -12.0, [4.0, 4.0]), Some([31.0, -14.0]), "{w} x {h}");
        // Clicked on the mirror spot, it gives the same pair.
        assert_eq!(map.snap(-30.0, 15.0, [3.0, 3.0]), Some([31.0, -14.0]), "{w} x {h}");
    }
}

#[test]
fn a_click_is_not_pulled_to_the_bright_centre() {
    let (w, h) = (256, 256);
    // A strong slow variation, and a much weaker spot beside it.
    let mut a = white(w, h, 0.05);
    for (o, (s, v)) in a.iter_mut().zip(wave(w, h, 5.0, 0.0).iter().zip(wave(w, h, 12.0, 0.0))) {
        *o += 40.0 * s + 0.5 * v;
    }
    let map = SpotMap::new(&a, w, h, &Stop::never()).unwrap();
    assert_eq!(map.snap(11.0, 1.0, [4.0, 4.0]), Some([12.0, 0.0]));
    // Only the centre in reach: nothing to select.
    assert_eq!(map.snap(0.0, 0.0, [2.0, 2.0]), None);
}

#[test]
fn only_the_selected_spot_passes() {
    let (w, h) = (256, 256);
    let spots = [(30.0f32, 0.0f32), (15.0, 26.0), (-15.0, 26.0)];
    let mut a = white(w, h, 0.05);
    for s in spots {
        for (o, v) in a.iter_mut().zip(wave(w, h, s.0, s.1)) {
            *o += v;
        }
    }
    let size = |d: &[f32], s: (f32, f32)| {
        let sum: f32 = d.iter().zip(wave(w, h, s.0, s.1)).map(|(a, b)| a * b).sum();
        2.0 * sum / (w * h) as f32
    };
    // Selected by its mirror image.
    let o = bragg(&a, w, h, &[-15.0, -26.0], 3.0, [1.0, 1.0], &Stop::never()).unwrap();
    assert!((size(&o, spots[1]) - 1.0).abs() < 0.05, "kept {}", size(&o, spots[1]));
    assert!(size(&o, spots[0]).abs() < 0.02, "left {}", size(&o, spots[0]));
    assert!(size(&o, spots[2]).abs() < 0.02, "left {}", size(&o, spots[2]));
}

#[test]
fn the_noise_level_of_white_noise_is_its_known_power() {
    let (w, h, sigma) = (256, 192, 3.0f32);
    let n = noise_profile(&white(w, h, sigma), w, h, &Stop::never()).unwrap();
    // The transform isn't scaled, so white noise has sigma^2 x w x h power in each bin.
    let want = ((sigma * sigma) as f64 * (w * h) as f64).log10() as f32;
    let mut sorted = n.noise.clone();
    sorted.sort_by(f32::total_cmp);
    let middle = sorted[sorted.len() / 2];
    assert!((middle - want).abs() < 0.03, "noise level {middle}, expected {want}");
    assert_eq!(n.freq.len(), 128);
    assert_eq!((n.freq[0], *n.freq.last().unwrap()), (1.0 / 256.0, 0.5));
}

#[test]
fn the_smooth_part_s_spectrum_is_the_2d_one() {
    // The way it was done before: the edge jumps as an image, its 2-D FFT, divided.
    for (w, h) in [(64, 48), (45, 70), (128, 128)] {
        let src: Vec<f32> = white(w, h, 2.0).iter().enumerate().map(|(i, v)| v + (i % w) as f32 * 0.3 + (i / w) as f32 * 0.1).collect();
        let mut v = vec![0f32; w * h];
        for x in 0..w {
            let d = src[(h - 1) * w + x] - src[x];
            v[x] += d;
            v[(h - 1) * w + x] -= d;
        }
        for y in 0..h {
            let d = src[y * w + w - 1] - src[y * w];
            v[y * w] += d;
            v[y * w + w - 1] -= d;
        }
        let mut want = rfft2(&v, w, h, &Stop::never()).unwrap();
        let tau = std::f64::consts::TAU;
        for kx in 0..want.nx {
            for ky in 0..h {
                let d = 2.0 * (tau * kx as f64 / w as f64).cos() + 2.0 * (tau * ky as f64 / h as f64).cos() - 4.0;
                let z = &mut want.data[kx * h + ky];
                *z = if d.abs() < 1e-12 { C::new(0.0, 0.0) } else { *z / d as f32 };
            }
        }
        let got = smooth_spectrum(&src, w, h);
        let scale = want.data.iter().map(|z| z.norm()).fold(0f32, f32::max);
        let worst = got.data.iter().zip(&want.data).map(|(a, b)| (a - b).norm()).fold(0f32, f32::max);
        assert!(worst < 1e-4 * scale, "{w} x {h}: {worst} of {scale}");
    }
}

#[test]
fn the_filters_take_off_the_same_share_of_noise_at_any_size() {
    // On white noise with the noise level exact, Wiener at strength 1 leaves
    // E[(x - 1)^2 / x; x > 1] = E1(1) = 0.219 of the variance (x = P / N exponential). Before the
    // level was scaled to the bordered area, 128 px kept far more than 2048 px did.
    let var = |v: &[f32]| {
        let m = v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
        v.iter().map(|x| (*x as f64 - m).powi(2)).sum::<f64>() / v.len() as f64
    };
    let mut kept = vec![];
    for n in [128, 512, 2048] {
        let a = white(n, n, 3.0);
        let o = wiener(&a, n, n, 1.0, &Stop::never()).unwrap();
        kept.push(var(&o) / var(&a));
    }
    // Measured 0.175, 0.154, 0.191: the background estimate errs a little high.
    for k in &kept {
        assert!((0.12..0.26).contains(k), "share kept {kept:?}");
    }
    let spread = kept.iter().cloned().fold(f64::MIN, f64::max) - kept.iter().cloned().fold(f64::MAX, f64::min);
    assert!(spread < 0.06, "share kept {kept:?}");
    // ABSF at strength 1 takes off the mean noise amplitude: less than Wiener at 1, the same at
    // every size.
    let absf_kept: Vec<f64> = [128, 2048].iter().map(|&n| {
        let a = white(n, n, 3.0);
        var(&absf(&a, n, n, 1.0, &Stop::never()).unwrap()) / var(&a)
    }).collect();
    assert!((absf_kept[0] - absf_kept[1]).abs() < 0.05, "ABSF share kept {absf_kept:?}");
}

#[test]
fn a_lattice_spot_raises_the_fft_but_not_the_noise_level() {
    let (w, h) = (256, 256);
    let mut a = white(w, h, 1.0);
    let plain = noise_profile(&a, w, h, &Stop::never()).unwrap();
    for y in 0..h {
        for x in 0..w {
            a[y * w + x] += 4.0 * (std::f32::consts::TAU * 32.0 * x as f32 / w as f32).cos();
        }
    }
    let n = noise_profile(&a, w, h, &Stop::never()).unwrap();
    let ring = n.freq.iter().position(|f| (*f - 32.0 / 256.0).abs() < 1e-6).unwrap();
    assert!(n.power[ring] > n.noise[ring] + 0.5, "the spot should stand above the noise level");
    assert!((n.noise[ring] - plain.noise[ring]).abs() < 0.15, "the spot moved the noise level");
}
