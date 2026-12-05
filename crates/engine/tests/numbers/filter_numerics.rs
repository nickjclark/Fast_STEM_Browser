//! Numerical checks of the image filters on small synthetic images. Each test prints the
//! numbers it checks (run with `--nocapture`).

use crate::list_engine;

use std::f64::consts::{PI, TAU};
use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

use fsb_engine::filters::dsp::{self, BandShape};
use fsb_engine::filters::*;

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * a.ln()).sqrt() * (TAU * b).cos()
    }
    fn poisson(&mut self, mean: f64) -> f32 {
        let limit = (-mean).exp();
        let (mut k, mut p) = (0u32, 1.0);
        loop {
            p *= self.uniform();
            if p <= limit {
                return k as f32;
            }
            k += 1;
        }
    }
    fn counts(&mut self, n: usize, mean: f64) -> Vec<f32> {
        (0..n).map(|_| self.poisson(mean)).collect()
    }
}

/// Run a built-in filter with its default settings changed by `set`. `full` is the size of the
/// image the settings refer to; `step` is how many of its pixels one pixel of `p` covers.
fn run(id: &str, p: &Plane, full: (usize, usize), step: f64, set: impl FnOnce(&mut Params)) -> (Result<Vec<f32>, FilterError>, Option<String>) {
    let f = Registry::builtin().get(id).unwrap();
    let info = ImageInfo { w: full.0, h: full.1, ..Default::default() };
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    set(&mut v);
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let cx = Cx { info: &info, step, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    let out = f.apply(p, &v, &cx);
    (out, note.into_inner().unwrap())
}

fn mean(a: &[f32]) -> f64 {
    a.iter().map(|v| *v as f64).sum::<f64>() / a.len() as f64
}

fn std(a: &[f64]) -> f64 {
    let m = a.iter().sum::<f64>() / a.len() as f64;
    (a.iter().map(|v| (v - m).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

/// Standard deviation of the mean of each row.
fn line_std(a: &[f32], w: usize) -> f64 {
    std(&a.chunks(w).map(mean).collect::<Vec<_>>())
}

fn correlation(a: &[f32], b: &[f32]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (p, q) = (*x as f64 - ma, *y as f64 - mb);
        ab += p * q;
        aa += p * p;
        bb += q * q;
    }
    ab / (aa * bb).sqrt().max(1e-300)
}

/// A cosine with a whole number of cycles across an n x n image.
fn wave(n: usize, kx: i32, ky: i32, amp: f64) -> Vec<f64> {
    let mut o = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            o.push(amp * (TAU * (kx as f64 * x as f64 + ky as f64 * y as f64) / n as f64).cos());
        }
    }
    o
}

/// Amplitude of one Fourier component of an n x n image.
fn component(a: &[f32], n: usize, kx: i32, ky: i32) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for y in 0..n {
        for x in 0..n {
            let t = TAU * (kx as f64 * x as f64 + ky as f64 * y as f64) / n as f64;
            re += a[y * n + x] as f64 * t.cos();
            im += a[y * n + x] as f64 * t.sin();
        }
    }
    2.0 * re.hypot(im) / (n * n) as f64
}

// ---------------------------------------------------------------- A8 despike

#[test]
fn despike_keeps_low_dose_counts_and_removes_hot_pixels() {
    let (n, st) = (256, Stop::never());
    let mut rng = Rng(11);
    let hot: Vec<usize> = (0..40).map(|i| 300 + i * 1609).collect();
    let check = |name: &str, a: &[f32], spike: f32, limit: f32| {
        let o = dsp::despike(a, n, n, 8.0, &st).unwrap();
        let kept = o.iter().map(|v| *v as f64).sum::<f64>() / a.iter().map(|v| *v as f64).sum::<f64>();
        let changed = o.iter().zip(a).filter(|(p, q)| p != q).count() as f64 / a.len() as f64;
        let mut b = a.to_vec();
        for &i in &hot {
            b[i] = spike;
        }
        let f = dsp::despike(&b, n, n, 8.0, &st).unwrap();
        let removed = hot.iter().filter(|&&i| f[i] < limit).count();
        println!("{name}: signal kept {:.2} %, pixels changed {:.3} %, hot pixels removed {removed}/{}", kept * 100.0, changed * 100.0, hot.len());
        assert!((kept - 1.0).abs() < 0.005, "{name}: kept {kept}");
        assert!(changed < 0.002, "{name}: changed {changed}");
        assert_eq!(removed, hot.len(), "{name}");
    };
    for m in [0.01, 0.1, 0.3, 1.0, 5.0, 50.0] {
        let a = rng.counts(n * n, m);
        check(&format!("{m} counts/px"), &a, 2000.0, 400.0);
    }
    // Counts in calibrated units, with an offset.
    let a: Vec<f32> = rng.counts(n * n, 0.3).iter().map(|v| 5.0 + 0.37 * v).collect();
    check("calibrated counts", &a, 500.0, 100.0);
    // Continuous images, at two very different scales.
    let a: Vec<f32> = (0..n * n).map(|_| (100.0 + 5.0 * rng.normal()) as f32).collect();
    check("float, mean 100", &a, 400.0, 200.0);
    let a: Vec<f32> = (0..n * n).map(|_| (1e-3 + 2e-5 * rng.normal()) as f32).collect();
    check("float, mean 0.001", &a, 0.01, 0.002);
}

// ---------------------------------------------------------------- A9 scan lines

#[test]
fn scan_lines_add_no_stripes_and_still_remove_line_errors() {
    let (n, st) = (512, Stop::never());
    let o = scanline::Options { brightness: true, shift: false, strength: 1.0 };
    let mut rng = Rng(21);
    for m in [0.5, 0.69, 1.5, 3.7, 20.0] {
        let a = rng.counts(n * n, m);
        let f = scanline::correct(&a, n, n, false, o, &st).unwrap().image;
        let (b, c) = (line_std(&a, n), line_std(&f, n));
        println!("{m} counts/px, no line errors: line variation {b:.4} before, {c:.4} after ({:.2} x)", c / b);
        assert!(c < 1.2 * b, "{m}: {b} to {c}");
    }
    for m in [2.0, 20.0] {
        let clean = rng.counts(n * n, m);
        let err: Vec<f32> = (0..n).map(|_| (2.0 * (rng.uniform() - 0.5)) as f32).collect();
        let a: Vec<f32> = clean.iter().enumerate().map(|(i, v)| v + err[i / n]).collect();
        let f = scanline::correct(&a, n, n, false, o, &st).unwrap().image;
        let (b, c) = (line_std(&a, n), line_std(&f, n));
        println!("{m} counts/px, known line errors: line variation {b:.4} before, {c:.4} after");
        assert!(c < 0.3 * b, "{m}: {b} to {c}");
    }
}

// ---------------------------------------------------------------- A11 ABSF

#[test]
fn absf_keeps_weak_reflections_beside_strong_ones() {
    let (n, st) = (256, Stop::never());
    let spots = [(35, 0), (18, 30), (-17, 30)];
    let (wx, wy) = (32, 15); // the same ring as the strong spots
    for weak in [0.02, 0.05, 0.1] {
        let mut rng = Rng(31);
        let mut clean = vec![0f64; n * n];
        for &(x, y) in &spots {
            clean.iter_mut().zip(wave(n, x, y, 1.0)).for_each(|(a, b)| *a += b);
        }
        clean.iter_mut().zip(wave(n, wx, wy, weak)).for_each(|(a, b)| *a += b);
        let a: Vec<f32> = clean.iter().map(|v| (v + 0.6 * rng.normal()) as f32).collect();
        let o = spectral::absf(&a, n, n, 1.0, &st).unwrap();
        let kept = component(&o, n, wx, wy) / component(&a, n, wx, wy);
        let err = |x: &[f32]| (x.iter().zip(&clean).map(|(p, q)| (*p as f64 - q).powi(2)).sum::<f64>() / (n * n) as f64).sqrt();
        println!("weak spot {weak}: {:.1} % kept, error against the clean image {:.3} before, {:.3} after", kept * 100.0, err(&a), err(&o));
        // Since the noise level is scaled to the bordered FFT (28 Nov) the whole noise comes off:
        // the error falls to 0.14 of 0.6, against 0.26 before, and the faintest spot, at the noise
        // floor, keeps 54 % instead of 67 %.
        assert!(kept > if weak < 0.03 { 0.45 } else { 0.8 }, "{weak}: kept {kept}");
        assert!(err(&o) < 0.3 * err(&a), "noise must still be reduced");
    }
}

// ---------------------------------------------------------------- local Wiener

#[test]
fn local_wiener_is_scipys_formula_with_mirrored_edges() {
    let (w, h, r) = (37, 23, 2);
    let mut rng = Rng(7);
    // Large values with small noise, so the variance would lose digits if summed raw.
    let a: Vec<f32> = (0..w * h).map(|i| (5000.0 + 40.0 * ((i % w) as f64 * 0.3).sin() + 3.0 * rng.normal()) as f32).collect();
    let refl = |i: isize, n: usize| dsp::reflect(i, n);
    let k = (2 * r + 1) as f64;
    let (mut mean, mut var) = (vec![0f64; w * h], vec![0f64; w * h]);
    for y in 0..h {
        for x in 0..w {
            let mut v = vec![];
            for dy in -(r as isize)..=(r as isize) {
                for dx in -(r as isize)..=(r as isize) {
                    v.push(a[refl(y as isize + dy, h) * w + refl(x as isize + dx, w)] as f64);
                }
            }
            let m = v.iter().sum::<f64>() / (k * k);
            mean[y * w + x] = m;
            var[y * w + x] = v.iter().map(|q| (q - m).powi(2)).sum::<f64>() / (k * k);
        }
    }
    for strength in [1.0, 0.5, 2.0] {
        let noise = strength * var.iter().sum::<f64>() / (w * h) as f64;
        let got = dsp::local_wiener(&a, w, h, r, strength, &Stop::never()).unwrap();
        for i in 0..w * h {
            let want = if var[i] > noise { mean[i] + (a[i] as f64 - mean[i]) * (1.0 - noise / var[i]) } else { mean[i] };
            assert!((got[i] as f64 - want).abs() < 2e-3, "strength {strength}, pixel {i}: {} against {want}", got[i]);
        }
    }
    // Strength 0 takes nothing off.
    let same = dsp::local_wiener(&a, w, h, r, 0.0, &Stop::never()).unwrap();
    assert!(same.iter().zip(&a).all(|(p, q)| (p - q).abs() < 2e-3));
}

// ---------------------------------------------------------------- A12 band-pass

#[test]
fn a_band_given_the_wrong_way_round_is_taken_in_order() {
    let n = 256;
    let mut a = vec![10f64; n * n];
    for (kx, ky) in [(20, 0), (10, 17), (3, 2)] {
        a.iter_mut().zip(wave(n, kx, ky, 1.0)).for_each(|(p, q)| *p += q);
    }
    let a: Vec<f32> = a.iter().map(|v| *v as f32).collect();
    let p = Plane::new(n, n, a.clone());
    // A band given the wrong way round (smallest larger than largest) is taken in order: the
    // same image as the band the right way round, and the plot shows that band.
    let band = |fine: f64, coarse: f64| {
        move |v: &mut Params| {
            v[0] = Value::Choice(2);
            v[1] = Value::Num(2.0);
            v[2] = Value::Num(fine);
            v[3] = Value::Num(coarse);
        }
    };
    let crossed = run("fft", &p, (n, n), 1.0, band(32.0, 8.0)).0.unwrap();
    let ordered = run("fft", &p, (n, n), 1.0, band(8.0, 32.0)).0.unwrap();
    assert_eq!(crossed, ordered);
    let c = correlation(&crossed, &a);
    println!("crossed cut-offs, taken in order: correlation with the input {c:.3}");
    let f = Registry::builtin().get("fft").unwrap();
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    band(32.0, 8.0)(&mut v);
    let plot = f.plot(&v, &info).unwrap();
    for i in 0..=500 {
        let f = i as f64 / 1000.0;
        assert_eq!((plot.response)(f), dsp::band_gain(f, Some(8.0), Some(32.0), BandShape::Butterworth(2)));
    }
    // The band passes what lies inside it.
    let g = dsp::band_gain(1.0 / 16.0, Some(8.0), Some(32.0), BandShape::Butterworth(2));
    assert!(g > 0.5, "{g}");
}

// ---------------------------------------------------------------- Bragg: hand-selected spots

fn three_spots(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut a: Vec<f64> = (0..n * n).map(|_| 0.05 * rng.normal()).collect();
    for (kx, ky) in [(30, 0), (15, 26), (-15, 26)] {
        a.iter_mut().zip(wave(n, kx, ky, 1.0)).for_each(|(p, q)| *p += q);
    }
    a.iter().map(|v| *v as f32).collect()
}

/// Spots given as cycles across a `w` x `h` image, kept.
fn spots_value(spots: &[f64], w: usize, h: usize) -> Value {
    let list: Vec<bragg::Object> = spots.chunks_exact(2).map(|s| bragg::Object::spot([s[0] / w as f64, s[1] / h as f64], true)).collect();
    bragg::to_value(&list)
}

fn select(spots: &[f64], w: usize, h: usize) -> impl FnOnce(&mut Params) + '_ {
    move |v: &mut Params| v[bragg::OBJECTS] = spots_value(spots, w, h)
}

#[test]
fn bragg_with_no_spots_leaves_the_image_unchanged() {
    let n = 128;
    let a = three_spots(n, 41);
    let (out, _) = run("bragg", &Plane::new(n, n, a.clone()), (n, n), 1.0, |_| {});
    assert_eq!(out.unwrap(), a, "strong spots must not be picked by themselves");
    let f = Registry::builtin().get("bragg").unwrap();
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    assert!(bragg::objects(&v[bragg::OBJECTS]).is_empty(), "a new layer has no spots");
    assert!(f.fft_beside());
}

#[test]
fn bragg_keeps_only_the_selected_spots() {
    let n = 256;
    let a = three_spots(n, 43);
    let (o, _) = run("bragg", &Plane::new(n, n, a.clone()), (n, n), 1.0, select(&[15.0, 26.0], n, n));
    let o = o.unwrap();
    let kept = |kx, ky| component(&o, n, kx, ky) / component(&a, n, kx, ky);
    println!("selected {:.3}, others {:.4} and {:.4}", kept(15, 26), kept(30, 0), kept(-15, 26));
    assert!(kept(15, 26) > 0.95);
    assert!(kept(30, 0) < 0.02 && kept(-15, 26) < 0.02);
    // A weak spot is kept when it is the one chosen, whatever is stronger.
    let mut b = a.clone();
    b.iter_mut().zip(wave(n, 41, 17, 0.02)).for_each(|(p, q)| *p += q as f32);
    let (o, _) = run("bragg", &Plane::new(n, n, b.clone()), (n, n), 1.0, select(&[41.0, 17.0], n, n));
    let o = o.unwrap();
    assert!(component(&o, n, 41, 17) > 0.8 * component(&b, n, 41, 17));
    assert!(component(&o, n, 30, 0) < 0.02);
}

#[test]
fn bragg_removes_a_spot_and_keeps_a_whole_lattice() {
    let n = 256;
    let a = three_spots(n, 53);
    let f = |b: f64| b / n as f64;
    let kept = |o: &[f32], kx, ky| component(o, n, kx, ky) / component(&a, n, kx, ky);
    // Removing one spot leaves the others.
    let rm = bragg::to_value(&[bragg::Object::spot([f(15.0), f(26.0)], false)]);
    let (o, _) = run("bragg", &Plane::new(n, n, a.clone()), (n, n), 1.0, |v| v[bragg::OBJECTS] = rm);
    let o = o.unwrap();
    println!("removed {:.4}, others {:.3} and {:.3}", kept(&o, 15, 26), kept(&o, 30, 0), kept(&o, -15, 26));
    assert!(kept(&o, 15, 26) < 0.02);
    assert!(kept(&o, 30, 0) > 0.95 && kept(&o, -15, 26) > 0.95);
    // The three spots are one hexagonal lattice: keeping it keeps all of them.
    let lat = bragg::to_value(&[bragg::Object::lattice(fsb_engine::lattice::LatticeKind::Hexagonal, [[f(30.0), 0.0], [f(15.0), f(26.0)]], 1, true)]);
    let (o, _) = run("bragg", &Plane::new(n, n, a.clone()), (n, n), 1.0, |v| v[bragg::OBJECTS] = lat);
    let o = o.unwrap();
    for (kx, ky) in [(30, 0), (15, 26), (-15, 26)] {
        assert!(kept(&o, kx, ky) > 0.95, "({kx} {ky}) {}", kept(&o, kx, ky));
    }
}

#[test]
fn bragg_gives_a_saved_result_equal_to_the_one_on_screen() {
    let n = 256;
    let a = three_spots(n, 47);
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let mut layer = Layer::new(Registry::builtin().get("bragg").unwrap(), &info);
    layer.params[bragg::OBJECTS] = spots_value(&[30.0, 0.0], n, n);
    let (on_screen, _) = run("bragg", &Plane::new(n, n, a.clone()), (n, n), 1.0, select(&[30.0, 0.0], n, n));
    let (saved, failure) = list_engine::run_list(Plane::new(n, n, a), &info, &[layer], false, true);
    assert!(failure.is_none());
    assert_eq!(saved.as_slice(), on_screen.unwrap().as_slice());
}

#[test]
fn bragg_selects_the_same_spots_on_a_reduced_preview() {
    // Sizes that don't divide evenly, so that the preview's last pixel is a part-pixel.
    for (w, h, k) in [(512usize, 512usize, 2usize), (517, 389, 2), (1001, 603, 3)] {
        let wave_at = |bx: f64, by: f64| -> Vec<f32> {
            (0..w * h).map(|i| (TAU * (bx * (i % w) as f64 / w as f64 + by * (i / w) as f64 / h as f64)).cos() as f32).collect()
        };
        let (keep, drop) = (wave_at(20.0, 9.0), wave_at(33.0, -21.0));
        let a: Vec<f32> = keep.iter().zip(&drop).map(|(p, q)| 5.0 + p + q).collect();
        let spots = [20.0, 9.0];
        let (full, _) = run("bragg", &Plane::new(w, h, a.clone()), (w, h), 1.0, select(&spots, w, h));
        let full = full.unwrap();
        let (small, sw, sh) = dsp::box_down(&a, w, h, k);
        let (preview, _) = run("bragg", &Plane::new(sw, sh, small), (w, h), k as f64, select(&spots, w, h));
        let preview = preview.unwrap();
        let (reduced, _, _) = dsp::box_down(&full, w, h, k);
        let (mut e, mut s) = (0f64, 0f64);
        // The edges of a part-pixel differ, so compare away from them.
        for y in 8..sh - 8 {
            for x in 8..sw - 8 {
                e += (preview[y * sw + x] as f64 - reduced[y * sw + x] as f64).powi(2);
                s += (reduced[y * sw + x] as f64 - 5.0).powi(2);
            }
        }
        let error = (e / s).sqrt();
        println!("{w} x {h} reduced by {k}: preview differs from the full result by {error:.4}");
        assert!(error < 0.05, "{w} x {h}: {error}");
    }
}

// ---------------------------------------------------------------- A14 NaN and infinity

// ---------------------------------------------------------------- A15 mains with line sync

/// Amplitude at `f` cycles per pixel of the sideways displacement of the (1/8, 1/16) lattice
/// component, from its unsmoothed phase over a whole number of cycles.
fn wobble(a: &[f32], w: usize, h: usize, f: f64) -> f64 {
    let (m, n) = (40, ((((w - 80) as f64 * f).floor() / f).round()) as usize);
    let (mut d, mut last, mut turns) = (Vec::with_capacity(n), 0f64, 0f64);
    for x in m..m + n {
        let (mut re, mut im) = (0.0, 0.0);
        for y in 0..h {
            let t = TAU * (x as f64 / 8.0 + y as f64 / 16.0);
            re += a[y * w + x] as f64 * t.cos();
            im += a[y * w + x] as f64 * t.sin();
        }
        let ph = im.atan2(re);
        if x > m {
            turns -= ((ph - last) / TAU).round();
        }
        last = ph;
        d.push((ph / TAU + turns) * 8.0);
    }
    let centre = d.iter().sum::<f64>() / n as f64;
    let (mut c, mut s) = (0.0, 0.0);
    for (i, v) in d.iter().enumerate() {
        c += (v - centre) * (TAU * f * i as f64).cos();
        s += (v - centre) * (TAU * f * i as f64).sin();
    }
    2.0 * c.hypot(s) / n as f64
}

#[test]
fn mains_measures_a_known_wobble_with_line_sync() {
    let (w, h, st) = (1024, 512, Stop::never());
    let mut rng = Rng(61);
    for (dwell, amp, noise) in [(100e-6, 1.0, 0.0), (200e-6, 1.0, 0.0), (100e-6, 0.5, 0.0), (200e-6, 0.5, 0.0), (100e-6, 1.0, 1.0), (200e-6, 1.0, 1.0)] {
        let mut a = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let u = x as f64 + amp * (TAU * 150.0 * x as f64 * dwell + 0.4).cos();
                let (p, q) = (TAU * (u / 8.0 + y as f64 / 16.0), TAU * (u / 8.0 - y as f64 / 32.0));
                a[y * w + x] = (10.0 + p.cos() + q.cos() + noise * rng.normal()) as f32;
            }
        }
        let t = mains::Timing { dwell_s: dwell, line_s: 0.12, sync: true, mains_hz: 50.0 };
        let m = mains::measure(&a, w, h, t, &[3], &st, &|_| {}).unwrap();
        let g = &m.harmonics[0];
        let fixed = mains::resample(&a, &m, 1.0, false, &st).unwrap();
        let left = mains::residual(&fixed, &m, &st).unwrap()[0];
        let f = 150.0 * dwell;
        let (start, end) = (wobble(&a, w, h, f), wobble(&fixed, w, h, f));
        println!("dwell {:.0} us, noise {noise}, true {amp} px ({start:.3} in the image): measured {:.3} px, usable {}, reported left {left:.3} px, really left {end:.3} px", dwell * 1e6, g.amp_px, g.usable);
        assert!(g.usable);
        assert!((g.amp_px - amp).abs() < 0.07 * amp, "measured {} of {amp}", g.amp_px);
        assert!(left < 0.15 * amp, "left {left} of {amp}");
        assert!(end < 0.15 * amp, "really left {end} of {amp}");
    }
}

// ---------------------------------------------------------------- A16 rolling-ball preview

#[test]
fn rolling_ball_preview_matches_the_final_result() {
    let n = 512;
    let mut a = vec![0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let (u, v) = (x as f64 / n as f64, y as f64 / n as f64);
            let hills = 40.0 * (PI * u).sin() * (PI * v).sin() + 12.0 * (TAU * 2.0 * u).cos();
            let spots = 60.0 * ((TAU * x as f64 / 40.0).cos() * (TAU * y as f64 / 40.0).cos()).max(0.0).powi(8);
            a[y * n + x] = (hills + spots) as f32;
        }
    }
    let ball = |v: &mut Params| {
        v[0] = Value::Choice(3);
        v[3] = Value::Num(128.0);
    };
    let full = run("flatten", &Plane::new(n, n, a.clone()), (n, n), 1.0, ball).0.unwrap();
    let (small, sw, sh) = dsp::box_down(&a, n, n, 4);
    let preview = run("flatten", &Plane::new(sw, sh, small), (n, n), 4.0, ball).0.unwrap();
    let (reduced, _, _) = dsp::box_down(&full, n, n, 4);
    let span = a.iter().fold(f32::MIN, |p, q| p.max(*q)) - a.iter().fold(f32::MAX, |p, q| p.min(*q));
    let e: Vec<f64> = preview.iter().zip(&reduced).map(|(p, q)| (*p - *q).abs() as f64 / span as f64).collect();
    let rms = (e.iter().map(|v| v * v).sum::<f64>() / e.len() as f64).sqrt();
    let worst = e.iter().copied().fold(0.0, f64::max);
    println!("preview against final result, as a share of the image range: RMS {rms:.4}, worst {worst:.4}");
    assert!(rms < 0.015, "RMS {rms}");
    assert!(worst < 0.06, "worst {worst}");
}

/// Rolling ball rests on single dark pixels, so it must not be previewed from an averaged image.
#[test]
fn only_rolling_ball_flatten_needs_the_full_image() {
    let info = fsb_engine::filters::ImageInfo { w: 64, h: 64, channels: vec!["A".into()], ..Default::default() };
    let f = fsb_engine::filters::Registry::builtin().get("flatten").unwrap();
    let mut v = fsb_engine::filters::Layer::new(f.clone(), &info).params;
    for (method, full) in [(0, false), (1, false), (2, false), (3, true)] {
        v[0] = fsb_engine::filters::Value::Choice(method);
        assert_eq!(f.full_only(&v), full, "method {method}");
    }
}


// ---------------------------------------------------------------- A10 FFT edges

/// A lattice that doesn't fit the image, so its rows don't line up across opposite edges.
fn off_grid_lattice(n: usize) -> Vec<f64> {
    let spots = [(0.1037, 0.0213), (0.0334, 0.1006), (-0.0703, 0.0793)];
    (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f64, (i / n) as f64);
            spots.iter().map(|(a, b)| (TAU * (a * x + b * y)).cos()).sum()
        })
        .collect()
}

/// The three spots of [`off_grid_lattice`], at their nearest FFT bins.
fn off_grid_spots(n: usize) -> Vec<f64> {
    [(0.1037f64, 0.0213f64), (0.0334, 0.1006), (-0.0703, 0.0793)].iter().flat_map(|(a, b)| [(a * n as f64).round(), (b * n as f64).round()]).collect()
}

fn edge_and_middle(o: &[f32], clean: &[f64], n: usize) -> (f64, f64) {
    let (mut e, mut ne, mut m, mut nm) = (0.0, 0.0, 0.0, 0.0);
    for y in 0..n {
        for x in 0..n {
            let d = x.min(y).min(n - 1 - x).min(n - 1 - y);
            let v = (o[y * n + x] as f64 - clean[y * n + x]).powi(2);
            if d < 3 {
                e += v;
                ne += 1.0;
            } else if d >= 48 {
                m += v;
                nm += 1.0;
            }
        }
    }
    ((e / ne).sqrt(), (m / nm).sqrt())
}

#[test]
fn fft_filters_keep_the_lattice_up_to_the_edges() {
    let (n, st) = (384, Stop::never());
    let clean = off_grid_lattice(n);
    let mut rng = Rng(51);
    let a: Vec<f32> = clean.iter().map(|v| (v + 0.5 * rng.normal()) as f32).collect();
    let results = [
        ("ABSF", spectral::absf(&a, n, n, 1.0, &st).unwrap(), 2.0),
        ("Wiener", spectral::wiener(&a, n, n, 1.0, &st).unwrap(), 2.0),
        ("Bragg", spectral::bragg(&a, n, n, &off_grid_spots(n), 4.0, [1.0, 1.0], &st).unwrap(), 2.5),
    ];
    let (noisy_edge, _) = edge_and_middle(&a, &clean, n);
    for (name, o, limit) in results {
        let (e, m) = edge_and_middle(&o, &clean, n);
        println!("{name}: error at the edge {e:.3}, middle {m:.3}, input {noisy_edge:.3}");
        assert!(e < limit * m, "{name}: edge {e}, middle {m}");
        assert!(e < noisy_edge, "{name}: edge {e} is no better than the input {noisy_edge}");
    }
}

#[test]
fn fft_filters_leave_a_flat_image_flat_at_any_size() {
    let st = Stop::never();
    for (w, h) in [(64, 64), (101, 37), (17, 256)] {
        let a = vec![7f32; w * h];
        for o in [spectral::absf(&a, w, h, 1.0, &st).unwrap(), spectral::wiener(&a, w, h, 1.0, &st).unwrap()] {
            assert_eq!(o.len(), w * h);
            assert!(o.iter().all(|v| (v - 7.0).abs() < 1e-3), "{w} x {h}");
        }
    }
}

#[test]
fn the_fft_picture_has_its_spots_in_the_right_places() {
    let n = 128;
    let a: Vec<f32> = wave(n, 20, -9, 1.0).iter().map(|v| *v as f32).collect();
    let (p, side) = spectral::fft_picture(&a, n, n, 2048, &Stop::never()).unwrap();
    assert_eq!(side, n);
    let best = p.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
    let (x, y) = ((best % n) as isize - 64, (best / n) as isize - 64);
    println!("brightest spot at {x}, {y}");
    assert!((x, y) == (20, -9) || (x, y) == (-20, 9), "{x}, {y}");
}

/// A mask that keeps one spot gives that spot's fringes and the mean, with no background left
/// near the edges.
#[test]
fn bragg_leaves_no_background_smear_at_the_edges() {
    let n = 384;
    let (fx, fy) = (0.1037, 0.0213);
    let spot = [fx * n as f64, fy * n as f64];
    let fringes: Vec<f64> = (0..n * n).map(|i| (TAU * (fx * (i % n) as f64 + fy * (i / n) as f64)).cos()).collect();
    // A strong slope and a bright patch by one edge, neither of which the spot contains.
    let background = |i: usize| {
        let (x, y) = ((i % n) as f64 / n as f64, (i / n) as f64 / n as f64);
        8.0 * x + 5.0 * y + 6.0 * (-((x - 0.95).powi(2) + (y - 0.6).powi(2)) / 0.01).exp()
    };
    let a: Vec<f32> = (0..n * n).map(|i| (fringes[i] + background(i)) as f32).collect();
    let o = spectral::bragg(&a, n, n, &spot, 4.0, [1.0, 1.0], &Stop::never()).unwrap();
    let m = mean(&a);
    let clean: Vec<f64> = fringes.iter().map(|v| v + m).collect();
    let (edge, middle) = edge_and_middle(&o, &clean, n);
    println!("error against fringes plus the mean: edge {edge:.3}, middle {middle:.3}");
    assert!(edge < 0.5, "edge {edge}");
    assert!(middle < 0.25, "middle {middle}");
}

// ---------------------------------------------------------------- FFT filter: Low, Band and High

/// A cosine that is one function of the image's cosine transform: `k` half-periods across `n`
/// pixels along x, so its period is `2 n / k` pixels.
fn half_periods(n: usize, k: usize, amplitude: f64) -> Vec<f64> {
    (0..n * n).map(|at| amplitude * (PI * k as f64 * ((at % n) as f64 + 0.5) / n as f64).cos()).collect()
}

/// How much of the cosine with `k` half-periods a plane holds: its amplitude.
fn held(part: &[f32], n: usize, k: usize) -> f64 {
    let basis = half_periods(n, k, 1.0);
    2.0 * part.iter().zip(&basis).map(|(p, b)| *p as f64 * b).sum::<f64>() / (n * n) as f64
}

/// A mean and three cosines of periods 64, 16 and 4 pixels, of amplitudes 3, 2 and 1.
fn three_waves(n: usize) -> Vec<f32> {
    let mut a = vec![100.0f64; n * n];
    for (k, amplitude) in [(4, 3.0), (16, 2.0), (64, 1.0)] {
        a.iter_mut().zip(half_periods(n, k, amplitude)).for_each(|(p, q)| *p += q);
    }
    a.iter().map(|v| *v as f32).collect()
}

/// The FFT filter's settings: Keep, Sharpness 4, the cut-offs in pixels of the full image, and
/// the part (0 the result, 1 Low, 2 Band, 3 High).
fn fft_with(keep: usize, fine: f64, coarse: f64, part: usize) -> impl FnOnce(&mut Params) {
    move |v: &mut Params| {
        v[0] = Value::Choice(keep);
        v[1] = Value::Num(4.0);
        v[2] = Value::Num(fine);
        v[3] = Value::Num(coarse);
        v[4] = Value::Choice(part);
    }
}

fn range_of(a: &[f32]) -> f64 {
    let (lo, hi) = a.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    (hi - lo) as f64
}

/// Low, Band and High of one image, as the filter gives them.
fn parts(p: &Plane, full: usize, step: f64, fine: f64, coarse: f64) -> [Vec<f32>; 3] {
    [1, 2, 3].map(|part| run("fft", p, (full, full), step, fft_with(2, fine, coarse, part)).0.unwrap())
}

#[test]
fn the_fft_filter_s_low_band_and_high_add_back_to_the_image_each_holding_its_own_waves() {
    let n = 128;
    let a = three_waves(n);
    let p = Plane::new(n, n, a.clone());
    // Full size, and a copy reduced by 2 whose cut-offs are given in pixels of the full image.
    for (full, step, fine, coarse) in [(n, 1.0, 8.0, 32.0), (2 * n, 2.0, 16.0, 64.0)] {
        let [low, band, high] = parts(&p, full, step, fine, coarse);
        let worst = (0..n * n).map(|k| (low[k] + band[k] + high[k] - a[k]).abs()).fold(0.0, f32::max) as f64;
        assert!(worst < 1e-5 * range_of(&a), "step {step}: the parts are {worst} from the image");
        let [(l1, b1, h1), (l2, b2, h2), (l3, b3, h3)] = [4, 16, 64].map(|k| (held(&low, n, k), held(&band, n, k), held(&high, n, k)));
        println!("step {step}: wave of period 64 in Low {:.3}; 16 in Band {:.3}; 4 in High {:.3}", l1 / 3.0, b2 / 2.0, h3);
        assert!(l1 > 0.9 * 3.0 && b2 > 0.9 * 2.0 && h3 > 0.9 * 1.0, "{l1} {b2} {h3}");
        // And little of any wave in a part that isn't its own.
        assert!(b1.abs() < 0.3 && h1.abs() < 0.3 && l2.abs() < 0.2 && h2.abs() < 0.2 && l3.abs() < 0.1 && b3.abs() < 0.1, "{b1} {h1} {l2} {h2} {l3} {b3}");
        // The mean is in Low.
        assert!((mean(&low) - 100.0).abs() < 1e-3 && mean(&band).abs() < 1e-3 && mean(&high).abs() < 1e-3);
    }
}

#[test]
fn with_one_cut_off_the_fft_filter_s_low_and_high_add_back_and_low_pass_is_its_low() {
    let n = 128;
    let a = three_waves(n);
    let p = Plane::new(n, n, a.clone());
    for (keep, fine, coarse) in [(0, 8.0, 99.0), (1, 99.0, 32.0)] {
        let get = |part: usize| run("fft", &p, (n, n), 1.0, fft_with(keep, fine, coarse, part)).0.unwrap();
        let (result, low, high) = (get(0), get(1), get(3));
        let tol = (1e-5 * range_of(&a)) as f32;
        assert!((0..n * n).all(|k| ((low[k] + high[k]) - a[k]).abs() < tol));
        if keep == 0 {
            // Keeping the low part is Low: the same pixels.
            assert_eq!(result.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), low.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        // A part that has no band to give: nothing is made.
        assert!(run("fft", &p, (n, n), 1.0, fft_with(keep, fine, coarse, 2)).0.is_err());
    }
}

#[test]
fn the_fft_filter_s_result_is_the_same_pixels_for_every_keep_whatever_part_the_settings_could_ask() {
    let n = 128;
    let a = three_waves(n);
    let p = Plane::new(n, n, a.clone());
    let stop = Stop::never();
    for (keep, fine, coarse, cuts) in [(0, 8.0, 99.0, (Some(8.0), None)), (1, 99.0, 32.0, (None, Some(32.0))), (2, 8.0, 32.0, (Some(8.0), Some(32.0)))] {
        let want = dsp::bandpass(&a, n, n, cuts.0, cuts.1, BandShape::Butterworth(4), &stop).unwrap();
        let got = run("fft", &p, (n, n), 1.0, fft_with(keep, fine, coarse, 0)).0.unwrap();
        assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "keep {keep}");
        // A list saved with four settings gives the same.
        let old = run("fft", &p, (n, n), 1.0, |v| {
            fft_with(keep, fine, coarse, 0)(v);
            v.truncate(4);
        })
        .0
        .unwrap();
        assert_eq!(old, got, "keep {keep}, four settings");
    }
}

#[test]
fn the_fft_filter_has_the_parts_as_outputs_but_saves_only_the_result() {
    let reg = Registry::builtin();
    let f = reg.get("fft").unwrap();
    let info = ImageInfo { w: 64, h: 64, ..Default::default() };
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    let names = |v: &Params| f.outputs(v).unwrap().each.into_iter().map(|e| (e.0, e.1, e.2)).collect::<Vec<_>>();
    let all = |k: &[(usize, &str, &str)]| k.iter().map(|e| (e.0, e.1.to_string(), e.2.to_string())).collect::<Vec<_>>();
    assert_eq!(names(&v), all(&[(0, "", "Result"), (1, "_low", "Low"), (2, "_band", "Band"), (3, "_high", "High")]));
    // One cut-off: two parts.
    v[0] = Value::Choice(0);
    assert_eq!(names(&v), all(&[(0, "", "Result"), (1, "_low", "Low"), (3, "_high", "High")]));
    v[0] = Value::Choice(1);
    assert_eq!(names(&v), all(&[(0, "", "Result"), (1, "_low", "Low"), (3, "_high", "High")]));
    let o = f.outputs(&v).unwrap();
    assert!(!o.save_each && o.setting == 4);
    // Save's Each output goes by what is meant to be saved one file each: Bragg's lattices.
    let mut layer = Layer::new(f.clone(), &info);
    assert!(outputs_of(&[layer.clone()]).is_none());
    layer.params[0] = Value::Choice(2);
    assert!(outputs_of(&[layer]).is_none());
    let mut bragg = Layer::new(reg.get("bragg").unwrap(), &info);
    bragg.params[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::lattice(fsb_engine::lattice::LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.1]], 1, true)]);
    assert!(outputs_of(&[bragg]).is_some_and(|o| o.1.save_each));
    // The part is a setting that is never shown, and is the last.
    let defs = f.params(&info);
    assert_eq!((defs.len(), defs[4].label), (5, "Output"));
    assert!(matches!(defs[4].show_if, Some((4, [])) ));
}

#[test]
fn the_fft_filter_s_summary_and_plot_are_those_of_the_part() {
    let reg = Registry::builtin();
    let f = reg.get("fft").unwrap();
    let info = ImageInfo { w: 128, h: 128, ..Default::default() };
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    fft_with(2, 8.0, 32.0, 0)(&mut v);
    assert_eq!(f.summary(&v, &info), "keeps 8.0 px to 32.0 px, sharpness 4");
    let say = |v: &mut Params, part: usize| {
        v[4] = Value::Choice(part);
        f.summary(v, &info)
    };
    assert_eq!((say(&mut v, 1), say(&mut v, 2), say(&mut v, 3)), ("Low, above 32.0 px".to_string(), "Band, 8.0 px to 32.0 px".to_string(), "High, below 8.0 px".to_string()));
    // Each part's response, and the cut-offs that are drawn.
    let shape = BandShape::Butterworth(4);
    let lp = |f: f64, d: f64| dsp::band_gain(f, Some(d), None, shape);
    for part in 1..=3 {
        v[4] = Value::Choice(part);
        let plot = f.plot(&v, &info).unwrap();
        for i in 0..=500 {
            let q = i as f64 / 1000.0;
            let want = match part {
                1 => lp(q, 32.0),
                2 => lp(q, 8.0) - lp(q, 32.0),
                _ => 1.0 - lp(q, 8.0),
            };
            assert!(((plot.response)(q) - want.clamp(0.0, 1.0)).abs() < 1e-12, "part {part} at {q}");
        }
        assert_eq!(plot.cutoffs, [vec![3], vec![2, 3], vec![2]][part - 1]);
    }
    // With one cut-off, both parts are at it.
    fft_with(0, 8.0, 99.0, 1)(&mut v);
    assert_eq!(f.summary(&v, &info), "Low, above 8.0 px");
    v[4] = Value::Choice(3);
    assert_eq!(f.summary(&v, &info), "High, below 8.0 px");
    assert_eq!(f.plot(&v, &info).unwrap().cutoffs, vec![2]);
    let data = f.tool_data(&Plane::new(8, 8, vec![0.0; 64]), &v, &info, &Stop::never()).unwrap();
    assert_eq!(data.fft_mask.unwrap().rings, vec![1.0 / 8.0]);
}
