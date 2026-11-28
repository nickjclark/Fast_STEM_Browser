//! A NaN or infinite pixel must not ruin a whole image without a message: each filter either
//! says it can't run, or damages only the pixels near the bad one.

use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

use browse_core::layers::*;

const N: usize = 256;

/// A lattice with some fine noise.
fn image() -> Vec<f32> {
    let tau = std::f32::consts::TAU;
    let mut seed = 99u32;
    (0..N * N)
        .map(|i| {
            let (x, y) = ((i % N) as f32, (i / N) as f32);
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            100.0 + 20.0 * (x * tau / 11.0 + y * tau / 17.0).cos() + 20.0 * (x * tau / 17.0 - y * tau / 11.0).cos() + 2.0 * ((seed >> 16) as f32 / 65536.0 - 0.5)
        })
        .collect()
}

fn run(id: &str, set: &dyn Fn(&mut Params), d: Vec<f32>) -> Result<Vec<f32>, String> {
    let reg = Registry::builtin();
    let f = reg.get(id).unwrap();
    let info = ImageInfo { w: N, h: N, scale: Some(0.02), unit: "nm".into(), channels: vec!["a".into()], ..Default::default() };
    let mut v: Params = f.params(&info).into_iter().map(|p| p.default).collect();
    set(&mut v);
    let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
    let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
    let p = Plane::new(N, N, d);
    if f.slow() {
        let mut last = None;
        f.iterate_marked(&p, &v, &cx, &mut |d, q| {
            if q == Quality::Complete {
                last = Some(d);
            }
        })
        .map_err(|e| format!("{e:?}"))?;
        return last.ok_or_else(|| "no result".to_string());
    }
    f.apply(&p, &v, &cx).map_err(|e| format!("{e:?}"))
}

type Set = fn(&mut Params);

/// Filters where one bad pixel would reach the whole image: they must say so.
fn refusing() -> Vec<(&'static str, &'static str, Set)> {
    vec![
        ("gaussian", "wide", |v| v[0] = Value::Num(13.0)),
        ("nlm", "default", |_| {}),
        ("local_wiener", "default", |_| {}),
        ("flatten", "large Gaussian", |v| v[0] = Value::Choice(2)),
        ("flatten", "rolling ball", |v| v[0] = Value::Choice(3)),
        ("scanlines", "default", |_| {}),
        ("patch_pca", "default", |_| {}),
        ("fft", "default", |_| {}),
        ("fourier_noise", "Wiener", |_| {}),
        ("fourier_noise", "ABSF", |v| v[1] = Value::Choice(1)),
        ("bragg", "default", |v| v[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::spot([32.0 / N as f64, 0.0], true)])),
    ]
}

/// Filters that keep the damage near the bad pixel.
fn local() -> Vec<(&'static str, &'static str, Set)> {
    vec![
        ("gaussian", "narrow", |v| v[0] = Value::Num(1.0)),
        ("median", "default", |_| {}),
        ("flatten", "plane", |v| v[0] = Value::Choice(0)),
        ("flatten", "polynomial", |v| v[0] = Value::Choice(1)),
        ("despike", "default", |_| {}),
        ("clahe", "default", |_| {}),
        ("sobel", "default", |_| {}),
        ("entropy", "default", |_| {}),
        ("mains", "default", |v| {
            v[5] = Value::Num(10.0);
            v[6] = Value::Num(100.0);
        }),
    ]
}

fn with_bad_pixel(bad: f32) -> Vec<f32> {
    let mut d = image();
    d[100 * N + 100] = bad;
    d
}

#[test]
fn filters_a_bad_pixel_would_ruin_say_so() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (id, name, set) in refusing() {
            let e = run(id, &set, with_bad_pixel(bad)).expect_err(&format!("{id} {name} ran on a {bad} pixel"));
            assert!(e.contains("NaN or infinite"), "{id} {name}: {e}");
            assert!(run(id, &set, image()).is_ok(), "{id} {name} should still run on a clean image");
        }
    }
}

#[test]
fn other_filters_keep_the_damage_near_the_bad_pixel() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (id, name, set) in local() {
            let clean = run(id, &set, image()).unwrap();
            let got = run(id, &set, with_bad_pixel(bad)).unwrap();
            let far = got.iter().zip(&clean).enumerate().filter(|(i, (a, b))| {
                let (x, y) = ((i % N) as isize, (i / N) as isize);
                (x - 100).abs().max((y - 100).abs()) > 40 && (!a.is_finite() || (*a - *b).abs() > 1.0)
            });
            assert_eq!(far.count(), 0, "{id} {name}: a {bad} pixel changed pixels far from it");
        }
    }
}

#[test]
fn a_wide_blur_refuses_in_a_reduced_preview_too() {
    assert!(!dsp::gaussian_is_global(12.0));
    assert!(dsp::gaussian_is_global(13.0));
    let reg = Registry::builtin();
    let f = reg.get("gaussian").unwrap();
    let info = ImageInfo { w: N, h: N, channels: vec!["a".into()], ..Default::default() };
    let mut v: Params = f.params(&info).into_iter().map(|p| p.default).collect();
    v[0] = Value::Num(13.0);
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let cx = Cx { info: &info, step: 4.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    assert!(f.apply(&Plane::new(N, N, with_bad_pixel(f32::NAN)), &v, &cx).is_err());
}
