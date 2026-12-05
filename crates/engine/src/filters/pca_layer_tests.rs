use super::*;
use crate::filters::{NoChannels, Stop};
use std::sync::atomic::AtomicU32;

/// A square lattice of soft atoms with some noise.
fn lattice(n: usize) -> Plane {
    let mut seed = 12345u32;
    let data = (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f32, (i / n) as f32);
            let wave = (x * std::f32::consts::TAU / 12.0).cos() * (y * std::f32::consts::TAU / 12.0).cos();
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            100.0 + 60.0 * wave.max(0.0).powi(3) + 4.0 * ((seed >> 16) as f32 / 65536.0 - 0.5)
        })
        .collect();
    Plane::new(n, n, data)
}

fn fitted(f: &PatchPca, p: &Plane, v: &Params, info: &ImageInfo) {
    let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
    let cx = Cx { info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
    f.iterate_marked(p, v, &cx, &mut |_, _| {}).unwrap();
}

/// The slow report of one run.
fn reported(f: &PatchPca, p: &Plane, v: &Params, info: &ImageInfo) -> SlowReport {
    let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
    let cx = Cx { info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
    f.iterate_marked(p, v, &cx, &mut |_, _| {}).unwrap();
    slow.lock().unwrap().clone()
}

#[test]
fn a_left_out_component_stays_out_of_a_new_fit_only_if_one_matches_it() {
    let f = PatchPca::default();
    let p = lattice(160);
    let info = ImageInfo { w: 160, h: 160, ..Default::default() };
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    v[PATCH] = Value::Num(11.0);
    v[COMPONENTS] = Value::Num(4.0);
    v[LEAVE_OUT] = Value::Weights(vec![1.0]);
    // The first fit has nothing to match against: the list as given, nothing reported back.
    assert_eq!(reported(&f, &p, &v, &info).left_out, None);
    // Another peak threshold: a new fit of the same lattice. Its first component is the same
    // pattern, so it stays out.
    v[THRESHOLD] = Value::Num(0.3);
    assert_eq!(reported(&f, &p, &v, &info).left_out, Some(vec![1]));
    // The same settings again: the fit is reused, nothing renumbered.
    assert_eq!(reported(&f, &p, &v, &info).left_out, None);
    // Another patch size: no pattern can match, so the list is cleared.
    v[PATCH] = Value::Num(13.0);
    assert_eq!(reported(&f, &p, &v, &info).left_out, Some(vec![]));
}

#[test]
fn leaving_a_component_out_and_the_centre_fix_change_the_result_without_a_new_fit() {
    let f = PatchPca::default();
    let p = lattice(160);
    let info = ImageInfo { w: 160, h: 160, ..Default::default() };
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    v[PATCH] = Value::Num(11.0);
    v[COMPONENTS] = Value::Num(4.0);
    let run = |v: &Params| {
        let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
        let mut out = None;
        f.iterate(&p, v, &cx, &mut |d| out = Some(d)).unwrap();
        out.unwrap()
    };
    let all = run(&v);
    let model = f.fit.lock().unwrap().last().unwrap().model.clone();
    let mut without = v.clone();
    without[LEAVE_OUT] = Value::Weights(vec![2.0]);
    let less = run(&without);
    assert_ne!(all, less);
    // The same fit was used: no new model.
    assert!(Arc::ptr_eq(&model, &f.fit.lock().unwrap().last().unwrap().model));
    let mut fixed = v.clone();
    fixed[CENTRE] = Value::Num(2.0);
    assert_ne!(all, run(&fixed));
    assert!(f.summary(&without, &info).contains("1 left out"));
    // A fix wider than the patch has no ring to take its level from, and changes nothing
    // rather than wiping the mean out.
    let mut small = v.clone();
    small[PATCH] = Value::Num(7.0);
    let base = run(&small);
    small[CENTRE] = Value::Num(12.0);
    let wide = run(&small);
    let mean = |d: &[f32]| d.iter().map(|x| *x as f64).sum::<f64>() / d.len() as f64;
    assert!((mean(&wide) - mean(&base)).abs() < 1.0, "{} against {}", mean(&wide), mean(&base));
}

#[test]
fn the_patch_size_is_a_length_on_a_calibrated_image() {
    let info = ImageInfo { w: 512, h: 512, scale: Some(0.01), unit: "nm".into(), ..Default::default() };
    let mut v: Params = PatchPca::default().params(&info).into_iter().map(|d| d.default).collect();
    v[PATCH] = Value::Num(1.0);
    // 100 pixels across: the nearest odd width, halves rounding up, is 101.
    assert_eq!(side_px(&v, &info), 101);
    assert_eq!(settings(&v, &info).half, Setting::Value(50));
    assert_eq!(PatchPca::default().in_pixels(PATCH, 1.0, &info), Some(101));
    // Auto: 1 nm would be over 64 px, so 0.8 nm, 81 px.
    v[PATCH] = Value::Num(f64::NAN);
    assert_eq!(side_px(&v, &info), 81);
    // Without a calibration it is in pixels, as before.
    let plain = ImageInfo { w: 512, h: 512, ..Default::default() };
    v[PATCH] = Value::Num(11.0);
    assert_eq!(side_px(&v, &plain), 11);
}

#[test]
fn rebuilt_example_patches_follow_the_measured_ones() {
    let f = PatchPca::default();
    let p = lattice(160);
    let info = ImageInfo { w: 160, h: 160, ..Default::default() };
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    v[PATCH] = Value::Num(11.0);
    v[COMPONENTS] = Value::Num(4.0);
    fitted(&f, &p, &v, &info);
    let model = f.fit.lock().unwrap().last().unwrap().model.clone();
    // A patch that runs off the edge is filled by reflection, and is left out.
    let inside = |c: [u32; 2]| (5..155).contains(&c[0]) && (5..155).contains(&c[1]);
    let examples: Vec<_> = model.example_patches(&[&p.data], 4, 8).into_iter().filter(|e| inside(e.centre)).collect();
    assert!(examples.len() >= 4);
    for e in examples {
        let rms = (e.measured.iter().zip(&e.rebuilt).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / e.measured.len() as f32).sqrt();
        // The noise is uniform over 4 counts, so its standard deviation is about 1.15.
        assert!(rms < 3.0, "rebuilt patch is {rms} from the measured one");
    }
}
