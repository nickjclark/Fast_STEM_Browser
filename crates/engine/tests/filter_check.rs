//! A check on every built-in filter's declarations, so that a mistake names the filter instead of
//! showing up as odd behaviour: ids, settings, defaults, the size of the result, and whether the
//! reach a filter declares (how far a pixel's result looks) is true. Small images, so it is quick.

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

use fsb_engine::filters::*;

/// A calibrated image with two channels, and a plain one.
fn infos() -> Vec<ImageInfo> {
    vec![
        ImageInfo { w: 96, h: 80, scale: Some(0.02), unit: "nm".into(), channels: vec!["HAADF".into(), "BF".into()], ..Default::default() },
        ImageInfo { w: 96, h: 80, ..Default::default() },
    ]
}

/// A lattice with noise, so that filters looking for structure find some.
fn image(w: usize, h: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            100.0 + 30.0 * (x * 0.7).cos() * (y * 0.7).cos() + 10.0 * noise
        })
        .collect()
}

fn defaults(f: &dyn Filter, info: &ImageInfo) -> Params {
    f.params(info).into_iter().map(|d| d.default).collect()
}

fn run(f: &dyn Filter, p: &Plane, v: &Params, info: &ImageInfo) -> Result<Vec<f32>, FilterError> {
    let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
    let cx = Cx { info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
    if f.slow() {
        let mut last = None;
        f.iterate(p, v, &cx, &mut |d| last = Some(d))?;
        last.ok_or_else(|| FilterError::Msg("no result".into()))
    } else {
        f.apply(p, v, &cx)
    }
}

#[test]
fn every_filter_has_a_unique_id_and_a_name() {
    let reg = Registry::builtin();
    let mut seen = HashSet::new();
    for f in &reg.filters {
        assert!(seen.insert(f.id()), "two filters share the id {}", f.id());
        assert!(!f.name().is_empty() && !f.group().is_empty(), "{} has no name or group", f.id());
        assert!(reg.get(f.id()).is_some(), "{} can't be found by its id", f.id());
    }
}

#[test]
fn every_filter_declares_its_settings_consistently() {
    for f in &Registry::builtin().filters {
        for info in infos() {
            let id = f.id();
            let defs = f.params(&info);
            for &m in f.main_settings() {
                assert!(m < defs.len(), "{id}: main setting {m} doesn't exist");
                assert!(!matches!(defs[m].kind, Kind::Points), "{id}: main setting {m} has no control");
            }
            let mut keys = HashSet::new();
            for (i, d) in defs.iter().enumerate() {
                let what = format!("{id}, setting {i} ({})", d.label);
                assert!(keys.insert(d.key()), "{what}: two settings would be saved under one name");
                // Shown for no choice at all is how a setting is hidden for this image.
                if let Some((c, allowed)) = d.show_if.filter(|s| !s.1.is_empty()) {
                    assert!(c < defs.len() && c != i, "{what}: shown according to a setting that doesn't exist");
                    match &defs[c].kind {
                        Kind::Choice(opts) => assert!(allowed.iter().all(|a| *a < opts.len()), "{what}: shown for a choice that doesn't exist"),
                        other => panic!("{what}: shown according to a setting that isn't a choice: {other:?}"),
                    }
                }
                match (&d.kind, &d.default) {
                    (Kind::Num { min, max, int, .. }, Value::Num(x)) => {
                        assert!(min < max && *x >= *min && *x <= *max, "{what}: default {x} outside {min}..{max}");
                        assert!(!*int || x.fract() == 0.0, "{what}: whole-number setting with default {x}");
                    }
                    (Kind::Auto { min, max, .. }, Value::Num(x)) => assert!(min < max && (x.is_nan() || (*x >= *min && *x <= *max)), "{what}: default {x} outside {min}..{max}"),
                    (Kind::Typed { min, max, .. }, Value::Num(x)) => assert!(*x >= *min && *x <= *max, "{what}: default {x} outside {min}..{max}"),
                    (Kind::Choice(opts), Value::Choice(c)) => assert!(!opts.is_empty() && *c < opts.len(), "{what}: default choice {c} of {}", opts.len()),
                    (Kind::Flags(opts), Value::Choice(c)) => assert!(*c < 1 << opts.len(), "{what}: default flags {c} for {} options", opts.len()),
                    (Kind::Weights, Value::Weights(w)) => assert_eq!(w.len(), info.channels.len().max(1), "{what}: one weight per channel"),
                    (Kind::Points, Value::Weights(w)) => assert!(w.len() % 2 == 0, "{what}: points come in pairs"),
                    (Kind::Level, Value::Choice(_)) => {}
                    (k, v) => panic!("{what}: a {k:?} setting with a default of {v:?}"),
                }
            }
            let v = defaults(f.as_ref(), &info);
            let _ = f.summary(&v, &info);
        }
    }
}

#[test]
fn every_filter_gives_a_result_the_size_of_its_input() {
    for f in &Registry::builtin().filters {
        for info in infos().into_iter().filter(|i| f.available(i)) {
            let (w, h) = (info.w, info.h);
            let v = defaults(f.as_ref(), &info);
            // A filter may refuse an image it can't work on, with a message; it may not panic.
            match run(f.as_ref(), &Plane::new(w, h, image(w, h, 7)), &v, &info) {
                Ok(d) => {
                    assert_eq!(d.len(), w * h, "{}: result is not the size of the image", f.id());
                    assert!(d.iter().all(|x| x.is_finite()), "{}: result has values that aren't numbers", f.id());
                }
                Err(FilterError::Msg(m)) => println!("{} declines a plain test image: {m}", f.id()),
                Err(FilterError::Cancelled) => panic!("{}: cancelled with nothing stopping it", f.id()),
            }
        }
    }
}

/// A filter that declares a reach promises that a pixel's result depends only on the input within
/// that distance. The engine relies on it to work out a region of the image by itself, for a quick
/// result: so the middle of a region, worked out with that margin, must match the whole image.
#[test]
fn every_declared_reach_is_true() {
    let (w, h) = (128, 112);
    for f in Registry::builtin().filters.iter().filter(|f| !f.slow()) {
        for info in infos() {
            let info = ImageInfo { w, h, ..info };
            if !f.available(&info) {
                continue;
            }
            let v = defaults(f.as_ref(), &info);
            if f.full_only(&v) {
                continue;
            }
            let Some(r) = f.reach(&v, &info) else { continue };
            let full = Plane::new(w, h, image(w, h, 11));
            let Ok(all) = run(f.as_ref(), &full, &v, &info) else { continue };
            // The middle region, and the region with its margin, clipped to the image.
            let (x0, y0, x1, y1) = (48usize, 40usize, 80usize, 72usize);
            let (cx0, cy0, cx1, cy1) = (x0.saturating_sub(r), y0.saturating_sub(r), (x1 + r).min(w), (y1 + r).min(h));
            let cw = cx1 - cx0;
            let crop: Vec<f32> = (cy0..cy1).flat_map(|y| full.data[y * w + cx0..y * w + cx1].iter().copied()).collect();
            let part = run(f.as_ref(), &Plane::new(cw, cy1 - cy0, crop), &v, &info).unwrap_or_else(|e| panic!("{}: refuses a region: {e:?}", f.id()));
            let range = all.iter().fold(f32::MIN, |a, b| a.max(*b)) - all.iter().fold(f32::MAX, |a, b| a.min(*b));
            let mut worst = 0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    worst = worst.max((all[y * w + x] - part[(y - cy0) * cw + (x - cx0)]).abs());
                }
            }
            assert!(worst <= 1e-3 * range.max(1e-6), "{}: declares a reach of {r} px, but the middle of a region differs from the whole image by {worst} (range {range})", f.id());
        }
    }
}
