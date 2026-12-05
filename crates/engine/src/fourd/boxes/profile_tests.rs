use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

use super::*;
use crate::graph::{Image, Pass, Part, Slot, Values, Wired};
use crate::filters::{ImageInfo, NoChannels, Stop};

fn pattern(step: usize, scale: Option<f64>, unit: &str) -> Image {
    let n = 32 / step;
    let data: Vec<f32> = (0..n * n)
        .map(|i| {
            let (x, y) = (((i % n) as f64 + 0.5) * step as f64 - 15.0, ((i / n) as f64 + 0.5) * step as f64 - 17.0);
            if x.hypot(y) < 6.0 { 100.0 } else if (10.0..13.0).contains(&x.hypot(y)) && x > 0.0 { 20.0 } else { 2.0 }
        })
        .collect();
    let info = ImageInfo { w: 32, h: 32, scale, unit: unit.to_string(), channels: vec!["Mean pattern".to_string()], channel: 0, timing: Default::default() };
    Image { data: data.into(), w: n, h: n, frames: 1, part: Part::whole(32, 32, step), info: Arc::new(info), values: Values::counts() }
}

fn run_on(img: &Image, wanted: &[bool]) -> Result<Made, FilterError> {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::Image(img.clone())), v: &none }]];
    let (stop, progress, note, kept) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Slot::default());
    PatternProfile.run(&Job { inputs: &wired, v: &Vec::new(), wanted, pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &kept, room: &|_| true }, &mut |_, _| {})
}

fn curves(made: Made, k: usize) -> Arc<Curves> {
    match made.into_iter().nth(k).flatten() {
        Some(Data::Spectrum(c)) => c,
        _ => panic!("no curves"),
    }
}

#[test]
fn the_profiles_are_those_of_polar_about_the_bright_disc() {
    let img = pattern(1, Some(0.5), "mrad");
    let made = run_on(&img, &[true, true]).unwrap();
    let (radial, angle) = (curves(made, 0), curves(run_on(&img, &[true, true]).unwrap(), 1));
    let (centre, _) = bright_disc(&img.frame(0).data, [32, 32]).unwrap();
    let want = profile::polar(&img.frame(0).data, [32, 32], 1.0, centre, None);
    let (wr, wa) = (want.radial_profile(None), want.angle_profile(None));
    assert_eq!((radial.unit.as_str(), radial.start, radial.step), ("mrad", 0.25, 0.5));
    assert_eq!((angle.unit.as_str(), angle.start, angle.step, angle.each[0].1.len()), ("degrees", 0.5, 1.0, 360));
    for (got, w) in radial.each[0].1.iter().zip(&wr).chain(angle.each[0].1.iter().zip(&wa)) {
        match w {
            Some(w) => assert_eq!(got.to_bits(), w.to_bits()),
            None => assert!(got.is_nan()),
        }
    }
    // The disc is bright at the middle and dimmer outside.
    assert!(radial.each[0].1[0] > 50.0 && radial.each[0].1[20] < 10.0);
}

#[test]
fn pixels_without_a_unit_and_binned_patterns() {
    let plain = run_on(&pattern(1, None, ""), &[true, false]).unwrap();
    assert!(plain[1].is_none());
    let c = curves(plain, 0);
    assert_eq!((c.unit.as_str(), c.start, c.step), ("px", 0.5, 1.0));
    // A pattern binned by 2: each ring is two full pixels wide.
    let binned = curves(run_on(&pattern(2, Some(0.1), "mrad"), &[true, false]).unwrap(), 0);
    assert_eq!((binned.unit.as_str(), binned.step), ("mrad", 0.2));
}

#[test]
fn a_pattern_with_no_disc_is_refused() {
    let mut flat = pattern(1, None, "");
    flat.data = vec![1.0f32; 32 * 32].into();
    assert!(matches!(run_on(&flat, &[true, true]), Err(FilterError::Msg(m)) if m == "No bright disc"));
}
