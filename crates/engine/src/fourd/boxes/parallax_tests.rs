use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

use super::*;
use crate::fourd::boxes::made_up::{read_scan, tiny_file};
use crate::fourd::boxes::com::CentreOfMass;
use crate::fourd::parallax::tests::made_up;

use crate::graph::{Slot, Wired};
use crate::filters::{NoChannels, SlowReport, Stop};

fn run_on(scan: &Scan, u: usize, pass: Pass, kept: &Slot, report: Option<&Mutex<SlowReport>>) -> (Result<Made, FilterError>, Vec<(Quality, Made)>) {
    let mut v: Params = Parallax.params(&[]).into_iter().map(|d| d.default).collect();
    v[Parallax::UPSAMPLE] = Value::Choice(Parallax::FACTORS.iter().position(|f| *f == u).unwrap());
    run_with(scan, &v, pass, kept, report)
}

fn run_with(scan: &Scan, v: &Params, pass: Pass, kept: &Slot, report: Option<&Mutex<SlowReport>>) -> (Result<Made, FilterError>, Vec<(Quality, Made)>) {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let mut seen = Vec::new();
    let made = Parallax.run(&Job { inputs: &wired, v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: report, channels: &NoChannels, kept, room: &|_| true }, &mut |m, q| seen.push((q, m)));
    (made, seen)
}

fn image(made: Made) -> Image {
    match made.into_iter().next().flatten() {
        Some(Data::Image(i)) => i,
        _ => panic!("no image"),
    }
}

#[test]
fn the_box_gives_the_upsampled_image_and_says_the_defocus_and_turn() {
    let path = tiny_file("parallax1");
    let one = read_scan(&path);
    // 2.5 mrad a pattern pixel (a disc of 8 pixels at 20 mrad), a step of 0.1 nm.
    let mic = crate::fourd::Microscope { volts: Some(80e3), semi_angle: Some(0.02), step_m: Some(1e-10), defocus_m: None };
    let held = Arc::new(made_up(0.5, 30.0, &[]));
    let scan = Scan { held: held.clone(), full: None, left_out: None, left_out_full: None, microscope: Arc::new(mic), ..one };
    let kept = Slot::default();
    let report = Mutex::new(SlowReport::default());
    let (made, seen) = run_on(&scan, 2, Pass::Full, &kept, Some(&report));
    assert!(seen.is_empty());
    let got = image(made.unwrap());
    assert_eq!((got.w, got.h), (96, 96));
    assert!((got.info.scale.unwrap() - 0.05).abs() < 1e-12 && got.info.unit == "nm");
    let (c, r) = bright_disc(&held.mean, held.det).unwrap();
    let a = parallax::align_with(&held, c, r, None, Method::Standard, &optics::standard(&scan, optics::SMOOTH_PM), None, &Stop::never()).unwrap();
    let want = a.render(2);
    assert!(got.data.iter().zip(&want).all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0)));
    // The fitted optics, the turn given as the fit's or 180 degrees on, near the centre of
    // mass's, the settings left on Auto told what they took, and the note saying them.
    let f = a.optics(&optics::base(&scan).unwrap());
    assert!((f.defocus.abs() - 20.0).abs() < 1.5 && (f.turn.0 - 30.0).abs() < 1.0 && !f.turn.1, "{f:?}");
    let told = report.lock().unwrap().values.clone();
    let flipped = (told[3].1 - f.turn.0 - 180.0).abs() < 1e-9;
    let f = if flipped { parallax::near_turn(f, f.turn.0 + 180.0) } else { f };
    assert_eq!(told, vec![(Parallax::DEFOCUS, f.defocus), (Parallax::A1, f.astig.0), (Parallax::A1_ANGLE, f.astig.1), (Parallax::TURN, f.turn.0), (Parallax::MIRROR, 0.0)]);
    assert_eq!(report.lock().unwrap().text, format!("Defocus {:.1} nm, A1 {:.1} nm at {:.0}°, turn {:.0}°", f.defocus, f.astig.0, f.astig.1, f.turn.0));
    // A defocus typed in is used in place of the fitted one: the image is the one its shifts
    // give, and the other settings still say what was fitted.
    let mut v: Params = Parallax.params(&[]).into_iter().map(|d| d.default).collect();
    v[Parallax::DEFOCUS] = Value::Num(0.5 * f.defocus);
    let report = Mutex::new(SlowReport::default());
    let (made, _) = run_with(&scan, &v, Pass::Full, &kept, Some(&report));
    let typed = parallax::shifts_of(&Optics { defocus: 0.5 * f.defocus, ..f }, 0.02 / r);
    assert!((typed[0][0] + typed[1][1] - 0.5 * (a.m[0][0] + a.m[1][1])).abs() < 1e-9);
    let want = a.render_by(typed, 2);
    assert!(image(made.unwrap()).data.iter().zip(&want).all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0)));
    assert!(!report.lock().unwrap().values.iter().any(|q| q.0 == Parallax::DEFOCUS));
    // Another upsampling: the alignment is the one kept.
    let kept_one = kept.get::<Last>().unwrap().first[0].clone().unwrap();
    let (made, _) = run_on(&scan, 4, Pass::Full, &kept, None);
    assert!(Arc::ptr_eq(&kept_one, kept.get::<Last>().unwrap().first[0].as_ref().unwrap()));
    assert_eq!(image(made.unwrap()).w, 192);
    // Binned with the full-size patterns: the binned image first, then the full-size one.
    let two = Scan { held: Arc::new(held.binned(2)), full: Some(held.clone()), ..scan.clone() };
    let (made, seen) = run_on(&two, 1, Pass::Full, &Slot::default(), None);
    assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), vec![Quality::Interim, Quality::Complete]);
    // The full-size search starts from the binned one's shifts and ends near the full-size
    // search's own.
    let got = image(made.unwrap());
    let full = a.render(1);
    let worst = got.data.iter().zip(&full).map(|(x, y)| ((x - y) / y).abs()).fold(0f32, f32::max);
    assert!(got.w == 48 && worst < 0.02, "worst {worst}");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// Runs `def` on `scan` with settings `v`, all its outputs wanted; its outputs and note.
fn run_box(def: &dyn BoxDef, scan: &Scan, v: &Params, outputs: usize) -> (Vec<Option<Image>>, String) {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let report = Mutex::new(SlowReport::default());
    let wanted = vec![true; outputs];
    let made = def.run(&Job { inputs: &wired, v, wanted: &wanted, pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: Some(&report), channels: &NoChannels, kept: &Slot::default(), room: &|_| true }, &mut |_, _| {}).unwrap();
    let images = made.into_iter().map(|d| match d {
        Some(Data::Image(i)) => Some(i),
        _ => None,
    }).collect();
    let text = report.lock().unwrap().text.clone();
    (images, text)
}

fn correlation(a: &[f32], b: &[f32]) -> f64 {
    let mean = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
    let (ma, mb) = (mean(a), mean(b));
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
fn detectors_and_the_centre_of_mass_upsample_by_the_shared_shifts_and_say_when_they_cannot() {
    let path = tiny_file("parallax_up");
    let one = read_scan(&path);
    let mic = crate::fourd::Microscope { volts: Some(80e3), semi_angle: Some(0.02), step_m: Some(1e-10), defocus_m: None };
    let on = |per_px: f64| Scan { held: Arc::new(made_up(per_px, 30.0, &[])), full: None, left_out: None, left_out_full: None, microscope: Arc::new(mic.clone()), ..one.clone() };
    let scan = on(0.5);
    // Parallax's image, upsampled twice, and its Corrected beside it.
    let mut v: Params = Parallax.params(&[]).into_iter().map(|d| d.default).collect();
    v[Parallax::UPSAMPLE] = Value::Choice(1);
    let (outs, _) = run_box(&Parallax, &scan, &v, 2);
    let (image, corrected) = (outs[0].clone().unwrap(), outs[1].clone().unwrap());
    assert_eq!((image.w, corrected.w, corrected.h), (96, 96, 96));
    let held = &scan.held;
    let (c, r) = bright_disc(&held.mean, held.det).unwrap();
    let a = parallax::align_with(held, c, r, None, Method::Standard, &optics::standard(&scan, optics::SMOOTH_PM), None, &Stop::never()).unwrap();
    let o = a.optics(&optics::base(&scan).unwrap());
    let want = parallax::corrected(&image.data, [96, 96], 2, &o);
    assert!(corrected.data.iter().zip(&want).all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0)));
    // A BF detector upsampled twice: the bright disc's pixels moved back by the same shifts,
    // so near Parallax's image (which leaves out the disc's edge), and finer than the plain one.
    let mut v: Params = VirtualDetector.params(&[]).into_iter().map(|d| d.default).collect();
    v[VirtualDetector::DETECTOR] = Value::Choice(1);
    VirtualDetector::set_upsample(&mut v, 1);
    let (outs, text) = run_box(&VirtualDetector, &scan, &v, 1);
    let bf = outs[0].clone().unwrap();
    assert_eq!((bf.w, bf.h, text.as_str()), (96, 96, ""));
    let plain = upsample::enlarged(&a.plain(), a.scan, 2);
    let (up, flat) = (correlation(&bf.data, &image.data), correlation(&plain, &image.data));
    assert!(up > 0.99 && up > flat + 0.02, "upsampled {up}, plain {flat}");
    // The centre of mass upsampled: its four outputs on the finer grid.
    let mut v: Params = CentreOfMass::centre().params(&[]).into_iter().map(|d| d.default).collect();
    v[CentreOfMass::AREA] = Value::Choice(1);
    v[CentreOfMass::UPSAMPLE] = Value::Choice(1);
    let (outs, text) = run_box(&CentreOfMass::centre(), &scan, &v, 4);
    assert_eq!(text, "");
    for o in &outs {
        let o = o.as_ref().unwrap();
        assert!(o.w == 96 && o.h == 96 && o.data.iter().all(|x| x.is_finite()));
    }
    // Near focus there are no shifts to place the images by: the scan's own grid, enlarged, and
    // the note says so.
    let flat = on(0.0);
    let mut v: Params = VirtualDetector.params(&[]).into_iter().map(|d| d.default).collect();
    v[VirtualDetector::DETECTOR] = Value::Choice(1);
    VirtualDetector::set_upsample(&mut v, 1);
    let (outs, text) = run_box(&VirtualDetector, &flat, &v, 1);
    let bf = outs[0].clone().unwrap();
    assert_eq!(bf.w, 96);
    assert!((0..48).all(|y| (0..48).all(|x| bf.data[2 * y * 96 + 2 * x] == bf.data[(2 * y + 1) * 96 + 2 * x + 1])));
    assert!(text.starts_with("Not upsampled"), "{text}");
    let mut v: Params = Parallax.params(&[]).into_iter().map(|d| d.default).collect();
    v[Parallax::UPSAMPLE] = Value::Choice(1);
    let (_, text) = run_box(&Parallax, &flat, &v, 2);
    assert!(text.ends_with("; not upsampled"), "{text}");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
