use std::sync::atomic::AtomicU32;

use super::*;
use crate::filters::{FilterError, NoChannels, Params, SlowReport, Value};
use crate::fourd::boxes::made_up::{read_scan, tiny_file};
use crate::fourd::boxes::{CentreOfMass, Parallax, Ssb};
use crate::fourd::parallax::tests::{made_up, made_up_dark, specimen};
use crate::graph::{BoxDef, Data, In, Job, Made, Slot, Wired};

/// The made-up scan of `parallax`'s tests (each disc pixel's image moved by `per_px` R(`turn`)
/// k), with a convergence angle and step: 0.5 scan pixels a pattern pixel is 20 nm.
fn scan(name: &str, per_px: f64, turn: f64) -> (Scan, std::path::PathBuf) {
    scan_of(name, made_up(per_px, turn, &[]))
}

fn scan_of(name: &str, held: crate::fourd::Held) -> (Scan, std::path::PathBuf) {
    let path = tiny_file(name);
    let one = read_scan(&path);
    let mic = crate::fourd::Microscope { volts: Some(80e3), semi_angle: Some(0.02), step_m: Some(1e-10), defocus_m: None };
    (Scan { held: Arc::new(held), full: None, left_out: None, left_out_full: None, microscope: Arc::new(mic), ..one }, path)
}

/// A box run on the scan with settings `v`: the values its Auto settings took, and its note.
fn told(def: &dyn BoxDef, scan: &Scan, v: &Params) -> (Result<Made, FilterError>, Vec<(usize, f64)>, String) {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let report = Mutex::new(SlowReport::default());
    let wanted = vec![true; def.outputs(v, &[]).len()];
    let kept = Slot::default();
    let made = def.run(&Job { inputs: &wired, v, wanted: &wanted, pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: Some(&report), channels: &NoChannels, kept: &kept, room: &|_| true }, &mut |_, _| {});
    let r = report.into_inner().unwrap();
    (made, r.values, r.text)
}

fn defaults(def: &dyn BoxDef) -> Params {
    def.params(&[]).into_iter().map(|d| d.default).collect()
}

fn at(told: &[(usize, f64)], i: usize) -> f64 {
    told.iter().find(|t| t.0 == i).map(|t| t.1).unwrap_or_else(|| panic!("setting {i} not told: {told:?}"))
}

#[test]
fn the_centre_of_mass_ssb_and_parallax_use_the_same_optics() {
    let (scan, path) = scan("optics1", 0.5, 30.0);
    let (found, _) = found(&scan, false, false, &Stop::never()).unwrap();
    assert!(found.fits, "spread {}", found.spread);
    let (_, com, _) = told(&CentreOfMass::centre(), &scan, &defaults(&CentreOfMass::centre()));
    let (_, dpc, _) = told(&CentreOfMass::dpc(), &scan, &defaults(&CentreOfMass::dpc()));
    let (made, ssb, ssb_note) = told(&Ssb, &scan, &defaults(&Ssb));
    made.unwrap();
    let (made, par, note) = told(&Parallax, &scan, &defaults(&Parallax));
    made.unwrap();
    // The parallax fit's turn everywhere: 30 degrees, or 210 with the defocus the other way.
    let turn = at(&par, Parallax::TURN);
    assert!(((turn - 30.0 + 90.0).rem_euclid(180.0) - 90.0).abs() < 1.0, "{par:?}");
    for t in [&com, &dpc] {
        assert_eq!((at(t, CentreOfMass::TURN), at(t, CentreOfMass::MIRROR)), (turn, at(&par, Parallax::MIRROR)));
    }
    assert_eq!((at(&ssb, Ssb::TURN), at(&ssb, Ssb::MIRROR)), (turn, at(&par, Parallax::MIRROR)));
    // The fit's defocus and astigmatism in Parallax.
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-6 * (1.0 + b.abs());
    let shared = found.optics(&base(&scan).unwrap());
    assert!(near(at(&par, Parallax::DEFOCUS), shared.defocus) && near(at(&par, Parallax::A1), shared.astig.0) && near(at(&par, Parallax::A1_ANGLE), shared.astig.1), "{par:?} against {shared:?}");
    assert!((at(&par, Parallax::DEFOCUS).abs() - 20.0).abs() < 0.6 && at(&par, Parallax::A1) < 0.4, "{par:?}");
    assert!(!note.contains("don't fit") && !note.contains("too small"), "{note}");
    // SSB's refined from them by its own signal, with the shared turn; its note shows both. With
    // A2 and Cs on Auto every term is fitted (`ssb::guess`); with them typed, only defocus and A1
    // (`ssb::refine`).
    let prep = prepare_quick(&scan, &Stop::never()).unwrap();
    let refined = |turn: (f64, bool)| ssb::guess(&prep, &Optics { turn, ..shared }, &Stop::never(), &|_| {}).unwrap();
    let r = refined(shared.turn);
    assert!(near(at(&ssb, Ssb::DEFOCUS), r.defocus) && near(at(&ssb, Ssb::A1), r.astig.0) && near(at(&ssb, Ssb::A1_ANGLE), r.astig.1), "{ssb:?} against {r:?}");
    assert!(near(at(&ssb, Ssb::A2), r.trefoil.0) && near(at(&ssb, Ssb::A2_ANGLE), r.trefoil.1) && near(at(&ssb, Ssb::CS), r.cs * 1e-3), "{ssb:?} against {r:?}");
    assert!((r.defocus - shared.defocus).abs() > 1e-3, "not refined: {r:?}");
    assert_eq!(ssb_note, format!("Defocus {:.1} nm (shared {:.1}), A1 {:.1} nm at {:.0}° (shared {:.1} nm at {:.0}°)", r.defocus, shared.defocus, r.astig.0, r.astig.1, shared.astig.0, shared.astig.1));
    // A turn typed in SSB is SSB's alone, its defocus refined with it; the others keep the
    // shared turn.
    let mut v = defaults(&Ssb);
    v[Ssb::TURN] = Value::Num(45.0);
    let (_, typed, _) = told(&Ssb, &scan, &v);
    let r = refined((45.0, false));
    assert!(!typed.iter().any(|t| t.0 == Ssb::TURN) && near(at(&typed, Ssb::DEFOCUS), r.defocus) && near(at(&typed, Ssb::A1), r.astig.0), "{typed:?} against {r:?}");
    // A2 and Cs typed are held: only defocus and A1 refined, and A2 and Cs not told back.
    let mut v = defaults(&Ssb);
    v[Ssb::A2] = Value::Num(0.0);
    v[Ssb::A2_ANGLE] = Value::Num(0.0);
    v[Ssb::CS] = Value::Num(0.0);
    let (_, held, _) = told(&Ssb, &scan, &v);
    let r = ssb::refine(&prep, &Optics { turn: shared.turn, ..shared }, &Stop::never(), &|_| {}).unwrap();
    assert!(near(at(&held, Ssb::DEFOCUS), r.defocus) && near(at(&held, Ssb::A1), r.astig.0) && near(at(&held, Ssb::A1_ANGLE), r.astig.1), "{held:?} against {r:?}");
    assert!(!held.iter().any(|t| [Ssb::A2, Ssb::A2_ANGLE, Ssb::CS].contains(&t.0)), "{held:?}");
    // A defocus typed is used: nothing refined, the astigmatism the shared one.
    let mut v = defaults(&Ssb);
    v[Ssb::DEFOCUS] = Value::Num(5.0);
    let (_, typed, typed_note) = told(&Ssb, &scan, &v);
    assert!(!typed.iter().any(|t| t.0 == Ssb::DEFOCUS) && near(at(&typed, Ssb::A1), shared.astig.0) && near(at(&typed, Ssb::A1_ANGLE), shared.astig.1), "{typed:?}");
    assert_eq!(typed_note, "");
    let (_, again, _) = told(&CentreOfMass::centre(), &scan, &defaults(&CentreOfMass::centre()));
    assert_eq!(at(&again, CentreOfMass::TURN), turn);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// The correlation of two images.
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
fn the_half_turn_is_the_one_that_integrates_bright_where_the_dark_field_is() {
    // The same shifts with the defocus either way: the turn 180 degrees apart; and with the
    // dark field the other way round, the turn the other way too.
    let specimen_image: Vec<f32> = (0..48 * 48).map(|i| specimen((i % 48) as f64, (i / 48) as f64) as f32).collect();
    let mut turns = Vec::new();
    for (k, (per_px, turn, dark)) in [(0.5, 30.0, 0.5), (-0.5, 30.0, 0.5), (0.5, 120.0, 0.5), (-0.5, 300.0, 0.5), (0.5, 30.0, -0.5)].into_iter().enumerate() {
        let (scan, path) = scan_of(&format!("half{k}"), made_up_dark(per_px, turn, dark));
        let (f, _) = found(&scan, false, false, &Stop::never()).unwrap();
        assert!(f.fits && f.half_sure(), "{per_px} {turn}: fits {} t {}", f.fits, f.half.1);
        // The centre of mass turned by the shared turn integrates to the specimen, bright
        // where the dark field is.
        let held = &scan.held;
        let (c, r) = bright_disc(&held.mean, held.det).unwrap();
        let cm = com::com(held, &Detector::ring(held.det, c[0], c[1], 0.0, r));
        let (x, y) = com::turned(&cm.x, &cm.y, f.turn().0, f.turn().1);
        let phase = com::integrate(&x, &y, held.scan);
        let agree = correlation(&phase, &specimen_image) * dark.signum();
        assert!(agree > 0.5, "{per_px} {turn} {dark}: {agree} at turn {:?}", f.turn());
        // The optics say the same turn, and give back the fitted shifts.
        let b = base(&scan).unwrap();
        let o = f.optics(&b);
        assert!((o.turn.0 - f.turn().0).abs() < 1e-9 && o.turn.1 == f.turn().1, "{:?} {:?}", o.turn, f.turn());
        let m = parallax::shifts_of(&o, b.semi_angle / f.radius);
        assert!((0..4).all(|i| (m[i / 2][i % 2] - f.m[i / 2][i % 2]).abs() < 1e-9), "{m:?} {:?}", f.m);
        turns.push(f.turn().0);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
    let apart = |a: f64, b: f64| (a - b).rem_euclid(360.0);
    assert!((apart(turns[0], turns[1]) - 180.0).abs() < 2.0, "{turns:?}");
    assert!((apart(turns[0], turns[4]) - 180.0).abs() < 2.0, "{turns:?}");
    assert!((apart(turns[2], turns[0]) - 90.0).abs() < 2.0 || (apart(turns[2], turns[0]) - 270.0).abs() < 2.0, "{turns:?}");
}

#[test]
fn in_focus_the_turn_is_the_centre_of_masss_and_the_defocus_ssbs_guess() {
    // Every disc pixel sees the same image: no shifts to give the turn.
    let (scan, path) = scan("optics2", 0.0, 0.0);
    let (found, _) = found(&scan, false, false, &Stop::never()).unwrap();
    assert!(!found.fits);
    let held = &scan.held;
    let (c, r) = bright_disc(&held.mean, held.det).unwrap();
    let cm = com::com(held, &Detector::ring(held.det, c[0], c[1], 0.0, r));
    let want = com::best_turn(&cm.x, &cm.y, held.scan);
    let (_, par, note) = told(&Parallax, &scan, &defaults(&Parallax));
    let (_, ssb, _) = told(&Ssb, &scan, &defaults(&Ssb));
    let (_, com_told, _) = told(&CentreOfMass::centre(), &scan, &defaults(&CentreOfMass::centre()));
    assert_eq!((at(&par, Parallax::TURN), at(&ssb, Ssb::TURN), at(&com_told, CentreOfMass::TURN)), (want.0, want.0, want.0));
    let b = base(&scan).unwrap();
    let g = ssb::guess(&prepare_quick(&scan, &Stop::never()).unwrap(), &Optics { turn: want, ..b }, &Stop::never(), &|_| {}).unwrap();
    assert_eq!((at(&ssb, Ssb::DEFOCUS), at(&par, Parallax::DEFOCUS)), (g.defocus, g.defocus));
    assert!(note.contains("too small to give the turn"), "{note}");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
