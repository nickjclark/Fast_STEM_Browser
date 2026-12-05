use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

use super::*;
use crate::fourd::boxes::made_up::{read_scan, tiny_file};
use crate::graph::{Slot, Wired};
use crate::filters::{NoChannels, SlowReport, Stop};

/// A scan of the simulated weak phase object: the tiny file's facts, the simulation's patterns.
fn simulated(name: &str) -> (Scan, std::path::PathBuf) {
    let path = tiny_file(name);
    let one = read_scan(&path);
    let (held, _, _) = ssb::tests::simulated();
    let mic = crate::fourd::Microscope { volts: Some(1.5042e0), semi_angle: Some(0.25), step_m: Some(1e-9), defocus_m: None };
    (Scan { held: Arc::new(held), full: None, left_out: None, left_out_full: None, microscope: Arc::new(mic), ..one }, path)
}

fn settings(turn: f64, defocus: f64, guess: u64) -> Params {
    let mut v: Params = vec![Value::Num(f64::NAN), Value::Num(f64::NAN), Value::Num(f64::NAN), Value::Num(defocus), Value::Num(0.0), Value::Num(0.0), Value::Num(0.0), Value::Num(0.0), Value::Num(0.0), Value::Num(turn), Value::Choice(0), Value::Weights(Vec::new())];
    v[Ssb::GUESS] = Value::Weights(vec![guess as f64]);
    v
}

type Seen = Vec<(Quality, Made)>;

fn run_on(scan: &Scan, v: &Params, pass: Pass, kept: &Slot, report: Option<&Mutex<SlowReport>>) -> (Result<Made, FilterError>, Seen) {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let mut seen = Vec::new();
    let made = Ssb.run(&Job { inputs: &wired, v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: report, channels: &NoChannels, kept, room: &|_| true }, &mut |m, q| seen.push((q, m)));
    (made, seen)
}

fn phase(made: Made) -> Image {
    match made.into_iter().next().flatten() {
        Some(Data::Image(i)) => i,
        _ => panic!("no image"),
    }
}

fn optics(scan: &Scan, defocus: f64) -> Optics {
    let m = &scan.microscope;
    Optics { wavelength: ssb::wavelength_nm(m.volts.unwrap()), semi_angle: m.semi_angle.unwrap(), step: m.step_m.unwrap() * 1e9, turn: (0.0, false), defocus, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 }
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(worst <= 1e-5, "worst difference {worst}");
}

#[test]
fn the_phase_is_what_the_maths_makes_and_a_new_defocus_runs_only_the_second_step() {
    let (scan, path) = simulated("ssb1");
    let held = scan.held.clone();
    let (c, r) = bright_disc(&held.mean, held.det).unwrap();
    let prep = ssb::prepare(&held, [c[0], c[1]], r, None, &Stop::never()).unwrap();
    let kept = Slot::default();
    let report = Mutex::new(SlowReport::default());
    let (made, seen) = run_on(&scan, &settings(0.0, 0.0, 0), Pass::Full, &kept, Some(&report));
    // Turn as typed.
    assert!(seen.is_empty());
    let got = phase(made.unwrap());
    assert_eq!((got.w, got.h, got.values.unit.as_str()), (32, 32, "rad"));
    let want: Vec<f32> = ssb::run(&prep, &optics(&scan, 0.0), &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
    close(&got.data.to_vec(), &want);
    // What Auto chose goes back: the beam, the convergence and the step, not the turn.
    let told = report.lock().unwrap().values.clone();
    assert_eq!(told.iter().map(|t| t.0).collect::<Vec<_>>(), vec![Ssb::BEAM, Ssb::CONVERGENCE, Ssb::STEP]);
    assert!((told[1].1 - 250.0).abs() < 1e-9);
    // Another defocus: the first step is the one kept.
    let step_one = kept.get::<Last>().unwrap().first[0].clone().unwrap();
    assert!(kept.bytes() > 0);
    let (made, _) = run_on(&scan, &settings(0.0, 3.0, 0), Pass::Full, &kept, None);
    assert!(Arc::ptr_eq(&step_one, kept.get::<Last>().unwrap().first[0].as_ref().unwrap()));
    let want: Vec<f32> = ssb::run(&prep, &optics(&scan, 3.0), &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
    close(&phase(made.unwrap()).data.to_vec(), &want);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn an_auto_turn_is_the_shared_one_and_is_reported() {
    let (scan, path) = simulated("ssb2");
    let held = scan.held.clone();
    let (c, r) = bright_disc(&held.mean, held.det).unwrap();
    let report = Mutex::new(SlowReport::default());
    let (made, _) = run_on(&scan, &settings(f64::NAN, 0.0, 0), Pass::Full, &Slot::default(), Some(&report));
    let got = phase(made.unwrap());
    // The probe is in focus: the parallax shifts are too small to say the turn, which is the
    // centre of mass's, or that and half a turn, whichever the dark field says.
    let (found, _) = optics::found(&scan, false, false, &Stop::never()).unwrap();
    let cm = crate::fourd::com::com(&held, &crate::fourd::Detector::ring(held.det, c[0], c[1], 0.0, r));
    let best = crate::fourd::com::best_turn(&cm.x, &cm.y, held.scan);
    let off = (found.turn().0 - best.0).rem_euclid(180.0);
    assert!(!found.fits && found.turn().1 == best.1 && (off < 1e-9 || off > 180.0 - 1e-9), "{:?} {best:?}", found.turn());
    let turn = found.turn();
    let prep = ssb::prepare(&held, [c[0], c[1]], r, None, &Stop::never()).unwrap();
    let want: Vec<f32> = ssb::run(&prep, &Optics { turn, ..optics(&scan, 0.0) }, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
    close(&got.data.to_vec(), &want);
    let told = report.lock().unwrap().values.clone();
    assert!(told.contains(&(Ssb::TURN, turn.0)) && told.contains(&(Ssb::MIRROR, turn.1 as u8 as f64)));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn guess_reports_the_optics_the_probe_guess_finds_when_its_count_changes() {
    let (scan, path) = simulated("ssb3");
    let held = scan.held.clone();
    let (c, r) = bright_disc(&held.mean, held.det).unwrap();
    let prep = ssb::prepare(&held, [c[0], c[1]], r, None, &Stop::never()).unwrap();
    let kept = Slot::default();
    run_on(&scan, &settings(0.0, 0.0, 0), Pass::Full, &kept, None).0.unwrap();
    // The same count: no guess.
    let report = Mutex::new(SlowReport::default());
    run_on(&scan, &settings(0.0, 0.0, 0), Pass::Full, &kept, Some(&report)).0.unwrap();
    assert!(!report.lock().unwrap().values.iter().any(|t| t.0 == Ssb::DEFOCUS));
    // A new count: the guess, its optics reported and used.
    let start = Optics { defocus: 0.0, astig: (0.0, 0.0), ..optics(&scan, 0.0) };
    let want = ssb::guess(&prep, &start, &Stop::never(), &|_| {}).unwrap();
    let (made, _) = run_on(&scan, &settings(0.0, 0.0, 1), Pass::Full, &kept, Some(&report));
    let told = report.lock().unwrap().values.clone();
    let at = |i: usize| told.iter().find(|t| t.0 == i).map(|t| t.1).expect("reported");
    let near = |a: f64, b: f64| assert!((a - b).abs() <= 1e-3 * (1.0 + b.abs()), "{a} against {b}");
    near(at(Ssb::DEFOCUS), want.defocus);
    near(at(Ssb::A1), want.astig.0);
    near(at(Ssb::A2), want.trefoil.0);
    near(at(Ssb::CS), want.cs * 1e-3);
    // The run that guessed says which guess it was.
    assert_eq!(at(Ssb::GUESS), 1.0);
    let got = phase(made.unwrap());
    let object = ssb::run(&prep, &Optics { defocus: at(Ssb::DEFOCUS), astig: (at(Ssb::A1), at(Ssb::A1_ANGLE)), trefoil: (at(Ssb::A2), at(Ssb::A2_ANGLE)), cs: at(Ssb::CS) * 1e3, ..optics(&scan, 0.0) }, &Stop::never()).unwrap();
    close(&got.data.to_vec(), &object.iter().map(|v| v.arg()).collect::<Vec<f32>>());
    // A fresh box with a count already set makes no guess.
    let report = Mutex::new(SlowReport::default());
    run_on(&scan, &settings(0.0, 0.0, 4), Pass::Full, &Slot::default(), Some(&report)).0.unwrap();
    assert!(!report.lock().unwrap().values.iter().any(|t| t.0 == Ssb::DEFOCUS));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_binned_scan_gives_the_binned_phase_first_and_the_full_size_one_after() {
    let (scan, path) = simulated("ssb4");
    let raw = scan.held.clone();
    let binned = Arc::new(raw.binned(2));
    let two = Scan { held: binned.clone(), full: Some(raw.clone()), ..scan.clone() };
    let (made, seen) = run_on(&two, &settings(0.0, 0.0, 0), Pass::Full, &Slot::default(), None);
    assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), vec![Quality::Interim, Quality::Complete]);
    let (c, r) = bright_disc(&raw.mean, raw.det).unwrap();
    let prep = ssb::prepare(&raw, [c[0], c[1]], r, None, &Stop::never()).unwrap();
    let want: Vec<f32> = ssb::run(&prep, &optics(&scan, 0.0), &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
    close(&phase(made.unwrap()).data.to_vec(), &want);
    let (cb, rb) = bright_disc(&binned.mean, binned.det).unwrap();
    let prep = ssb::prepare(&binned, [cb[0] * 2.0, cb[1] * 2.0], rb * 2.0, None, &Stop::never()).unwrap();
    let want: Vec<f32> = ssb::run(&prep, &optics(&scan, 0.0), &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
    close(&phase(seen[0].1.clone()).data.to_vec(), &want);
    let (_, seen) = run_on(&two, &settings(0.0, 0.0, 0), Pass::Quick, &Slot::default(), None);
    assert!(seen.is_empty());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn without_a_convergence_angle_it_says_so() {
    let path = tiny_file("ssbnone");
    let scan = read_scan(&path);
    let (made, _) = run_on(&scan, &settings(0.0, 0.0, 0), Pass::Full, &Slot::default(), None);
    assert!(matches!(made, Err(FilterError::Msg(m)) if m == "No convergence angle"));
    // Typed, it goes on (this scan's disc is too small to say more than that).
    let mut v = settings(0.0, 0.0, 0);
    v[Ssb::CONVERGENCE] = Value::Num(20.0);
    let (made, _) = run_on(&scan, &v, Pass::Full, &Slot::default(), None);
    assert!(!matches!(made, Err(FilterError::Msg(m)) if m == "No convergence angle"));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
