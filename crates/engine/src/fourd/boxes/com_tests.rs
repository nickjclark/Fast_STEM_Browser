use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

use super::*;
use crate::fourd::boxes::made_up::{read_scan, tiny_file};
use crate::graph::{Pass, Scan, Slot, Wired};
use crate::filters::{NoChannels, SlowReport, Stop};

fn settings(area: usize, pts: &[f64], turn: f64, mirror: bool) -> Params {
    vec![Value::Choice(area), Value::Weights(pts.to_vec()), Value::Num(turn), Value::Choice(mirror as usize)]
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn run_on(def: &CentreOfMass, scan: &Scan, v: &Params, pass: Pass, kept: &Slot, report: Option<&Mutex<SlowReport>>) -> Vec<Vec<f32>> {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let made = def.run(&Job { inputs: &wired, v, wanted: &[true; 4], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: report, channels: &NoChannels, kept, room: &|_| true }, &mut |_, _| {}).unwrap();
    made.into_iter()
        .map(|d| match d {
            Some(Data::Image(i)) => {
                assert_eq!((i.w, i.h, i.info.w, i.info.h), (8, 8, 8, 8));
                i.data.to_vec()
            }
            _ => panic!("no image"),
        })
        .collect()
}

/// What the maths makes of a field: turned, its size, and its integral.
fn by_hand(c: &com::Com, deg: f64, flip: bool) -> Vec<Vec<f32>> {
    let (x, y) = com::turned(&c.x, &c.y, deg, flip);
    let size = x.iter().zip(&y).map(|(a, b)| a.hypot(*b)).collect();
    let int = com::integrate(&x, &y, [8, 8]);
    vec![x, y, size, int]
}

#[test]
fn the_four_outputs_are_the_centre_of_mass_and_dpc_calls() {
    let path = tiny_file("com");
    let scan = read_scan(&path);
    let held = scan.held.clone();
    let all = Detector { pixels: (0..256u32).map(|p| (p, 1.0)).collect() };
    let ring = Detector::ring(held.det, 8.0, 8.0, 2.0, 6.0);
    for (def, quadrants) in [(CentreOfMass::centre(), false), (CentreOfMass::dpc(), true)] {
        let field = |d: &Detector, centre: [f64; 2]| if quadrants { com::dpc(&held, d, centre) } else { com::com(&held, d) };
        let disc = bright_disc(&held.mean, held.det).unwrap().0;
        // The whole pattern, the turn found and set by hand, and mirrored.
        let c = field(&all.clone().without(scan.left_out.as_ref().map(|m| m.as_slice())), disc);
        // Auto: the turn the 4D boxes share for the scan.
        let (deg, flip) = optics::found(&scan, false, false, &Stop::never()).unwrap().0.turn();
        let report = Mutex::new(SlowReport::default());
        let got = run_on(&def, &scan, &settings(0, &[], f64::NAN, false), Pass::Full, &Slot::default(), Some(&report));
        for (g, w) in got.iter().zip(by_hand(&c, deg, flip)) {
            assert_eq!(bits(g), bits(&w));
        }
        assert_eq!(report.lock().unwrap().values, vec![(CentreOfMass::TURN, deg), (CentreOfMass::MIRROR, flip as u8 as f64)]);
        for (turn, mirror) in [(30.0, false), (115.0, true)] {
            let got = run_on(&def, &scan, &settings(0, &[], turn, mirror), Pass::Full, &Slot::default(), None);
            for (g, w) in got.iter().zip(by_hand(&c, turn, mirror)) {
                assert_eq!(bits(g), bits(&w));
            }
        }
        // A ring: the quadrants meet at its centre.
        let c = field(&ring, [8.0, 8.0]);
        let got = run_on(&def, &scan, &settings(6, &[8.0, 8.0, 2.0, 6.0], 10.0, false), Pass::Full, &Slot::default(), None);
        for (g, w) in got.iter().zip(by_hand(&c, 10.0, false)) {
            assert_eq!(bits(g), bits(&w));
        }
    }
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn integrating_two_images_is_the_integral_of_the_field() {
    let path = tiny_file("int");
    let scan = read_scan(&path);
    let def = CentreOfMass::centre();
    let out = run_on(&def, &scan, &settings(0, &[], 10.0, false), Pass::Full, &Slot::default(), None);
    let info = Arc::new(CentreOfMass::info([8, 8], None, "X"));
    let image = |d: &Vec<f32>| Data::Image(Image { data: d.clone().into(), w: 8, h: 8, frames: 1, part: Part::whole(8, 8, 1), info: info.clone(), values: Values::counts() });
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(image(&out[0])), v: &none }], vec![Wired { data: In::One(image(&out[1])), v: &none }]];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let slot = Slot::default();
    let made = Integrate.run(&Job { inputs: &wired, v: &Vec::new(), wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &slot, room: &|_| true }, &mut |_, _| {}).unwrap();
    let Some(Some(Data::Image(i))) = made.into_iter().next() else { panic!("no image") };
    assert_eq!(bits(&i.data), bits(&out[3]));
    // A field of another size is refused.
    let small = Data::Image(Image { data: vec![0.0; 16].into(), w: 4, h: 4, frames: 1, part: Part::whole(4, 4, 1), info: Arc::new(CentreOfMass::info([4, 4], None, "X")), values: Values::counts() });
    let wired = vec![vec![Wired { data: In::One(image(&out[0])), v: &none }], vec![Wired { data: In::One(small), v: &none }]];
    let r = Integrate.run(&Job { inputs: &wired, v: &Vec::new(), wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &slot, room: &|_| true }, &mut |_, _| {});
    assert!(matches!(r, Err(FilterError::Msg(m)) if m == "sizes differ"));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
