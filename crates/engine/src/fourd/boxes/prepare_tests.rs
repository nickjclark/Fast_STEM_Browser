use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32};

use super::*;
use crate::fourd::boxes::made_up::{read_scan, tiny_file};
use crate::graph::{Pass, Slot, Wired};
use crate::filters::{NoChannels, Stop};

fn settings(hot: bool, centre: bool, bin: usize, cross: usize, width: f64) -> Params {
    vec![Value::Choice(hot as usize), Value::Choice(centre as usize), Value::Choice(bin), Value::Choice(cross), Value::Num(width), Value::Choice(0)]
}

fn healing(centre: bool, bin: usize) -> Params {
    let mut v = settings(false, centre, bin, 0, 1.0);
    v[Prepare::HEAL] = Value::Choice(1);
    v
}

fn run_on(scan: &Scan, v: &Params, kept: &Slot, room: &(dyn Fn(u64) -> bool + Sync), stop: &Stop) -> (Result<Made, FilterError>, Vec<Scan>) {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let (progress, note) = (AtomicU32::new(0), Mutex::new(None));
    let mut seen = Vec::new();
    let made = Prepare.run(&Job { inputs: &wired, v, wanted: &[true], pass: Pass::Full, frame: 0, stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept, room }, &mut |m, q| {
        if q == Quality::Complete {
            return;
        }
        if let Some(Some(Data::FourD(s))) = m.into_iter().next() {
            seen.push(s);
        }
    });
    (made, seen)
}

fn made_scan(made: Result<Made, FilterError>) -> Scan {
    match made.ok().and_then(|m| m.into_iter().next().flatten()) {
        Some(Data::FourD(s)) => s,
        _ => panic!("no scan"),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The images of a few detectors on `held`, for comparing two copies of the same patterns.
fn images(held: &Held) -> Vec<Vec<u32>> {
    let all = held.det[0] * held.det[1];
    let sum = Detector { pixels: (0..all as u32).map(|p| (p, 1.0)).collect() };
    let disc = Detector::ring(held.det, held.det[1] as f64 / 2.0, held.det[0] as f64 / 2.0, 0.0, held.det[1] as f64 / 3.0);
    let ring = Detector::ring(held.det, held.det[1] as f64 / 2.0, held.det[0] as f64 / 2.0, held.det[1] as f64 / 5.0, held.det[1] as f64 / 2.0);
    held.images(&[sum, disc, ring]).iter().map(|i| bits(i)).collect()
}

/// The tiny scan's own mask: its one hot pixel, at row 3, column 2.
const HOT: usize = 3 * 16 + 2;

/// What the maths makes of the patterns with centring and binning: the patterns as held and
/// the pixels left out of them (the hot pixel wherever any pattern's shift takes it).
fn by_the_maths(scan: &Scan, centre: bool, bin: usize) -> (Arc<Held>, Vec<bool>) {
    let raw = &scan.held;
    let stop = Stop::never();
    let mask = scan.left_out.as_ref().unwrap().to_vec();
    let mut shifts = vec![(0i64, 0i64)];
    let held = if centre {
        let (c, r) = bright_disc(&mask::mean_without(&raw.mean, raw.det, Some(&mask)), raw.det).unwrap();
        let shift = prep::descan(raw, &Detector::ring(raw.det, c[0], c[1], 0.0, r).without(Some(&mask)));
        shifts = shift.iter().map(|(x, y)| (x.round() as i64, y.round() as i64)).collect();
        raw.shifted_binned_while(&shift, bin, &stop).unwrap()
    } else {
        raw.binned_while(bin, &stop).unwrap()
    };
    let held = Arc::new(held);
    // The hot pixel at (2, 3) shows at p where p + shift is it.
    let mut out = vec![false; held.det[0] * held.det[1]];
    for (sx, sy) in shifts {
        let (x, y) = (2 - sx, 3 - sy);
        if (0..16).contains(&x) && (0..16).contains(&y) {
            out[(y as usize / bin) * held.det[1] + x as usize / bin] = true;
        }
    }
    (held, out)
}

#[test]
fn the_scan_comes_with_its_hot_pixel_left_out() {
    let path = tiny_file("own");
    let scan = read_scan(&path);
    let m = scan.left_out.as_ref().expect("a mask");
    assert_eq!((0..256).filter(|p| m[*p]).collect::<Vec<_>>(), vec![HOT]);
    assert_eq!(scan.marks.as_ref().unwrap().counts(), [0, 0, 1, 0]);
    assert_eq!(scan.cross, None);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn each_filter_gives_the_patterns_the_maths_makes() {
    let path = tiny_file("maths");
    let scan = read_scan(&path);
    let room = |_: u64| true;
    let stop = Stop::never();
    for (centre, bin) in [(true, 1), (false, 2), (true, 2)] {
        let (want, mask) = by_the_maths(&scan, centre, bin);
        let (made, seen) = run_on(&scan, &settings(false, centre, if bin == 2 { 1 } else { 0 }, 0, 1.0), &Slot::default(), &room, &stop);
        let out = made_scan(made);
        assert_eq!((out.held.det, out.held.bin), (want.det, want.bin), "{centre} {bin}");
        assert_eq!(images(&out.held), images(&want), "{centre} {bin}");
        assert_eq!(out.left_out.as_ref().map(|m| m.to_vec()), Some(mask), "{centre} {bin}");
        // A copy is shown binned first, with no full-size one yet.
        assert_eq!(seen.len(), 1);
        // Its totals are there.
        assert_eq!(bits(&out.held.totals_while(&stop).unwrap()), bits(&out.held.totals()));
    }
    // Nothing copied: the scan's own mask, passed on.
    let out = made_scan(run_on(&scan, &settings(false, false, 0, 0, 1.0), &Slot::default(), &room, &stop).0);
    assert!(Arc::ptr_eq(&out.held, &scan.held));
    assert_eq!(out.left_out, scan.left_out);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn heal_fills_the_pixels_left_out_from_their_neighbours_and_leaves_nothing_out() {
    let path = tiny_file("heal");
    let scan = read_scan(&path);
    let (room, stop) = (|_: u64| true, Stop::never());
    let out = made_scan(run_on(&scan, &healing(false, 0), &Slot::default(), &room, &stop).0);
    assert!(out.left_out.is_none() && out.marks.is_none());
    let fill = Fill::of(scan.left_out.as_ref().unwrap(), scan.held.det);
    for (y, x) in [(0, 0), (3, 5), (7, 7)] {
        let raw = scan.held.pattern(y, x);
        let got = out.held.pattern(y, x);
        let want = fill.filled(&raw);
        // Whole numbers, rounded.
        assert_eq!(got, want.iter().map(|v| v.round()).collect::<Vec<_>>());
        assert!(got[HOT] < 2000.0 && raw[HOT] == 60000.0);
    }
    // Healed then centred: centring sees no hot pixel, and nothing is left out.
    let both = made_scan(run_on(&scan, &healing(true, 1), &Slot::default(), &room, &stop).0);
    assert!(both.left_out.is_none() && both.held.bin == 2);
    // The same as healing every pattern first (in numbers, not rounded) and then centring by
    // the shifts found leaving the pixels out, to within the rounding of each binned value.
    let raw = &scan.held;
    let mask = scan.left_out.as_ref().unwrap();
    let (c, r) = bright_disc(&mask::mean_without(&raw.mean, raw.det, Some(mask)), raw.det).unwrap();
    let shift = prep::descan(raw, &Detector::ring(raw.det, c[0], c[1], 0.0, r).without(Some(mask)));
    let floats = Held::from_f32(raw.scan, raw.det, raw.runs());
    let want = floats.healed_while(&Arc::new(fill.clone()), &stop).unwrap().shifted_binned_while(&shift, 2, &stop).unwrap();
    for (y, x) in [(0, 0), (2, 6), (7, 7)] {
        let (g, w) = (both.held.pattern(y, x), want.pattern(y, x));
        assert!(g.iter().zip(&w).all(|(a, b)| (a - b).abs() <= 0.5 + 1e-3), "{y} {x}: {g:?} against {w:?}");
    }
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn the_full_size_copy_is_centred_and_binned_like_the_held_one() {
    let path = tiny_file("full");
    let one = read_scan(&path);
    let raw = one.held.clone();
    let binned = Arc::new(raw.binned(2));
    let left_out = one.marks.as_ref().and_then(|m| m.on(binned.det, binned.bin)).map(Arc::new);
    let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out, left_out_full: one.left_out.clone(), ..one };
    let room = |_: u64| true;
    let (made, seen) = run_on(&scan, &settings(true, true, 1, 0, 1.0), &Slot::default(), &room, &Stop::never());
    let out = made_scan(made);
    assert_eq!(seen.len(), 1);
    assert!(seen[0].full.is_none() && seen[0].held.id() == out.held.id());
    // The held copy: centred and binned 2 x 2 again from the binned patterns.
    let mask = scan.left_out.as_ref().unwrap();
    let (c, r) = bright_disc(&mask::mean_without(&binned.mean, binned.det, Some(mask)), binned.det).unwrap();
    let shift = prep::descan(&binned, &Detector::ring(binned.det, c[0], c[1], 0.0, r).without(Some(mask)));
    let want = binned.shifted_binned_while(&shift, 2, &Stop::never()).unwrap();
    assert_eq!(images(&out.held), images(&want));
    // The full-size one: moved by the same shifts in full-size pixels, and binned 2 x 2.
    let b = (binned.bin / raw.bin) as f64;
    let moved: Vec<(f64, f64)> = shift.iter().map(|(x, y)| (x * b, y * b)).collect();
    let want_full = raw.shifted_while(&moved, &Stop::never()).unwrap().binned_while(2, &Stop::never()).unwrap();
    let full = out.full.as_ref().expect("a full-size copy");
    assert_eq!((full.det, full.bin), (want_full.det, want_full.bin));
    assert_eq!(images(full), images(&want_full));
    assert_eq!(bits(&full.totals_while(&Stop::never()).unwrap()), bits(&want_full.totals()));
    assert!(out.left_out_full.is_some());
    // Healed, the full-size copy is filled as it is read, as the held one is.
    let healed = made_scan(run_on(&scan, &healing(false, 0), &Slot::default(), &room, &Stop::never()).0);
    let f = healed.full.as_ref().unwrap();
    let fill = Fill::of(scan.left_out_full.as_ref().unwrap(), raw.det);
    assert_eq!(f.pattern(2, 3), fill.filled(&raw.pattern(2, 3)).iter().map(|v| v.round()).collect::<Vec<_>>());
    assert!(healed.left_out_full.is_none());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn the_cross_follows_its_setting() {
    let path = tiny_file("cross");
    let scan = read_scan(&path);
    let (room, stop) = (|_: u64| true, Stop::never());
    let cross = |v: Params| made_scan(run_on(&scan, &v, &Slot::default(), &room, &stop).0).left_out.map(|m| m.iter().filter(|x| **x).count());
    // The scan has none of its own (it is not a Quad), only its hot pixel: Auto and Off leave
    // that out, On two middle rows and columns as well.
    assert_eq!(cross(settings(false, false, 0, 0, 1.0)), Some(1));
    assert_eq!(cross(settings(false, false, 0, 1, 1.0)), Some(1));
    assert_eq!(cross(settings(false, false, 0, 2, 1.0)), Some(2 * 16 + 2 * 16 - 4 + 1));
    assert_eq!(cross(settings(false, false, 0, 2, 2.0)), Some(4 * 16 + 4 * 16 - 16 + 1));
    // A scan with a cross of its own: Off takes it out, Auto keeps it.
    let own = Cross { x: 5.0, y: 9.0, width: 2.0, height: 0.0 };
    let marks = scan.marks.as_ref().unwrap().with(mask::CROSS, Some(&own.covers([16, 16], 1)));
    let with = Scan { left_out: marks.on([16, 16], 1).map(Arc::new), marks: Some(Arc::new(marks)), cross: Some(own), ..scan.clone() };
    let count = |v: Params| made_scan(run_on(&with, &v, &Slot::default(), &room, &stop).0).left_out.map(|m| m.iter().filter(|x| **x).count());
    assert_eq!(count(settings(false, false, 0, 0, 1.0)), Some(2 * 16 + 1));
    assert_eq!(count(settings(false, false, 0, 1, 1.0)), Some(1));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn no_room_and_a_stop_are_said() {
    let path = tiny_file("room");
    let scan = read_scan(&path);
    let kept = Slot::default();
    let (made, seen) = run_on(&scan, &settings(false, false, 1, 0, 1.0), &kept, &|_| false, &Stop::never());
    assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Not enough memory") && seen.is_empty());
    // Only a mask to change: nothing to fit.
    assert!(run_on(&scan, &settings(true, false, 0, 0, 1.0), &kept, &|_| false, &Stop::never()).0.is_ok());
    // Stopped: nothing kept, the last result stands.
    let flag = Arc::new(AtomicBool::new(true));
    let (made, _) = run_on(&scan, &settings(false, true, 1, 0, 1.0), &kept, &|_| true, &Stop::flag(flag));
    assert!(matches!(made, Err(FilterError::Cancelled)));
    assert_eq!(kept.bytes(), 0);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
