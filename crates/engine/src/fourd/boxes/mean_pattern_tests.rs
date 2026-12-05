use crate::graph::Scan;
use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

use super::*;
use crate::fourd::boxes::made_up::{read_scan, tiny_file};
use crate::graph::{Pass, Slot, Wired};
use crate::filters::{NoChannels, Stop};

fn run_on(scan: &Scan, area: &[f64], pass: Pass, kept: &Slot) -> Image {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let v = vec![Value::Weights(area.to_vec())];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let made = MeanPattern.run(&Job { inputs: &wired, v: &v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept, room: &|_| true }, &mut |_, _| {}).unwrap();
    match made.into_iter().next().flatten() {
        Some(Data::Image(i)) => i,
        _ => panic!("no image"),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn every_position_is_the_held_mean_and_an_area_is_its_own_mean() {
    let path = tiny_file("mean");
    let scan = read_scan(&path);
    let held = scan.held.clone();
    let kept = Slot::default();
    let whole = run_on(&scan, &[], Pass::Full, &kept);
    assert_eq!((whole.w, whole.h, whole.info.w, whole.part.step), (16, 16, 16, 1));
    // The hot pixel the scan leaves out is filled from its neighbours.
    let mask = scan.left_out.as_ref().map(|m| m.as_slice());
    let filled = |v: Vec<f32>| crate::fourd::mask::mean_without(&v, held.det, mask);
    assert_eq!(bits(&whole.data), bits(&filled(held.mean.clone())));
    assert!(whole.data[3 * 16 + 2] < 100.0 && held.mean[3 * 16 + 2] > 1e4);
    // An area of 3 x 2 positions: the sum of those patterns over their count.
    let want = |held: &Held, r: [usize; 4]| filled(held.patterns_sum_while(r, &Stop::never()).unwrap().iter().map(|s| (*s / 6.0) as f32).collect::<Vec<_>>());
    use crate::fourd::Held;
    let area = run_on(&scan, &[1.0, 2.0, 4.0, 4.0], Pass::Quick, &kept);
    assert_eq!(bits(&area.data), bits(&want(&held, [2, 1, 4, 4])));
    // Dragged on: only what it gains is added, and it comes to the same.
    assert!(kept.bytes() > 0);
    let moved = run_on(&scan, &[1.0, 2.0, 5.0, 4.0], Pass::Quick, &kept);
    let fresh = run_on(&scan, &[1.0, 2.0, 5.0, 4.0], Pass::Quick, &Slot::default());
    assert_eq!(bits(&moved.data), bits(&fresh.data));
    // Corners in either order; the full pass agrees.
    let flipped = run_on(&scan, &[4.0, 4.0, 1.0, 2.0], Pass::Full, &kept);
    assert_eq!(bits(&flipped.data), bits(&area.data));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn binned_patterns_say_how_many_pixels_each_stands_for() {
    let path = tiny_file("meanbin");
    let one = read_scan(&path);
    let raw = one.held.clone();
    let binned = Arc::new(raw.binned(2));
    let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out: None, left_out_full: None, ..one };
    let quick = run_on(&scan, &[], Pass::Quick, &Slot::default());
    assert_eq!((quick.w, quick.info.w, quick.part.step, quick.part.rect), (8, 16, 2, [0, 0, 16, 16]));
    assert_eq!(bits(&quick.data), bits(&binned.mean));
    let full = run_on(&scan, &[], Pass::Full, &Slot::default());
    assert_eq!((full.w, full.part.step), (16, 1));
    assert_eq!(bits(&full.data), bits(&raw.mean));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
