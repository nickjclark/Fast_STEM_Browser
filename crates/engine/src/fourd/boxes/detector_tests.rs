use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32};

use super::*;
use crate::graph::{Boxes, FileId, Files, OnDisk, Read, Slot, Wired};
use crate::filters::{NoChannels, Stop};

/// A Merlin file of an 8 x 8 scan of 16 x 16 patterns, each a bright disc of radius 4 at the
/// middle on a faint background.
fn tiny_file(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("stem_detector_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("scan.mib");
    let mut bytes = Vec::new();
    for f in 0..64u32 {
        let mut h = format!("MQ1,{:06},00064,01,0016,0016,U16,   1x1", f + 1).into_bytes();
        h.resize(64, b' ');
        bytes.extend(h);
        for p in 0..256u32 {
            let (x, y) = ((p % 16) as f64 + 0.5, (p / 16) as f64 + 0.5);
            let v: u16 = if (x - 8.0).hypot(y - 8.0) < 4.0 { 1000 + (f % 7) as u16 * 10 } else { 5 + ((p + f) % 3) as u16 };
            bytes.extend(v.to_be_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    path
}

fn read_scan(path: &std::path::Path) -> Scan {
    let file = FileId { key: 1, path: path.to_path_buf(), version: 0 };
    OnDisk::new().scan(&file, "4D scan", &Read::new(Arc::new(AtomicBool::new(false)), 64)).unwrap()
}

fn settings(choice: usize, pts: &[f64]) -> Params {
    vec![Value::Choice(choice), Value::Weights(pts.to_vec())]
}

fn run_on(scan: &Scan, v: &Params, pass: Pass, kept: &Slot) -> Result<Vec<f32>, FilterError> {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let made = VirtualDetector.run(&Job { inputs: &wired, v, wanted: &[true], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept, room: &|_| true }, &mut |_, _| {})?;
    match made.into_iter().next().flatten() {
        Some(Data::Image(i)) => {
            assert_eq!((i.w, i.h, i.info.w, i.info.h), (8, 8, 8, 8));
            Ok(i.data.to_vec())
        }
        _ => panic!("no image"),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn sum_and_a_preset_are_the_maths_images() {
    let path = tiny_file("images");
    let scan = read_scan(&path);
    let held = scan.held.clone();
    // Sum: the totals.
    let sum = run_on(&scan, &settings(0, &[]), Pass::Full, &Slot::default()).unwrap();
    assert_eq!(bits(&sum), bits(&held.totals()));
    // BF: the ring placed on the bright disc, summed by the same call.
    let (c, r) = disc_on(&held.mean, held.det, held.bin);
    let Some(DetShape::Ring { c, r0, r1 }) = Preset::Bf.shape(c, r, [16, 16]) else { panic!("no ring") };
    let want = held.images(&[Detector::ring(held.det, c[0], c[1], r0, r1)]).remove(0);
    let bf = run_on(&scan, &settings(1, &[]), Pass::Full, &Slot::default()).unwrap();
    assert_eq!(bits(&bf), bits(&want));
    assert!(bf.iter().zip(&sum).all(|(a, b)| a < b));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_detector_moved_through_the_slot_is_the_one_made_from_scratch() {
    let path = tiny_file("drag");
    let scan = read_scan(&path);
    let kept = Slot::default();
    run_on(&scan, &settings(5, &[8.0, 8.0, 3.0]), Pass::Quick, &kept).unwrap();
    assert!(kept.bytes() > 0);
    let moved = run_on(&scan, &settings(5, &[9.0, 8.0, 3.0]), Pass::Quick, &kept).unwrap();
    let fresh = run_on(&scan, &settings(5, &[9.0, 8.0, 3.0]), Pass::Quick, &Slot::default()).unwrap();
    assert_eq!(bits(&moved), bits(&fresh));
    // Another shape, then a ring, through the same slot.
    let ring = run_on(&scan, &settings(6, &[8.0, 8.0, 2.0, 6.0]), Pass::Full, &kept).unwrap();
    assert_eq!(bits(&ring), bits(&run_on(&scan, &settings(6, &[8.0, 8.0, 2.0, 6.0]), Pass::Full, &Slot::default()).unwrap()));
    // The same detector again gives the same image.
    assert_eq!(bits(&run_on(&scan, &settings(6, &[8.0, 8.0, 2.0, 6.0]), Pass::Full, &kept).unwrap()), bits(&ring));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn quick_is_from_the_binned_patterns_and_full_from_the_full_size_ones() {
    let path = tiny_file("binned");
    let one = read_scan(&path);
    let raw = one.held.clone();
    let binned = Arc::new(raw.binned(2));
    let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out: None, left_out_full: None, ..one };
    let kept = Slot::default();
    for (choice, pts) in [(5usize, vec![8.0, 8.0, 5.0]), (6, vec![8.0, 8.0, 2.0, 6.0]), (7, vec![1.0, 1.0, 15.0, 15.0]), (8, vec![2.0, 2.0, 14.0, 3.0, 8.0, 13.0])] {
        let v = settings(choice, &pts);
        let shape = VirtualDetector::drawn(choice, &pts).unwrap();
        let quick = run_on(&scan, &v, Pass::Quick, &kept).unwrap();
        assert_eq!(bits(&quick), bits(&binned.images(&[shape.pixels(binned.det, binned.bin, None)]).remove(0)), "quick {choice}");
        let full = run_on(&scan, &v, Pass::Full, &kept).unwrap();
        assert_eq!(bits(&full), bits(&raw.images(&[shape.pixels(raw.det, raw.bin, None)]).remove(0)), "full {choice}");
    }
    // Sum, and a detector over most of the pattern, at full size, from the totals.
    let sum = run_on(&scan, &settings(0, &[]), Pass::Full, &kept).unwrap();
    assert_eq!(bits(&sum), bits(&raw.totals()));
    let sum = run_on(&scan, &settings(0, &[]), Pass::Quick, &kept).unwrap();
    assert_eq!(bits(&sum), bits(&binned.totals()));
    // A preset is placed on each pattern's own disc.
    let bf = run_on(&scan, &settings(1, &[]), Pass::Quick, &kept).unwrap();
    let (c, r) = disc_on(&binned.mean, binned.det, binned.bin);
    let Some(DetShape::Ring { c, r0, r1 }) = Preset::Bf.shape(c, r, [16, 16]) else { panic!("no ring") };
    assert_eq!(bits(&bf), bits(&binned.images(&[Detector::ring(binned.det, c[0] / 2.0, c[1] / 2.0, r0 / 2.0, r1 / 2.0)]).remove(0)));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn the_scan_step_in_the_record_beside_the_file_is_the_images_scale() {
    // A Merlin file says nothing of its scan step; Diamond's ePSIC record beside it does.
    let path = tiny_file("record");
    let f = rust_hdf5::H5File::create(path.with_file_name("scan.hdf")).unwrap();
    let g = f.create_group("metadata").unwrap();
    g.new_dataset::<f64>().shape([1]).create("step_size(m)").unwrap().write_raw(&[4e-11f64]).unwrap();
    g.new_dataset::<f64>().shape([1]).create("convergence_semi-angle(rad)").unwrap().write_raw(&[0.03174f64]).unwrap();
    f.close().unwrap();
    let file = FileId { key: 1, path: path.clone(), version: 0 };
    let step = |disk: &OnDisk| match &disk.outputs(&file)[0].1 {
        Shape::FourD { scan_step, convergence, .. } => (scan_step.clone(), *convergence),
        _ => panic!("not a scan"),
    };
    let near = |a: Option<(f64, String)>, nm: f64| a.is_some_and(|(s, u)| (s - nm).abs() < 1e-9 && u == "nm");
    // The scan as the graph knows it, the image made from it, and the rough first picture.
    let (s, alpha) = step(&OnDisk::new());
    assert!(near(s.clone(), 0.04), "{s:?}");
    assert!(alpha.is_some_and(|a| (a - 31.74).abs() < 1e-9));
    let b = Boxes::builtin().get("virtual_detector").unwrap();
    let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: s, det_step: None, convergence: alpha, kv: None, quad: false }, v: Vec::new() }]];
    let Shape::Image { info, .. } = &b.shapes(&settings(0, &[]), &feed)[0] else { panic!("not an image") };
    assert!(near(info.scale.map(|s| (s, info.unit.clone())), 0.04));
    assert!(near(step_of(&read_scan(&path)), 0.04));
    let first = crate::reader::open(&path, 0).unwrap();
    assert!(near(first.scale.map(|s| (s, first.unit.clone())), 0.04));
    // A size set by hand is put over it, in the graph and the image made alike.
    let mut disk = OnDisk::new();
    disk.set_pixel_size(&path, 0.05, (8, 8));
    assert!(near(step(&disk).0, 0.05));
    let by_hand = disk.scan(&file, "4D scan", &Read::new(Arc::new(AtomicBool::new(false)), 64)).unwrap();
    assert!(near(step_of(&by_hand), 0.05));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_detector_that_cannot_be_placed_says_why() {
    let path = tiny_file("why");
    let scan = read_scan(&path);
    assert!(matches!(run_on(&scan, &settings(7, &[]), Pass::Full, &Slot::default()), Err(FilterError::Msg(m)) if m == "No shape"));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
