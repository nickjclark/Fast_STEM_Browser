//! The mask a 4D scan comes with, as the viewer reads each kind of 4D file: the cross found where
//! a made-up detector has one (raw Merlin frames, a NumPy array of them) and nowhere else, its
//! settings moving and widening it, and hot and blinking pixels.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use fsb_engine::fourd::mask::{Cross, CrossMode, MaskSettings};
use fsb_engine::graph::{FileId, Files, OnDisk, Read, Scan};

fn folder(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("mask_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const SIDE: usize = 64;
const SCAN: usize = 6;

/// Pattern `f` of a 6 x 6 scan, 64 x 64: a bright disc on a background falling away from it; with
/// `cross`, columns and rows 32 and 33 read 2.5 times higher (a Quad's wide pixels); a hot pixel
/// at (10, 50); a pixel at (50, 12) that flashes in frame 7 only.
fn pattern(f: usize, cross: bool) -> Vec<u16> {
    (0..SIDE * SIDE)
        .map(|p| {
            let (x, y) = (p % SIDE, p / SIDE);
            let r = (x as f64 + 0.5 - 30.0 - (f % 3) as f64).hypot(y as f64 + 0.5 - 34.0);
            let mut v = if r < 10.0 { 400.0 } else { 60.0 / (1.0 + r / 12.0) } + ((p * 7 + f * 3) % 5) as f64;
            if cross && ((32..34).contains(&x) || (32..34).contains(&y)) {
                v *= 2.5;
            }
            if (x, y) == (50, 10) {
                v = 30000.0;
            }
            if (x, y) == (12, 50) && f == 7 {
                v = 3000.0;
            }
            v.round() as u16
        })
        .collect()
}

fn write_mib(path: &Path, quad: bool, cross: bool) {
    let mut bytes = Vec::new();
    for f in 0..SCAN * SCAN {
        let mut h = format!("MQ1,{:06},00064,01,{SIDE:04},{SIDE:04},U16,   {}", f + 1, if quad { "2x2" } else { "1x1" }).into_bytes();
        h.resize(64, b' ');
        bytes.extend(h);
        for v in pattern(f, cross) {
            bytes.extend(v.to_be_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}

fn write_npy(path: &Path, cross: bool) {
    let mut text = format!("{{'descr': '<u2', 'fortran_order': False, 'shape': ({SCAN}, {SCAN}, {SIDE}, {SIDE}), }}");
    while (10 + text.len() + 1) % 64 != 0 {
        text.push(' ');
    }
    text.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((text.len() as u16).to_le_bytes());
    b.extend(text.as_bytes());
    for f in 0..SCAN * SCAN {
        for v in pattern(f, cross) {
            b.extend(v.to_le_bytes());
        }
    }
    std::fs::write(path, b).unwrap();
}

fn read(path: &Path, m: Option<MaskSettings>) -> Scan {
    let mut disk = OnDisk::new();
    if let Some(m) = m {
        disk.set_mask(path, m);
    }
    let file = FileId { key: 1, path: path.to_path_buf(), version: 0 };
    disk.scan(&file, "4D scan", &Read::new(Arc::new(AtomicBool::new(false)), SCAN * SCAN)).unwrap()
}

fn left_out(s: &Scan) -> Vec<usize> {
    s.left_out.as_ref().map_or(Vec::new(), |m| (0..m.len()).filter(|p| m[*p]).collect())
}

const QUAD: Cross = Cross { x: 33.0, y: 33.0, width: 2.0, height: 2.0 };

#[test]
fn the_cross_is_found_in_each_kind_of_file_that_has_one_and_in_none_that_hasnt() {
    let d = folder("kinds");
    let files = [("quad.mib", Some(QUAD)), ("plain.mib", None), ("quad.npy", Some(QUAD)), ("plain.npy", None)];
    for (name, want) in files {
        let p = d.join(name);
        let cross = want.is_some();
        if name.ends_with("mib") {
            write_mib(&p, cross, cross);
        } else {
            write_npy(&p, cross);
        }
        let s = read(&p, None);
        assert_eq!(s.cross, want, "{name}");
        let c = s.marks.as_ref().unwrap().counts();
        // The cross: 2 columns and 2 rows of 64, crossing in 4; the hot pixel; the flashing one.
        assert_eq!(c, [0, if cross { 2 * 64 * 2 - 4 } else { 0 }, 1, 1], "{name}");
        let out = left_out(&s);
        assert!(out.contains(&(10 * SIDE + 50)) && out.contains(&(50 * SIDE + 12)), "{name}");
        // No pixel of the bright disc is taken for a blinking one.
        assert!(out.iter().all(|p| (*p % SIDE == 32 || *p % SIDE == 33 || *p / SIDE == 32 || *p / SIDE == 33) || [10 * SIDE + 50, 50 * SIDE + 12].contains(p)), "{name}");
    }
}

#[test]
fn the_cross_settings_move_it_widen_each_arm_and_turn_it_off() {
    let d = folder("settings");
    let p = d.join("quad.mib");
    write_mib(&p, true, true);
    let auto = MaskSettings { hot: false, blinking: false, ..MaskSettings::default() };
    let count = |m: MaskSettings| left_out(&read(&p, Some(m))).len();
    assert_eq!(count(auto), 2 * 64 * 2 - 4);
    assert_eq!(count(MaskSettings { cross: CrossMode::Off, ..auto }), 0);
    // Moved: the up-and-down arm at column 20, its two columns 19 and 20.
    let moved = read(&p, Some(MaskSettings { x: 20.0, ..auto }));
    assert_eq!(moved.cross, Some(Cross { x: 20.0, ..QUAD }));
    let m = moved.left_out.as_ref().unwrap();
    assert!(m[5 * SIDE + 19] && m[5 * SIDE + 20] && !m[5 * SIDE + 32] && m[32 * SIDE + 5]);
    // Each arm its own width: 4 columns, 1 row.
    let wide = read(&p, Some(MaskSettings { width: 4.0, height: 1.0, ..auto }));
    let m = wide.left_out.as_ref().unwrap();
    assert_eq!((0..SIDE).filter(|x| m[5 * SIDE + x]).collect::<Vec<_>>(), vec![31, 32, 33, 34]);
    assert_eq!((0..SIDE).filter(|y| m[y * SIDE + 5]).collect::<Vec<_>>(), vec![32]);
    // An arm 0 wide is no arm.
    assert_eq!(count(MaskSettings { height: 0.0, ..auto }), 2 * 64);
    // On, on a file with no cross: the middle, two pixels each way.
    let plain = d.join("plain.mib");
    write_mib(&plain, false, false);
    assert_eq!(read(&plain, Some(auto)).cross, None);
    assert_eq!(read(&plain, Some(MaskSettings { cross: CrossMode::On, ..auto })).cross, Some(Cross { x: 32.0, y: 32.0, width: 2.0, height: 2.0 }));
    // Hot pixels and blinking pixels off: nothing else left out.
    assert!(read(&plain, Some(auto)).left_out.is_none());
}
