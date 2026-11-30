//! NumPy `.npy` files, written here byte by byte: every number type, both byte orders, C and
//! Fortran order, 2-D images, 3-D videos and spectrum images, 4-D scans and 3-D arrays read as 4D.

use std::path::{Path, PathBuf};

use fsb_engine::{fourd, reader};

fn folder(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("npy_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A test value at an index: different for neighbouring places, and small enough for any type.
fn value(i: &[usize]) -> f64 {
    i.iter().fold(0.0, |a, k| a * 7.0 + *k as f64 + 1.0) % 101.0
}

/// Write an array of `shape` whose value at each index is `value(index)`, as numpy would: `descr`
/// such as "<f4" or ">u2", in Fortran order if asked, the header padded to 64 bytes.
fn write(path: &Path, descr: &str, fortran: bool, shape: &[usize]) {
    let tuple = match shape {
        [one] => format!("({one},)"),
        s => format!("({})", s.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut text = format!("{{'descr': '{descr}', 'fortran_order': {}, 'shape': {tuple}, }}", if fortran { "True" } else { "False" });
    while (10 + text.len() + 1) % 64 != 0 {
        text.push(' ');
    }
    text.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((text.len() as u16).to_le_bytes());
    b.extend(text.as_bytes());
    // Every index, in the file's order: the last axis fastest in C order, the first in Fortran.
    let n: usize = shape.iter().product();
    let big = descr.starts_with('>');
    for k in 0..n {
        let mut idx = vec![0; shape.len()];
        let mut r = k;
        let axes: Vec<usize> = if fortran { (0..shape.len()).collect() } else { (0..shape.len()).rev().collect() };
        for a in axes {
            idx[a] = r % shape[a];
            r /= shape[a];
        }
        let v = value(&idx);
        let mut bytes: Vec<u8> = match &descr[1..] {
            "u1" | "b1" => vec![v as u8],
            "i1" => vec![v as i8 as u8],
            "u2" => (v as u16).to_le_bytes().to_vec(),
            "i2" => (v as i16).to_le_bytes().to_vec(),
            "u4" => (v as u32).to_le_bytes().to_vec(),
            "i4" => (v as i32).to_le_bytes().to_vec(),
            "u8" => (v as u64).to_le_bytes().to_vec(),
            "i8" => (v as i64).to_le_bytes().to_vec(),
            "f4" => (v as f32).to_le_bytes().to_vec(),
            "f8" => v.to_le_bytes().to_vec(),
            d => panic!("{d}"),
        };
        if big {
            bytes.reverse();
        }
        b.extend(bytes);
    }
    std::fs::write(path, b).unwrap();
}

#[test]
fn images_of_every_type_order_and_byte_order() {
    let d = folder("images");
    let types = ["u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8"];
    for t in types {
        for end in ["<", ">"] {
            for fortran in [false, true] {
                let p = d.join(format!("{t}_{}_{}.npy", if end == "<" { "le" } else { "be" }, if fortran { "f" } else { "c" }));
                write(&p, &format!("{end}{t}"), fortran, &[5, 6]);
                let im = reader::open(&p, 0).unwrap_or_else(|e| panic!("{p:?}: {e}"));
                assert_eq!((im.w, im.h, im.frames, im.scale), (6, 5, 1, None), "{p:?}");
                let px = im.frame().unwrap();
                for y in 0..5 {
                    for x in 0..6 {
                        assert_eq!(px[y * 6 + x] as f64, value(&[y, x]), "{p:?} at {y}, {x}");
                    }
                }
            }
        }
    }
}

#[test]
fn three_axes_open_as_a_video_or_a_spectrum_image() {
    let d = folder("three");
    // Frames first: 3 frames of 4 x 5.
    for (descr, fortran) in [("<u2", false), (">f4", false), ("<i8", true)] {
        let p = d.join(format!("video_{}_{fortran}.npy", &descr[1..]));
        write(&p, descr, fortran, &[3, 4, 4]);
        let im = reader::open(&p, 0).unwrap();
        assert_eq!((im.w, im.h, im.frames, im.channels.clone()), (4, 4, 3, vec!["Video".to_string()]), "{p:?}");
        let all = im.frames_range(0, 3).unwrap();
        for f in 0..3 {
            for y in 0..4 {
                for x in 0..4 {
                    assert_eq!(all[(f * 4 + y) * 4 + x] as f64, value(&[f, y, x]), "{p:?}");
                }
            }
        }
    }
    // Frames last, read straight from the file and put in order in memory.
    for (descr, fortran) in [("<f4", false), ("<f4", true)] {
        let p = d.join(format!("last_{fortran}.npy"));
        write(&p, descr, fortran, &[6, 6, 3]);
        let im = reader::open(&p, 0).unwrap();
        assert_eq!((im.w, im.h, im.frames), (6, 6, 3), "{p:?}");
        let all = im.frames_range(0, 3).unwrap();
        assert_eq!(all[(2 * 6 + 1) * 6 + 4] as f64, value(&[1, 4, 2]), "{p:?}");
    }
    // A long last axis: a spectrum image, shown for now as a series of energy slices.
    let p = d.join("si.npy");
    write(&p, "<f4", false, &[3, 4, 200]);
    let im = reader::open(&p, 0).unwrap();
    assert_eq!((im.w, im.h, im.frames, im.channels[0].as_str()), (4, 3, 200, "Spectrum image"));
    let slice = im.frames_range(150, 1).unwrap();
    assert_eq!(slice[2 * 4 + 1] as f64, value(&[2, 1, 150]));
}

#[test]
fn four_axes_open_as_4d_stem() {
    let d = folder("fourd");
    for (k, (descr, fortran)) in [("<u2", false), (">u2", false), ("|u1", false), ("<f8", true), (">i4", true), ("<i8", false)].into_iter().enumerate() {
        let p = d.join(format!("scan{k}.npy"));
        write(&p, descr, fortran, &[3, 2, 4, 5]);
        let cube = fourd::open(&p).unwrap_or_else(|e| panic!("{p:?}: {e}"));
        assert_eq!((cube.scan, cube.det), ([3, 2], [4, 5]), "{p:?}");
        let pat = cube.pattern(2, 1).unwrap();
        for y in 0..4 {
            for x in 0..5 {
                assert_eq!(pat[y * 5 + x] as f64, value(&[2, 1, y, x]), "{p:?}");
            }
        }
        // The browser's image: each pattern's sum.
        let im = reader::open(&p, 0).unwrap();
        assert_eq!((im.w, im.h, im.channels.clone()), (2, 3, vec!["Sum".to_string()]));
    }
}

#[test]
fn a_square_number_of_patterns_can_be_a_scan_or_a_video() {
    let d = folder("either");
    // 256 positions of 8 x 8 patterns: a video first; a spectrum image with its energy first, and
    // 4D-STEM, offered.
    let p = d.join("either.npy");
    write(&p, "<f4", false, &[256, 8, 8]);
    let im = reader::open(&p, 0).unwrap();
    assert_eq!(im.channels, ["Video", "Spectrum image", "4D-STEM"]);
    assert_eq!(im.frames, 256);
    // Not 4D-STEM unless asked for: the browser treats it as a video.
    assert!(fourd::open(&p).is_err());
    let as_4d = reader::open(&p, 2).unwrap();
    assert_eq!((as_4d.w, as_4d.h, as_4d.channel), (16, 16, 2));
    let cube = fourd::open(&p).unwrap();
    assert_eq!((cube.scan, cube.det), ([16, 16], [8, 8]));
    assert_eq!(cube.pattern(1, 3).unwrap()[9] as f64, value(&[16 + 3, 1, 1]));
    // Back to the video: no longer 4D.
    reader::open(&p, 0).unwrap();
    assert!(fourd::open(&p).is_err());
}

#[test]
fn other_contents_are_refused_with_a_reason() {
    let d = folder("refused");
    let header = |dict: &str| {
        let mut text = dict.to_string();
        while (10 + text.len() + 1) % 64 != 0 {
            text.push(' ');
        }
        text.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend((text.len() as u16).to_le_bytes());
        b.extend(text.as_bytes());
        b
    };
    let cases = [
        ("{'descr': '|O', 'fortran_order': False, 'shape': (2, 2), }", "Python objects"),
        ("{'descr': '<c8', 'fortran_order': False, 'shape': (2, 2), }", "complex"),
        ("{'descr': '<f4', 'fortran_order': False, 'shape': (7,), }", "list of 7"),
        ("{'descr': '<f4', 'fortran_order': False, 'shape': (40, 40), }", "shorter"),
    ];
    for (k, (dict, why)) in cases.iter().enumerate() {
        let p = d.join(format!("bad{k}.npy"));
        let mut b = header(dict);
        b.extend([0u8; 64]);
        std::fs::write(&p, b).unwrap();
        let e = reader::open(&p, 0).err().unwrap_or_else(|| panic!("{dict} opened"));
        assert!(e.contains(why), "{dict}: {e}");
    }
}

/// Each file numpy read in `NPY_TEST_DIR` (`verify/engine/npy_reference.py`) read here the same
/// way: its first reading, all frames, its sum and values at numpy's random places; 4D-STEM by
/// its patterns. Files numpy can't give numbers for must be refused.
#[test]
fn files_read_as_numpy_reads_them() {
    use fsb_engine::reader::npy::{Kind, readings};
    let Some(dir) = std::env::var_os("NPY_TEST_DIR").map(PathBuf::from) else {
        eprintln!("NPY_TEST_DIR not set: skipped");
        return;
    };
    let text = std::fs::read_to_string(dir.join("reference.json")).unwrap();
    let refs: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for (name, r) in refs.as_object().unwrap() {
        let p = dir.join(name);
        if r.get("refused").is_some() {
            assert!(reader::open(&p, 0).is_err(), "{name} opened, numpy says {}", r["refused"]);
            *counts.entry("refused".into()).or_default() += 1;
            continue;
        }
        let shape: Vec<usize> = r["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let kinds = readings(&shape);
        if kinds.is_empty() {
            assert!(reader::open(&p, 0).is_err(), "{name}");
            *counts.entry(format!("{}-D, not an image", shape.len())).or_default() += 1;
            continue;
        }
        *counts.entry(format!("{shape:?} as {:?}", kinds[0]).chars().filter(|c| !c.is_ascii_digit() || shape.len() < 3).collect()).or_default() += 1;
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-4 * b.abs().max(1.0) + 1e-3;
        let points = r["points"].as_array().unwrap();
        let at = |q: &serde_json::Value| -> (Vec<usize>, f64) { (q[0].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect(), q[1].as_f64().unwrap()) };
        if kinds[0] == Kind::FourD {
            let cube = fourd::open(&p).unwrap_or_else(|e| panic!("{name}: {e}"));
            for q in points {
                let (i, v) = at(q);
                let (sy, sx, dy, dx) = if i.len() == 4 { (i[0], i[1], i[2], i[3]) } else { (i[0] / cube.scan[1], i[0] % cube.scan[1], i[1], i[2]) };
                let pat = cube.pattern(sy, sx).unwrap();
                assert!(close(pat[dy * cube.det[1] + dx] as f64, v), "{name} at {i:?}");
            }
            continue;
        }
        let im = reader::open(&p, 0).unwrap_or_else(|e| panic!("{name}: {e}"));
        let all = im.frames_range(0, im.frames.max(1)).unwrap();
        let sum: f64 = all.iter().map(|v| *v as f64).sum();
        assert!(close(sum, r["sum"].as_f64().unwrap()), "{name}: sum {sum} against {}", r["sum"]);
        for q in points {
            let (i, v) = at(q);
            let (f, y, x) = match kinds[0] {
                Kind::Image => (0, i[0], i[1]),
                Kind::Video { axis: 0 } | Kind::Spectra { axis: 0 } => (i[0], i[1], i[2]),
                _ => (i[2], i[0], i[1]),
            };
            assert!(close(all[(f * im.h + y) * im.w + x] as f64, v), "{name} at {i:?}");
        }
    }
    eprintln!("{counts:#?}");
}
