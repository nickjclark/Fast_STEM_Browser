//! HyperSpy files: made here with the viewer's own writer, which uses HyperSpy's layout, and,
//! when `HSPY_TEST_DIR` names a folder of files HyperSpy wrote with a `reference.json` of
//! HyperSpy's own reading of them, checked against that.

use std::path::{Path, PathBuf};

use browse_core::{metadata, reader};
use save_core::{Axis, Compression, Hdf5Options, IfExists, Job, Signal, save_hdf5};

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("stem_hspy_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const H: usize = 6;
const W: usize = 8;
const FRAMES: usize = 4;

/// An image in nm and a series of frames in Å, in one file.
fn write_two(path: &Path, compression: Compression) -> (Vec<f32>, Vec<u16>) {
    let img: Vec<f32> = (0..H * W).map(|i| i as f32 * 0.5 - 3.0).collect();
    let series: Vec<u16> = (0..FRAMES * H * W).map(|i| (i * 7) as u16).collect();
    let mut a = Signal::image("HAADF", H, W, &img).calibrated(0.0125, "nm");
    a.axes[0].offset = 1.5;
    let mut b = Signal::series("Series", FRAMES, H, W, &series).calibrated(0.5, "Å");
    b.axes[0] = Axis::new("time", 0.2, 0.0, "s", true);
    let opt = Hdf5Options { compression, if_exists: IfExists::Replace, ..Hdf5Options::default() };
    save_hdf5(path, &[a, b], &opt, &Job::new()).unwrap();
    (img, series)
}

#[test]
fn a_hyperspy_file_named_h5_or_hdf5_has_its_facts_and_can_be_saved_from() {
    let d = folder("h5_name");
    let p = d.join("two.hspy");
    write_two(&p, Compression::None);
    for ext in ["h5", "hdf5"] {
        let q = d.join(format!("two.{ext}"));
        std::fs::copy(&p, &q).unwrap();
        let m = metadata::read(&q).unwrap();
        assert_eq!(m.images.len(), 2, "{ext}");
        assert_eq!(metadata::all_tags(&q).unwrap().len(), 2, "{ext}");
        let s = browse_core::export::source_info(&q, 1).unwrap();
        assert_eq!((s.x.scale, s.x.unit.as_str()), (0.5, "Å"), "{ext}");
    }
}

fn check_two(compression: Compression, name: &str) {
    let p = folder(name).join("two.hspy");
    let (img, series) = write_two(&p, compression);
    assert!(reader::is_image_file(&p));

    let a = reader::open(&p, 0).unwrap();
    assert_eq!((a.w, a.h, a.frames), (W, H, 1));
    // A compressed (or chunked) image is read whole when opened, so its thumbnail is made from
    // that one read; a compressed series only its first frame (below).
    if compression != Compression::None {
        assert!(a.read_at_open());
    }
    assert_eq!(a.channels, ["HAADF", "Series"]);
    assert_eq!((a.scale, a.unit.as_str()), (Some(0.0125), "nm"));
    assert_eq!(a.frame().unwrap(), img);

    let b = reader::open(&p, 1).unwrap();
    assert_eq!((b.w, b.h, b.frames, b.channel), (W, H, FRAMES, 1));
    assert_eq!((b.scale, b.unit.as_str()), (Some(0.5), "Å"));
    let want: Vec<f32> = series.iter().map(|v| *v as f32).collect();
    assert_eq!(b.frames_up_to(FRAMES).unwrap(), want);
    assert_eq!(b.frames_range(2, 1).unwrap(), want[2 * H * W..3 * H * W]);
    assert_eq!(b.frames_range(1, 2).unwrap(), want[H * W..3 * H * W]);
    if compression != Compression::None {
        assert!(!b.read_at_open(), "a compressed series' other frames are read when asked for");
    }
    assert_eq!(b.raw_frames(0).unwrap().len(), FRAMES * H * W * 2);

    let m = metadata::read(&p).unwrap();
    assert_eq!(m.format, metadata::Format::Hspy);
    assert_eq!(m.images.len(), 2);
    assert_eq!(m.images[0].name.as_deref(), Some("HAADF"));
    assert_eq!((m.images[0].pixel_size, m.images[0].unit.as_deref()), (Some([0.0125, 0.0125]), Some("nm")));
    assert_eq!((m.images[1].width, m.images[1].height, m.images[1].frames), (W, H, FRAMES));

    let tags = metadata::all_tags(&p).unwrap();
    assert_eq!(tags.len(), 2);
    assert!(tags[1].iter().any(|(k, v)| k == "metadata.General.title" && v == "Series"), "{:?}", tags[1]);
}

#[test]
fn a_compressed_file_with_an_image_and_a_series_reads_back() {
    check_two(Compression::default(), "gzip");
    // An uncompressed file with an image and a series reads back.
    {
        check_two(Compression::None, "plain");
    }
}

#[test]
fn a_file_without_images_says_what_it_holds() {
    let d = folder("spectra");
    let p = d.join("si.hspy");
    let cube: Vec<f32> = vec![1.0; 3 * 4 * 10];
    let opt = Hdf5Options { if_exists: IfExists::Replace, ..Hdf5Options::default() };
    save_hdf5(&p, &[Signal::spectrum_image("EELS", 3, 4, 10, &cube)], &opt, &Job::new()).unwrap();
    assert_eq!(reader::open(&p, 0).err().as_deref(), Some("spectrum only"));
    assert!(metadata::read(&p).unwrap().images.is_empty());
}

#[test]
fn files_hyperspy_wrote_read_as_hyperspy_reads_them() {
    let Some(dir) = std::env::var_os("HSPY_TEST_DIR").map(PathBuf::from) else {
        eprintln!("HSPY_TEST_DIR not set: skipped");
        return;
    };
    let Ok(text) = std::fs::read_to_string(dir.join("reference.json")) else {
        eprintln!("no reference.json in {}: skipped", dir.display());
        return;
    };
    let reference: serde_json::Value = serde_json::from_str(&text).unwrap();
    for (name, r) in reference.as_object().unwrap() {
        let p = PathBuf::from(r["path"].as_str().unwrap());
        if !p.is_file() {
            eprintln!("{name}: missing, skipped");
            continue;
        }
        let im = reader::open(&p, 0).unwrap_or_else(|e| panic!("{name}: {e}"));
        let shape: Vec<usize> = r["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let (frames, h, w) = match shape.as_slice() {
            [h, w] => (1, *h, *w),
            [n, h, w] => (*n, *h, *w),
            s => panic!("{name}: shape {s:?}"),
        };
        assert_eq!((im.w, im.h, im.frames), (w, h, frames), "{name}");
        assert_eq!(im.scale, r["scale"].as_f64(), "{name}");
        assert_eq!(im.unit, r["units"].as_str().unwrap(), "{name}");
        assert_eq!(im.channels[0], r["title"].as_str().unwrap(), "{name}");
        let px = im.frames_up_to(frames).unwrap();
        assert_eq!(px[0] as f64, r["first"].as_f64().unwrap(), "{name}");
        assert_eq!(*px.last().unwrap() as f64, r["last"].as_f64().unwrap(), "{name}");
        let sum: f64 = px.iter().map(|v| *v as f64).sum();
        let want = r["sum"].as_f64().unwrap();
        assert!((sum - want).abs() <= 1e-9 * want.abs().max(1.0) * px.len() as f64, "{name}: sum {sum} against {want}");
        assert_eq!(metadata::read(&p).unwrap().images.len(), 1, "{name}");
        eprintln!("{name}: matches HyperSpy");
    }
    // Files that hold no image are refused with a reason.
    for (file, why) in [("spectrum.hspy", "spectrum only"), ("four_d.hspy", "4-D data")] {
        let p = dir.join(file);
        if p.is_file() {
            assert_eq!(reader::open(&p, 0).err().as_deref(), Some(why), "{file}");
        }
    }
}

#[test]
fn a_compressed_file_of_many_tiles_reads_back_exactly() {
    // Tiles of at most 600 bytes: dozens of them, uneven at the edges, read on every core at once.
    let (n, h, w) = (5, 37, 53);
    let series: Vec<u16> = (0..n * h * w).map(|i| ((i * 7919) % 65521) as u16).collect();
    let img: Vec<f32> = (0..h * w).map(|i| (i as f32 * 0.37).sin() * 100.0).collect();
    for (name, compression) in [("gzip", Compression::default()), ("plain", Compression::None)] {
        let p = folder(&format!("tiles_{name}")).join("tiles.hspy");
        let opt = Hdf5Options { compression, if_exists: IfExists::Replace, chunk_bytes: 600, ..Hdf5Options::default() };
        save_hdf5(&p, &[Signal::series("Series", n, h, w, &series), Signal::image("Image", h, w, &img)], &opt, &Job::new()).unwrap();
        let s = reader::open(&p, 0).unwrap();
        assert_eq!((s.w, s.h, s.frames), (w, h, n), "{name}");
        assert_eq!(s.frames_up_to(n).unwrap(), series.iter().map(|v| *v as f32).collect::<Vec<_>>(), "{name}");
        let all: Vec<f32> = series.iter().map(|v| *v as f32).collect();
        assert_eq!(s.frames_range(1, 3).unwrap(), all[h * w..4 * h * w], "{name}");
        assert_eq!(s.frame().unwrap(), all[..h * w], "{name}");
        let i = reader::open(&p, 1).unwrap();
        assert_eq!(i.frame().unwrap(), img, "{name}");
    }
}
