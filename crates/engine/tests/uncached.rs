//! The test switch that reads pixels with the file cache bypassed (`--uncached`, for timing):
//! every format it is used on must read the same pixels as without it. Its own test program, as
//! the switch is global.

use std::path::{Path, PathBuf};

use fsb_engine::{reader, thumb};
use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
use fsb_save::{IfExists, Job, Signal};

fn folder(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("uncached_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a_tiff_reads_the_same_with_the_cache_bypassed() {
    let d = folder("tiff");
    // Odd sizes, so rows and the pixel data's start are not on 4096-byte boundaries.
    let (w, h) = (1037, 1029);
    let img: Vec<f32> = (0..w * h).map(|i| (i as f32 * 0.37).sin() * 1000.0 + (i / w) as f32).collect();
    let p = d.join("a.tif");
    export_tiff(&p, &Signal::image("A", h, w, &img), &TiffOptions { depth: TiffDepth::Native, if_exists: IfExists::Replace }, &Job::new()).unwrap();
    let plain = reader::open(&p, 0).unwrap().frame().unwrap();
    reader::set_uncached(true);
    let im = reader::open(&p, 0);
    let back = im.as_ref().map_err(|e| e.clone()).and_then(|im| im.frame());
    let th = im.as_ref().map_err(|e| e.clone()).and_then(|im| thumb::rough(im, 256).and_then(|_| thumb::full(im, 256)));
    reader::set_uncached(false);
    let back = back.unwrap();
    assert!(back == plain && back == img, "the frame read with the cache bypassed differs");
    th.unwrap();
    let _ = std::fs::remove_dir_all(&d);
}
