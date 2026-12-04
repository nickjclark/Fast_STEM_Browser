//! Writes every filter's output for a crop of a real image, for `verify/engine/check_filters.py` to compare
//! with scipy, numpy and scikit-image:
//!   cargo run --release -p fsb_devtools --bin layers_dump -- <image file> <output folder>

use std::path::Path;

use fsb_engine::filters::dsp::{self, BandShape, Shape};
use fsb_engine::filters::{Stop, restore, scanline, spectral};

fn save(dir: &Path, name: &str, v: &[f32]) {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join(format!("{name}.f32")), bytes).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (file, dir) = (Path::new(&a[0]), Path::new(&a[1]));
    std::fs::create_dir_all(dir).unwrap();
    // Never open a file that is only in the cloud.
    let parent = file.parent().unwrap();
    let listed = fsb_engine::listing::list(parent, false);
    let entry = listed.files.iter().find(|e| e.path == file).expect("file not listed");
    assert!(!entry.online, "online-only file: not opening it");
    let im = fsb_engine::reader::open(file, 0).unwrap();
    let full = im.frame().unwrap();
    // A non-square crop, so that rows and columns can't be confused.
    let (w, h) = (512usize, 384usize);
    let (x0, y0) = ((im.w - w) / 2, (im.h - h) / 2);
    let src = dsp::crop(&full, im.w, x0, y0, w, h);
    drop(full);
    save(dir, "input", &src);
    let st = Stop::never();
    let s = |n: &str, v: Vec<f32>| save(dir, n, &v);
    for sigma in [0.7, 2.0, 20.0] {
        s(&format!("gaussian_{sigma}"), dsp::gaussian(&src, w, h, sigma, &st).unwrap());
    }
    for r in [1, 2, 5] {
        s(&format!("median_{r}"), dsp::median(&src, w, h, r, &st).unwrap());
    }
    s("despike", dsp::despike(&src, w, h, 8.0, &st).unwrap());
    s("median_circle_3", dsp::median_shaped(&src, w, h, 3, Shape::Circle, &st).unwrap());
    s("despike_circle_2", dsp::despike_shaped(&src, w, h, 8.0, 2, Shape::Circle, &st).unwrap());
    s("entropy_circle", dsp::entropy_shaped(&src, w, h, 4, Shape::Circle, 64, &st).unwrap());
    s("entropy_gauss", dsp::entropy_shaped(&src, w, h, 4, Shape::Gaussian, 64, &st).unwrap());
    s("sobel", dsp::sobel(&src, w, h, 1.0, &st).unwrap());
    s("entropy", dsp::entropy(&src, w, h, 4, &st).unwrap());
    let (fine, coarse) = (6.0, 60.0);
    for (nm, sh) in [("bw3", BandShape::Butterworth(3)), ("gauss", BandShape::Gaussian)] {
        s(&format!("band_low_{nm}"), dsp::bandpass(&src, w, h, Some(fine), None, sh, &st).unwrap());
        s(&format!("band_high_{nm}"), dsp::bandpass(&src, w, h, None, Some(coarse), sh, &st).unwrap());
        s(&format!("band_band_{nm}"), dsp::bandpass(&src, w, h, Some(fine), Some(coarse), sh, &st).unwrap());
    }
    s("absf", spectral::absf(&src, w, h, 1.0, &st).unwrap());
    s("wiener", spectral::wiener(&src, w, h, 1.0, &st).unwrap());
    s("flatten_plane", dsp::flatten_poly(&src, w, h, 1, &st).unwrap());
    s("flatten_poly3", dsp::flatten_poly(&src, w, h, 3, &st).unwrap());
    s("ball_erode_15", restore::ball_erode(&src, w, h, 15.0, 1.0, &st).unwrap());
    s("ball_open_10", restore::rolling_ball(&src, w, h, 10.0, 1.0, &st).unwrap());
    s("ball_open_40", restore::rolling_ball(&src, w, h, 40.0, 1.0, &st).unwrap());
    let (mn, mx) = src.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    s("clahe", restore::clahe(&src, w, h, mn, mx, 64, 48, 0.01, 256, &st).unwrap());
    let sigma = restore::estimate_noise(&src, w, h);
    println!("noise estimate: {sigma}");
    std::fs::write(dir.join("sigma.txt"), format!("{sigma}")).unwrap();
    s("nlm", restore::nlm(&src, w, h, 2, 5, 0.8 * sigma, sigma, &st, &|_| {}).unwrap());
    s("nlm_shaped", restore::nlm_shaped(&src, w, h, 2, 5, 0.8 * sigma, sigma, true, true, &st, &|_| {}).unwrap());
    let o = scanline::Options { brightness: true, shift: true, strength: 1.0 };
    s("scan", scanline::correct(&src, w, h, false, o, &st).unwrap().image);
    println!("done {w} x {h}");
}
