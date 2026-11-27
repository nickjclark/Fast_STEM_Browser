//! Try the Patch-PCA peak search on real images, and draw the peaks for checking by eye.
//!
//! cargo run --release -p browse_core --example columns_check -- <out folder> [sigma=1] [thr=0.25,..] [dist=N] [ch=N] <image>...
//!
//! For each image it prints the spacing from the FFT (spots, and which were taken as lowest
//! orders), the spacing the Python app's ring method gives, and the number of peaks at each
//! threshold. It writes, per threshold, a PNG of the middle of the image (about 30 spacings
//! across, at least 1 screen pixel per image pixel) and one of the whole image shrunk to 1024 px,
//! with each peak ringed in cyan over a dark outline. The search runs on the image after a
//! Gaussian blur of `sigma` pixels (0 for none), as a blur layer below Patch-PCA would give.
//! Images are only read; online-only files are skipped.

use std::path::{Path, PathBuf};
use std::time::Instant;

use browse_core::columns;
use browse_core::layers::{ImageInfo, Stop};
use browse_core::metadata::{self, MetaError};
use browse_core::reader;

fn grey(v: f32, lo: f32, hi: f32) -> u8 {
    (((v - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0) * 255.0) as u8
}

/// A picture of `data` in grey with rings at `peaks`, for the region `x0, y0, side` drawn at
/// `out` pixels across.
fn picture(data: &[f32], w: usize, h: usize, region: [usize; 3], out: usize, peaks: &[[u32; 2]], ring_px: f64) -> save_core::render::RgbaImage {
    let [x0, y0, side] = region;
    let side = side.min(w - x0).min(h - y0);
    let k = side as f64 / out as f64;
    let mut vals: Vec<f32> = Vec::with_capacity(side * side / 16 + 1);
    for y in (y0..y0 + side).step_by(4) {
        for x in (x0..x0 + side).step_by(4) {
            vals.push(data[y * w + x]);
        }
    }
    vals.sort_by(f32::total_cmp);
    let (lo, hi) = (vals[vals.len() / 200], vals[vals.len() - 1 - vals.len() / 1000]);
    let mut rgba = vec![0u8; out * out * 4];
    for oy in 0..out {
        for ox in 0..out {
            // Mean of the image pixels under this output pixel.
            let (ax, bx) = ((ox as f64 * k) as usize, (((ox + 1) as f64 * k) as usize).max((ox as f64 * k) as usize + 1));
            let (ay, by) = ((oy as f64 * k) as usize, (((oy + 1) as f64 * k) as usize).max((oy as f64 * k) as usize + 1));
            let (mut s, mut n) = (0f64, 0usize);
            for y in ay..by.min(side) {
                for x in ax..bx.min(side) {
                    s += data[(y0 + y) * w + x0 + x] as f64;
                    n += 1;
                }
            }
            let g = grey((s / n.max(1) as f64) as f32, lo, hi);
            let i = (oy * out + ox) * 4;
            rgba[i..i + 4].copy_from_slice(&[g, g, g, 255]);
        }
    }
    let r = (ring_px / k).max(1.5);
    let mut put = |x: f64, y: f64, c: [u8; 3]| {
        if x >= 0.0 && y >= 0.0 && (x as usize) < out && (y as usize) < out {
            let i = ((y as usize) * out + x as usize) * 4;
            rgba[i..i + 3].copy_from_slice(&c);
        }
    };
    for p in peaks {
        let (py, px) = (p[0] as f64 + 0.5, p[1] as f64 + 0.5);
        if px < x0 as f64 || py < y0 as f64 || px >= (x0 + side) as f64 || py >= (y0 + side) as f64 {
            continue;
        }
        let (cx, cy) = ((px - x0 as f64) / k, (py - y0 as f64) / k);
        let steps = (r * 8.0).max(16.0) as usize;
        for (rad, c) in [(r + 1.0, [0, 0, 0]), (r, [0, 255, 255])] {
            for s in 0..steps {
                let a = s as f64 / steps as f64 * std::f64::consts::TAU;
                put(cx + rad * a.cos(), cy + rad * a.sin(), c);
            }
        }
    }
    save_core::render::RgbaImage { width: out, height: out, rgba }
}

fn blur(data: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.0 {
        return data.to_vec();
    }
    pca_core::filter::gaussian(data, w, h, sigma, &pca_core::Control::none()).unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(out) = args.first().map(PathBuf::from) else {
        eprintln!("usage: columns_check <out folder> [sigma=1] [thr=0.25,..] <image>...");
        std::process::exit(2);
    };
    std::fs::create_dir_all(&out).unwrap();
    let mut sigma = 1.0;
    let mut thresholds = vec![0.25];
    let mut dist: Option<usize> = None;
    let mut channel = 0usize;
    let mut files = Vec::new();
    for a in &args[1..] {
        if let Some(v) = a.strip_prefix("sigma=") {
            sigma = v.parse().unwrap();
        } else if let Some(v) = a.strip_prefix("ch=") {
            channel = v.parse().unwrap();
        } else if let Some(v) = a.strip_prefix("dist=") {
            dist = Some(v.parse().unwrap());
        } else if let Some(v) = a.strip_prefix("thr=") {
            thresholds = v.split(',').map(|x| x.parse().unwrap()).collect();
        } else {
            files.push(PathBuf::from(a));
        }
    }
    for path in files {
        run(&path, &out, sigma, &thresholds, dist, channel);
    }
}

fn run(path: &Path, out: &Path, sigma: f64, thresholds: &[f64], dist: Option<usize>, channel: usize) {
    let name = path.file_stem().unwrap().to_string_lossy().to_string();
    match metadata::read(path) {
        Err(MetaError::OnlineOnly) => {
            println!("{name}: online-only, skipped");
            return;
        }
        Err(e) => {
            println!("{name}: {e}");
            return;
        }
        Ok(_) => {}
    }
    let im = match reader::open(path, channel) {
        Ok(i) => i,
        Err(e) => {
            println!("{name}: {e}");
            return;
        }
    };
    let raw = im.frame().expect("pixels");
    let (w, h) = (im.w, im.h);
    let info = ImageInfo { w, h, scale: im.scale, unit: im.unit.clone(), channels: im.channels.clone(), channel, ..Default::default() };
    let nm = info.nm_per_px();
    println!("== {name}: {w} x {h}, {} per px, channel {}", nm.map_or("uncalibrated".to_string(), |v| format!("{v:.5} nm")), im.channels.get(channel).cloned().unwrap_or_default());
    let t = Instant::now();
    let sp = columns::fft_spacing(&raw, &info, &Stop::never());
    let fft_ms = t.elapsed().as_secs_f64() * 1e3;
    let spacing = match &sp {
        Ok(Some(s)) => {
            println!("  FFT spacing {:.2} px ({}), distance {} px, {fft_ms:.0} ms", s.px, nm.map_or(String::new(), |v| format!("{:.4} nm", s.px * v)), s.distance());
            for (p, low) in &s.spots {
                println!("    spot d {:.4} ratio {:8.0} angle {:6.1} {}", p.d, p.ratio, p.angle_deg, if *low { "used" } else { "" });
            }
            Some(s.px)
        }
        Ok(None) => {
            println!("  FFT: no spot in the band ({fft_ms:.0} ms)");
            None
        }
        Err(e) => {
            println!("  FFT failed: {e}");
            None
        }
    };
    let rings = pca_core::lattice::estimate_spacings(&raw, w, h, nm.unwrap_or(0.0), 2, 0.15, 0.70);
    println!("  Python ring method: {}", rings.iter().map(|r| format!("{:.2} px ({:.1})", r.spacing_px, r.strength)).collect::<Vec<_>>().join(", "));
    let distance = dist.unwrap_or_else(|| spacing.map_or(columns::FALLBACK_DISTANCE, columns::auto_distance));
    println!("  distance used {distance}");
    let sm = blur(&raw, w, h, sigma);
    let t_flat = Instant::now();
    let flat = columns::flatten(&sm, w, h, spacing.unwrap_or(columns::FALLBACK_DISTANCE as f64 / columns::DISTANCE_SHARE), &Stop::never()).unwrap();
    println!("  flattening {:.0} ms", t_flat.elapsed().as_secs_f64() * 1e3);
    let side = spacing.map_or(512.0, |s| (30.0 * s).max(256.0)).min(w.min(h) as f64) as usize;
    let crop = [(w - side) / 2, (h - side) / 2, side];
    for &thr in thresholds {
        let t = Instant::now();
        let peaks = columns::find(&flat, w, h, distance, thr, &Stop::never()).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let area = (w * h) as f64;
        let expect = spacing.map(|s| area / (s * s));
        println!("  threshold {thr}: {} peaks in {ms:.0} ms{}", peaks.len(), expect.map_or(String::new(), |e| format!(" ({:.2} per lattice cell)", peaks.len() as f64 / e)));
        let ring = distance as f64 * 0.45;
        let mid = picture(&sm, w, h, crop, side.clamp(512, 900), &peaks, ring);
        std::fs::write(out.join(format!("{name}_thr{thr}_middle.png")), mid.to_png().unwrap()).unwrap();
        let whole_side = w.min(h);
        let all = picture(&sm, w, h, [0, 0, whole_side], 1024.min(whole_side), &peaks, ring);
        std::fs::write(out.join(format!("{name}_thr{thr}_whole.png")), all.to_png().unwrap()).unwrap();
    }
}
