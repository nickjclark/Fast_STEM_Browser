//! Try the automatic lattice search (`lattice::find_lattices`) on real images, and draw what it
//! found on the FFT for checking by eye.
//!
//! cargo run --release -p browse_core --example lattice_search_check -- <out folder> [n=3] [ch=N] <image>...
//!
//! For each image it prints each lattice found (cell, verdict, spots used of those predicted) and
//! the twist between the first two, and writes a PNG of the middle of the FFT (log power) with
//! each lattice's predicted spots ringed in its own colour: full where a spot was found and used,
//! faint where none was. Images are only read; online-only files are skipped.

use std::path::{Path, PathBuf};
use std::time::Instant;

use browse_core::lattice::{FftMap, FftOptions, SpotStatus, find_lattices, twist};
use browse_core::layers::{Stop, spectral};
use browse_core::measure::Scale;
use browse_core::metadata::{self, MetaError};
use browse_core::reader;

const COLOURS: [[u8; 3]; 4] = [[0, 255, 255], [255, 0, 255], [255, 255, 0], [80, 255, 80]];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(&args[0]);
    std::fs::create_dir_all(&out).unwrap();
    let (mut n, mut ch) = (3usize, 0usize);
    for a in &args[1..] {
        if let Some(v) = a.strip_prefix("n=") {
            n = v.parse().unwrap();
        } else if let Some(v) = a.strip_prefix("ch=") {
            ch = v.parse().unwrap();
        } else {
            run(Path::new(a), &out, n, ch);
        }
    }
}

fn run(path: &Path, out: &Path, count: usize, channel: usize) {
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
    let nm = browse_core::layers::ImageInfo { w, h, scale: im.scale, unit: im.unit.clone(), ..Default::default() }.nm_per_px();
    let scale = match nm {
        Some(s) => Scale::square(s, "nm"),
        None => Scale::pixels(),
    };
    println!("== {name}: {w} x {h}, {}", nm.map_or("uncalibrated".to_string(), |v| format!("{v:.5} nm per px")));
    let t = Instant::now();
    let map = match FftMap::from_image(&raw, w, h, &scale, FftOptions::default(), &Stop::never()) {
        Ok(m) => m,
        Err(e) => {
            println!("  {e}");
            return;
        }
    };
    let map_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let found = find_lattices(&map, count);
    println!("  FFT {map_ms:.0} ms, search {:.0} ms, {} found", t.elapsed().as_secs_f64() * 1e3, found.len());
    for (i, f) in found.iter().enumerate() {
        let q = &f.quality;
        println!(
            "  {i}: {:?} a {:.4} b {:.4} gamma {:.2}  orientation {:.2}  {:?}  used {} of {} (to highest order {})  rms {:.2} px",
            f.kind, f.cell.a, f.cell.b, f.cell.gamma_deg, f.orientation_deg, q.verdict, q.used, q.predicted, q.predicted_to_highest, q.rms_px
        );
        for note in &q.notes {
            println!("       {note}");
        }
    }
    for i in 0..found.len() {
        for j in i + 1..found.len() {
            let t = twist(&found[i], &found[j]);
            println!("  twist {i}-{j}: {:.2} deg (modulo {})", t.angle_deg, t.period_deg);
        }
    }
    // The middle of the FFT, out to a little past the furthest spot used.
    let reach = found.iter().flat_map(|f| f.reflections.iter().filter(|r| r.status == SpotStatus::Used)).map(|r| r.predicted[0].hypot(r.predicted[1])).fold(0.0, f64::max);
    let Ok((pic, n)) = spectral::fft_picture(&raw, w, h, 2048, &Stop::never()) else { return };
    if n == 0 {
        return;
    }
    // Frequency per picture pixel, in the units of the fit.
    let df = 1.0 / (n as f64 * nm.unwrap_or(1.0));
    let half = if reach > 0.0 { ((1.25 * reach / df) as usize).clamp(64, n / 2) } else { n / 2 };
    let side = 2 * half;
    let (c0, c1) = (n / 2 - half, n / 2 - half);
    let mut vals: Vec<f32> = Vec::with_capacity(side * side);
    for y in 0..side {
        for x in 0..side {
            vals.push(pic[(c1 + y) * n + c0 + x]);
        }
    }
    let mut sorted = vals.clone();
    sorted.sort_by(f32::total_cmp);
    let (lo, hi) = (sorted[sorted.len() / 5], sorted[sorted.len() - 1 - sorted.len() / 2000]);
    let k = (1024.0 / side as f64).max(1.0);
    let o = (side as f64 * k) as usize;
    let mut rgba = vec![0u8; o * o * 4];
    for oy in 0..o {
        for ox in 0..o {
            let v = vals[((oy as f64 / k) as usize).min(side - 1) * side + ((ox as f64 / k) as usize).min(side - 1)];
            let g = (((v - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0) * 255.0) as u8;
            rgba[(oy * o + ox) * 4..(oy * o + ox) * 4 + 4].copy_from_slice(&[g, g, g, 255]);
        }
    }
    let mut put = |x: f64, y: f64, c: [u8; 3]| {
        if x >= 0.0 && y >= 0.0 && (x as usize) < o && (y as usize) < o {
            let i = ((y as usize) * o + x as usize) * 4;
            rgba[i..i + 3].copy_from_slice(&c);
        }
    };
    let ring = 7.0;
    for (li, f) in found.iter().enumerate() {
        let c = COLOURS[li % COLOURS.len()];
        for r in &f.reflections {
            let faint = r.status != SpotStatus::Used;
            let col = if faint { [c[0] / 3, c[1] / 3, c[2] / 3] } else { c };
            for sign in [1.0, -1.0] {
                let (fx, fy) = (sign * r.predicted[0] / df, sign * r.predicted[1] / df);
                let (cx, cy) = ((fx + half as f64) * k, (fy + half as f64) * k);
                for s in 0..64 {
                    let a = s as f64 / 64.0 * std::f64::consts::TAU;
                    put(cx + (ring + 1.0) * a.cos(), cy + (ring + 1.0) * a.sin(), [0, 0, 0]);
                    put(cx + ring * a.cos(), cy + ring * a.sin(), col);
                }
            }
        }
    }
    let img = save_core::render::RgbaImage { width: o, height: o, rgba };
    std::fs::write(out.join(format!("{name}_lattices.png")), img.to_png().unwrap()).unwrap();
}
