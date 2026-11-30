//! Strain (GPA) on a real image: finds its lattices, works out every map from each lattice's
//! first two spots, prints how far each map spreads, and writes the Maps view's pictures as PNG
//! files for checking by eye. The image is only read; an online-only file is refused.
//!
//! cargo run --release -p browse_core --example gpa_check -- <image> <folder for the PNGs> [lattices] [mask]

use std::path::PathBuf;
use std::time::Instant;

use browse_core::lattice::{FftMap, FftOptions, find_lattices, spacing_and_angle};
use browse_core::layers::{Filter, ImageInfo, Plane, Stop, Value, gpa};
use browse_core::measure::Scale;
use browse_core::metadata::{self, MetaError};
use browse_core::reader;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(path), Some(out)) = (args.first().map(PathBuf::from), args.get(1).map(PathBuf::from)) else {
        eprintln!("usage: gpa_check <image> <folder for the PNGs> [lattices] [mask]");
        std::process::exit(2);
    };
    let want: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2);
    let mask: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.2);
    match metadata::read(&path) {
        Err(MetaError::OnlineOnly) => {
            eprintln!("the file is online-only: not opened");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
        Ok(_) => {}
    }
    std::fs::create_dir_all(&out).expect("the folder for the PNGs");
    let im = reader::open(&path, 0).expect("readable");
    let data = im.frame().expect("pixels");
    let (w, h) = (im.w, im.h);
    println!("{}: {w} x {h} px", path.file_name().unwrap().to_string_lossy());
    let t = Instant::now();
    let map = FftMap::from_image(&data, w, h, &Scale::pixels(), FftOptions::default(), &Stop::never()).expect("fft");
    let lattices = find_lattices(&map, want);
    println!("lattices found in {:.2} s: {}", t.elapsed().as_secs_f64(), lattices.len());
    let info = ImageInfo { w, h, ..Default::default() };
    let plane = Plane::new(w, h, data);
    // The image itself, grey, at most 1024 px across.
    let k = w.max(h).div_ceil(1024).max(1);
    let (small, sw, sh) = browse_core::layers::dsp::box_down(&plane.data, w, h, k);
    let (lo, hi) = browse_core::layers::dsp::robust_range(&small);
    let rgba: Vec<u8> = small.iter().flat_map(|v| {
        let c = (((v - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0) * 255.0) as u8;
        [c, c, c, 255]
    }).collect();
    std::fs::write(out.join("image.png"), save_core::render::RgbaImage { width: sw, height: sh, rgba }.to_png().expect("png")).expect("written");
    for (n, f) in lattices.iter().enumerate() {
        let (d1, a1) = spacing_and_angle(f.g1);
        let (d2, a2) = spacing_and_angle(f.g2);
        println!("\nlattice {}: {:?}, spots {d1:.2} px at {a1:.1} deg and {d2:.2} px at {a2:.1} deg, {} spots used, rms {:.3} px", n + 1, f.kind, f.quality.used, f.quality.rms_px);
        let t = Instant::now();
        let m = match gpa::maps(&plane.data, w, h, [f.g1, f.g2], mask, 0.0, None, &Stop::never()) {
            Ok(m) => m,
            Err(e) => {
                println!("  no maps: {e:?}");
                continue;
            }
        };
        println!("  maps at full size in {:.2} s", t.elapsed().as_secs_f64());
        let names = ["along spot 1 (%)", "along spot 2 (%)", "exx (%)", "eyy (%)", "exy (%)", "rotation (deg)", "hydrostatic (%)", "max shear (%)"];
        // The middle half of the image, away from the edges.
        let middle: Vec<usize> = (h / 4..3 * h / 4).flat_map(|y| (w / 4..3 * w / 4).map(move |x| y * w + x)).collect();
        for (k, name) in names.iter().enumerate() {
            let scale = if k == 5 { 180.0 / std::f64::consts::PI } else { 100.0 };
            let mut v: Vec<f64> = middle.iter().map(|&i| m[i][k] as f64 * scale).collect();
            v.sort_by(f64::total_cmp);
            let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
            println!("  {name:18} middle half: 1 % {:+8.3}  25 % {:+8.3}  median {:+8.3}  75 % {:+8.3}  99 % {:+8.3}", q(0.01), q(0.25), q(0.5), q(0.75), q(0.99));
        }
        // The Maps view, as the window gets it.
        let mut v: Vec<Value> = gpa::Gpa::default().params(&info).into_iter().map(|d| d.default).collect();
        v[gpa::SPOTS] = Value::Weights(vec![f.g1[0], f.g1[1], f.g2[0], f.g2[1]]);
        v[gpa::MASK] = Value::Num(mask);
        let t = Instant::now();
        let view = gpa::Gpa::default().tool_data(&plane, &v, &info, &Stop::never()).expect("the Maps view");
        println!("  Maps view in {:.2} s", t.elapsed().as_secs_f64());
        for tile in view.tiles.iter().flat_map(|g| g.tiles.iter()) {
            let Some(rgba) = &tile.rgba else { continue };
            let name: String = tile.label.split("  ").next().unwrap_or("map").chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect();
            let file = out.join(format!("lattice{}_{name}.png", n + 1));
            let png = save_core::render::RgbaImage { width: tile.w, height: tile.h, rgba: rgba.clone() }.to_png().expect("png");
            std::fs::write(&file, png).expect("written");
            println!("  {}  ->  {}", tile.label, file.display());
        }
    }
}
