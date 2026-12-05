//! Real-file check of the EDS (Velox stream) and DM spectrum-image readers. Writes, for each
//! spectrum image in each file, its axes, the summed spectrum and the spectra at a few pixels, so
//! that `verify/engine/spectrum_files_check.py` can compare them with RosettaSciIO and HyperSpy.
//! Sample data is never committed, so this is a program here and not a test.
//!
//!   spectrum_files_check <output folder> <file.emd or .dm3> [more files]
//!
//! Prints the time each step took and the memory the decoded cube takes. With `SPECTRUM_PCA` set,
//! also times the viewer's PCA of the whole scan (channels binned to at most 2048, Poisson
//! weighting) and of the cube rebuilt from 5 components, and its NMF with 4 components (the 4D
//! view's NMF; also on a quarter of the scan and the middle half of the channels).

use std::path::Path;
use std::time::Instant;

use fsb_engine::spectrum::*;
use serde_json::json;

const LIMIT: usize = 8 << 30;
/// Pixels whose spectra are written: (x, y) as fractions of the scan.
const AT: [(f64, f64); 4] = [(0.0, 0.0), (0.5, 0.5), (0.25, 0.75), (0.99, 0.01)];

fn write_f64(dir: &Path, name: &str, v: &[f64]) {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join(name), b).unwrap();
}

fn check(out: &Path, path: &Path, k: usize, s: &EelsSignal, open_s: f64) -> serde_json::Value {
    let t = Instant::now();
    let sum = s.sum_spectrum(Rect::full(s.nx, s.ny), LIMIT, &Control::none()).unwrap();
    let sum_s = t.elapsed().as_secs_f64();
    write_f64(out, &format!("{k}_sum.f64"), &sum);
    let mut pixels = Vec::new();
    for (i, (fx, fy)) in AT.iter().enumerate() {
        let (x, y) = (((s.nx as f64 * fx) as usize).min(s.nx - 1), ((s.ny as f64 * fy) as usize).min(s.ny - 1));
        write_f64(out, &format!("{k}_px{i}.f64"), &s.spectrum(x, y).unwrap());
        pixels.push([x, y]);
    }
    // A window of a tenth of the channels from the middle, and a rectangle's sum.
    let c = s.ne / 2..s.ne / 2 + (s.ne / 10).max(1);
    let t = Instant::now();
    let win = s.window_image(Rect::full(s.nx, s.ny), c.clone(), LIMIT, &Control::none()).unwrap();
    let win_s = t.elapsed().as_secs_f64();
    write_f64(out, &format!("{k}_window.f64"), &win);
    let r = Rect { x: s.nx / 4, y: s.ny / 4, w: (s.nx / 3).max(1), h: (s.ny / 3).max(1) };
    let t = Instant::now();
    write_f64(out, &format!("{k}_rect.f64"), &s.sum_spectrum(r, LIMIT, &Control::none()).unwrap());
    let rect_s = t.elapsed().as_secs_f64();
    let e = &s.energy;
    println!(
        "{} [{k}] {}: {} x {} x {}, {} + {} x ch {}; open {:.3} s, sum {:.3} s, window {:.4} s, rect {:.4} s, held {:.1} MB",
        path.display(),
        s.title,
        s.nx,
        s.ny,
        s.ne,
        e.offset,
        e.dispersion,
        e.unit,
        open_s,
        sum_s,
        win_s,
        rect_s,
        s.memory_bytes() as f64 / 1e6
    );
    for n in &s.notes {
        println!("  {n}");
    }
    if std::env::var_os("SPECTRUM_PCA").is_some() {
        let bin = s.ne.div_ceil(2048).max(1);
        let settings = SpectrumSettings { memory_limit: 4 << 30, ..SpectrumSettings::default() };
        let t = Instant::now();
        match decompose_binned(s, &PcaRegion::full(s), bin, &settings, &Control::none()) {
            Ok(d) => {
                let pca_s = t.elapsed().as_secs_f64();
                let t = Instant::now();
                let r = d.rebuilt(s, 5).unwrap();
                let w = r.window_image(Rect::full(s.nx, s.ny), 0..r.ne, LIMIT, &Control::none()).unwrap();
                println!("  PCA (bin {bin}): {pca_s:.2} s, {} kept, suggested {}; rebuilt from 5 and its whole window {:.3} s ({} values)", d.kept(), d.advice.count, t.elapsed().as_secs_f64(), w.len());
            }
            Err(e) => println!("  PCA: {e}"),
        }
        let stop = fsb_engine::filters::Stop::never();
        let quarter = PcaRegion { rect: Rect { x: s.nx / 4, y: s.ny / 4, w: (s.nx / 2).max(2), h: (s.ny / 2).max(2) }, channels: s.ne / 4..s.ne * 3 / 4 };
        for (what, region) in [("whole", PcaRegion::full(s)), ("quarter", quarter)] {
            let t = Instant::now();
            match nmf(s, &region, bin, 4, true, Floor::none(), 4 << 30, &stop) {
                Ok(r) => println!(
                    "  NMF 4 ({what}, bin {}): {:.2} s on the {}, misfit {:.3} %, shares {:?}",
                    r.bin,
                    t.elapsed().as_secs_f64(),
                    r.on,
                    r.misfit.unwrap_or(f64::NAN) * 100.0,
                    r.share.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>()
                ),
                Err(e) => println!("  NMF ({what}): {e}"),
            }
        }
    }
    json!({"file": path.display().to_string(), "index": k, "title": s.title, "nx": s.nx, "ny": s.ny, "ne": s.ne,
        "offset": e.offset, "dispersion": e.dispersion, "unit": e.unit, "dx": s.spatial.dx, "space_unit": s.spatial.unit,
        "pixels": pixels, "window": [c.start, c.end], "rect": [r.x, r.y, r.w, r.h], "eds": s.kind == LossKind::Eds})
}

pub fn main() {
    let args: Vec<String> = crate::args().skip(1).collect();
    let out = Path::new(&args[0]);
    std::fs::create_dir_all(out).unwrap();
    let mut all = Vec::new();
    let mut k = 0;
    for f in &args[1..] {
        let path = Path::new(f);
        let t = Instant::now();
        let file = match open(path) {
            Ok(f) => f,
            Err(e) => {
                println!("{f}: {e}");
                continue;
            }
        };
        let open_s = t.elapsed().as_secs_f64();
        for line in file.summary() {
            println!("  {line}");
        }
        for s in &file.signals {
            all.push(check(out, path, k, s, open_s));
            k += 1;
        }
        if file.eds_si.is_some() {
            let t = Instant::now();
            let s = file.read_eds(LIMIT, &Control::none()).unwrap();
            let open_s = t.elapsed().as_secs_f64();
            all.push(check(out, path, k, &s, open_s));
            k += 1;
        }
    }
    std::fs::write(out.join("index.json"), serde_json::to_string_pretty(&all).unwrap()).unwrap();
}
