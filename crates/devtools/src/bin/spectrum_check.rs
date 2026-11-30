//! Real-file check of the spectrum-image engine. Writes what the engine returns so that
//! `verify/engine/spectrum_check.py` can compare it with `velox_emd.py` and HyperSpy. Sample data is never
//! committed, so this is a program here and not a test.
//!
//!   spectrum_check <output folder> <crop size> <file.emd> [more files]
//!
//! The PCA runs on a central crop of at most `crop size` pixels each way, to keep runs short.
//! `SPECTRUM_CHECK_LIMIT_MB` sets the memory limit of every call (default 4096).
//!
//!   spectrum_check --memory <sum|window|index|pca> <limit in MB> <file.emd>
//!
//! runs one operation alone, so that the process's peak memory can be read against the limit.

#![recursion_limit = "512"]

use std::path::Path;
use std::time::Instant;

use fsb_engine::spectrum::*;
use fsb_pca::Setting;
use serde_json::json;

const KEEP: usize = 32;
/// Rebuilt cubes above this many spectra are not written out.
const MAX_REBUILT: usize = 1 << 15;

fn limit() -> usize {
    std::env::var("SPECTRUM_CHECK_LIMIT_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4096) << 20
}

fn write_f64(dir: &Path, name: &str, v: &[f64]) {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join(name), b).unwrap();
}

fn write_f32(dir: &Path, name: &str, v: &[f32]) {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join(name), b).unwrap();
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn check(s: &EelsSignal, tag: &str, dir: &Path, crop: usize) -> serde_json::Value {
    let ctl = Control::none();
    let (nx, ny, ne) = (s.nx, s.ny, s.ne);
    let limit = limit();
    let points = [(0, 0), (nx / 2, ny / 2), (nx - 1, ny - 1)];
    let t = Instant::now();
    let mut spectra = Vec::with_capacity(3 * ne);
    for (x, y) in points {
        spectra.extend(s.spectrum(x, y).unwrap());
    }
    let spectrum_ms = ms(t) / 3.0;
    write_f64(dir, &format!("{tag}_spectra.f64"), &spectra);

    let rect = Rect { x: nx / 4, y: ny / 4, w: (nx / 2).max(1), h: (ny / 2).max(1) };
    let t = Instant::now();
    let sum = s.sum_spectrum(rect, limit, &ctl).unwrap();
    let rect_ms = ms(t);
    write_f64(dir, &format!("{tag}_rect.f64"), &sum);

    let t = Instant::now();
    let index = EnergyIndex::build(s, limit / 2, &ctl).unwrap();
    let index_ms = ms(t);
    write_f64(dir, &format!("{tag}_total.f64"), index.total_spectrum());

    let windows = [ne / 10..ne / 10 + 1, ne / 4..ne / 2, 0..ne];
    let mut window_ms = 0.0f64;
    let mut buf = vec![0.0; nx * ny];
    for (i, w) in windows.iter().enumerate() {
        let t = Instant::now();
        let info = index.window_into(w.clone(), &mut buf).unwrap();
        window_ms = window_ms.max(ms(t));
        if info.exact {
            write_f64(dir, &format!("{tag}_win{i}.f64"), &buf);
        } else {
            write_f64(dir, &format!("{tag}_win{i}.f64"), &index.exact_window(s, w.clone(), limit / 2, &ctl).unwrap());
        }
    }
    // A sparse table, to check the exact path that reads edges from the file.
    let plane = nx * ny * 4;
    let sparse = EnergyIndex::build(s, plane * 40 + nx * ne * 2 + ne * 8, &ctl).unwrap();
    let odd = ne / 7 + 3..ne / 2 + 5;
    let t = Instant::now();
    let exact = sparse.exact_window(s, odd.clone(), limit / 2, &ctl).unwrap();
    let sparse_ms = ms(t);
    write_f64(dir, &format!("{tag}_oddwin.f64"), &exact);
    let t = Instant::now();
    let (_, moved) = sparse.window(odd.clone()).unwrap();
    let sparse_live_ms = ms(t);

    let (cw, ch) = (crop.min(nx), crop.min(ny));
    let region = PcaRegion { rect: Rect { x: (nx - cw) / 2, y: (ny - ch) / 2, w: cw, h: ch }, channels: 0..ne };
    let settings = SpectrumSettings { keep: Setting::Value(KEEP), memory_limit: limit, ..Default::default() };
    let t = Instant::now();
    let d = decompose(s, &region, &settings, &ctl).unwrap();
    let pca_ms = ms(t);
    write_f64(dir, &format!("{tag}_sv.f64"), d.scree());
    write_f64(dir, &format!("{tag}_ev.f64"), &d.pca.explained_variance());
    let kept = d.kept().min(10);
    let mut factors = Vec::new();
    let mut loadings = Vec::new();
    for k in 0..kept {
        factors.extend(d.component(k).unwrap());
        loadings.extend(d.loading(k).unwrap());
    }
    write_f32(dir, &format!("{tag}_factors.f32"), &factors);
    write_f32(dir, &format!("{tag}_loadings.f32"), &loadings);
    if region.rect.pixels() <= MAX_REBUILT {
        let mut rebuilt = vec![0.0f32; region.rect.pixels() * ne];
        d.rebuild_block(0, 5, &mut rebuilt).unwrap();
        write_f32(dir, &format!("{tag}_rebuilt5.f32"), &rebuilt);
    }
    let t = Instant::now();
    let rw = d.rebuild_window(ne / 4..ne / 2, 5).unwrap();
    let rebuild_window_ms = ms(t);
    write_f64(dir, &format!("{tag}_rebuiltwin.f64"), &rw);

    json!({
        "tag": tag, "id": s.id, "title": s.title, "kind": s.kind.name(),
        "nx": nx, "ny": ny, "ne": ne, "px": s.px.name(),
        "offset": s.energy.offset, "dispersion": s.energy.dispersion, "unit": s.energy.unit,
        "dx": s.spatial.dx, "dy": s.spatial.dy, "spatial_unit": s.spatial.unit,
        "spatial_source": format!("{:?}", s.spatial.source), "field_over_size": s.spatial.field_over_size,
        "beam_kv": s.acquisition.beam_kv, "collection_mrad": s.acquisition.collection_mrad,
        "exposure_s": s.acquisition.exposure_s, "dwell_s": s.acquisition.dwell_s,
        "intensity_scale": s.acquisition.intensity_scale, "intensity_offset": s.acquisition.intensity_offset,
        "energy_ranges": s.acquisition.energy_ranges, "detector": s.acquisition.detector,
        "missing_rows": s.missing_rows, "notes": s.notes,
        "points": points, "rect": [rect.x, rect.y, rect.w, rect.h],
        "windows": windows.iter().map(|w| [w.start, w.end]).collect::<Vec<_>>(),
        "odd_window": [odd.start, odd.end], "sparse_step": sparse.step(), "index_step": index.step(), "limit_mb": limit >> 20,
        "sparse_moved_to": [moved.channels.start, moved.channels.end], "sparse_exact": moved.exact,
        "crop": [region.rect.x, region.rect.y, cw, ch], "kept": d.kept(), "pca_exact": d.pca.decomposition.exact,
        "advice": {"count": d.advice.count, "source": format!("{:?}", d.advice.source), "fell_back": d.advice.fell_back,
                   "noise_edge": d.advice.noise_edge_count, "elbow": d.advice.elbow_count, "note": d.advice.note},
        "ms": {"spectrum": spectrum_ms, "rect_sum": rect_ms, "index_build": index_ms, "window_max": window_ms,
               "sparse_exact_window": sparse_ms, "sparse_live_window": sparse_live_ms, "pca": pca_ms, "rebuild_window": rebuild_window_ms},
        "index_mb": index.memory_bytes() as f64 / 1e6,
    })
}

/// One operation on the first cube, alone in this process, so that the process's peak memory
/// is that operation's.
fn one_operation(op: &str, limit_mb: usize, path: &str) {
    let limit = limit_mb << 20;
    let f = open(Path::new(path)).unwrap();
    let s = &f.signals[0];
    let ctl = Control::none();
    let full = Rect::full(s.nx, s.ny);
    let t = Instant::now();
    let what = match op {
        "sum" => format!("total {}", s.sum_spectrum(full, limit, &ctl).unwrap().iter().sum::<f64>()),
        "window" => format!("mean {}", s.window_image(full, s.ne / 4..s.ne / 2, limit, &ctl).unwrap().iter().sum::<f64>() / full.pixels() as f64),
        "index" => {
            let i = EnergyIndex::build(s, limit, &ctl).unwrap();
            format!("step {}, table {:.0} MB", i.step(), i.memory_bytes() as f64 / 1e6)
        }
        "pca" => {
            let settings = SpectrumSettings { keep: Setting::Value(KEEP), memory_limit: limit, ..Default::default() };
            let d = decompose(s, &PcaRegion::full(s), &settings, &ctl).unwrap();
            format!("exact solver {}, kept {}, first singular value {}", d.pca.decomposition.exact, d.kept(), d.scree()[0])
        }
        "cancel" => {
            // Ask a full-cube PCA to stop part way through, and time how long it takes to return.
            let asked = std::sync::Mutex::new(None::<Instant>);
            let begun = Instant::now();
            let stop = || {
                let late = begun.elapsed().as_secs_f64() > 1.0;
                if late {
                    asked.lock().unwrap().get_or_insert_with(Instant::now);
                }
                late
            };
            let quiet = |_: &'static str, _: f64| {};
            let settings = SpectrumSettings { keep: Setting::Value(KEEP), memory_limit: limit, ..Default::default() };
            let r = decompose(s, &PcaRegion::full(s), &settings, &Control::new(&stop, &quiet));
            let lag = asked.lock().unwrap().map(|a| a.elapsed().as_secs_f64() * 1000.0);
            format!("cancelled {}, returned {lag:?} ms after the first stop check that saw the request", matches!(r, Err(SpectrumError::Cancelled)))
        }
        _ => panic!("unknown operation"),
    };
    println!("{op}: {s_nx}x{s_ny}x{s_ne}, {what}, {:.2} s", t.elapsed().as_secs_f64(), s_nx = s.nx, s_ny = s.ny, s_ne = s.ne);
}

/// Memory from mimalloc on Windows, as the viewer (see `fsb_engine::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    fsb_engine::tune_memory();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--memory") {
        // spectrum_check --memory <sum|window|index|pca> <limit in MB> <file.emd>
        return one_operation(&args[1], args[2].parse().unwrap(), &args[3]);
    }
    if args.len() < 3 {
        eprintln!("usage: spectrum_check <output folder> <crop size> <file.emd> [more files]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[0]);
    std::fs::create_dir_all(dir).unwrap();
    let crop: usize = args[1].parse().unwrap();
    let mut out = Vec::new();
    for (i, p) in args[2..].iter().enumerate() {
        let t = Instant::now();
        let f = match open(Path::new(p)) {
            Ok(f) => f,
            Err(e) => {
                println!("{p}\n  refused: {e}");
                out.push(json!({"path": p, "error": e.to_string()}));
                continue;
            }
        };
        let open_ms = ms(t);
        println!("{p}\n  opened in {open_ms:.1} ms: {} cubes, {} images, EDS {:?}", f.signals.len(), f.images.len(), f.eds);
        let images: Vec<_> = f
            .images
            .iter()
            .enumerate()
            .map(|(k, m)| {
                if m.simultaneous {
                    write_f32(dir, &format!("f{i}img{k}.f32"), &f.read_image(k).unwrap());
                }
                json!({"index": k, "id": m.id, "name": m.name, "detector": m.detector, "w": m.width, "h": m.height, "simultaneous": m.simultaneous,
                       "px": m.px.map(|p| p.name()), "pixel_size_m": m.pixel_size_m, "dwell_s": m.dwell_s})
            })
            .collect();
        let mut signals = Vec::new();
        for (j, s) in f.signals.iter().enumerate() {
            let tag = format!("f{i}s{j}");
            let t = Instant::now();
            let r = check(s, &tag, dir, crop);
            println!("  {}: {}x{}x{} checked in {:.0} ms, pixel {:.4} x {:.4} {} ({:?})", s.title, s.nx, s.ny, s.ne, ms(t), s.spatial.dx, s.spatial.dy, s.spatial.unit, s.spatial.source);
            signals.push(r);
        }
        out.push(json!({"path": p, "file_index": i, "open_ms": open_ms, "file_size": f.file_size, "images": images, "signals": signals,
                        "eds": {"spectrum_images": f.eds.spectrum_images, "streams": f.eds.streams, "spectra": f.eds.spectra}}));
    }
    std::fs::write(dir.join("manifest.json"), serde_json::to_string_pretty(&out).unwrap()).unwrap();
}
