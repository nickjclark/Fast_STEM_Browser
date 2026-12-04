//! Timings of every filter through the real engine, on real images of about 1k, 2k and 4k:
//!   cargo run --release -p fsb_devtools --bin layers_bench -- out.json <folder> [<folder> ...]
//!   [--threads N] [--size 2048] [--filters fourier_noise,local_wiener]
//!
//! Folders are searched (with subfolders) for square images. Online-only files are never opened.

// The list of layers on one image, asked of the engine: shared with the engine's tests.
#[path = "../../../engine/tests/list_engine/mod.rs"]
mod list_engine;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use list_engine::{DEFAULT_BUDGET, Engine, Published, Source, ViewHint};
use fsb_engine::filters::{ImageInfo, Kind, Layer, Plane, Registry, Value};
use serde_json::json;

fn wait(e: &Engine, want_full: bool) -> Published {
    let t = Instant::now();
    loop {
        if let Some(p) = e.poll() {
            if p.full || !want_full {
                return p;
            }
        }
        assert!(t.elapsed() < Duration::from_secs(120), "timed out");
        std::thread::sleep(Duration::from_micros(100));
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The first number setting on show, to move as a slider would.
fn slider(l: &Layer, info: &ImageInfo) -> Option<(usize, f64, f64, bool, bool)> {
    l.filter.params(info).iter().enumerate().find_map(|(i, d)| {
        let on = d.show_if.is_none_or(|(c, a)| a.contains(&l.params[c].choice()));
        match d.kind {
            Kind::Num { min, max, log, int, .. } if on => Some((i, min, max, log, int)),
            _ => None,
        }
    })
}

/// Move the slider; false if that doesn't change the value (whole-number settings).
fn set(l: &mut Layer, s: (usize, f64, f64, bool, bool), t: f64) -> bool {
    let (i, min, max, log, int) = s;
    let v = if log { (min.ln() + t * (max.ln() - min.ln())).exp() } else { min + t * (max - min) };
    let v = Value::Num(if int { v.round() } else { v });
    let changed = l.params[i] != v;
    l.params[i] = v;
    changed
}

/// Memory from mimalloc on Windows, as the viewer (see `fsb_engine::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    fsb_engine::tune_memory();
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let mut threads = None;
    if let Some(i) = a.iter().position(|x| x == "--threads") {
        threads = a.get(i + 1).and_then(|v| v.parse::<usize>().ok());
        a.drain(i..=i + 1);
    }
    let mut only = None;
    if let Some(i) = a.iter().position(|x| x == "--size") {
        only = a.get(i + 1).and_then(|v| v.parse::<usize>().ok());
        a.drain(i..=i + 1);
    }
    // --filters fourier_noise,local_wiener: only these filters.
    let mut ids: Option<Vec<String>> = None;
    if let Some(i) = a.iter().position(|x| x == "--filters") {
        ids = a.get(i + 1).map(|v| v.split(',').map(|n| Registry::id_now(n).to_string()).collect());
        a.drain(i..=i + 1);
    }
    let out = PathBuf::from(&a[0]);
    // Find one local image of each size, and one with several channels if there is one.
    let mut found: Vec<(usize, PathBuf)> = vec![];
    let mut multi: Vec<(usize, PathBuf)> = vec![];
    'search: for d in &a[1..] {
        let l = fsb_engine::listing::list(std::path::Path::new(d), true);
        for e in l.files.iter().filter(|e| !e.online).take(400) {
            let Ok(im) = fsb_engine::reader::open(&e.path, 0) else { continue };
            if im.w != im.h || im.frames != 1 || ![1024, 2048, 4096].contains(&im.w) {
                continue;
            }
            if !found.iter().any(|f| f.0 == im.w) {
                found.push((im.w, e.path.clone()));
            }
            if im.channels.len() > 1 && !multi.iter().any(|f| f.0 == im.w) {
                let same = (0..im.channels.len()).all(|c| fsb_engine::reader::open(&e.path, c).is_ok_and(|o| (o.w, o.h, o.frames) == (im.w, im.h, 1)));
                if same {
                    multi.push((im.w, e.path.clone()));
                }
            }
            if found.len() == 3 && multi.len() == 3 {
                break 'search;
            }
        }
    }
    found.sort();
    found.retain(|f| only.is_none_or(|s| f.0 == s));
    let reg = Registry::builtin();
    let mut res = serde_json::Map::new();
    let load = |p: &PathBuf, key: u64| -> Arc<Source> {
        let im = fsb_engine::reader::open(p, 0).unwrap();
        let d = im.frame().unwrap();
        let info = ImageInfo { w: im.w, h: im.h, scale: im.scale, unit: im.unit.clone(), channels: im.channels.clone(), channel: 0, timing: im.timing.clone() };
        Arc::new(Source { id: (key, 0, 0), version: 0, info, plane: Plane::new(im.w, im.h, d), path: p.clone() })
    };
    for (size, path) in &found {
        println!("{size}: {}", path.display());
        let src = load(path, *size as u64);
        let mix = multi.iter().find(|m| m.0 == *size).map(|m| load(&m.1, *size as u64 + 1));
        let mut table = serde_json::Map::new();
        for f in reg.filters.iter().filter(|f| ids.as_ref().is_none_or(|v| v.iter().any(|i| i == f.id()))) {
            let s = if f.id() == "channel_mix" {
                match &mix {
                    Some(m) => m.clone(),
                    None => continue,
                }
            } else {
                src.clone()
            };
            let mut layer = Layer::new(f.clone(), &s.info);
            if f.id() == "channel_mix" {
                // Half of this channel and half of the next.
                if let Value::Weights(w) = &mut layer.params[0] {
                    w[0] = 0.5;
                    w[1] = 0.5;
                }
            }
            let sl = slider(&layer, &s.info);
            let e = Engine::with_threads(DEFAULT_BUDGET, threads, Box::new(|| {}));
            // First result of this filter: nothing is stored yet except what the engine makes.
            let t0 = Instant::now();
            e.submit(s.clone(), std::slice::from_ref(&layer), None, true);
            wait(&e, true);
            let first_full = t0.elapsed().as_secs_f64() * 1e3;
            let (mut fit, mut region, mut full) = (vec![], vec![], vec![]);
            let local = layer.filter.reach(&layer.params, &s.info).is_some();
            for (k, t) in (if threads.is_some() { vec![0.47, 0.52, 0.57] } else { vec![0.42, 0.47, 0.52, 0.57, 0.62] }).into_iter().enumerate() {
                let Some(sp) = sl else { break };
                // Zoomed out: a reduced preview, then full resolution after release.
                if !set(&mut layer, sp, t) {
                    continue;
                }
                let t1 = Instant::now();
                e.submit(s.clone(), std::slice::from_ref(&layer), None, false);
                let p = wait(&e, false);
                if !p.full {
                    fit.push(t1.elapsed().as_secs_f64() * 1e3);
                }
                // With no preview (small images) the first result is the full one.
                e.submit(s.clone(), std::slice::from_ref(&layer), None, true);
                if !p.full {
                    wait(&e, true);
                }
                full.push(t1.elapsed().as_secs_f64() * 1e3);
                // Zoomed in on a 1200 x 800 region.
                if local && *size > 1024 {
                    if !set(&mut layer, sp, t + 0.013 + k as f64 * 0.001) {
                        continue;
                    }
                    let v = ViewHint { x0: 200.0, y0: 150.0, x1: 1400.0, y1: 950.0 };
                    let t3 = Instant::now();
                    e.submit(s.clone(), std::slice::from_ref(&layer), Some(v), false);
                    let p = wait(&e, false);
                    if !p.full {
                        region.push(t3.elapsed().as_secs_f64() * 1e3);
                    }
                    e.submit(s.clone(), std::slice::from_ref(&layer), Some(v), true);
                    if !p.full {
                        wait(&e, true);
                    }
                }
            }
            let m = |v: &mut Vec<f64>| if v.is_empty() { serde_json::Value::Null } else { json!((median(v) * 100.0).round() / 100.0) };
            table.insert(f.id().into(), json!({"preview_fit_ms": m(&mut fit), "preview_region_ms": m(&mut region), "full_after_release_ms": m(&mut full), "first_full_ms": (first_full * 100.0).round() / 100.0}));
            println!("  {:<12} preview {:>8} region {:>8} full {:>8}  first {:>8.1}", f.id(), m(&mut fit).to_string(), m(&mut region).to_string(), m(&mut full).to_string(), first_full);
        }
        // Other methods, and the heaviest settings the sliders allow.
        let px = src.info.px_len();
        let side = *size as f64;
        let variants: Vec<(&str, &str, Vec<(usize, Value)>)> = vec![
            ("flatten", "flatten: polynomial, order 5", vec![(0, Value::Choice(1)), (1, Value::Num(5.0))]),
            ("flatten", "flatten: large Gaussian, default", vec![(0, Value::Choice(2))]),
            ("flatten", "flatten: rolling ball, default", vec![(0, Value::Choice(3))]),
            ("flatten", "flatten: rolling ball, largest radius", vec![(0, Value::Choice(3)), (3, Value::Num(side / 2.0 * px))]),
            ("fft", "FFT filter: sharpness 6", vec![(1, Value::Num(6.0))]),
            ("median", "median: radius 5, circle", vec![(0, Value::Num(5.0)), (1, Value::Choice(1))]),
            ("entropy", "entropy: window 9, Gaussian", vec![(1, Value::Choice(2))]),
            ("nlm", "NLM: Gaussian patch, circular search", vec![(3, Value::Choice(1)), (4, Value::Choice(1))]),
            ("gaussian", "Gaussian: sigma 128", vec![(0, Value::Num(128.0))]),
            ("median", "median: radius 25 (51 x 51)", vec![(0, Value::Num(25.0))]),
            ("entropy", "entropy: window 51", vec![(0, Value::Num(51.0))]),
            ("clahe", "CLAHE: smallest tiles", vec![(0, Value::Num(8.0))]),
            ("nlm", "NLM: patch 11, search 31", vec![(1, Value::Num(11.0)), (2, Value::Num(31.0))]),
        ];
        let mut heavy = serde_json::Map::new();
        for (id, label, sets) in variants {
            let mut l = Layer::new(reg.get(id).unwrap(), &src.info);
            for (i, v) in sets {
                l.params[i] = v;
            }
            let e = Engine::with_threads(DEFAULT_BUDGET, threads, Box::new(|| {}));
            let t = Instant::now();
            e.submit(src.clone(), std::slice::from_ref(&l), None, false);
            let p = wait(&e, false);
            let first = t.elapsed().as_secs_f64() * 1e3;
            e.submit(src.clone(), std::slice::from_ref(&l), None, true);
            if !p.full {
                wait(&e, true);
            }
            let full = t.elapsed().as_secs_f64() * 1e3;
            println!("  {label:<40} preview {:>8.1}  full {full:>9.1}", if p.full { f64::NAN } else { first });
            heavy.insert(label.into(), json!({"preview_ms": if p.full { serde_json::Value::Null } else { json!(first) }, "full_ms": full}));
        }
        table.insert("other_settings".into(), serde_json::Value::Object(heavy));
        // A stack of five layers.
        let names = ["flatten", "despike", "gaussian", "median", "fft"];
        let layers: Vec<Layer> = names.iter().map(|n| Layer::new(reg.get(n).unwrap(), &src.info)).collect();
        let e = Engine::with_threads(DEFAULT_BUDGET, threads, Box::new(|| {}));
        let t = Instant::now();
        e.submit(src.clone(), &layers, None, true);
        wait(&e, true);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let mb = e.cache_bytes() as f64 / (1u64 << 20) as f64;
        let image_mb = (size * size * 4) as f64 / (1u64 << 20) as f64;
        println!("  stack of 5: {ms:.0} ms, {mb:.0} MB held in {} results (one full image is {image_mb:.0} MB)", e.cache_entries());
        res.insert(format!("{size}"), json!({"file": path.file_name().unwrap().to_string_lossy(), "filters": table, "stack_of_5": {"layers": names, "full_ms": ms, "held_mb": mb, "results": e.cache_entries(), "image_mb": image_mb}}));
    }
    std::fs::write(out, serde_json::to_string_pretty(&serde_json::Value::Object(res)).unwrap()).unwrap();
}
