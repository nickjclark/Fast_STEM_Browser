//! Real-file check of the Background box's power-law fit, on a dual-EELS file. Writes what the
//! engine finds so that `background_check.py` (in the testing kit) can compare it with HyperSpy.
//!
//!   background_check <output folder> <file.emd> <from eV> <to eV>
//!
//! Writes, for the core-loss spectrum image, `sum.f32` (its summed spectrum, to find an edge in),
//! `after.f32` (the whole image with the background taken off, scan row after scan row, then
//! energy) and `manifest.json` with the sizes, the axis, the window and the times.

#![recursion_limit = "512"]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use fsb_engine::spectrum::{Control, LossKind, Rect, fit_power_law, open, power_law_channels};
use serde_json::json;

fn main() {
    fsb_engine::tune_memory();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 4 {
        eprintln!("usage: background_check <output folder> <file.emd> <from eV> <to eV>");
        std::process::exit(2);
    }
    let dir = Path::new(&args[0]);
    std::fs::create_dir_all(dir).unwrap();
    let (from, to): (f64, f64) = (args[2].parse().unwrap(), args[3].parse().unwrap());
    let f = open(Path::new(&args[1])).unwrap();
    let core = Arc::new(f.signals.into_iter().find(|s| s.kind == LossKind::CoreLoss).expect("a core-loss spectrum image"));
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let sum = core.sum_spectrum(Rect::full(core.nx, core.ny), usize::MAX / 4, &Control::none()).unwrap();
    std::fs::write(dir.join("sum.f32"), f32s(&sum.iter().map(|&v| v as f32).collect::<Vec<_>>())).unwrap();
    let window = power_law_channels(&core.energy, from, to).expect("a window on the axis");
    let t = Instant::now();
    let fit = fit_power_law(&core, window.clone(), &Control::none()).unwrap();
    let fit_ms = t.elapsed().as_secs_f64() * 1000.0;
    let first = fit.channels.start;
    let after = Arc::new(core.background_removed(fit.a, fit.r, first));
    let t = Instant::now();
    let mut out = Vec::with_capacity(core.nx * core.ny * core.ne);
    for y in 0..core.ny {
        for x in 0..core.nx {
            out.extend(after.spectrum(x, y).unwrap().iter().map(|&v| v as f32));
        }
    }
    let read_ms = t.elapsed().as_secs_f64() * 1000.0;
    std::fs::write(dir.join("after.f32"), f32s(&out)).unwrap();
    println!("{}: {}x{}x{}, window channels {}..{}, fit {fit_ms:.0} ms, whole result read {read_ms:.0} ms", core.title, core.nx, core.ny, core.ne, window.start, window.end);
    let manifest = json!({"title": core.title, "nx": core.nx, "ny": core.ny, "ne": core.ne, "offset": core.energy.offset, "dispersion": core.energy.dispersion,
                          "from": from, "to": to, "window": [window.start, window.end], "fit_ms": fit_ms, "read_ms": read_ms});
    std::fs::write(dir.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
}

/// Memory from mimalloc on Windows, as the viewer (see `fsb_engine::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;
