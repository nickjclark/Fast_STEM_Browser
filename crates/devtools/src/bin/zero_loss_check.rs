//! Real-file check of the zero-loss peak and of Shift energy, on a dual-EELS file. Writes what
//! the engine finds so that `verify/engine/zero_loss_check.py` can compare it with HyperSpy.
//!
//!   zero_loss_check <output folder> <file.emd>
//!
//! Writes, for the low-loss spectrum image, `shift.f32`, `width.f32` (eV) and `top.u32` (the
//! highest channel of each spectrum), and for ten pixels spread over the scan the core-loss
//! spectrum before (`core_raw.f32`) and after (`core_shifted.f32`) being moved by the shift found
//! there, with `manifest.json` holding the sizes, the axes and the pixels.

#![recursion_limit = "512"]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use fsb_engine::spectrum::{Control, LossKind, open, zero_loss_full};
use serde_json::json;

fn main() {
    fsb_engine::tune_memory();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: zero_loss_check <output folder> <file.emd>");
        std::process::exit(2);
    }
    let dir = Path::new(&args[0]);
    std::fs::create_dir_all(dir).unwrap();
    let mut f = open(Path::new(&args[1])).unwrap();
    let low = f.signals.iter().find(|s| s.kind == LossKind::LowLoss).expect("a low-loss spectrum image");
    let t = Instant::now();
    let z = zero_loss_full(low, &Control::none()).unwrap();
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    std::fs::write(dir.join("shift.f32"), f32s(&z.shift)).unwrap();
    std::fs::write(dir.join("width.f32"), f32s(&z.width)).unwrap();
    std::fs::write(dir.join("top.u32"), z.top.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    println!("{}: {}x{}x{}, zero-loss peak in {ms:.0} ms", low.title, low.nx, low.ny, low.ne);
    let (lnx, lny) = (low.nx, low.ny);
    let mut manifest = json!({
        "low": {"title": low.title, "nx": low.nx, "ny": low.ny, "ne": low.ne, "offset": low.energy.offset, "dispersion": low.energy.dispersion,
                "intensity_scale": low.acquisition.intensity_scale, "intensity_offset": low.acquisition.intensity_offset, "px": low.px.name()},
        "ms": ms,
    });
    if let Some(i) = f.signals.iter().position(|s| s.kind == LossKind::CoreLoss) {
        let core = f.signals.swap_remove(i);
        if (core.nx, core.ny) == (lnx, lny) {
            let pixels: Vec<(usize, usize)> = (0..10).map(|k| ((lnx - 1) * (k * 7 % 10) / 9, (lny - 1) * k / 9)).collect();
            let core = Arc::new(core);
            let by: Vec<f32> = z.shift.iter().map(|&e| if e.is_finite() { (e as f64 / core.energy.dispersion) as f32 } else { 0.0 }).collect();
            let shifted = core.shifted(by);
            let (mut raw, mut moved) = (Vec::new(), Vec::new());
            for &(x, y) in &pixels {
                raw.extend(core.spectrum(x, y).unwrap().iter().map(|&v| v as f32));
                moved.extend(shifted.spectrum(x, y).unwrap().iter().map(|&v| v as f32));
            }
            std::fs::write(dir.join("core_raw.f32"), f32s(&raw)).unwrap();
            std::fs::write(dir.join("core_shifted.f32"), f32s(&moved)).unwrap();
            manifest["core"] = json!({"title": core.title, "ne": core.ne, "offset": core.energy.offset, "dispersion": core.energy.dispersion, "pixels": pixels});
            println!("{}: ten spectra shifted by the zero-loss shift", core.title);
        } else {
            println!("the core-loss scan is {}x{}: not the low-loss scan's size", core.nx, core.ny);
        }
    }
    std::fs::write(dir.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
}

/// Memory from mimalloc on Windows, as the viewer (see `fsb_engine::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;
