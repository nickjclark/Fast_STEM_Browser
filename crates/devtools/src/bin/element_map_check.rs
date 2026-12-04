//! Real-file check of the Element map box on an EDS spectrum image. Writes each element's map and
//! the line and channels it used so that `verify/engine/element_map_check.py` can compare them with
//! HyperSpy's integration of the same window.
//!
//!   element_map_check <output folder> <file.emd> <element> [more elements]
//!
//! Writes `<element>.f32` (the map, row after row) for each element, with `manifest.json` holding
//! the sizes, the axis, and for each element its line, its window in keV and its channels.

#![recursion_limit = "512"]

use std::path::Path;
use std::time::Instant;

use fsb_engine::filters::Value;
use fsb_engine::spectrum::boxes::ElementMap;
use fsb_engine::spectrum::xray_lines::ELEMENTS;
use fsb_engine::spectrum::{Control, Rect, open};
use serde_json::json;

const LIMIT: usize = 8 << 30;

fn main() {
    fsb_engine::tune_memory();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: element_map_check <output folder> <file.emd> <element> [more elements]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[0]);
    std::fs::create_dir_all(dir).unwrap();
    let file = open(Path::new(&args[1])).unwrap();
    let sig = file.read_eds(LIMIT, &Control::none()).expect("an EDS spectrum image");
    println!("{}: {}x{}x{}, {} {}/channel from {}", sig.title, sig.nx, sig.ny, sig.ne, sig.energy.unit, sig.energy.dispersion, sig.energy.offset);
    let mut maps = Vec::new();
    for symbol in &args[2..] {
        let at = ELEMENTS.iter().position(|e| e.symbol == symbol).unwrap_or_else(|| panic!("no element {symbol}"));
        let v = vec![Value::Choice(at + 1), Value::Choice(0), Value::Num(f64::NAN)];
        let plan = ElementMap::plan(&v, &sig.energy).unwrap_or_else(|e| panic!("{symbol}: {e}"));
        let t = Instant::now();
        let map = sig.window_image(Rect::full(sig.nx, sig.ny), plan.channels.clone(), LIMIT, &Control::none()).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let bytes: Vec<u8> = map.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{symbol}.f32")), bytes).unwrap();
        println!("{symbol} {}: {:.4} keV, channels {}..{}, total {:.0}, {ms:.0} ms", plan.line, plan.energy, plan.channels.start, plan.channels.end, map.iter().sum::<f64>());
        maps.push(json!({"element": symbol, "line": plan.line, "energy": plan.energy, "window": [plan.window.0, plan.window.1], "channels": [plan.channels.start, plan.channels.end]}));
    }
    let manifest = json!({"nx": sig.nx, "ny": sig.ny, "ne": sig.ne, "offset": sig.energy.offset, "dispersion": sig.energy.dispersion, "unit": sig.energy.unit, "maps": maps});
    std::fs::write(dir.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
}

/// Memory from mimalloc on Windows, as the viewer (see `fsb_engine::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;
