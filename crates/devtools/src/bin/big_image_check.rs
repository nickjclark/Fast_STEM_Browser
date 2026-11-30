//! How long a large image takes to open, to read whole and to make its thumbnails (rough and
//! final, 256 px as in the viewer), each file a few times. For timing the reading of very large
//! images; with `--uncached` the file cache is bypassed (Windows).
//!
//! cargo run --release -p fsb_devtools --bin big_image_check -- [--uncached] [--runs 3] <files>

use std::time::Instant;

use fsb_engine::{reader, thumb};

/// Memory from mimalloc on Windows, as the viewer (see `fsb_engine::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    fsb_engine::tune_memory();
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    if let Some(i) = a.iter().position(|x| x == "--uncached") {
        reader::set_uncached(true);
        a.remove(i);
    }
    let mut runs = 3;
    if let Some(i) = a.iter().position(|x| x == "--runs") {
        runs = a.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(3);
        a.drain(i..=i + 1);
    }
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    for run in 0..runs {
        for f in &a {
            let p = std::path::Path::new(f);
            let t = Instant::now();
            let im = reader::open(p, 0).unwrap();
            let open = ms(t);
            let t = Instant::now();
            let px = im.frames_up_to(1).unwrap();
            let read = ms(t);
            let t = Instant::now();
            let rough = thumb::rough(&im, 256).unwrap();
            let rough_ms = ms(t);
            let t = Instant::now();
            let full = thumb::full(&im, 256).unwrap();
            let full_ms = ms(t);
            let sum: u64 = full.grey.iter().map(|v| *v as u64).sum::<u64>() + rough.grey.iter().map(|v| *v as u64).sum::<u64>();
            println!("run {run} {}: {} x {}, open {open:.1} ms, read whole {read:.1} ms, rough thumbnail {rough_ms:.1} ms, final thumbnail {full_ms:.1} ms ({} px, check {sum})", p.file_name().unwrap().to_string_lossy(), im.w, im.h, px.len());
        }
    }
}
