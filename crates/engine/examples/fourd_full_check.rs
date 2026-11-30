//! Times the full-size copy of a 4D-STEM file held binned (`Cube::hold_keeping`, `Held::full`):
//! how long holding takes with packing, how small the packed frames are, and each full-size
//! tool. `cargo run --release -p browse_core --example fourd_full_check -- <file> [hold bin]`
//!
//! Times are also given scaled to a 254 x 255 scan (the 17 GB MoS2 scan) when the file is
//! smaller, since a pass costs the same for every frame.

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::Instant;

use browse_core::fourd::{self, Detector, Held, com, reduce, ssb};
use browse_core::layers::Stop;

/// Memory from mimalloc on Windows, as the viewer (see `browse_core::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    browse_core::tune_memory();
    let args: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(args.get(1).expect("a 4D-STEM file"));
    let bin: usize = args.get(2).map_or(4, |a| a.parse().unwrap());
    let cube = Arc::new(fourd::open(&path).unwrap());
    let n = cube.frames();
    let scale = 254.0 * 255.0 / n as f64;
    let show = |what: &str, s: f64| println!("{what}: {:.3} s{}", s, if scale > 1.01 { format!(" ({:.2} s for 254 x 255)", s * scale) } else { String::new() });
    let t = Instant::now();
    let plain = cube.hold(bin, &Stop::never(), &AtomicUsize::new(0)).unwrap();
    show(&format!("held binned {bin} x {bin}, without packing"), t.elapsed().as_secs_f64());
    drop(plain);
    let t = Instant::now();
    let (held, parts) = cube.hold_keeping(bin, &Stop::never(), &AtomicUsize::new(0), None, Some(u64::MAX)).unwrap();
    show(&format!("held binned {bin} x {bin}, packing every frame at full size as well"), t.elapsed().as_secs_f64());
    let parts = parts.unwrap();
    let raw = (n * cube.det[0] * cube.det[1] * cube.px.bytes()) as f64;
    let packed = parts.packed.as_ref().map_or(0, |p| p.bytes) as f64;
    println!("packed: {:.0} MB of {:.0} MB ({:.3}); binned copy {:.0} MB", packed / 1e6, raw / 1e6, packed / raw, held.bytes() as f64 / 1e6);
    let full = Arc::new(Held::full(cube.clone(), parts));
    let (c, r) = fourd::bright_disc(&full.mean, full.det).unwrap();
    println!("bright disc at ({:.1}, {:.1}), radius {r:.1}", c[0], c[1]);
    let disc = Detector::ring(full.det, c[0], c[1], 0.0, r);
    let ring = Detector::ring(full.det, c[0], c[1], 1.5 * r, 4.0 * r);
    let t = Instant::now();
    for i in 0..100 {
        std::hint::black_box(full.pattern(i % full.scan[0], i % full.scan[1]));
    }
    println!("one full-size pattern: {:.2} ms", t.elapsed().as_secs_f64() * 10.0);
    let t = Instant::now();
    let _ = full.images(&[disc.clone(), ring.clone()]);
    show(&format!("bright field ({} pixels) and ring ({} pixels) together", disc.pixels.len(), ring.pixels.len()), t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = full.totals();
    show("each pattern's total", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = full.patterns_sum([0, 0, full.scan[0] / 2, full.scan[1] / 2], None);
    show("sum of a quarter of the scan's patterns", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = com::com(&full, &disc);
    show("centre of mass over the disc", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let shift = fourd::prep::descan(&full, &disc);
    let centred = full.shifted(&shift);
    show("centred (the descan and the new mean pattern)", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = centred.images(&[disc.clone()]);
    show("bright field from the centred patterns", t.elapsed().as_secs_f64());
    for b in [1usize, 2] {
        let t = Instant::now();
        let prep = reduce::prepare(&full, b, None, &Stop::never()).unwrap();
        show(&format!("PCA and NMF's matrix, patterns binned {b} x {b}"), t.elapsed().as_secs_f64());
        if let Some((name, c, p)) = prep.card() {
            println!("  on {name}: {c} of {p} pattern pixels");
        }
        for m in [reduce::Method::Pca, reduce::Method::Nmf] {
            let t = Instant::now();
            let r = reduce::run(&prep, m, 8, &Stop::never()).unwrap();
            show(&format!("{m:?}, 8 components, patterns {} x {}, on {}", r.det[0], r.det[1], r.on), t.elapsed().as_secs_f64());
        }
        let _ = t;
    }
    let t = Instant::now();
    let p = ssb::prepare(&full, [c[0], c[1]], r, None, &Stop::never());
    show(&format!("SSB's first step ({})", if p.is_ok() { "done" } else { "failed" }), t.elapsed().as_secs_f64());
}
