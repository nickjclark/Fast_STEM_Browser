//! Reads a 4D-STEM file and prints what the viewer will need: its shape, one pattern, and the
//! time for one pass over every frame with a bright-field disc and an annular dark-field ring
//! round the centre of the mean pattern. For checking against HyperSpy or h5py by hand.
//!
//! cargo run --release -p browse_core --example fourd_check -- <file> [row col]
//!
//! HOLD_BINS (default 1,2) chooses the binnings held in memory: a full 515 x 515 scan of 64770
//! patterns takes 17 GB, 2 x 2 8.6 GB, 4 x 4 2.1 GB. FOURD_HANDLES=1 reads through file handles,
//! as from a network share or a removable drive, even from a local disk.

use std::time::Instant;

use browse_core::fourd::{self, Detector};
use browse_core::layers::Stop;

/// Memory from mimalloc on Windows, as the viewer (see `browse_core::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    browse_core::tune_memory();
    let args: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(args.get(1).expect("a 4D-STEM file"));
    let (y, x): (usize, usize) = (args.get(2).map_or(100, |a| a.parse().unwrap()), args.get(3).map_or(120, |a| a.parse().unwrap()));
    if std::env::var("FOURD_HANDLES").is_ok_and(|v| v == "1") {
        fourd::set_handles_only(true);
    }
    let t = Instant::now();
    let c = fourd::open(&path).unwrap();
    println!("open {:.2} s: scan {:?}, patterns {:?}, {}, scan step {:?}, pattern step {:?}", t.elapsed().as_secs_f64(), c.scan, c.det, c.px.name(), c.scan_step, c.det_step);
    println!("frames read through file handles");
    let p = c.pattern(y, x).unwrap();
    let sum: f64 = p.iter().map(|v| *v as f64).sum();
    let (imax, max) = p.iter().enumerate().fold((0, f32::MIN), |a, (i, v)| if *v > a.1 { (i, *v) } else { a });
    println!("pattern ({y}, {x}): sum {sum}, max {max} at ({}, {}), first row sum {}", imax / c.det[1], imax % c.det[1], p[..c.det[1]].iter().map(|v| *v as f64).sum::<f64>());
    // One core reading 2000 frames, to see where the time goes (fewer in a small file).
    let (one, all) = (c.frames().min(2000), c.frames().min(20000));
    let t = Instant::now();
    for i in 0..one {
        std::hint::black_box(c.frame(i).unwrap());
    }
    println!("one core: {:.3} ms a frame", t.elapsed().as_secs_f64() * 1000.0 / one.max(1) as f64);
    let t = Instant::now();
    use rayon::prelude::*;
    (0..all).into_par_iter().for_each(|i| {
        std::hint::black_box(c.frame(i).unwrap());
    });
    println!("all cores, frames alone: {:.0} frames/s", all as f64 / t.elapsed().as_secs_f64());
    // The disc's centre and size from the mean pattern: its centre of mass and the radius that
    // holds half its counts.
    let t = Instant::now();
    let first = c.pass(&[], &Stop::never()).unwrap();
    println!("pass for the mean pattern: {:.2} s", t.elapsed().as_secs_f64());
    // A pass maps the file where that helps (Windows, an internal disk); the viewer's hold reads
    // through handles, as it is the file's first read there.
    println!("passes and holds below read through {}", if c.mapped() { "a memory map" } else { "file handles" });
    let m = &first.mean;
    let tot: f64 = m.iter().map(|v| *v as f64).sum();
    let (mut cy, mut cx) = (0.0, 0.0);
    for (i, v) in m.iter().enumerate() {
        cy += (i / c.det[1]) as f64 * *v as f64;
        cx += (i % c.det[1]) as f64 * *v as f64;
    }
    let (cy, cx) = (cy / tot + 0.5, cx / tot + 0.5);
    println!("mean pattern: total {tot:.1}, centre of mass ({cy:.2}, {cx:.2})");
    let bf = Detector::ring(c.det, cx, cy, 0.0, 20.0);
    let adf = Detector::ring(c.det, cx, cy, 60.0, 200.0);
    let t = Instant::now();
    let pass = c.pass(&[bf, adf], &Stop::never()).unwrap();
    let secs = t.elapsed().as_secs_f64();
    let at = |img: &Vec<f32>| img[y * c.scan[1] + x];
    println!("pass with BF and ADF: {secs:.2} s ({:.0} frames/s); at ({y}, {x}): BF {} ADF {}", c.frames() as f64 / secs, at(&pass.images[0]), at(&pass.images[1]));
    let mean = |v: &Vec<f32>| v.iter().map(|a| *a as f64).sum::<f64>() / v.len() as f64;
    println!("image means: BF {:.2} ADF {:.2}", mean(&pass.images[0]), mean(&pass.images[1]));
    // Held in memory: the same images, quickly.
    let bins: Vec<usize> = std::env::var("HOLD_BINS").map(|v| v.split(',').map(|x| x.trim().parse().unwrap()).collect()).unwrap_or(vec![1, 2]);
    for bin in bins {
        let t = Instant::now();
        let held = c.hold(bin, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
        println!("held {bin}x{bin}: {:.1} GB in {:.2} s", c.held_size(bin) as f64 / 1e9, t.elapsed().as_secs_f64());
        // The window asks for each position's total straight after.
        let t = Instant::now();
        let tot = held.totals();
        println!("  each position's total: {:.0} ms (mean {:.1})", t.elapsed().as_secs_f64() * 1e3, mean(&tot));
        let b = bin as f64;
        let dets = [Detector::ring(held.det, cx / b, cy / b, 0.0, 20.0 / b), Detector::ring(held.det, cx / b, cy / b, 60.0 / b, 200.0 / b)];
        let t = Instant::now();
        let imgs = held.images(&dets);
        println!("  BF and ADF from memory: {:.3} s; at ({y}, {x}): BF {} ADF {}; means {:.2} {:.2}", t.elapsed().as_secs_f64(), at(&imgs[0]), at(&imgs[1]), mean(&imgs[0]), mean(&imgs[1]));
        // A drag: the ADF ring moved one pixel, then widened by one.
        let mut img = imgs[1].clone();
        let mut from = dets[1].clone();
        let t = Instant::now();
        for k in 1..=10 {
            let to = Detector::ring(held.det, cx / b + k as f64 * 0.5, cy / b, 60.0 / b, 200.0 / b + k as f64 * 0.3);
            held.add_pixels(&mut img, &browse_core::fourd::change(&from, &to));
            from = to;
        }
        println!("  ten small moves of the ADF ring: {:.1} ms each", t.elapsed().as_secs_f64() * 100.0);
        let t = Instant::now();
        let pat = held.pattern(y, x);
        println!("  one pattern: {:.1} ms (sum {})", t.elapsed().as_secs_f64() * 1000.0, pat.iter().map(|v| *v as f64).sum::<f64>());
    }
}
