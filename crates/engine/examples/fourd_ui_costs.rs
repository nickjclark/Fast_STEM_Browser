//! Times the work the 4D view does on the window's own thread, on its own and while PCA and
//! NMF's matrix is made in the background, then after components arrive. No window.
//!
//! cargo run --release -p browse_core --example fourd_ui_costs -- <file>

use std::sync::Arc;
use std::time::Instant;

use browse_core::fourd::{self, Detector, com, prep, reduce};
use browse_core::layers::Stop;

fn ms(t: Instant) -> String {
    format!("{:.1} ms", t.elapsed().as_secs_f64() * 1e3)
}

fn ui_work(held: &fourd::Held, what: &str) {
    let (c, r) = fourd::bright_disc(&held.mean, held.det).unwrap();
    let disc = Detector::ring(held.det, c[0], c[1], 0.0, r);
    let ring = Detector::ring(held.det, c[0], c[1], r * 1.5, r * 4.0);
    let t = Instant::now();
    let _ = fourd::bright_disc(&held.mean, held.det);
    let a = ms(t);
    let t = Instant::now();
    let _ = held.images(std::slice::from_ref(&disc));
    let b = ms(t);
    let t = Instant::now();
    let _ = held.images(std::slice::from_ref(&ring));
    let c2 = ms(t);
    let t = Instant::now();
    for k in 0..20 {
        std::hint::black_box(held.pattern(k * 7 % held.scan[0], k * 13 % held.scan[1]));
    }
    let d = format!("{:.2} ms", t.elapsed().as_secs_f64() * 1e3 / 20.0);
    let t = Instant::now();
    let _ = com::com(held, &disc);
    let e = ms(t);
    let t = Instant::now();
    let _ = com::dpc(held, &disc, c);
    let f = ms(t);
    let t = Instant::now();
    let _ = prep::hot_pixels(&held.mean, held.det, 5.0);
    let g = ms(t);
    println!("{what}: disc {} px {b}, ring {} px {c2}, a pattern {d}, CoM {e}, DPC {f}, bright disc {a}, hot pixels {g}", disc.pixels.len(), ring.pixels.len());
    // As the viewer now makes them, on the view's own threads.
    fourd::for_the_view(|| {
        let t = Instant::now();
        let totals = held.totals();
        let tt = ms(t);
        let t = Instant::now();
        let _ = held.image_of(&ring, None, Some(&totals));
        let r = ms(t);
        let t = Instant::now();
        let _ = held.image_of(&disc, None, Some(&totals));
        let dd = ms(t);
        let moved = Detector::ring(held.det, c[0] + 0.7, c[1], r_of(&held) * 1.5, r_of(&held) * 4.0 + 0.4);
        let ring_img = held.image_of(&ring, None, Some(&totals));
        let t = Instant::now();
        let _ = held.image_of(&moved, Some((&ring, &ring_img)), Some(&totals));
        let m = ms(t);
        let t = Instant::now();
        let _ = com::com(held, &disc);
        let cm = ms(t);
        println!("{what}, view threads: totals {tt}, ring {r}, disc {dd}, ring moved {m}, CoM {cm}");
        // Picks, as a click or drag makes them: a rectangle of scan positions' patterns summed,
        // and a pattern pixel's or rectangle's scan image.
        let [sh, sw] = held.scan;
        let small = [sh / 2 - 10, sw / 2 - 10, sh / 2 + 10, sw / 2 + 10];
        let t = Instant::now();
        let s1 = held.patterns_sum(small, None);
        let a = ms(t);
        let t = Instant::now();
        let _ = held.patterns_sum([0, 0, sh, sw / 2], None);
        let b = ms(t);
        let t = Instant::now();
        let _ = held.patterns_sum([5, 5, sh - 5, sw - 5], None);
        let c = ms(t);
        let t = Instant::now();
        let _ = held.patterns_sum([small[0], small[1], small[2] + 1, small[3] + 1], Some((small, &s1)));
        let d = ms(t);
        println!("{what}, scan rectangle's patterns: 20 x 20 {a}, half the scan {b}, all but the edges {c}, a drag step {d}");
        let [dh, dw] = held.det;
        let cell = |x: usize, y: usize| (y * dw + x) as u32;
        let one = Detector { pixels: vec![(cell(dw / 2, dh / 2), 1.0)] };
        let rect = |n: usize| Detector { pixels: (0..n).flat_map(|y| (0..n).map(move |x| (cell(dw / 2 + x, dh / 2 + y), 1.0))).collect() };
        let t = Instant::now();
        let _ = held.image_of(&one, None, Some(&totals));
        let e = ms(t);
        let (r20, r21) = (rect(20), rect(21));
        let img = held.image_of(&r20, None, Some(&totals));
        let t = Instant::now();
        let _ = held.image_of(&r21, Some((&r20, &img)), Some(&totals));
        let g = ms(t);
        println!("{what}, pattern pick's image: one pixel {e}, a 20 x 20 rectangle's drag step {g}");
    });
}

fn r_of(held: &fourd::Held) -> f64 {
    fourd::bright_disc(&held.mean, held.det).unwrap().1
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(args.get(1).expect("a 4D-STEM file"));
    let c = fourd::open(&path).unwrap();
    let room = browse_core::memory_free(0).map_or(u64::MAX, |r| r / 2);
    let bin = c.bin_for(room).unwrap();
    let t = Instant::now();
    let held = Arc::new(c.hold(bin, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap());
    println!("held {:?} x {:?} binned {bin} in {:.1} s", held.scan, held.det, t.elapsed().as_secs_f64());
    let mask = c.mask_binned(held.bin, None);
    let t = Instant::now();
    let _ = reduce::card();
    println!("graphics card started in {}", ms(t));
    ui_work(&held, "alone");
    // The matrix made in the background, as the viewer does once the data is read.
    let (h2, m2) = (held.clone(), mask.clone());
    let bg = std::thread::spawn(move || fourd::in_background(move || {
        let t = Instant::now();
        let p = reduce::prepare(&h2, h2.bin, m2.as_deref(), &Stop::never()).unwrap();
        (p, t.elapsed().as_secs_f64())
    }));
    std::thread::sleep(std::time::Duration::from_millis(300));
    ui_work(&held, "while the matrix is made");
    let (prep, secs) = bg.join().unwrap();
    println!("matrix made in {secs:.2} s");
    for method in [reduce::Method::Pca, reduce::Method::Nmf] {
        let t = Instant::now();
        let r = reduce::run(&prep, method, 8, &Stop::never()).unwrap();
        println!("{method:?}: {:.2} s on {}, patterns {:?}", t.elapsed().as_secs_f64(), r.on, r.det);
        let t = Instant::now();
        let rb = r.rebuilt(8);
        println!("  rebuilt from 8: {}", ms(t));
        ui_work(&rb, "  on the rebuilt data");
    }
}
