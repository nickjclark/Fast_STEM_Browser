//! Times PCA and NMF on a 4D-STEM file held at full size: cargo run --release -p browse_core
//! --example fourd_reduce_check -- <file> [components]

use std::time::Instant;

use browse_core::fourd::{self, reduce};
use browse_core::layers::Stop;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|a| a.as_str()) == Some("--matmul") {
        return matmul_speed();
    }
    let path = std::path::PathBuf::from(args.get(1).expect("a 4D-STEM file"));
    let k: usize = args.get(2).map_or(8, |a| a.parse().unwrap());
    let c = fourd::open(&path).unwrap();
    let t = Instant::now();
    let held = std::sync::Arc::new(c.hold(1, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap());
    println!("held {:?} x {:?} in {:.1} s", held.scan, held.det, t.elapsed().as_secs_f64());
    let mask = c.mask_binned(1, None);
    // Centre of mass over a bright-field disc, the turn with least curl, and its integral.
    {
        use browse_core::fourd::{Detector, com};
        let d = Detector::ring(held.det, 298.0, 273.0, 0.0, 40.0);
        let t = Instant::now();
        let cm = com::com(&held, &d);
        let t1 = t.elapsed().as_secs_f64();
        let (deg, flip) = com::best_turn(&cm.x, &cm.y, held.scan);
        let t2 = t.elapsed().as_secs_f64();
        let (x, y) = com::turned(&cm.x, &cm.y, deg, flip);
        let _ = com::integrate(&x, &y, held.scan);
        println!("CoM over {} pixels: {:.1} ms; turn {deg:.1} deg (mirror {flip}): {:.0} ms more; integrated: {:.1} ms more", d.pixels.len(), t1 * 1e3, (t2 - t1) * 1e3, (t.elapsed().as_secs_f64() - t2) * 1e3);
    }
    for bin in std::env::var("BINS").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect::<Vec<usize>>()).unwrap_or(vec![4, 2, 1]) {
    let prep = reduce::prepare(&held, bin, mask.as_deref(), &Stop::never()).unwrap();
    println!("binned {bin}: matrix made in {:.2} s", prep.secs);
    for method in [reduce::Method::Pca, reduce::Method::Nmf] {
        let r = reduce::run(&prep, method, k, &Stop::never()).unwrap();
        let w: Vec<String> = r.weight.iter().map(|v| format!("{:.4}", v)).collect();
        println!("{method:?} {k} components on {:?} patterns (binned {}): {:.2} s; weights {}; misfit {:?}, {} passes, on {}", r.det, r.bin, r.secs, w.join(" "), r.misfit, r.passes, r.on);
    }
    }
}

fn matmul_speed() {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, Mat, Par};
    let (n, p, l) = (64770usize, 16384usize, 18usize);
    let a = Mat::<f32>::from_fn(n, p, |i, j| ((i * 7 + j * 13) % 61) as f32);
    let x = Mat::<f32>::from_fn(p, l, |i, j| ((i + j) % 5) as f32);
    let y = Mat::<f32>::from_fn(n, l, |i, j| ((i + j) % 5) as f32);
    for _ in 0..2 {
        let mut out = Mat::<f32>::zeros(n, l);
        let t = Instant::now();
        matmul(out.as_mut(), Accum::Replace, a.as_ref(), x.as_ref(), 1.0, Par::rayon(0));
        println!("A x: {:.3} s", t.elapsed().as_secs_f64());
        let mut out2 = Mat::<f32>::zeros(p, l);
        let t = Instant::now();
        matmul(out2.as_mut(), Accum::Replace, a.transpose(), y.as_ref(), 1.0, Par::rayon(0));
        println!("A^T y: {:.3} s", t.elapsed().as_secs_f64());
        let mut out3 = Mat::<f32>::zeros(l, p);
        let t = Instant::now();
        matmul(out3.as_mut(), Accum::Replace, y.transpose(), a.as_ref(), 1.0, Par::rayon(0));
        println!("y^T A: {:.3} s", t.elapsed().as_secs_f64());
    }
}
