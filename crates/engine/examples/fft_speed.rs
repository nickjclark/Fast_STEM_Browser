//! How fast the 2-D FFT of a square image is on a given number of threads: forward and back.
//!
//! cargo run --release -p browse_core --example fft_speed -- [size] [threads]

use std::time::Instant;

use browse_core::layers::Stop;
use browse_core::layers::spectral::{irfft2, rfft2};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = args.first().and_then(|a| a.parse().ok()).unwrap_or(2250);
    let threads: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(0);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let img: Vec<f32> = (0..n * n).map(|i| ((i * 7919) % 1000) as f32).collect();
    pool.install(|| {
        let stop = Stop::never();
        // Plans made, caches warm.
        let sp = rfft2(&img, n, n, &stop).unwrap();
        let _ = irfft2(sp, n, n, &stop).unwrap();
        let (mut f, mut b) = (f64::MAX, f64::MAX);
        for _ in 0..10 {
            let t = Instant::now();
            let sp = rfft2(&img, n, n, &stop).unwrap();
            f = f.min(t.elapsed().as_secs_f64() * 1e3);
            let t = Instant::now();
            std::hint::black_box(irfft2(sp, n, n, &stop).unwrap());
            b = b.min(t.elapsed().as_secs_f64() * 1e3);
        }
        println!("{n} x {n}, {} threads: forward {f:.2} ms, back {b:.2} ms (best of 10)", rayon::current_num_threads());
    });
}
