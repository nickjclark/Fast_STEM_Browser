//! Times the two products on the graphics card: cargo run --release -p fsb_devtools -- gpu_speed
//! -- [columns] [u8|u16|f32] [l]. The default is a 4D-STEM scan binned 4 x 4 (64770 x 16384,
//! 16-bit, l = 18). gpu_speed --send times sending data to the card and main memory's speed.

use std::time::Instant;

pub fn main() {
    let args: Vec<String> = crate::args().collect();
    if args.get(1).map(|a| a.as_str()) == Some("--send") {
        return send_speed(&fsb_gpu::Gpu::new().unwrap());
    }
    let p: usize = args.get(1).map_or(16384, |a| a.parse().unwrap());
    let elem = match args.get(2).map(|a| a.as_str()) {
        Some("u8") => fsb_gpu::Elem::U8,
        Some("f32") => fsb_gpu::Elem::F32,
        _ => fsb_gpu::Elem::U16,
    };
    let l: usize = args.get(3).map_or(18, |a| a.parse().unwrap());
    let gpu = fsb_gpu::Gpu::new().unwrap();
    println!("card: {}", gpu.name);
    let n = 64770usize;
    let t = Instant::now();
    // BUDGET_GB caps the matrix on the card, HOST_GB what is kept in main memory to send
    // across; the rest is made again for each product.
    let gb = |name: &str| std::env::var(name).map_or(u64::MAX, |v| (v.parse::<f64>().unwrap() * 1e9) as u64);
    let fill = |j: usize, bytes: &mut [u8]| {
        for i in 0..n {
            let v = ((i * 7 + j * 13) % 61) as u32;
            match elem {
                fsb_gpu::Elem::U8 => bytes[i] = v as u8,
                fsb_gpu::Elem::U16 => bytes[2 * i..2 * i + 2].copy_from_slice(&(v as u16).to_le_bytes()),
                fsb_gpu::Elem::F32 => bytes[4 * i..4 * i + 4].copy_from_slice(&(v as f32).to_le_bytes()),
            }
        }
    };
    let m = fsb_gpu::Matrix::new(&gpu, n, p, elem, gb("BUDGET_GB"), gb("HOST_GB"), &fill, &|_| {}).unwrap();
    let (on, here, again) = m.sizes();
    println!("{elem:?} {n} x {p}, l = {l}: {:.1} GB on the card, {:.1} GB sent across, {:.1} GB made again; ready in {:.2} s", on as f64 / 1e9, here as f64 / 1e9, again as f64 / 1e9, t.elapsed().as_secs_f64());
    let x = vec![0.5f32; p * l];
    let y = vec![0.5f32; n * l];
    for _ in 0..3 {
        let t = Instant::now();
        let _ = m.mul(&x, l, Some(&fill)).unwrap();
        let a = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let _ = m.mul_t(&y, l, Some(&fill)).unwrap();
        println!("A x {:.3} s, A^T y {:.3} s", a, t.elapsed().as_secs_f64());
    }
}

/// The link to the card and main memory's speeds: gpu_speed --send.
fn send_speed(gpu: &fsb_gpu::Gpu) {
    use rayon::prelude::*;
    println!("card: {}", gpu.name);
    for (what, v) in gpu.send_speed(1 << 30).unwrap() {
        println!("1 GB to the card, {what}: {:.1} GB/s", v / 1e9);
    }
    let big = vec![1u8; 8 << 30];
    for _ in 0..3 {
        let t = Instant::now();
        let s: u64 = big.par_chunks(1 << 20).map(|c| c.iter().map(|v| *v as u64).sum::<u64>()).sum();
        println!("main memory read on every core: {:.1} GB/s ({s})", big.len() as f64 / 1e9 / t.elapsed().as_secs_f64());
    }
    let mut dst = vec![0u8; 8 << 30];
    for _ in 0..2 {
        let t = Instant::now();
        dst.par_chunks_mut(1 << 20).zip(big.par_chunks(1 << 20)).for_each(|(d, s)| d.copy_from_slice(s));
        println!("main memory copy on every core: {:.1} GB/s read", big.len() as f64 / 1e9 / t.elapsed().as_secs_f64());
    }
}