//! Times the two products on the graphics card: cargo run --release -p gpu_core --example speed
//! -- [columns] [u8|u16|f32] [l]. The default is a 4D-STEM scan binned 4 x 4 (64770 x 16384,
//! 16-bit, l = 18).

use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let p: usize = args.get(1).map_or(16384, |a| a.parse().unwrap());
    let elem = match args.get(2).map(|a| a.as_str()) {
        Some("u8") => gpu_core::Elem::U8,
        Some("f32") => gpu_core::Elem::F32,
        _ => gpu_core::Elem::U16,
    };
    let l: usize = args.get(3).map_or(18, |a| a.parse().unwrap());
    let gpu = gpu_core::Gpu::new().unwrap();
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
                gpu_core::Elem::U8 => bytes[i] = v as u8,
                gpu_core::Elem::U16 => bytes[2 * i..2 * i + 2].copy_from_slice(&(v as u16).to_le_bytes()),
                gpu_core::Elem::F32 => bytes[4 * i..4 * i + 4].copy_from_slice(&(v as f32).to_le_bytes()),
            }
        }
    };
    let m = gpu_core::Matrix::new(&gpu, n, p, elem, gb("BUDGET_GB"), gb("HOST_GB"), &fill, &|_| {}).unwrap();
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
