//! Scan-line correction on synthetic lattices with known errors:
//!   cargo run --release -p browse_core --example scanline_eval
//!
//! Reports how much of the known error is recovered, and how much of a clean lattice (with no
//! scan errors at all) the correction would wrongly remove.

use browse_core::layers::Stop;
use browse_core::layers::scanline::{Options, correct};

/// Small repeatable random numbers.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-12), self.next());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// Square lattice of Gaussian atoms, period `a` px, rotated by `deg`; each line drawn displaced
/// sideways by `jitter[y]`.
fn lattice(n: usize, a: f64, deg: f64, jitter: &[f64]) -> Vec<f32> {
    let (s, c) = deg.to_radians().sin_cos();
    let sig2 = 2.0 * (a * 0.16) * (a * 0.16);
    let mut out = vec![0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let (px, py) = (x as f64 - jitter[y], y as f64);
            let (u, v) = ((c * px + s * py) / a, (-s * px + c * py) / a);
            let (du, dv) = ((u - u.round()) * a, (v - v.round()) * a);
            out[y * n + x] = (100.0 + 400.0 * (-(du * du + dv * dv) / sig2).exp()) as f32;
        }
    }
    out
}

fn rms(v: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0.0);
    for x in v {
        s += x * x;
        n += 1.0;
    }
    (s / f64::max(n, 1.0)).sqrt()
}

fn centred(v: &[f64]) -> Vec<f64> {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    v.iter().map(|x| x - m).collect()
}

/// Share of the known series recovered: 1 - rms(estimate - truth) / rms(truth).
fn recovered(est: &[f32], truth: &[f64]) -> f64 {
    let (e, t) = (centred(&est.iter().map(|v| *v as f64).collect::<Vec<_>>()), centred(truth));
    1.0 - rms(e.iter().zip(&t).map(|(a, b)| a - b)) / rms(t.iter().copied())
}

fn main() {
    let n = 1024;
    let noise = 12.0;
    println!("{n} x {n} px, lattice period 14 px, atom height 400, noise sigma {noise}");
    println!("brightness error: sigma 25 per line; shift error: sigma 0.8 px per line");
    println!();
    println!("{:34} {:>10} {:>10} {:>12} {:>12} {:>14}", "lattice", "brightness", "shift", "image error", "image error", "clean lattice");
    println!("{:34} {:>10} {:>10} {:>12} {:>12} {:>14}", "", "recovered", "recovered", "before", "after", "lost");
    for (name, deg, a) in [
        ("aligned with the scan", 0.0, 14.0),
        ("tilted 7 degrees", 7.0, 14.0),
        ("tilted 30 degrees", 30.0, 14.0),
        ("aligned, tight (period 6 px)", 0.0, 6.0),
    ] {
        let mut r = Rng(0x9E3779B97F4A7C15);
        let streak: Vec<f64> = (0..n).map(|_| 25.0 * r.gauss()).collect();
        let jitter: Vec<f64> = (0..n).map(|_| 0.8 * r.gauss()).collect();
        let none = vec![0.0; n];
        let truth = lattice(n, a, deg, &none);
        let noise_img: Vec<f32> = (0..n * n).map(|_| (noise * r.gauss()) as f32).collect();
        let clean: Vec<f32> = truth.iter().zip(&noise_img).map(|(a, b)| a + b).collect();
        let shifted = lattice(n, a, deg, &jitter);
        let corrupted: Vec<f32> = (0..n * n).map(|i| shifted[i] + noise_img[i] + streak[i / n] as f32).collect();
        let st = Stop::never();
        let o = Options { brightness: true, shift: true, strength: 1.0 };
        let c = correct(&corrupted, n, n, false, o, &st).unwrap();
        let on_clean = correct(&clean, n, n, false, o, &st).unwrap();
        // Compare with the lattice before noise: what the correction should get back to.
        let before = rms(corrupted.iter().zip(&clean).map(|(a, b)| (a - b) as f64));
        let after = rms(c.image.iter().zip(&clean).map(|(a, b)| (a - b) as f64));
        let mean = truth.iter().map(|v| *v as f64).sum::<f64>() / truth.len() as f64;
        let contrast = rms(truth.iter().map(|v| *v as f64 - mean));
        let lost = rms(on_clean.image.iter().zip(&clean).map(|(a, b)| (a - b) as f64)) / contrast;
        println!(
            "{:34} {:>9.1}% {:>9.1}% {:>12.2} {:>12.2} {:>13.2}%",
            name,
            100.0 * recovered(&c.offsets, &streak),
            100.0 * recovered(&c.shifts, &jitter),
            before,
            after,
            100.0 * lost
        );
    }
}
