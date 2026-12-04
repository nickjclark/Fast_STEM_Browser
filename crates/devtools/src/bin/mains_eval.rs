//! Mains-noise correction on synthetic lattices with a known wobble, and on a real image:
//!   cargo run --release -p fsb_devtools --bin mains_eval -- [<image> <output.f32>]

use fsb_engine::filters::Stop;
use fsb_engine::filters::mains::{Measured, Timing, displacement_field, line_gain, measure, resample, residual};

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
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// Square lattice of Gaussian atoms, drawn with each pixel displaced by `dx`, `dy`.
fn lattice(n: usize, a: f64, deg: f64, dx: &[f32], dy: &[f32]) -> Vec<f32> {
    let (s, c) = deg.to_radians().sin_cos();
    let sig2 = 2.0 * (a * 0.16) * (a * 0.16);
    let mut out = vec![0f32; n * n];
    use rayon::prelude::*;
    out.par_chunks_mut(n).enumerate().for_each(|(y, o)| {
        for (x, v) in o.iter_mut().enumerate() {
            // Content displaced by +d: the pixel at x shows the lattice at x - d.
            let (px, py) = (x as f64 - dx[y * n + x] as f64, y as f64 - dy[y * n + x] as f64);
            let (u, w) = ((c * px + s * py) / a, (-s * px + c * py) / a);
            let (du, dw) = ((u - u.round()) * a, (w - w.round()) * a);
            *v = (100.0 + 400.0 * (-(du * du + dw * dw) / sig2).exp()) as f32;
        }
    });
    out
}

/// (hz, amplitude px, phase) wobble with the mains running slightly off nominal.
fn field(n: usize, t: &Timing, parts: &[(f64, f64, f64)], drift: f64) -> Vec<f32> {
    let mut d = vec![0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let tt = if t.sync { x as f64 * t.dwell_s } else { y as f64 * t.line_s + x as f64 * t.dwell_s };
            d[y * n + x] = parts.iter().map(|(hz, a, p)| a * (std::f64::consts::TAU * hz * (1.0 + drift) * tt + p).cos()).sum::<f64>() as f32;
        }
    }
    d
}

fn rms(v: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0.0);
    for x in v {
        s += x * x;
        n += 1.0;
    }
    (s / f64::max(n, 1.0)).sqrt()
}

fn report(m: &Measured) {
    for g in &m.harmonics {
        let f = g.measured_hz.map_or("–".to_string(), |v| format!("{v:.3} Hz"));
        print!("      {:>3.0} Hz: {:.3} px, {:.1} x noise, measured {f}, {}", g.hz, g.amp_px, g.score, if g.usable { "used" } else { "NOT used" });
        if g.amp_v_px > 0.0 {
            print!("; vertical {:.3} px, {:.1} x noise, {}", g.amp_v_px, g.score_v, if g.usable_v { "used" } else { "NOT used" });
        }
        if let Some(w) = &g.why {
            print!(" ({w})");
        }
        println!();
    }
}

fn main() {
    let st = Stop::never();
    let n = 2048;
    let nope = vec![0f32; n * n];
    println!("Synthetic, {n} x {n}, lattice period 14 px, noise sigma 12. Mains actually 50.01 Hz.");
    for (name, deg, sync, dwell, vertical, parts, vparts) in [
        ("aligned, 50 Hz 1.0 px + 150 Hz 0.4 px", 0.0, false, 6e-6, false, vec![(50.0, 1.0, 0.7), (150.0, 0.4, 2.1)], vec![]),
        ("tilted 7°, same wobble", 7.0, false, 6e-6, false, vec![(50.0, 1.0, 0.7), (150.0, 0.4, 2.1)], vec![]),
        ("tilted 30°, same wobble", 30.0, false, 6e-6, false, vec![(50.0, 1.0, 0.7), (150.0, 0.4, 2.1)], vec![]),
        ("tilted 7°, no wobble at all", 7.0, false, 6e-6, false, vec![], vec![]),
        ("tilted 7°, 150 Hz close to the line rate", 7.0, false, 3e-6, false, vec![(50.0, 1.0, 0.7), (150.0, 0.4, 2.1)], vec![]),
        ("tilted 7°, also vertical 0.6 px at 50 Hz", 7.0, false, 6e-6, true, vec![(50.0, 1.0, 0.7)], vec![(50.0, 0.6, 1.3)]),
        ("line sync, tilted 7°, dwell 20 us", 7.0, true, 20e-6, false, vec![(50.0, 1.0, 0.7)], vec![]),
        ("line sync, tilted 7°, dwell 3 us", 7.0, true, 3e-6, false, vec![(50.0, 1.0, 0.7)], vec![]),
    ] {
        let line = if sync { ((n as f64 * dwell + 600e-6) * 50.0).ceil() / 50.0 } else { n as f64 * dwell + 600e-6 };
        let t = Timing { dwell_s: dwell, line_s: line, sync, mains_hz: 50.0 };
        let dx = field(n, &t, &parts, if sync { 0.0 } else { 0.0002 });
        let dy = if vparts.is_empty() { nope.clone() } else { field(n, &t, &vparts, 0.0002) };
        let clean = lattice(n, 14.0, deg, &nope, &nope);
        let warped = lattice(n, 14.0, deg, &dx, &dy);
        let mut r = Rng(0x9E3779B97F4A7C15);
        let noise: Vec<f32> = (0..n * n).map(|_| (12.0 * r.gauss()) as f32).collect();
        let img: Vec<f32> = warped.iter().zip(&noise).map(|(a, b)| a + b).collect();
        let truth: Vec<f32> = clean.iter().zip(&noise).map(|(a, b)| a + b).collect();
        let m = measure(&img, n, n, t, &[1, 2, 3], &st, &|_| {}).unwrap();
        let fixed = resample(&img, &m, 1.0, vertical, &st).unwrap();
        let est = displacement_field(&m, 1.0, false);
        let (e0, e1) = (rms(img.iter().zip(&truth).map(|(a, b)| (a - b) as f64)), rms(fixed.iter().zip(&truth).map(|(a, b)| (a - b) as f64)));
        let size = rms(dx.iter().map(|v| *v as f64));
        println!("  {name}");
        if size > 0.0 {
            println!("    sideways displacement: true rms {size:.3} px, error after {:.3} px, recovered {:.1} %", rms(dx.iter().zip(&est).map(|(a, b)| (a - b) as f64)), 100.0 * (1.0 - rms(dx.iter().zip(&est).map(|(a, b)| (a - b) as f64)) / size));
        } else {
            println!("    false correction: rms {:.4} px", rms(est.iter().map(|v| *v as f64)));
        }
        if vertical {
            let ev = displacement_field(&m, 1.0, true);
            let sv = rms(dy.iter().map(|v| *v as f64));
            println!("    vertical displacement: true rms {sv:.3} px, error after {:.3} px, recovered {:.1} %", rms(dy.iter().zip(&ev).map(|(a, b)| (a - b) as f64)), 100.0 * (1.0 - rms(dy.iter().zip(&ev).map(|(a, b)| (a - b) as f64)) / sv));
        }
        println!("    image error (rms): before {e0:.2}, after {e1:.2}");
        report(&m);
    }
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() >= 2 {
        let path = std::path::Path::new(&a[0]);
        let l = fsb_engine::listing::list(path.parent().unwrap(), false);
        let e = l.files.iter().find(|e| e.path == path).expect("listed");
        assert!(!e.online, "online-only file");
        let im = fsb_engine::reader::open(path, 0).unwrap();
        let d = im.frame().unwrap();
        let (dwell, fly) = (3e-6, 600e-6);
        let t = Timing { dwell_s: dwell, line_s: im.w as f64 * dwell + fly, sync: false, mains_hz: 50.0 };
        println!("Real image {} x {}, line {:.3} ms, pixel {:?} {}", im.w, im.h, t.line_s * 1e3, im.scale, im.unit);
        for o in [1, 2, 3] {
            println!("  gain of the line comparison at {} Hz: {:.3}", 50 * o, line_gain(50.0 * o as f64, t.line_s));
        }
        for vertical in [false, true] {
            let t0 = std::time::Instant::now();
            let m = measure(&d, im.w, im.h, t, &[1, 2, 3], &st, &|_| {}).unwrap();
            let t1 = t0.elapsed().as_secs_f64() * 1e3;
            let t0 = std::time::Instant::now();
            let fixed = resample(&d, &m, 1.0, vertical, &st).unwrap();
            let t2 = t0.elapsed().as_secs_f64() * 1e3;
            println!("  {} measure {t1:.0} ms, resample {t2:.0} ms", if vertical { "with vertical:" } else { "sideways only:" });
            report(&m);
            let left = residual(&fixed, &m, &st).unwrap();
            println!("      left after correction: {:?} px", left.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>());
            if !vertical {
                let bytes: Vec<u8> = fixed.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(&a[1], bytes).unwrap();
            }
        }
        // Which harmonics help? Each set is written for `verify/engine/check_mains.py`.
        for (name, set) in [("h1", vec![1u32]), ("h2", vec![2]), ("h3", vec![3]), ("h13", vec![1, 3]), ("h123", vec![1, 2, 3])] {
            let m = measure(&d, im.w, im.h, t, &set, &st, &|_| {}).unwrap();
            let fixed = resample(&d, &m, 1.0, false, &st).unwrap();
            let bytes: Vec<u8> = fixed.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{}.{name}", a[1]), bytes).unwrap();
        }
        // Is 150 Hz the same signal through the frame? Measure each half on its own.
        let hh = im.h / 2;
        for (name, part) in [("top half", &d[..hh * im.w]), ("bottom half", &d[hh * im.w..hh * 2 * im.w])] {
            let m = measure(part, im.w, hh, t, &[1, 3], &st, &|_| {}).unwrap();
            println!("  {name}:");
            report(&m);
        }
    }
}
