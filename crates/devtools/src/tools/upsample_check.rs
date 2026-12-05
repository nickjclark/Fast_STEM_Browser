//! Upsampling by the parallax shifts on a 4D-STEM file, as the Parallax, Virtual detector and
//! Centre of mass boxes do it: holds the file binned (and, with full=1, the full-size frames
//! packed beside), fits the shifts as the boxes share them (the standard method, the box's
//! smoothing, the robust fit; the full-size fit started from the binned one's), then on each copy
//! makes, timing each:
//! - the bright field: plain, and moved back and added 1, 2 and 4 times finer (Parallax's Image),
//!   and each made phase-like (its Corrected);
//! - a detector's image upsampled 2 and 4 times (Virtual detector, BF and ABF);
//! - the centre of mass over the bright disc, plain and upsampled 1, 2 and 4 times, turned by the
//!   fitted turn and integrated (Centre of mass's X, Y and iCoM).
//!
//! cargo run --release -p fsb_devtools -- upsample_check <file> <out stem> [key=value ...]
//!
//! bin=4 (the held binning), full=1 (the full-size frames too), stride=1 (every so many scan
//! positions only, each way, on the binned copy: a coarser scan of the same area; with stride
//! above 1 there is no full-size copy), kv=, mrad=, step_pm= (in place of the microscope's
//! record), ups=1,2,4, m=a,b,c,d (a shift matrix in place of the fitted one, for the held
//! patterns).
//!
//! Writes <out stem>_<copy>_<what>.npy (float32, rows x columns): plain, up<u>, corr<u>, bf_up<u>,
//! abf_up<u>, icom_plain, icom_up<u>, comx_up<u>, comy_up<u>; and prints the fit and the times.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::Instant;

use fsb_engine::filters::Stop;
use fsb_engine::fourd::parallax::{self, Method};
use fsb_engine::fourd::ssb::{self, Optics};
use fsb_engine::fourd::{self, Detector, Held, com};

fn npy(path: &str, h: usize, w: usize, v: &[f32]) {
    let mut head = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({h}, {w}), }}");
    while (10 + head.len() + 1) % 64 != 0 {
        head.push(' ');
    }
    head.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((head.len() as u16).to_le_bytes());
    b.extend(head.as_bytes());
    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    std::fs::write(path, b).unwrap();
}

/// Every `s`-th scan position each way of `held`, as patterns held in memory.
fn strided(held: &Held, s: usize) -> Held {
    let [h, w] = held.scan;
    let n = h * w;
    let px = held.det[0] * held.det[1];
    let lists: Vec<Vec<usize>> = (0..px).map(|p| vec![p]).collect();
    let all = held.runs_of(&lists, &Stop::never()).unwrap();
    let (hs, ws) = (h.div_ceil(s), w.div_ceil(s));
    let mut data = vec![0f32; px * hs * ws];
    for p in 0..px {
        for y in 0..hs {
            for x in 0..ws {
                data[p * hs * ws + y * ws + x] = all[p * n + y * s * w + x * s];
            }
        }
    }
    Held::from_f32([hs, ws], held.det, data)
}

pub fn main() {
    fsb_engine::tune_memory();
    let args: Vec<String> = crate::args().collect();
    let path = std::path::PathBuf::from(args.get(1).expect("a 4D-STEM file"));
    let out = args.get(2).expect("where to write").clone();
    let opts: HashMap<String, String> = args.iter().skip(3).filter_map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
    let num = |k: &str| opts.get(k).map(|v| v.parse::<f64>().unwrap());
    let bin = num("bin").map_or(4, |b| b as usize);
    let stride = num("stride").map_or(1, |s| s as usize).max(1);
    let full = stride == 1 && num("full").is_none_or(|v| v != 0.0);
    let ups: Vec<usize> = opts.get("ups").map_or("1,2,4", |s| s.as_str()).split(',').map(|v| v.parse().unwrap()).collect();
    let mut mic = fourd::microscope(&path);
    if let Some(v) = num("kv") {
        mic.volts = Some(v * 1e3);
    }
    if let Some(v) = num("mrad") {
        mic.semi_angle = Some(v * 1e-3);
    }
    if let Some(v) = num("step_pm") {
        mic.step_m = Some(v * 1e-12);
    }
    let cube = Arc::new(fourd::open(&path).unwrap());
    let step = fourd::scan_step(&cube, &mic);
    let step_nm = step.as_ref().and_then(|s| fsb_engine::nm_per_unit(&s.1).map(|k| s.0 * k)).unwrap_or(f64::NAN) * stride as f64;
    println!("scan {:?}, patterns {:?}, step {step_nm:.5} nm (stride {stride}), {mic:?}", cube.scan, cube.det);
    let base = Optics { wavelength: ssb::wavelength_nm(mic.volts.unwrap_or(80e3)), semi_angle: mic.semi_angle.unwrap_or(f64::NAN), step: step_nm, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 };
    let t = Instant::now();
    let (held, parts) = cube.hold_keeping(bin, &Stop::never(), &AtomicUsize::new(0), None, full.then_some(u64::MAX)).unwrap();
    println!("held binned {bin} x {bin}{}: {:.1} s", if full { " with the full-size frames packed" } else { "" }, t.elapsed().as_secs_f64());
    let cross = if cube.quad { Some(1) } else { None };
    let held = if stride > 1 { strided(&held, stride) } else { held };
    let mut copies: Vec<(&str, Arc<Held>, Option<Vec<bool>>)> = vec![("quick", Arc::new(held), cube.mask_binned(bin, cross))];
    if let Some(parts) = parts.filter(|_| bin > 1 && full) {
        copies.push(("full", Arc::new(Held::full(cube.clone(), parts)), cube.mask_binned(1, cross)));
    }
    let smooth = if step_nm.is_finite() { (0.08 / step_nm).max(1.25) } else { 2.0 };
    let set = parallax::Standard { smooth, smooth_finest: smooth, robust: true, ..Default::default() };
    let mut seed: Option<[[f64; 2]; 2]> = None;
    // A shift matrix given (m=a,b,c,d, scan pixels of this scan per pattern pixel of the held
    // patterns) in place of the fitted one.
    let given: Option<Vec<f64>> = opts.get("m").map(|s| s.split(',').map(|v| v.parse().unwrap()).collect());
    let mut seed_bin = 1usize;
    // The half turn, settled on the first copy as the boxes settle it, the others put on it.
    let mut settled: Option<f64> = None;
    for (copy, h, mask) in &copies {
        let mask = mask.as_deref();
        let mean = fourd::mask::mean_without(&h.mean, h.det, mask);
        let (c, r) = fourd::bright_disc(&mean, h.det).unwrap();
        let t = Instant::now();
        let k = h.bin as f64 / seed_bin as f64;
        let mut a = parallax::align_with(h, c, r, mask, Method::Standard, &set, seed.map(|m| m.map(|row| row.map(|v| v * k))), &Stop::never()).unwrap();
        println!("{copy}: fitted shift matrix {:?}", a.m);
        if let Some(m) = &given {
            let g = h.bin as f64 / bin as f64;
            a.m = [[m[0] * g, m[1] * g], [m[2] * g, m[3] * g]];
            println!("{copy}: the given shift matrix used: {:?}", a.m);
        }
        let (spread, fits) = a.fits();
        let o = a.optics(&base);
        let settle = *settled.get_or_insert_with(|| {
            let cm = com::com(h, &Detector::ring(h.det, c[0], c[1], 0.0, r));
            let turn = if fits { o.turn } else { com::best_turn(&cm.x, &cm.y, h.scan) };
            let t = com::half_turn(&cm.x, &cm.y, &com::dark_share(h, c, r, mask, &cm.sum, &Stop::never()).unwrap(), h.scan, turn);
            println!("{copy}: half turn: t {t:+.1} for turn {:.1}", turn.0);
            (turn.0 + if t <= -com::HALF_SURE { 180.0 } else { 0.0 }).rem_euclid(360.0)
        });
        let o = parallax::near_turn(o, settle);
        let m = a.m;
        let edge = (0.5 * (m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[1][0] * m[1][0] + m[1][1] * m[1][1])).sqrt() * a.radius;
        println!("{copy}: patterns {:?}, disc radius {r:.1} px, {} groups of {} px; aligned in {:.2} s; fit {} (spread {spread:.2} px, shift at the disc's edge {edge:.2} px): defocus {:.2} nm, A1 {:.2} nm at {:.0} deg, turn {:.1} deg{}",
            h.det, a.groups(), a.group, t.elapsed().as_secs_f64(), if fits { "fits" } else { "does not fit" }, o.defocus, o.astig.0, o.astig.1, o.turn.0, if o.turn.1 { " mirrored" } else { "" });
        if seed.is_none() {
            (seed, seed_bin) = (Some(a.m), h.bin);
        }
        let [sh, sw] = a.scan;
        let name = |what: &str| format!("{out}_{copy}_{what}.npy");
        npy(&name("plain"), sh, sw, &a.plain());
        for &u in &ups {
            let t = Instant::now();
            let img = a.render(u);
            let took = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let corr = parallax::corrected(&img, [sh * u, sw * u], u, &o);
            println!("  bright field up {u}: {took:.3} s; corrected {:.3} s", t.elapsed().as_secs_f64());
            npy(&name(&format!("up{u}")), sh * u, sw * u, &img);
            npy(&name(&format!("corr{u}")), sh * u, sw * u, &corr);
        }
        // Detectors: BF (the whole disc) and ABF (its outer half), as the presets place them.
        let ring = |r0: f64, r1: f64| -> Vec<bool> {
            let d = Detector::ring(h.det, c[0], c[1], r0, r1).without(mask);
            let mut v = vec![false; h.det[0] * h.det[1]];
            for (p, _) in &d.pixels {
                v[*p as usize] = true;
            }
            v
        };
        for (what, area) in [("bf", ring(0.0, r)), ("abf", ring(0.5 * r, r))] {
            let t = Instant::now();
            let st = parallax::stack(h, c, r, mask, &area, None, &Stop::never()).unwrap();
            let took = t.elapsed().as_secs_f64();
            for &u in ups.iter().filter(|u| **u > 1) {
                let t = Instant::now();
                let up = st.upsampled(a.m, u);
                println!("  {what} detector: its pixels' images {took:.3} s ({} groups of {} px, {:.1}% of counts outside); up {u} {:.3} s", st.groups(), st.group, 100.0 * st.outside.0 / st.outside.1.max(1e-30), t.elapsed().as_secs_f64());
                npy(&name(&format!("{what}_up{u}")), sh * u, sw * u, &up.image);
            }
        }
        // The centre of mass over the bright disc, as the box's: positions in full pattern pixels.
        let disc = ring(0.0, r);
        let bw = h.det[1];
        let b = h.bin as f64;
        let fx = |p: usize| ((p % bw) as f64 + 0.5) * b;
        let fy = |p: usize| ((p / bw) as f64 + 0.5) * b;
        let t = Instant::now();
        let det = Detector::ring(h.det, c[0], c[1], 0.0, r).without(mask);
        let cm = com::com(h, &det);
        let (x, y) = com::turned(&cm.x, &cm.y, o.turn.0, o.turn.1);
        npy(&name("icom_plain"), sh, sw, &com::integrate(&x, &y, [sh, sw]));
        println!("  centre of mass, plain: {:.3} s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let st = parallax::stack(h, c, r, mask, &disc, Some((&fx, &fy)), &Stop::never()).unwrap();
        let took = t.elapsed().as_secs_f64();
        for &u in &ups {
            let t = Instant::now();
            let up = st.upsampled(a.m, u);
            let [mut cx, mut cy] = up.com.unwrap();
            for v in [&mut cx, &mut cy] {
                let good: Vec<f64> = v.iter().filter(|a| a.is_finite()).map(|a| *a as f64).collect();
                let m = (good.iter().sum::<f64>() / good.len().max(1) as f64) as f32;
                v.iter_mut().for_each(|a| *a = if a.is_finite() { *a - m } else { 0.0 });
            }
            let (x, y) = com::turned(&cx, &cy, o.turn.0, o.turn.1);
            let icom: Vec<f32> = com::integrate(&x, &y, up.size).into_iter().map(|v| v / u as f32).collect();
            println!("  centre of mass up {u}: images {took:.3} s, sums and integral {:.3} s", t.elapsed().as_secs_f64());
            npy(&name(&format!("icom_up{u}")), sh * u, sw * u, &icom);
            npy(&name(&format!("comx_up{u}")), sh * u, sw * u, &x);
            npy(&name(&format!("comy_up{u}")), sh * u, sw * u, &y);
        }
    }
}
