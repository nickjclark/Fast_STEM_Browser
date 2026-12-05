//! Parallax (tilt-corrected bright field) on a 4D-STEM file: holds it binned with the full-size
//! frames packed beside, aligns the bright disc's images on each, prints the fitted defocus, turn
//! and times, and writes the images as .npy (float32, rows x columns) for a look.
//!
//! cargo run --release -p fsb_devtools -- parallax_check <file> <out stem> [hold bin]
//!
//! Writes <out stem>_plain.npy (the plain bright field), <out stem>_quick_up2.npy (from the
//! binned patterns) and <out stem>_up1.npy, _up2.npy, _up4.npy (from the full-size ones).

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::Instant;

use fsb_engine::fourd::{self, Held, parallax};
use fsb_engine::filters::Stop;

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

pub fn main() {
    fsb_engine::tune_memory();
    let args: Vec<String> = crate::args().collect();
    let path = std::path::PathBuf::from(args.get(1).expect("a 4D-STEM file"));
    let out = args.get(2).expect("where to write").clone();
    let bin: usize = args.get(3).map_or(4, |a| a.parse().unwrap());
    let mic = fourd::microscope(&path);
    println!("microscope: {mic:?}");
    let cube = Arc::new(fourd::open(&path).unwrap());
    let step = fourd::scan_step(&cube, &mic);
    println!("scan {:?}, patterns {:?}, step {step:?}", cube.scan, cube.det);
    let t = Instant::now();
    let (held, parts) = cube.hold_keeping(bin, &Stop::never(), &AtomicUsize::new(0), None, Some(u64::MAX)).unwrap();
    println!("held binned {bin} x {bin} with the full-size frames packed: {:.1} s", t.elapsed().as_secs_f64());
    let step_nm = step.as_ref().filter(|s| s.1 == "nm").map_or(1.0, |s| s.0);
    let cross = if cube.quad { Some(1) } else { None };
    let mut copies: Vec<(&str, Arc<Held>, Option<Vec<bool>>)> = vec![("quick", Arc::new(held), cube.mask_binned(bin, cross))];
    if let Some(parts) = parts.filter(|_| bin > 1) {
        copies.push(("full", Arc::new(Held::full(cube.clone(), parts)), cube.mask_binned(1, cross)));
    }
    let mut seed: Option<[[f64; 2]; 2]> = None;
    for (name, h, mask) in &copies {
        let mean = fourd::mask::mean_without(&h.mean, h.det, mask.as_deref());
        let (c, r) = fourd::bright_disc(&mean, h.det).unwrap();
        let t = Instant::now();
        // The full-size copy starts from the binned one's shifts, as the box does.
        let a = parallax::align(h, c, r, mask.as_deref(), seed.map(|m| m.map(|row| row.map(|v| v / bin as f64))), &Stop::never()).unwrap();
        seed = Some(a.m);
        let took = t.elapsed().as_secs_f64();
        let f = a.found(mic.semi_angle.unwrap_or(f64::NAN) / r, step_nm);
        println!("{name}: patterns {:?}, disc radius {r:.1} px, {} groups of {} x {} pixels; aligned in {took:.2} s", h.det, a.groups(), a.group, a.group);
        println!("  defocus {:.2} nm, astigmatism {:.2} nm, turn {:.1} deg{}", f.defocus, f.astig, f.turn, if f.mirror { ", mirrored" } else { "" });
        for r in &a.rounds {
            let f = parallax::found(r.m, mic.semi_angle.unwrap_or(f64::NAN) / a.radius, step_nm);
            println!("  {} groups: defocus {:.2} nm, turn {:.1} deg, contrast {:.4}", r.groups, f.defocus, f.turn, r.contrast);
        }
        // The image's contrast with the fitted shifts scaled: if the fit is right, the most is near 1
        // (a sharper image has more contrast at the lattice's spacings).
        let mut a = a;
        let fitted = a.m;
        let mut line = String::from("  contrast with the shifts times");
        for k in [0.0, 0.5, 0.8, 1.0, 1.25, 1.5, 2.0] {
            a.m = fitted.map(|r| r.map(|v| v * k));
            let img = a.render(1);
            let mean = img.iter().map(|v| *v as f64).sum::<f64>() / img.len() as f64;
            let sd = (img.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / img.len() as f64).sqrt();
            line += &format!(" {k}: {:.4}", sd / mean);
        }
        println!("{line}");
        // The centre of mass's turn, for comparison.
        let disc = fourd::Detector::ring(h.det, c[0], c[1], 0.0, r).without(mask.as_deref());
        let cm = fourd::com::com(h, &disc);
        println!("  centre of mass turn {:?}", fourd::com::best_turn(&cm.x, &cm.y, h.scan));
        a.m = fitted;
        let [sh, sw] = a.scan;
        if *name == "quick" {
            npy(&format!("{out}_plain.npy"), sh, sw, &a.plain());
            let t = Instant::now();
            let img = a.render(2);
            println!("  upsample 2: {:.2} s", t.elapsed().as_secs_f64());
            npy(&format!("{out}_quick_up2.npy"), sh * 2, sw * 2, &img);
        } else {
            for u in [1, 2, 4] {
                let t = Instant::now();
                let img = a.render(u);
                println!("  upsample {u}: {:.2} s", t.elapsed().as_secs_f64());
                npy(&format!("{out}_up{u}.npy"), sh * u, sw * u, &img);
            }
        }
    }
}
