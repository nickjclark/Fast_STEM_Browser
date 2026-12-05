//! Parallax (tilt-corrected bright field) on a 4D-STEM file, beside the centre of mass's turn and
//! SSB's guess at the defocus: holds the file binned (and, with full=1, the full-size frames
//! packed beside), aligns the bright disc's images by each method on each copy, prints the optics
//! each finds (as SSB's settings name them) and the times, and writes the images as .npy (float32,
//! rows x columns) for a look.
//!
//! cargo run --release -p fsb_devtools -- parallax_check <file> <out stem> [key=value ...]
//!
//! bin=4 (the held binning), full=1 (the full-size frames too), methods=standard,sharpest,
//! ssb=1 (SSB's guess), kv=, mrad=, step_pm= (in place of the microscope's record), smooth= (the
//! standard method's smoothing of the cross-correlation at the coarse levels, pixels),
//! smooth_finest= (at the finest), robust=1 (its robust fit), smooth_pm= (the box's settings:
//! smoothing in pm at every level, robust fit), subsets= (its most subsets), turn= and mirror=1
//! (the turn SSB's guess is made with, in place of the centre of mass's), com_r= (the centre of
//! mass over this many disc radii).
//!
//! Writes <out stem>_plain.npy (the plain bright field), <out stem>_<method>_quick_up2.npy (from
//! the binned patterns) and <out stem>_<method>_up1.npy, _up2.npy, _up4.npy (from the full-size
//! ones).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::Instant;

use fsb_engine::fourd::parallax::{self, Method};
use fsb_engine::fourd::ssb::{self, Optics};
use fsb_engine::fourd::{self, Detector, Held, com};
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

fn said(o: &Optics) -> String {
    format!("defocus {:.2} nm, A1 {:.2} nm at {:.0} deg, turn {:.1} deg{}", o.defocus, o.astig.0, o.astig.1, o.turn.0, if o.turn.1 { " mirrored" } else { "" })
}

pub fn main() {
    fsb_engine::tune_memory();
    let args: Vec<String> = crate::args().collect();
    let path = std::path::PathBuf::from(args.get(1).expect("a 4D-STEM file"));
    let out = args.get(2).expect("where to write").clone();
    let opts: HashMap<String, String> = args.iter().skip(3).filter_map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
    let num = |k: &str| opts.get(k).map(|v| v.parse::<f64>().unwrap());
    let bin = num("bin").map_or(4, |b| b as usize);
    let full = num("full").is_none_or(|v| v != 0.0);
    let methods: Vec<Method> = opts.get("methods").map_or("standard,sharpest", |s| s.as_str()).split(',').map(|m| if m == "sharpest" { Method::Sharpest } else { Method::Standard }).collect();
    let mut set = parallax::Standard::default();
    if let Some(s) = num("smooth") {
        set.smooth = s;
    }
    if let Some(s) = num("smooth_finest") {
        set.smooth_finest = s;
    }
    if let Some(r) = num("robust") {
        set.robust = r != 0.0;
    }
    if let Some(s) = num("subsets") {
        set.most_subsets = s as usize;
    }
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
    println!("microscope: {mic:?}");
    // The box's own settings: smoothing given in pm, the fit robust.
    if let (Some(pm), Some(step)) = (num("smooth_pm"), mic.step_m) {
        set.smooth = pm * 1e-12 / step;
        set.smooth_finest = set.smooth;
        set.robust = true;
        println!("smoothing {pm} pm: {:.2} scan pixels, robust fit", set.smooth);
    }
    let cube = Arc::new(fourd::open(&path).unwrap());
    let step = fourd::scan_step(&cube, &mic);
    println!("scan {:?}, patterns {:?}, step {step:?}", cube.scan, cube.det);
    let t = Instant::now();
    let (held, parts) = cube.hold_keeping(bin, &Stop::never(), &AtomicUsize::new(0), None, full.then_some(u64::MAX)).unwrap();
    println!("held binned {bin} x {bin}{}: {:.1} s", if full { " with the full-size frames packed" } else { "" }, t.elapsed().as_secs_f64());
    let step_nm = step.as_ref().and_then(|s| fsb_engine::nm_per_unit(&s.1).map(|k| s.0 * k)).unwrap_or(f64::NAN);
    let base = Optics { wavelength: ssb::wavelength_nm(mic.volts.unwrap_or(80e3)), semi_angle: mic.semi_angle.unwrap_or(f64::NAN), step: step_nm, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 };
    let cross = if cube.quad { Some(1) } else { None };
    let mut copies: Vec<(&str, Arc<Held>, Option<Vec<bool>>)> = vec![("quick", Arc::new(held), cube.mask_binned(bin, cross))];
    if let Some(parts) = parts.filter(|_| bin > 1) {
        copies.push(("full", Arc::new(Held::full(cube.clone(), parts)), cube.mask_binned(1, cross)));
    }
    // The centre of mass's turn over the bright disc, as SSB takes it.
    let (h0, m0) = (&copies[0].1, copies[0].2.as_deref());
    let (c0, r0) = fourd::bright_disc(&fourd::mask::mean_without(&h0.mean, h0.det, m0), h0.det).unwrap();
    let t = Instant::now();
    let cm = com::com(h0, &Detector::ring(h0.det, c0[0], c0[1], 0.0, r0 * num("com_r").unwrap_or(1.0)));
    let com_turn = com::best_turn(&cm.x, &cm.y, h0.scan);
    println!("centre of mass turn {:.1} deg{} ({:.2} s)", com_turn.0, if com_turn.1 { " mirrored" } else { "" }, t.elapsed().as_secs_f64());
    // SSB's turn: given (turn=, mirror=), else the centre of mass's.
    let com_turn = match num("turn") {
        Some(t) => (t, num("mirror").is_some_and(|m| m != 0.0)),
        None => com_turn,
    };
    // SSB's guess, on the binned copy, with the centre of mass's turn.
    if num("ssb").is_none_or(|v| v != 0.0) && base.semi_angle.is_finite() && step_nm.is_finite() {
        let b = h0.bin as f64;
        let t = Instant::now();
        match ssb::prepare(h0, [c0[0] * b, c0[1] * b], r0 * b, m0, &Stop::never()).and_then(|prep| ssb::guess(&prep, &Optics { turn: com_turn, ..base }, &Stop::never(), &|_| {})) {
            Ok(g) => println!("SSB guess: {} ({:.1} s)", said(&g), t.elapsed().as_secs_f64()),
            Err(e) => println!("SSB guess failed: {e}"),
        }
    }
    for method in methods {
        let name = if method == Method::Standard { "standard" } else { "sharpest" };
        let mut seed: Option<[[f64; 2]; 2]> = None;
        for (copy, h, mask) in &copies {
            let mean = fourd::mask::mean_without(&h.mean, h.det, mask.as_deref());
            let (c, r) = fourd::bright_disc(&mean, h.det).unwrap();
            let t = Instant::now();
            // The full-size copy starts from the binned one's shifts, as the box does.
            let a = parallax::align_with(h, c, r, mask.as_deref(), method, &set, seed.map(|m| m.map(|row| row.map(|v| v / bin as f64))), &Stop::never()).unwrap();
            seed = Some(a.m);
            let took = t.elapsed().as_secs_f64();
            println!("{name}, {copy}: patterns {:?}, disc radius {r:.1} px, {} groups of {} x {} pixels; aligned in {took:.2} s", h.det, a.groups(), a.group, a.group);
            println!("  {}", said(&a.optics(&base)));
            for (i, round) in a.rounds.iter().enumerate() {
                println!("    {} subsets: {}, score {:.4}", round.groups, said(&parallax::optics_of(round.m, base.semi_angle / a.radius, &base)), round.score);
                // Each subset's place and shift found, for a look.
                if !round.found.is_empty() {
                    let rows: String = round.found.iter().map(|(k, d)| format!("{},{},{},{}
", k[0], k[1], d[0], d[1])).collect();
                    std::fs::write(format!("{out}_{name}_{copy}_round{i}.csv"), format!("kx,ky,dx,dy
{rows}")).unwrap();
                }
            }
            let [sh, sw] = a.scan;
            if *copy == "quick" {
                if method == Method::Standard {
                    npy(&format!("{out}_plain.npy"), sh, sw, &a.plain());
                }
                npy(&format!("{out}_{name}_quick_up2.npy"), sh * 2, sw * 2, &a.render(2));
            } else {
                for u in [1, 2, 4] {
                    let t = Instant::now();
                    let img = a.render(u);
                    println!("  upsample {u}: {:.2} s", t.elapsed().as_secs_f64());
                    npy(&format!("{out}_{name}_up{u}.npy"), sh * u, sw * u, &img);
                }
            }
        }
    }
}
