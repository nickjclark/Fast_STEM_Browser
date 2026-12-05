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
//! (the turn SSB's guess is made with, in place of the shared one), com_r= (the centre of mass
//! over this many disc radii). Prints the optics the boxes share (the standard fit with the box's
//! settings where its shifts fit, else the centre of mass's turn) and SSB's guess started from
//! them and from the centre of mass's turn alone, and where the fit fits, the SSB box's defocus
//! and A1 refined from the shared ones; ssb_out=1 writes SSB's phase with each.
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
        set.smooth = (pm * 1e-12 / step).max(1.25);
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
    // The optics the boxes share: the standard fit with the box's settings (80 pm of smoothing,
    // the robust fit) if its shifts fit, else the centre of mass's turn; on the binned copy, then
    // the full-size one from it.
    let smooth = if step_nm.is_finite() { (0.08 / step_nm).max(1.25) } else { 2.0 };
    let box_set = parallax::Standard { smooth, smooth_finest: smooth, robust: true, ..Default::default() };
    let t = Instant::now();
    let sa = parallax::align_with(h0, c0, r0, m0, Method::Standard, &box_set, None, &Stop::never());
    let mut shared = Optics { turn: com_turn, ..base };
    let mut fits = false;
    match &sa {
        Ok(a) => {
            let (spread, ok) = a.fits();
            if ok {
                shared = a.optics(&base);
            }
            fits = ok;
            // The half turn, as the boxes settle it.
            let th = com::half_turn(&cm.x, &cm.y, &com::dark_share(h0, c0, r0, m0, &cm.sum, &Stop::never()).unwrap(), h0.scan, shared.turn);
            println!("half turn: t {th:+.1} for turn {:.1}", shared.turn.0);
            if th <= -com::HALF_SURE {
                shared = parallax::near_turn(shared, shared.turn.0 + 180.0);
            }
            println!("shared, quick: fit {} (spread {spread:.2} px; {:.2} s): {}", if ok { "fits" } else { "does not fit" }, t.elapsed().as_secs_f64(), said(&shared));
            if let Some((h1, m1)) = copies.get(1).map(|c| (&c.1, c.2.as_deref())) {
                let (c1, r1) = fourd::bright_disc(&fourd::mask::mean_without(&h1.mean, h1.det, m1), h1.det).unwrap();
                let k = h1.bin as f64 / h0.bin as f64;
                let t = Instant::now();
                let f = parallax::align_with(h1, c1, r1, m1, Method::Standard, &box_set, Some(a.m.map(|row| row.map(|v| v * k))), &Stop::never()).unwrap();
                let (spread1, ok1) = f.fits();
                let full_o = if ok1 { parallax::near_turn(f.optics(&base), shared.turn.0) } else { shared };
                println!("shared, full: fit {} (spread {spread1:.2} px; {:.2} s): {}", if ok1 { "fits" } else { "does not fit" }, t.elapsed().as_secs_f64(), said(&full_o));
            }
        }
        Err(e) => println!("shared: no alignment ({e}): {}", said(&shared)),
    }
    // SSB's turn: given (turn=, mirror=), else the shared one.
    let start = match num("turn") {
        Some(t) => Optics { turn: (t, num("mirror").is_some_and(|m| m != 0.0)), defocus: 0.0, astig: (0.0, 0.0), ..base },
        None => shared,
    };
    // SSB's guess, on the binned copy: from the shared optics, and from the centre of mass's turn
    // alone (as before).
    if num("ssb").is_none_or(|v| v != 0.0) && base.semi_angle.is_finite() && step_nm.is_finite() {
        let b = h0.bin as f64;
        let t = Instant::now();
        match ssb::prepare(h0, [c0[0] * b, c0[1] * b], r0 * b, m0, &Stop::never()) {
            Ok(prep) => {
                let plain = Optics { defocus: 0.0, astig: (0.0, 0.0), ..start };
                // ssb_out=1: each one's phase written as <out>_ssb_<which>.npy.
                let write = |which: &str, o: &Optics| {
                    if num("ssb_out").is_some_and(|v| v != 0.0) {
                        let phase: Vec<f32> = ssb::run(&prep, o, &Stop::never()).unwrap().iter().map(|v| v.arg()).collect();
                        npy(&format!("{out}_ssb_{which}.npy"), h0.scan[0], h0.scan[1], &phase);
                    }
                };
                write("shared", &start);
                for (what, which, from) in [("from the shared turn", "turn", plain), ("from the shared optics", "optics", start)] {
                    let t = Instant::now();
                    match ssb::guess(&prep, &from, &Stop::never(), &|_| {}) {
                        Ok(g) => {
                            println!("SSB guess {what}: {} (signal {:.4e}; {:.1} s)", said(&g), ssb::strength(&prep, &g, &Stop::never()).unwrap_or(f64::NAN), t.elapsed().as_secs_f64());
                            write(which, &g);
                        }
                        Err(e) => println!("SSB guess {what} failed: {e}"),
                    }
                }
                println!("SSB signal with the shared optics: {:.4e}", ssb::strength(&prep, &start, &Stop::never()).unwrap_or(f64::NAN));
                // The SSB box's own optics where the fit fits: its defocus and A1 refined from
                // the shared ones.
                if fits {
                    let t = Instant::now();
                    match ssb::refine(&prep, &start, &Stop::never(), &|_| {}) {
                        Ok(g) => {
                            println!("SSB refined from the shared optics: {} (signal {:.4e}; {:.2} s)", said(&g), ssb::strength(&prep, &g, &Stop::never()).unwrap_or(f64::NAN), t.elapsed().as_secs_f64());
                            write("refined", &g);
                        }
                        Err(e) => println!("SSB refined from the shared optics failed: {e}"),
                    }
                }
                match ssb::guess_from(&prep, &[plain, start], &Stop::never(), &|_| {}) {
                    Ok(g) => println!("SSB guess: {} ({:.1} s)", said(&g), t.elapsed().as_secs_f64()),
                    Err(e) => println!("SSB guess failed: {e}"),
                }
                match ssb::guess(&prep, &Optics { turn: com_turn, ..base }, &Stop::never(), &|_| {}) {
                    Ok(g) => println!("SSB guess from the centre of mass's turn: {}", said(&g)),
                    Err(e) => println!("SSB guess from the centre of mass's turn failed: {e}"),
                }
            }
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
