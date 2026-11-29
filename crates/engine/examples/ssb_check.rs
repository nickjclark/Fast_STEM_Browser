//! SSB on a 4D-STEM file: holds it, finds the bright disc and the scan's turn, reconstructs, and
//! writes the phase as raw f32 (rows x columns) for a look.
//!
//! cargo run --release -p browse_core --example ssb_check -- <file> <out.f32> [bin]

use std::time::Instant;

use browse_core::fourd::{self, Detector, com, ssb};
use browse_core::layers::Stop;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&args[1]);
    let out = std::path::PathBuf::from(&args[2]);
    let bin: usize = args.get(3).map_or(1, |a| a.parse().unwrap());
    let mic = fourd::microscope(&path);
    println!("microscope: {mic:?}");
    let c = fourd::open(&path).unwrap();
    let t = Instant::now();
    let held = c.hold(bin, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
    println!("held {:?} x {:?} binned {} in {:.1} s", held.scan, held.det, held.bin, t.elapsed().as_secs_f64());
    let b = held.bin as f64;
    let (c0, r0) = fourd::bright_disc(&held.mean, held.det).unwrap();
    let (cx, cy, r) = (c0[0] * b, c0[1] * b, r0 * b);
    println!("disc at ({cx:.1}, {cy:.1}), radius {r:.1} px ({:.3} mrad a pixel)", mic.semi_angle.unwrap_or(0.0) * 1e3 / r);
    let mask = c.mask_binned(held.bin, if c.quad { Some(1) } else { None });
    {
        // The 4D filters' times: centring and binning.
        let disc = Detector::ring(held.det, cx / b, cy / b, 0.0, r / b);
        let t = Instant::now();
        let shift = browse_core::fourd::prep::descan(&held, &disc);
        let (s0, s1) = (shift[0], shift[shift.len() - 1]);
        let t1 = t.elapsed().as_secs_f64();
        let centred = held.shifted(&shift);
        let t2 = t.elapsed().as_secs_f64();
        let binned = centred.binned(2);
        println!("descan {:.2} s (first {s0:.2?}, last {s1:.2?}); centring {:.2} s; binning {:.2} s ({:?})", t1, t2 - t1, t.elapsed().as_secs_f64() - t2, binned.det);
    }
    let disc = Detector::ring(held.det, cx / b, cy / b, 0.0, r / b);
    let cm = com::com(&held, &disc);
    let turn = com::best_turn(&cm.x, &cm.y, held.scan);
    println!("turn {turn:?}");
    let t = Instant::now();
    let prep = ssb::prepare(&held, [cx, cy], r, mask.as_deref(), &Stop::never()).unwrap();
    println!("step one, each disc pixel's scan FFT: {:.3} s", t.elapsed().as_secs_f64());
    // TURNS=31.5m,48.6m,84.5: SSB at each turn (m: mirrored) and the curl it leaves, and an ADF
    // image (1.5 to 4 disc radii), which no turn changes: its lattice directions tell the turns
    // apart. Written as <out>_turn_<deg>[m].f32 and <out>_adf.f32.
    if let Ok(list) = std::env::var("TURNS") {
        let adf = Detector::ring(held.det, cx / b, cy / b, 1.5 * r / b, 4.0 * r / b);
        let img = held.images(&[adf]).remove(0);
        std::fs::write(format!("{}_adf.f32", out.display()), img.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        for t in list.split(',') {
            let (deg, flip) = match t.strip_suffix('m') {
                Some(d) => (d.parse::<f64>().unwrap(), true),
                None => (t.parse::<f64>().unwrap(), false),
            };
            let (a, bb) = com::turned(&cm.x, &cm.y, deg, flip);
            let optics = ssb::Optics {
                wavelength: ssb::wavelength_nm(mic.volts.unwrap_or(80e3)),
                semi_angle: mic.semi_angle.unwrap_or(0.03174),
                step: mic.step_m.map_or(0.0390625, |s| s * 1e9),
                turn: (deg, flip),
                defocus: 0.0,
                astig: (0.0, 0.0),
                trefoil: (0.0, 0.0),
                cs: 0.0,
            };
            let obj = ssb::run(&prep, &optics, &Stop::never()).unwrap();
            let ph: Vec<f32> = obj.iter().map(|v| v.arg()).collect();
            let mean = ph.iter().map(|v| *v as f64).sum::<f64>() / ph.len() as f64;
            let sd = (ph.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / ph.len() as f64).sqrt();
            println!("turn {t}: curl {:.5}, phase spread {sd:.4} rad", com::curl(&a, &bb, held.scan));
            std::fs::write(format!("{}_turn_{t}.f32", out.display()), ph.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
        return;
    }
    {
        let base = ssb::Optics {
            wavelength: ssb::wavelength_nm(mic.volts.unwrap_or(80e3)),
            semi_angle: mic.semi_angle.unwrap_or(0.03174),
            step: mic.step_m.map_or(0.0390625, |s| s * 1e9),
            turn,
            defocus: 0.0,
            astig: (0.0, 0.0),
            trefoil: (0.0, 0.0),
            cs: 0.0,
        };
        let t = Instant::now();
        let g = ssb::guess(&prep, &base, &Stop::never(), &|_| {}).unwrap();
        println!("guess: defocus {:.2} nm, A1 {:.2} nm at {:.1} deg, A2 {:.1} nm at {:.1} deg, Cs {:.2} um, in {:.2} s", g.defocus, g.astig.0, g.astig.1, g.trefoil.0, g.trefoil.1, g.cs * 1e-3, t.elapsed().as_secs_f64());
        let obj = ssb::run(&prep, &g, &Stop::never()).unwrap();
        let phase: Vec<u8> = obj.iter().flat_map(|v| v.arg().to_le_bytes()).collect();
        std::fs::write(format!("{}_guess.f32", out.display()), phase).unwrap();
    }
    for df_nm in [0.0, mic.defocus_m.map_or(0.0, |d| d * 1e9), -mic.defocus_m.map_or(0.0, |d| d * 1e9)] {
        let optics = ssb::Optics {
            wavelength: ssb::wavelength_nm(mic.volts.unwrap_or(80e3)),
            semi_angle: mic.semi_angle.unwrap_or(0.03174),
            step: mic.step_m.map_or(0.0390625, |s| s * 1e9),
            turn,
            defocus: df_nm,
            // The last run with every aberration on, to time the full correction.
            astig: if df_nm < 0.0 { (5.0, 30.0) } else { (0.0, 0.0) },
            trefoil: if df_nm < 0.0 { (50.0, 10.0) } else { (0.0, 0.0) },
            cs: if df_nm < 0.0 { 1000.0 } else { 0.0 },
        };
        let t = Instant::now();
        let obj = ssb::run(&prep, &optics, &Stop::never()).unwrap();
        println!("SSB at {df_nm} nm: {:.2} s", t.elapsed().as_secs_f64());
        let phase: Vec<u8> = obj.iter().flat_map(|v| v.arg().to_le_bytes()).collect();
        let name = format!("{}_{}.f32", out.display(), df_nm as i64);
        std::fs::write(&name, phase).unwrap();
    }
}
