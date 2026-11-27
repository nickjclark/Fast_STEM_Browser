//! Fit the lattices of a real image and print everything, for checking by eye.
//!
//! cargo run --release -p browse_core --example lattice_check -- <image> [lattices] [ring low nm] [ring high nm]
//!
//! The first lattice starts from the strongest spot in a ring of spacings (default 0.25 to
//! 0.30 nm). A second one starts from the second-order spots beside the first lattice's own. The
//! image is only read. An online-only file is refused before it is opened.

use std::path::PathBuf;
use std::time::Instant;

use browse_core::lattice::*;
use browse_core::layers::Stop;
use browse_core::layers::fft_view::{Padding, Window};
use browse_core::measure::Scale;
use browse_core::metadata::{self, MetaError};
use browse_core::reader;

/// Bulk WS2, for comparison only. The calibration is not changed.
const BULK_WS2_A: f64 = 0.3153;

fn show(name: &str, f: &LatticeFit) {
    let c = &f.cell;
    println!("--- {name}: {:?}{}", f.kind, if f.constrained { ", held to perfect symmetry" } else { "" });
    println!("  a = {:.5} +/- {:.5}  b = {:.5} +/- {:.5} {}   gamma = {:.3} +/- {:.3} deg", c.a, c.a_err, c.b, c.b_err, f.unit, c.gamma_deg, c.gamma_err);
    println!("  orientation {:.3} +/- {:.3} deg (modulo {})", f.orientation_deg, f.orientation_err, f.kind.symmetry_deg());
    if let Some(p) = &f.departure {
        println!(
            "  departure from a perfect hexagon: {:.3} +/- {:.3} %, long axis {:.1} deg, |g2|/|g1| {:.5}, g1-g2 angle {:.3} deg, rms if perfect {:.3} FFT px",
            p.anisotropy_percent, p.anisotropy_err, p.axis_deg, p.length_ratio, p.angle_deg, p.rms_px_if_perfect
        );
    }
    if let Some(p) = &f.departure {
        println!("  equal-area a = {:.5} +/- {:.5} nm, {:+.2} % against bulk WS2 ({BULK_WS2_A} nm)", p.equal_area_a, p.equal_area_a_err, (p.equal_area_a / BULK_WS2_A - 1.0) * 100.0);
    }
    let q = &f.quality;
    println!("  quality {:?}: {} used of {} predicted ({} up to the highest order found), rms {:.3} FFT px = {:.1}% of a spot half-width", q.verdict, q.used, q.predicted, q.predicted_to_highest, q.rms_px, q.rms_of_spot * 100.0);
    for n in &q.notes {
        println!("    note: {n}");
    }
    println!("  fitted a compared with bulk WS2 ({BULK_WS2_A} nm): {:+.2} % (a), {:+.2} % (b)", (c.a / BULK_WS2_A - 1.0) * 100.0, (c.b / BULK_WS2_A - 1.0) * 100.0);
    println!("   h  k      d (nm)  strength  residual(px)  status");
    for r in f.reflections.iter().filter(|r| r.status != SpotStatus::NotFound) {
        println!("  {:2} {:2}  {:9.5}  {:9.1}  {:9.3}     {:?}{}", r.h, r.k, r.d, r.strength, r.residual_px.unwrap_or(f64::NAN), r.status, if r.shared_with.is_empty() { String::new() } else { format!(" with {:?}", r.shared_with) });
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().map(PathBuf::from) else {
        eprintln!("usage: lattice_check <image> [lattices] [ring low nm] [ring high nm]");
        std::process::exit(2);
    };
    let want: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2);
    let low: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.25);
    let high: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.30);
    // Refuses an online-only file without opening it.
    let meta = match metadata::read(&path) {
        Ok(m) => m,
        Err(MetaError::OnlineOnly) => {
            eprintln!("the file is online-only: not opened");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let first = meta.images.first().expect("an image");
    let [sx, sy] = first.pixel_size.expect("a calibrated image");
    let unit = first.unit.clone().unwrap_or_default();
    println!("{}: {} x {} px, pixel {sx:.6} x {sy:.6} {unit}", path.file_name().unwrap().to_string_lossy(), first.width, first.height);
    let im = reader::open(&path, 0).expect("readable");
    let data = im.frame().expect("pixels");
    let scale = Scale { x: sx, y: sy, unit };

    for (window, padding) in [(Window::Hann, Padding::Double), (Window::Hann, Padding::Quadruple), (Window::Blackman, Padding::Double)] {
        let t = Instant::now();
        let map = FftMap::from_image(&data, im.w, im.h, &scale, FftOptions { window, padding }, &Stop::never()).expect("fft");
        let fft_ms = t.elapsed().as_secs_f64() * 1e3;
        let peaks = map.strongest(1.0 / high, 1.0 / low, 24);
        if window == Window::Hann && padding == Padding::Double {
            println!("strongest spots between {low} and {high} nm:");
            for p in peaks.iter().take(12) {
                println!("  d = {:.4} nm, direction {:.2} deg (modulo 60: {:.2}), {:.0} x background", p.d, p.angle_deg, p.angle_deg.rem_euclid(60.0), p.ratio);
            }
        }
        // Lattice 1 from the strongest first-order spot. A second lattice from the two second-order
        // spots that sit beside lattice 1's own (2 -1) and (1 1) and are not on them.
        let first = Seed::new(LatticeKind::Hexagonal, vec![peaks[0].freq]);
        let mut list = vec![first.clone()];
        if want > 1 {
            if let Ok(l1) = fit_lattice(&map, &first, &FitOptions::default()) {
                let g = [l1.g1, l1.g2];
                let at = |h: f64, k: f64| [h * g[0][0] + k * g[1][0], h * g[0][1] + k * g[1][1]];
                let ring = map.strongest(1.0 / 0.175, 1.0 / 0.145, 60);
                // Partners of lattice 1's spots, turned the same way round for both. Anything nearer
                // than 2% of the spot's frequency can't be measured apart from it.
                let beside = |t: [f64; 2], turn: f64| {
                    let size = t[0].hypot(t[1]);
                    let mut best: Option<(f64, [f64; 2])> = None;
                    for p in &ring {
                        for v in [p.freq, [-p.freq[0], -p.freq[1]]] {
                            let r = (v[0] - t[0]).hypot(v[1] - t[1]) / size;
                            let way = t[0] * v[1] - t[1] * v[0];
                            if r > 0.02 && r < 0.06 && way * turn > 0.0 && best.is_none_or(|b| p.ratio > b.0) {
                                best = Some((p.ratio, v));
                            }
                        }
                    }
                    best
                };
                let (t1, t2) = (at(2.0, -1.0), at(1.0, 1.0));
                let pick = [1.0, -1.0]
                    .into_iter()
                    .filter_map(|turn| Some((beside(t1, turn)?, beside(t2, turn)?)))
                    .max_by(|a, b| (a.0.0 + a.1.0).total_cmp(&(b.0.0 + b.1.0)));
                if let Some(((_, p), (_, q))) = pick {
                    list.push(Seed::indexed(LatticeKind::Hexagonal, (p, (2, -1)), (q, (1, 1))));
                }
            }
        }
        let t = Instant::now();
        let free = fit_lattices(&map, &list, &FitOptions::default());
        let fit_ms = t.elapsed().as_secs_f64() * 1e3;
        println!("\n===== {} window, padding {}: FFT {fft_ms:.0} ms, fit {fit_ms:.0} ms", window.name(), padding.name());
        for (i, f) in free.fits.iter().enumerate() {
            match f {
                Ok(x) if window == Window::Hann && padding == Padding::Double => show(&format!("lattice {}", i + 1), x),
                Ok(x) => println!("  lattice {}: a {:.5} b {:.5} gamma {:.3}, equal-area a {:.5}, {} spots, rms {:.3} px, {:?}", i + 1, x.cell.a, x.cell.b, x.cell.gamma_deg, x.departure.map_or(f64::NAN, |p| p.equal_area_a), x.quality.used, x.quality.rms_px, x.quality.verdict),
                Err(e) => println!("  lattice {}: NO FIT: {} ({} found, {} needed)", i + 1, e.reason, e.accepted, e.needed),
            }
        }
        for (i, j, t) in &free.twists {
            println!("  twist between lattices {} and {}: {:.3} +/- {:.3} deg (signed {:+.3}, modulo {}), {:?}", i + 1, j + 1, t.angle_deg, t.err_deg, t.signed_deg, t.period_deg, t.verdict);
        }
        let held = fit_lattices(&map, &list, &FitOptions { constrain: true, ..Default::default() });
        for (i, f) in held.fits.iter().enumerate() {
            if let Ok(x) = f {
                println!("  held to perfect hexagon, lattice {}: a = {:.5} +/- {:.5} nm ({:+.2} % against bulk), rms {:.3} px, {:?}", i + 1, x.cell.a, x.cell.a_err, (x.cell.a / BULK_WS2_A - 1.0) * 100.0, x.quality.rms_px, x.quality.verdict);
            }
        }
        for (i, j, t) in &held.twists {
            println!("  twist, perfect hexagons, {} and {}: {:.3} +/- {:.3} deg", i + 1, j + 1, t.angle_deg, t.err_deg);
        }
    }
}
