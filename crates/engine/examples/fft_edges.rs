//! Crop test for the FFT filters' edges, on real images. Each image is filtered whole and as a
//! central crop. Well inside the whole image there are no edge effects, so the difference shows
//! what the crop's edges lost. Also times each filter on a 4096 px image.
//!   cargo run --release -p browse_core --example fft_edges -- <image file> [<image file> ...]

use std::path::Path;
use std::time::Instant;

use browse_core::layers::dsp;
use browse_core::layers::{Stop, spectral};

fn filtered(kind: &str, a: &[f32], w: usize, h: usize) -> Vec<f32> {
    let st = Stop::never();
    match kind {
        "ABSF" => spectral::absf(a, w, h, 1.0, &st).unwrap(),
        _ => spectral::wiener(a, w, h, 1.0, &st).unwrap(),
    }
}

/// RMS difference within 3 px of the edge, 8 to 32 px in, and from 48 px in.
fn bands(a: &[f32], b: &[f32], n: usize, scale: f32) -> [f64; 3] {
    let (mut sum, mut cnt) = ([0f64; 3], [0f64; 3]);
    for y in 0..n {
        for x in 0..n {
            let d = x.min(y).min(n - 1 - x).min(n - 1 - y);
            let band = match d {
                0..=2 => 0,
                8..=31 => 1,
                48.. => 2,
                _ => continue,
            };
            let e = ((a[y * n + x] - b[y * n + x]) / scale) as f64;
            sum[band] += e * e;
            cnt[band] += 1.0;
        }
    }
    [0, 1, 2].map(|i| (sum[i] / cnt[i]).sqrt())
}

fn main() {
    println!("{:<24} {:<7} {:>7} {:>7} {:>7}", "image", "filter", "edge", "8-32px", "middle");
    let mut largest: Option<(Vec<f32>, usize)> = None;
    for file in std::env::args().skip(1) {
        let path = Path::new(&file);
        // Never open a file that is only in the cloud.
        let listed = browse_core::listing::list(path.parent().unwrap(), false);
        let entry = listed.files.iter().find(|e| e.path == path).expect("file not listed");
        assert!(!entry.online, "online-only file: not opening it");
        let im = browse_core::reader::open(path, 0).unwrap();
        let full = im.frame().unwrap();
        let n = im.w.min(im.h).min(1024);
        let a = dsp::crop(&full, im.w, (im.w - n) / 2, (im.h - n) / 2, n, n);
        if largest.as_ref().is_none_or(|l| l.1 < im.w.min(im.h)) {
            let s = im.w.min(im.h);
            largest = Some((dsp::crop(&full, im.w, (im.w - s) / 2, (im.h - s) / 2, s, s), s));
        }
        let (c, m) = (n / 4, n / 2);
        let crop = dsp::crop(&a, n, c, c, m, m);
        let mut sorted = a.clone();
        sorted.sort_by(f32::total_cmp);
        let scale = sorted[n * n * 99 / 100] - sorted[n * n / 100];
        let name: String = path.file_stem().unwrap().to_string_lossy().chars().take(24).collect();
        for kind in ["ABSF", "Wiener"] {
            let whole = dsp::crop(&filtered(kind, &a, n, n), n, c, c, m, m);
            let o = filtered(kind, &crop, m, m);
            let [e, b, i] = bands(&o, &whole, m, scale);
            println!("{name:<24} {kind:<7} {e:7.4} {b:7.4} {i:7.4}");
        }
    }
    let Some((a, n)) = largest else { return };
    // A 4096 px test image: the largest one, reflected to fill.
    let big: Vec<f32> = (0..4096usize)
        .flat_map(|y| {
            let (a, yy) = (&a, if y % (2 * n) < n { y % (2 * n) } else { 2 * n - 1 - y % (2 * n) });
            (0..4096usize).map(move |x| {
                let xx = if x % (2 * n) < n { x % (2 * n) } else { 2 * n - 1 - x % (2 * n) };
                a[yy * n + xx]
            })
        })
        .collect();
    for kind in ["ABSF", "Wiener"] {
        let t = Instant::now();
        let _ = filtered(kind, &big, 4096, 4096);
        println!("4096 px {kind}: {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    }
}
