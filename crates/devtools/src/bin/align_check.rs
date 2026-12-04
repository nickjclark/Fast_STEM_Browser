//! The shift between two images (`fsb_engine::align::shift_between`) tried on real files: a
//! known shift of one image, with and without noise; a HAADF and the BF of one scan, with the BF
//! inverted first and not; two HAADF images of one file; frames of a series; and a small image
//! inside a larger one. Prints one line a number with its limit. A missing file skips its case.
//! The files are only read.
//!
//! cargo run --release -p fsb_devtools --bin align_check -- <folder with velox, dm and spectrum folders>

use std::path::{Path, PathBuf};

use fsb_engine::align::{Refine, Settings, Shift, moved, shift_between_with};
use fsb_engine::filters::Plane;
use fsb_engine::reader;

fn read(path: &Path, channel: usize, frame: usize) -> Option<Plane> {
    let im = reader::open(path, channel).ok()?;
    let data = if im.frames > 1 || frame > 0 { im.frames_range(frame, 1).ok()? } else { im.frame().ok()? };
    Some(Plane::new(im.w, im.h, data))
}

/// The channel of `path` whose name is exactly `name`.
fn channel_of(path: &Path, name: &str) -> Option<usize> {
    reader::open(path, 0).ok()?.channels.iter().position(|c| c == name)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * self.next().max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()
    }
    fn poisson(&mut self, lambda: f64) -> f64 {
        if lambda > 30.0 {
            return (lambda + lambda.sqrt() * self.normal()).round().max(0.0);
        }
        let (l, mut k, mut p) = ((-lambda).exp(), 0.0, 1.0);
        loop {
            p *= self.next();
            if p <= l {
                return k;
            }
            k += 1.0;
        }
    }
}

/// The ways tried: the phase only with a parabola (the plain function), the phase only with the
/// sinc shape, a half whitening, and the plain cross-correlation.
const WAYS: [(&str, Settings); 4] = [
    ("phase, parabola", Settings { whiten: 1.0, refine: Refine::Parabola }),
    ("phase, sinc", Settings { whiten: 1.0, refine: Refine::Sinc }),
    ("half, sinc", Settings { whiten: 0.5, refine: Refine::Sinc }),
    ("plain, sinc", Settings { whiten: 0.0, refine: Refine::Sinc }),
];

/// `f` and `m` by every way, one line each.
fn all(case: &str, what: &str, f: &Plane, m: &Plane, expect: Option<(f64, f64)>, limit: f64) {
    for (name, how) in WAYS {
        line(case, &format!("{what} [{name}]"), shift_between_with(f, m, how), expect, limit);
    }
}

fn line(case: &str, what: &str, s: Shift, expect: Option<(f64, f64)>, limit: f64) {
    let sign = if s.inverted { "negative" } else { "positive" };
    match expect {
        Some((ex, ey)) => {
            let err = ((s.dx - ex).powi(2) + (s.dy - ey).powi(2)).sqrt();
            println!("{case:4} {what:62} found ({:+8.3}, {:+8.3}) expected ({ex:+8.3}, {ey:+8.3}) off {err:6.3} px, limit {limit} {}  strength {:8.1}  {sign} peak", s.dx, s.dy, if err <= limit { "PASS" } else { "FAIL" }, s.strength);
        }
        None => println!("{case:4} {what:62} found ({:+8.3}, {:+8.3})  strength {:8.1}  {sign} peak", s.dx, s.dy, s.strength),
    }
}

fn main() {
    let Some(root) = std::env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: align_check <folder with velox, dm and spectrum folders>");
        std::process::exit(2);
    };
    let path = |p: &str| root.join(p);
    let skip = |case: &str, p: &PathBuf| println!("{case:4} skipped: {} is not there or not readable", p.display());

    // 1 and 2: a real image against itself moved by a known amount. Moving is Fixed with its
    // content moved by m, so the shift to put it back is minus m.
    let p = path("velox/STEM HAADF 3.30 Mx 1430.emd");
    match read(&p, 0, 0) {
        None => skip("1-2", &p),
        Some(fixed) => {
            let mut rng = Rng(0x1234_5678_9ABC_DEF1);
            for (mx, my) in [(3.0, -5.0), (10.5, 2.25), (40.0, -17.0)] {
                let moved_data = moved(&fixed, mx, my);
                let clean = Plane::new(fixed.w, fixed.h, moved_data.clone());
                all("1", &format!("1430 moved by ({mx}, {my})"), &fixed, &clean, Some((-mx, -my)), 0.1);
                // A tenth of the counts, Poisson, on the moved one.
                let noisy: Vec<f32> = moved_data.iter().map(|&v| (rng.poisson(v.max(0.0) as f64 * 0.1) * 10.0) as f32).collect();
                all("2", &format!("1430 moved by ({mx}, {my}), Poisson at a tenth"), &fixed, &Plane::new(fixed.w, fixed.h, noisy), Some((-mx, -my)), 0.3);
            }
        }
    }

    // 3: HAADF and BF of one scan.
    let (ph, pb) = (path("dm/4MX_HAADF_0006.dm3"), path("dm/4MX_BF_0006.dm3"));
    match (read(&ph, 0, 0), read(&pb, 0, 0)) {
        (Some(h), Some(b)) => {
            all("3", "HAADF against BF", &h, &b, Some((0.0, 0.0)), 0.5);
            let top = b.data.iter().copied().fold(f32::MIN, f32::max);
            let inv = Plane::new(b.w, b.h, b.data.iter().map(|v| top - v).collect());
            all("3", "HAADF against BF inverted first", &h, &inv, Some((0.0, 0.0)), 0.5);
            // The four quarters of the scan, each against its own: is the offset the same everywhere?
            let q = |p: &Plane, i: usize| {
                let (x0, y0) = ((i % 2) * p.w / 2, (i / 2) * p.h / 2);
                Plane::new(p.w / 2, p.h / 2, (0..p.h / 2).flat_map(|y| p.data[(y0 + y) * p.w + x0..(y0 + y) * p.w + x0 + p.w / 2].iter().copied()).collect::<Vec<f32>>())
            };
            for i in 0..4 {
                line("3", &format!("quarter {i} of each [phase, sinc]"), shift_between_with(&q(&h, i), &q(&b, i), WAYS[1].1), None, 0.0);
            }
        }
        _ => skip("3", &ph),
    }

    // 4: the two HAADF images of one spectrum-image file.
    let p = path("spectrum/SI HAADF 13.0 Mx 1436.emd");
    match (channel_of(&p, "Ref HAADF"), channel_of(&p, "HAADF")) {
        (Some(a), Some(b)) => {
            let (fa, fb) = (read(&p, a, 0).unwrap(), read(&p, b, 0).unwrap());
            all("4", "1436: Ref HAADF (fixed), HAADF (moving)", &fa, &fb, None, 0.0);
        }
        _ => skip("4", &p),
    }

    // 5: frames of the 13-frame series.
    let p = path("velox/SI HAADF 13.0 Mx 1438 0001.emd");
    match channel_of(&p, "HAADF") {
        Some(c) if reader::open(&p, c).map(|i| i.frames >= 13).unwrap_or(false) => {
            let fr = |i: usize| read(&p, c, i - 1).unwrap();
            for (name, how) in WAYS {
                let d = |a: usize, b: usize| shift_between_with(&fr(a), &fr(b), how);
                let (s12, s27, s713, s17, s113) = (d(1, 2), d(2, 7), d(7, 13), d(1, 7), d(1, 13));
                line("5", &format!("1438 frame 1 (fixed), 2 (moving) [{name}]"), s12, None, 0.0);
                line("5", &format!("1438 frame 1, 7 [{name}]"), s17, None, 0.0);
                line("5", &format!("1438 frame 1, 13 [{name}]"), s113, None, 0.0);
                line("5", &format!("1438 frame 2, 7 (a step) [{name}]"), s27, None, 0.0);
                line("5", &format!("1438 frame 7, 13 (a step) [{name}]"), s713, None, 0.0);
                let sum = (s12.dx + s27.dx + s713.dx, s12.dy + s27.dy + s713.dy);
                let err = ((s113.dx - sum.0).powi(2) + (s113.dy - sum.1).powi(2)).sqrt();
                println!("5    [{name}] 1 to 13 ({:+.3}, {:+.3}) against the steps 1-2, 2-7, 7-13 added ({:+.3}, {:+.3}): off {err:.3} px, limit 0.5 {}", s113.dx, s113.dy, sum.0, sum.1, if err <= 0.5 { "PASS" } else { "FAIL" });
            }
        }
        _ => skip("5", &p),
    }

    // 6: the 100 x 100 DF image inside the 128 x 128 one. Its scan area, from the file, is pixels
    // 27 to 127 across and 28 to 128 down; the middle placement is at 14, so the shift is (13, 14).
    let p = path("spectrum/SI DF 18.5 Mx 1651.emd");
    match (channel_of(&p, "Ref DF-S"), channel_of(&p, "DF-S")) {
        (Some(big), Some(small)) => {
            let (f, m) = (read(&p, big, 0).unwrap(), read(&p, small, 0).unwrap());
            println!("6    sizes: fixed {} x {}, moving {} x {}", f.w, f.h, m.w, m.h);
            let (ex, ey) = ((27.0 - ((f.w - m.w) / 2) as f64), (28.0 - ((f.h - m.h) / 2) as f64));
            all("6", "1651: DF-S 100 x 100 in Ref DF-S 128 x 128", &f, &m, Some((ex, ey)), 0.5);
        }
        _ => skip("6", &p),
    }

    // Pairs that do not match, for the strength a non-match gives: different samples.
    let pairs = [("velox/STEM HAADF 3.30 Mx 1430.emd", "velox/STEM HAADF 6.50 Mx 1320.emd"), ("dm/4MX_HAADF_0006.dm3", "dm/8MX_HAADF_0022.dm3"), ("dm/HAADF_0306.dm4", "dm/HAADF_0343.dm4"), ("velox/STEM HAADF 6.50 Mx 1320.emd", "dm/4MX_HAADF_0006.dm3")];
    for (a, b) in pairs {
        match (read(&path(a), 0, 0), read(&path(b), 0, 0)) {
            (Some(fa), Some(fb)) => all("N", &format!("{} against {}", a.rsplit('/').next().unwrap(), b.rsplit('/').next().unwrap()), &fa, &fb, None, 0.0),
            _ => skip("N", &path(a)),
        }
    }
}
