//! Read the key facts of every image file in a folder, without pixel data, and time it.
//!
//! cargo run --release -p browse_core --example meta_scan -- <folder> [max files] [max seconds] [output.tsv]
//!
//! Files that are online-only are counted and never opened.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use browse_core::listing;
use browse_core::metadata::{self, MetaError};

fn opt<T: std::fmt::Display>(v: &Option<T>) -> String {
    v.as_ref().map_or("-".to_string(), |x| x.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(dir) = args.first().map(PathBuf::from) else {
        eprintln!("usage: meta_scan <folder> [max files] [max seconds] [output.tsv]");
        std::process::exit(2);
    };
    let max_files: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let max_s: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(45.0);
    let mut out = args.get(3).map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("output file")));
    let t0 = Instant::now();
    let found = listing::list(&dir, true);
    let list_s = t0.elapsed().as_secs_f64();
    let (mut times, mut online, mut failed) = (Vec::new(), 0usize, Vec::new());
    let mut bytes = 0u64;
    let t1 = Instant::now();
    for e in found.files.iter().take(max_files) {
        if t1.elapsed().as_secs_f64() > max_s {
            println!("stopped at the {max_s} s limit");
            break;
        }
        let t = Instant::now();
        let r = metadata::read(&e.path);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        match r {
            Ok(m) => {
                times.push(ms);
                bytes += e.size;
                if let Some(o) = out.as_mut() {
                    let a = m.acquired.as_ref();
                    for (k, im) in m.images.iter().enumerate() {
                        let [px, py] = im.pixel_size.map_or([f64::NAN; 2], |p| p);
                        writeln!(
                            o,
                            "{}\t{k}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                            e.path.display(), m.format, im.width, im.height, im.frames, px, py,
                            opt(&im.unit), opt(&im.detector), opt(&im.name), opt(&im.dwell_s), opt(&m.magnification), opt(&m.voltage_v),
                            a.and_then(|x| x.date.clone()).unwrap_or("-".into()),
                            a.and_then(|x| x.time.clone()).unwrap_or("-".into()),
                            a.map_or("-".to_string(), |x| format!("{:?}", x.clock)),
                            a.and_then(|x| x.epoch_s).map_or("-".to_string(), |x| x.to_string()),
                        )
                        .unwrap();
                    }
                }
            }
            Err(MetaError::OnlineOnly) => online += 1,
            Err(x) => failed.push((e.name.clone(), x.to_string())),
        }
    }
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times.get(((times.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(f64::NAN);
    println!("listing: {} files in {:.0} ms", found.files.len(), list_s * 1e3);
    println!("read {} files ({:.2} GB of images), online-only skipped {online}, failed {}", times.len(), bytes as f64 / 1e9, failed.len());
    println!("per file: median {:.2} ms, 95% {:.2} ms, slowest {:.2} ms, total {:.2} s", at(0.5), at(0.95), at(1.0), times.iter().sum::<f64>() / 1e3);
    for (n, x) in failed.iter().take(10) {
        println!("  failed: {n}: {x}");
    }
}
