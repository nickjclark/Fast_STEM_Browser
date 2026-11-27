//! List everything a file records for each image, as the Info section's full view shows it.
//!
//! cargo run --release -p browse_core --example all_tags -- <file> [how many to print]

use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().map(PathBuf::from) else {
        eprintln!("usage: all_tags <file> [how many to print]");
        std::process::exit(2);
    };
    let show: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let t = Instant::now();
    match browse_core::metadata::all_tags(&path) {
        Ok(images) => {
            println!("{} image(s) in {:.1} ms", images.len(), t.elapsed().as_secs_f64() * 1e3);
            for (i, tags) in images.iter().enumerate() {
                println!("image {i}: {} values", tags.len());
                for (k, v) in tags.iter().take(show) {
                    println!("  {k} = {v}");
                }
            }
        }
        Err(e) => println!("error: {e}"),
    }
}
