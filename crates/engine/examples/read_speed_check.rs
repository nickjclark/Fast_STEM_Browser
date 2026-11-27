//! How fast a large file can be read on all cores: through a memory map (touching each page),
//! and through one file handle per core in large blocks. For choosing how 4D-STEM files are read.
//!
//! cargo run --release -p browse_core --example read_speed_check -- <file>

use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use rayon::prelude::*;

fn main() {
    let path = std::env::args().nth(1).expect("a large file");
    let len = std::fs::metadata(&path).unwrap().len() as usize;
    let gb = len as f64 / 1e9;
    // Through the map: every core sums one byte of each 4 KB page of its share.
    let f = std::fs::File::open(&path).unwrap();
    let map = unsafe { memmap2::Mmap::map(&f) }.unwrap();
    let t = Instant::now();
    let s: u64 = map.par_chunks(16 << 20).map(|c| c.iter().step_by(4096).map(|v| *v as u64).sum::<u64>()).sum();
    let secs = t.elapsed().as_secs_f64();
    println!("map, touching pages: {secs:.2} s, {:.1} GB/s ({s})", gb / secs);
    let t = Instant::now();
    let s: u64 = map.par_chunks(16 << 20).map(|c| c.iter().map(|v| *v as u64).sum::<u64>()).sum();
    let secs = t.elapsed().as_secs_f64();
    println!("map, reading every byte (pages now mapped): {secs:.2} s, {:.1} GB/s ({s})", gb / secs);
    drop(map);
    // Through file handles: one per block of 16 MB, read whole.
    let t = Instant::now();
    let blocks = len.div_ceil(16 << 20);
    let s: u64 = (0..blocks)
        .into_par_iter()
        .map_init(
            || (std::fs::File::open(&path).unwrap(), vec![0u8; 16 << 20]),
            |(f, buf), b| {
                let start = b * (16 << 20);
                let n = (len - start).min(16 << 20);
                f.seek(SeekFrom::Start(start as u64)).unwrap();
                f.read_exact(&mut buf[..n]).unwrap();
                buf[..n].iter().step_by(4096).map(|v| *v as u64).sum::<u64>()
            },
        )
        .sum();
    let secs = t.elapsed().as_secs_f64();
    println!("handles, 16 MB reads: {secs:.2} s, {:.1} GB/s ({s})", gb / secs);
    // A fresh 16 GB of memory written once, as holding does.
    let t = Instant::now();
    let mut out = vec![0u8; len];
    out.par_chunks_mut(16 << 20).for_each(|c| c.fill(1));
    let secs = t.elapsed().as_secs_f64();
    println!("fresh memory, written once: {secs:.2} s, {:.1} GB/s", gb / secs);
}
