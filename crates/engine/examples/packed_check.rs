//! How small and how fast 4D frames pack in memory (`fourd::packed`), on a real scan.
//! `cargo run --release -p browse_core --example packed_check -- <4D file>`

use std::time::Instant;

use browse_core::fourd::{self, packed::Packer};
use rayon::prelude::*;

fn main() {
    let path = std::env::args().nth(1).expect("a 4D file");
    let cube = fourd::open(std::path::Path::new(&path)).expect("open");
    let n = cube.frames();
    let len = cube.det[0] * cube.det[1];
    println!("{n} frames of {} x {}", cube.det[0], cube.det[1]);
    let raw: Vec<Vec<u8>> = (0..n).into_par_iter().map(|i| cube.frame(i).unwrap().iter().map(|v| *v as u8).collect()).collect();
    let full_scan = 254.0 * 255.0;
    let cores = rayon::current_num_threads();
    for planes in [true, false] {
        let t = Instant::now();
        let mut p = Packer::new().unwrap();
        let packed: Vec<Box<[u8]>> = raw.iter().map(|r| p.pack(r, 1, planes).unwrap()).collect();
        let pack_s = t.elapsed().as_secs_f64();
        let size: usize = packed.iter().map(|b| b.len()).sum();
        let mut out = vec![0u8; len];
        let t = Instant::now();
        for b in &packed {
            p.unpack(b, 1, planes, &mut out).unwrap();
        }
        let one_s = t.elapsed().as_secs_f64();
        // All cores, over a 254 x 255 scan's worth of frames (these frames over and over).
        let big = (full_scan as usize).div_ceil(n) * n;
        let go = |work: &(dyn Fn(&[u8]) -> f32 + Sync)| {
            let t = Instant::now();
            let s: f32 = (0..big).into_par_iter().map_init(|| (Packer::new().unwrap(), vec![0u8; len]), |(p, o), i| {
                p.unpack(&packed[i % n], 1, planes, o).unwrap();
                work(o)
            }).sum();
            std::hint::black_box(s);
            t.elapsed().as_secs_f64() * full_scan / big as f64
        };
        // zstd alone, without the bit planes put back.
        if planes {
            let t = Instant::now();
            let mut d = zstd::bulk::Decompressor::new().unwrap();
            for b in &packed {
                d.decompress_to_buffer(b, &mut out[..]).unwrap();
            }
            println!("  of one core's unpacking, zstd alone: {:.0} MB/s", (n * len) as f64 / 1e6 / t.elapsed().as_secs_f64());
        }
        let only = go(&|o| o[7] as f32);
        let summed = go(&|o| o.iter().map(|v| *v as u32).sum::<u32>() as f32);
        let mb = (n * len) as f64 / 1e6;
        println!(
            "{}: {:.3} of the size ({:.2} GB for the 17 GB scan); one core packs {:.0} MB/s, unpacks {:.0} MB/s; {cores} cores, the 17 GB scan: unpacked in {:.2} s, unpacked and summed {:.2} s",
            if planes { "bit planes + zstd 1" } else { "zstd 1" },
            size as f64 / (n * len) as f64,
            size as f64 / (n * len) as f64 * 17.23,
            mb / pack_s,
            mb / one_s,
            only,
            summed
        );
    }
}
