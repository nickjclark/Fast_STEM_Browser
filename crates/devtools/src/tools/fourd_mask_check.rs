//! The mask each 4D file gets as the viewer reads it: whether it is a Quad, the file's own mask,
//! the cross found (and where), hot and blinking pixels, and what finding them and healing cost.
//! No window.
//!
//! cargo run --release -p fsb_devtools -- fourd_mask_check <file> [<file> ...]

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use fsb_engine::fourd::mask::{self, Fill, MaskSettings};
use fsb_engine::filters::Stop;
use fsb_engine::graph::{FileId, Files, OnDisk, Read};

fn secs(t: Instant) -> String {
    format!("{:.2} s", t.elapsed().as_secs_f64())
}

pub fn main() {
    let args: Vec<String> = crate::args().collect();
    for (k, path) in args.iter().skip(1).enumerate() {
        let path = std::path::PathBuf::from(path);
        println!("== {}", path.display());
        let cube = match fsb_engine::fourd::open(&path) {
            Ok(c) => c,
            Err(e) => {
                println!("can't open: {e}");
                continue;
            }
        };
        println!("scan {:?}, patterns {:?}, {:?}, Quad {}, file's own mask {}", cube.scan, cube.det, cube.px, cube.quad, cube.mask.as_ref().map_or("none".to_string(), |m| format!("{} pixels", m.iter().filter(|v| **v).count())));
        let file = FileId { key: k as u64 + 1, path: path.clone(), version: 0 };
        // Without blinking pixels first, to time holding apart from finding them.
        let mut disk = OnDisk::new();
        disk.set_mask(&path, MaskSettings { blinking: false, ..MaskSettings::default() });
        let t = Instant::now();
        let scan = match disk.scan(&file, "4D scan", &Read::new(Arc::new(AtomicBool::new(false)), cube.frames())) {
            Ok(s) => s,
            Err(e) => {
                println!("can't read: {e}");
                continue;
            }
        };
        println!("held {:?} binned {}, full-size copy {}: {}", scan.held.det, scan.held.bin, scan.full.as_ref().map_or("none".to_string(), |f| format!("{:?} {}", f.det, if f.full_from_file() == Some(true) { "read from the file" } else { "packed" })), secs(t));
        let finest = scan.full.as_ref().unwrap_or(&scan.held);
        let t = Instant::now();
        let found = mask::find_cross(&finest.mean, finest.det, finest.bin);
        println!("cross found {found:?} ({}); used {:?}", secs(t), scan.cross);
        let t = Instant::now();
        let most = mask::pixel_max(finest, &Stop::never()).unwrap();
        println!("largest value of each pixel over the scan: {}", secs(t));
        let already = scan.marks.as_ref().and_then(|m| m.on(finest.det, finest.bin)).unwrap_or_else(|| vec![false; most.len()]);
        let t = Instant::now();
        let blink = mask::blinking(&most, finest.det, &already);
        println!("blinking pixels {} ({})", blink.iter().filter(|v| **v).count(), secs(t));
        // The pixels that stand out most from their neighbours' largest values, for judging the limit.
        let [h, w] = finest.det;
        let mut sorted: Vec<f32> = most.iter().zip(&already).filter(|(_, a)| !**a).map(|(v, _)| *v).collect();
        let k = sorted.len() / 2;
        let typical = *sorted.select_nth_unstable_by(k, f32::total_cmp).1;
        let mut top: Vec<(f32, usize, f32, f32)> = (0..h * w).filter(|i| !already[*i]).filter_map(|i| {
            let (y, x) = (i / w, i % w);
            let mut nb: Vec<f32> = Vec::new();
            for dy in -2i64..=2 { for dx in -2i64..=2 {
                let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                if (dy, dx) != (0, 0) && (0..h as i64).contains(&yy) && (0..w as i64).contains(&xx) && !already[yy as usize * w + xx as usize] { nb.push(most[yy as usize * w + xx as usize]); }
            } }
            if nb.len() < 8 { return None; }
            nb.sort_by(|a, b| b.total_cmp(a));
            Some((most[i] / (3.0 * nb[3] + 3.0 * typical), i, most[i], nb[3]))
        }).collect();
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("typical largest value {typical}; most apart (share of the limit, pixel, largest, neighbours'): {:?}", &top[..5.min(top.len())]);
        let mut disk = OnDisk::new();
        disk.set_mask(&path, MaskSettings::default());
        let t = Instant::now();
        let all = disk.scan(&file, "4D scan", &Read::new(Arc::new(AtomicBool::new(false)), cube.frames())).unwrap();
        println!("read again with the defaults (blinking on, largest values kept): {}", secs(t));
        let c = all.marks.as_ref().map_or([0; 4], |m| m.counts());
        println!("left out: file {}, cross {}, hot {}, blinking {}", c[0], c[1], c[2], c[3]);
        // Healing, as the 4D filters box does it.
        if let Some(m) = all.left_out.as_ref().filter(|m| m.iter().any(|v| *v)) {
            let t = Instant::now();
            let fill = Arc::new(Fill::of(m, all.held.det));
            let plan = secs(t);
            let t = Instant::now();
            let h = all.held.healed_while(&fill, &Stop::never()).unwrap();
            println!("heal the held patterns: plan {plan}, copy {} ({:.2} GB more)", secs(t), h.held_bytes() as f64 / 1e9);
            drop(h);
            if all.held.in_memory() {
                let t = Instant::now();
                let mut b = all.held.binned_while(2, &Stop::never()).unwrap();
                let binned = secs(t);
                let t = Instant::now();
                b.heal_made_from(&all.held, &fill, None, 2, &Stop::never()).unwrap();
                println!("binned 2 x 2 {binned}, then healed in the binned copy {} ({:.2} GB, the binned copy)", secs(t), b.held_bytes() as f64 / 1e9);
            }
            if let Some(f) = &all.full {
                let fm = all.left_out_full.as_ref().unwrap();
                let fill = Arc::new(Fill::of(fm, f.det));
                let h = f.healed_while(&fill, &Stop::never()).unwrap();
                let ring: Vec<(u32, f32)> = (0..(f.det[0] * f.det[1]) as u32).step_by(7).map(|p| (p, 1.0)).collect();
                let t = Instant::now();
                let _ = h.images_while(&[&ring], &Stop::never());
                let healed = secs(t);
                let t = Instant::now();
                let _ = f.images_while(&[&ring], &Stop::never());
                println!("full-size, a pass over every frame: healed as read {healed}, as it is {}", secs(t));
            }
        }
    }
}
