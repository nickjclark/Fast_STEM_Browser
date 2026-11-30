//! Print what the readers see in each file (for checking against HyperSpy / browser_speed):
//!   cargo run --release -p browse_core --example info -- <file>...
/// Memory from mimalloc on Windows, as the viewer (see `browse_core::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    browse_core::tune_memory();
    let mut frame: Option<usize> = None;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        if a == "--frame" {
            frame = it.next().and_then(|v| v.parse().ok());
            continue;
        }
        if a == "--uncached" {
            browse_core::reader::set_uncached(true);
            continue;
        }
        let p = std::path::Path::new(&a);
        let name = p.file_name().unwrap().to_string_lossy();
        let t_open = std::time::Instant::now();
        match browse_core::reader::open(p, 0) {
            Ok(im) => {
                println!("{name}: opened in {:.1} ms{}", t_open.elapsed().as_secs_f64() * 1e3, if im.read_at_open() { ", every pixel read then" } else { "" });
                let t = std::time::Instant::now();
                let f = im.frame().unwrap();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if let Some(k) = frame {
                    let t = std::time::Instant::now();
                    let all = im.frames_up_to(k + 1).unwrap();
                    let p = &all[k * im.w * im.h..(k + 1) * im.w * im.h];
                    let m = p.iter().map(|&x| x as f64).sum::<f64>() / p.len() as f64;
                    println!("{name}: frame {k} mean {m:.6} first {:?} ({} frames read in {:.0} ms)", &p[..4], k + 1, t.elapsed().as_secs_f64() * 1e3);
                }
                println!("{name}: timing {:?}", im.timing);
                let mean = f.iter().map(|&x| x as f64).sum::<f64>() / f.len() as f64;
                println!(
                    "{name}: {}x{} frames {} {} scale {:?} {} channels {:?} mean {mean:.6} first {:?} row100 {:?} read {ms:.1} ms",
                    im.w, im.h, im.frames, im.px.name(), im.scale, im.unit, im.channels, &f[..4.min(f.len())], f.get(100 * im.w..100 * im.w + 4)
                );
            }
            Err(e) => println!("{name}: error {e}"),
        }
    }
}
