//! Saves real files through the same code as the viewer's File menu, for `verify/save/check_save.py`:
//!   export_check <image file> <out.hspy> original|processed [all] [tiff|tiff32|tiff16|png] [cancel]
//! `processed` applies a Gaussian blur of sigma 2 px. Online-only files are refused.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use fsb_engine::export::{self, Format, Look, Request, What};
use fsb_engine::layers::{ImageInfo, Layer, Registry};
use fsb_save::IfExists;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (file, out) = (PathBuf::from(&a[0]), PathBuf::from(&a[1]));
    let parent = file.parent().unwrap();
    let listed = fsb_engine::listing::list(parent, false);
    let e = listed.files.iter().find(|e| e.path.file_name() == file.file_name()).expect("file not listed");
    assert!(!e.online, "online-only file: not opening it");
    let what = if a[2] == "processed" { What::Processed } else { What::Original };
    let rest: Vec<&str> = a[3..].iter().map(String::as_str).collect();
    let format = if rest.contains(&"tiff16") {
        Format::Tiff { ty: fsb_engine::export::TiffType::Scaled16 }
    } else if rest.contains(&"tiff32") {
        Format::Tiff { ty: fsb_engine::export::TiffType::Float32 }
    } else if rest.contains(&"tiff") {
        Format::Tiff { ty: fsb_engine::export::TiffType::Own }
    } else if rest.contains(&"png") {
        Format::Png
    } else {
        Format::Hspy
    };
    let im = fsb_engine::reader::open(&file, 0).unwrap();
    let data = Arc::new(im.frames_up_to(im.frames).unwrap());
    let info = ImageInfo { w: im.w, h: im.h, scale: im.scale, unit: im.unit.clone(), channels: im.channels.clone(), channel: 0, timing: im.timing.clone() };
    let layers = if what == What::Processed { vec![Layer::new(Registry::builtin().get("gaussian").unwrap(), &info)] } else { vec![] };
    let mut sorted: Vec<f32> = data[..im.w * im.h].iter().step_by(7).copied().collect();
    sorted.sort_by(f32::total_cmp);
    let look = Look { look: fsb_engine::Look::plain(fsb_engine::Colormap::INFERNO, sorted[sorted.len() / 200], sorted[sorted.len() * 199 / 200]), scale_bar: true, percentiles: None };
    let r = Request {
        path: out,
        if_exists: IfExists::Refuse,
        format,
        what,
        all_channels: rest.contains(&"all"),
        file,
        file_key: e.key,
        channel: 0,
        frame: 0,
        nframes: im.frames,
        info,
        data,
        graph: Default::default(),
        out: fsb_engine::graph::OutRef::new(fsb_engine::graph::BoxId(0), ""),
        files: Arc::new(fsb_engine::graph::OnDisk::new()),
        following: None,
        finished: vec![],
        look,
        threads: 8,
        made: None,
        pixel_size: None,
        record: true,
    };
    let mut r = r;
    r.set_list(&layers);
    let t = std::time::Instant::now();
    let cancel = Arc::new(AtomicBool::new(false));
    if rest.contains(&"cancel") {
        // Press Cancel shortly after the start: nothing may be left behind.
        let c = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        });
    }
    let done = match export::run(&r, cancel, Arc::new(Mutex::new((0.0, String::new())))) {
        Ok(d) => d,
        Err(e) => {
            println!("not saved: {e}");
            return;
        }
    };
    println!("{} bytes in {:.2} s {:?}", done.bytes, t.elapsed().as_secs_f64(), done.notes);
}
