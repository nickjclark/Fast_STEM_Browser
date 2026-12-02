//! A series saved as a video: a GIF (read back with the `gif` crate) and numbered PNG frames, with
//! and without filters.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use fsb_engine::export::series::{self, VideoFormat, VideoOptions, frame_clock, time_label};
use fsb_engine::export::{Cal, Format, Look, Request, What};
use fsb_engine::layers::{ImageInfo, Layer, Registry};
use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
use fsb_save::{IfExists, Job, Signal};

const FRAMES: usize = 12;
const H: usize = 80;
const W: usize = 96;

fn folder(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("video_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A calibrated TIFF series of noisy stripes that move from frame to frame.
fn write_series(path: &Path) {
    let mut seed = 7u32;
    let data: Vec<f32> = (0..FRAMES * H * W)
        .map(|i| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let (k, x) = (i / (H * W), i % W);
            ((x + 3 * k) % 16) as f32 * 10.0 + (seed >> 24) as f32 / 4.0
        })
        .collect();
    let s = Signal::series("HAADF", FRAMES, H, W, &data).calibrated(0.05, "nm");
    export_tiff(path, &s, &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &Job::new()).unwrap();
}

/// The request the window makes for the file, with or without a Gaussian filter.
fn request(file: &Path, out: &Path, filtered: bool) -> Request {
    let l = fsb_engine::loader::read_file(file, 0).unwrap();
    let info = ImageInfo { w: l.meta.w, h: l.meta.h, scale: l.meta.scale, unit: l.meta.unit.clone(), channels: l.meta.channels.clone(), channel: 0, timing: l.meta.timing.clone() };
    let layers = if filtered { vec![Layer::new(Registry::builtin().get("gaussian").unwrap(), &info)] } else { Vec::new() };
    let mut r = Request {
        path: out.to_path_buf(),
        if_exists: IfExists::Refuse,
        format: Format::Png,
        what: if filtered { What::Processed } else { What::Original },
        all_channels: false,
        file: file.to_path_buf(),
        file_key: 1,
        channel: 0,
        frame: 0,
        nframes: l.nframes,
        info,
        data: l.data.clone(),
        graph: Default::default(),
        out: fsb_engine::graph::OutRef::new(fsb_engine::graph::BoxId(0), ""),
        files: Arc::new(fsb_engine::graph::OnDisk::new()),
        following: None,
        finished: Vec::new(),
        look: Look::at_percentiles(fsb_engine::Colormap::INFERNO, 1.0, 0.5, 99.5, true),
        threads: 2,
        made: None,
        pixel_size: None,
        record: true,
    };
    r.set_list(&layers);
    r
}

fn options(format: VideoFormat, from: usize, to: usize, step: usize) -> VideoOptions {
    VideoOptions { format, from, to, step, fps: 5.0, frame_time: false, crf: series::DEFAULT_CRF }
}

fn run(r: &Request, o: &VideoOptions) -> Result<fsb_engine::export::Outcome, String> {
    series::run(r, o, Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new((0.0, String::new()))))
}

/// Each frame of a GIF as palette entries, with its delay and size.
fn read_gif(path: &Path) -> (Vec<(Vec<u8>, u16)>, (u16, u16), Vec<u8>) {
    let mut opt = gif::DecodeOptions::new();
    opt.set_color_output(gif::ColorOutput::Indexed);
    let mut d = opt.read_info(std::fs::File::open(path).unwrap()).unwrap();
    let size = (d.width(), d.height());
    let palette = d.global_palette().unwrap().to_vec();
    let mut frames = Vec::new();
    while let Some(f) = d.read_next_frame().unwrap() {
        assert_eq!((f.width, f.height), size);
        frames.push((f.buffer.to_vec(), f.delay));
    }
    (frames, size, palette)
}

#[test]
fn a_series_saves_as_a_looping_gif_of_the_frames_chosen() {
    let d = folder("gif");
    let file = d.join("in.tif");
    write_series(&file);
    let out = d.join("out.gif");
    // Frames 2, 5, 8 and 11 (counted from 1), at 5 frames a second.
    let done = run(&request(&file, &out, false), &options(VideoFormat::Gif, 1, 10, 3)).unwrap();
    assert_eq!(done.path.as_deref(), Some(out.as_path()));
    assert!(done.bytes > 0);
    let (frames, size, palette) = read_gif(&out);
    assert_eq!(frames.len(), 4);
    assert_eq!(size, (W as u16, H as u16));
    assert!(frames.iter().all(|(_, delay)| *delay == 20), "a fifth of a second each");
    // The frames move, so no two are the same.
    assert_ne!(frames[0].0, frames[1].0);
    // The scale bar is black: black is in the palette and used at the bottom left.
    let black = palette.chunks_exact(3).position(|c| c == [0, 0, 0]).unwrap() as u8;
    let margin = (H / 32).max(4);
    let row = (H - margin - 1) * W + margin;
    assert!(frames[0].0[row..row + 8].iter().all(|k| *k == black), "{:?}", &frames[0].0[row..row + 8]);
    // An existing file is left alone unless replacing was confirmed.
    assert!(run(&request(&file, &out, false), &options(VideoFormat::Gif, 0, 3, 1)).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn filters_change_the_frames() {
    let d = folder("filtered");
    let file = d.join("in.tif");
    write_series(&file);
    let (plain, smooth) = (d.join("plain.gif"), d.join("smooth.gif"));
    run(&request(&file, &plain, false), &options(VideoFormat::Gif, 0, 3, 1)).unwrap();
    run(&request(&file, &smooth, true), &options(VideoFormat::Gif, 0, 3, 1)).unwrap();
    let (a, _, _) = read_gif(&plain);
    let (b, _, _) = read_gif(&smooth);
    assert_eq!((a.len(), b.len()), (4, 4));
    for k in 0..4 {
        assert_ne!(a[k].0, b[k].0, "frame {k}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_video_with_a_bin_is_at_the_binned_size() {
    let d = folder("binned");
    let file = d.join("in.tif");
    write_series(&file);
    let out = d.join("out.gif");
    let mut r = request(&file, &out, true);
    let bin = Layer::new(Registry::builtin().get("bin").unwrap(), &r.info);
    r.set_list(&[bin]);
    run(&r, &options(VideoFormat::Gif, 0, 1, 1)).unwrap();
    let (frames, size, _) = read_gif(&out);
    assert_eq!((frames.len(), size), (2, ((W / 2) as u16, (H / 2) as u16)));
}

/// The MP4 is checked fully in fsb_save's tests; here, that the frames chosen are in it.
#[cfg(feature = "mp4")]
#[test]
fn a_series_saves_as_an_mp4_of_the_frames_chosen() {
    let d = folder("mp4");
    let file = d.join("in.tif");
    write_series(&file);
    let out = d.join("out.mp4");
    let done = run(&request(&file, &out, true), &options(VideoFormat::Mp4, 1, 10, 3)).unwrap();
    assert_eq!(done.path.as_deref(), Some(out.as_path()));
    let size = std::fs::metadata(&out).unwrap().len();
    assert_eq!(done.bytes, size);
    let r = mp4::Mp4Reader::read_header(std::io::BufReader::new(std::fs::File::open(&out).unwrap()), size).unwrap();
    let t = r.tracks().values().next().unwrap();
    assert_eq!((t.width() as usize, t.height() as usize, t.sample_count()), (W, H, 4));
    assert_eq!(t.duration().as_secs_f64(), 4.0 / 5.0);
    // An existing file is left alone unless replacing was confirmed.
    assert!(run(&request(&file, &out, false), &options(VideoFormat::Mp4, 0, 3, 1)).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

/// Width and height from a PNG's header.
fn png_size(path: &Path) -> (u32, u32) {
    let b = std::fs::read(path).unwrap();
    assert_eq!(&b[1..4], b"PNG");
    (u32::from_be_bytes(b[16..20].try_into().unwrap()), u32::from_be_bytes(b[20..24].try_into().unwrap()))
}

#[test]
fn a_series_saves_as_numbered_png_frames_and_never_over_old_ones() {
    let d = folder("png");
    let file = d.join("in.tif");
    write_series(&file);
    let out = d.join("frames").join("clip.png");
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    let done = run(&request(&file, &out, true), &options(VideoFormat::PngFrames, 0, FRAMES - 1, 1)).unwrap();
    let mut names: Vec<String> = std::fs::read_dir(out.parent().unwrap()).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    let want: Vec<String> = (1..=FRAMES).map(|k| format!("clip_{k:04}.png")).collect();
    assert_eq!(names, want);
    assert_eq!(done.path.as_deref(), Some(out.with_file_name("clip_0001.png").as_path()));
    for n in &names {
        assert_eq!(png_size(&out.with_file_name(n)), (W as u32, H as u32));
    }
    // A second save under the same name stops before writing anything and leaves the frames.
    let again = run(&request(&file, &out, false), &options(VideoFormat::PngFrames, 0, 3, 1));
    assert!(again.unwrap_err().contains("clip_0001.png"));
    assert_eq!(std::fs::read_dir(out.parent().unwrap()).unwrap().count(), FRAMES);
    // A cancelled save leaves no frames.
    let other = d.join("other.png");
    let stopped = series::run(&request(&file, &other, false), &options(VideoFormat::PngFrames, 0, 3, 1), Arc::new(AtomicBool::new(true)), Arc::new(Mutex::new((0.0, String::new()))));
    assert_eq!(stopped.unwrap_err(), "Cancelled");
    assert!(!d.join("other_0001.png").exists());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_frame_range_and_names_and_times() {
    let o = options(VideoFormat::Gif, 2, 100, 4);
    assert_eq!(o.frames(12), vec![2, 6, 10]);
    assert_eq!(options(VideoFormat::Gif, 5, 3, 1).frames(12), Vec::<usize>::new());
    let names = series::frame_paths(Path::new("out/a.png"), 12_345);
    assert_eq!(names[0], Path::new("out").join("a_00001.png"));
    // A frame axis in milliseconds, or else the scan's line time.
    let info = ImageInfo { w: 100, h: 50, ..Default::default() };
    let ms = Cal { scale: 250.0, offset: 0.0, unit: "ms".into() };
    assert_eq!(frame_clock(&ms, &info), Some((0.0, 0.25, false)));
    let mut scanned = info.clone();
    scanned.timing.line_s = Some(0.01);
    assert_eq!(frame_clock(&Cal::default(), &scanned), Some((0.0, 0.5, true)));
    assert_eq!(frame_clock(&Cal::default(), &info), None);
    assert_eq!(time_label(3.6, 1.2), "3.6 s");
    assert_eq!(time_label(0.1, 0.05), "0.100 s");
    assert_eq!(time_label(24.0, 12.0), "24 s");
}

/// 200 noisy frames of 1024 × 1024 as a GIF, PNG frames and (with the `mp4` feature) MP4s at
/// two qualities, timed: `cargo test --release -p fsb_engine --features mp4 --test video_export
/// -- --ignored --nocapture`.
#[test]
#[ignore]
fn video_speed() {
    let (n, w, h) = (200, 1024, 1024);
    let d = folder("speed");
    let mut seed = 1u32;
    let data: Vec<f32> = (0..n * w * h)
        .map(|i| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((i % w + i / (w * h) * 4) % 64) as f32 + (seed >> 26) as f32
        })
        .collect();
    let info = ImageInfo { w, h, scale: Some(0.02), unit: "nm".into(), channels: vec!["HAADF".into()], ..Default::default() };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let r = Request {
        path: d.join("speed.gif"),
        if_exists: IfExists::Replace,
        format: Format::Png,
        what: What::Original,
        all_channels: false,
        file: d.join("none"),
        file_key: 1,
        channel: 0,
        frame: 0,
        nframes: n,
        info,
        data: Arc::new(data),
        graph: Default::default(),
        out: fsb_engine::graph::OutRef::new(fsb_engine::graph::BoxId(0), ""),
        files: Arc::new(fsb_engine::graph::OnDisk::new()),
        following: None,
        finished: Vec::new(),
        look: Look::at_percentiles(fsb_engine::Colormap::INFERNO, 1.0, 0.5, 99.5, true),
        threads: (threads / 2).max(1),
        made: Some("speed".into()),
        pixel_size: None,
        record: true,
    };
    let mut runs = vec![(VideoFormat::Gif, 0.0), (VideoFormat::PngFrames, 0.0)];
    if cfg!(feature = "mp4") {
        runs.extend([(VideoFormat::Mp4, 18.0), (VideoFormat::Mp4, 28.0)]);
    }
    for (format, crf) in runs {
        let t = std::time::Instant::now();
        let mut r = r.clone();
        r.path = d.join(format!("speed{crf}.{}", format.ext()));
        let done = run(&r, &VideoOptions { format, from: 0, to: n - 1, step: 1, fps: 20.0, frame_time: false, crf }).unwrap();
        let q = if format == VideoFormat::Mp4 { format!(" (CRF {crf})") } else { String::new() };
        println!("{}{q}: {n} frames of {w} x {h} in {:.2} s, {:.1} MB, {} threads", format.label(), t.elapsed().as_secs_f64(), done.bytes as f64 / 1e6, r.threads);
    }
    let _ = std::fs::remove_dir_all(&d);
}
