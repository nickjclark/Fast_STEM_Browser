//! A series saved as a video, as it looks on screen: each frame in the image's colour map, with
//! one contrast for the whole video (the black and white percentiles of the first frame saved),
//! the scale bar, the frame's time if asked for, and the filters if chosen. As a GIF, an MP4
//! (with the `mp4` feature) or numbered PNG files. Frames are made one after another (the filters
//! use every core on each), then drawn and compressed several at once.
//!
//! Each format is a [`Sink`]: made before the first frame, given each picture in order, finished
//! at the end.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use fsb_save::render::{self, BarColour, Contrast, Corner, RenderOptions, RgbaImage, ScaleBar};
#[cfg(feature = "mp4")]
use fsb_save::mp4::{Mp4File, Mp4Frame, mp4_size};
use fsb_save::video::{GifFile, GifFrame, Palette, gif_delay};
use fsb_save::{IfExists, Signal};
use rayon::prelude::*;

use super::{FrameMaker, Outcome, Request, SourceInfo, Status, err, grown, hand_calibrated, made_info, processed_info, source_info};
use crate::layers::ImageInfo;
use crate::reader;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoFormat {
    Gif,
    /// H.264 made by x264. Only in builds with the `mp4` feature.
    Mp4,
    /// One PNG file a frame: `name_0001.png`, `name_0002.png`, ...
    PngFrames,
}

impl VideoFormat {
    pub fn label(self) -> &'static str {
        match self {
            VideoFormat::Gif => "GIF",
            VideoFormat::Mp4 => "MP4",
            VideoFormat::PngFrames => "PNG frames",
        }
    }
    pub fn ext(self) -> &'static str {
        match self {
            VideoFormat::Gif => "gif",
            VideoFormat::Mp4 => "mp4",
            VideoFormat::PngFrames => "png",
        }
    }
}

/// What to save of the series, and how.
#[derive(Clone, Debug)]
pub struct VideoOptions {
    pub format: VideoFormat,
    /// First and last frame, counted from 0, both included.
    pub from: usize,
    pub to: usize,
    /// Every `step`-th frame from `from`.
    pub step: usize,
    /// Frames per second, for formats that play.
    pub fps: f64,
    /// Each frame's time in its top left corner, when the file says it.
    pub frame_time: bool,
    /// An MP4's constant quality (x264's CRF): lower keeps more detail in a larger file.
    pub crf: f32,
}

/// The MP4 quality offered first: noise still looks like noise.
pub const DEFAULT_CRF: f32 = 18.0;

impl VideoOptions {
    /// The frames saved, of a series of `total`.
    pub fn frames(&self, total: usize) -> Vec<usize> {
        let last = self.to.min(total.saturating_sub(1));
        if total == 0 || self.from > last {
            return Vec::new();
        }
        (self.from..=last).step_by(self.step.max(1)).collect()
    }
}

/// The files of PNG frames for `path` (`name.png`): `name_0001.png`, ... beside it, numbered from
/// 1 with at least four digits.
pub fn frame_paths(path: &Path, count: usize) -> Vec<PathBuf> {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "frame".into());
    let digits = count.to_string().len().max(4);
    (1..=count).map(|k| path.with_file_name(format!("{stem}_{k:0digits$}.png"))).collect()
}

/// Seconds per unit for a time unit, `None` for anything else.
fn seconds_per(unit: &str) -> Option<f64> {
    match unit.trim() {
        "s" | "sec" | "second" | "seconds" => Some(1.0),
        "ms" => Some(1e-3),
        "µs" | "μs" | "us" => Some(1e-6),
        "ns" => Some(1e-9),
        "min" => Some(60.0),
        _ => None,
    }
}

/// When each frame starts, in seconds: (first frame, from one frame to the next). From the file's
/// frame axis when it is in time; otherwise, worked out from the scan's line time or pixel time
/// (`true` then), which leaves out any pause between frames.
pub fn frame_clock(frame: &reader::Cal, info: &ImageInfo) -> Option<(f64, f64, bool)> {
    if let Some(s) = seconds_per(&frame.unit).filter(|_| frame.scale > 0.0 && frame.scale.is_finite()) {
        return Some((frame.offset * s, frame.scale * s, false));
    }
    let t = &info.timing;
    let line = t.line_s.or_else(|| t.dwell_s.map(|d| d * info.w as f64 + t.flyback_s.unwrap_or(0.0)))?;
    (line > 0.0 && line.is_finite()).then(|| (0.0, line * info.h as f64, true))
}

/// A time with two significant figures of `step` after the point: "1.2 s", "0.050 s", "12 s".
pub fn time_label(t: f64, step: f64) -> String {
    let d = if step > 0.0 && step.is_finite() { (1 - step.log10().floor() as i32).clamp(0, 6) as usize } else { 1 };
    format!("{t:.d$} s")
}

/// Where the pictures go.
enum Sink {
    Gif { file: GifFile, palette: Palette },
    #[cfg(feature = "mp4")]
    Mp4 { file: Mp4File },
    Png { paths: Vec<PathBuf>, scale: f64, unit: String, written: Written },
}

/// PNG frames written so far. They are removed if the save stops part way: half a set is no use.
struct Written(Mutex<Vec<PathBuf>>);

impl Drop for Written {
    fn drop(&mut self) {
        for p in self.0.lock().unwrap().drain(..) {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// A frame drawn and ready for its sink.
enum Drawn {
    Gif(GifFrame),
    #[cfg(feature = "mp4")]
    Mp4(Mp4Frame),
    /// Written already: PNG files are written as they are drawn.
    Done(u64),
}

impl Sink {
    /// Draw-side work, on any thread: compress or write the picture of frame number `k` saved.
    fn prepare(&self, k: usize, im: &RgbaImage) -> Result<Drawn, String> {
        match self {
            Sink::Gif { palette, .. } => Ok(Drawn::Gif(GifFile::encode(palette, im))),
            #[cfg(feature = "mp4")]
            Sink::Mp4 { .. } => Ok(Drawn::Mp4(Mp4File::convert(im))),
            Sink::Png { paths, scale, unit, written } => {
                let p = render::write_png(&paths[k], im, *scale, unit, IfExists::Refuse).map_err(err)?;
                let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                written.0.lock().unwrap().push(p);
                Ok(Drawn::Done(bytes))
            }
        }
    }

    /// Add a prepared frame, in order.
    fn add(&mut self, d: Drawn) -> Result<u64, String> {
        match (self, d) {
            (Sink::Gif { file, .. }, Drawn::Gif(f)) => file.add(f).map(|_| 0).map_err(err),
            #[cfg(feature = "mp4")]
            (Sink::Mp4 { file }, Drawn::Mp4(f)) => file.add(f).map(|_| 0).map_err(err),
            (_, Drawn::Done(b)) => Ok(b),
            _ => Err("a frame of the wrong kind".into()),
        }
    }

    /// The file written, or the first of the files.
    fn finish(self, bytes: u64) -> Result<(PathBuf, u64), String> {
        match self {
            Sink::Gif { file, .. } => {
                let p = file.finish().map_err(err)?;
                let b = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                Ok((p, b))
            }
            #[cfg(feature = "mp4")]
            Sink::Mp4 { file } => {
                let p = file.finish().map_err(err)?;
                let b = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                Ok((p, b))
            }
            Sink::Png { paths, written, .. } => {
                // The set is complete: nothing to remove.
                written.0.lock().unwrap().clear();
                Ok((paths[0].clone(), bytes))
            }
        }
    }
}

/// Most memory for frames in hand at once (numbers, picture and compressed).
const BATCH_BYTES: usize = 512 << 20;

/// Save a series as a video. `r` says which image, the filters (`r.what` and `r.layers`), the
/// colour map, gamma and scale bar, and where (`r.path`, `r.if_exists`); its contrast is fixed
/// from the percentiles `r.look.percentiles` of the first frame saved, or else is `r.look.lo` to
/// `r.look.hi`. Runs until done, failed or cancelled; call it on a background thread.
pub fn run(r: &Request, o: &VideoOptions, cancel: Arc<AtomicBool>, status: Status) -> Result<Outcome, String> {
    let src = match &r.made {
        Some(t) => made_info(r, t),
        None => source_info(&r.file, r.channel)?,
    };
    let src: SourceInfo = hand_calibrated(src, r.pixel_size);
    let (w, h) = (r.info.w, r.info.h);
    let total = if r.made.is_some() {
        r.nframes.max(1)
    } else {
        let im = reader::open(&r.file, r.channel)?;
        if (im.w, im.h) != (w, h) || im.frames.max(1) < r.nframes {
            return Err("The image in the file has changed since it was opened".into());
        }
        im.frames.max(1)
    };
    // With filters, at the result's size and pixel size: a crop, bin or rotate changes them.
    let (w, h, src) = if r.layers.is_empty() {
        (w, h, src)
    } else {
        let (out, k) = processed_info(r);
        (out.w, out.h, grown(src, k))
    };
    let list = o.frames(total);
    if list.is_empty() {
        return Err("No frames in the range chosen".into());
    }
    let mut notes = Vec::new();
    let bar = (r.look.scale_bar && !src.x.unit.is_empty()).then_some(ScaleBar { corner: Corner::default(), colour: BarColour::default(), length: None });
    if r.look.scale_bar && bar.is_none() {
        notes.push("No scale bar: the image has no pixel size".to_string());
    }
    let clock = if o.frame_time { frame_clock(&src.frame, &r.info) } else { None };
    if o.frame_time {
        match clock {
            None => notes.push("No frame times: the file doesn't give them".to_string()),
            Some((_, _, true)) => notes.push("Frame times worked out from the scan speed".to_string()),
            _ => {}
        }
    }
    // Before any frame is made, so a name in use stops it at once.
    let mut sink = match o.format {
        VideoFormat::Gif => {
            let palette = Palette::for_colormap(r.look.colormap.lut());
            let file = GifFile::create(&r.path, r.if_exists, w, h, &palette, gif_delay(o.fps)).map_err(err)?;
            let real = 100.0 / gif_delay(o.fps) as f64;
            if (real - o.fps).abs() > 0.05 * o.fps {
                notes.push(format!("The GIF plays at {real:.1} frames a second, the nearest it can"));
            }
            Sink::Gif { file, palette }
        }
        #[cfg(feature = "mp4")]
        VideoFormat::Mp4 => {
            let file = Mp4File::create(&r.path, r.if_exists, w, h, list.len(), o.fps, o.crf, r.threads).map_err(err)?;
            if mp4_size(w, h) != (w, h) {
                notes.push("Last row or column repeated: an MP4's width and height must be even".to_string());
            }
            Sink::Mp4 { file }
        }
        #[cfg(not(feature = "mp4"))]
        VideoFormat::Mp4 => return Err("This copy of the program can't save MP4".into()),
        VideoFormat::PngFrames => {
            let paths = frame_paths(&r.path, list.len());
            // Nothing is written over: a set of frames already there is left as it is.
            if let Some(p) = paths.iter().find(|p| std::fs::symlink_metadata(p).is_ok()) {
                let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                return Err(format!("{name} is already there: choose another name"));
            }
            Sink::Png { paths, scale: src.x.scale, unit: src.x.unit.clone(), written: Written(Mutex::new(Vec::new())) }
        }
    };
    let maker = FrameMaker::new(r, total, cancel.clone())?;
    let say = |done: usize, what: &str| *status.lock().unwrap() = (done as f64 / list.len() as f64, what.to_string());
    say(0, "Making frame 1");
    let first = maker.frame(list[0])?;
    let (lo, hi) = match r.look.percentiles {
        Some((low, high)) => render::percentiles(&first, low, high).map_err(err)?,
        None => (r.look.lo, r.look.hi),
    };
    let opt = RenderOptions { colormap: r.look.colormap, contrast: Contrast::Range { min: lo, max: hi }, gamma: r.look.gamma as f64, scale_bar: bar, frame: 0 };
    let draw = |f: usize, d: &[f32]| -> Result<RgbaImage, String> {
        let mut s = Signal::image("frame", h, w, d);
        if !src.x.unit.is_empty() {
            s = s.calibrated(src.x.scale, &src.x.unit);
        }
        let mut im = render::render(&s, &opt).map_err(err)?;
        if let Some((t0, dt, _)) = clock {
            render::draw_label(&mut im, &time_label(t0 + dt * f as f64, dt * o.step.max(1) as f64), Corner::TopLeft).map_err(err)?;
        }
        Ok(im)
    };
    // Several frames at a time are drawn and compressed together.
    let per_frame = w * h * 10;
    let batch = (BATCH_BYTES / per_frame.max(1)).clamp(1, (r.threads.max(1) * 2).max(4));
    let mut bytes = 0u64;
    let mut held = Some(first);
    let mut k = 0;
    while k < list.len() {
        let end = (k + batch).min(list.len());
        let mut frames = Vec::with_capacity(end - k);
        for (j, &f) in list[k..end].iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            say(k + j, &format!("Frame {} of {}", k + j + 1, list.len()));
            frames.push(match held.take() {
                Some(d) => d,
                None => maker.frame(f)?,
            });
        }
        let drawn: Vec<Result<Drawn, String>> = maker.pool.install(|| {
            frames.par_iter().zip(&list[k..end]).enumerate().map(|(j, (d, &f))| {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".to_string());
                }
                sink.prepare(k + j, &draw(f, d)?)
            }).collect()
        });
        for d in drawn {
            bytes += sink.add(d?)?;
        }
        k = end;
    }
    say(list.len(), "Finishing");
    let (path, total_bytes) = sink.finish(bytes)?;
    if o.format == VideoFormat::PngFrames {
        notes.push(format!("{} frames", list.len()));
    }
    Ok(Outcome { path: Some(path), bytes: total_bytes, notes, image: None })
}
