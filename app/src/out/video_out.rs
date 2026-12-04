//! File › Export video: the series on screen as a GIF, an MP4 (in builds with the `mp4` feature)
//! or numbered PNG frames, as it looks on screen, with the filters or without. The window asks for
//! a name with the system's dialog, then the work runs on a background thread with progress and
//! Cancel. The saving itself is `fsb_engine::export::series`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use eframe::egui::{self, RichText};
use fsb_engine::export::series::{self, VideoFormat, VideoOptions};
use fsb_engine::export::{Capture, Format, Outcome, Request, Status, What};
use fsb_engine::task::{Poll, Task};
use fsb_save::IfExists;

use crate::out::glue::ExportSource;

/// The formats offered, in order.
#[cfg(feature = "mp4")]
const FORMATS: [VideoFormat; 3] = [VideoFormat::Gif, VideoFormat::Mp4, VideoFormat::PngFrames];
#[cfg(not(feature = "mp4"))]
const FORMATS: [VideoFormat; 2] = [VideoFormat::Gif, VideoFormat::PngFrames];

/// The name offered and the system dialog's file type for a format.
fn dialog_filter(f: VideoFormat) -> &'static str {
    match f {
        VideoFormat::Gif => "GIF",
        VideoFormat::Mp4 => "MP4",
        VideoFormat::PngFrames => "PNG frames",
    }
}

/// Whether the format plays at a speed (a PNG frame doesn't).
fn plays(f: VideoFormat) -> bool {
    matches!(f, VideoFormat::Gif | VideoFormat::Mp4)
}

pub(crate) struct VideoOut {
    pub(crate) show: bool,
    format: VideoFormat,
    /// Frames as numbered on screen, from 1, both ends included.
    from: usize,
    to: usize,
    /// Every n-th frame.
    step: usize,
    fps: f64,
    /// An MP4's constant quality.
    crf: f32,
    filtered: bool,
    scale_bar: bool,
    frame_time: bool,
    /// The image and frame count the range was set for: another image starts with all its frames.
    for_image: Option<(u64, usize)>,
    /// The system's save dialog, and the save it is for.
    picking: Option<(Task<Option<PathBuf>>, Request, VideoOptions)>,
    work: Option<(Task<Result<Outcome, String>>, Status)>,
    note: Option<String>,
}

impl Default for VideoOut {
    fn default() -> Self {
        VideoOut {
            show: false,
            format: VideoFormat::Gif,
            from: 1,
            to: 1,
            step: 1,
            fps: 10.0,
            crf: series::DEFAULT_CRF,
            filtered: true,
            scale_bar: true,
            frame_time: false,
            for_image: None,
            picking: None,
            work: None,
            note: None,
        }
    }
}

impl VideoOut {
    fn busy(&self) -> bool {
        self.picking.is_some() || self.work.is_some()
    }

    fn options(&self) -> VideoOptions {
        VideoOptions { format: self.format, from: self.from.max(1) - 1, to: self.to.max(1) - 1, step: self.step.max(1), fps: self.fps, frame_time: self.frame_time, crf: self.crf }
    }
}

/// "12.3 MB".
fn size_text(b: u64) -> String {
    let b = b as f64;
    if b >= 1e9 { format!("{:.2} GB", b / 1e9) } else { format!("{:.1} MB", b / 1e6) }
}

/// The path chosen, with the format's extension added if it was left off. The dialog asked about
/// replacing the name it returned, but not a name with the extension added.
fn confirmed_path(mut path: PathBuf, f: VideoFormat) -> (PathBuf, IfExists) {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case(f.ext())) {
        return (path, IfExists::Replace);
    }
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}", f.ext()));
    path.set_file_name(name);
    (path, IfExists::Refuse)
}

/// What the video window needs the window to do.
pub(crate) enum VideoEvent {
    /// Take what is on screen now, to ask where to save it.
    Pick,
}

impl VideoOut {
    /// The series' frames: as many as the file has.
    fn video_total(src: &ExportSource) -> Option<(u64, usize)> {
        src.shown.filter(|s| s.nframes > 1).map(|s| (s.key, s.meta.frames.max(s.nframes)))
    }

    pub(crate) fn window(&mut self, src: &ExportSource) -> Option<VideoEvent> {
        let ctx = src.ctx;
        self.step(src);
        if !self.show {
            return None;
        }
        let p = src.pal;
        let total = Self::video_total(src);
        if total.is_some() && total != self.for_image {
            self.for_image = total;
            (self.from, self.to) = (1, total.map_or(1, |t| t.1));
        }
        let n = total.map_or(1, |t| t.1);
        let on = src.shown.and_then(|s| src.layers.points((s.key, s.channel))).map_or(0, |p| p.len() - 1);
        let unit = src.shown.is_some_and(|s| s.meta.scale.is_some());
        let mut open = true;
        let mut save = false;
        egui::Window::new("Export video").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
            let v = &mut *self;
            egui::Grid::new("video_out").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Format");
                ui.horizontal(|ui| {
                    for f in FORMATS {
                        ui.selectable_value(&mut v.format, f, f.label());
                    }
                });
                ui.end_row();
                ui.label("Frames");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut v.from).range(1..=n));
                    ui.label("to");
                    ui.add(egui::DragValue::new(&mut v.to).range(1..=n));
                    ui.label("every");
                    ui.add(egui::DragValue::new(&mut v.step).range(1..=n.max(1)));
                });
                ui.end_row();
                ui.label("");
                let count = v.options().frames(n).len();
                ui.label(RichText::new(format!("{count} of {n} frames")).size(11.0).color(p.text3));
                ui.end_row();
                ui.label("Speed");
                ui.add_enabled(plays(v.format), egui::DragValue::new(&mut v.fps).range(1.0..=50.0).speed(0.2).max_decimals(1).suffix(" fps"));
                ui.end_row();
                #[cfg(feature = "mp4")]
                {
                    ui.label("CRF");
                    let crf = egui::Slider::new(&mut v.crf, 12.0..=35.0).step_by(1.0).max_decimals(0);
                    ui.add_enabled(v.format == VideoFormat::Mp4, crf).on_hover_text("Lower keeps more detail; higher makes a smaller file");
                    ui.end_row();
                }
                ui.label("Frames as");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut v.filtered, true, format!("With filters ({on})"));
                    ui.radio_value(&mut v.filtered, false, "Original");
                });
                ui.end_row();
                ui.label("Scale bar");
                ui.add_enabled(unit, egui::Checkbox::without_text(&mut v.scale_bar));
                ui.end_row();
                ui.label("Frame time");
                ui.checkbox(&mut v.frame_time, "");
                ui.end_row();
            });
            ui.separator();
            match &v.work {
                Some((task, status)) => {
                    let (frac, what) = status.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    crate::jobs::progress_row(ui, task, frac as f32, what);
                }
                None => {
                    ui.horizontal(|ui| {
                        let ready = !v.busy() && total.is_some() && !v.options().frames(n).is_empty();
                        if ui.add_enabled(ready, egui::Button::new("Save…")).clicked() {
                            save = true;
                        }
                        if let Some(t) = &v.note {
                            ui.label(RichText::new(t).size(11.0).color(p.text3));
                        }
                    });
                }
            }
        });
        self.show = open;
        save.then_some(VideoEvent::Pick)
    }

    /// Follow the dialog and the work.
    fn step(&mut self, src: &ExportSource) {
        let v = &mut *self;
        if let Some((task, _, _)) = &mut v.picking {
            match task.poll() {
                Poll::Running => {}
                Poll::Done(Some(path)) => {
                    let (_, r, o) = v.picking.take().unwrap();
                    self.start_video(r, o, path, src);
                }
                Poll::Done(None) | Poll::Lost => v.picking = None,
            }
        }
        let v = &mut *self;
        if let Some((task, _)) = &mut v.work {
            let done = match task.poll() {
                Poll::Running => return,
                Poll::Done(Ok(o)) => {
                    let name = o.path.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    let mut t = format!("Saved {name} ({})", size_text(o.bytes));
                    for n in &o.notes {
                        t.push_str(&format!(". {n}"));
                    }
                    t
                }
                Poll::Done(Err(e)) => e,
                Poll::Lost => "It stopped unexpectedly".to_string(),
            };
            v.work = None;
            v.note = Some(done);
        }
    }

    /// What is on screen now, as the window took it: ask where to save it.
    pub(crate) fn pick(&mut self, capture: Option<Capture>, src: &ExportSource) {
        let Some(c) = capture else {
            self.note = Some("Still reading".into());
            return;
        };
        let v = &*self;
        let o = v.options();
        let processed = v.filtered && c.filters_on() > 0;
        let r = video_request(&c, processed, v.scale_bar);
        let stem = c.file.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
        let tail = if processed { "_processed" } else { "" };
        let mut d = rfd::AsyncFileDialog::new().set_file_name(format!("{stem}{tail}.{}", o.format.ext())).add_filter(dialog_filter(o.format), &[o.format.ext()]);
        if let Some(dir) = c.file.parent() {
            d = d.set_directory(dir);
        }
        let task = crate::jobs::ask(src.ctx, d.save_file());
        self.note = None;
        self.picking = Some((task, r, o));
    }

    fn start_video(&mut self, mut r: Request, o: VideoOptions, path: PathBuf, src: &ExportSource) {
        let (path, if_exists) = confirmed_path(path, o.format);
        // The file being viewed is never written over.
        if crate::out::save_ui::same_file(&path, &r.file) {
            self.note = Some("That is the file being viewed: save under another name".into());
            return;
        }
        (r.path, r.if_exists) = (path, if_exists);
        let queue = src.layers.queue.clone();
        let status: Status = Arc::new(Mutex::new((0.0, if queue.busy() { "Waiting" } else { "Starting" }.to_string())));
        let st = status.clone();
        let spawned = Task::spawn_named("video", crate::repaint(src.ctx), move |cx| {
            fsb_engine::background_priority(1);
            // One turn for the whole export, behind single jobs.
            let ticket = fsb_engine::lanes::Ticket { file: None, quick: false, bulk: true, beside: false, label: "Export video".into(), stop: fsb_engine::task::Stop::flag(cx.flag()) };
            let Ok(_turn) = queue.enter(ticket) else { return Err("Stopped".to_string()) };
            st.lock().unwrap().1 = "Starting".to_string();
            fsb_engine::export::guarded(|| fsb_engine::lanes::install(fsb_engine::lanes::Lane::Heavy, || series::run(&r, &o, cx.flag(), st)))
        });
        match spawned {
            Ok(task) => self.work = Some((task, status)),
            Err(e) => self.note = Some(format!("Could not start: {e}")),
        }
    }
}

/// The save of `c` as a video: its colour map and gamma, the contrast its percentiles give on the
/// first frame saved, the scale bar if wanted, and its filters if `processed`.
fn video_request(c: &Capture, processed: bool, scale_bar: bool) -> Request {
    let what = if processed { What::Processed } else { What::Original };
    let mut r = c.request(Format::Png, what, false, PathBuf::new(), IfExists::Refuse, scale_bar);
    r.look.percentiles = Some(c.percentiles);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_extension_is_added_and_only_a_name_the_dialog_asked_about_is_replaced() {
        assert_eq!(confirmed_path(PathBuf::from("a/clip.GIF"), VideoFormat::Gif), (PathBuf::from("a/clip.GIF"), IfExists::Replace));
        assert_eq!(confirmed_path(PathBuf::from("a/clip"), VideoFormat::PngFrames), (PathBuf::from("a/clip.png"), IfExists::Refuse));
        assert_eq!(confirmed_path(PathBuf::from("a/clip.gif"), VideoFormat::Mp4), (PathBuf::from("a/clip.gif.mp4"), IfExists::Refuse));
    }

    #[test]
    fn frames_count_from_one_on_screen_and_from_zero_in_the_save() {
        let v = VideoOut { from: 2, to: 9, step: 3, ..Default::default() };
        let o = v.options();
        assert_eq!((o.from, o.to, o.step), (1, 8, 3));
        assert_eq!(o.frames(20), vec![1, 4, 7]);
    }
}
