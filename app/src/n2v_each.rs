//! Noise2Void's Each on its own: every ticked file, or every frame of the series shown, trained on
//! and denoised by itself in turn, in the Noise2Void view's trainer (kept running from the first
//! to the last), with the view's settings. Each result is saved as Batch saves (folder, format,
//! name). The work itself is `fsb_engine::n2v::queue`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Duration;

use eframe::egui::{self, RichText};
use fsb_engine::layers::{Filter, ImageInfo, Layer, Value};
use fsb_engine::n2v::queue::{self, Out, Summary, Work};
use fsb_engine::n2v::{self, Settings};
use fsb_engine::task::{Cx, Poll, Task};

use crate::App;
use crate::batch::{self, Kind, SaveTo};

#[derive(Clone, Copy, PartialEq)]
enum Source {
    Ticked,
    Frames,
}

pub(crate) struct Each {
    pub(crate) show: bool,
    source: Source,
    kind: Kind,
    folder: Option<PathBuf>,
    suffix: String,
    picking: Option<Receiver<Option<PathBuf>>>,
    task: Option<Task<Summary>>,
    /// Runs in the queue, and the steps each takes.
    plan: (usize, u32),
    summary: Option<Summary>,
    problem: Option<String>,
}

impl Default for Each {
    fn default() -> Self {
        Each { show: false, source: Source::Ticked, kind: Kind::Hspy, folder: None, suffix: "_n2v".into(), picking: None, task: None, plan: (0, 0), summary: None, problem: None }
    }
}

impl Each {
    pub(crate) fn running(&self) -> bool {
        self.task.is_some()
    }
}

/// Save one result as Batch does, through the Noise2Void layer the queue made for it, with the
/// view's Average flips and Output.
fn save_out(out: Out, s: &Settings, to: &SaveTo, cx: &Cx) -> Result<PathBuf, String> {
    let f: Arc<dyn Filter> = out.filter;
    let layers = |info: &ImageInfo| {
        let mut l = Layer::new(f.clone(), info);
        if let Some(p) = l.params.get_mut(n2v::filter::FLIPS) {
            *p = Value::Choice(usize::from(s.average_flips));
        }
        if let Some(p) = l.params.get_mut(n2v::filter::OUTPUT) {
            *p = Value::Choice(usize::from(s.output == "deconvolved"));
        }
        Ok(vec![l])
    };
    batch::save_file(&out.file, out.channel, &layers, out.finished, to, cx.flag())
}

impl App {
    /// The series shown, if all of it is held: its frames can each be trained on.
    fn n2v_series(&self) -> Option<Arc<fsb_engine::loader::Loaded>> {
        self.n2v_shown().map(|(s, _)| s).filter(|s| s.nframes > 1 && s.nframes == s.meta.frames)
    }

    pub(crate) fn open_n2v_each(&mut self, ctx: &egui::Context) {
        let e = &mut self.n2v.each;
        e.show = true;
        e.summary = None;
        e.problem = None;
        if e.folder.is_none() {
            e.folder = self.folder.clone();
        }
        e.source = if self.ticked.is_empty() { Source::Frames } else { Source::Ticked };
        // The trainer says which card it runs on, for the estimate.
        if let Err(err) = self.n2v.session(ctx) {
            self.n2v.each.problem = Some(err);
        }
    }

    pub(crate) fn n2v_each_window(&mut self, ctx: &egui::Context) {
        batch::take_picked(&mut self.n2v.each.picking, &mut self.n2v.each.folder);
        if let Some(t) = &mut self.n2v.each.task {
            match t.poll() {
                Poll::Done(sum) => {
                    self.n2v.each.summary = Some(sum);
                    self.n2v.each.task = None;
                }
                Poll::Lost => {
                    self.n2v.each.problem = Some("The queue stopped unexpectedly".into());
                    self.n2v.each.task = None;
                }
                Poll::Running => {}
            }
        }
        if !self.n2v.each.show {
            return;
        }
        let p = self.pal;
        let files = self.ticked_files();
        let series = self.n2v_series();
        let state = self.n2v.session.as_ref().map(|s| s.state());
        let settings = self.n2v.settings.clone();
        let preset = self.n2v.preset_name();
        let view_busy = self.n2v.training() && !self.n2v.each.running();
        let mut open = true;
        let mut start = false;
        egui::Window::new("Noise2Void: each on its own").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
            let e = &mut self.n2v.each;
            let running = e.task.is_some();
            ui.add_enabled_ui(!running, |ui| {
                if series.is_some() && !files.is_empty() {
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut e.source, Source::Ticked, format!("Ticked files ({})", files.len()));
                        ui.radio_value(&mut e.source, Source::Frames, format!("Frames ({})", series.as_ref().map_or(0, |s| s.nframes)));
                    });
                } else {
                    e.source = if files.is_empty() { Source::Frames } else { Source::Ticked };
                    let what = match (&series, e.source) {
                        (_, Source::Ticked) => format!("{} ticked file{}", files.len(), if files.len() == 1 { "" } else { "s" }),
                        (Some(s), Source::Frames) => format!("{} frames of this series", s.nframes),
                        (None, Source::Frames) => "No files ticked".into(),
                    };
                    ui.label(what);
                }
                ui.label(RichText::new(format!("{preset} · {} steps each", settings.steps)).size(11.0).color(p.text2));
                batch::save_options(ui, &p, &mut e.kind, &e.folder, &mut e.picking, &mut e.suffix);
            });
            ui.separator();
            let runs = match e.source {
                Source::Ticked => files.len(),
                Source::Frames => series.as_ref().map_or(0, |s| s.nframes),
            };
            if let Some(t) = &e.task {
                let (frac, what) = t.progress();
                let (total, steps) = e.plan;
                let i = ((frac * total as f32).round() as usize).min(total.saturating_sub(1));
                let mut text = what;
                if let Some(st) = &state {
                    if st.training && st.steps > 0 {
                        text.push_str(&format!(" · step {}/{}", st.step, st.steps));
                    }
                    if let Some(per) = st.per_step {
                        let left = (steps.saturating_sub(st.step) as f64 + (total - i - 1) as f64 * steps as f64) * per + 2.0 * (total - i - 1) as f64;
                        text.push_str(&format!(" · {} left", crate::n2v_ui::secs(left)));
                    }
                }
                let within = state.as_ref().filter(|st| st.training && st.steps > 0).map_or(0.0, |st| st.step as f32 / st.steps as f32);
                ui.add(egui::ProgressBar::new((i as f32 + within) / total.max(1) as f32).text(RichText::new(text).size(11.0)));
                if ui.add_enabled(!t.stopping(), egui::Button::new("Cancel")).clicked() {
                    t.stop();
                }
                ui.ctx().request_repaint_after(Duration::from_millis(250));
            } else {
                // Before Start: how long it should take here, from earlier runs.
                let est = state.as_ref().and_then(|st| crate::n2v_ui::estimate(&self.n2v.times, st.device.as_deref()?, st.precision.as_deref(), &settings));
                if runs > 0 {
                    let text = match est {
                        Some(t) => format!("About {} ({} × {})", crate::n2v_ui::secs(t * runs as f64), runs, crate::n2v_ui::secs(t)),
                        None => "No estimate yet: train once in the view first".into(),
                    };
                    ui.label(RichText::new(text).size(11.0).color(p.text2));
                }
                if let Some(sum) = &e.summary {
                    let mins = crate::n2v_ui::secs(sum.seconds);
                    let head = if sum.cancelled { format!("Cancelled: saved {} of {} in {mins}", sum.saved.len(), sum.total) } else { format!("Saved {} of {} in {mins}", sum.saved.len(), sum.total) };
                    ui.label(head);
                    for (n, why) in &sum.failed {
                        ui.label(RichText::new(format!("{n}: {why}")).size(11.0).color(p.text3));
                    }
                }
            }
            if let Some(e) = &self.n2v.each.problem {
                ui.label(RichText::new(e).size(11.0).color(p.warn));
            }
            let problem = match (&series, self.n2v.each.source) {
                (Some(s), Source::Frames) => settings.problem(s.meta.scale.and_then(|sc| fsb_engine::nm_per_unit(&s.meta.unit).map(|u| u * sc)), s.meta.w, s.meta.h),
                _ => None,
            };
            if let Some(pr) = &problem {
                ui.label(RichText::new(pr).size(11.0).color(p.warn));
            }
            let e = &self.n2v.each;
            let ready = runs > 0 && e.folder.is_some() && e.task.is_none() && !view_busy && problem.is_none() && self.n2v.addon.ready();
            let why = if view_busy { "Wait until training ends" } else if e.folder.is_none() { "Choose a folder" } else { "" };
            let r = ui.add_enabled(ready, egui::Button::new("Start"));
            if !why.is_empty() {
                r.clone().on_disabled_hover_text(why);
            }
            if r.clicked() {
                start = true;
            }
        });
        self.n2v.each.show = open || self.n2v.each.running();
        if start {
            self.start_n2v_each(ctx, files, series);
        }
    }

    fn start_n2v_each(&mut self, ctx: &egui::Context, files: Vec<PathBuf>, series: Option<Arc<fsb_engine::loader::Loaded>>) {
        let Some(folder) = self.n2v.each.folder.clone() else { return };
        let session = match self.n2v.session(ctx) {
            Ok(s) => s,
            Err(e) => {
                self.n2v.each.problem = Some(e);
                return;
            }
        };
        let work = match (self.n2v.each.source, series) {
            (Source::Frames, Some(s)) => {
                let nm = s.meta.scale.and_then(|sc| fsb_engine::nm_per_unit(&s.meta.unit).map(|u| u * sc));
                Work::Frames { file: s.path.clone(), channel: s.channel, w: s.meta.w, h: s.meta.h, nm, data: s.data.clone(), n: s.nframes }
            }
            (Source::Frames, None) => return,
            (Source::Ticked, _) => {
                let name = self.shown_channel_name();
                Work::Files { files, channel: Box::new(move |p| fsb_engine::loader::channel_named(p, name.as_deref())) }
            }
        };
        let settings = self.n2v.settings.clone();
        let to = SaveTo { kind: self.n2v.each.kind, folder, suffix: self.n2v.each.suffix.clone(), look: self.batch_look(), threads: self.batch_threads() };
        self.n2v.each.plan = (work.runs(), settings.steps);
        self.n2v.each.summary = None;
        self.n2v.each.problem = None;
        // The view's live image is of its own run, not of these.
        self.n2v.forget_live();
        let c = ctx.clone();
        let task = Task::spawn_named("n2v queue", move || c.request_repaint(), move |cx| queue::run_each(work, &settings, &session, cx, &|out, cx| save_out(out, &settings, &to, cx)));
        match task {
            Ok(t) => self.n2v.each.task = Some(t),
            Err(e) => self.n2v.each.problem = Some(e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsb_engine::n2v::stand_in;

    /// Each on its own over two files, through Batch's saving: each file's result is its own
    /// image denoised by the model just trained on it, in the one trainer.
    #[test]
    fn each_file_is_trained_denoised_and_saved() {
        use fsb_save::IfExists;
        use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
        let dir = std::env::temp_dir().join(format!("fsb_n2v_each_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let (h, w) = (96, 128);
        let mut files = Vec::new();
        let mut inputs = Vec::new();
        for (k, n) in [2usize, 1].into_iter().enumerate() {
            let img: Vec<f32> = (0..n * h * w).map(|i| ((i * (k + 3)) % 17) as f32).collect();
            let p = dir.join(format!("im{k}.tif"));
            let s = if n == 1 { fsb_save::Signal::image("HAADF", h, w, &img) } else { fsb_save::Signal::series("HAADF", n, h, w, &img) };
            export_tiff(&p, &s.calibrated(0.1, "nm"), &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &fsb_save::Job::new()).unwrap();
            files.push(p);
            inputs.push((n, img));
        }
        let (s, log) = stand_in::session(0);
        let s = Arc::new(s);
        let settings = Settings { steps: 10, crop: 80, holdout: 0.0, ..Default::default() };
        let look = fsb_engine::export::Look { colormap: fsb_engine::Colormap::TORCH, lo: 0.0, hi: 0.0, gamma: 1.0, scale_bar: true, percentiles: Some((0.5, 99.5)) };
        let to = SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_n2v".into(), look, threads: 2 };
        let work = Work::Files { files, channel: Box::new(|_: &std::path::Path| 0) };
        let s2 = s.clone();
        let mut t = Task::spawn(|| {}, move |cx| queue::run_each(work, &settings, &s2, cx, &|o, cx| save_out(o, &settings, &to, cx)));
        let Poll::Done(sum) = t.wait(Duration::from_secs(20)) else { panic!("the queue didn't end") };
        assert!(sum.failed.is_empty(), "{:?}", sum.failed);
        assert_eq!(sum.saved.len(), 2);
        for (k, (n, img)) in inputs.iter().enumerate() {
            let saved = fsb_engine::reader::open(&out.join(format!("im{k}_n2v.tif")), 0).unwrap();
            assert_eq!(saved.frames, *n);
            let got = saved.frames_up_to(*n).unwrap();
            assert!(got.iter().zip(img).all(|(a, b)| *a == 0.5 * b));
        }
        // Trained, then its frames denoised in the same trainer, file after file: never loaded
        // into another.
        assert_eq!(stand_in::commands(&log), ["train", "save", "denoise", "denoise", "train", "save", "denoise"]);
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
