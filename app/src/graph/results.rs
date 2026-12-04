//! What the Filters panel does with results: the frames of a video worked out in the background,
//! the notes beside the frame counter and a comparison, and a result handed over by the engine.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use fsb_engine::graph::{Asked, BoxId, Data, OutRef};
use fsb_engine::filters::Layer;
use fsb_engine::filters::video::{FrameStats, FrameWithAlso};
use fsb_engine::loader::Loaded;
use eframe::egui::{self, Pos2, Stroke};

use crate::picture::compare::{Came, Compare, FramePair, PairPlane, Probe, ViewMode, Which, side_note};
use crate::style::Pal;

use super::{LayerPanel, NO_RESIDUAL, Preview, RESULT_BIT, Stats, slow_note};
use super::asking::Arrived;

impl LayerPanel {
    /// Frames already processed with the present stack, so that saving doesn't repeat them.
    pub fn finished_frames(&self, nframes: usize) -> Vec<Option<Arc<Vec<f32>>>> {
        if self.runs.video_key.is_some() {
            return (0..nframes).map(|f| self.runs.video.finished_frame(f)).collect();
        }
        let mut out = vec![None; nframes];
        if nframes == 1 && !self.link.dirty && !self.link.waiting_full && self.link.pending.is_none() && !self.link.dragging_slider {
            // A slow layer must have finished on this image for the result to include it.
            let slow_done = self.active_rows().iter().filter(|l| l.on && l.filter.slow()).all(|l| {
                self.engine.run_status(BoxId(l.id)).is_some_and(|x| x.current && !x.running && x.complete) && self.engine.run_detail(BoxId(l.id)).is_some_and(|d| d.2.is_none())
            });
            // Only if what is on screen is the result of the stack as it is now.
            let exact = match (&self.source, &self.link.full) {
                (Some(src), Some(f)) => self.has_list((src.id.0, src.id.1)) && self.result_key(src).is_some_and(|key| f.key == key | RESULT_BIT),
                _ => false,
            };
            if slow_done && exact && self.link.errors.is_empty() {
                out[0] = self.link.full.as_ref().map(|f| f.data.clone());
            }
        }
        out
    }

    /// Whether playback or a held key may move on to this frame.
    pub fn frame_ready(&self, f: usize) -> bool {
        self.pick.before || self.runs.video_key.is_none() || self.runs.video.is_ready(f)
    }

    /// Whether this stack is processed for the whole video: always, unless it has a slow layer,
    /// which runs on all frames only when asked.
    pub(super) fn runs_as_video(&self, file: (u64, usize), layers: &[Layer]) -> bool {
        // A crop, bin or rotate: each frame is worked out as it is shown, as is a slow layer's.
        let src = self.source.as_ref().map(|s| s.info.clone()).unwrap_or_default();
        if Self::changes_size(layers, &src) {
            return false;
        }
        !layers.iter().any(|l| l.on && l.filter.slow()) || self.runs.whole.is_some_and(|w| self.whole_key(file) == Some(w))
    }

    /// Stop the background run and forget its frames.
    pub(super) fn stop_video(&mut self) {
        if self.runs.video_key.take().is_some() {
            self.runs.video.cancel();
        }
        self.runs.video_frame = None;
    }

    /// A note beside the frame counter when the whole video can't be kept.
    pub fn video_label(&self) -> String {
        match self.runs.video_key.and_then(|_| self.runs.video.status()) {
            Some(st) => st.limit.map_or(String::new(), |n| format!("  (keeps {n} frames)")),
            None => String::new(),
        }
    }

    /// Says what is on screen when it isn't the frame asked for. A comparison says so when it is
    /// still on an earlier frame, waiting for all its versions of this one.
    pub fn video_badge(&self, f: usize, cmp: &Compare) -> Option<String> {
        if self.pick.before {
            return None;
        }
        if cmp.probe.is_some() {
            let stopped = self.runs.video_key.is_some() && self.runs.video.is_paused() && !self.runs.video.is_ready(f);
            return cmp.shown_frame().filter(|s| *s != f).map(|s| if stopped { format!("Frame {} not processed  ·  showing {}", f + 1, s + 1) } else { format!("Processing frame {}  ·  showing {}", f + 1, s + 1) });
        }
        if self.runs.video_key.is_none() {
            return self.slow_note_upto(usize::MAX);
        }
        if self.runs.video.is_paused() && !self.runs.video.is_ready(f) {
            return Some(match &self.runs.video_frame {
                Some(v) => format!("Frame {} not processed  ·  showing {}", f + 1, v.frame + 1),
                None => format!("Frame {} not processed", f + 1),
            });
        }
        match &self.runs.video_frame {
            Some(v) if v.frame == f => None,
            Some(v) => Some(format!("Processing frame {}  ·  showing {}", f + 1, v.frame + 1)),
            None if self.link.full.is_some() || self.link.preview.is_some() => Some(format!("Processing frame {}", f + 1)),
            None => Some(format!("Processing frame {}  ·  showing original", f + 1)),
        }
    }

    /// A comparison in view `mode` is taken from the background run of the video, frame by frame.
    pub(super) fn run_compares(&self, mode: ViewMode) -> bool {
        self.runs.video_key.is_some() && from_run(mode) && self.pick.more.is_empty()
    }

    /// Once a frame, while the background run keeps what the comparison shows: its versions of
    /// frame `f`. Those of the frame before stay on screen until all of frame `f`'s are there.
    pub(super) fn update_pair(&mut self, f: usize, raw: &Arc<Loaded>, cmp: &mut Compare, max_side: usize) {
        let (Some(key), Some(probe), Some(src)) = (self.runs.video_key.filter(|_| from_run(cmp.mode)), cmp.probe.clone(), self.source.clone()) else {
            cmp.pair = None;
            return;
        };
        let Some(end) = self.asking(&src).map(|a| a.end().clone()) else {
            cmp.pair = None;
            return;
        };
        let residual = cmp.mode == ViewMode::Residual;
        let tag = pair_tag(key, &probe, residual);
        if cmp.pair.as_ref().is_some_and(|p| p.tag != tag) {
            cmp.pair = None;
        }
        if cmp.pair.as_ref().is_some_and(|p| p.frame == f) {
            return;
        }
        let Some(set) = self.runs.video.frame_with_also(f) else { return };
        let Some(found) = pair_versions(&set, &probe, &end, residual, self.runs.video.stats()) else { return };
        let (w, h) = (src.info.w, src.info.h);
        if found.iter().flatten().any(|v| v.0.len() != w * h) {
            return;
        }
        let mut planes: [Option<PairPlane>; 3] = Default::default();
        let mut stats: [Option<Stats>; 3] = Default::default();
        for (i, v) in found.into_iter().enumerate() {
            let Some((data, st)) = v else { continue };
            stats[i] = st.map(|s| Stats { sorted: s.sorted, hist: s.hist, hist_range: s.hist_range });
            let reduced = super::step::reduced_for_gpu(&data, w, h, max_side);
            planes[i] = Some(PairPlane { data, w, h, reduced });
        }
        // The file's own image keeps its own contrast.
        if probe.from_file {
            stats[0] = Some(self.image_stats(raw));
        }
        cmp.pair = Some(FramePair { frame: f, tag, planes, stats });
    }

    /// What the first of the lowest `upto` layers with something to say about its slow run says.
    fn slow_note_upto(&self, upto: usize) -> Option<String> {
        self.active_rows().iter().filter(|l| l.on).take(upto).filter(|l| l.filter.slow()).find_map(|l| slow_note(l.filter.name(), self.engine.run_status(BoxId(l.id)), self.runs.slow_want.contains(&BoxId(l.id))))
    }

    /// What a comparison's label should add for this version: that it is waiting, is a quick
    /// preview, or that a slow layer in it hasn't run.
    pub fn compare_note(&self, w: Which, cmp: &Compare) -> Option<String> {
        let source = self.source.as_ref()?;
        let probe = cmp.probe.as_ref()?;
        if w == Which::Residual && cmp.no_residual {
            return Some(NO_RESIDUAL.to_string());
        }
        // How many switched-on rows are below the version.
        let out = probe.out_of(w).unwrap_or(&probe.after);
        let upto = self.asking(source).and_then(|a| a.points.iter().position(|o| o == out)).unwrap_or(0);
        side_note(cmp.state_of(w, source.id), self.link.waiting_full || self.link.dirty, self.slow_note_upto(upto))
    }

    /// Finished frames, marked under the frame slider like a video buffer bar.
    pub fn draw_frame_bar(&self, ui: &egui::Ui, slider: &egui::Response, nf: usize, p: &Pal) {
        if self.runs.video_key.is_none() || nf < 2 {
            return;
        }
        let Some(st) = self.runs.video.status() else { return };
        let r = slider.rect;
        let inset = r.height() / 2.5;
        let (x0, x1, y) = (r.left() + inset, r.right() - inset, r.bottom() - 1.5);
        let at = |f: f32| x0 + (x1 - x0) * f / (nf - 1) as f32;
        let painter = ui.painter();
        painter.line_segment([Pos2::new(x0, y), Pos2::new(x1, y)], Stroke::new(2.0, p.line2));
        for (a, b) in self.runs.video.ready_runs() {
            painter.line_segment([Pos2::new(at(a as f32) - 0.5, y), Pos2::new(at(b as f32) + 0.5, y)], Stroke::new(2.0, p.accent));
        }
        if slider.hovered() {
            let t = match st.limit {
                Some(n) => format!("{} of {} frames processed  ·  {n} kept", st.done, st.total),
                None => format!("{} of {} frames processed", st.done, st.total),
            };
            egui::Tooltip::always_open(ui.ctx().clone(), ui.layer_id(), slider.id.with("buffer"), egui::PopupAnchor::Pointer).show(|ui| {
                ui.label(t);
            });
        }
    }

    pub(super) fn clear_results(&mut self) {
        self.link.scan_now = None;
        self.link.plot_now = None;
        self.link.comp_now = None;
        self.link.answered = None;
        self.link.full = None;
        self.link.full_stats = None;
        self.link.pending = None;
        self.link.preview = None;
        self.link.colour.clear();
        self.link.waiting_full = false;
    }

    /// Takes in a request's results: the list's result, what its rows said, and a comparison.
    pub(super) fn take(&mut self, mut p: Arrived, template: &Arc<Loaded>, cmp: &mut Compare) {
        if let Some((probe, sides, more)) = p.compare.take() {
            cmp.take_with(probe, sides, more, p.full, template, p.source.2, RESULT_BIT);
        }
        self.link.errors = p.errors.iter().cloned().collect();
        self.link.notes.extend(p.notes.iter().cloned());
        self.link.version += 1;
        self.link.colour.take(p.colour.clone(), p.full);
        crate::dev::trace::got(&p, self.link.version);
        let stats = Stats { sorted: Arc::new(p.stats.sorted), hist: Arc::new(p.stats.hist), hist_range: p.stats.hist_range };
        if !p.full {
            self.link.preview = Some(Preview { plane: p.plane, rect: p.rect, step: p.step, version: self.link.version, stats });
            return;
        }
        self.link.waiting_full = false;
        self.link.answered = Some(p.content);
        let key = p.key | RESULT_BIT;
        if self.link.full.as_ref().is_some_and(|f| f.key == key) {
            self.link.preview = None;
            self.link.pending = None;
            return;
        }
        let (small, small_wh) = p.stats.small;
        // The result's own size and pixel size: a crop, bin or rotate changes them.
        let meta = crate::picture::compare::result_meta(template, &p.info);
        let l = Loaded {
            key,
            channel: 0,
            path: template.path.clone(),
            meta,
            data: p.plane.data.to_arc(),
            nframes: 1,
            small,
            small_wh,
            complete: true,
            shown_now: false,
            sorted: stats.sorted.to_vec(),
            hist: stats.hist.to_vec(),
            hist_range: stats.hist_range,
            read_ms: 0.0,
            stats_ms: 0.0,
            version: 0,
        };
        self.link.pending = Some(Arc::new(l));
        self.link.offered = false;
    }
}

/// A comparison in this view can be taken from the background run of a video: the five views
/// on the bar. A filter's own views draw what its tools find on the frame, and those wait while a
/// video plays.
pub(super) fn from_run(mode: ViewMode) -> bool {
    !matches!(mode, ViewMode::Layer(_))
}

/// What the background run keeps of each frame besides the list's end, for a comparison of
/// `probe`: Before unless it is the file's own image, After unless it is the list's end, and with
/// the Residual on screen, their difference.
pub(super) fn pair_asks(probe: &Probe, end: &OutRef, residual: bool) -> Vec<Asked> {
    let mut asks = Vec::new();
    let mut add = |a: Asked| {
        if !asks.contains(&a) {
            asks.push(a);
        }
    };
    if !probe.from_file {
        add(Asked::Output(probe.before.clone()));
    }
    if probe.after != *end {
        add(Asked::Output(probe.after.clone()));
    }
    if residual {
        add(Asked::Difference(probe.before.clone(), probe.after.clone()));
    }
    asks
}

/// One of a comparison's versions of a frame, with the contrast statistics of that version.
type Version = (Arc<Vec<f32>>, Option<FrameStats>);

/// A comparison's versions of one frame, from what the background run keeps of it (see
/// [`pair_asks`]): Before, After and Residual. Before is None when it is the file's own image,
/// and Residual when it isn't kept. `out_stats` are those of the list's end. None if any of them
/// is missing.
pub(super) fn pair_versions(set: &FrameWithAlso, probe: &Probe, end: &OutRef, residual: bool, out_stats: Option<FrameStats>) -> Option<[Option<Version>; 3]> {
    let kept = |ask: Asked| set.also.iter().find(|a| a.0 == ask).map(|a| (a.1.clone(), a.2.clone()));
    let before = if probe.from_file { None } else { Some(kept(Asked::Output(probe.before.clone()))?) };
    let after = if probe.after == *end { (set.out.clone(), out_stats) } else { kept(Asked::Output(probe.after.clone()))? };
    let difference = if residual { Some(kept(Asked::Difference(probe.before.clone(), probe.after.clone()))?) } else { None };
    Some([before, Some(after), difference])
}

/// What a comparison's versions of a frame, worked out by the window, are to the background run:
/// each whole one with its contrast statistics.
pub(super) fn offered_versions(probe: &Probe, sides: &[Option<Came>; 3]) -> Vec<(Asked, Arc<Vec<f32>>, FrameStats)> {
    let asks = [Asked::Output(probe.before.clone()), Asked::Output(probe.after.clone()), Asked::Difference(probe.before.clone(), probe.after.clone())];
    asks.into_iter()
        .zip(sides)
        .enumerate()
        .filter_map(|(i, (a, s))| {
            // The file's own image is never kept.
            if i == 0 && probe.from_file {
                return None;
            }
            let s = &s.as_ref()?.shown;
            let (Ok(Data::Image(i)), Some(st)) = (&s.data, &s.stats) else { return None };
            if i.part.step != 1 || i.part.rect != [0, 0, i.info.w, i.info.h] {
                return None;
            }
            let st = FrameStats { sorted: Arc::new(st.sorted.clone()), hist: Arc::new(st.hist.clone()), hist_range: st.hist_range };
            Some((a, i.frame(0).data.to_arc(), st))
        })
        .collect()
}

/// What a comparison's versions from the background run were made for.
fn pair_tag(key: u64, probe: &Probe, residual: bool) -> u64 {
    let mut h = DefaultHasher::new();
    (key, &probe.before, &probe.after, probe.from_file, residual).hash(&mut h);
    h.finish()
}

