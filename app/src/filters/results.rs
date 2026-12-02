//! What the Filters panel does with results: the frames of a video worked out in the background,
//! the notes beside the frame counter and a comparison, and a result handed over by the engine.

use std::sync::Arc;

use fsb_engine::graph::BoxId;
use fsb_engine::layers::Layer;
use fsb_engine::loader::Loaded;
use eframe::egui::{self, Pos2, Stroke};

use crate::picture::compare::{Compare, Which, side_note};
use crate::style::Pal;

use super::{LayerPanel, NO_RESIDUAL, Preview, RESULT_BIT, Stats, slow_note};
use super::asking::Arrived;

impl LayerPanel {
    /// Frames already processed with the present stack, so that saving doesn't repeat them.
    pub fn finished_frames(&self, nframes: usize) -> Vec<Option<Arc<Vec<f32>>>> {
        if self.video_key.is_some() {
            return (0..nframes).map(|f| self.video.finished_frame(f)).collect();
        }
        let mut out = vec![None; nframes];
        if nframes == 1 && !self.dirty && !self.waiting_full && self.pending.is_none() && !self.dragging_slider {
            // A slow layer must have finished on this image for the result to include it.
            let slow_done = self.active_rows().iter().filter(|l| l.on && l.filter.slow()).all(|l| {
                self.engine.run_status(BoxId(l.id)).is_some_and(|x| x.current && !x.running && x.complete) && self.engine.run_detail(BoxId(l.id)).is_some_and(|d| d.2.is_none())
            });
            // Only if what is on screen is the result of the stack as it is now.
            let exact = match (&self.source, &self.full) {
                (Some(src), Some(f)) => self.has_list((src.id.0, src.id.1)) && self.result_key(src).is_some_and(|key| f.key == key | RESULT_BIT),
                _ => false,
            };
            if slow_done && exact && self.errors.is_empty() {
                out[0] = self.full.as_ref().map(|f| f.data.clone());
            }
        }
        out
    }

    /// Whether playback or a held key may move on to this frame.
    pub fn frame_ready(&self, f: usize) -> bool {
        self.before || self.video_key.is_none() || self.video.is_ready(f)
    }

    /// Whether this stack is processed for the whole video: always, unless it has a slow layer,
    /// which runs on all frames only when asked.
    pub(super) fn runs_as_video(&self, file: (u64, usize), layers: &[Layer]) -> bool {
        // A crop, bin or rotate: each frame is worked out as it is shown, as is a slow layer's.
        let src = self.source.as_ref().map(|s| s.info.clone()).unwrap_or_default();
        if Self::changes_size(layers, &src) {
            return false;
        }
        !layers.iter().any(|l| l.on && l.filter.slow()) || self.whole.is_some_and(|w| self.whole_key(file) == Some(w))
    }

    /// Stop the background run and forget its frames.
    pub(super) fn stop_video(&mut self) {
        if self.video_key.take().is_some() {
            self.video.cancel();
        }
        self.video_frame = None;
    }

    /// A note beside the frame counter when the whole video can't be kept.
    pub fn video_label(&self) -> String {
        match self.video_key.and_then(|_| self.video.status()) {
            Some(st) => st.limit.map_or(String::new(), |n| format!("  (keeps {n} frames)")),
            None => String::new(),
        }
    }

    /// Says what is on screen when it isn't the frame asked for.
    pub fn video_badge(&self, f: usize) -> Option<String> {
        if self.before {
            return None;
        }
        if self.video_key.is_none() {
            return self.slow_note_upto(usize::MAX);
        }
        if self.video.is_paused() && !self.video.is_ready(f) {
            return Some(match &self.video_frame {
                Some(v) => format!("Frame {} not processed  ·  showing {}", f + 1, v.frame + 1),
                None => format!("Frame {} not processed", f + 1),
            });
        }
        match &self.video_frame {
            Some(v) if v.frame == f => None,
            Some(v) => Some(format!("Processing frame {}  ·  showing {}", f + 1, v.frame + 1)),
            None if self.full.is_some() || self.preview.is_some() => Some(format!("Processing frame {}", f + 1)),
            None => Some(format!("Processing frame {}  ·  showing original", f + 1)),
        }
    }

    /// What the first of the lowest `upto` layers with something to say about its slow run says.
    fn slow_note_upto(&self, upto: usize) -> Option<String> {
        self.active_rows().iter().filter(|l| l.on).take(upto).filter(|l| l.filter.slow()).find_map(|l| slow_note(l.filter.name(), self.engine.run_status(BoxId(l.id)), self.slow_want.contains(&BoxId(l.id))))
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
        let out = if w == Which::Before { &probe.before } else { &probe.after };
        let upto = self.asking(source).and_then(|a| a.points.iter().position(|o| o == out)).unwrap_or(0);
        side_note(cmp.state_of(w, source.id), self.waiting_full || self.dirty, self.slow_note_upto(upto))
    }

    /// Finished frames, marked under the frame slider like a video buffer bar.
    pub fn draw_frame_bar(&self, ui: &egui::Ui, slider: &egui::Response, nf: usize, p: &Pal) {
        if self.video_key.is_none() || nf < 2 {
            return;
        }
        let Some(st) = self.video.status() else { return };
        let r = slider.rect;
        let inset = r.height() / 2.5;
        let (x0, x1, y) = (r.left() + inset, r.right() - inset, r.bottom() - 1.5);
        let at = |f: f32| x0 + (x1 - x0) * f / (nf - 1) as f32;
        let painter = ui.painter();
        painter.line_segment([Pos2::new(x0, y), Pos2::new(x1, y)], Stroke::new(2.0, p.line2));
        for (a, b) in self.video.ready_runs() {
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
        self.full = None;
        self.full_stats = None;
        self.pending = None;
        self.preview = None;
        self.waiting_full = false;
    }

    /// Takes in a request's results: the list's result, what its rows said, and a comparison.
    pub(super) fn take(&mut self, mut p: Arrived, template: &Arc<Loaded>, cmp: &mut Compare) {
        if let Some((probe, sides)) = p.compare.take() {
            cmp.take(probe, sides, p.full, template, p.source.2, RESULT_BIT);
        }
        self.errors = p.errors.iter().cloned().collect();
        self.notes.extend(p.notes.iter().cloned());
        self.version += 1;
        crate::dev::trace::got(&p, self.version);
        let stats = Stats { sorted: Arc::new(p.stats.sorted), hist: Arc::new(p.stats.hist), hist_range: p.stats.hist_range };
        if !p.full {
            self.preview = Some(Preview { plane: p.plane, rect: p.rect, step: p.step, version: self.version, stats });
            return;
        }
        self.waiting_full = false;
        let key = p.key | RESULT_BIT;
        if self.full.as_ref().is_some_and(|f| f.key == key) {
            self.preview = None;
            self.pending = None;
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
        self.pending = Some(Arc::new(l));
        self.offered = false;
    }
}
