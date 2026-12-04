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

    /// Says what is on screen when it isn't the frame asked for. A comparison says so when it is
    /// still on an earlier frame, waiting for all its versions of this one.
    pub fn video_badge(&self, f: usize, cmp: &Compare) -> Option<String> {
        if self.before {
            return None;
        }
        if cmp.probe.is_some() {
            let stopped = self.video_key.is_some() && self.video.is_paused() && !self.video.is_ready(f);
            return cmp.shown_frame().filter(|s| *s != f).map(|s| if stopped { format!("Frame {} not processed  ·  showing {}", f + 1, s + 1) } else { format!("Processing frame {}  ·  showing {}", f + 1, s + 1) });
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

    /// A comparison in view `mode` is taken from the background run of the video, frame by frame.
    pub(super) fn run_compares(&self, mode: ViewMode) -> bool {
        self.video_key.is_some() && from_run(mode) && self.more.is_empty()
    }

    /// Once a frame, while the background run keeps what the comparison shows: its versions of
    /// frame `f`. Those of the frame before stay on screen until all of frame `f`'s are there.
    pub(super) fn update_pair(&mut self, f: usize, raw: &Arc<Loaded>, cmp: &mut Compare, max_side: usize) {
        let (Some(key), Some(probe), Some(src)) = (self.video_key.filter(|_| from_run(cmp.mode)), cmp.probe.clone(), self.source.clone()) else {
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
        let Some(set) = self.video.frame_with_also(f) else { return };
        let Some(found) = pair_versions(&set, &probe, &end, residual, self.video.stats()) else { return };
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
        let out = probe.out_of(w).unwrap_or(&probe.after);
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
        self.scan_now = None;
        self.plot_now = None;
        self.comp_now = None;
        self.answered = None;
        self.full = None;
        self.full_stats = None;
        self.pending = None;
        self.preview = None;
        self.colour.clear();
        self.waiting_full = false;
    }

    /// Takes in a request's results: the list's result, what its rows said, and a comparison.
    pub(super) fn take(&mut self, mut p: Arrived, template: &Arc<Loaded>, cmp: &mut Compare) {
        if let Some((probe, sides, more)) = p.compare.take() {
            cmp.take_with(probe, sides, more, p.full, template, p.source.2, RESULT_BIT);
        }
        self.errors = p.errors.iter().cloned().collect();
        self.notes.extend(p.notes.iter().cloned());
        self.version += 1;
        self.colour.take(p.colour.clone(), p.full);
        crate::dev::trace::got(&p, self.version);
        let stats = Stats { sorted: Arc::new(p.stats.sorted), hist: Arc::new(p.stats.hist), hist_range: p.stats.hist_range };
        if !p.full {
            self.preview = Some(Preview { plane: p.plane, rect: p.rect, step: p.step, version: self.version, stats });
            return;
        }
        self.waiting_full = false;
        self.answered = Some(p.content);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use fsb_engine::graph::{Files, FileId, FileSpec, Graph, OnDisk};
    use fsb_engine::filters::video::{Video, process_output};
    use fsb_engine::filters::{ImageInfo, Plane, Stop, ViewKind};

    use crate::filters::asking::Source;
    use crate::picture::compare::SideState;

    fn out(node: u64) -> OutRef {
        OutRef::new(BoxId(node), "result")
    }

    #[test]
    fn the_run_keeps_only_what_the_comparison_lacks() {
        let end = out(3);
        // The lowest filter of three: its input is the file's own image, always there.
        let lowest = Probe { before: out(0), after: out(1), from_file: true, more: Vec::new() };
        assert_eq!(pair_asks(&lowest, &end, false), vec![Asked::Output(out(1))]);
        // The top filter: After is the list's end, which the run keeps anyway.
        let top = Probe { before: out(2), after: end.clone(), from_file: false, more: Vec::new() };
        assert_eq!(pair_asks(&top, &end, false), vec![Asked::Output(out(2))]);
        let both = Probe { before: out(0), after: end.clone(), from_file: true, more: Vec::new() };
        assert!(pair_asks(&both, &end, false).is_empty(), "Split image on a single filter needs nothing more");
        // With the Residual on screen, their difference too.
        assert_eq!(pair_asks(&both, &end, true), vec![Asked::Difference(out(0), end.clone())]);
        // A selected filter switched off: one point, asked for once.
        let off = Probe { before: out(1), after: out(1), from_file: false, more: Vec::new() };
        assert_eq!(pair_asks(&off, &end, false), vec![Asked::Output(out(1))]);
        // A filter's own views are worked out from tools that wait while a video plays.
        assert!(from_run(ViewMode::SplitFft) && from_run(ViewMode::Residual));
        assert!(!from_run(ViewMode::Layer(ViewKind::Marks)));
    }

    #[test]
    fn a_frame_s_versions_come_together_or_not_at_all() {
        let end = out(3);
        let v = |x: f32| Arc::new(vec![x; 4]);
        let st = |x: f32| Some(FrameStats { sorted: Arc::new(vec![x]), hist: Arc::new(vec![1]), hist_range: (0.0, 1.0) });
        let probe = Probe { before: out(1), after: out(2), from_file: false, more: Vec::new() };
        let set = FrameWithAlso { out: v(3.0), also: vec![(Asked::Output(out(2)), v(2.0), st(2.0)), (Asked::Output(out(1)), v(1.0), st(1.0))] };
        let [b, a, r] = pair_versions(&set, &probe, &end, false, st(3.0)).unwrap();
        assert_eq!((b.unwrap().0[0], a.unwrap().0[0]), (1.0, 2.0));
        assert!(r.is_none());
        // The residual asked for but not kept: nothing yet.
        assert!(pair_versions(&set, &probe, &end, true, st(3.0)).is_none());
        // After is the list's end, with its statistics; Before the file's own image.
        let top = Probe { before: out(0), after: end.clone(), from_file: true, more: Vec::new() };
        let [b, a, _] = pair_versions(&set, &top, &end, false, st(3.0)).unwrap();
        let (a, s) = a.unwrap();
        assert!(b.is_none() && Arc::ptr_eq(&a, &set.out) && s.unwrap().sorted[0] == 3.0);
    }

    const W: usize = 20;
    const H: usize = 12;
    const N: usize = 3;

    fn series() -> Arc<Vec<f32>> {
        Arc::new((0..W * H * N).map(|i| ((i * 29) % 83) as f32 + (i / (W * H)) as f32 * 11.0).collect())
    }

    /// A series of `N` frames on screen at frame `f`, with Gaussian then Median, and its
    /// background run.
    fn panel_on(f: usize) -> (LayerPanel, Arc<Source>, Arc<Loaded>) {
        let mut p = LayerPanel::new(&egui::Context::default(), &crate::Args::default());
        // Room for one frame only: the run works on the frame it is told to, and no other.
        p.video = Video::new(1, 1, Box::new(|| {}));
        let info = ImageInfo { w: W, h: H, channels: vec!["HAADF".into()], ..Default::default() };
        let data = series();
        let src = Arc::new(Source { id: (1, 0, f), version: 0, info: info.clone(), plane: Plane::frame_of(data.clone(), W, H, f), path: PathBuf::new(), frames: N });
        p.know_channels(1, &info.channels);
        for id in ["gaussian", "median"] {
            p.add_row((1, 0), Layer::new(p.reg.get(id).unwrap(), &info));
        }
        p.source = Some(src.clone());
        let meta = fsb_engine::thumb::ThumbMeta { w: W, h: H, frames: N, ..Default::default() };
        let raw = Arc::new(Loaded { key: 1, channel: 0, path: PathBuf::new(), meta, data: data.clone(), nframes: N, small: Vec::new(), small_wh: (0, 0), complete: true, shown_now: false, sorted: vec![0.0, 1.0], hist: vec![1], hist_range: (0.0, 1.0), read_ms: 0.0, stats_ms: 0.0, version: 0 });
        let job = p.video_job(&src, data, N).unwrap();
        p.video_key = Some(p.video.start(job, f, false));
        (p, src, raw)
    }

    /// Frame `f` after the first `rows` filters, worked out on its own.
    fn by_itself(p: &LayerPanel, src: &Source, f: usize, rows: usize) -> Vec<f32> {
        let file = FileId { key: 9, path: PathBuf::new(), version: 0 };
        let mut disk = OnDisk::new();
        disk.tell_like(&file, &["image".to_string()], &src.info, 1);
        disk.hold(&file, "image", 0, &Plane::frame_of(series(), W, H, f));
        let files: Arc<dyn Files> = Arc::new(disk);
        let (graph, out) = Graph::of_list(FileSpec::Fixed(file), "image", &p.as_layers((1, 0))[..rows]);
        match process_output(&Arc::new(graph), &files, None, &out, 0, None, &Stop::never(), false, true).unwrap().0 {
            Ok(i) => i.data.to_vec(),
            Err(_) => panic!("no result"),
        }
    }

    fn wait_ready(p: &LayerPanel, f: usize) {
        let t = Instant::now();
        while !p.video.is_ready(f) {
            assert!(t.elapsed() < Duration::from_secs(30), "frame {f} never ready");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_comparison_on_a_video_moves_to_a_frame_only_with_all_its_versions() {
        let (mut p, src, raw) = panel_on(1);
        let a = p.asking(&src).unwrap();
        // Gaussian, the lower filter, in Split image: its input is the file's own image.
        let mut cmp = Compare::default();
        cmp.mode = ViewMode::SplitImage;
        let probe = Probe { before: a.point(0).clone(), after: a.point(1).clone(), from_file: true, more: Vec::new() };
        cmp.set_probe(Some(probe.clone()));
        p.video.set_also(pair_asks(&probe, a.end(), false));
        assert!(p.run_compares(cmp.mode));
        wait_ready(&p, 1);
        p.update_pair(1, &raw, &mut cmp, 8192);
        let pair = cmp.pair.as_ref().unwrap();
        assert_eq!(pair.frame, 1);
        assert!(pair.planes[0].is_none() && pair.stats[0].is_some(), "the file's own image, with its own contrast");
        assert_eq!(*pair.planes[1].as_ref().unwrap().data, by_itself(&p, &src, 1, 1));
        assert_eq!(cmp.shown_frame(), Some(1));
        let (_, before) = cmp.pixels_of(Which::Before, &raw, 1, None).unwrap();
        assert_eq!(before.offset, W * H, "the file's own image on the same frame");
        assert!(p.video_badge(1, &cmp).is_none());
        // Frame 2 asked for but not ready: frame 1's versions stay, the file's own image with them.
        p.update_pair(2, &raw, &mut cmp, 8192);
        assert_eq!(cmp.shown_frame(), Some(1));
        let (_, before) = cmp.pixels_of(Which::Before, &raw, 2, None).unwrap();
        assert_eq!(before.offset, W * H);
        assert_eq!(p.video_badge(2, &cmp).as_deref(), Some("Processing frame 3  ·  showing 2"));
        // Once it is, both move.
        p.video.set_focus(2);
        wait_ready(&p, 2);
        p.update_pair(2, &raw, &mut cmp, 8192);
        assert_eq!(cmp.shown_frame(), Some(2));
        assert_eq!(*cmp.pair.as_ref().unwrap().planes[1].as_ref().unwrap().data, by_itself(&p, &src, 2, 1));
        assert_eq!(cmp.pixels_of(Which::Before, &raw, 2, None).unwrap().1.offset, 2 * W * H);
        // Median, the top filter, with its residual: Before is Gaussian's output, After the end.
        let probe = Probe { before: a.point(1).clone(), after: a.end().clone(), from_file: false, more: Vec::new() };
        cmp.mode = ViewMode::Residual;
        cmp.set_probe(Some(probe.clone()));
        assert!(cmp.pair.is_none(), "another comparison's versions go");
        p.video.set_also(pair_asks(&probe, a.end(), true));
        wait_ready(&p, 2);
        p.update_pair(2, &raw, &mut cmp, 8192);
        let (g, m) = (by_itself(&p, &src, 2, 1), by_itself(&p, &src, 2, 2));
        let pair = cmp.pair.as_ref().unwrap();
        assert_eq!(*pair.planes[0].as_ref().unwrap().data, g);
        assert_eq!(*pair.planes[1].as_ref().unwrap().data, m);
        let diff: Vec<f32> = g.iter().zip(&m).map(|(x, y)| x - y).collect();
        assert_eq!(*pair.planes[2].as_ref().unwrap().data, diff);
        assert_eq!(cmp.value_at(Which::Residual, 3, 2), Some(diff[2 * W + 3]));
        assert_eq!(cmp.state_of(Which::After, (1, 0, 2)), SideState::Finished);
        // A filter's own view isn't taken from the run.
        cmp.mode = ViewMode::Layer(ViewKind::Marks);
        p.update_pair(2, &raw, &mut cmp, 8192);
        assert!(cmp.pair.is_none());
    }
}
