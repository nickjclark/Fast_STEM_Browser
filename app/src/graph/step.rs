//! The Filters panel once a frame: following the image on screen, sending changes to the engine,
//! starting slow filters and a video's background run, and taking in results.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use fsb_engine::graph::{BoxId, FileId, OnScreen};
use fsb_engine::filters::video;
use fsb_engine::filters::{ImageInfo, Layer, Plane, Value};
use fsb_engine::loader::Loaded;
use eframe::egui::{self, Pos2, Rect};

use crate::history::History;
use crate::picture::compare::{Compare, Shows, ViewMode};
use crate::picture::view::Gpu;
use crate::tools::marks::Spots;

use super::follow::{Opening, Seen};
use super::{LayerPanel, ReducedFrame, Stats, VideoFrame, follow};
use super::asking::{ScanNow, Source};
use super::results::{from_run, offered_versions, pair_asks};

/// The left-out list a Patch-PCA refit renumbered, if the settings should take it now: each list
/// a refit hands back is taken once. The report keeps its list until the next refit, so taking it
/// every frame undid any component left out or put back after a refit. A run that kept the fit
/// reports no list, which ends the note: a later refit is taken even when its list is the same.
fn refit_left_out(taken: &mut HashMap<u64, Vec<usize>>, layer: u64, report: Option<Vec<usize>>, now: &[usize]) -> Option<Vec<usize>> {
    let Some(out) = report else {
        taken.remove(&layer);
        return None;
    };
    if taken.get(&layer) == Some(&out) {
        return None;
    }
    taken.insert(layer, out.clone());
    (out.as_slice() != now).then_some(out)
}

/// What the panel reads of the window for its step.
pub(crate) struct StepIn<'a> {
    pub ctx: &'a egui::Context,
    /// The image on screen when it is the selected file's, in the selected channel: what the panel
    /// follows. None if there is none.
    pub shown: Option<Arc<Loaded>>,
    /// No image will arrive: the selected file can't be read, or is offline.
    pub unreadable: bool,
    /// The frame on screen.
    pub frame: usize,
    /// A video is playing.
    pub playing: bool,
    /// The browser's selection, and how many files it lists.
    pub browse: (usize, usize),
    /// The file's other channels the loader holds, each with its pixel size as set by hand.
    pub siblings: Vec<Arc<Loaded>>,
}

/// What the step changes of the window: the picture's comparison, the graphics card's copies, the
/// history, and the spot marks.
pub(crate) struct StepWith<'a> {
    pub cmp: &'a mut Compare,
    pub gpu: &'a Gpu,
    pub shows: &'a mut Option<Shows>,
    pub marks: &'a mut Spots,
    pub history: &'a mut History,
}

impl LayerPanel {
    fn layer_source(s: &Arc<Loaded>, frame: usize) -> Arc<Source> {
        let f = frame.min(s.nframes.saturating_sub(1));
        let (w, h) = (s.meta.w, s.meta.h);
        // A frame of a series is handed over where it lies in the series' pixels: never copied
        // here, on the window's thread (7 ms at 4096 x 4096).
        let plane = if s.nframes == 1 { Plane { w, h, data: s.data.clone().into() } } else { Plane::frame_of(s.data.clone(), w, h, f) };
        let info = ImageInfo::of(s);
        Arc::new(Source { id: (s.key, s.channel, f), version: s.version, info, plane, path: s.path.clone(), frames: s.meta.frames.max(s.nframes) })
    }

    /// The file's other channels the loader holds, as the engine is handed them: each at the frame
    /// `f`, or whole if it is one image. A series of fewer frames than `f` is left out.
    fn sibling_sources(siblings: &[Arc<Loaded>], f: usize) -> Vec<Arc<Source>> {
        siblings
            .iter()
            .filter_map(|l| {
                let (w, h) = (l.meta.w, l.meta.h);
                let plane = if l.nframes == 1 && l.meta.frames <= 1 {
                    Plane { w, h, data: l.data.clone().into() }
                } else if f < l.nframes {
                    Plane::frame_of(l.data.clone(), w, h, f)
                } else {
                    return None;
                };
                Some(Arc::new(Source { id: (l.key, l.channel, f), version: l.version, info: ImageInfo::of(l), plane, path: l.path.clone(), frames: l.meta.frames.max(l.nframes) }))
            })
            .collect()
    }

    /// Once a frame: follow the image shown, send changes to the engine, take in results.
    /// The file reached looking at images is given the filters of the last image file left with
    /// any, fitted to it, unless it has filters of its own (`has_own`).
    fn arrive_with(&mut self, s: &Arc<Loaded>, to: (u64, usize), has_own: bool, history: &mut History) {
        self.carry_from(s, to, has_own, &None, history);
    }

    fn carry_from(&mut self, s: &Arc<Loaded>, to: (u64, usize), has_own: bool, seen: &Seen, history: &mut History) {
        if has_own {
            return;
        }
        let Some((left, from_info)) = self.follow.source(seen, to).filter(|l| self.has_filters(l.0.0)) else { return };
        let file = FileId { key: s.key, path: s.path.clone(), version: s.version };
        let parked = self.follow.parked_boxes();
        if let Some((print, off, slow)) = self.carry_graph(left.0, &from_info, &file, &ImageInfo::of(s), s.nframes, &parked) {
            self.follow.took_graph(to.0, print, &off, &slow);
            self.pick.canvas.carry_view(left.0, to.0);
            history.window_graph(to.0);
        }
    }

    /// A file reached while looking at a scan or spectrum image opens on the same one, once the
    /// file has said what it holds, and has the graph of the last file left looking at it. If it
    /// does not hold it, it is as if the images had been looked at.
    pub(crate) fn opens_on(&mut self, s: &Arc<Loaded>, history: &mut History) {
        let Some((op, seen)) = self.opening_known(s.key) else { return };
        let to = (s.key, s.channel);
        self.carry_from(s, to, !op.carry, &seen, history);
        // A file that was left on something of its own is found as it was left.
        if let Some(key) = seen.filter(|_| self.recipe(s.key).is_none_or(|r| r.shown().is_none())) {
            self.pick_output(to, &key, &s.meta.channels);
        }
    }

    /// Once a frame: follow the image shown, send changes to the engine, take in results.
    pub(crate) fn step(&mut self, inp: StepIn, w: StepWith) {
        let ctx = inp.ctx;
        self.second_step(ctx);
        let shown = inp.shown.clone();
        let Some(s) = shown else {
            if self.source.take().is_some() {
                self.clear_results();
                self.engine.clear();
                self.stop_video();
            }
            // No image will arrive, so the arrow keys go back to moving between files.
            if inp.unreadable && self.pick.has_selection() {
                self.deselect();
            }
            return;
        };
        self.opens_on(&s, w.history);
        let f = inp.frame.min(s.nframes.saturating_sub(1));
        // A new version (a 4D detector, a pixel size set by hand) is a new image to work on, of
        // the same frame. It used to be added to the frame number, and the comparisons then read
        // that "frame" from the image's pixels, past their end: the viewer closed.
        let id = (s.key, s.channel, f);
        if self.source.as_ref().is_none_or(|x| x.id != id || x.version != s.version) {
            let same_image = self.source.as_ref().is_some_and(|x| (x.id.0, x.id.1) == (id.0, id.1));
            if !same_image {
                let to = (id.0, id.1);
                self.know_scan_channel(to.0, &s.path, &s.meta.channels);
                self.know_channels(to.0, &s.meta.channels);
                self.arrived_at(to);
                self.queue.set_front(Some(to.0));
                // Whether a file has filters is told on leaving, as one can get them after it
                // arrived. Keep filters gives a file the filters of the last one, unless it has
                // filters of its own, and a channel of the same file a copy of the line.
                let left = self.follow.last_image();
                // What it was looked at as: its images, or the scan or spectrum image its picture is from.
                let left_seen = left.and_then(|l| self.lit_output(l));
                if let Some(left) = left {
                    let has = self.has_filters(left.0);
                    self.follow.mark_filters(left, has);
                    self.follow.left_as(left, left_seen.clone());
                }
                let to_has = self.has_filters(to.0);
                self.follow.mark_filters(to, to_has);
                let has_own = self.follow.keeps_own(to, self.recipe(to.0));
                self.follow.arrive(to, &ImageInfo::of(&s), Instant::now());
                if let Some(from) = left.filter(|l| l.0 == to.0 && l.1 != to.1 && self.follow.on) {
                    let before = self.recipe(to.0).map(|r| r.fingerprint());
                    if let Some((line, slow)) = self.copy_line(from, to) {
                        let after = self.recipe(to.0).map(|r| r.fingerprint());
                        self.follow.took_line(to, line, before.unwrap_or(0), after.unwrap_or(0), &slow);
                        if let Some(r) = self.recipe(to.0) {
                            w.history.window_changed(to.0, r);
                        }
                    }
                }
                for l in self.follow.take_leaving() {
                    self.engine.stop_run(BoxId(l));
                }
                // Left looking at images, the file gets the graph of the last image file left with
                // one. Left looking at a scan or spectrum image, it waits until the file says what
                // it holds: it opens on that one if it has it, with the graph of the last file left
                // looking at it. The program's own change, not a step of Undo.
                match left_seen {
                    None => self.arrive_with(&s, to, has_own, w.history),
                    Some(key) => {
                        self.follow.open_on(Opening { to, key, carry: !has_own });
                        self.opens_on(&s, w.history);
                    }
                }
                // A channel that is the file's 4D scan is shown as the scan from the start: it
                // has a list, with nothing on it.
                if self.scan_channel(to.0) == Some(to.1) {
                    self.begin_list(to);
                }
                let to_has = self.has_filters(to.0);
                self.follow.mark_filters(to, to_has);
            }
            let layers = self.as_layers((id.0, id.1));
            let active = self.active_count((id.0, id.1), &layers);
            let runs_whole = self.has_list((id.0, id.1)) && self.runs_as_video((id.0, id.1), &layers);
            // A comparison needs this frame's pixels, unless the background run keeps what it shows.
            let comparing = compared_here(w.cmp.probe.is_some(), inp.playing, self.run_compares(w.cmp.mode));
            if same_image && !comparing && frame_copy_avoidable(active, s.complete, self.link.dragging_slider, runs_whole) {
                // Moving through a video with no layers on, or with a background run that has the
                // frames: don't copy this one. It is copied if a layer needs it later.
                let mut moved = (**self.source.as_ref().unwrap()).clone();
                moved.id = id;
                self.source = Some(Arc::new(moved));
                self.source_stale = true;
            } else {
                self.source = Some(Self::layer_source(&s, inp.frame));
                self.source_stale = false;
                self.link.dirty = true;
            }
            if !same_image {
                self.clear_results();
                w.cmp.clear();
                self.stop_video();
                self.deselect();
                if self.follow.on {
                    // Whatever was running for the last image is no longer wanted.
                    self.engine.clear();
                }
            }
        }
        let siblings = Self::sibling_sources(&inp.siblings, id.2);
        self.link.set_siblings(siblings);
        // The Graph face draws the file's own box, which a file with no filters has no recipe for.
        if (self.pick.graph_face || self.pick.window_open) && !self.has_list((id.0, id.1)) {
            self.begin_list((id.0, id.1));
        }
        // Filters asked for on the command line go on the first image.
        if !self.book.start_with.is_empty() {
            let names = std::mem::take(&mut self.book.start_with);
            let info = self.source.as_ref().unwrap().info.clone();
            self.begin_list((id.0, id.1));
            let mut last = None;
            for n in names {
                let Some((fl, set)) = self.reg.by_name(&n) else {
                    eprintln!("No filter called {n}");
                    continue;
                };
                let slow = fl.slow();
                let mut layer = Layer::new(fl, &info);
                for (i, v) in set {
                    layer.params[i] = v;
                }
                let lid = self.add_row((id.0, id.1), layer);
                last = Some(lid);
                if slow {
                    self.runs.slow_want.insert(BoxId(lid));
                }
            }
            // The top one selected, and open.
            if let Some(lid) = last {
                self.select_quietly(lid);
            }
            self.link.dirty = true;
        }
        #[cfg(feature = "dev")]
        if let Some(name) = self.book.demo.take() {
            self.graph_demo(&name, (id.0, id.1));
        }
        // Filters saved last time go back on their image, if it is the first one on screen.
        if let Some(w) = self.book.waiting.take() {
            let src = self.source.clone().unwrap();
            let fresh = self.rows((id.0, id.1)).is_empty() && !self.is_graph(id.0);
            if fresh && src.path == w.file && self.put_back(id.0, &w.raw, &src.info.channels) {
                let has = self.has_filters(id.0);
                self.follow.mark_filters((id.0, id.1), has);
            }
        }
        // The view asked for on the command line, once there is a layer to show it for.
        if self.pick.has_selection() {
            if let Some(name) = self.book.start_view.take() {
                let own = self.layer_views();
                let wanted = name.to_lowercase().replace('_', " ");
                for m in self.view_modes() {
                    let n = match m {
                        ViewMode::Layer(k) => own.iter().find(|v| v.kind == k).map_or("", |v| v.name),
                        _ => m.name(),
                    };
                    if n.to_lowercase() == wanted {
                        self.show_view_in(w.cmp, m);
                    }
                }
            }
        }
        // The view a layer just selected opens on.
        if let Some(m) = self.pick.opens.take() {
            w.cmp.mode = m;
        }
        // A view of a layer's own that the selected layer doesn't offer goes back to After.
        if let ViewMode::Layer(k) = w.cmp.mode {
            if !self.layer_views().iter().any(|v| v.kind == k) {
                self.show_view_in(w.cmp, ViewMode::After);
            }
        }
        // Which two points of the stack to compare. While a video plays, only if the background run
        // keeps them for each frame.
        let probe = if compares_now(inp.playing, self.run_compares(w.cmp.mode)) { self.wanted_probe((id.0, id.1), w.cmp.mode) } else { None };
        if probe != w.cmp.probe {
            w.cmp.set_probe(probe);
            w.cmp.shared = self.shares_contrast((id.0, id.1));
            self.link.dirty = true;
        }
        // What the picture shows, with what each output will be.
        *w.shows = self.shows();
        // The selected layer's extras use this frame's pixels and what the layer makes of them.
        // While a video plays they wait instead, as copying every frame would hold up playback.
        let tool_wants_frame = tool_needs_frame(self.layer_tools_active(), inp.playing);
        if (self.link.dirty || self.link.released || tool_wants_frame) && self.source_stale {
            self.source = Some(Self::layer_source(&s, inp.frame));
            self.source_stale = false;
            self.link.dirty |= tool_wants_frame;
        }
        // With Keep layers on, layers wait until the image has stayed on screen, so that holding a
        // key starts no work. Off, this is never true.
        let key_held = self.follow.on && !self.pick.has_selection() && {
            use egui::Key::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp};
            // On a video, Up and Down change the frame, not the image.
            let video = s.meta.frames > 1;
            let (sel, n) = inp.browse;
            ctx.input(|i| ((i.key_down(ArrowRight) || (!video && i.key_down(ArrowDown))) && sel + 1 < n) || ((i.key_down(ArrowLeft) || (!video && i.key_down(ArrowUp))) && sel > 0))
        };
        let passing = self.follow.passing(Instant::now(), key_held);
        // Small pictures for the canvas only while it was drawn last frame, and not while a file is passed.
        self.link.small_on = !passing && self.pick.canvas_seen > 0 && self.pick.canvas_seen + 1 >= super::frame_nr(ctx);
        if !self.link.small_on {
            self.link.small_seen.clear();
            self.stop_small();
        }
        let src = self.source.clone().unwrap();
        // As layers: Keep filters and the background run of a video go by them.
        let stack: Vec<Layer> = self.as_layers((id.0, id.1));
        let active = self.active_count((id.0, id.1), &stack);
        let stack = if active > 0 { stack } else { Vec::new() };
        if passing && active > 0 {
            ctx.request_repaint_after(follow::QUIET);
        } else if self.link.dirty || self.link.released {
            if active == 0 {
                self.clear_results();
                self.engine.clear();
                // No row is left with a Stop button for it.
                self.stop_slow_of((id.0, id.1));
            } else {
                let settled = !self.link.dragging_slider;
                w.cmp.shared = self.shares_contrast((id.0, id.1));
                if let Some(content) = self.ask(&src, settled, w.cmp.probe.clone()) {
                    crate::dev::trace::sent(|| content, settled);
                    // The same request again, once its finished result has come (a drag let go
                    // after a pause): the engine sends nothing new for it.
                    let again = self.link.last_asked == content && self.link.answered == Some(content);
                    self.link.last_asked = content;
                    self.link.waiting_full = !again;
                }
            }
            self.link.dirty = false;
            self.link.released = false;
        }
        // A video with layers is processed whole in the background. While a layer's slider is
        // being dragged only the current frame is live; the run restarts when the drag stops.
        let has_slow = stack.iter().any(|l| l.on && l.filter.slow());
        // What a request for this image's rows as they are now is identified by.
        let content = if active > 0 { self.asking(&src).map(|a| a.plain()) } else { None };
        if !passing && !self.link.dragging_slider && !(has_slow && self.runs.whole.is_some_and(|w| self.whole_key((id.0, id.1)) == Some(w))) {
            // Keep a slow layer's result in step with its settings and the layers below it, on
            // the frame it was run on. It never starts by itself on another frame.
            // Slow layers that came with this image's copy start once it has stayed on screen.
            let now = Instant::now();
            let engine = &self.engine;
            for l in self.follow.slow_due((id.0, id.1), &stack, now, &|l| engine.run_status(BoxId(l)).is_some_and(|x| x.complete)) {
                self.runs.slow_want.insert(BoxId(l));
            }
            if let Some(wait) = self.follow.slow_wait(&stack, now) {
                ctx.request_repaint_after(wait);
            }
            for l in stack.iter().filter(|l| l.on && l.filter.slow()) {
                let want = self.runs.slow_want.remove(&BoxId(l.id));
                let Some(content) = content else { continue };
                let follow = self.runs.slow_frame.get(&BoxId(l.id)) == Some(&f) && self.runs.slow_issued.get(&BoxId(l.id)) != Some(&content);
                if want || follow {
                    self.engine.run(BoxId(l.id));
                    self.runs.slow_issued.insert(BoxId(l.id), content);
                    self.runs.slow_frame.insert(BoxId(l.id), f);
                }
            }
        }
        if passing && active > 0 {
            self.stop_video();
        } else if s.nframes > 1 && s.complete && active > 0 && self.runs_as_video((id.0, id.1), &stack) && self.runs.video_key.is_none() && self.follow.video_waits(Instant::now()) {
            ctx.request_repaint_after(follow::VIDEO_QUIET);
        } else if s.nframes > 1 && s.complete && active > 0 && self.runs_as_video((id.0, id.1), &stack) {
            let key = self.whole_key((id.0, id.1));
            if self.link.dragging_slider {
                self.stop_video();
            } else if key.is_some() && self.runs.video_key != key {
                self.stop_video();
                if let Some(job) = self.video_job(&src, s.data.clone(), s.nframes) {
                    self.runs.video_key = Some(self.runs.video.start(job, f, has_slow));
                }
            }
            if self.runs.video_key.is_some() {
                self.runs.video.set_focus(f);
            }
        } else {
            self.stop_video();
        }
        // What the run keeps of each frame besides the list's end: what the comparison shows.
        if self.runs.video_key.is_some() {
            let end = self.asking(&src).map(|a| a.end().clone());
            let also = match (&w.cmp.probe, end) {
                (Some(probe), Some(end)) if from_run(w.cmp.mode) => pair_asks(probe, &end, w.cmp.mode == ViewMode::Residual),
                _ => Vec::new(),
            };
            self.runs.video.set_also(also);
        }
        // Settings layers take from others in the stack (a Bragg lattice gives Patch-PCA its
        // automatic peak distance).
        if self.has_list((id.0, id.1)) {
            let layers = self.as_layers((id.0, id.1));
            // A lattice is carried between rows through the crops, bins and rotations between.
            let a = self.asking(&src);
            let at = |level: usize| self.point_of_level((id.0, id.1), level);
            let map = |from: usize, to: usize, q: [f64; 2]| a.as_ref().and_then(|a| a.map(a.point(at(from)), a.point(at(to)), q)).unwrap_or(q);
            for (i, setting, want) in fsb_engine::filters::links_due(&layers, &map) {
                let l = &layers[i];
                self.set_param((id.0, id.1), l.id, setting, want);
                self.link.dirty = true;
                if let Some(r) = self.recipe(id.0) {
                    w.history.window_changed(id.0, r);
                }
            }
        }
        // A new fit of a slow layer may renumber a setting (Patch-PCA's components, and with
        // them the list left out): it follows what the fit found, once; a change made after that
        // stands.
        {
            for l in self.rows((id.0, id.1)).iter() {
                let Some(setting) = l.filter.renumbers().filter(|s| *s < l.params.len()) else { continue };
                let report = self.engine.run_detail(BoxId(l.id)).and_then(|d| d.0.left_out.clone());
                if let Some(out) = refit_left_out(&mut self.runs.left_out_taken, l.id, report, &l.params[setting].numbers()) {
                    let v = Value::Weights(out.iter().map(|n| *n as f64).collect());
                    self.set_param((id.0, id.1), l.id, setting, v);
                    self.link.dirty = true;
                    if let Some(r) = self.recipe(id.0) {
                        w.history.window_changed(id.0, r);
                    }
                }
            }
        }
        while let Some((got, nothing, plot)) = self.answered_by_engine() {
            if let Some((file, curves)) = plot {
                self.link.plot_now = Some((file, curves));
            }
            if let Some(plain) = nothing {
                self.link.waiting_full = false;
                self.link.answered = Some(plain);
            }
            let Some(r) = got else { continue };
            if r.source == id && r.version == s.version && active > 0 {
                // The window has just computed this frame: the background run needn't.
                if let (true, Some(key), false) = (r.full, self.runs.video_key, has_slow) {
                    if r.errors.is_empty() && Some(r.content) == content {
                        let st = video::FrameStats { sorted: Arc::new(r.stats.sorted.clone()), hist: Arc::new(r.stats.hist.clone()), hist_range: r.stats.hist_range };
                        // And the comparison's versions, which the run may keep too.
                        let also = r.compare.as_ref().map_or_else(Vec::new, |(probe, sides, _)| offered_versions(probe, sides));
                        self.runs.video.offer(key, f, r.plane.data.to_arc(), st, also);
                    }
                }
                self.link.scan_now = (r.data.is_some() || !r.reading.is_empty()).then(|| ScanNow { file: id.0, data: r.data.clone(), data_of: r.data_of.clone(), reading: r.reading.clone(), full: r.full, seq: self.link.version + 1, content: r.content });
                let asking = self.asking(&src);
                self.take_comps(id.0, &r.parts, r.curves.as_ref(), r.full, asking.as_deref());
                self.take(r, &s, w.cmp);
            }
        }
        if !passing {
            self.start_box_runs();
            self.apply_guesses();
        }
        // The small pictures come on their own, as they are made.
        if let Some((file, made)) = self.answer_small() {
            if file == id.0 && active > 0 {
                self.pick.canvas.keep_small(file, made);
            }
        }
        if let Some((file, made)) = self.answer_small_colour() {
            if file == id.0 && active > 0 {
                self.pick.canvas.keep_small_colour(file, made);
            }
        }
        if self.runs.video_key.is_some() {
            if let Some(d) = self.runs.video.frame(f) {
                if self.runs.video_frame.as_ref().is_none_or(|v| v.frame != f || !Arc::ptr_eq(&v.data, &d)) {
                    self.runs.video_version += 1;
                    let reduced = reduced_for_gpu(&d, s.meta.w, s.meta.h, w.gpu.max_side as usize);
                    self.runs.video_frame = Some(VideoFrame { frame: f, data: d, version: self.runs.video_version, reduced });
                }
            }
        }
        self.update_pair(f, &s, w.cmp, w.gpu.max_side as usize);
        w.cmp.step(&w.gpu);
        // Measurements are in the result's pixels and are kept with the size they were made at: a
        // crop, bin or rotate added, changed or switched off hides them, and the spot marks go.
        let fin = self.asking(&src).and_then(|a| a.info_of(a.end()).or_else(|| a.info_of(a.picture()))).unwrap_or_else(|| src.info.clone());
        let now = (fin.w, fin.h, fin.scale);
        if self.link.result_frames.insert((id.0, id.1), now).is_some_and(|was| was != now) {
            w.marks.clear((id.0, id.1));
        }
        // Show a full result once its copy on the GPU is complete.
        if let Some(l) = self.link.pending.clone() {
            let lid = (l.key, l.channel);
            if w.gpu.on_gpu(lid) {
                crate::dev::trace::on_card(l.key);
                self.link.full_stats = Some(Stats::of(&l));
                self.link.full = Some(l);
                self.link.pending = None;
                if !self.link.waiting_full {
                    self.link.preview = None;
                }
            } else if !self.link.offered {
                self.link.offered = true;
                w.gpu.offer(&l);
                ctx.request_repaint();
            }
        }
    }

    /// Show view `m` of the picture, which wins over a view a layer selected earlier asked to open.
    fn show_view_in(&mut self, cmp: &mut Compare, m: ViewMode) {
        self.pick.opens = None;
        cmp.mode = m;
    }

    /// The view moved: previews should cover what is now on screen.
    pub(crate) fn layers_view_changed(&mut self, s: &Arc<Loaded>, rect: Rect, origin: Pos2, zoom: f32) {
        let z = zoom.max(1e-6);
        let v = OnScreen {
            x0: ((rect.left() - origin.x) / z).max(0.0),
            y0: ((rect.top() - origin.y) / z).max(0.0),
            x1: ((rect.right() - origin.x) / z).min(s.meta.w as f32),
            y1: ((rect.bottom() - origin.y) / z).min(s.meta.h as f32),
        };
        if self.link.view != Some(v) {
            self.link.view = Some(v);
        }
    }
}

/// Whether a comparison is shown: while a video plays, only when the background run keeps what
/// it shows (`from_run`).
fn compares_now(playing: bool, from_run: bool) -> bool {
    !playing || from_run
}

/// Whether the window works out a comparison for the frame on screen, which needs that frame's
/// pixels: not while a video plays, nor when the background run keeps what it shows.
fn compared_here(comparing: bool, playing: bool, from_run: bool) -> bool {
    comparing && !playing && !from_run
}

/// Whether the open tool window needs the pixels of the frame on screen now.
fn tool_needs_frame(open: bool, playing: bool) -> bool {
    open && !playing
}

/// Whether moving to another frame can skip copying it for the layers.
fn frame_copy_avoidable(active: usize, complete: bool, dragging: bool, runs_whole: bool) -> bool {
    active == 0 || (complete && !dragging && runs_whole)
}

/// A copy of a frame small enough for one texture, if it needs one.
pub(super) fn reduced_for_gpu(data: &[f32], w: usize, h: usize, max_side: usize) -> Option<ReducedFrame> {
    let step = w.max(h).div_ceil(max_side.max(1));
    if step <= 1 {
        return None;
    }
    let (d, rw, rh) = fsb_engine::filters::dsp::box_down(data, w, h, step);
    Some(ReducedFrame { data: Arc::new(d), w: rw, h: rh, step })
}

impl LayerPanel {
    /// A file reached while looking at a scan or spectrum image, once it has said what it holds:
    /// what it was to open on, and that one's key if the file has it (else it is looked at as its
    /// images). Taken once. Forgotten if another file is on screen.
    pub(crate) fn opening_known(&mut self, file: u64) -> Option<(Opening, Seen)> {
        let op = self.follow.opening().cloned()?;
        if op.to.0 != file {
            self.follow.opened();
            return None;
        }
        if !self.book.seconds.knows_extras(file) {
            return None;
        }
        self.follow.opened();
        let seen = self.extra_outputs(file).iter().any(|e| e.0 == op.key).then(|| op.key.clone());
        Some((op, seen))
    }
}

