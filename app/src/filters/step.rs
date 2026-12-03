//! The Filters panel once a frame: following the image on screen, sending changes to the engine,
//! starting slow filters and a video's background run, and taking in results.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use fsb_engine::graph::{BoxId, FileId, OnScreen};
use fsb_engine::layers::video;
use fsb_engine::layers::{self, ImageInfo, Layer, Plane, Stack, Value};
use fsb_engine::loader::Loaded;
use eframe::egui::{self, Pos2, Rect};

use crate::picture::compare::ViewMode;
use crate::App;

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

impl App {
    fn layer_source(&self, s: &Arc<Loaded>) -> Arc<Source> {
        let f = self.pic.frame.min(s.nframes.saturating_sub(1));
        let (w, h) = (s.meta.w, s.meta.h);
        // A frame of a series is handed over where it lies in the series' pixels: never copied
        // here, on the window's thread (7 ms at 4096 x 4096).
        let plane = if s.nframes == 1 { Plane { w, h, data: s.data.clone().into() } } else { Plane::frame_of(s.data.clone(), w, h, f) };
        let info = ImageInfo::of(s);
        Arc::new(Source { id: (s.key, s.channel, f), version: s.version, info, plane, path: s.path.clone(), frames: s.meta.frames.max(s.nframes) })
    }

    /// The file's other channels the loader holds, as the engine is handed them: each at the frame
    /// `f`, or whole if it is one image. A series of fewer frames than `f` is left out.
    fn sibling_sources(&self, s: &Arc<Loaded>, f: usize) -> Vec<Arc<Source>> {
        (0..s.meta.channels.len())
            .filter(|ch| *ch != s.channel)
            .filter_map(|ch| {
                let Some(Ok(l)) = self.loader.get(s.key, ch) else { return None };
                let l = self.with_hand_scale(l);
                let (w, h) = (l.meta.w, l.meta.h);
                let plane = if l.nframes == 1 && l.meta.frames <= 1 {
                    Plane { w, h, data: l.data.clone().into() }
                } else if f < l.nframes {
                    Plane::frame_of(l.data.clone(), w, h, f)
                } else {
                    return None;
                };
                Some(Arc::new(Source { id: (l.key, l.channel, f), version: l.version, info: ImageInfo::of(&l), plane, path: l.path.clone(), frames: l.meta.frames.max(l.nframes) }))
            })
            .collect()
    }

    /// Once a frame: follow the image shown, send changes to the engine, take in results.
    /// The file reached looking at images is given the graph of the last image file left with one,
    /// fitted to it, unless it has filters of its own (`has_own`).
    fn arrive_with(&mut self, s: &Arc<Loaded>, to: (u64, usize), has_own: bool) {
        self.carry_from(s, to, has_own, &None);
    }

    fn carry_from(&mut self, s: &Arc<Loaded>, to: (u64, usize), has_own: bool, seen: &Seen) {
        let p = &mut self.layers;
        if has_own {
            return;
        }
        let Some((left, from_info)) = p.follow.source(seen, to).filter(|l| p.is_graph(l.0.0)) else { return };
        let file = FileId { key: s.key, path: s.path.clone(), version: s.version };
        let parked = p.follow.parked_boxes();
        if let Some((print, off, slow)) = p.carry_graph(left.0, &from_info, &file, &ImageInfo::of(s), s.nframes, &parked) {
            p.follow.took_graph(to.0, print, &off, &slow);
            p.canvas.carry_view(left.0, to.0);
            self.history.window_graph(to.0);
        }
    }

    /// A file reached while looking at a scan or spectrum image opens on the same one, once the
    /// file has said what it holds, and has the graph of the last file left looking at it. If it
    /// does not hold it, it is as if the images had been looked at.
    pub(crate) fn opens_on(&mut self, s: &Arc<Loaded>) {
        let Some((op, seen)) = self.layers.opening_known(s.key) else { return };
        let to = (s.key, s.channel);
        self.carry_from(s, to, !op.carry, &seen);
        // A file that was left on something of its own is found as it was left.
        if let Some(key) = seen.filter(|_| self.layers.recipe(s.key).is_none_or(|r| r.shown().is_none())) {
            self.layers.pick_output(to, &key, &s.meta.channels);
        }
    }

    pub(crate) fn layers_step(&mut self, ctx: &egui::Context) {
        self.n2v_box_step();
        #[cfg(feature = "dev")]
        if self.args.dev.actual_pixels && self.pic.im.fit && self.pic.im.center != egui::Vec2::ZERO {
            self.pic.im.actual_pixels(ctx.pixels_per_point());
        }
        self.layers.second_step(ctx);
        let shown = self.shown.clone().filter(|s| self.sel_entry().is_some_and(|e| e.key == s.key) && s.channel == self.channel);
        let Some(s) = shown else {
            if self.layers.source.take().is_some() {
                self.layers.clear_results();
                self.layers.engine.clear();
                self.layers.stop_video();
            }
            // No image will arrive, so the arrow keys go back to moving between files.
            let unreadable = self.sel_entry().is_some_and(|e| e.online || matches!(self.loader.get(e.key, self.channel), Some(Err(_))));
            if unreadable && self.layers.has_selection() {
                self.layers.deselect();
            }
            return;
        };
        self.opens_on(&s);
        let f = self.pic.frame.min(s.nframes.saturating_sub(1));
        // A new version (a 4D detector, a pixel size set by hand) is a new image to work on, of
        // the same frame. It used to be added to the frame number, and the comparisons then read
        // that "frame" from the image's pixels, past their end: the viewer closed.
        let id = (s.key, s.channel, f);
        if self.layers.source.as_ref().is_none_or(|x| x.id != id || x.version != s.version) {
            let same_image = self.layers.source.as_ref().is_some_and(|x| (x.id.0, x.id.1) == (id.0, id.1));
            if !same_image {
                let p = &mut self.layers;
                let to = (id.0, id.1);
                p.know_channels(to.0, &s.meta.channels);
                p.arrived_at(to);
                p.queue.set_front(Some(to.0));
                // Whether a file has a graph is told on leaving, as one can become a graph after
                // it arrived. Keep filters copies lines onto lines, and a graph onto a file with
                // no filters of its own.
                let left = p.follow.last_image();
                // What it was looked at as: its images, or the scan or spectrum image its picture is from.
                let left_seen = left.and_then(|l| p.lit_output(l));
                if let Some(left) = left {
                    let graph = p.is_graph(left.0);
                    p.follow.mark_graph(left, graph);
                    p.follow.left_as(left, left_seen.clone());
                }
                let to_graph = p.is_graph(to.0);
                p.follow.mark_graph(to, to_graph);
                // Keep filters works on lists: it is given the one it copies from and this
                // image's own, and a copy it makes is put in this image's recipe.
                let mut lists: HashMap<(u64, usize), Stack> = HashMap::new();
                for im in left.into_iter().chain([to]) {
                    if p.has_list(im) && !p.is_graph(im.0) {
                        lists.insert(im, Stack { layers: p.as_layers(im) });
                    }
                }
                let own = |lists: &HashMap<(u64, usize), Stack>| lists.get(&to).map(|st| st.layers.iter().map(|l| l.id).collect::<Vec<u64>>());
                let had = own(&lists);
                let engine = &p.engine;
                let has_own = p.follow.keeps_own(to, p.recipe(to.0), &lists, &|l| engine.run_status(BoxId(l)).is_some());
                p.follow.arrive(&mut lists, to, &ImageInfo::of(&s), Instant::now(), &|l| engine.run_status(BoxId(l)).is_some());
                if own(&lists) != had {
                    p.replace_list(to, lists.remove(&to).map_or_else(Vec::new, |st| st.layers));
                    // Its filters came from another file: the canvas shows them where they were.
                    if let Some(from) = left.map(|im| im.0) {
                        p.canvas.carry_view(from, to.0);
                    }
                }
                for l in p.follow.take_leaving() {
                    p.engine.stop_run(BoxId(l));
                }
                // Left looking at images, the file gets the graph of the last image file left with
                // one. Left looking at a scan or spectrum image, it waits until the file says what
                // it holds: it opens on that one if it has it, with the graph of the last file left
                // looking at it. The program's own change, not a step of Undo.
                match left_seen {
                    None => self.arrive_with(&s, to, has_own),
                    Some(key) => {
                        self.layers.follow.open_on(Opening { to, key, carry: !has_own });
                        self.opens_on(&s);
                    }
                }
                let to_graph = self.layers.is_graph(to.0);
                self.layers.follow.mark_graph(to, to_graph);
                if !to_graph {
                    if let Some(r) = self.layers.recipe(id.0) {
                        self.history.window_changed(id.0, r);
                    }
                }
            }
            let layers = self.layers.as_layers((id.0, id.1));
            let active = self.layers.active_count((id.0, id.1), &layers);
            let runs_whole = self.layers.has_list((id.0, id.1)) && self.layers.runs_as_video((id.0, id.1), &layers);
            // A comparison needs this frame's pixels, unless the background run keeps what it shows.
            let comparing = compared_here(self.pic.cmp.probe.is_some(), self.pic.playing, self.layers.run_compares(self.pic.cmp.mode));
            if same_image && !comparing && frame_copy_avoidable(active, s.complete, self.layers.dragging_slider, runs_whole) {
                // Moving through a video with no layers on, or with a background run that has the
                // frames: don't copy this one. It is copied if a layer needs it later.
                let mut moved = (**self.layers.source.as_ref().unwrap()).clone();
                moved.id = id;
                self.layers.source = Some(Arc::new(moved));
                self.layers.source_stale = true;
            } else {
                self.layers.source = Some(self.layer_source(&s));
                self.layers.source_stale = false;
                self.layers.dirty = true;
            }
            if !same_image {
                self.layers.clear_results();
                self.pic.cmp.clear();
                self.layers.stop_video();
                self.layers.deselect();
                if self.layers.follow.on {
                    // Whatever was running for the last image is no longer wanted.
                    self.layers.engine.clear();
                }
            }
        }
        let siblings = self.sibling_sources(&s, id.2);
        self.layers.set_siblings(siblings);
        // The Graph face draws the file's own box, which a file with no filters has no recipe for.
        if (self.layers.graph_face || self.layers.window_open) && !self.layers.has_list((id.0, id.1)) {
            self.layers.begin_list((id.0, id.1));
        }
        // Filters asked for on the command line go on the first image.
        if !self.layers.start_with.is_empty() {
            let names = std::mem::take(&mut self.layers.start_with);
            let info = self.layers.source.as_ref().unwrap().info.clone();
            self.layers.begin_list((id.0, id.1));
            let mut last = None;
            for n in names {
                let Some((fl, set)) = self.layers.reg.by_name(&n) else {
                    eprintln!("No filter called {n}");
                    continue;
                };
                let slow = fl.slow();
                let mut layer = Layer::new(fl, &info);
                for (i, v) in set {
                    layer.params[i] = v;
                }
                let lid = self.layers.add_row((id.0, id.1), layer);
                last = Some(lid);
                if slow {
                    self.layers.slow_want.insert(BoxId(lid));
                }
            }
            // The top one selected, and open.
            if let Some(lid) = last {
                self.layers.select_quietly(lid);
            }
            self.layers.dirty = true;
        }
        #[cfg(feature = "dev")]
        if let Some(name) = self.layers.demo.take() {
            self.layers.graph_demo(&name, (id.0, id.1));
        }
        // Filters saved last time go back on their image, if it is the first one on screen.
        if let Some(w) = self.layers.waiting.take() {
            let src = self.layers.source.clone().unwrap();
            let fresh = self.layers.rows((id.0, id.1)).is_empty() && !self.layers.is_graph(id.0);
            if fresh && src.path == w.file && self.layers.put_back(id.0, &w.raw, &src.info.channels) {
                let graph = self.layers.is_graph(id.0);
                self.layers.follow.mark_graph((id.0, id.1), graph);
            }
        }
        // The view asked for on the command line, once there is a layer to show it for.
        if self.layers.has_selection() {
            if let Some(name) = self.layers.start_view.take() {
                let own = self.layers.layer_views();
                let wanted = name.to_lowercase().replace('_', " ");
                for m in self.layers.view_modes() {
                    let n = match m {
                        ViewMode::Layer(k) => own.iter().find(|v| v.kind == k).map_or("", |v| v.name),
                        _ => m.name(),
                    };
                    if n.to_lowercase() == wanted {
                        self.show_view(m);
                    }
                }
            }
        }
        // The view a layer just selected opens on.
        if let Some(m) = self.layers.opens.take() {
            self.pic.cmp.mode = m;
        }
        // Blink swaps between the two on a click on the picture.
        if std::mem::take(&mut self.pic.clicked) && self.pic.cmp.mode == ViewMode::Blink && self.pic.cmp.probe.is_some() {
            self.pic.cmp.step_blink();
        }
        // A view of a layer's own that the selected layer doesn't offer goes back to After.
        if let ViewMode::Layer(k) = self.pic.cmp.mode {
            if !self.layers.layer_views().iter().any(|v| v.kind == k) {
                self.show_view(ViewMode::After);
            }
        }
        // Which two points of the stack to compare. While a video plays, only if the background run
        // keeps them for each frame.
        let probe = if compares_now(self.pic.playing, self.layers.run_compares(self.pic.cmp.mode)) { self.layers.wanted_probe((id.0, id.1), self.pic.cmp.mode) } else { None };
        if probe != self.pic.cmp.probe {
            self.pic.cmp.set_probe(probe);
            self.pic.cmp.shared = self.layers.shares_contrast((id.0, id.1));
            self.layers.dirty = true;
        }
        // What the picture shows, with what each output will be.
        self.pic.shows = self.layers.shows();
        // The selected layer's extras use this frame's pixels and what the layer makes of them.
        // While a video plays they wait instead, as copying every frame would hold up playback.
        let tool_wants_frame = tool_needs_frame(self.layer_tools_active(), self.pic.playing);
        if (self.layers.dirty || self.layers.released || tool_wants_frame) && self.layers.source_stale {
            self.layers.source = Some(self.layer_source(&s));
            self.layers.source_stale = false;
            self.layers.dirty |= tool_wants_frame;
        }
        // With Keep layers on, layers wait until the image has stayed on screen, so that holding a
        // key starts no work. Off, this is never true.
        let key_held = self.layers.follow.on && !self.layers.has_selection() && {
            use egui::Key::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp};
            // On a video, Up and Down change the frame, not the image.
            let video = s.meta.frames > 1;
            let (sel, n) = (self.browser.sel.unwrap_or(0), self.browser.order.len());
            ctx.input(|i| ((i.key_down(ArrowRight) || (!video && i.key_down(ArrowDown))) && sel + 1 < n) || ((i.key_down(ArrowLeft) || (!video && i.key_down(ArrowUp))) && sel > 0))
        };
        let passing = self.layers.follow.passing(Instant::now(), key_held);
        // Small pictures for the canvas only while it was drawn last frame, and not while a file is passed.
        self.layers.small_on = !passing && self.layers.canvas_seen > 0 && self.layers.canvas_seen + 1 >= super::frame_nr(ctx);
        if !self.layers.small_on {
            self.layers.small_seen.clear();
            self.layers.stop_small();
        }
        let p = &mut self.layers;
        let src = p.source.clone().unwrap();
        // As layers: Keep filters and the background run of a video go by them.
        let stack: Vec<Layer> = p.as_layers((id.0, id.1));
        let active = p.active_count((id.0, id.1), &stack);
        let stack = if active > 0 { stack } else { Vec::new() };
        if passing && active > 0 {
            ctx.request_repaint_after(follow::QUIET);
        } else if p.dirty || p.released {
            if active == 0 {
                p.clear_results();
                p.engine.clear();
                // No row is left with a Stop button for it.
                p.stop_slow_of((id.0, id.1));
            } else {
                let settled = !p.dragging_slider;
                self.pic.cmp.shared = p.shares_contrast((id.0, id.1));
                if let Some(content) = p.ask(&src, settled, self.pic.cmp.probe.clone()) {
                    crate::dev::trace::sent(|| content, settled);
                    // The same request again, once its finished result has come (a drag let go
                    // after a pause): the engine sends nothing new for it.
                    let again = p.last_asked == content && p.answered == Some(content);
                    p.last_asked = content;
                    p.waiting_full = !again;
                }
            }
            p.dirty = false;
            p.released = false;
        }
        // A video with layers is processed whole in the background. While a layer's slider is
        // being dragged only the current frame is live; the run restarts when the drag stops.
        let has_slow = stack.iter().any(|l| l.on && l.filter.slow());
        // What a request for this image's rows as they are now is identified by.
        let content = if active > 0 { p.asking(&src).map(|a| a.plain()) } else { None };
        if !passing && !p.dragging_slider && !(has_slow && p.whole.is_some_and(|w| p.whole_key((id.0, id.1)) == Some(w))) {
            // Keep a slow layer's result in step with its settings and the layers below it, on
            // the frame it was run on. It never starts by itself on another frame.
            // Slow layers that came with this image's copy start once it has stayed on screen.
            let now = Instant::now();
            let engine = &p.engine;
            for l in p.follow.slow_due((id.0, id.1), &stack, now, &|l| engine.run_status(BoxId(l)).is_some_and(|x| x.complete)) {
                p.slow_want.insert(BoxId(l));
            }
            if let Some(wait) = p.follow.slow_wait(&stack, now) {
                ctx.request_repaint_after(wait);
            }
            for l in stack.iter().filter(|l| l.on && l.filter.slow()) {
                let want = p.slow_want.remove(&BoxId(l.id));
                let Some(content) = content else { continue };
                let follow = p.slow_frame.get(&BoxId(l.id)) == Some(&f) && p.slow_issued.get(&BoxId(l.id)) != Some(&content);
                if want || follow {
                    p.engine.run(BoxId(l.id));
                    p.slow_issued.insert(BoxId(l.id), content);
                    p.slow_frame.insert(BoxId(l.id), f);
                }
            }
        }
        if passing && active > 0 {
            p.stop_video();
        } else if s.nframes > 1 && s.complete && active > 0 && p.runs_as_video((id.0, id.1), &stack) && p.video_key.is_none() && p.follow.video_waits(Instant::now()) {
            ctx.request_repaint_after(follow::VIDEO_QUIET);
        } else if s.nframes > 1 && s.complete && active > 0 && p.runs_as_video((id.0, id.1), &stack) {
            let key = p.whole_key((id.0, id.1));
            if p.dragging_slider {
                p.stop_video();
            } else if key.is_some() && p.video_key != key {
                p.stop_video();
                if let Some(job) = p.video_job(&src, s.data.clone(), s.nframes) {
                    p.video_key = Some(p.video.start(job, f, has_slow));
                }
            }
            if p.video_key.is_some() {
                p.video.set_focus(f);
            }
        } else {
            p.stop_video();
        }
        // What the run keeps of each frame besides the list's end: what the comparison shows.
        if p.video_key.is_some() {
            let end = p.asking(&src).map(|a| a.end().clone());
            let also = match (&self.pic.cmp.probe, end) {
                (Some(probe), Some(end)) if from_run(self.pic.cmp.mode) => pair_asks(probe, &end, self.pic.cmp.mode == ViewMode::Residual),
                _ => Vec::new(),
            };
            p.video.set_also(also);
        }
        // Settings layers take from others in the stack (a Bragg lattice gives Patch-PCA its
        // automatic peak distance).
        if p.has_list((id.0, id.1)) {
            let layers = p.as_layers((id.0, id.1));
            // A lattice is carried between rows through the crops, bins and rotations between.
            let a = p.asking(&src);
            let map = |from: usize, to: usize, q: [f64; 2]| a.as_ref().and_then(|a| a.map(a.point(from), a.point(to), q)).unwrap_or(q);
            for (i, setting, want) in layers::links_due(&layers, &map) {
                let l = &layers[i];
                p.set_param((id.0, id.1), l.id, setting, want);
                p.dirty = true;
                if let Some(r) = p.recipe(id.0) {
                    self.history.window_changed(id.0, r);
                }
            }
        }
        // A new fit of a slow layer may renumber a setting (Patch-PCA's components, and with
        // them the list left out): it follows what the fit found, once; a change made after that
        // stands.
        {
            for l in p.rows((id.0, id.1)).iter() {
                let Some(setting) = l.filter.renumbers().filter(|s| *s < l.params.len()) else { continue };
                let report = p.engine.run_detail(BoxId(l.id)).and_then(|d| d.0.left_out.clone());
                if let Some(out) = refit_left_out(&mut p.left_out_taken, l.id, report, &l.params[setting].numbers()) {
                    let v = Value::Weights(out.iter().map(|n| *n as f64).collect());
                    p.set_param((id.0, id.1), l.id, setting, v);
                    p.dirty = true;
                    if let Some(r) = p.recipe(id.0) {
                        self.history.window_changed(id.0, r);
                    }
                }
            }
        }
        while let Some((got, nothing, plot)) = p.answered_by_engine() {
            if let Some((file, curves)) = plot {
                p.plot_now = Some((file, curves));
            }
            if let Some(plain) = nothing {
                p.waiting_full = false;
                p.answered = Some(plain);
            }
            let Some(r) = got else { continue };
            if r.source == id && r.version == s.version && active > 0 {
                // The window has just computed this frame: the background run needn't.
                if let (true, Some(key), false) = (r.full, p.video_key, has_slow) {
                    if r.errors.is_empty() && Some(r.content) == content {
                        let st = video::FrameStats { sorted: Arc::new(r.stats.sorted.clone()), hist: Arc::new(r.stats.hist.clone()), hist_range: r.stats.hist_range };
                        // And the comparison's versions, which the run may keep too.
                        let also = r.compare.as_ref().map_or_else(Vec::new, |(probe, sides, _)| offered_versions(probe, sides));
                        p.video.offer(key, f, r.plane.data.to_arc(), st, also);
                    }
                }
                p.scan_now = (r.data.is_some() || !r.reading.is_empty()).then(|| ScanNow { file: id.0, data: r.data.clone(), data_of: r.data_of.clone(), reading: r.reading.clone(), full: r.full, seq: p.version + 1, content: r.content });
                let asking = p.asking(&src);
                p.take_comps(id.0, &r.parts, r.curves.as_ref(), r.full, asking.as_deref());
                p.take(r, &s, &mut self.pic.cmp);
            }
        }
        if !passing {
            p.start_box_runs();
            p.apply_guesses();
        }
        // The small pictures come on their own, as they are made.
        if let Some((file, made)) = p.answer_small() {
            if file == id.0 && active > 0 {
                p.canvas.keep_small(file, made);
            }
        }
        if let Some((file, made)) = p.answer_small_colour() {
            if file == id.0 && active > 0 {
                p.canvas.keep_small_colour(file, made);
            }
        }
        if p.video_key.is_some() {
            if let Some(d) = p.video.frame(f) {
                if p.video_frame.as_ref().is_none_or(|v| v.frame != f || !Arc::ptr_eq(&v.data, &d)) {
                    p.video_version += 1;
                    let reduced = reduced_for_gpu(&d, s.meta.w, s.meta.h, self.pic.gpu.max_side as usize);
                    p.video_frame = Some(VideoFrame { frame: f, data: d, version: p.video_version, reduced });
                }
            }
        }
        p.update_pair(f, &s, &mut self.pic.cmp, self.pic.gpu.max_side as usize);
        self.pic.cmp.step(&self.pic.gpu);
        // Measurements are in the result's pixels and are kept with the size they were made at: a
        // crop, bin or rotate added, changed or switched off hides them, and the spot marks go.
        let fin = p.asking(&src).and_then(|a| a.info_of(a.end())).unwrap_or_else(|| src.info.clone());
        let now = (fin.w, fin.h, fin.scale);
        if p.result_frames.insert((id.0, id.1), now).is_some_and(|was| was != now) {
            self.marks.clear((id.0, id.1));
        }
        let p = &mut self.layers;
        // Show a full result once its copy on the GPU is complete.
        if let Some(l) = p.pending.clone() {
            let lid = (l.key, l.channel);
            if self.pic.gpu.on_gpu(lid) {
                crate::dev::trace::on_card(l.key);
                p.full_stats = Some(Stats::of(&l));
                p.full = Some(l);
                p.pending = None;
                if !p.waiting_full {
                    p.preview = None;
                }
            } else if !p.offered {
                p.offered = true;
                self.pic.gpu.offer(&l);
                ctx.request_repaint();
            }
        }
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
        if self.layers.view != Some(v) {
            self.layers.view = Some(v);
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
    let (d, rw, rh) = fsb_engine::layers::dsp::box_down(data, w, h, step);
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
        if !self.seconds.knows_extras(file) {
            return None;
        }
        self.follow.opened();
        let seen = self.extra_outputs(file).iter().any(|e| e.0 == op.key).then(|| op.key.clone());
        Some((op, seen))
    }
}

#[cfg(test)]
mod tests {
    use super::{compared_here, compares_now, frame_copy_avoidable, reduced_for_gpu, refit_left_out};
    use crate::filters::follow::Opening;
    use crate::filters::LayerPanel;
    use fsb_engine::graph::{DataKind, FileId, OutputDef, Shape, What};
    use fsb_engine::layers::{ImageInfo, Value};
    use fsb_engine::spectrum::EnergyAxis;
    use std::collections::HashMap;
    use std::time::Instant;

    #[test]
    fn a_frame_over_the_texture_limit_gets_a_copy_that_fits() {
        assert!(reduced_for_gpu(&vec![1.0; 8192 * 2], 8192, 2, 8192).is_none());
        let r = reduced_for_gpu(&vec![1.0; 9000 * 4], 9000, 4, 8192).unwrap();
        assert_eq!((r.step, r.w, r.h), (2, 4500, 2));
        assert!(r.data.iter().all(|v| (*v - 1.0).abs() < 1e-6));
        // Exactly twice the limit, and just over it.
        assert_eq!(reduced_for_gpu(&vec![0.0; 16384], 16384, 1, 8192).unwrap().w, 8192);
        assert!(reduced_for_gpu(&vec![0.0; 16385], 16385, 1, 8192).unwrap().w <= 8192);
    }

    #[test]
    fn a_refit_s_left_out_list_is_taken_once_then_the_user_s_changes_stand() {
        let mut taken = HashMap::new();
        // A refit renumbered component 3 as 1: taken.
        assert_eq!(refit_left_out(&mut taken, 7, Some(vec![1]), &[3]), Some(vec![1]));
        // Component 3 left out too afterwards: the same report doesn't undo it.
        assert_eq!(refit_left_out(&mut taken, 7, Some(vec![1]), &[1, 3]), None);
        // The next refit's list is taken again.
        assert_eq!(refit_left_out(&mut taken, 7, Some(vec![2, 4]), &[1, 3]), Some(vec![2, 4]));
        // A run that kept the fit reports no list; a later refit with the same list is taken.
        assert_eq!(refit_left_out(&mut taken, 7, None, &[2, 4, 5]), None);
        assert_eq!(refit_left_out(&mut taken, 7, Some(vec![2, 4]), &[2, 4, 5]), Some(vec![2, 4]));
        // The settings already right: nothing to do.
        assert_eq!(refit_left_out(&mut taken, 9, Some(vec![2]), &[2]), None);
    }

    #[test]
    fn a_video_plays_with_a_comparison_when_the_background_run_keeps_it() {
        // Paused, a comparison is shown; worked out here unless the run keeps it.
        assert!(compares_now(false, false) && compares_now(false, true));
        assert!(compared_here(true, false, false));
        assert!(!compared_here(true, false, true));
        // Playing, only from the run, and never worked out here.
        assert!(compares_now(true, true) && !compares_now(true, false));
        assert!(!compared_here(true, true, true) && !compared_here(true, true, false));
        assert!(!compared_here(false, false, false));
    }

    #[test]
    fn playing_without_layers_copies_no_frames() {
        // No layers: nothing uses the frame, whatever else is going on.
        assert!(frame_copy_avoidable(0, false, false, false));
        assert!(frame_copy_avoidable(0, true, true, true));
        // Layers with a background run over the whole video.
        assert!(frame_copy_avoidable(2, true, false, true));
        // These recalculate this frame, so they need its pixels.
        assert!(!frame_copy_avoidable(2, true, true, true));
        assert!(!frame_copy_avoidable(2, true, false, false));
        assert!(!frame_copy_avoidable(2, false, false, true));
    }

    /// What a file with a spectrum image of this key, from `offset` eV, 1 eV a channel, gives besides its images.
    fn spectrum_file(offset: f64) -> Vec<(OutputDef, Shape)> {
        let energy = EnergyAxis { offset, dispersion: 1.0, unit: "eV".into(), channels: 200, calibrated: true };
        let out = OutputDef { key: "EELS core-loss".into(), name: "EELS core-loss".into(), kind: DataKind::SpectrumImage };
        vec![(out, Shape::SpectrumImage { nx: 8, ny: 8, energy, step: None })]
    }

    #[test]
    fn a_file_reached_on_a_spectrum_image_opens_on_it_with_the_window_of_the_file_left() {
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        let names = vec!["HAADF".to_string()];
        let (one, two) = ((1u64, 0usize), (2u64, 0usize));
        for k in [one, two] {
            p.know_channels(k.0, &names);
            p.begin_list(k);
        }
        p.seconds.know_extras(one.0, spectrum_file(400.0));
        assert!(p.pick_output(one, "EELS core-loss", &names));
        let window = |p: &LayerPanel, k: (u64, usize)| p.recipe(k.0).unwrap().graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == "energy_window")).map(|n| n.id).unwrap();
        let w = window(&p, one);
        let mut v = p.recipe(one.0).unwrap().graph().node(w).unwrap().v.clone();
        (v[0], v[1]) = (Value::Num(450.0), Value::Num(480.0));
        p.set_box(one.0, w.0, v);
        // The first file is left looking at that spectrum image, and the second has not said what it holds yet.
        let info = ImageInfo::default();
        p.follow.mark_graph(one, true);
        p.follow.arrive(&mut HashMap::new(), one, &info, Instant::now(), &|_| false);
        p.follow.left_as(one, Some("EELS core-loss".into()));
        p.follow.open_on(Opening { to: two, key: "EELS core-loss".into(), carry: true });
        assert!(p.opening_known(two.0).is_none(), "it waits for the file to say what it holds");
        p.seconds.know_extras(two.0, spectrum_file(420.0));
        let (op, seen) = p.opening_known(two.0).unwrap();
        assert_eq!(seen.as_deref(), Some("EELS core-loss"));
        assert!(op.carry && p.follow.opening().is_none(), "taken once");
        // The graph of the last file left looking at it is carried: the window stays, in eV.
        let (from, from_info) = p.follow.source(&seen, two).unwrap();
        let file = FileId { key: two.0, path: std::path::PathBuf::new(), version: 0 };
        assert!(p.carry_graph(from.0, &from_info, &file, &info, 1, &Default::default()).is_some());
        assert!(p.pick_output(two, "EELS core-loss", &names));
        assert!(p.on_data(two.0), "it opens on the same output");
        let carried = p.recipe(two.0).unwrap().graph().node(window(&p, two)).unwrap().v.clone();
        assert_eq!((carried[0].num(), carried[1].num()), (450.0, 480.0));
        // A file without that output is looked at as its images.
        let three = (3u64, 0usize);
        p.know_channels(three.0, &names);
        p.begin_list(three);
        p.follow.open_on(Opening { to: three, key: "EELS core-loss".into(), carry: true });
        p.seconds.know_extras(three.0, Vec::new());
        assert_eq!(p.opening_known(three.0).unwrap().1, None);
        // One that is left behind is forgotten.
        p.follow.open_on(Opening { to: three, key: "EELS core-loss".into(), carry: true });
        assert!(p.opening_known(one.0).is_none() && p.follow.opening().is_none());
    }
}
