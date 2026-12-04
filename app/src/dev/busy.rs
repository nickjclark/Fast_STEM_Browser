//! `--bench-busy` (dev build): the slider drag of `--bench-layers`, or a detector drag, a jump or
//! a click, made once with nothing else going on and once while something else is. Each case
//! writes `{"quiet": {...}, "busy": {...}, "load_s": {"alone": x, "while_dragging": y}}`. A case
//! is run by one start of the viewer (`--busy-case`), on the file named after it.

use std::path::PathBuf;
use std::time::Instant;

use eframe::egui;
use fsb_engine::fourd::boxes::VirtualDetector;
use fsb_engine::fourd::shapes::DetShape;
use fsb_engine::graph::{BoxId, OutRef, What};
use serde_json::{Value as Json, json};

use super::{places, stats_json, trace};
use crate::App;
use crate::graph::scripts::{Drag, click_events_stay, drag_param};

/// The cases, with the file each is run on (under the testing kit's `test_data` unless said) and
/// what else the viewer is started with: the table is in CONTRIBUTING.md.
pub(crate) const CASES: [&str; 7] = ["slider_while_run", "slider_while_thumbs", "detector_while_reading", "detector_while_pca", "two_runs", "jump", "click_with_canvas"];

/// How many small moves the detector drag makes, one a frame.
const DET_MOVES: usize = 60;

/// One drag, or one load, in a case: with nothing else going on, with the load alone, or both.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Pass {
    Quiet,
    Alone,
    Busy,
}

/// What the case's load is.
#[derive(Clone, Copy, PartialEq)]
enum Load {
    /// Patch-PCA run on the picture's layer.
    Run,
    /// The folder's thumbnails, which start with the folder.
    Thumbs,
    /// The 4D file's full-size copy being read, which starts with the file.
    Reading,
    /// 4D PCA.
    Pca4d,
    /// Patch-PCA on two channels together.
    Two,
    /// The canvas's small pictures, which start with the graph.
    Small,
    /// None.
    Nothing,
}

/// The state of the run between frames.
pub(crate) struct Busy {
    out: PathBuf,
    case: &'static str,
    load: Load,
    plan: Vec<Pass>,
    at: usize,
    sub: u32,
    /// When this sub-step began.
    t: Instant,
    /// When the run began.
    t0: Instant,
    res: serde_json::Map<String, Json>,
    drag: Drag,
    det: DetDrag,
    events: Vec<Vec<egui::Event>>,
    frames: Vec<f64>,
    /// When the load began, and how long it lasted alone and with the drag.
    load_t0: Instant,
    alone: Option<f64>,
    while_dragging: Option<f64>,
    too_short: bool,
    /// The box clicked, when, and how long the click took to give its picture.
    target: Option<u64>,
    click_t: Instant,
    click_ms: Option<f64>,
    /// The first jump's frame times and when the jump was asked.
    switches: usize,
    /// The second of two runs, to be asked for once the first is going.
    second: Option<u64>,
    /// The 4D PCA's output, and what to look at again once its run is going.
    pca_out: Option<OutRef>,
    back: Option<OutRef>,
    /// The runs seen going in this pass: one is finished only after that, not on an earlier pass's result.
    seen: std::collections::HashSet<u64>,
}

impl Busy {
    pub(crate) fn new(out: PathBuf, case: &str) -> Busy {
        let case = CASES.iter().copied().find(|c| *c == case).unwrap_or(CASES[0]);
        trace::start();
        places::start();
        let (load, plan) = match case {
            "slider_while_run" => (Load::Run, vec![Pass::Quiet, Pass::Alone, Pass::Busy]),
            "slider_while_thumbs" => (Load::Thumbs, vec![Pass::Busy, Pass::Quiet]),
            "detector_while_reading" => (Load::Reading, vec![Pass::Busy, Pass::Quiet]),
            "detector_while_pca" => (Load::Pca4d, vec![Pass::Quiet, Pass::Alone, Pass::Busy]),
            "two_runs" => (Load::Two, vec![Pass::Quiet, Pass::Busy]),
            "jump" => (Load::Nothing, vec![Pass::Quiet]),
            _ => (Load::Small, vec![Pass::Busy, Pass::Quiet]),
        };
        Busy {
            out,
            case: CASES.iter().copied().find(|c| *c == case).unwrap_or(CASES[0]),
            load,
            plan,
            at: 0,
            sub: 0,
            t: Instant::now(),
            t0: Instant::now(),
            res: Default::default(),
            drag: Drag::new(),
            det: DetDrag::default(),
            events: vec![],
            frames: vec![],
            load_t0: Instant::now(),
            alone: None,
            while_dragging: None,
            too_short: false,
            target: None,
            click_t: Instant::now(),
            click_ms: None,
            switches: 0,
            second: None,
            pca_out: None,
            back: None,
            seen: Default::default(),
        }
    }

    fn go(&mut self, sub: u32) {
        eprintln!("{}: pass {} step {sub}, {:.1} s", self.case, self.at, self.t0.elapsed().as_secs_f64());
        self.sub = sub;
        self.t = Instant::now();
    }

    fn pass(&self) -> Pass {
        self.plan[self.at]
    }

    /// The next pass, or the end.
    fn next_pass(&mut self) {
        self.at += 1;
        self.go(100);
        self.frames.clear();
        self.drag = Drag::new();
        self.det = DetDrag::default();
        self.click_ms = None;
        self.seen.clear();
    }

    fn finished(&self) -> bool {
        self.at >= self.plan.len()
    }
}

/// The detector drag: one small move a frame, each timed from the move to the picture it gave.
#[derive(Default)]
struct DetDrag {
    /// When each move was made and not yet answered, with the request that was sent for it.
    moves: Vec<(Option<Instant>, Option<u64>)>,
    answers: Vec<f64>,
    made: usize,
    last_asked: u64,
    last_move: Option<Instant>,
    ended: Option<Instant>,
}

impl App {
    pub(crate) fn busy_events(&mut self, raw: &mut egui::RawInput) {
        if let Some(b) = &mut self.dev.busy {
            if !b.events.is_empty() {
                raw.events.extend(b.events.remove(0));
            }
        }
    }

    pub(crate) fn bench_busy_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.dev.busy.take() else { return };
        ctx.request_repaint();
        if self.busy_script(&mut b) {
            b.res.insert("case".into(), b.case.into());
            b.res.insert("load_s".into(), json!({"alone": b.alone, "while_dragging": b.while_dragging}));
            if b.too_short {
                b.res.insert("load_too_short".into(), true.into());
            }
            let text = serde_json::to_string_pretty(&Json::Object(b.res.clone())).unwrap();
            let _ = std::fs::write(&b.out, &text);
            println!("{text}");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.dev.busy = Some(b);
    }

    /// Whether the case's load is going on, if that can be told yet.
    fn busy_load_running(&self, b: &Busy) -> Option<bool> {
        let k = self.layers.busy_source().map(|s| (s.id.0, s.id.1))?;
        match b.load {
            Load::Run => {
                let id = self.busy_row(k, "patch_pca")?;
                self.layers.engine.run_status(BoxId(id)).map(|s| s.running)
            }
            Load::Thumbs => Some(self.busy_thumbs_missing() > 0),
            Load::Reading => Some(self.layers.scan_now().is_some_and(|n| !n.reading.is_empty())),
            Load::Pca4d if b.back.is_some() => Some(true),
            Load::Pca4d => {
                let id = self.bench_box("fourd_pca")?;
                self.layers.engine.run_status(id).map(|s| s.running)
            }
            Load::Two if b.second.is_some() => Some(true),
            Load::Two => {
                let ids = self.busy_two(k.0);
                Some(ids.iter().any(|id| self.layers.engine.run_status(BoxId(*id)).is_some_and(|s| s.running)))
            }
            Load::Small => Some(self.layers.small_pending()),
            Load::Nothing => Some(false),
        }
    }

    /// The layer of this kind on the picture's channel `k`.
    fn busy_row(&self, k: (u64, usize), filter: &str) -> Option<u64> {
        self.layers.rows(k).iter().find(|l| l.filter.id() == filter).map(|l| l.id)
    }

    /// The file's Patch-PCA boxes.
    fn busy_two(&self, file: u64) -> Vec<u64> {
        self.layers.recipe(file).map(|r| r.graph().nodes().iter().filter(|n| matches!(&n.what, What::Box(d) if d.id() == "patch_pca")).map(|n| n.id.0).collect()).unwrap_or_default()
    }

    /// Readable files with no small picture yet.
    fn busy_thumbs_missing(&self) -> usize {
        self.browser
            .order
            .iter()
            .filter(|&&i| {
                let e = &self.browser.files[i];
                !e.online && self.browser.atlas.uv(e.key).is_none() && !self.browser.tiles.get(&e.key).is_some_and(|t| t.err.is_some())
            })
            .count()
    }

    /// Starts the case's load (again), for the loads that are asked for.
    fn busy_start_load(&mut self, b: &mut Busy) {
        let Some(k) = self.layers.busy_source().map(|s| (s.id.0, s.id.1)) else { return };
        match b.load {
            Load::Run => {
                if let Some(id) = self.busy_row(k, "patch_pca") {
                    self.layers.busy_run(id, true);
                }
            }
            Load::Two => {
                let ids = self.busy_two(k.0);
                if let [first, second] = ids[..] {
                    self.layers.busy_show(k.0, first);
                    self.layers.busy_run(first, true);
                    b.second = Some(second);
                }
            }
            // PCA is run from its own line; once it is going the view goes back to the detector.
            Load::Pca4d => {
                let Some(detector) = self.layers.busy_shown(k.0) else { return };
                if let Some(out) = b.pca_out.clone() {
                    self.layers.engine.forget_run(out.node);
                    self.layers.busy_look(k.0, out);
                } else {
                    self.add_box_named("fourd_pca");
                    b.pca_out = self.layers.busy_shown(k.0).filter(|o| Some(o.node) == self.bench_box("fourd_pca"));
                }
                b.back = Some(detector);
            }
            _ => {}
        }
        b.load_t0 = Instant::now();
    }

    /// Whether what the case needs is on screen and settled.
    fn busy_ready(&mut self, b: &mut Busy) -> bool {
        let el = b.t.elapsed().as_secs_f64();
        let Some(src) = self.layers.busy_source().filter(|_| self.pending.is_none() && el > 0.5) else { return false };
        let k = (src.id.0, src.id.1);
        match b.case {
            "slider_while_run" => {
                let (Some(pca), Some(_)) = (self.busy_row(k, "patch_pca"), self.busy_row(k, "gaussian")) else { return false };
                // A run too short to drag over is made longer with a bigger patch (STEM_BUSY_PATCH, in the image's length unit).
                if let Some(size) = std::env::var("STEM_BUSY_PATCH").ok().and_then(|v| v.parse::<f64>().ok()) {
                    self.layers.set_param(k, pca, 0, fsb_engine::filters::Value::Num(size));
                }
                true
            }
            "slider_while_thumbs" => self.busy_row(k, "gaussian").is_some(),
            "detector_while_reading" | "detector_while_pca" => {
                if self.layers.scan_view().is_none() || self.layers.scan_now().and_then(|n| n.scan()).is_none() {
                    return false;
                }
                if b.sub == 0 {
                    // The bright field's ring is the detector the drag starts from.
                    self.bench_detector(None, 1);
                    b.t = Instant::now();
                    b.sub = 1;
                    return false;
                }
                el > 1.0 && self.layers.scan_view().is_some()
            }
            "two_runs" => {
                // Patch-PCA on each of the first two channels.
                if self.layers.channel_count(k.0) < 2 {
                    b.res.insert("error".into(), "the file has one channel".into());
                    return false;
                }
                if self.busy_two(k.0).is_empty() {
                    self.layers.graph_demo("two_runs", k);
                }
                true
            }
            "click_with_canvas" => {
                self.layers.pick.graph_face = true;
                self.layers.graph_demo("twelve", k);
                true
            }
            _ => self.layers.settled(&self.pic.cmp),
        }
    }

    pub(crate) fn busy_script(&mut self, b: &mut Busy) -> bool {
        if b.t0.elapsed().as_secs() > 900 {
            b.res.insert("error".into(), "the run did not finish".into());
            return true;
        }
        let frame_ms = self.timing.frame_ms.back().copied().unwrap_or(0.0);
        // A run is started from the line on screen: the second once the first is going, and it goes on.
        if let (Some(second), Some(file)) = (b.second, self.layers.file_on_screen().map(|f| f.0)) {
            if self.busy_two(file).first().is_some_and(|&first| self.layers.engine.run_status(BoxId(first)).is_some_and(|s| s.running)) {
                self.layers.busy_show(file, second);
                self.layers.busy_run(second, false);
                b.second = None;
            }
        }
        if b.load == Load::Two {
            for id in self.layers.file_on_screen().map(|f| self.busy_two(f.0)).unwrap_or_default() {
                if self.layers.engine.run_status(BoxId(id)).is_some_and(|s| s.running) {
                    b.seen.insert(id);
                }
            }
        }
        if let (Some(back), Some(out), Some(file)) = (b.back.clone(), b.pca_out.clone(), self.layers.file_on_screen().map(|f| f.0)) {
            if self.layers.engine.run_status(out.node).is_some_and(|s| s.running) {
                self.layers.busy_look(file, back);
                b.back = None;
            } else {
                self.layers.engine.run(out.node);
            }
        }
        // The first stage of every case: what it needs is on screen.
        if b.at == 0 && b.sub < 100 {
            if self.busy_ready(b) {
                b.sub = 100;
                b.t = Instant::now();
                b.load_t0 = Instant::now();
            }
            return false;
        }
        if b.finished() {
            return true;
        }
        let Some(src) = self.layers.busy_source() else { return false };
        let k = (src.id.0, src.id.1);
        let el = b.t.elapsed().as_secs_f64();
        let pass = b.pass();
        let name = match pass {
            Pass::Quiet => "quiet",
            Pass::Busy => "busy",
            Pass::Alone => "alone",
        };
        // Sub-steps: 100 begins a pass; 101 waits for the load to be going or to be quiet; 102 the
        // drag; 103 the drag's end; 104 the load's end.
        match b.sub {
            100 => {
                match pass {
                    Pass::Alone => {
                        self.busy_start_load(b);
                        b.go(101);
                    }
                    Pass::Quiet => {
                        // No load going on, and the picture still for a moment.
                        if self.busy_load_running(b) != Some(true) && el > 0.7 && self.layers.settled(&self.pic.cmp) {
                            b.go(102);
                        }
                    }
                    Pass::Busy => {
                        // Loads that are asked for start now; the others began with the file.
                        if b.at > 0 || !matches!(b.load, Load::Thumbs | Load::Reading | Load::Small) {
                            self.busy_start_load(b);
                        } else if b.load == Load::Thumbs {
                            b.load_t0 = self.browser.open_at.unwrap_or(b.t0);
                        }
                        b.go(101);
                    }
                }
                self.busy_selected_for_drag(b, k);
            }
            101 => match pass {
                Pass::Alone => {
                    let running = self.busy_load_running(b);
                    if running == Some(true) {
                        b.sub = 1101;
                    } else if el > 5.0 {
                        b.res.insert("alone_never_started".into(), true.into());
                        b.next_pass();
                    }
                }
                _ => {
                    // The load is going on: the drag begins.
                    let running = self.busy_load_running(b);
                    if running == Some(true) {
                        b.go(102);
                    } else if el > 5.0 || (running == Some(false) && el > 1.5) {
                        b.too_short = true;
                        b.go(102);
                    }
                }
            },
            1101 => {
                if self.busy_load_running(b) == Some(false) {
                    b.alone = Some(b.load_t0.elapsed().as_secs_f64());
                    b.next_pass();
                } else if el > 600.0 {
                    b.res.insert("alone_timed_out".into(), true.into());
                    b.next_pass();
                }
            }
            102 => {
                if self.busy_drag_frame(b, k, &src, frame_ms) {
                    if pass == Pass::Busy && self.busy_load_running(b) != Some(true) {
                        b.too_short = true;
                    }
                    b.go(103);
                }
            }
            103 => {
                if pass == Pass::Busy && b.while_dragging.is_none() && !matches!(b.load, Load::Nothing | Load::Two) && self.busy_load_running(b) == Some(false) {
                    b.while_dragging = Some(b.load_t0.elapsed().as_secs_f64());
                }
                if let Some(v) = self.busy_drag_end(b, k, &src) {
                    b.res.insert(name.into(), v);
                    if pass == Pass::Busy && b.while_dragging.is_none() && !matches!(b.load, Load::Nothing) {
                        b.go(104);
                    } else {
                        b.next_pass();
                    }
                }
            }
            104 => {
                if self.busy_load_running(b) == Some(false) {
                    b.while_dragging = Some(b.load_t0.elapsed().as_secs_f64());
                    b.next_pass();
                } else if el > 600.0 {
                    b.res.insert("load_timed_out".into(), true.into());
                    b.next_pass();
                }
            }
            _ => {}
        }
        false
    }

    /// For the slider cases: the layer dragged is selected before a drag.
    fn busy_selected_for_drag(&mut self, b: &Busy, k: (u64, usize)) {
        if matches!(b.case, "slider_while_run" | "slider_while_thumbs") {
            if let Some(id) = self.busy_row(k, "gaussian") {
                self.layers.select_quietly(id);
            }
        }
    }

    /// One frame of the drag the case makes: gives true once it is let go (or done).
    fn busy_drag_frame(&mut self, b: &mut Busy, k: (u64, usize), src: &std::sync::Arc<crate::graph::asking::Source>, frame_ms: f64) -> bool {
        match b.case {
            "slider_while_run" | "slider_while_thumbs" => {
                if b.frames.is_empty() {
                    let Some(id) = self.busy_row(k, "gaussian") else { return true };
                    self.layers.select_quietly(id);
                    let Some(row) = self.layers.row(k, id) else { return true };
                    b.drag.param = drag_param(&row.params, &row.filter, &src.info);
                    self.layers.busy_dirty();
                    self.drag_begin(&mut b.drag);
                    b.frames.push(0.0);
                }
                self.drag_frame(&mut b.drag, k, &src.info, frame_ms)
            }
            "detector_while_reading" | "detector_while_pca" => self.busy_detector_frame(b, frame_ms),
            "two_runs" => {
                if b.frames.is_empty() {
                    b.frames.push(0.0);
                    if b.pass() != Pass::Busy {
                        // One run alone: the first channel's.
                        b.load_t0 = Instant::now();
                        if let Some(id) = self.busy_two(k.0).first() {
                            self.layers.busy_show(k.0, *id);
                            self.layers.busy_run(*id, true);
                        }
                    }
                }
                true
            }
            "jump" => {
                // First to the file next to it, and when that is shown, back to it with it forgotten.
                let name = self.args.paths.first().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned());
                let Some(to) = self.browser.order.iter().position(|&i| Some(&self.browser.files[i].name) == name.as_ref()) else {
                    b.res.insert("error".into(), "the file is not in the folder".into());
                    return true;
                };
                if b.det.made == 0 {
                    let from = if to > 0 { to - 1 } else { to + 1 };
                    if from >= self.browser.order.len() {
                        b.res.insert("error".into(), "the folder has one file".into());
                        return true;
                    }
                    self.select(from);
                    b.det.made = 1;
                    b.t = Instant::now();
                    return false;
                }
                if self.pending.is_some() || b.t.elapsed().as_secs_f64() < 1.0 {
                    return false;
                }
                if let Some(key) = self.browser.entry_at(to).map(|e| e.key) {
                    self.loader.forget(key);
                    self.pic.gpu.forget(key);
                }
                b.switches = self.dev.switches.len();
                b.frames.push(0.0);
                self.select(to);
                true
            }
            _ => {
                // A click on another box of the canvas.
                if b.frames.is_empty() {
                    let Some(file) = self.layers.file_on_screen().map(|f| f.0) else { return true };
                    let ids: Vec<u64> = self.layers.recipe(file).map(|r| r.graph().nodes().iter().filter(|n| matches!(n.what, What::Box(_))).map(|n| n.id.0).collect()).unwrap_or_default();
                    // Boxes not yet looked at: the first is the busy click's, the next the quiet one's.
                    let Some(id) = ids.get(1 + b.at).copied() else { return true };
                    let Some(r) = places::get(&format!("box:{id}")) else {
                        if b.t.elapsed().as_secs_f64() > 5.0 {
                            b.res.insert("error".into(), format!("no box {id} on the canvas").into());
                            return true;
                        }
                        return false;
                    };
                    b.target = Some(id);
                    b.events = click_events_stay(r.center());
                    b.click_t = Instant::now();
                    b.frames.push(frame_ms);
                    return false;
                }
                b.frames.push(frame_ms);
                let arrived = b.events.is_empty() && b.target.is_some_and(|t| self.layers.busy_selected() == Some(t)) && self.layers.settled(&self.pic.cmp);
                if arrived || b.click_t.elapsed().as_secs_f64() > 20.0 {
                    b.click_ms = arrived.then(|| b.click_t.elapsed().as_secs_f64() * 1e3);
                    return true;
                }
                false
            }
        }
    }

    /// After the drag is let go: waits for what it measures, and gives it when it is there.
    fn busy_drag_end(&mut self, b: &mut Busy, k: (u64, usize), src: &std::sync::Arc<crate::graph::asking::Source>) -> Option<Json> {
        let el = b.t.elapsed().as_secs_f64();
        let frame_ms = self.timing.frame_ms.back().copied().unwrap_or(0.0);
        match b.case {
            "slider_while_run" | "slider_while_thumbs" => {
                // With the load still going the final result may be long coming: not waited for beyond the limit.
                // Over a layer that has not been run the final result is only the input passed on: not waited for long.
                let limit = if b.case == "slider_while_run" { 4.0 } else { 15.0 };
                let end = self.drag_wait(&mut b.drag, src, Some(limit))?;
                let fr: Vec<f64> = b.drag.frames.iter().skip(2).copied().collect();
                Some(json!({"frame_ms": stats_json(&fr), "timing": end.timing, "problems": end.problems}))
            }
            "detector_while_reading" | "detector_while_pca" => {
                let d = &b.det;
                if d.made >= DET_MOVES && (d.moves.is_empty() || d.ended.is_some_and(|t| t.elapsed().as_secs_f64() > 5.0)) {
                    let fr: Vec<f64> = b.frames.iter().skip(2).copied().collect();
                    Some(json!({"frame_ms": stats_json(&fr), "step_ms": stats_json(&d.answers), "moves": DET_MOVES, "shown": d.answers.len()}))
                } else {
                    self.busy_detector_frame(b, frame_ms);
                    None
                }
            }
            "two_runs" => {
                let mut ids = self.busy_two(k.0);
                if b.pass() != Pass::Busy {
                    ids.truncate(1);
                }
                let done = b.second.is_none() && !ids.is_empty() && ids.iter().all(|id| b.seen.contains(id) && self.layers.engine.run_status(BoxId(*id)).is_some_and(|s| s.complete && !s.running));
                if done {
                    let s = b.load_t0.elapsed().as_secs_f64();
                    if b.pass() == Pass::Busy {
                        b.while_dragging = Some(s);
                    } else {
                        b.alone = Some(s);
                    }
                    Some(json!({"all_finished_s": s, "runs": ids.len()}))
                } else if el > 600.0 {
                    Some(json!({"timed_out": true}))
                } else {
                    None
                }
            }
            "jump" => {
                let done = (self.pending.is_none() && self.shown.is_some() && el > 1.5) || el > 20.0;
                if !done {
                    b.frames.push(frame_ms);
                    return None;
                }
                let sw = self.dev.switches.get(b.switches)?;
                let longest = b.frames.iter().copied().fold(0.0, f64::max);
                Some(json!({"key_to_drawn_ms": sw.ms, "read_ms": sw.read_ms, "upload_ms": sw.upload_ms, "longest_frame_ms": longest, "size": format!("{}x{}", sw.w, sw.h)}))
            }
            _ => {
                let fr: Vec<f64> = b.frames.iter().skip(1).copied().collect();
                Some(json!({"click_to_drawn_ms": b.click_ms, "frame_ms": stats_json(&fr)}))
            }
        }
    }

    /// One frame of the detector drag, as `--bench-4d` makes it. Gives true when the moves are all made.
    fn busy_detector_frame(&mut self, b: &mut Busy, frame_ms: f64) -> bool {
        b.frames.push(frame_ms);
        let now = self.layers.scan_now().cloned();
        let Some(s) = now.as_ref().and_then(|n| n.scan()).cloned() else { return false };
        if b.det.made == 0 && b.det.moves.is_empty() {
            b.det.last_asked = self.layers.last_asked();
        }
        let asked = self.layers.last_asked();
        let d = &mut b.det;
        if asked != d.last_asked {
            d.last_asked = asked;
            if let Some(m) = d.moves.iter_mut().find(|m| m.1.is_none()) {
                m.1 = Some(asked);
            }
        }
        if let Some(c) = now.as_ref().map(|n| n.content) {
            if let Some(at) = d.moves.iter().position(|m| m.1 == Some(c)) {
                let (t, _) = d.moves.remove(at);
                if let Some(t) = t {
                    d.answers.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        if d.made < DET_MOVES && d.last_move.is_none_or(|t| t.elapsed().as_secs_f64() >= 1.0 / 60.0) {
            let Some((file, _)) = self.layers.file_on_screen() else { return false };
            let Some(view) = self.layers.scan_view() else { return false };
            let Some((_, params)) = self.layers.detector_in_hand(file, &view) else { return false };
            let shape = match VirtualDetector::placed(&params, &s.held) {
                Ok(Some(DetShape::Ring { c, r0, r1 })) => Some(DetShape::Ring { c: [c[0] + 1.0, c[1]], r0, r1 }),
                _ => None,
            };
            let Some(shape) = shape else {
                b.res.insert("drag_error".into(), "no ring to drag".into());
                b.det.made = DET_MOVES;
                b.det.moves.clear();
                return true;
            };
            self.bench_detector(Some(shape), 0);
            self.layers.link.pane_changed(true, false);
            let d = &mut b.det;
            d.moves.push((Some(Instant::now()), None));
            d.last_move = Some(Instant::now());
            d.made += 1;
            if d.made == DET_MOVES {
                self.layers.link.pane_changed(false, true);
                d.ended = Some(Instant::now());
                return true;
            }
        }
        false
    }
}
