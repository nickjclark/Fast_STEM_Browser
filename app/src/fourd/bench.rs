//! `--bench-4d` (dev build).

use std::path::PathBuf;
use std::time::Instant;

use eframe::egui;
use fsb_engine::fourd::boxes::{Prepare, Ssb, VirtualDetector};
use fsb_engine::fourd::com;
use fsb_engine::fourd::shapes::DetShape;
use fsb_engine::graph::{BoxId, What};
use fsb_engine::filters::Value;

use crate::App;

/// How many small moves the detector drag makes, one a frame.
const DRAG_MOVES: usize = 60;

/// The boxes added after the rectangle's sum, each as (its id, the name its numbers are noted under).
const TOOLS: [(&str, &str); 4] = [("fourd_pca", "pca"), ("fourd_nmf", "nmf"), ("ssb", "ssb"), ("prepare", "prep")];

/// `--bench-4d`: the 4D view on the file opened, each tool timed from asking to the binned result
/// shown and to the full-size one (with `STEM_4D_BIN` to hold a small file binned). With no
/// full-size copy (the scan held whole, or no room for one), the first result is the last: each
/// tool's time is then noted once, as `<tool>_s`. The detector's image and a rectangle's sum are
/// the window's own; PCA, NMF, SSB and the 4D filters are boxes added to the graph under the
/// detector and timed from their run (or, for the two that run with the picture, from their settings).
pub(crate) struct FourDBench {
    out: PathBuf,
    step: usize,
    t: Instant,
    res: serde_json::Map<String, serde_json::Value>,
    /// No full-size copy beside the held data, as found once the data is held.
    whole: bool,
    /// The number of the last result taken when the last change was made.
    seq: u64,
    /// The drag: when each move was made and not yet answered, with the request that was sent for
    /// it, the time each answer took, and how many moves have been made.
    moves: Vec<(Instant, Option<u64>)>,
    answers: Vec<f64>,
    made: usize,
    last_asked: u64,
    last_move: Option<Instant>,
    /// The box being timed, the frames since it was added, and the picture on screen when it was set.
    tool: Option<BoxId>,
    frames: usize,
    /// The patterns' size as first held.
    det0: [usize; 2],
    shown: Option<std::sync::Arc<fsb_engine::loader::Loaded>>,
}

impl FourDBench {
    pub(crate) fn new(out: PathBuf) -> FourDBench {
        FourDBench { out, step: 0, t: Instant::now(), res: Default::default(), whole: false, seq: 0, moves: Vec::new(), answers: Vec::new(), made: 0, last_asked: 0, last_move: None, tool: None, frames: 0, det0: [0; 2], shown: None }
    }
}

impl App {
    /// Sets the detector of the box that makes the picture, as a change in the settings does.
    pub(crate) fn bench_detector(&mut self, shape: Option<DetShape>, preset: usize) {
        let Some((file, _)) = self.layers.file_on_screen() else { return };
        // A scan has a detector once one is added.
        if self.bench_box("virtual_detector").is_none() {
            self.add_box_named("virtual_detector");
        }
        let Some(view) = self.layers.scan_view() else { return };
        let Some((id, mut params)) = self.layers.detector_in_hand(file, &view) else { return };
        match shape {
            Some(s) => {
                let (choice, pts) = VirtualDetector::settings_of(&s);
                params[VirtualDetector::DETECTOR] = Value::Choice(choice);
                params[VirtualDetector::SHAPE] = Value::Weights(pts);
            }
            None => {
                params[VirtualDetector::DETECTOR] = Value::Choice(preset);
                params[VirtualDetector::SHAPE] = Value::Weights(Vec::new());
            }
        }
        self.layers.set_box(file, id.0, params);
        self.layers.link.pane_changed(false, false);
    }

    /// The first box of the file on screen with this id.
    pub(crate) fn bench_box(&self, id: &str) -> Option<BoxId> {
        let file = self.layers.file_on_screen()?.0;
        self.layers.recipe(file)?.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == id)).map(|n| n.id)
    }

    /// Changes one setting of a box, as the bar does.
    fn bench_set(&mut self, file: u64, id: BoxId, i: usize, v: Value) {
        if let Some(mut p) = self.layers.box_params(file, id) {
            p[i] = v;
            self.layers.set_box(file, id.0, p);
            self.layers.link.pane_changed(false, true);
        }
    }

    pub(crate) fn bench_4d_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.dev.fourd.take() else { return };
        ctx.request_repaint();
        let el = b.t.elapsed().as_secs_f64();
        let note = |b: &mut FourDBench, k: &str, v: serde_json::Value| {
            b.res.insert(k.into(), v);
        };
        let next = |b: &mut FourDBench| {
            b.step += 1;
            b.t = Instant::now();
        };
        let mut done = false;
        let now = self.layers.scan_now().cloned();
        let scan = now.as_ref().and_then(|n| n.scan()).cloned();
        let (full, seq) = now.as_ref().map_or((false, 0), |n| (n.full, n.seq));
        let whole = b.whole;
        match b.step {
            0 => {
                if let Some(s) = scan.as_ref().filter(|_| self.layers.scan_view().is_some()) {
                    note(&mut b, "held", serde_json::json!({"s": el, "bin": s.held.bin, "det": s.held.det}));
                    let copy = s.full.as_ref().map(|h| serde_json::json!({"det": h.det, "packed_bytes": h.bytes(), "from_file": h.full_from_file()}));
                    b.whole = copy.is_none();
                    b.det0 = s.held.det;
                    note(&mut b, "full_copy", copy.unwrap_or(serde_json::Value::Null));
                    next(&mut b);
                }
            }
            1 if scan.is_some() && (full || b.whole) => {
                if !b.whole {
                    note(&mut b, "sum_image_full_s", el.into());
                }
                self.bench_detector(None, 1);
                b.seq = seq;
                next(&mut b);
            }
            2 if scan.is_some() && seq > b.seq => {
                if !full && !b.whole && !b.res.contains_key("bright_field_binned_s") {
                    note(&mut b, "bright_field_binned_s", el.into());
                }
                if full || b.whole {
                    note(&mut b, if whole { "bright_field_s" } else { "bright_field_full_s" }, el.into());
                    // The drag starts from the bright field's ring.
                    next(&mut b);
                    b.made = 0;
                    b.moves.clear();
                    b.answers.clear();
                    b.last_asked = self.layers.last_asked();
                }
            }
            3 => {
                let Some(s) = scan.as_ref() else { return self.dev.fourd = Some(b) };
                // The request each move was sent as, and the moves each result answers.
                let asked = self.layers.last_asked();
                if asked != b.last_asked {
                    b.last_asked = asked;
                    if let Some(m) = b.moves.iter_mut().find(|m| m.1.is_none()) {
                        m.1 = Some(asked);
                    }
                }
                if let Some(c) = now.as_ref().map(|n| n.content) {
                    if let Some(at) = b.moves.iter().position(|m| m.1 == Some(c)) {
                        let (t, _) = b.moves.remove(at);
                        b.answers.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
                // One move a frame at 60 frames a second.
                if b.made < DRAG_MOVES && b.last_move.is_none_or(|t| t.elapsed().as_secs_f64() >= 1.0 / 60.0) {
                    let (_, params) = {
                        let Some((file, _)) = self.layers.file_on_screen() else { return self.dev.fourd = Some(b) };
                        let Some(view) = self.layers.scan_view() else { return self.dev.fourd = Some(b) };
                        let Some(d) = self.layers.detector_in_hand(file, &view) else { return self.dev.fourd = Some(b) };
                        d
                    };
                    let shape = match VirtualDetector::placed(&params, &s.held) {
                        Ok(Some(DetShape::Ring { c, r0, r1 })) => Some(DetShape::Ring { c: [c[0] + 1.0, c[1]], r0, r1 }),
                        _ => None,
                    };
                    let Some(shape) = shape else {
                        note(&mut b, "drag_error", "no ring to drag".into());
                        done = true;
                        self.dev.fourd = Some(b);
                        return self.bench_4d_finish(ctx, done);
                    };
                    self.bench_detector(Some(shape), 0);
                    self.layers.link.pane_changed(true, false);
                    b.moves.push((Instant::now(), None));
                    b.last_move = Some(Instant::now());
                    b.made += 1;
                    if b.made == DRAG_MOVES {
                        self.layers.link.pane_changed(false, true);
                        b.seq = seq;
                        b.t = Instant::now();
                    }
                } else if b.made >= DRAG_MOVES && (seq > b.seq && full || b.t.elapsed().as_secs_f64() > 20.0) {
                    let mut a = b.answers.clone();
                    a.sort_by(f64::total_cmp);
                    let median = a.get(a.len() / 2).copied().unwrap_or(f64::NAN);
                    let worst = a.last().copied().unwrap_or(f64::NAN);
                    let settled = b.t.elapsed().as_secs_f64();
                    note(&mut b, "drag", serde_json::json!({"moves": DRAG_MOVES, "shown": a.len(), "median_ms": median, "worst_ms": worst, "settled_s": settled}));
                    // A rectangle's sum: binned, then at full size.
                    let [sh, sw] = s.held.scan;
                    self.fourd.pick = Some([sh / 4, sw / 4, sh / 2, sw / 2]);
                    next(&mut b);
                }
            }
            4 => {
                let f = &self.fourd;
                if f.pick_sum.is_some() && !b.whole && !b.res.contains_key("rectangle_sum_binned_s") {
                    note(&mut b, "rectangle_sum_binned_s", el.into());
                }
                if b.whole && f.pick_sum.is_some() || f.full_done.as_ref().is_some_and(|(_, o)| o.is_some()) {
                    note(&mut b, if whole { "rectangle_sum_s" } else { "rectangle_sum_full_s" }, el.into());
                    self.fourd.pick = Some([3, 3, 4, 4]);
                    next(&mut b);
                }
            }
            5 => {
                // The centre of mass over the bright field's pixels, on the binned patterns and
                // on the full-size ones.
                let Some(s) = scan.as_ref() else { return self.dev.fourd = Some(b) };
                let rows = |h: &fsb_engine::fourd::Held| {
                    let det = fsb_engine::fourd::Detector::ring(h.det, h.det[1] as f64 / 2.0, h.det[0] as f64 / 2.0, 0.0, h.det[0].min(h.det[1]) as f64 / 4.0);
                    let t = Instant::now();
                    let c = com::com(h, &det);
                    (t.elapsed().as_secs_f64(), c.x.len())
                };
                let (t, _) = rows(&s.held);
                note(&mut b, if whole { "com_s" } else { "com_binned_s" }, t.into());
                if let Some(f) = s.full.as_ref().filter(|f| f.det != s.held.det) {
                    let (t, _) = rows(f);
                    note(&mut b, "com_full_s", t.into());
                }
                b.t = Instant::now();
                // The decompositions, the phase and the filters are boxes added to the graph.
                b.frames = 0;
                b.step = 6;
            }
            6.. if (b.step - 6) / 3 < TOOLS.len() => {
                let which = (b.step - 6) / 3;
                let (box_id, key) = TOOLS[which];
                match (b.step - 6) % 3 {
                    // The box is added under the first detector.
                    0 => {
                        if let Some(d) = self.bench_box("virtual_detector") {
                            self.layers.select_quietly(d.0);
                        }
                        if !self.add_box_named(box_id) {
                            note(&mut b, "error", format!("no box {box_id}").into());
                            done = true;
                        }
                        b.tool = self.bench_box(box_id);
                        b.frames = 0;
                        next(&mut b);
                    }
                    // Its request is with the engine, and it is set as the check sets it; the boxes
                    // that run on Run are run.
                    1 => {
                        b.frames += 1;
                        if b.frames >= 10 && self.layers.engine.work().is_empty() && self.layers.settled(&self.pic.cmp) {
                            let Some(id) = b.tool else { return self.dev.fourd = Some(b) };
                            let Some(file) = self.layers.file_on_screen().map(|f| f.0) else { return self.dev.fourd = Some(b) };
                            match box_id {
                                "ssb" => self.bench_set(file, id, Ssb::CONVERGENCE, Value::Num(25.0)),
                                "prepare" => {
                                    self.bench_set(file, id, Prepare::CENTRE, Value::Choice(1));
                                    self.bench_set(file, id, Prepare::BIN, Value::Choice(1));
                                    // The picture is the detector's again, so the scan shown is the filtered one.
                                    if let Some(d) = self.bench_box("virtual_detector") {
                                        self.layers.select_quietly(d.0);
                                    }
                                }
                                _ => self.layers.engine.run(id),
                            }
                            b.shown = self.layers.result_pixels();
                            next(&mut b);
                            b.frames = 0;
                        }
                    }
                    _ => {
                        // A few frames for the new settings to reach the engine before its answer is taken.
                        b.frames += 1;
                        let Some(id) = b.tool.filter(|_| b.frames >= 5) else { return self.dev.fourd = Some(b) };
                        let engine = &self.layers.engine;
                        let (report, error) = engine.run_detail(id).map_or((Default::default(), None), |r| (r.0, r.2));
                        let (working, complete) = match box_id {
                            "fourd_pca" | "fourd_nmf" => engine.run_status(id).map_or((true, false), |s| (s.running, s.complete)),
                            _ => engine.background_status(id).unwrap_or((true, false)),
                        };
                        let dets = scan.as_ref().map(|s| (s.held.det, s.full.as_ref().map(|f| f.det)));
                        if let Some(e) = error {
                            note(&mut b, &format!("{key}_error"), e.into());
                            next(&mut b);
                            b.frames = 0;
                            done = which + 1 == TOOLS.len();
                        } else {
                            let binned_key = format!("{key}_binned_s");
                            let result_key = if b.whole { format!("{key}_s") } else { format!("{key}_full_s") };
                            match box_id {
                                "fourd_pca" | "fourd_nmf" => {
                                    if working && !b.whole && !report.scree.is_empty() && !b.res.contains_key(&binned_key) {
                                        note(&mut b, &binned_key, serde_json::json!({"s": el, "det": dets.map(|d| d.0), "weights": report.scree}));
                                    }
                                    if !working && complete {
                                        note(&mut b, &result_key, serde_json::json!({"s": el, "det": dets.map(|d| d.1.unwrap_or(d.0)), "on": report.text, "weights": report.scree}));
                                        next(&mut b);
                                        b.frames = 0;
                                    }
                                }
                                "ssb" => {
                                    let changed = match (&b.shown, self.layers.result_pixels()) {
                                        (Some(a), Some(n)) => !std::sync::Arc::ptr_eq(a, &n),
                                        (None, Some(_)) => true,
                                        _ => false,
                                    };
                                    if working && changed && !b.whole && !b.res.contains_key("ssb_binned_s") {
                                        note(&mut b, "ssb_binned_s", el.into());
                                    }
                                    if !working && complete {
                                        let k = if b.whole { "ssb_s" } else { "ssb_full_s" };
                                        note(&mut b, k, el.into());
                                        next(&mut b);
                                        b.frames = 0;
                                    }
                                }
                                _ => {
                                    // The 4D filters: centred and binned 2 x 2.
                                    let binned = scan.as_ref().is_some_and(|s| s.held.det[0] * 2 <= b.det0[0] + 1) && full;
                                    if !working && complete && binned {
                                        let held = scan.as_ref().map(|s| (s.held.det, s.held.bin));
                                        let full = scan.as_ref().and_then(|s| s.full.as_ref()).map(|h| (h.det, h.bin));
                                        note(&mut b, "centred_binned_s", serde_json::json!({"s": el, "held": held, "full": full}));
                                        done = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        if b.t.elapsed().as_secs_f64() > 300.0 {
            let msg = format!("step {} did not finish: {}", b.step, self.layers.why_unsettled());
            note(&mut b, "error", msg.into());
            done = true;
        }
        self.dev.fourd = Some(b);
        self.bench_4d_finish(ctx, done);
    }

    /// Writes the numbers and closes the window when the run is over.
    fn bench_4d_finish(&mut self, ctx: &egui::Context, done: bool) {
        if !done {
            return;
        }
        let Some(b) = self.dev.fourd.take() else { return };
        let text = serde_json::to_string_pretty(&serde_json::Value::Object(b.res.clone())).unwrap();
        let _ = std::fs::write(&b.out, &text);
        println!("{text}");
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        self.dev.fourd = Some(b);
    }
}
