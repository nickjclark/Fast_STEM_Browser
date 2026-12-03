//! `--bench-4d` (dev build).

use std::path::PathBuf;
use std::time::Instant;

use eframe::egui;
use fsb_engine::fourd::boxes::VirtualDetector;
use fsb_engine::fourd::com;
use fsb_engine::fourd::reduce::Method;
use fsb_engine::fourd::session::Session;
use fsb_engine::fourd::shapes::DetShape;
use fsb_engine::layers::Value;

use crate::App;

/// How many small moves the detector drag makes, one a frame.
const DRAG_MOVES: usize = 60;

/// `--bench-4d`: the 4D view on the file opened, each tool timed from asking to the binned result
/// shown and to the full-size one (with `STEM_4D_BIN` to hold a small file binned). With no
/// full-size copy (the scan held whole, or no room for one), the first result is the last: each
/// tool's time is then noted once, as `<tool>_s`. The detector's image and a rectangle's sum are
/// the window's own; PCA, NMF, SSB and the 4D filters are timed on a session of their own.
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
    session: Option<Session>,
}

impl FourDBench {
    pub(crate) fn new(out: PathBuf) -> FourDBench {
        FourDBench { out, step: 0, t: Instant::now(), res: Default::default(), whole: false, seq: 0, moves: Vec::new(), answers: Vec::new(), made: 0, last_asked: 0, last_move: None, session: None }
    }
}

impl App {
    /// Sets the detector of the box that makes the picture, as a change in the settings does.
    fn bench_detector(&mut self, shape: Option<DetShape>, preset: usize) {
        let Some((file, _)) = self.layers.file_on_screen() else { return };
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
        self.layers.pane_changed(false, false);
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
                    self.layers.pane_changed(true, false);
                    b.moves.push((Instant::now(), None));
                    b.last_move = Some(Instant::now());
                    b.made += 1;
                    if b.made == DRAG_MOVES {
                        self.layers.pane_changed(false, true);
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
                // The decompositions and the phase are timed on a session of their own.
                let Some(l) = self.shown.clone() else { return self.dev.fourd = Some(b) };
                let ctx2 = ctx.clone();
                b.session = Some(Session::open(&l.path, &l.data, l.meta.w * l.meta.h, 0, crate::repaint(&ctx2)));
                b.step = 6;
            }
            6 => {
                let Some(se) = b.session.as_mut() else { return self.dev.fourd = Some(b) };
                let st = se.step();
                if let Some(d) = st.repaint {
                    ctx.request_repaint_after(d);
                }
                if se.held.is_some() && se.reading.is_none() {
                    b.t = Instant::now();
                    b.session.as_mut().unwrap().reduce(Method::Pca);
                    b.step = 7;
                }
            }
            7 | 8 => {
                let m = if b.step == 7 { "pca" } else { "nmf" };
                let Some(se) = b.session.as_mut() else { return self.dev.fourd = Some(b) };
                let st = se.step();
                if let Some(d) = st.repaint {
                    ctx.request_repaint_after(d);
                }
                let full_det = se.full.as_ref().map(|h| h.det);
                let bin_done = !b.whole && se.comps.as_ref().is_some_and(|r| Some(r.det) != full_det);
                let (bin_key, key) = (format!("{m}_binned_s"), if b.whole { format!("{m}_s") } else { format!("{m}_full_s") });
                if bin_done && !b.res.contains_key(&bin_key) {
                    let r = se.comps.as_ref().unwrap();
                    let v = serde_json::json!({"s": el, "det": r.det, "weights": r.weight});
                    b.res.insert(bin_key, v);
                }
                let se = b.session.as_mut().unwrap();
                if se.comp_job.is_none() && se.comps.as_ref().is_some_and(|r| b.whole || Some(r.det) == full_det) {
                    let r = se.comps.as_ref().unwrap();
                    let v = serde_json::json!({"s": el, "det": r.det, "on": r.on, "weights": r.weight, "misfit": r.misfit});
                    b.res.insert(key, v);
                    next(&mut b);
                    if b.step == 8 {
                        b.session.as_mut().unwrap().reduce(Method::Nmf);
                    } else {
                        b.session.as_mut().unwrap().ssb();
                    }
                }
            }
            9 => {
                let Some(se) = b.session.as_mut() else { return self.dev.fourd = Some(b) };
                let st = se.step();
                if let Some(d) = st.repaint {
                    ctx.request_repaint_after(d);
                }
                if se.ssb.is_some() && !b.whole && !b.res.contains_key("ssb_binned_s") {
                    b.res.insert("ssb_binned_s".into(), el.into());
                }
                if let Some(e) = &se.ssb_note {
                    let e = e.clone();
                    note(&mut b, "ssb_error", e.into());
                    next(&mut b);
                } else if se.ssb_job.is_none() && (se.ssb_full || b.whole && se.ssb.is_some()) {
                    note(&mut b, if whole { "ssb_s" } else { "ssb_full_s" }, el.into());
                    next(&mut b);
                }
                if b.step == 10 {
                    // The 4D filters: centred and binned 2 x 2.
                    let se = b.session.as_mut().unwrap();
                    (se.centre, se.bin) = (true, 2);
                }
            }
            10 => {
                let Some(se) = b.session.as_mut() else { return self.dev.fourd = Some(b) };
                let st = se.step();
                if let Some(d) = st.repaint {
                    ctx.request_repaint_after(d);
                }
                if let Some(e) = &se.prep_note {
                    let e = e.clone();
                    note(&mut b, "prep_error", e.into());
                    done = true;
                } else if se.applied == (true, 2) {
                    let fd = se.full.as_ref().map(|h| (h.det, h.bin));
                    let v = serde_json::json!({"s": el, "held": se.held.as_ref().map(|h| (h.det, h.bin)), "full": fd});
                    note(&mut b, "centred_binned_s", v);
                    done = true;
                }
            }
            _ => {}
        }
        if b.t.elapsed().as_secs_f64() > 300.0 {
            let msg = format!("step {} did not finish", b.step);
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
