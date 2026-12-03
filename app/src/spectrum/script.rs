//! `--check-spectrum`: the spectrum view played with pointer and key events, with a check after
//! each step against what the engine itself makes. Built only with the `dev` feature; nothing here
//! runs unless the option is given. It opens a file with two spectrum images (dual EELS), picks
//! the core-loss one and drags an energy window on its spectrum, undoes and redoes the drag, picks
//! the low-loss one and drags its own window, then goes back: both are in use at once and each
//! keeps its window.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Modifiers, Pos2};
use fsb_engine::graph::BoxId;
use fsb_engine::spectrum::{self as sp, Control, EelsSignal};
use serde_json::json;

use super::window_of;
use crate::App;
use crate::dev::places;
use crate::filters::scripts::drag_events;

/// What a step keeps for the checks after it.
type Store = HashMap<&'static str, Vec<f32>>;

enum Act {
    /// Pointer and key events, one list for each frame.
    Events(Vec<Vec<egui::Event>>),
    Wait(u32),
    /// Waits, up to a minute, until the window has nothing left to make.
    Settled,
    Check(&'static str, fn(&App, &mut Store) -> bool),
    Do(fn(&mut App, &mut Store, &mut Vec<Vec<egui::Event>>)),
}
use Act::*;

pub(crate) struct SpectrumCheck {
    out: PathBuf,
    t: Instant,
    started: bool,
    acts: VecDeque<Act>,
    /// Events not yet put into a frame.
    pub(crate) events: VecDeque<Vec<egui::Event>>,
    wait: u32,
    waiting_since: Option<Instant>,
    store: Store,
    checks: Vec<(&'static str, bool)>,
}

impl SpectrumCheck {
    pub(crate) fn new(out: PathBuf) -> SpectrumCheck {
        places::start();
        SpectrumCheck { out, t: Instant::now(), started: false, acts: VecDeque::new(), events: VecDeque::new(), wait: 0, waiting_since: None, store: HashMap::new(), checks: Vec::new() }
    }
}

// ---------------------------------------------------------------- reading the window

fn signal(a: &App) -> Option<Arc<EelsSignal>> {
    a.spectrum_signal()
}

/// The window the energy window box in hand is set to.
fn window(a: &App) -> Option<(f64, f64)> {
    let (_, _, v) = a.spectrum_hand()?;
    window_of(&v, &signal(a)?.energy)
}

/// The picture on screen, the full-size result.
fn picture(a: &App) -> Option<Vec<f32>> {
    a.layers.result_pixels().map(|l| l.data.to_vec())
}

/// What the engine makes for the window as set: the sum over its channels, from the spectra.
fn expected(a: &App) -> Option<Vec<f32>> {
    let sig = signal(a)?;
    let (_, _, v) = a.spectrum_hand()?;
    let channels = window_of(&v, &sig.energy).map_or(0..sig.ne, |(x, y)| sig.energy.channels_between(x, y));
    let sum = sig.window_image(sp::Rect::full(sig.nx, sig.ny), channels, 1 << 30, &Control::none()).ok()?;
    Some(sum.iter().map(|v| *v as f32).collect())
}

fn near(a: &[f32], b: &[f32]) -> bool {
    let top = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9);
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4 * top)
}

/// The picture is what the engine makes for the window as set.
fn is_engines(a: &App, _: &mut Store) -> bool {
    matches!((picture(a), expected(a)), (Some(p), Some(e)) if near(&p, &e))
}

/// Every energy window box of the file's graph, with its settings.
fn all_windows(a: &App) -> Vec<(BoxId, fsb_engine::layers::Params)> {
    let Some((file, _)) = a.layers.file_on_screen() else { return Vec::new() };
    let Some(r) = a.layers.recipe(file) else { return Vec::new() };
    let boxes = &r.graph().nodes();
    boxes.iter().filter(|n| matches!(&n.what, fsb_engine::graph::What::Box(d) if d.first_row_of() == Some(fsb_engine::graph::DataKind::SpectrumImage))).map(|n| (n.id, n.v.clone())).collect()
}

// ---------------------------------------------------------------- places on screen

/// The screen place on the spectrum pane that is `frac` of the way along the energy axis, with all
/// of it shown.
fn on_axis(frac: f32) -> Pos2 {
    let r = places::get("4d_pattern").unwrap_or(egui::Rect::ZERO);
    let (left, right) = (r.left() + 58.0, r.right() - 14.0);
    Pos2::new(left + frac * (right - left), r.center().y)
}

/// The energy `frac` of the way along the axis.
fn energy_at(a: &App, frac: f64) -> Option<f64> {
    let e = signal(a)?.energy.clone();
    Some(e.offset + frac * (e.energy(e.channels.saturating_sub(1)) - e.offset))
}

fn key(k: egui::Key, ctrl: bool) -> Vec<Vec<egui::Event>> {
    let modifiers = if ctrl { Modifiers::COMMAND | Modifiers::CTRL } else { Modifiers::NONE };
    let event = |pressed| egui::Event::Key { key: k, physical_key: None, pressed, repeat: false, modifiers };
    vec![vec![event(true)], vec![event(false)]]
}

/// Picks the file's spectrum image whose name starts with `what`, in the channel list.
fn pick(a: &mut App, what: &str) {
    let Some(s) = a.shown.clone() else { return };
    let Some(out) = a.layers.extra_outputs(s.key).into_iter().find(|e| e.0.starts_with(what)) else { return };
    a.layers.pick_output((s.key, s.channel), &out.0, &s.meta.channels);
}

/// Whether the window is where a drag from `from` to `to` (fractions of the axis) leaves it.
fn dragged_to(a: &App, from: f64, to: f64) -> bool {
    let (Some((x, y)), Some(e0), Some(e1), Some(sig)) = (window(a), energy_at(a, from), energy_at(a, to), signal(a)) else { return false };
    let tol = (sig.energy.end() - sig.energy.offset).abs() * 0.015;
    (x - e0).abs() <= tol && (y - e1).abs() <= tol
}

// ---------------------------------------------------------------- the steps

fn steps() -> Vec<Act> {
    vec![
        Settled,
        Check("a file with two spectrum images opens on its image", |a, _| !a.spectrum_on()),
        // The core-loss one: an energy window, the spectrum on the left, the image on the right.
        Do(|a, _, _| pick(a, "EELS core-loss")),
        Wait(10),
        Settled,
        Check("picking EELS core-loss opens the spectrum view with an energy window on it", |a, _| a.spectrum_on() && a.spectrum_hand().is_some() && signal(a).is_some()),
        Check("the picture is the sum of every spectrum", |a, st| {
            st.insert("core offset", vec![signal(a).map_or(f32::NAN, |s| s.energy.offset as f32)]);
            window(a).is_none() && is_engines(a, st)
        }),
        // A drag on the spectrum makes the window; the image follows.
        Do(|_, _, ev| ev.extend(drag_events(on_axis(0.30), on_axis(0.50), 12))),
        Wait(10),
        Settled,
        Check("a drag on the spectrum sets the box's From and To", |a, _| dragged_to(a, 0.30, 0.50)),
        Check("and the picture is the engine's for that window", is_engines),
        Do(|a, st, _| {
            let (from, to) = window(a).unwrap_or((f64::NAN, f64::NAN));
            st.insert("core window", vec![from as f32, to as f32]);
            st.insert("core picture", picture(a).unwrap_or_default());
        }),
        // One Undo step takes the whole drag back.
        Events(key(egui::Key::Z, true)),
        Wait(12),
        Settled,
        Check("one Undo takes the window back to every energy", |a, _| window(a).is_none()),
        Events(key(egui::Key::Y, true)),
        Wait(12),
        Settled,
        Check("and Redo puts the drag back", |a, _| dragged_to(a, 0.30, 0.50)),
        // The window's edge dragged: the window is resized.
        Do(|a, _, ev| {
            let Some(e1) = window(a).map(|w| w.1) else { return };
            let e = signal(a).map(|s| s.energy.clone());
            let Some(e) = e else { return };
            let frac = ((e1 - e.offset) / (e.energy(e.channels - 1) - e.offset)) as f32;
            ev.extend(drag_events(on_axis(frac), on_axis(frac + 0.15), 12));
        }),
        Wait(10),
        Settled,
        Check("dragging the right edge widens the window", |a, _| dragged_to(a, 0.30, 0.65)),
        Check("and the picture is the engine's for it", is_engines),
        Do(|a, st, _| {
            let (from, to) = window(a).unwrap_or((f64::NAN, f64::NAN));
            st.insert("core window", vec![from as f32, to as f32]);
            st.insert("core picture", picture(a).unwrap_or_default());
            st.insert("core box", vec![a.spectrum_hand().map_or(-1.0, |h| h.1.0 as f32)]);
        }),
        // The low-loss one has its own window and picture.
        Do(|a, _, _| pick(a, "EELS low-loss")),
        Wait(10),
        Settled,
        Check("picking EELS low-loss shows its own spectrum image", |a, st| {
            let was = st.get("core offset").and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
            signal(a).is_some_and(|s| (s.energy.offset as f32 - was).abs() > 1e-3) && a.spectrum_on()
        }),
        Check("with its own window, on every energy, and its own picture", |a, st| {
            let core = st.get("core box").and_then(|v| v.first().copied()).unwrap_or(-1.0);
            a.spectrum_hand().is_some_and(|h| h.1.0 as f32 != core) && window(a).is_none() && is_engines(a, st)
        }),
        Do(|_, _, ev| ev.extend(drag_events(on_axis(0.40), on_axis(0.60), 12))),
        Wait(10),
        Settled,
        Check("a drag on the low-loss spectrum sets its window", |a, _| dragged_to(a, 0.40, 0.60)),
        Check("and its picture is the engine's", is_engines),
        // Both are in use at once.
        Check("both energy windows are in the graph, each set", |a, st| {
            let all = all_windows(a);
            let core = st.get("core box").and_then(|v| v.first().copied()).unwrap_or(-1.0);
            let set = |v: &fsb_engine::layers::Params| v.iter().take(2).all(|x| !x.num().is_nan());
            all.len() == 2 && all.iter().all(|w| set(&w.1)) && all.iter().any(|w| w.0.0 as f32 == core)
        }),
        // Back to the core-loss one: the window is as it was left.
        Do(|a, _, _| pick(a, "EELS core-loss")),
        Wait(10),
        Settled,
        Check("back on core-loss, its window is as it was left", |a, st| {
            let want = st.get("core window").cloned().unwrap_or_default();
            matches!(window(a), Some((x, y)) if want.len() == 2 && (x as f32 - want[0]).abs() < 1e-3 && (y as f32 - want[1]).abs() < 1e-3)
        }),
        Check("and its picture is the engine's", is_engines),
        Check("and is the picture it was", |a, st| matches!((picture(a), st.get("core picture")), (Some(p), Some(w)) if near(&p, w))),
        // Sum on the image goes back to every energy, as one step.
        Do(|a, _, _| {
            if let Some((file, id, v)) = a.spectrum_hand() {
                a.layers.set_box(file, id.0, super::with_window(&v, None));
                a.layers.pane_changed(false, true);
            }
        }),
        Wait(10),
        Settled,
        Check("Sum puts the window back to every energy and the picture is the engine's", |a, st| window(a).is_none() && is_engines(a, st)),
    ]
}

// ---------------------------------------------------------------- the run

impl App {
    /// Once a frame, once everything is drawn.
    pub(crate) fn check_spectrum_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.dev.spectrum_check.take() else { return };
        ctx.request_repaint();
        if self.check_spectrum_script(&mut b) {
            let failed = b.checks.iter().filter(|c| !c.1).count();
            let text = serde_json::to_string_pretty(&json!({
                "passed": b.checks.len() - failed,
                "failed": failed,
                "checks": b.checks.iter().map(|c| json!({"name": c.0, "ok": c.1})).collect::<Vec<_>>(),
            }))
            .unwrap();
            let _ = std::fs::write(&b.out, &text);
            println!("spectrum: {} passed, {failed} failed", b.checks.len() - failed);
            if failed > 0 {
                std::process::exit(1);
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        self.dev.spectrum_check = Some(b);
    }

    fn check_spectrum_script(&mut self, b: &mut SpectrumCheck) -> bool {
        if b.t.elapsed().as_secs() > 300 {
            println!("FAIL  the run did not finish");
            b.checks.push(("the run finished", false));
            return true;
        }
        if !b.started {
            if self.layers.file_on_screen().is_none() || self.pending.is_some() || b.t.elapsed().as_secs_f64() < 0.5 {
                return false;
            }
            b.started = true;
            b.acts = steps().into();
            return false;
        }
        if !b.events.is_empty() {
            return false;
        }
        if b.wait > 0 {
            b.wait -= 1;
            return false;
        }
        loop {
            match b.acts.pop_front() {
                None => return true,
                Some(Check(name, f)) => {
                    let ok = f(self, &mut b.store);
                    println!("{}  {name}", if ok { "ok  " } else { "FAIL" });
                    b.checks.push((name, ok));
                }
                Some(Do(f)) => {
                    // Its events are put into the frames that follow.
                    let mut ev = Vec::new();
                    f(self, &mut b.store, &mut ev);
                    b.events.extend(ev);
                    return false;
                }
                Some(Events(v)) => {
                    b.events.extend(v);
                    return false;
                }
                Some(Wait(n)) => {
                    b.wait = n;
                    return false;
                }
                Some(Settled) => {
                    let since = *b.waiting_since.get_or_insert_with(Instant::now);
                    let ready = self.spectrum_ready();
                    if ready || since.elapsed().as_secs() > 15 {
                        b.waiting_since = None;
                        if !ready {
                            println!("FAIL  the window did not settle: spectrum {} filters {} ({}) work {:?}", self.spectrum_settled(), self.layers.settled(&self.pic.cmp), self.layers.why_unsettled(), self.layers.engine.work().iter().map(|w| w.what.clone()).collect::<Vec<_>>());
                            b.checks.push(("the window settled", false));
                        }
                        continue;
                    }
                    b.acts.push_front(Settled);
                    return false;
                }
            }
        }
    }

    /// The pointer and key events of the scripted run, one list for each frame.
    pub(crate) fn check_spectrum_events(&mut self, raw: &mut egui::RawInput) {
        if let Some(b) = &mut self.dev.spectrum_check {
            if let Some(e) = b.events.pop_front() {
                raw.events.extend(e);
            }
        }
    }

    /// Nothing is left to make for what is on screen.
    fn spectrum_ready(&self) -> bool {
        self.spectrum_settled() && self.layers.settled(&self.pic.cmp) && self.layers.engine.work().is_empty()
    }
}
