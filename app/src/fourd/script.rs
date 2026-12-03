//! `--check-4d`: the 4D view played with pointer and key events, with a check after each step
//! against what the engine itself makes. Built only with the `dev` feature; nothing here runs
//! unless the option is given. It opens a 4D file, picks a place and a rectangle on the scan image,
//! adds a Gaussian, presses BF, drags its ring, undoes the drag, and draws a rectangle on the pattern.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::Instant;

use eframe::egui::{self, Modifiers, Pos2, Vec2};
use fsb_engine::fourd::boxes::VirtualDetector;
use fsb_engine::fourd::shapes::DetShape;
use fsb_engine::graph::{BoxId, Scan};
use fsb_engine::layers::Stop;
use serde_json::json;

use crate::App;
use crate::dev::places;
use crate::filters::scripts::{click_events_stay, drag_events};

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

pub(crate) struct FourDCheck {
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

impl FourDCheck {
    pub(crate) fn new(out: PathBuf) -> FourDCheck {
        places::start();
        FourDCheck { out, t: Instant::now(), started: false, acts: VecDeque::new(), events: VecDeque::new(), wait: 0, waiting_since: None, store: HashMap::new(), checks: Vec::new() }
    }
}

// ---------------------------------------------------------------- reading the window

fn scan_of(a: &App) -> Option<Scan> {
    a.layers.scan_now()?.scan().cloned()
}

/// The settings of the detector that makes the picture.
fn detector(a: &App) -> Option<(BoxId, fsb_engine::layers::Params)> {
    let view = a.layers.scan_view()?;
    a.layers.detector_in_hand(a.layers.file_on_screen()?.0, &view)
}

fn choice(a: &App) -> Option<usize> {
    detector(a).map(|d| VirtualDetector::choice(&d.1))
}

/// The picture on screen, the full-size result.
fn picture(a: &App) -> Option<Vec<f32>> {
    a.layers.result_pixels().map(|l| l.data.to_vec())
}

/// What the engine makes for these settings, from the patterns as the scan holds them.
fn expected(a: &App) -> Option<Vec<f32>> {
    let scan = scan_of(a)?;
    let (_, params) = detector(a)?;
    let (held, mask) = match &scan.full {
        Some(f) => (f.clone(), scan.left_out_full.clone()),
        None => (scan.held.clone(), scan.left_out.clone()),
    };
    match VirtualDetector::placed(&params, &scan.held).ok()? {
        None if mask.is_none() => Some(held.totals()),
        shape => {
            let det = match shape {
                Some(s) => s.pixels(held.det, held.bin, mask.as_ref().map(|m| m.as_slice())),
                None => fsb_engine::fourd::Detector { pixels: (0..(held.det[0] * held.det[1]) as u32).map(|p| (p, 1.0)).collect() }.without(mask.as_ref().map(|m| m.as_slice())),
            };
            held.images_while(&[&det.pixels], &Stop::never()).ok()?.pop()
        }
    }
}

/// How much a picture varies.
fn spread(v: &[f32]) -> f32 {
    let m = v.iter().sum::<f32>() / v.len().max(1) as f32;
    v.iter().map(|x| (x - m) * (x - m)).sum::<f32>()
}

fn near(a: &[f32], b: &[f32]) -> bool {
    let top = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9);
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4 * top)
}

/// The picture is what the engine makes for the detector as set.
fn is_engines(a: &App, _: &mut Store) -> bool {
    matches!((picture(a), expected(a)), (Some(p), Some(e)) if near(&p, &e))
}

// ---------------------------------------------------------------- places on screen

fn pos(name: &str) -> Pos2 {
    places::get(name).map_or(Pos2::ZERO, |r| r.center())
}

/// The screen place of scan position (`x`, `y`) on the scan image.
fn on_image(a: &App, x: f32, y: f32) -> Pos2 {
    let r = places::get("4d_image").unwrap_or(egui::Rect::ZERO);
    a.pic.im.to_screen(r, Vec2::new(x + 0.5, y + 0.5))
}

/// The screen place of full pattern pixel (`x`, `y`) on the pattern.
fn on_pattern(a: &App, x: f64, y: f64) -> Pos2 {
    let r = places::get("4d_pattern").unwrap_or(egui::Rect::ZERO);
    a.fourd.pz.to_screen(r, Vec2::new(x as f32, y as f32))
}

fn key(k: egui::Key, ctrl: bool) -> Vec<Vec<egui::Event>> {
    let modifiers = if ctrl { Modifiers::COMMAND | Modifiers::CTRL } else { Modifiers::NONE };
    let event = |pressed| egui::Event::Key { key: k, physical_key: None, pressed, repeat: false, modifiers };
    vec![vec![event(true)], vec![event(false)]]
}

// ---------------------------------------------------------------- the steps

fn steps() -> Vec<Act> {
    vec![
        Settled,
        Check("a 4D file opens on its scan, with a virtual detector on Sum", |a, _| a.fourd_on() && choice(a) == Some(0) && scan_of(a).is_some()),
        Check("the picture is the sum of each pattern, as the engine makes it", is_engines),
        Check("the mean pattern is on the left", |a, _| a.fourd.pick.is_none() && a.fourd.has_pattern()),
        // A click on the scan image picks that place: its pattern.
        Do(|a, _, ev| {
            let p = on_image(a, 5.0, 7.0);
            ev.extend(click_events_stay(p));
        }),
        Wait(10),
        Settled,
        Check("a click on the scan image picks that position", |a, _| a.fourd.pick == Some([7, 5, 8, 6])),
        Check("and the pattern is that position's", |a, _| match (scan_of(a), a.fourd.shown_pattern()) {
            (Some(s), Some(p)) => {
                let want = match &s.full {
                    Some(f) => f.pattern(7, 5),
                    None => s.held.pattern(7, 5),
                };
                near(&p, &want)
            }
            _ => false,
        }),
        // A drag picks a rectangle: the sum of its patterns.
        Do(|a, _, ev| {
            let (p, q) = (on_image(a, 10.0, 12.0), on_image(a, 20.0, 30.0));
            ev.extend(drag_events(p, q, 8));
        }),
        Wait(10),
        Settled,
        Wait(20),
        Settled,
        Check("a drag on the scan image picks a rectangle of positions", |a, _| a.fourd.pick == Some([12, 10, 31, 21])),
        Check("and the pattern is the sum of theirs, at full size", |a, _| match (scan_of(a), a.fourd.shown_pattern()) {
            (Some(s), Some(p)) => {
                let sum = match &s.full {
                    Some(f) => f.patterns_sum_while([12, 10, 31, 21], &Stop::never()).unwrap_or_default(),
                    None => s.held.patterns_sum([12, 10, 31, 21], None),
                };
                let want: Vec<f32> = sum.iter().map(|v| *v as f32).collect();
                near(&p, &want)
            }
            _ => false,
        }),
        // The detector selected, and BF pressed: the ring is on the disc.
        Do(|a, _, _| {
            if let Some((id, _)) = detector(a) {
                a.layers.select_quietly(id.0);
            }
        }),
        Wait(8),
        Do(|_, _, ev| {
            let p = pos("4d_det_BF");
            ev.extend(click_events_stay(p));
        }),
        Wait(10),
        Settled,
        Check("BF is the detector and the ring is on the disc", |a, _| matches!((detector(a), scan_of(a)), (Some((_, v)), Some(s)) if VirtualDetector::choice(&v) == 1 && matches!(VirtualDetector::placed(&v, &s.held), Ok(Some(DetShape::Ring { .. }))))),
        // Its rim dragged outward, with the Gaussian still on top.
        Do(|a, st, ev| {
            let (Some((_, v)), Some(s)) = (detector(a), scan_of(a)) else { return };
            let Ok(Some(DetShape::Ring { c, r1, .. })) = VirtualDetector::placed(&v, &s.held) else { return };
            st.insert("radius", vec![r1 as f32]);
            let (from, to) = (on_pattern(a, c[0] + r1, c[1]), on_pattern(a, c[0] + r1 + 12.0, c[1]));
            ev.extend(drag_events(from, to, 20));
        }),
        Wait(10),
        Settled,
        Check("dragging the rim sets the detector to a disc, larger", |a, st| {
            let (Some((_, v)), Some(s)) = (detector(a), scan_of(a)) else { return false };
            let was = st.get("radius").and_then(|r| r.first().copied()).unwrap_or(f32::MAX);
            matches!(VirtualDetector::placed(&v, &s.held), Ok(Some(DetShape::Ring { r1, .. })) if r1 as f32 > was + 5.0) && VirtualDetector::choice(&v) == 5
        }),
                Check("and the picture is the engine's for that disc", is_engines),
        // One Undo step puts the ring back where the drag began.
        Events(key(egui::Key::Z, true)),
        Wait(12),
        Settled,
        Check("one Undo puts BF back where the drag began", |a, _| choice(a) == Some(1)),
        Events(key(egui::Key::Y, true)),
        Wait(12),
        Settled,
        Check("and Redo puts the drag back", |a, _| choice(a) == Some(5)),
        // Sum, then a rectangle drawn on the pattern.
        Do(|_, _, ev| {
            let p = pos("4d_det_Sum");
            ev.extend(click_events_stay(p));
        }),
        Wait(10),
        Settled,
        Check("Sum is the detector and the picture is the engine's", |a, st| choice(a) == Some(0) && is_engines(a, st)),
        Do(|a, _, ev| {
            let (p, q) = (on_pattern(a, 150.0, 200.0), on_pattern(a, 190.0, 240.0));
            ev.extend(drag_events(p, q, 10));
        }),
        Wait(10),
        Settled,
        Check("a rectangle dragged on the pattern is the detector", |a, _| choice(a) == Some(7)),
        Check("and the picture is the engine's for it", is_engines),
        // Edit detector: the box in hand is the one asked for.
        Do(|a, _, _| {
            if let Some((id, _)) = detector(a) {
                a.layers.set_edit(Some(id.0));
            }
        }),
        Wait(6),
        Check("Edit detector brings that box's detector to the pattern", |a, _| a.layers.bar_box().is_some() && detector(a).is_some()),
        // A Gaussian on top: the right-hand picture is blurred, the view stays, and the ring still drags.
        Do(|a, st, _| {
            st.insert("before", picture(a).unwrap_or_default());
            let f = a.layers.reg.get("gaussian").unwrap();
            a.add_layer(f);
        }),
        Wait(10),
        Settled,
        Check("with a Gaussian added the picture is blurred and the 4D view stays", |a, st| {
            let (now, before) = (picture(a).unwrap_or_default(), st.get("before").cloned().unwrap_or_default());
            a.fourd_on() && now.len() == before.len() && !now.is_empty() && spread(&now) < spread(&before)
        }),
        Do(|a, _, _| {
            if let Some((id, _)) = detector(a) {
                a.layers.select_quietly(id.0);
            }
        }),
        Wait(8),
        Do(|_, _, ev| {
            let p = pos("4d_det_BF");
            ev.extend(click_events_stay(p));
        }),
        Wait(10),
        Settled,
        Do(|a, st, ev| {
            st.insert("blurred", picture(a).unwrap_or_default());
            let (Some((_, v)), Some(s)) = (detector(a), scan_of(a)) else { return };
            let Ok(Some(DetShape::Ring { c, r1, .. })) = VirtualDetector::placed(&v, &s.held) else { return };
            let (from, to) = (on_pattern(a, c[0] + r1, c[1]), on_pattern(a, c[0] + r1 + 12.0, c[1]));
            ev.extend(drag_events(from, to, 20));
        }),
        Wait(10),
        Settled,
        Check("the ring still drags under a Gaussian, and the blurred picture follows", |a, st| {
            let (now, was) = (picture(a).unwrap_or_default(), st.get("blurred").cloned().unwrap_or_default());
            let sharp = expected(a).unwrap_or_default();
            choice(a) == Some(5) && now.len() == was.len() && now != was && spread(&now) < spread(&sharp)
        }),
    ]
}

// ---------------------------------------------------------------- the run

impl App {
    /// Once a frame, once everything is drawn.
    pub(crate) fn check_4d_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.dev.fourd_check.take() else { return };
        ctx.request_repaint();
        if self.check_4d_script(&mut b) {
            let failed = b.checks.iter().filter(|c| !c.1).count();
            let text = serde_json::to_string_pretty(&json!({
                "passed": b.checks.len() - failed,
                "failed": failed,
                "checks": b.checks.iter().map(|c| json!({"name": c.0, "ok": c.1})).collect::<Vec<_>>(),
            }))
            .unwrap();
            let _ = std::fs::write(&b.out, &text);
            println!("4d: {} passed, {failed} failed", b.checks.len() - failed);
            if failed > 0 {
                std::process::exit(1);
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        self.dev.fourd_check = Some(b);
    }

    fn check_4d_script(&mut self, b: &mut FourDCheck) -> bool {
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
                    let ready = self.fourd_ready();
                    if ready || since.elapsed().as_secs() > 15 {
                        b.waiting_since = None;
                        if !ready {
                            println!("FAIL  the window did not settle: 4D {} filters {} ({}) work {:?}", self.fourd_settled(), self.layers.settled(&self.pic.cmp), self.layers.why_unsettled(), self.layers.engine.work().iter().map(|w| w.what.clone()).collect::<Vec<_>>());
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
    pub(crate) fn check_4d_events(&mut self, raw: &mut egui::RawInput) {
        if let Some(b) = &mut self.dev.fourd_check {
            if let Some(e) = b.events.pop_front() {
                raw.events.extend(e);
            }
        }
    }

    /// Nothing is left to make for what is on screen.
    fn fourd_ready(&self) -> bool {
        self.fourd_settled() && self.layers.settled(&self.pic.cmp) && self.layers.engine.work().is_empty()
    }
}
