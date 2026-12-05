//! `--check-spectrum`: the spectrum view played with pointer and key events, with a check after
//! each step against what the engine itself makes. Built only with the `dev` feature; nothing here
//! runs unless the option is given. It opens a file with two spectrum images (dual EELS), picks
//! the core-loss one and drags an energy window on its spectrum, undoes and redoes the drag, picks
//! the low-loss one and drags its own window, then goes back: both are in use at once and each
//! keeps its window. Then PCA from the Add menu, its strip and ticks, and its zero level dragged
//! on the spectrum.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Modifiers, Pos2};
use fsb_engine::graph::{BoxId, What};
use fsb_engine::filters::Value;
use fsb_engine::spectrum::boxes::{EnergyWindow, SpectrumReduce};
use fsb_engine::spectrum::{self as sp, Control, EelsSignal, PcaRegion, run_pca};
use serde_json::json;

use super::window_of;
use crate::App;
use crate::dev::places;
use crate::graph::scripts::{click_events_stay, drag_events};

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

/// What the engine makes for the window as set: the sum over its channels, from the spectra. With
/// no window the picture is of the spectrum image by itself: each spectrum's total.
fn expected(a: &App) -> Option<Vec<f32>> {
    let sig = signal(a)?;
    let channels = window(a).map_or(0..sig.ne, |(x, y)| sig.energy.channels_between(x, y));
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
fn all_windows(a: &App) -> Vec<(BoxId, fsb_engine::filters::Params)> {
    let Some((file, _)) = a.layers.file_on_screen() else { return Vec::new() };
    let Some(r) = a.layers.recipe(file) else { return Vec::new() };
    let boxes = &r.graph().nodes();
    boxes.iter().filter(|n| matches!(&n.what, fsb_engine::graph::What::Box(d) if d.image_of() == Some(fsb_engine::graph::DataKind::SpectrumImage))).map(|n| (n.id, n.v.clone())).collect()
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
    let mut all = window_steps();
    all.extend(pca_steps());
    all.extend(level_steps());
    all.extend(plot_steps());
    all
}

fn window_steps() -> Vec<Act> {
    vec![
        Settled,
        Check("a file with two spectrum images opens on its image", |a, _| !a.spectrum_on()),
        // The core-loss one: the spectrum on the left, the image on the right.
        Do(|a, _, _| pick(a, "EELS core-loss")),
        Wait(10),
        Settled,
        Check("picking EELS core-loss opens the spectrum view, with nothing added to it", |a, _| a.spectrum_on() && a.spectrum_hand().is_none() && all_windows(a).is_empty() && signal(a).is_some()),
        Check("the picture is the sum of every spectrum", |a, st| {
            st.insert("core offset", vec![signal(a).map_or(f32::NAN, |s| s.energy.offset as f32)]);
            is_engines(a, st)
        }),
        Check("and the menus are the spectrum ones", |a, _| a.layers.data_in_hand() == Some(fsb_engine::graph::DataKind::SpectrumImage)),
        // An energy window from the menu: a row of the list, on every energy.
        Do(|a, _, _| {
            a.add_box_named("energy_window");
        }),
        Wait(10),
        Settled,
        Check("an energy window added from the menu is a row of the list, on every energy", |a, st| {
            let Some(file) = a.layers.file_on_screen().map(|f| f.0) else { return false };
            let row = a.spectrum_hand().is_some_and(|h| a.layers.row_order().first() == Some(&h.1.0));
            row && !a.layers.is_graph(file) && window(a).is_none() && is_engines(a, st)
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
        Check("picking EELS low-loss shows its own spectrum image, by itself", |a, st| {
            let was = st.get("core offset").and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
            signal(a).is_some_and(|s| (s.energy.offset as f32 - was).abs() > 1e-3) && a.spectrum_on() && a.spectrum_hand().is_none() && is_engines(a, st)
        }),
        Do(|a, _, _| {
            a.add_box_named("energy_window");
        }),
        Wait(10),
        Settled,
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
            let set = |v: &fsb_engine::filters::Params| v.iter().take(2).all(|x| !x.num().is_nan());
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
                a.layers.link.pane_changed(false, true);
            }
        }),
        Wait(10),
        Settled,
        Check("Sum puts the window back to every energy and the picture is the engine's", |a, st| window(a).is_none() && is_engines(a, st)),
    ]
}

// ---------------------------------------------------------------- PCA from the Add menu

/// The screen place a thing noted by the window was drawn at.
fn pos(name: &str) -> Pos2 {
    places::get(name).map_or(Pos2::ZERO, |r| r.center())
}

/// The first box of the file's graph with this id.
fn box_of(a: &App, id: &str) -> Option<BoxId> {
    let file = a.layers.file_on_screen()?.0;
    a.layers.recipe(file)?.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == id)).map(|n| n.id)
}

/// The box that reads the spectrum image for the picture.
fn tool(a: &App) -> Option<BoxId> {
    a.layers.spectrum_view()?.tool
}

/// A setting of a box, as the graph has it.
fn change(a: &mut App, id: BoxId, i: usize, v: Value) {
    let Some(file) = a.layers.file_on_screen().map(|f| f.0) else { return };
    if let Some(mut p) = a.layers.box_params(file, id) {
        p[i] = v;
        a.layers.set_box(file, id.0, p);
        a.layers.link.pane_changed(false, true);
    }
}

/// The screen place of the Run button of the box the bar is for.
fn run_button(a: &App) -> Pos2 {
    a.layers.bar_id().map_or(Pos2::ZERO, |id| pos(&format!("box_run:{}", id.0)))
}

/// The screen place of component `k` in the strip.
fn strip_item(k: usize) -> Pos2 {
    let r = places::get("spectrum_strip_items").unwrap_or(egui::Rect::ZERO);
    let side = r.height() - 22.0;
    Pos2::new(r.left() + 8.0 + k as f32 * (side + 8.0) + side / 2.0, r.top() + 3.0 + side / 2.0)
}

/// What the maths finds for the whole image: each component's map and spectrum, kept for the checks after.
fn keep_pca(a: &App, st: &mut Store, k: usize) {
    let Some(sig) = signal(a) else { return };
    let Ok(c) = run_pca(&sig, &PcaRegion::full(&sig), false, None, &Control::none()) else { return };
    for i in 0..k.min(c.maps.len()) {
        st.insert(Box::leak(format!("map{i}").into_boxed_str()), c.maps[i].clone());
        st.insert(Box::leak(format!("spectrum{i}").into_boxed_str()), c.spectra[i].clone());
    }
}

fn stored<'a>(st: &'a Store, what: &str, i: usize) -> Option<&'a Vec<f32>> {
    st.get(format!("{what}{i}").as_str())
}

/// The component's spectrum on the pane is `want`, and which one it is.
fn curve_is(a: &App, k: usize, want: Option<&Vec<f32>>) -> bool {
    let (Some((c, _)), Some(want)) = (a.spectrum_component_curve(), want) else { return false };
    let got: Vec<f32> = c.v.iter().map(|&x| x as f32).collect();
    near(&got, want) && a.spectrum_component_shown() == Some(k)
}

fn pca_steps() -> Vec<Act> {
    vec![
        Check("the Add menu lists the spectrum boxes for a spectrum image and no 4D boxes", |a, _| {
            let m = a.menu_boxes();
            ["Spectrum/PCA", "Spectrum/NMF", "Spectrum/Energy window", "Spectrum/Sum spectrum"].iter().all(|n| m.iter().any(|x| x == n)) && !m.iter().any(|x| x.starts_with("4D/") && x != "4D/Pattern profile")
        }),
        Do(|a, _, _| {
            a.add_box_named("spectrum_pca");
        }),
        Wait(10),
        Settled,
        Check("PCA added from the menu is a branch off the spectrum image, with its settings under the picture", |a, _| {
            let Some(pca) = box_of(a, "spectrum_pca") else { return false };
            a.spectrum_on() && tool(a) == Some(pca) && a.layers.bar_id() == Some(pca)
        }),
        Check("it has not been run, so there is no strip", |a, _| !a.spectrum_comps_shown() && a.layers.comp_now().is_none() && a.spectrum_component_curve().is_none()),
        // Three components, so that what the engine finds is quick to find again here.
        Do(|a, _, _| {
            if let Some(pca) = box_of(a, "spectrum_pca") {
                change(a, pca, SpectrumReduce::COMPONENTS, Value::Num(3.0));
            }
        }),
        Wait(10),
        Settled,
        Do(|a, st, ev| {
            keep_pca(a, st, 3);
            ev.extend(click_events_stay(run_button(a)));
        }),
        Wait(20),
        Settled,
        Wait(40),
        Settled,
        Wait(40),
        Settled,
        Check("Run makes the three components: a map for each in the strip", |a, _| a.spectrum_comps_shown() && a.layers.comp_now().is_some_and(|c| c.maps.len() == 3 && c.maps.iter().all(Option::is_some))),
        Check("the scree has a bar for each component found", |a, _| tool(a).and_then(|t| a.layers.engine.run_detail(t)).is_some_and(|d| d.0.scree.len() >= 3)),
        Check("the maps are what the maths finds", |a, st| {
            let Some(c) = a.layers.comp_now() else { return false };
            (0..3).all(|i| matches!((&c.maps[i], stored(st, "map", i)), (Some(m), Some(w)) if near(&m.data, w)))
        }),
        Check("the first component's map is the picture and its spectrum is on the spectrum pane", |a, st| {
            let picture = matches!((picture(a), stored(st, "map", 0)), (Some(p), Some(w)) if near(&p, w));
            picture && a.layers.comp_now().is_some_and(|c| c.frame == 0) && curve_is(a, 0, stored(st, "spectrum", 0))
        }),
        // A click on the third component in the strip.
        Do(|_, _, ev| ev.extend(click_events_stay(strip_item(2)))),
        Wait(10),
        Settled,
        Wait(10),
        Settled,
        Check("a click on a component in the strip shows its map and its spectrum", |a, st| {
            let picture = matches!((picture(a), stored(st, "map", 2)), (Some(p), Some(w)) if near(&p, w));
            picture && a.layers.comp_now().is_some_and(|c| c.frame == 2) && curve_is(a, 2, stored(st, "spectrum", 2))
        }),
        // The first two ticked by a drag across their ticks; one Undo step takes the drag back.
        Do(|_, _, ev| ev.extend(drag_events(pos("spectrum_strip_tick:0"), pos("spectrum_strip_tick:1"), 6))),
        Wait(10),
        Settled,
        Check("a drag across the first two ticks ticks both", |a, _| {
            let (Some(file), Some(pca)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "spectrum_pca")) else { return false };
            a.layers.box_params(file, pca).is_some_and(|v| v[SpectrumReduce::TICKED].numbers() == [1, 2] && v[SpectrumReduce::REBUILD].choice() == 0)
        }),
        // Rebuild on, then Undo: Rebuild goes off and the picture is the third map again.
        Do(|a, _, ev| {
            let id = a.layers.bar_id().map_or(0, |b| b.0);
            ev.extend(click_events_stay(pos(&format!("box_rebuild:{id}"))));
        }),
        Wait(20),
        Settled,
        Wait(40),
        Settled,
        Check("Rebuild turns the rebuild on, from components 1 and 2", |a, _| {
            let (Some(file), Some(pca)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "spectrum_pca")) else { return false };
            a.layers.box_params(file, pca).is_some_and(|v| v[SpectrumReduce::TICKED].numbers() == [1, 2] && v[SpectrumReduce::REBUILD].choice() == 1)
        }),
        Events(key(egui::Key::Z, true)),
        Wait(12),
        Settled,
        Wait(20),
        Settled,
        Check("Undo turns Rebuild off and shows the third component's map and spectrum again", |a, st| {
            let (Some(file), Some(pca)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "spectrum_pca")) else { return false };
            let off = a.layers.box_params(file, pca).is_some_and(|v| v[SpectrumReduce::TICKED].numbers() == [1, 2] && v[SpectrumReduce::REBUILD].choice() == 0);
            let picture = matches!((picture(a), stored(st, "map", 2)), (Some(p), Some(w)) if near(&p, w));
            off && picture && a.spectrum_comps_shown() && curve_is(a, 2, stored(st, "spectrum", 2))
        }),
        Events(key(egui::Key::Z, true)),
        Wait(12),
        Settled,
        Check("one Undo takes the ticks back", |a, _| {
            let (Some(file), Some(pca)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "spectrum_pca")) else { return false };
            a.layers.box_params(file, pca).is_some_and(|v| v[SpectrumReduce::TICKED].numbers().is_empty())
        }),
        // A rectangle dragged on the image, then In the rectangle ticked: the box takes the rectangle.
        Do(|a, _, ev| {
            let (Some(s), Some(r)) = (signal(a), places::get("4d_image")) else { return };
            let at = |fx: f32, fy: f32| a.pic.im.to_screen(r, egui::vec2(fx * s.nx as f32, fy * s.ny as f32));
            ev.extend(drag_events(at(0.2, 0.2), at(0.5, 0.6), 10));
        }),
        Wait(10),
        Settled,
        Do(|a, _, _| {
            if let Some(pca) = box_of(a, "spectrum_pca") {
                change(a, pca, SpectrumReduce::IN_RECTANGLE, Value::Choice(1));
            }
        }),
        Wait(10),
        Settled,
        Check("ticking In the rectangle writes the rectangle picked on the image into the box", |a, _| {
            let (Some(pick), Some(pca), Some(file)) = (a.spec.pick, box_of(a, "spectrum_pca"), a.layers.file_on_screen().map(|f| f.0)) else { return false };
            let Some(Value::Weights(w)) = a.layers.box_params(file, pca).map(|p| p[SpectrumReduce::RECTANGLE].clone()) else { return false };
            pick.w >= 2 && pick.h >= 2 && w == [pick.x as f64, pick.y as f64, (pick.x + pick.w) as f64 - 0.5, (pick.y + pick.h) as f64 - 0.5]
        }),
        // An energy window set on the Energy window box, then In the energy window ticked.
        Do(|a, _, _| {
            let (Some(w), Some(e0), Some(e1)) = (all_windows(a).first().map(|w| w.0), energy_at(a, 0.3), energy_at(a, 0.5)) else { return };
            change(a, w, EnergyWindow::FROM, Value::Num(e0));
            change(a, w, EnergyWindow::TO, Value::Num(e1));
        }),
        Wait(10),
        Settled,
        Do(|a, _, _| {
            if let Some(pca) = box_of(a, "spectrum_pca") {
                change(a, pca, SpectrumReduce::IN_WINDOW, Value::Choice(1));
            }
        }),
        Wait(10),
        Settled,
        Check("ticking In the energy window writes the Energy window's From and To into the box", |a, _| {
            let (Some(pca), Some(file), Some(w)) = (box_of(a, "spectrum_pca"), a.layers.file_on_screen().map(|f| f.0), all_windows(a).first().map(|w| w.1.clone())) else { return false };
            let Some(v) = a.layers.box_params(file, pca) else { return false };
            let (from, to) = (v[SpectrumReduce::FROM].num(), v[SpectrumReduce::TO].num());
            !from.is_nan() && from < to && from == w[EnergyWindow::FROM].num() && to == w[EnergyWindow::TO].num()
        }),
    ]
}

// ---------------------------------------------------------------- the zero level

/// The PCA box's Level, when Zero level is ticked.
fn level(a: &App) -> Option<f64> {
    let (pca, file) = (box_of(a, "spectrum_pca")?, a.layers.file_on_screen()?.0);
    let v = a.layers.box_params(file, pca)?;
    SpectrumReduce::level(&v).map(f64::from)
}

/// The screen height of the zero level's line, as last drawn.
fn level_y() -> f32 {
    places::get("spectrum_zero_level").map_or(f32::NAN, |r| r.center().y)
}

fn level_steps() -> Vec<Act> {
    vec![
        // The whole image, with a zero level.
        Do(|a, _, _| {
            if let Some(pca) = box_of(a, "spectrum_pca") {
                change(a, pca, SpectrumReduce::IN_RECTANGLE, Value::Choice(0));
                change(a, pca, SpectrumReduce::IN_WINDOW, Value::Choice(0));
                change(a, pca, SpectrumReduce::ZERO_LEVEL, Value::Choice(1));
            }
        }),
        Wait(10),
        Settled,
        Wait(10),
        Check("ticking Zero level draws the level across the spectrum, at 0", |a, st| {
            let y = level_y();
            st.insert("level y", vec![y]);
            level(a) == Some(0.0) && y.is_finite()
        }),
        Check("the share of values below it is the engine's", |a, _| {
            let Some(sig) = signal(a) else { return false };
            let Ok(all) = sp::picks::sorted_values(&sig, sp::picks::MOST_VALUES, || false) else { return false };
            let want = all.partition_point(|v| *v < 0.0) as f64 / all.len() as f64;
            a.spec.picks.share_below(0.0) == Some(want)
        }),
        // Dragged up: the box's Level follows; one Undo takes the drag back.
        Do(|_, _, ev| {
            let (r, y) = (places::get("4d_pattern").unwrap_or(egui::Rect::ZERO), level_y() - 2.0);
            let x = r.center().x;
            ev.extend(drag_events(Pos2::new(x, y), Pos2::new(x, y - 60.0), 12));
        }),
        Wait(10),
        Settled,
        Wait(5),
        Check("dragging the line up sets the box's Level, and the line is where it was let go", |a, st| {
            let was = st.get("level y").and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
            let now = level_y();
            st.insert("level", vec![level(a).unwrap_or(f64::NAN) as f32]);
            level(a).is_some_and(|l| l > 0.0) && (now - (was - 62.0)).abs() <= 3.0
        }),
        Events(key(egui::Key::Z, true)),
        Wait(12),
        Settled,
        Check("one Undo takes the level back to 0", |a, _| level(a) == Some(0.0)),
        Events(key(egui::Key::Y, true)),
        Wait(12),
        Settled,
        Check("and Redo puts the drag back", |a, st| {
            let want = st.get("level").and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
            level(a).is_some_and(|l| l as f32 == want)
        }),
        // Run: the components are the engine's for the data less the level.
        Do(|a, st, ev| {
            places::forget("spectrum_zero_level");
            let (Some(sig), Some(l)) = (signal(a), level(a)) else { return };
            if let Ok(c) = run_pca(&sig, &PcaRegion::full(&sig), false, Some(l as f32), &Control::none()) {
                for i in 0..3.min(c.maps.len()) {
                    st.insert(Box::leak(format!("level map{i}").into_boxed_str()), c.maps[i].clone());
                }
            }
            ev.extend(click_events_stay(run_button(a)));
        }),
        Wait(20),
        Settled,
        Wait(40),
        Settled,
        Wait(40),
        Settled,
        Check("Run with the zero level gives the engine's maps for the data less the level", |a, st| {
            let Some(c) = a.layers.comp_now() else { return false };
            c.maps.len() == 3 && (0..3).all(|i| matches!((&c.maps[i], stored(st, "level map", i)), (Some(m), Some(w)) if near(&m.data, w)))
        }),
        // The line is drawn only over the data's curve, not a component's.
        Check("with Zero level ticked the spectrum pane goes on showing the data, with the line", |a, _| a.spectrum_component_shown().is_some() && level_y().is_finite()),
    ]
}

// ---------------------------------------------------------------- the plot

/// What the maths finds for the whole image's spectrum.
fn whole_sum(a: &App) -> Option<Vec<f64>> {
    let sig = signal(a)?;
    sig.sum_spectrum(sp::Rect::full(sig.nx, sig.ny), 1usize << 30, &Control::none()).ok()
}

fn plot_steps() -> Vec<Act> {
    vec![
        Do(|a, st, _| {
            st.insert("sum", whole_sum(a).unwrap_or_default().iter().map(|v| *v as f32).collect());
            st.insert("sum energy", signal(a).map_or_else(Vec::new, |s| vec![s.energy.offset as f32, s.energy.dispersion as f32]));
            a.add_box_named("sum_spectrum");
        }),
        Wait(10),
        Settled,
        Wait(20),
        Settled,
        Check("a Sum spectrum box shows its curve in the picture area, as a plot", |a, _| a.layers.viewer() == crate::picture::viewer::Viewer::Plot && !a.spectrum_on() && a.layers.plot_now().is_some()),
        Check("the plot is the whole image's summed spectrum, on its energies", |a, st| {
            let (Some(c), Some(want), Some(axis)) = (a.layers.plot_now().cloned(), st.get("sum"), st.get("sum energy")) else { return false };
            let got: Vec<f32> = c.each.first().map_or_else(Vec::new, |e| e.1.iter().map(|v| *v as f32).collect());
            !want.is_empty() && c.each.len() == 1 && near(&got, want) && axis.len() == 2 && c.start as f32 == axis[0] && c.step as f32 == axis[1]
        }),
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
