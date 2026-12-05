//! `--check-4d`: the 4D view played with pointer and key events, with a check after each step
//! against what the engine itself makes. Built only with the `dev` feature; nothing here runs
//! unless the option is given. It opens a 4D file, sets the live detector to BF, adds it as an image
//! and undoes that, adds 4D filters in front of the live detector and undoes that, picks a place and
//! a rectangle on the scan image, adds a virtual detector, presses BF, drags its ring, undoes the drag, draws a rectangle on the
//! pattern and adds a Gaussian.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::Instant;

use eframe::egui::{self, Modifiers, Pos2, Vec2};
use fsb_engine::fourd::boxes::{FourDReduce, Ssb, VirtualDetector};
use fsb_engine::fourd::reduce::{self, Method};
use fsb_engine::fourd::shapes::DetShape;
use fsb_engine::graph::{BoxId, DataKind, OutRef, Scan, What};
use fsb_engine::filters::{Value};
use fsb_engine::filters::Stop;
use serde_json::json;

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
fn detector(a: &App) -> Option<(BoxId, fsb_engine::filters::Params)> {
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

/// What the engine makes for these settings, from the patterns as the scan holds them. With no
/// detector the picture is of the scan by itself: the sum of each pattern.
fn expected(a: &App) -> Option<Vec<f32>> {
    let scan = scan_of(a)?;
    let (held, mask) = match &scan.full {
        Some(f) => (f.clone(), scan.left_out_full.clone()),
        None => (scan.held.clone(), scan.left_out.clone()),
    };
    let placed = match detector(a) {
        Some((_, params)) => VirtualDetector::placed(&params, &scan).ok()?,
        None => None,
    };
    match placed {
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
        Check("a 4D file opens as its scan, with nothing added to it", |a, _| a.fourd_on() && scan_of(a).is_some() && box_of(a, "virtual_detector").is_none() && tool(a).is_none()),
        Check("the picture is the sum of each pattern, as the engine makes it", is_engines),
        Check("and the menus are the 4D ones", |a, _| a.layers.data_in_hand() == Some(DataKind::FourD)),
        Check("the mean pattern is on the left", |a, _| a.fourd.pick.is_none() && a.fourd.has_pattern()),
        // The live detector: set on the scan by itself, with nothing added to the file's graph.
        Check("the scan by itself has a live detector, on Sum", |a, _| choice(a) == Some(0) && box_of(a, "virtual_detector").is_none()),
        Do(|_, _, ev| ev.extend(click_events_stay(pos("4d_det_BF")))),
        Wait(10),
        Settled,
        Check("BF pressed on the scan by itself is live: nothing is added, the picture is the engine's for it", |a, st| {
            choice(a) == Some(1) && box_of(a, "virtual_detector").is_none() && tool(a).is_none() && a.layers.data_in_hand() == Some(DataKind::FourD) && is_engines(a, st)
        }),
        Do(|_, _, ev| ev.extend(click_events_stay(pos("4d_add_image")))),
        Wait(10),
        Settled,
        Check("Add as image makes a row of the list on BF, selected, and its picture", |a, st| {
            let Some(id) = box_of(a, "virtual_detector") else { return false };
            a.layers.pick.selection() == [id.0] && tool(a) == Some(id) && choice(a) == Some(1) && is_engines(a, st)
        }),
        Events(key(egui::Key::Z, true)),
        Wait(12),
        Settled,
        Check("one Undo takes the row away: the scan by itself again, BF still live", |a, _| box_of(a, "virtual_detector").is_none() && tool(a).is_none() && choice(a) == Some(1)),
        Do(|_, _, ev| ev.extend(click_events_stay(pos("4d_det_Sum")))),
        Wait(10),
        Settled,
        Check("Sum pressed: the live detector is Sum again", |a, st| choice(a) == Some(0) && is_engines(a, st)),
        // 4D filters from the scan by itself: on the line, and the live detector reads what they make.
        Do(|_, _, ev| ev.extend(click_events_stay(pos("4d_det_BF")))),
        Wait(10),
        Settled,
        Do(|a, _, _| {
            a.add_box_named("prepare");
        }),
        Wait(20),
        Settled,
        Check("4D filters added on the scan by itself: the 4D view stays, BF still live on what they make", |a, st| {
            let Some(p) = box_of(a, "prepare") else { return false };
            a.fourd_on() && tool(a).is_none() && choice(a) == Some(1) && a.layers.scan_view().is_some_and(|v| v.data.node == p) && a.layers.data_in_hand() == Some(DataKind::FourD) && is_engines(a, st)
        }),
        Events(key(egui::Key::Z, true)),
        Wait(12),
        Settled,
        Do(|_, _, ev| ev.extend(click_events_stay(pos("4d_det_Sum")))),
        Wait(10),
        Settled,
        Check("one Undo takes 4D filters away, and Sum is live again", |a, _| box_of(a, "prepare").is_none() && tool(a).is_none() && choice(a) == Some(0)),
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
        // A virtual detector from the menu: a row of the list, selected.
        Do(|a, _, _| {
            a.add_box_named("virtual_detector");
        }),
        Wait(10),
        Settled,
        Check("a virtual detector added from the menu is a row of the list, selected, on Sum", |a, _| {
            let (Some(file), Some(id)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "virtual_detector")) else { return false };
            !a.layers.is_graph(file) && a.layers.row_order().first() == Some(&id.0) && a.layers.pick.selection() == [id.0] && choice(a) == Some(0) && tool(a) == Some(id)
        }),
        Check("and the picture is the engine's for it", is_engines),
        Check("with the detector selected the menus are the image filters'", |a, _| a.layers.data_in_hand().is_none()),
        // The scan's own row: the scan by itself again.
        Do(|a, _, _| a.layers.set_selection(vec![crate::graph::ORIGINAL])),
        Wait(10),
        Settled,
        Check("with the scan's row selected the scan is shown by itself, and the menus are the 4D ones", |a, st| a.fourd_on() && tool(a).is_none() && a.layers.data_in_hand() == Some(DataKind::FourD) && is_engines(a, st)),
        // The detector selected, and BF pressed: the ring is on the disc.
        Do(|a, _, _| {
            if let Some(id) = box_of(a, "virtual_detector") {
                a.layers.set_selection(vec![id.0]);
            }
        }),
        Wait(8),
        Do(|_, _, ev| {
            let p = pos("4d_det_BF");
            ev.extend(click_events_stay(p));
        }),
        Wait(10),
        Settled,
        Check("BF is the detector and the ring is on the disc", |a, _| matches!((detector(a), scan_of(a)), (Some((_, v)), Some(s)) if VirtualDetector::choice(&v) == 1 && matches!(VirtualDetector::placed(&v, &s), Ok(Some(DetShape::Ring { .. }))))),
        // Its rim dragged outward, with the Gaussian still on top.
        Do(|a, st, ev| {
            let (Some((_, v)), Some(s)) = (detector(a), scan_of(a)) else { return };
            let Ok(Some(DetShape::Ring { c, r1, .. })) = VirtualDetector::placed(&v, &s) else { return };
            st.insert("radius", vec![r1 as f32]);
            let (from, to) = (on_pattern(a, c[0] + r1, c[1]), on_pattern(a, c[0] + r1 + 12.0, c[1]));
            ev.extend(drag_events(from, to, 20));
        }),
        Wait(10),
        Settled,
        Check("dragging the rim sets the detector to a disc, larger", |a, st| {
            let (Some((_, v)), Some(s)) = (detector(a), scan_of(a)) else { return false };
            let was = st.get("radius").and_then(|r| r.first().copied()).unwrap_or(f32::MAX);
            matches!(VirtualDetector::placed(&v, &s), Ok(Some(DetShape::Ring { r1, .. })) if r1 as f32 > was + 5.0) && VirtualDetector::choice(&v) == 5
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
            let Ok(Some(DetShape::Ring { c, r1, .. })) = VirtualDetector::placed(&v, &s) else { return };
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
    .into_iter()
    .chain(box_steps())
    .collect()
}

// ---------------------------------------------------------------- the 4D boxes added from the menu

/// The first box in the file's graph with this id.
fn box_of(a: &App, id: &str) -> Option<BoxId> {
    let file = a.layers.file_on_screen()?.0;
    a.layers.recipe(file)?.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == id)).map(|n| n.id)
}

/// The box that reads the scan for the picture.
fn tool(a: &App) -> Option<BoxId> {
    a.layers.scan_view()?.tool
}

/// A setting of a box, as the graph has it.
fn setting(a: &App, id: BoxId, i: usize) -> Option<Value> {
    a.layers.box_params(a.layers.file_on_screen()?.0, id)?.get(i).cloned()
}

/// Changes one setting of a box, as the bar does.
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

/// What the engine finds for the whole scan, kept for the checks that follow: the maps, the
/// patterns, and what the scan rebuilt from the first two components makes of the sum.
fn keep_pca(a: &App, st: &mut Store, k: usize) {
    let Some(scan) = scan_of(a) else { return };
    // As the box makes it: from the patterns as held, with no more binning.
    let mask = scan.left_out.as_ref().map(|m| m.as_slice());
    let Ok(prep) = reduce::prepare(&scan.held, scan.held.bin, mask, &Stop::never()) else { return };
    let Ok(r) = reduce::run(&prep, Method::Pca, k, &Stop::never()) else { return };
    for (i, m) in r.maps.iter().enumerate() {
        st.insert(Box::leak(format!("map{i}").into_boxed_str()), m.clone());
    }
    for (i, m) in r.patterns.iter().enumerate() {
        st.insert(Box::leak(format!("pattern{i}").into_boxed_str()), m.clone());
    }
    let own = fsb_engine::fourd::Detector { pixels: (0..(scan.held.det[0] * scan.held.det[1]) as u32).map(|p| (p, 1.0)).collect() }.without(mask);
    if let Some(image) = scan.held.images_while(&[&own.pixels], &Stop::never()).ok().and_then(|mut i| i.pop()) {
        st.insert("masked_sum", image);
    }
    // The scan less the first two, through the scan's own pixels as a detector after it reads it.
    if let Some(image) = r.removed_from(&scan.held, &[0, 1]).and_then(|rm| rm.images_while(&[&own.pixels], &Stop::never()).ok()).and_then(|mut i| i.pop()) {
        st.insert("removed", image);
    }
    let rebuilt = r.rebuilt(2);
    let all = fsb_engine::fourd::Detector { pixels: (0..(rebuilt.det[0] * rebuilt.det[1]) as u32).map(|p| (p, 1.0)).collect() };
    if let Some(image) = rebuilt.images_while(&[&all.pixels], &Stop::never()).ok().and_then(|mut i| i.pop()) {
        st.insert("rebuilt", image);
    }
    st.insert("sum", scan.held.totals());
}

fn strip_item(a: &App, k: usize) -> Pos2 {
    let r = places::get("4d_strip_items").unwrap_or(egui::Rect::ZERO);
    let _ = a;
    let side = r.height() - 22.0;
    Pos2::new(r.left() + 8.0 + k as f32 * (side + 8.0) + side / 2.0, r.top() + 3.0 + side / 2.0)
}

fn box_steps() -> Vec<Act> {
    vec![
        Check("the Add menu lists the 4D boxes for a 4D file and no spectrum boxes", |a, _| {
            let m = a.menu_boxes();
            ["4D/PCA", "4D/NMF", "4D/SSB", "4D/Centre of mass", "4D/DPC", "4D/4D filters", "4D/Virtual detector", "4D/Pattern profile"].iter().all(|n| m.iter().any(|x| x == n)) && !m.iter().any(|x| x.starts_with("Spectrum/"))
        }),
        Do(|a, _, _| {
            a.add_box_named("fourd_pca");
        }),
        Wait(10),
        Settled,
        Check("PCA added from the menu is a second branch off the scan, drawn as a graph", |a, _| {
            let Some(file) = a.layers.file_on_screen().map(|f| f.0) else { return false };
            let (Some(pca), Some(view)) = (box_of(a, "fourd_pca"), a.layers.scan_view()) else { return false };
            a.layers.is_graph(file) && a.layers.graph_shown(file) && tool(a) == Some(pca) && !a.layers.detectors_of(file, &view.data).is_empty() && a.layers.bar_id() == Some(pca)
        }),
        Check("it has not been run, so there is no strip", |a, _| !a.fourd_comps_shown() && a.layers.comp_now().is_none()),
        // Three components, so that what the engine finds is quick to find again here.
        Do(|a, _, _| {
            if let Some(pca) = box_of(a, "fourd_pca") {
                change(a, pca, FourDReduce::COMPONENTS, Value::Num(3.0));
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
        Check("Run makes the three components: a map for each in the strip", |a, _| a.fourd_comps_shown() && a.layers.comp_now().is_some_and(|c| c.maps.len() == 3 && c.maps.iter().all(Option::is_some))),
        Check("the maps are what the engine finds", |a, st| {
            let Some(c) = a.layers.comp_now() else { return false };
            (0..3).all(|i| matches!((&c.maps[i], st.get(Box::leak(format!("map{i}").into_boxed_str()) as &str)), (Some(m), Some(w)) if near(&m.data, w)))
        }),
        Check("the first component's pattern is on the pattern pane, and its map is the picture", |a, st| {
            let Some(c) = a.layers.comp_now() else { return false };
            let pattern = matches!((&c.pattern, st.get("pattern0")), (Some(p), Some(w)) if near(&p.data, w));
            let picture = matches!((picture(a), st.get("map0")), (Some(p), Some(w)) if near(&p, w));
            pattern && picture && c.frame == 0 && a.fourd_component_shown() == Some(0)
        }),
        // A click on the third component in the strip.
        Do(|a, _, ev| {
            ev.extend(click_events_stay(strip_item(a, 2)));
        }),
        Wait(10),
        Settled,
        Wait(10),
        Settled,
        Check("a click on a component in the strip shows its map and its pattern", |a, st| {
            let Some(c) = a.layers.comp_now() else { return false };
            let pattern = matches!((&c.pattern, st.get("pattern2")), (Some(p), Some(w)) if near(&p.data, w));
            let picture = matches!((picture(a), st.get("map2")), (Some(p), Some(w)) if near(&p, w));
            pattern && picture && c.frame == 2 && a.fourd_component_shown() == Some(2)
        }),
        // The first two ticked by a drag across their ticks, then Rebuild: the line leaves by the
        // rebuilt scan with no new Run, and a detector put after it reads that.
        Check("nothing is ticked, so Rebuild cannot be pressed", |a, _| {
            let (Some(file), Some(pca)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "fourd_pca")) else { return false };
            a.layers.box_params(file, pca).is_some_and(|v| v[FourDReduce::TICKED].numbers().is_empty()) && places::get(&format!("box_rebuild:{}", pca.0)).is_some()
        }),
        Do(|_, _, ev| {
            ev.extend(drag_events(pos("4d_strip_tick:0"), pos("4d_strip_tick:1"), 6));
        }),
        Wait(10),
        Settled,
        Check("a drag across the first two ticks ticks both", |a, _| {
            let (Some(file), Some(pca)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "fourd_pca")) else { return false };
            a.layers.box_params(file, pca).is_some_and(|v| v[FourDReduce::TICKED].numbers() == [1, 2] && v[FourDReduce::REBUILD].choice() == 0)
        }),
        // A click on the third's tick ticks it, and a second click unticks it.
        Do(|_, _, ev| {
            ev.extend(click_events_stay(pos("4d_strip_tick:2")));
        }),
        Wait(8),
        Check("a click on a tick ticks it", |a, _| {
            let (Some(file), Some(pca)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "fourd_pca")) else { return false };
            a.layers.box_params(file, pca).is_some_and(|v| v[FourDReduce::TICKED].numbers() == [1, 2, 3])
        }),
        Do(|_, _, ev| {
            ev.extend(click_events_stay(pos("4d_strip_tick:2")));
        }),
        Wait(8),
        Do(|a, _, ev| {
            let id = a.layers.bar_id().map_or(0, |b| b.0);
            ev.extend(click_events_stay(pos(&format!("box_rebuild:{id}"))));
        }),
        Wait(20),
        Settled,
        Wait(40),
        Settled,
        Check("Rebuild turns the rebuild on, from components 1 and 2", |a, _| {
            let (Some(file), Some(pca)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "fourd_pca")) else { return false };
            a.layers.box_params(file, pca).is_some_and(|v| v[FourDReduce::TICKED].numbers() == [1, 2] && v[FourDReduce::REBUILD].choice() == 1 && v[FourDReduce::WAY].choice() == 0)
        }),
        // The rebuilt scan wired to a new detector, as a wire let go on empty canvas does.
        Do(|a, _, _| {
            if let Some(pca) = box_of(a, "fourd_pca") {
                a.add_box_wired("virtual_detector", OutRef { node: pca, output: FourDReduce::REBUILT.to_string() });
            }
        }),
        Wait(20),
        Settled,
        Wait(40),
        Settled,
        Check("a detector after the rebuilt scan shows the scan rebuilt from the first two components", |a, st| {
            let (Some(p), Some(want), Some(sum)) = (picture(a), st.get("rebuilt"), st.get("sum")) else { return false };
            near(&p, want) && !near(&p, sum)
        }),
        // Remove: the scan less the two, everything else kept.
        Do(|a, _, _| {
            if let Some(pca) = box_of(a, "fourd_pca") {
                change(a, pca, FourDReduce::WAY, Value::Choice(1));
            }
        }),
        Wait(20),
        Settled,
        Wait(40),
        Settled,
        Check("with Remove, the detector shows the scan less components 1 and 2", |a, st| {
            let (Some(p), Some(want), Some(rebuilt)) = (picture(a), st.get("removed"), st.get("rebuilt")) else { return false };
            near(&p, want) && !near(&p, rebuilt)
        }),
        Do(|a, _, _| {
            if let Some(pca) = box_of(a, "fourd_pca") {
                change(a, pca, FourDReduce::WAY, Value::Choice(0));
            }
        }),
        Wait(20),
        Settled,
        // Centre of mass, from the first detector: another branch off the scan.
        Do(|a, _, _| {
            if let Some(d) = box_of(a, "virtual_detector") {
                a.layers.select_quietly(d.0);
            }
        }),
        Wait(8),
        Do(|a, _, _| {
            a.add_box_named("centre_of_mass");
        }),
        Wait(20),
        Settled,
        Wait(30),
        Settled,
        Check("Centre of mass added from the menu has its settings under the picture and a picture the size of the scan", |a, _| {
            let (Some(file), Some(com), Some(dims)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "centre_of_mass"), a.fourd_scan_dims()) else { return false };
            let Some(l) = a.layers.result_pixels() else { return false };
            tool(a) == Some(com) && a.layers.bar_id() == Some(com) && !a.layers.bar_is_detector(file, com) && (l.meta.w, l.meta.h) == (dims[1], dims[0]) && l.data.iter().all(|v| v.is_finite()) && spread(&l.data) > 0.0
        }),
        // 4D filters, from the first detector: put between the scan and the detector.
        Do(|a, _, _| {
            if let Some(d) = box_of(a, "virtual_detector") {
                a.layers.select_quietly(d.0);
            }
        }),
        Wait(8),
        Do(|a, _, _| {
            a.add_box_named("prepare");
        }),
        Wait(20),
        Settled,
        Wait(30),
        Settled,
        Check("4D filters added from the menu go under the first detector, and the 4D view stays", |a, _| {
            let (Some(file), Some(prepare), Some(detector)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "prepare"), box_of(a, "virtual_detector")) else { return false };
            let Some(r) = a.layers.recipe(file) else { return false };
            let g = r.graph();
            let reads = g.main_in(detector).and_then(|i| g.wires_into(i).first().map(|w| w.from.node));
            a.fourd_on() && reads == Some(prepare) && picture(a).is_some_and(|p| p.iter().all(|v| v.is_finite()))
        }),
        // SSB, from the first detector too, with a convergence angle typed in.
        Do(|a, _, _| {
            if let Some(d) = box_of(a, "virtual_detector") {
                a.layers.select_quietly(d.0);
            }
        }),
        Wait(8),
        Do(|a, _, _| {
            a.add_box_named("ssb");
        }),
        Wait(20),
        Settled,
        Do(|a, _, _| {
            if let Some(s) = box_of(a, "ssb") {
                change(a, s, Ssb::CONVERGENCE, Value::Num(25.0));
            }
        }),
        Wait(20),
        Settled,
        Wait(40),
        Settled,
        Check("SSB added from the menu shows its phase, the size of the scan, and its settings under the picture", |a, _| {
            let (Some(file), Some(ssb), Some(dims)) = (a.layers.file_on_screen().map(|f| f.0), box_of(a, "ssb"), a.fourd_scan_dims()) else { return false };
            let Some(l) = a.layers.result_pixels() else { return false };
            tool(a) == Some(ssb) && a.layers.bar_id() == Some(ssb) && !a.layers.bar_is_detector(file, ssb) && (l.meta.w, l.meta.h) == (dims[1], dims[0]) && l.data.iter().all(|v| v.is_finite()) && spread(&l.data) > 0.0
        }),
        Do(|a, _, ev| {
            if let Some(s) = box_of(a, "ssb") {
                ev.extend(click_events_stay(pos(&format!("box_button:{}", s.0))));
            }
        }),
        Wait(20),
        Settled,
        Wait(60),
        Settled,
        Check("Guess is counted in the box's settings and what it found is written into them", |a, _| {
            let Some(s) = box_of(a, "ssb") else { return false };
            let count = matches!(setting(a, s, Ssb::GUESS), Some(Value::Weights(w)) if w.first() == Some(&1.0));
            let found = [Ssb::DEFOCUS, Ssb::A1, Ssb::A2, Ssb::CS].iter().any(|i| setting(a, s, *i).is_some_and(|v| v.num() != 0.0 && !v.num().is_nan()));
            count && found
        }),
        Events(key(egui::Key::Z, true)),
        Wait(12),
        Settled,
        Check("one Undo takes back what the guess wrote and nothing else", |a, _| {
            let Some(s) = box_of(a, "ssb") else { return false };
            let count = matches!(setting(a, s, Ssb::GUESS), Some(Value::Weights(w)) if w.first() == Some(&1.0));
            // Defocus and A1 back on Auto, A2 and Cs at 0.
            let back = [Ssb::DEFOCUS, Ssb::A1].iter().all(|i| setting(a, s, *i).is_some_and(|v| v.num().is_nan())) && [Ssb::A2, Ssb::CS].iter().all(|i| setting(a, s, *i).is_some_and(|v| v.num() == 0.0));
            count && back
        }),
        // A pattern's profiles: Mean pattern, then Pattern profile, shown as a plot.
        Do(|a, st, _| {
            if let Some(d) = box_of(a, "virtual_detector") {
                a.layers.select_quietly(d.0);
            }
            // What the maths gives for the finest copy's mean pattern, about its bright disc.
            if let Some(s) = scan_of(a) {
                let h = s.full.as_ref().unwrap_or(&s.held);
                // The mean pattern with the pixels left out filled, as the box makes it.
                let mean = fsb_engine::fourd::mask::mean_without(&h.mean, h.det, s.mask_of(h));
                if let Some((c, _)) = fsb_engine::fourd::bright_disc(&mean, h.det) {
                    let p = fsb_engine::fourd::profile::polar(&mean, h.det, 1.0, c, None);
                    st.insert("radial", p.radial_profile(None).iter().map(|v| v.map_or(f32::NAN, |v| v as f32)).collect());
                    st.insert("angular", p.angle_profile(None).iter().map(|v| v.map_or(f32::NAN, |v| v as f32)).collect());
                }
            }
        }),
        Wait(8),
        Do(|a, _, _| {
            a.add_box_named("mean_pattern");
        }),
        Wait(20),
        Settled,
        Do(|a, _, _| {
            a.add_box_named("pattern_profile");
        }),
        Wait(20),
        Settled,
        Wait(30),
        Settled,
        Check("Pattern profile after Mean pattern shows its radial profile as a plot, the maths' own", |a, st| {
            let (Some(c), Some(want)) = (a.layers.plot_now().cloned(), st.get("radial")) else { return false };
            let got: Vec<f32> = c.each.first().map_or_else(Vec::new, |e| e.1.iter().map(|v| *v as f32).collect());
            a.layers.viewer() == crate::picture::viewer::Viewer::Plot && !want.is_empty() && c.each[0].0 == "Radial" && got.len() == want.len() && got.iter().zip(want).all(|(x, y)| (x.is_nan() && y.is_nan()) || (x - y).abs() <= 1e-4 * y.abs().max(1.0))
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
