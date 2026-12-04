//! `--bench-graph`: wiring on the Graph face played into the window with pointer and key events,
//! with a check after each move. Built only with the `dev` feature; nothing here runs unless the
//! option is given. It starts from a file's channel with a Gaussian, a Median and a Wiener filter
//! wired to it, and adds a Mix.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::Instant;

use eframe::egui::{self, Modifiers, Pos2, Rect, Vec2};
use fsb_engine::graph::{BoxId, FilterBox, Graph, InRef, Mix, Node, OutRef, What};
use serde_json::json;

use super::scripts::{click_events_stay, drag_events};
use crate::App;
use crate::dev::places;

/// What a plan keeps for the checks after it: positions before a move.
type Store = HashMap<&'static str, Vec<f32>>;

enum Act {
    /// Pointer and key events, one list for each frame.
    Events(Vec<Vec<egui::Event>>),
    /// Frames to wait.
    Wait(u32),
    Check(&'static str, fn(&App, &Store) -> bool),
    /// Moves worked out when their turn comes, from where things are by then.
    Plan(fn(&mut App, &mut Store) -> Vec<Act>),
}
use Act::*;

pub(crate) struct GraphBench {
    out: PathBuf,
    t: Instant,
    started: bool,
    acts: VecDeque<Act>,
    /// Events not yet put into a frame.
    pub(crate) events: VecDeque<Vec<egui::Event>>,
    wait: u32,
    store: Store,
    /// Everything is in view, for the plan that comes next.
    fitted: bool,
    checks: Vec<(&'static str, bool)>,
}

impl GraphBench {
    pub(crate) fn new(out: PathBuf) -> GraphBench {
        crate::dev::places::start();
        GraphBench { out, t: Instant::now(), started: false, acts: VecDeque::new(), events: VecDeque::new(), wait: 0, store: HashMap::new(), fitted: false, checks: Vec::new() }
    }
}

// ---------------------------------------------------------------- reading the window

fn graph(a: &App) -> Option<&Graph> {
    let file = a.layers.source.as_ref()?.id.0;
    a.layers.recipe(file).map(|r| r.graph())
}

/// The first filter whose name has this word in it.
fn find(a: &App, word: &str) -> Option<BoxId> {
    graph(a)?.nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.name().to_lowercase().contains(word))).map(|n| n.id)
}

/// The last box of the graph with this word in its name: the one just added.
fn find_last(a: &App, word: &str) -> Option<BoxId> {
    graph(a)?.nodes().iter().rev().find(|n| matches!(&n.what, What::Box(d) if d.name().to_lowercase().contains(word))).map(|n| n.id)
}

fn box_count(a: &App) -> usize {
    graph(a).map_or(0, |g| g.nodes().len())
}

/// Where every box is, and whether any has been placed by hand.
fn places_of(a: &App) -> Vec<f32> {
    let file = a.layers.source.as_ref().map_or(0, |s| s.id.0);
    let mut v: Vec<f32> = graph(a).map_or_else(Vec::new, |g| g.nodes().iter().flat_map(|n| n.pos).collect());
    v.push(a.layers.recipe(file).is_some_and(|r| r.arranged()) as u8 as f32);
    v
}

fn file_box(a: &App) -> Option<BoxId> {
    graph(a)?.nodes().iter().find(|n| matches!(n.what, What::File(_))).map(|n| n.id)
}

/// Where the wires into an input come from, in order.
fn feeds(a: &App, id: Option<BoxId>, input: &'static str) -> Vec<OutRef> {
    let (Some(g), Some(node)) = (graph(a), id) else { return Vec::new() };
    g.wires_into(InRef { node, input }).iter().map(|w| w.from.clone()).collect()
}

fn result_of(id: Option<BoxId>) -> Option<OutRef> {
    id.map(|node| OutRef::new(node, FilterBox::RESULT))
}

fn wire_count(a: &App) -> usize {
    graph(a).map_or(0, |g| g.wires().len())
}

fn from_channel(a: &App, id: Option<BoxId>) -> bool {
    let from = feeds(a, id, FilterBox::IMAGE);
    from.len() == 1 && Some(from[0].node) == file_box(a)
}

// ---------------------------------------------------------------- places on screen

fn pos(name: &str) -> Pos2 {
    places::get(name).map_or(Pos2::ZERO, |r| r.center())
}
fn out_at(id: Option<BoxId>, key: &str) -> Pos2 {
    pos(&format!("out:{}:{key}", id.map_or(0, |i| i.0)))
}
fn in_at(id: Option<BoxId>, input: &str, place: usize) -> Pos2 {
    pos(&format!("in:{}:{input}:{place}", id.map_or(0, |i| i.0)))
}
fn free_at(id: Option<BoxId>, input: &str) -> Pos2 {
    pos(&format!("free:{}:{input}", id.map_or(0, |i| i.0)))
}
fn wire_at(id: Option<BoxId>, input: &str, place: usize) -> Pos2 {
    pos(&format!("wire:{}:{input}:{place}", id.map_or(0, |i| i.0)))
}
fn box_rect(id: Option<BoxId>) -> Rect {
    places::get(&format!("box:{}", id.map_or(0, |i| i.0))).unwrap_or(Rect::ZERO)
}
/// A point on a box that is no port: on its picture, left of the middle.
fn on_picture(id: Option<BoxId>) -> Pos2 {
    let r = box_rect(id);
    Pos2::new(r.left() + r.width() * 0.25, r.bottom() - r.height() * 0.1)
}
/// A point on a box title, left of its buttons.
fn on_title(id: Option<BoxId>) -> Pos2 {
    let r = box_rect(id);
    Pos2::new(r.left() + r.width() * 0.3, r.top() + 10.0)
}
/// A place on the canvas where no box is.
fn empty_spot(a: &App) -> Pos2 {
    let area = places::get("canvas").unwrap_or(Rect::ZERO);
    let boxes: Vec<Rect> = graph(a).map_or_else(Vec::new, |g| g.nodes().iter().filter_map(|n| places::get(&format!("box:{}", n.id.0))).collect());
    let mut best = (0.0f32, area.right_bottom() - Vec2::splat(20.0));
    let mut y = area.top() + 20.0;
    while y < area.bottom() - 10.0 {
        let mut x = area.left() + 20.0;
        while x < area.right() - 10.0 {
            let p = Pos2::new(x, y);
            let room = boxes.iter().map(|r| r.expand(10.0).distance_to_pos(p)).fold(f32::INFINITY, f32::min);
            if room > best.0 {
                best = (room, p);
            }
            x += 30.0;
        }
        y += 30.0;
    }
    best.1
}

// ---------------------------------------------------------------- events

fn button(p: Pos2, which: egui::PointerButton, pressed: bool) -> egui::Event {
    egui::Event::PointerButton { pos: p, button: which, pressed, modifiers: Modifiers::NONE }
}

/// A drag from `a` to `b`; with `hold` the button is still down at the end.
fn pull(a: Pos2, b: Pos2, hold: bool) -> Vec<Vec<egui::Event>> {
    let mut v = drag_events(a, b, 10);
    if hold {
        v.truncate(v.len() - 2);
    }
    v
}

/// Lets go of a button held at `p`.
fn let_go(p: Pos2) -> Vec<Vec<egui::Event>> {
    vec![vec![button(p, egui::PointerButton::Primary, false)], vec![]]
}

fn right_click(p: Pos2) -> Vec<Vec<egui::Event>> {
    vec![vec![egui::Event::PointerMoved(p)], vec![egui::Event::PointerMoved(p)], vec![button(p, egui::PointerButton::Secondary, true)], vec![button(p, egui::PointerButton::Secondary, false)]]
}

/// A key pressed and let go, with Ctrl held if `ctrl`.
fn key(k: egui::Key, ctrl: bool) -> Vec<Vec<egui::Event>> {
    let modifiers = if ctrl { Modifiers::COMMAND | Modifiers::CTRL } else { Modifiers::NONE };
    let event = |pressed| egui::Event::Key { key: k, physical_key: None, pressed, repeat: false, modifiers };
    vec![vec![event(true)], vec![event(false)]]
}

/// Undo and then Redo, with a check of what each brings back. The state before is known to be
/// the first one checked.
fn undo_redo(back: &'static str, was: fn(&App, &Store) -> bool, again: &'static str, now: fn(&App, &Store) -> bool) -> Vec<Act> {
    vec![Wait(12), Events(key(egui::Key::Z, true)), Wait(12), Check(back, was), Events(key(egui::Key::Y, true)), Wait(12), Check(again, now)]
}

/// The view's scale and place, and whether any box has been moved by hand.
fn unmoved(a: &App) -> Vec<f32> {
    let file = a.layers.source.as_ref().map_or(0, |s| s.id.0);
    let mut v: Vec<f32> = a.layers.canvas.view_of(file).map_or_else(Vec::new, |v| v.to_vec());
    v.push(a.layers.recipe(file).is_some_and(|r| r.arranged()) as u8 as f32);
    v
}

// ---------------------------------------------------------------- the checks

fn steps() -> Vec<Act> {
    let mut v = vec![
        Wait(60),
        Plan(|a, s| {
            s.insert("view", unmoved(a));
            let p = empty_spot(a);
            vec![Events(pull(p, p + Vec2::new(-30.0, -10.0), false)), Wait(5)]
        }),
        Check("dragging empty canvas pans it", |a, s| s.get("view") != Some(&unmoved(a))),
        Check("a Gaussian, a Median and a Wiener filter start wired from the channel", |a, _| wire_count(a) == 3 && [find(a, "gauss"), find(a, "median"), find(a, "wiener")].into_iter().all(|id| from_channel(a, id))),
        // A Mix with nothing wired has one free dot.
        Plan(|a, _| {
            let Some(file) = a.layers.source.as_ref().map(|s| s.id.0) else { return vec![] };
            let node = Node::new(What::Box(std::sync::Arc::new(Mix)), vec![fsb_engine::filters::Value::Choice(1)]);
            if let Some(r) = a.layers.recipes.get_mut(&file) {
                r.edit(|g| g.add(node));
            }
            a.layers.canvas.fit(file);
            a.layers.dirty = true;
            vec![Wait(40)]
        }),
        Check("a Mix with no wire has one free dot", |a, _| find(a, "mix").is_some_and(|m| places::get(&format!("free:{}:{}", m.0, Mix::IN)).is_some())),
        // A wire from an output to the free dot.
        Plan(|a, s| {
            s.insert("before", unmoved(a));
            s.insert("laid", places_of(a));
            let mix = find(a, "mix");
            let mut v = vec![Events(pull(out_at(find(a, "gauss"), FilterBox::RESULT), free_at(mix, Mix::IN), true))];
            v.push(Wait(3));
            v.push(Check("a wire in hand over a Mix's free dot has no reason against it", |a, _| a.layers.canvas.reason().is_none() && a.layers.wire_in_hand()));
            v.push(Events(let_go(free_at(mix, Mix::IN))));
            v.push(Wait(15));
            v
        }),
        Check("a wire from an output to a Mix's free dot is made", |a, _| feeds(a, find(a, "mix"), Mix::IN) == result_of(find(a, "gauss")).into_iter().collect::<Vec<_>>()),
        Check("dragging from a port pans nothing", |a, s| s.get("before").is_some_and(|v| v[..3] == unmoved(a)[..3])),
        Check("a wire made leaves every box where it was and keeps them there", |a, s| {
            let now = places_of(a);
            s.get("laid").is_some_and(|before| before[..before.len() - 1] == now[..now.len() - 1]) && now.last() == Some(&1.0)
        }),
        Check("the free dot is below the wire now", |a, _| {
            let m = find(a, "mix");
            free_at(m, Mix::IN).y > in_at(m, Mix::IN, 0).y + 5.0
        }),
    ];
    v.extend(undo_redo("Undo takes the wire away", |a, _| feeds(a, find(a, "mix"), Mix::IN).is_empty(), "Redo brings it back", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 1));
    // A second wire, and a third dropped on the box's input area.
    v.extend([
        Plan(|a, _| vec![Events(pull(out_at(find(a, "median"), FilterBox::RESULT), free_at(find(a, "mix"), Mix::IN), true)), Events(let_go(free_at(find(a, "mix"), Mix::IN))), Wait(15)]),
        Check("a second wire goes into the Mix after the first", |a, _| feeds(a, find(a, "mix"), Mix::IN) == [find(a, "gauss"), find(a, "median")].into_iter().filter_map(|b| result_of(b)).collect::<Vec<_>>()),
        Plan(|a, _| {
            let target = on_picture(find(a, "mix"));
            vec![Events(pull(out_at(find(a, "wiener"), FilterBox::RESULT), target, true)), Events(let_go(target)), Wait(15)]
        }),
        Check("a wire let go on the Mix's input area, off its dots, goes to the free dot", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 3 && feeds(a, find(a, "mix"), Mix::IN)[2].node == find(a, "wiener").unwrap_or(BoxId(0))),
    ]);
    v.extend(undo_redo("Undo takes the third wire away", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 2, "Redo brings it back", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 3));
    // Reordering among the dots.
    v.push(Plan(|a, _| {
        let mix = find(a, "mix");
        vec![Events(pull(in_at(mix, Mix::IN, 1), in_at(mix, Mix::IN, 0), true)), Events(let_go(in_at(mix, Mix::IN, 0))), Wait(15)]
    }));
    v.push(Check("a Mix's wire dragged up among its dots goes up", |a, _| {
        let from: Vec<BoxId> = feeds(a, find(a, "mix"), Mix::IN).iter().map(|o| o.node).collect();
        from.len() == 3 && Some(from[0]) == find(a, "median") && Some(from[1]) == find(a, "gauss")
    }));
    v.extend(undo_redo("Undo puts the wires back in their order", |a, _| feeds(a, find(a, "mix"), Mix::IN)[0].node == find(a, "gauss").unwrap_or(BoxId(0)), "Redo reorders them again", |a, _| feeds(a, find(a, "mix"), Mix::IN)[0].node == find(a, "median").unwrap_or(BoxId(0))));
    // A wire replaces the one in the input.
    v.extend([
        Plan(|a, s| {
            s.insert("wires", vec![wire_count(a) as f32]);
            vec![Events(pull(out_at(find(a, "wiener"), FilterBox::RESULT), in_at(find(a, "median"), FilterBox::IMAGE, 0), true)), Events(let_go(in_at(find(a, "median"), FilterBox::IMAGE, 0))), Wait(15)]
        }),
        Check("a wire onto an input that has one replaces it", |a, s| feeds(a, find(a, "median"), FilterBox::IMAGE) == result_of(find(a, "wiener")).into_iter().collect::<Vec<_>>() && s.get("wires") == Some(&vec![wire_count(a) as f32])),
    ]);
    v.extend(undo_redo("Undo puts the old wire back", |a, _| from_channel(a, find(a, "median")), "Redo replaces it again", |a, _| feeds(a, find(a, "median"), FilterBox::IMAGE).first().map(|o| o.node) == find(a, "wiener")));
    // A loop is refused, with the reason on screen.
    v.extend([
        Plan(|a, _| vec![Events(pull(out_at(find(a, "median"), FilterBox::RESULT), in_at(find(a, "wiener"), FilterBox::IMAGE, 0), true)), Wait(4)]),
        Check("a wire over an input it would make a loop at has its reason on screen", |a, _| a.layers.canvas.reason() == Some("Would make a loop")),
        Plan(|a, _| vec![Events(let_go(in_at(find(a, "wiener"), FilterBox::IMAGE, 0))), Wait(12)]),
        Check("and let go there it is not made", |a, _| from_channel(a, find(a, "wiener"))),
        Check("and the reason goes", |a, _| a.layers.canvas.reason().is_none() && !a.layers.wire_in_hand()),
    ]);
    // Esc drops a wire in hand.
    v.extend([
        Plan(|a, _| vec![Events(pull(out_at(find(a, "gauss"), FilterBox::RESULT), in_at(find(a, "wiener"), FilterBox::IMAGE, 0), true)), Wait(4)]),
        Check("a wire is in hand", |a, _| a.layers.wire_in_hand()),
        Events(key(egui::Key::Escape, false)),
        Wait(4),
        Check("Esc drops it", |a, _| !a.layers.wire_in_hand()),
        Plan(|a, _| vec![Events(let_go(in_at(find(a, "wiener"), FilterBox::IMAGE, 0))), Wait(12)]),
        Check("and letting go afterwards makes no wire", |a, _| from_channel(a, find(a, "wiener"))),
    ]);
    // A wire let go on a box but not on a port does nothing.
    v.extend([
        Plan(|a, s| {
            s.insert("wires", vec![wire_count(a) as f32]);
            let target = on_picture(find(a, "wiener"));
            vec![Events(pull(out_at(find(a, "gauss"), FilterBox::RESULT), target, true)), Events(let_go(target)), Wait(12)]
        }),
        Check("a wire let go on a box but not on a port does nothing", |a, s| s.get("wires") == Some(&vec![wire_count(a) as f32]) && from_channel(a, find(a, "wiener"))),
    ]);
    // A wire picked up by its input end: dropped on empty canvas it is cut.
    v.extend([
        Plan(|a, _| {
            let end = empty_spot(a);
            vec![Events(pull(in_at(find(a, "median"), FilterBox::IMAGE, 0), end, true)), Events(let_go(end)), Wait(15)]
        }),
        Check("a wire picked up by its input and let go on empty canvas is removed", |a, _| feeds(a, find(a, "median"), FilterBox::IMAGE).is_empty()),
    ]);
    v.extend(undo_redo("Undo puts it back", |a, _| feeds(a, find(a, "median"), FilterBox::IMAGE).first().map(|o| o.node) == find(a, "wiener"), "Redo removes it again", |a, _| feeds(a, find(a, "median"), FilterBox::IMAGE).is_empty()));
    // Picked up and moved to another input.
    v.extend([
        Plan(|a, _| {
            let to = in_at(find(a, "median"), FilterBox::IMAGE, 0);
            vec![Events(pull(in_at(find(a, "gauss"), FilterBox::IMAGE, 0), to, true)), Events(let_go(to)), Wait(15)]
        }),
        Check("a wire picked up by its input and let go on another input moves there", |a, _| from_channel(a, find(a, "median")) && feeds(a, find(a, "gauss"), FilterBox::IMAGE).is_empty()),
    ]);
    v.extend(undo_redo("Undo moves it back", |a, _| from_channel(a, find(a, "gauss")) && feeds(a, find(a, "median"), FilterBox::IMAGE).is_empty(), "Redo moves it again", |a, _| from_channel(a, find(a, "median")) && feeds(a, find(a, "gauss"), FilterBox::IMAGE).is_empty()));
    // Back to where it was: Gaussian wired, Median not.
    v.push(Plan(|a, _| {
        let to = in_at(find(a, "gauss"), FilterBox::IMAGE, 0);
        vec![Events(pull(in_at(find(a, "median"), FilterBox::IMAGE, 0), to, true)), Events(let_go(to)), Wait(15)]
    }));
    // Deleted three ways: click and Delete, right-click on the wire, right-click on the input.
    v.extend([
        Plan(|a, _| {
            let p = wire_at(find(a, "mix"), Mix::IN, 2);
            let mut e = click_events_stay(p);
            e.extend(key(egui::Key::Delete, false));
            vec![Events(e), Wait(15)]
        }),
        Check("a wire clicked and Delete pressed is removed", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 2),
    ]);
    v.extend(undo_redo("Undo puts it back", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 3, "Redo removes it again", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 2));
    v.extend([
        Plan(|a, _| vec![Events(right_click(wire_at(find(a, "mix"), Mix::IN, 0))), Wait(15)]),
        Check("a wire right-clicked is removed", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 1),
    ]);
    v.extend(undo_redo("Undo puts it back", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 2, "Redo removes it again", |a, _| feeds(a, find(a, "mix"), Mix::IN).len() == 1));
    v.extend([
        Plan(|a, _| vec![Events(right_click(in_at(find(a, "wiener"), FilterBox::IMAGE, 0))), Wait(15)]),
        Check("an input right-clicked loses its wire", |a, _| feeds(a, find(a, "wiener"), FilterBox::IMAGE).is_empty()),
    ]);
    v.extend(undo_redo("Undo puts it back", |a, _| from_channel(a, find(a, "wiener")), "Redo removes it again", |a, _| feeds(a, find(a, "wiener"), FilterBox::IMAGE).is_empty()));
    // An output right-clicked loses every wire.
    v.extend([
        Plan(|a, s| {
            let channel = graph(a).and_then(|g| g.wires().iter().find(|w| Some(w.from.node) == file_box(a)).map(|w| w.from.output.clone())).unwrap_or_default();
            s.insert("channel", vec![wire_count(a) as f32]);
            vec![Events(right_click(out_at(file_box(a), &channel))), Wait(15)]
        }),
        Check("an output right-clicked loses all its wires", |a, _| graph(a).is_some_and(|g| g.wires().iter().all(|w| Some(w.from.node) != file_box(a)))),
    ]);
    v.extend(undo_redo("Undo puts them back", |a, s| s.get("channel") == Some(&vec![wire_count(a) as f32]) && from_channel(a, find(a, "gauss")), "Redo removes them again", |a, _| !from_channel(a, find(a, "gauss"))));
    // Delete with a box selected removes the box.
    v.extend([
        Plan(|a, _| {
            let p = box_rect(find(a, "wiener")).center();
            let mut e = click_events_stay(p);
            e.extend(key(egui::Key::Delete, false));
            vec![Events(e), Wait(20)]
        }),
        Check("a box selected and Delete pressed is removed", |a, _| find(a, "wiener").is_none()),
    ]);
    v.extend(undo_redo("Undo brings the box back", |a, _| find(a, "wiener").is_some(), "Redo removes it again", |a, _| find(a, "wiener").is_none()));
    // Adding boxes: a box with wires is not offered a wire; right-click, search, a wire let go on empty canvas, a box let go on a wire.
    v.extend([
        Plan(|a, s| {
            let (mix, wire) = (find(a, "mix"), wire_at(find(a, "mix"), Mix::IN, 1));
            s.insert("at", vec![wire.x, wire.y]);
            vec![Events(pull(on_title(mix), wire, true)), Wait(4)]
        }),
        Check("a box with wires dragged over a wire does not light it", |a, _| a.layers.canvas.drop_target().is_none()),
        Plan(|_, s| {
            let at = s.get("at").map_or(Pos2::ZERO, |v| Pos2::new(v[0], v[1]));
            vec![Events(let_go(at)), Wait(10)]
        }),
        Plan(|a, s| {
            let p = empty_spot(a);
            s.insert("spot", vec![p.x, p.y]);
            s.insert("count", vec![box_count(a) as f32, wire_count(a) as f32]);
            vec![Events(right_click(p)), Wait(8)]
        }),
        Check("right-clicking empty canvas opens the menu with a search line", |a, _| a.layers.canvas.menu_open() && places::get("add_search").is_some()),
        Events(vec![vec![egui::Event::Text("med".into())]]),
        Wait(6),
        Check("typing finds the box by name", |_, _| places::get("add_hit_median").is_some() && places::get("add_hit_gaussian").is_none()),
        Events(key(egui::Key::Enter, false)),
        Wait(12),
        Check("Enter adds the first box found, with no wire, where it was clicked, selected", |a, s| {
            let (count, spot) = (s.get("count").cloned().unwrap_or_default(), s.get("spot").map_or(Pos2::ZERO, |v| Pos2::new(v[0], v[1])));
            let new = find_last(a, "median");
            box_count(a) as f32 == count[0] + 1.0 && wire_count(a) as f32 == count[1] && new != find(a, "median") && (box_rect(new).min - spot).length() < 3.0 && a.layers.selection() == vec![new.map_or(0, |b| b.0)]
        }),
        Check("and the menu is closed", |a, _| !a.layers.canvas.menu_open()),
        Check("and the boxes stay where they are", |a, _| places_of(a).last() == Some(&1.0)),
    ]);
    v.extend(undo_redo("Undo takes the box away", |a, s| s.get("count").is_some_and(|c| c[0] == box_count(a) as f32), "Redo brings it back", |a, s| s.get("count").is_some_and(|c| c[0] + 1.0 == box_count(a) as f32)));
    // A wire from an output let go on empty canvas.
    v.extend([
        Plan(|a, s| {
            let p = empty_spot(a);
            s.insert("spot", vec![p.x, p.y]);
            s.insert("count", vec![box_count(a) as f32, wire_count(a) as f32]);
            vec![Events(pull(out_at(find(a, "gauss"), FilterBox::RESULT), p, true)), Events(let_go(p)), Wait(8)]
        }),
        Check("a wire let go on empty canvas opens the menu and is not in hand", |a, _| a.layers.canvas.menu_open() && !a.layers.wire_in_hand()),
        Events(vec![vec![egui::Event::Text("mix".into())]]),
        Wait(6),
        Events(key(egui::Key::Enter, false)),
        Wait(15),
        Check("the box chosen arrives wired from the output, by its first input", |a, s| {
            let count = s.get("count").cloned().unwrap_or_default();
            let new = find_last(a, "mix");
            box_count(a) as f32 == count[0] + 1.0 && wire_count(a) as f32 == count[1] + 1.0 && new != find(a, "mix") && feeds(a, new, Mix::IN) == result_of(find(a, "gauss")).into_iter().collect::<Vec<_>>()
        }),
        Check("with its first input where the wire was let go", |a, s| {
            let spot = s.get("spot").map_or(Pos2::ZERO, |v| Pos2::new(v[0], v[1]));
            (in_at(find_last(a, "mix"), Mix::IN, 0) - spot).length() < 4.0
        }),
    ]);
    v.extend(undo_redo("Undo takes the box and its wire away", |a, s| s.get("count").is_some_and(|c| c[0] == box_count(a) as f32 && c[1] == wire_count(a) as f32), "Redo brings them back", |a, s| s.get("count").is_some_and(|c| c[0] + 1.0 == box_count(a) as f32 && c[1] + 1.0 == wire_count(a) as f32)));
    // A box with no wires let go on a wire.
    v.extend([
        Plan(|a, s| {
            s.insert("count", vec![box_count(a) as f32, wire_count(a) as f32]);
            vec![Events(right_click(empty_spot(a))), Wait(8), Events(vec![vec![egui::Event::Text("sobel".into())]]), Wait(6), Events(key(egui::Key::Enter, false)), Wait(12)]
        }),
        Plan(|a, s| {
            let wire = wire_at(find_last(a, "mix"), Mix::IN, 0);
            s.insert("at", vec![wire.x, wire.y]);
            vec![Events(pull(on_title(find(a, "sobel")), wire, true)), Wait(4)]
        }),
        Check("a box with no wires dragged over a wire lights the wire", |a, _| a.layers.canvas.drop_target() == Some((InRef { node: find_last(a, "mix").unwrap_or(BoxId(0)), input: Mix::IN }, 0))),
        Plan(|_, s| {
            let at = s.get("at").map_or(Pos2::ZERO, |v| Pos2::new(v[0], v[1]));
            vec![Events(let_go(at)), Wait(15)]
        }),
        Check("let go there, the box goes into the wire", |a, s| {
            let (mix, sobel) = (find_last(a, "mix"), find(a, "sobel"));
            let count = s.get("count").cloned().unwrap_or_default();
            feeds(a, mix, Mix::IN) == result_of(sobel).into_iter().collect::<Vec<_>>() && feeds(a, sobel, FilterBox::IMAGE) == result_of(find(a, "gauss")).into_iter().collect::<Vec<_>>() && wire_count(a) as f32 == count[1] + 1.0
        }),
        Check("and it is the one selected", |a, _| a.layers.selection() == vec![find(a, "sobel").map_or(0, |b| b.0)]),
        Check("and the boxes stay where they are", |a, _| places_of(a).last() == Some(&1.0)),
    ]);
    v.extend(undo_redo("Undo takes it out of the wire", |a, _| feeds(a, find(a, "sobel"), FilterBox::IMAGE).is_empty(), "Redo puts it in again", |a, _| feeds(a, find(a, "sobel"), FilterBox::IMAGE).len() == 1));
    v.extend(opened_boxes());
    v.extend(compared_boxes());
    v.extend(grouped_boxes());
    v.extend(edited_box());
    v.extend(second_files());
    v.push(Wait(10));
    v
}

/// A click with Shift held, at `p`.
fn shift_click(p: Pos2) -> Vec<Vec<egui::Event>> {
    let b = |pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::SHIFT };
    vec![vec![egui::Event::PointerMoved(p)], vec![egui::Event::PointerMoved(p)], vec![egui::Event::ModifiersChanged(Modifiers::SHIFT), b(true)], vec![b(false)], vec![egui::Event::ModifiersChanged(Modifiers::NONE)]]
}

/// A drag from `a` to `b` with Shift held.
fn shift_drag(a: Pos2, b: Pos2) -> Vec<Vec<egui::Event>> {
    let mut v = vec![vec![egui::Event::PointerMoved(a)], vec![egui::Event::ModifiersChanged(Modifiers::SHIFT), egui::Event::PointerButton { pos: a, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::SHIFT }]];
    for k in 1..=10 {
        v.push(vec![egui::Event::PointerMoved(a + (b - a) * (k as f32 / 10.0))]);
    }
    v.push(vec![egui::Event::PointerButton { pos: b, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::SHIFT }]);
    v.push(vec![egui::Event::ModifiersChanged(Modifiers::NONE)]);
    v
}

/// The boxes selected together, by number, sorted.
fn together(a: &App) -> Vec<u64> {
    let mut v = a.layers.boxes_selected().iter().map(|b| b.0).collect::<Vec<_>>();
    v.sort_unstable();
    v
}

fn sorted(ids: &[Option<BoxId>]) -> Vec<u64> {
    let mut v: Vec<u64> = ids.iter().flatten().map(|b| b.0).collect();
    v.sort_unstable();
    v
}

fn place_of(a: &App, id: Option<BoxId>) -> [f32; 2] {
    graph(a).and_then(|g| g.node(id?)).map_or([0.0, 0.0], |n| n.pos)
}

/// Several boxes selected together: Shift+click, or Shift and a rectangle; they move together,
/// are deleted together and are copied, pasted and duplicated, each one step of Undo.
fn grouped_boxes() -> Vec<Act> {
    let mut v = vec![
        Plan(|a, _| {
            let file = a.layers.source.as_ref().map_or(0, |x| x.id.0);
            a.layers.canvas.fit(file);
            vec![Wait(20), Events(click_events_stay(box_rect(find(a, "gauss")).center())), Wait(15), Events(shift_click(box_rect(find(a, "median")).center())), Wait(20)]
        }),
        Check("Shift+click adds a box to the one selected", |a, _| together(a) == sorted(&[find(a, "gauss"), find(a, "median")])),
        Check("and the picture is of the box clicked last", |a, _| a.layers.selection() == vec![find(a, "median").map_or(0, |b| b.0)]),
        Check("and with several selected there is no settings bar", |a, _| !a.settings_bar_wanted()),
        Plan(|a, s| {
            let (g, m) = (place_of(a, find(a, "gauss")), place_of(a, find(a, "median")));
            s.insert("places", vec![g[0], g[1], m[0], m[1]]);
            s.insert("count", vec![box_count(a) as f32, wire_count(a) as f32]);
            let p = box_rect(find(a, "median")).center();
            vec![Events(pull(p, p + Vec2::new(0.0, 60.0), false)), Wait(20)]
        }),
        Check("dragging one of them moves both, by the same", |a, s| {
            let (g, m) = (place_of(a, find(a, "gauss")), place_of(a, find(a, "median")));
            let before = s.get("places").cloned().unwrap_or_default();
            before.len() == 4 && (g[1] - before[1]) > 5.0 && ((g[1] - before[1]) - (m[1] - before[3])).abs() < 0.01 && (g[0] - before[0]).abs() < 0.01 && (m[0] - before[2]).abs() < 0.01
        }),
        Check("and they are still selected together", |a, _| together(a).len() == 2),
    ];
    v.extend(undo_redo(
        "one Undo puts both back",
        |a, s| {
            let (g, m) = (place_of(a, find(a, "gauss")), place_of(a, find(a, "median")));
            s.get("places").is_some_and(|b| (g[1] - b[1]).abs() < 0.01 && (m[1] - b[3]).abs() < 0.01)
        },
        "Redo moves both again",
        |a, s| {
            let (g, m) = (place_of(a, find(a, "gauss")), place_of(a, find(a, "median")));
            s.get("places").is_some_and(|b| (g[1] - b[1]) > 5.0 && (m[1] - b[3]) > 5.0)
        },
    ));
    v.extend([
        Events(key(egui::Key::Escape, false)),
        Wait(10),
        Check("Esc goes back to the box clicked last", |a, _| a.layers.group().is_empty() && a.layers.selection() == vec![find(a, "median").map_or(0, |b| b.0)]),
        // A rectangle with Shift round two boxes.
        Plan(|a, _| {
            let (g, m) = (box_rect(find(a, "gauss")), box_rect(find(a, "median")));
            let all = g.union(m).expand(8.0);
            vec![Events(shift_drag(all.left_top(), all.right_bottom())), Wait(20)]
        }),
        Check("Shift and a rectangle on empty canvas selects the boxes it touches", |a, _| {
            let g = together(a);
            g.contains(&find(a, "gauss").map_or(0, |b| b.0)) && g.contains(&find(a, "median").map_or(0, |b| b.0)) && g.len() >= 2
        }),
        Check("and pans nothing", |a, s| s.get("places").is_some() && a.layers.canvas.view_of(a.layers.source.as_ref().map_or(0, |x| x.id.0)).is_some()),
        Plan(|a, s| {
            let others = together(a).iter().filter(|b| Some(**b) != file_box(a).map(|f| f.0)).count();
            s.insert("count", vec![box_count(a) as f32, wire_count(a) as f32, others as f32]);
            vec![Events(key(egui::Key::Delete, false)), Wait(25)]
        }),
        Check("Delete removes every box selected, but not the file's", |a, s| s.get("count").is_some_and(|c| box_count(a) as f32 == c[0] - c[2]) && file_box(a).is_some() && find(a, "gauss").is_none()),
    ]);
    v.extend([
        Wait(12),
        Events(key(egui::Key::Z, true)),
        Wait(15),
        Check("one Undo brings all of them back", |a, s| s.get("count").is_some_and(|c| c[0] == box_count(a) as f32 && c[1] == wire_count(a) as f32) && find(a, "gauss").is_some()),
        // Each of the two reads the file's channel.
        Plan(|a, _| {
            let file = a.layers.source.as_ref().map_or(0, |x| x.id.0);
            let channel = a.layers.channel_keys(file).first().cloned().unwrap_or_default();
            let from = file_box(a).map(|f| OutRef::new(f, &channel));
            for id in [find(a, "gauss"), find(a, "median")].into_iter().flatten() {
                if let (Some(from), Some(r)) = (from.clone(), a.layers.recipes.get_mut(&file)) {
                    r.edit(|g| drop(g.connect(from, fsb_engine::graph::DataKind::Image, InRef { node: id, input: FilterBox::IMAGE })));
                }
            }
            a.layers.dirty = true;
            vec![Wait(20)]
        }),
        Plan(|a, s| {
            s.insert("count", vec![box_count(a) as f32, wire_count(a) as f32]);
            vec![Events(click_events_stay(box_rect(find(a, "gauss")).center())), Wait(15), Events(key(egui::Key::D, true)), Wait(25)]
        }),
        Check("Ctrl+D makes a copy of the box, wired from what the first read", |a, s| {
            let c = s.get("count").cloned().unwrap_or_default();
            let copy = find_last(a, "gauss");
            box_count(a) as f32 == c[0] + 1.0 && wire_count(a) as f32 == c[1] + 1.0 && copy != find(a, "gauss") && feeds(a, copy, FilterBox::IMAGE) == feeds(a, find(a, "gauss"), FilterBox::IMAGE)
        }),
        Check("a little down and right of the first", |a, _| {
            let (p, q) = (place_of(a, find(a, "gauss")), place_of(a, find_last(a, "gauss")));
            (q[0] - p[0] - 40.0).abs() < 0.01 && (q[1] - p[1] - 40.0).abs() < 0.01
        }),
        Check("and it is the one selected", |a, _| a.layers.selection() == vec![find_last(a, "gauss").map_or(0, |b| b.0)]),
        Plan(|a, _| {
            let file = a.layers.source.as_ref().map_or(0, |x| x.id.0);
            a.layers.canvas.fit(file);
            vec![Wait(20), Events(ctrl_click(box_rect(find(a, "gauss")).left_top() + Vec2::new(12.0, 8.0))), Wait(25)]
        }),
        Check("Ctrl+click on the first compares the two", |a, _| a.layers.comparing_pair() && probe_of(a).is_some_and(|p| p.0.node == find_last(a, "gauss").unwrap_or(BoxId(0)) && p.1.node == find(a, "gauss").unwrap_or(BoxId(0)))),
    ]);
    v.extend(undo_redo("one Undo takes the copy away", |a, s| s.get("count").is_some_and(|c| c[0] == box_count(a) as f32 && c[1] == wire_count(a) as f32), "Redo brings it back", |a, s| s.get("count").is_some_and(|c| c[0] + 1.0 == box_count(a) as f32)));
    // Copy and paste two joined boxes.
    v.extend([
        Plan(|a, s| {
            let file = a.layers.source.as_ref().map_or(0, |x| x.id.0);
            a.layers.canvas.fit(file);
            s.insert("count", vec![box_count(a) as f32, wire_count(a) as f32]);
            vec![Wait(20), Events(click_events_stay(box_rect(find(a, "gauss")).center())), Wait(15), Events(shift_click(box_rect(find(a, "median")).center())), Wait(15), Events(key(egui::Key::C, true)), Wait(5), Events(key(egui::Key::V, true)), Wait(25)]
        }),
        Check("Ctrl+C and Ctrl+V paste both, each with the wire it had", |a, s| {
            let c = s.get("count").cloned().unwrap_or_default();
            box_count(a) as f32 == c[0] + 2.0 && wire_count(a) as f32 == c[1] + 2.0
        }),
        Check("and the pasted boxes are the ones selected", |a, _| together(a).len() == 2 && !together(a).contains(&find(a, "median").map_or(0, |b| b.0))),
    ]);
    v.extend(undo_redo("one Undo takes both away", |a, s| s.get("count").is_some_and(|c| c[0] == box_count(a) as f32), "Redo brings them back", |a, s| s.get("count").is_some_and(|c| c[0] + 2.0 == box_count(a) as f32)));
    v
}

/// A click with Ctrl held, at `p`.
fn ctrl_click(p: Pos2) -> Vec<Vec<egui::Event>> {
    let m = Modifiers::COMMAND | Modifiers::CTRL;
    let b = |pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: m };
    vec![vec![egui::Event::PointerMoved(p)], vec![egui::Event::PointerMoved(p)], vec![egui::Event::ModifiersChanged(m), b(true)], vec![b(false)], vec![egui::Event::ModifiersChanged(Modifiers::NONE)]]
}

/// The two outputs the picture compares now.
fn probe_of(a: &App) -> Option<(OutRef, OutRef)> {
    a.pic.cmp.probe.as_ref().map(|p| (p.before.clone(), p.after.clone()))
}

/// Two boxes compared: Ctrl+click a second box and the picture is split between the two results;
/// a third and a fourth join them, up to four side by side, and the second again goes back to one; a Compare box shows
/// what is wired into it; the Divider and Blink are views of any comparison.
fn compared_boxes() -> Vec<Act> {
    use crate::picture::compare::ViewMode;
    vec![
        Plan(|a, _| {
            let file = a.layers.source.as_ref().map_or(0, |x| x.id.0);
            a.layers.canvas.fit(file);
            vec![Wait(20), Events(click_events_stay(box_rect(find(a, "gauss")).center())), Wait(20)]
        }),
        Check("one box clicked compares its own input and output", |a, _| a.layers.selected_one() == find(a, "gauss").map(|b| b.0)),
        Plan(|a, _| vec![Events(ctrl_click(box_rect(find(a, "median")).center())), Wait(25)]),
        Check("Ctrl+click a second box compares the two results, the first on the left", |a, _| probe_of(a) == Some((OutRef::new(find(a, "gauss").unwrap_or(BoxId(0)), FilterBox::RESULT), OutRef::new(find(a, "median").unwrap_or(BoxId(0)), FilterBox::RESULT)))),
        Check("and the picture is split", |a, _| a.pic.cmp.mode == ViewMode::SplitImage && a.pic.drawn.iter().filter(|d| d.2).count() >= 2),
        Check("and the first box is still the selected one", |a, _| a.layers.selected_one() == find(a, "gauss").map(|b| b.0)),
        Check("the bar offers the two boxes, Difference, the splits, Divider and Blink", |a, _| a.layers.view_modes() == vec![ViewMode::Before, ViewMode::After, ViewMode::Residual, ViewMode::SplitImage, ViewMode::SplitFft, ViewMode::Divider, ViewMode::Blink] && a.layers.view_name(ViewMode::Residual) == "Difference" && a.layers.view_name(ViewMode::After).to_lowercase().contains("median") && places::get("view_Before").is_some() && places::get("view_Blink").is_some()),
        Plan(|a, _| vec![Events(ctrl_click(box_rect(find(a, "sobel")).center())), Wait(25)]),
        Check("a third is shown beside the two", |a, _| a.pic.cmp.probe.as_ref().is_some_and(|p| p.after.node == find(a, "median").unwrap_or(BoxId(0)) && p.more.len() == 1 && p.more[0].node == find(a, "sobel").unwrap_or(BoxId(0))) && a.pic.cmp.mode == ViewMode::SplitImage),
        Check("in three panes, each with the box's name", |a, _| a.pic.drawn.iter().filter(|d| d.2).count() == 3 && a.layers.side_name(crate::picture::compare::Which::Third).to_lowercase().contains("sobel")),
        Check("and the bar offers Split image, Split FFT and Blink", |a, _| a.layers.view_modes() == vec![ViewMode::SplitImage, ViewMode::SplitFft, ViewMode::Blink]),
        Plan(|a, _| {
            a.show_view(ViewMode::SplitFft);
            vec![Wait(30)]
        }),
        Check("Split FFT shows the three FFTs", |a, _| a.pic.drawn.iter().filter(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Fft(_))).count() == 3),
        Plan(|a, _| {
            a.show_view(ViewMode::Blink);
            a.pic.cmp.blink_at = 0;
            vec![Wait(10), Events(key(egui::Key::F, false)), Wait(10), Events(key(egui::Key::F, false)), Wait(15)]
        }),
        Check("Blink steps on to the third", |a, _| a.pic.cmp.blink_which() == 2 && a.parts().0 == vec![crate::picture::compare::Part::Image(crate::picture::compare::Which::Third)]),
        Plan(|a, _| {
            a.show_view(ViewMode::SplitImage);
            vec![Wait(5), Events(ctrl_click(box_rect(find(a, "sobel")).center())), Wait(25)]
        }),
        Check("Ctrl+click the third again takes it out", |a, _| a.pic.cmp.probe.as_ref().is_some_and(|p| p.more.is_empty()) && a.pic.drawn.iter().filter(|d| d.2).count() == 2),
        // Divider: both in one picture, with a line that is dragged.
        Plan(|a, _| {
            a.show_view(ViewMode::Divider);
            vec![Wait(25)]
        }),
        Check("the Divider is one picture with a line", |a, _| places::get("divider_line").is_some() && a.pic.drawn.iter().filter(|d| d.2).count() == 2),
        Plan(|a, s| {
            s.insert("divide", vec![a.pic.divide]);
            let p = pos("divider_line");
            vec![Events(pull(p, p + Vec2::new(60.0, 0.0), false)), Wait(15)]
        }),
        Check("dragging the line moves it", |a, s| s.get("divide").is_some_and(|d| a.pic.divide > d[0] + 0.02)),
        // Blink: one at a time, swapped by F and by a click on the picture.
        Plan(|a, _| {
            a.show_view(ViewMode::Blink);
            a.pic.cmp.blink_at = 0;
            vec![Wait(20)]
        }),
        Check("Blink shows the first alone", |a, _| !a.pic.cmp.blink_after() && a.pic.drawn.iter().filter(|d| d.2).count() == 1 && a.parts().0 == vec![crate::picture::compare::Part::Image(crate::picture::compare::Which::Before)]),
        Events(key(egui::Key::F, false)),
        Wait(20),
        Check("F swaps to the second", |a, _| a.pic.cmp.blink_after() && a.parts().0 == vec![crate::picture::compare::Part::Image(crate::picture::compare::Which::After)]),
        Plan(|a, _| {
            let r = places::get("main_picture").unwrap_or(Rect::ZERO);
            let _ = a;
            vec![Events(click_events_stay(r.center())), Wait(20)]
        }),
        Check("a click on the picture swaps back to the first", |a, _| !a.pic.cmp.blink_after()),
        Plan(|a, _| {
            a.show_view(ViewMode::SplitImage);
            vec![Wait(5), Events(ctrl_click(box_rect(find(a, "median")).center())), Wait(25)]
        }),
        Check("Ctrl+click the second again goes back to one", |a, _| a.layers.second.is_none() && !a.layers.comparing_pair()),
        // Add Compare makes the box and wires both; clicking it shows them as two compared.
        Plan(|a, _| {
            let k = (a.layers.source.as_ref().map_or(0, |x| x.id.0), a.layers.source.as_ref().map_or(0, |x| x.id.1));
            a.layers.set_selection(find(a, "gauss").map(|b| b.0).into_iter().collect());
            a.layers.pick_second(OutRef::new(find(a, "median").unwrap_or(BoxId(0)), FilterBox::RESULT));
            a.layers.add_compare(k);
            vec![Wait(40)]
        }),
        Check("Add Compare makes a Compare box wired from both", |a, _| {
            let c = find(a, "compare");
            feeds(a, c, "a") == result_of(find(a, "gauss")).into_iter().collect::<Vec<_>>() && feeds(a, c, "b") == result_of(find(a, "median")).into_iter().collect::<Vec<_>>()
        }),
        Check("and the picture shows the two, split", |a, _| a.pic.cmp.mode == ViewMode::SplitImage && probe_of(a).is_some_and(|p| p.0.node == find(a, "gauss").unwrap_or(BoxId(0)) && p.1.node == find(a, "median").unwrap_or(BoxId(0))) && a.layers.view_name(ViewMode::Residual) == "Difference"),
        Plan(|a, _| {
            a.layers.deselect();
            vec![Wait(10), Events(click_events_stay(box_rect(find(a, "sobel")).center())), Wait(20), Events(click_events_stay(box_rect(find(a, "compare")).center())), Wait(30)]
        }),
        Check("clicking the Compare box shows its two as two Ctrl+clicked boxes are", |a, _| a.layers.original_selected() && a.pic.cmp.mode == ViewMode::SplitImage && probe_of(a).is_some_and(|p| p.0.node == find(a, "gauss").unwrap_or(BoxId(0)) && p.1.node == find(a, "median").unwrap_or(BoxId(0)))),
        Check("and the bar is there for it", |_, _| places::get("view_Divider").is_some()),
    ]
}

/// The slider of the first setting of a box opened out.
fn box_slider(id: Option<BoxId>) -> Pos2 {
    pos(&format!("box_slider:{}:0", id.map_or(0, |i| i.0)))
}

fn size_of(a: &App, id: Option<BoxId>) -> Option<u8> {
    graph(a)?.node(id?).map(|n| n.size)
}

fn params_of(a: &App, id: Option<BoxId>) -> Vec<f64> {
    graph(a).and_then(|g| g.node(id?)).map_or_else(Vec::new, |n| n.v.iter().map(|v| v.num()).collect())
}

/// What a box's settings on the canvas do: the arrow opens it, a slider on it changes it and leaves
/// the selection, the picture and its place alone, and a row opened in the list is the box opened.
fn opened_boxes() -> Vec<Act> {
    let mut v = vec![
        // Look at the Median, then open the Gaussian out by its arrow: one step from the picture.
        Plan(|a, _| {
            let p = box_rect(find(a, "median")).center();
            vec![Events(click_events_stay(p)), Wait(15)]
        }),
        Plan(|a, s| {
            let g = find(a, "gauss");
            s.insert("selection", a.layers.selection().iter().map(|x| *x as f32).collect());
            s.insert("shown", a.layers.recipe(a.layers.source.as_ref().map_or(0, |x| x.id.0)).and_then(|r| r.shown().map(|o| o.node.0 as f32)).into_iter().collect());
            vec![Events(click_events_stay(pos(&format!("arrow:{}", g.map_or(0, |i| i.0))))), Wait(15)]
        }),
        Check("the arrow's next step opens the box out", |a, _| size_of(a, find(a, "gauss")) == Some(2)),
        Check("and opening it picks nothing else", |a, s| s.get("selection") == Some(&a.layers.selection().iter().map(|x| *x as f32).collect::<Vec<_>>())),
        Plan(|a, s| {
            let g = find(a, "gauss");
            s.insert("params", params_of(a, g).iter().map(|x| *x as f32).collect());
            s.insert("place", places_of(a));
            s.insert("selection", a.layers.selection().iter().map(|x| *x as f32).collect());
            s.insert("shown", a.layers.recipe(a.layers.source.as_ref().map_or(0, |x| x.id.0)).and_then(|r| r.shown().map(|o| o.node.0 as f32)).into_iter().collect());
            let p = box_slider(g);
            vec![Events(pull(p, p + Vec2::new(25.0, 0.0), false)), Wait(20)]
        }),
        Check("a slider on an opened box has a place on screen", |a, _| box_slider(find(a, "gauss")) != Pos2::ZERO),
        Check("dragging it changes the box's setting", |a, s| s.get("params").is_some_and(|p| p.iter().map(|x| *x as f64).collect::<Vec<_>>() != params_of(a, find(a, "gauss")))),
        Check("and not the selection", |a, s| s.get("selection") == Some(&a.layers.selection().iter().map(|x| *x as f32).collect::<Vec<_>>())),
        Check("nor what the picture shows", |a, s| s.get("shown") == Some(&a.layers.recipe(a.layers.source.as_ref().map_or(0, |x| x.id.0)).and_then(|r| r.shown().map(|o| o.node.0 as f32)).into_iter().collect::<Vec<_>>())),
        Check("nor the box's place", |a, s| s.get("place").is_some_and(|p| p[..p.len() - 1] == places_of(a)[..p.len() - 1])),
        Check("the box is still open", |a, _| size_of(a, find(a, "gauss")) == Some(2)),
    ];
    // A row opened in the list is its box opened out.
    v.push(Plan(|a, _| {
        let file = a.layers.source.as_ref().map_or(0, |s| s.id.0);
        if let Some(id) = find(a, "median") {
            a.layers.set_open(file, id.0, false);
            a.layers.set_open(file, id.0, true);
        }
        a.layers.graph_face = false;
        vec![Wait(6)]
    }));
    v.push(Check("a row opened in the list is its box opened out", |a, _| size_of(a, find(a, "median")) == Some(2)));
    v.push(Plan(|a, _| {
        a.layers.graph_face = true;
        vec![Wait(10)]
    }));
    v.push(Check("and switching to the graph shows it open", |a, _| size_of(a, find(a, "median")) == Some(2) && box_rect(find(a, "median")).height() > box_rect(find(a, "sobel")).height() + 20.0));
    // Going round the arrow's steps.
    v.push(Plan(|a, _| vec![Events(click_events_stay(pos(&format!("arrow:{}", find(a, "median").map_or(0, |i| i.0))))), Wait(10)]));
    v.push(Check("the arrow after the third step closes the box to its title", |a, _| size_of(a, find(a, "median")) == Some(0)));
    // A Mix opened out: a line for each wire, a weight dragged, Invert ticked, the selection left alone.
    v.push(Plan(|a, s| {
        let file = a.layers.source.as_ref().map_or(0, |x| x.id.0);
        a.layers.canvas.fit(file);
        s.insert("selection", a.layers.selection().iter().map(|x| *x as f32).collect());
        vec![Wait(20)]
    }));
    v.push(Plan(|a, _| {
        // A second wire, so that there is a line for each of two.
        let file = a.layers.source.as_ref().map_or(0, |x| x.id.0);
        if let (Some(mix), Some(from)) = (find(a, "mix"), result_of(find(a, "median"))) {
            if let Some(r) = a.layers.recipes.get_mut(&file) {
                r.edit(|g| drop(g.connect(from, fsb_engine::graph::DataKind::Image, InRef { node: mix, input: Mix::IN })));
            }
        }
        a.layers.dirty = true;
        vec![Wait(15)]
    }));
    v.push(Plan(|a, _| {
        let id = find(a, "mix").map_or(0, |i| i.0);
        let _ = a;
        vec![Events(click_events_stay(pos(&format!("arrow:{id}")))), Wait(20)]
    }));
    v.push(Check("a Mix's arrow opens it out", |a, _| size_of(a, find(a, "mix")) == Some(2)));
    v.push(Check("a Mix opened out has a weight and an Invert tick for each wire", |a, _| {
        let id = find(a, "mix").map_or(0, |i| i.0);
        let wires = feeds(a, find(a, "mix"), Mix::IN).len();
        wires >= 2 && (0..wires).all(|w| places::get(&format!("wire_setting:{id}:{w}:0")).is_some() && places::get(&format!("wire_setting:{id}:{w}:1")).is_some())
    }));
    v.push(Plan(|a, s| {
        s.insert("selection", a.layers.selection().iter().map(|x| *x as f32).collect());
        s.insert("shown", a.layers.recipe(a.layers.source.as_ref().map_or(0, |x| x.id.0)).and_then(|r| r.shown().map(|o| o.node.0 as f32)).into_iter().collect());
        s.insert("place", places_of(a));
        s.insert("weight", vec![wire_setting(a, 0, 0) as f32]);
        let p = pos(&format!("wire_setting:{}:0:0", find(a, "mix").map_or(0, |i| i.0)));
        vec![Events(pull(p, p + Vec2::new(25.0, 0.0), false)), Wait(20)]
    }));
    v.push(Wait(60));
    v.push(Check("a Mix opened out has a histogram with handles for a wire whose small picture is held", |a, _| {
        let id = find(a, "mix").map_or(0, |i| i.0);
        (0..2).any(|w| places::get(&format!("wire_setting:{id}:{w}:2")).is_some())
    }));
    v.push(Check("dragging a weight changes that wire's weight", |a, s| s.get("weight").is_some_and(|w| (w[0] as f64 - wire_setting(a, 0, 0)).abs() > 1e-6)));
    v.push(Check("and not the other wire's", |a, _| wire_setting(a, 1, 0) == 1.0));
    v.push(Check("and not the selection", |a, s| s.get("selection") == Some(&a.layers.selection().iter().map(|x| *x as f32).collect::<Vec<_>>())));
    v.push(Check("nor what the picture shows", |a, s| s.get("shown") == Some(&a.layers.recipe(a.layers.source.as_ref().map_or(0, |x| x.id.0)).and_then(|r| r.shown().map(|o| o.node.0 as f32)).into_iter().collect::<Vec<_>>())));
    v.push(Check("nor the boxes' places", |a, s| s.get("place").is_some_and(|p| p[..p.len() - 1] == places_of(a)[..p.len() - 1])));
    v.push(Plan(|a, _| {
        let p = pos(&format!("wire_setting:{}:1:1", find(a, "mix").map_or(0, |i| i.0)));
        let _ = a;
        vec![Events(click_events_stay(p)), Wait(15)]
    }));
    v.push(Check("ticking Invert sets it for that wire", |a, _| wire_setting(a, 1, 1) == 1.0 && wire_setting(a, 0, 1) == 0.0));
    v.push(Check("and the selection is still as it was", |a, s| s.get("selection") == Some(&a.layers.selection().iter().map(|x| *x as f32).collect::<Vec<_>>())));
    v
}

/// What the Mix's `place`-th wire has set: Weight, Invert (0 or 1).
/// One setting of one wire into the Mix; NaN when the wire is not there.
fn wire_setting(a: &App, place: usize, k: usize) -> f64 {
    wire_settings(a, place).get(k).copied().unwrap_or(f64::NAN)
}
fn wire_settings(a: &App, place: usize) -> Vec<f64> {
    let Some(g) = graph(a) else { return Vec::new() };
    let Some(mix) = find(a, "mix") else { return Vec::new() };
    g.wires_into(InRef { node: mix, input: Mix::IN }).get(place).map_or_else(Vec::new, |w| w.v.iter().take(2).map(|v| if let fsb_engine::filters::Value::Choice(c) = v { *c as f64 } else { v.num() }).collect())
}

// ---------------------------------------------------------------- the run

impl App {
    /// Once a frame, once everything is drawn.
    pub(crate) fn bench_graph_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.dev.graph.take() else { return };
        ctx.request_repaint();
        if self.graph_script(&mut b) {
            let failed = b.checks.iter().filter(|c| !c.1).count();
            let text = serde_json::to_string_pretty(&json!({
                "passed": b.checks.len() - failed,
                "failed": failed,
                "checks": b.checks.iter().map(|c| json!({"name": c.0, "ok": c.1})).collect::<Vec<_>>(),
            }))
            .unwrap();
            let _ = std::fs::write(&b.out, &text);
            println!("graph: {} passed, {failed} failed", b.checks.len() - failed);
            if failed > 0 {
                std::process::exit(1);
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        self.dev.graph = Some(b);
    }

    fn graph_script(&mut self, b: &mut GraphBench) -> bool {
        if b.t.elapsed().as_secs() > 300 {
            println!("FAIL  the run did not finish");
            b.checks.push(("the run finished", false));
            return true;
        }
        if !b.started {
            let Some(src) = self.layers.source.clone().filter(|_| self.pending.is_none() && b.t.elapsed().as_secs_f64() > 0.5) else { return false };
            b.started = true;
            self.layers.graph_face = true;
            self.layers.graph_demo("branches", (src.id.0, src.id.1));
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
                    let ok = f(self, &b.store);
                    println!("{}  {name}", if ok { "ok  " } else { "FAIL" });
                    b.checks.push((name, ok));
                }
                Some(Plan(f)) => {
                    // The boxes may have been laid out again: all of them in view, drawn, before a plan reads where they are.
                    if !b.fitted {
                        b.fitted = true;
                        if let Some(file) = self.layers.source.as_ref().map(|s| s.id.0) {
                            self.layers.canvas.fit(file);
                        }
                        b.acts.push_front(Plan(f));
                        b.wait = 6;
                        return false;
                    }
                    b.fitted = false;
                    for act in f(self, &mut b.store).into_iter().rev() {
                        b.acts.push_front(act);
                    }
                }
                Some(Events(v)) => {
                    b.events.extend(v);
                    return false;
                }
                Some(Wait(n)) => {
                    b.wait = n;
                    return false;
                }
            }
        }
    }
}

impl App {
    /// The pointer and key events of the scripted run, one list for each frame.
    pub(crate) fn graph_script_events(&mut self, raw: &mut egui::RawInput) {
        if let Some(b) = &mut self.dev.graph {
            if let Some(e) = b.events.pop_front() {
                raw.events.extend(e);
            }
        }
    }
}

/// How many second file boxes the graph has.
fn second_count(a: &App) -> usize {
    graph(a).map_or(0, |g| g.nodes().iter().filter(|n| matches!(n.what, What::File(fsb_engine::graph::FileSpec::Fixed(_)))).count())
}

/// The tile of a file in the browser, other than the one on screen, that is drawn.
fn other_tile(a: &App) -> Option<Pos2> {
    let on = a.sel_entry().map(|e| e.key);
    a.browser.files.iter().filter(|e| Some(e.key) != on).find_map(|e| places::get(&format!("tile:{}", e.key))).map(|r| r.center())
}

/// A file's tile dragged from the browser onto the canvas is a second file box there; let go
/// anywhere else it is nothing.
fn second_files() -> Vec<Act> {
    vec![
        Plan(|a, s| {
            s.insert("seconds", vec![second_count(a) as f32]);
            let Some(tile) = other_tile(a) else { return vec![] };
            // Let go over the picture, which is not the canvas: nothing happens.
            let off = places::get("canvas").map_or(tile, |c| Pos2::new(c.left() - 40.0, c.center().y));
            vec![Events(drag_events(tile, off, 12)), Wait(40)]
        }),
        Check("a tile of the browser let go off the canvas adds nothing", |a, s| other_tile(a).is_some() && s.get("seconds") == Some(&vec![second_count(a) as f32])),
        Plan(|a, _| {
            let Some(tile) = other_tile(a) else { return vec![] };
            vec![Events(drag_events(tile, empty_spot(a), 12)), Wait(60)]
        }),
        Check("a tile of the browser let go on the canvas adds a second file box", |a, s| s.get("seconds").is_some_and(|n| n[0] + 1.0 == second_count(a) as f32)),
        Check("and the browser has not moved to that file", |a, _| a.sel_entry().is_some_and(|e| graph(a).is_some_and(|g| !g.nodes().iter().any(|n| matches!(&n.what, What::File(fsb_engine::graph::FileSpec::Fixed(f)) if f.key == e.key))))),
    ]
}

/// A filter's tool beside the picture of another box: a Crop reading the channel, a Median selected;
/// Edit on the Crop brings its input and rectangle beside the Median's picture, and the selection
/// stays.
fn edited_box() -> Vec<Act> {
    vec![
        Plan(|a, _| {
            let file = a.layers.source.as_ref().map_or(0, |x| x.id.0);
            let channel = a.layers.channel_keys(file).first().cloned().unwrap_or_default();
            let def = fsb_engine::graph::Boxes::builtin().get("crop").expect("a Crop box");
            let node = Node::new(What::Box(def.clone()), def.params(&[]).into_iter().map(|d| d.default).collect());
            let id = node.id;
            if let (Some(f), Some(r)) = (file_box(a), a.layers.recipes.get_mut(&file)) {
                r.edit(|g| {
                    g.add(node);
                    drop(g.connect(OutRef::new(f, &channel), fsb_engine::graph::DataKind::Image, InRef { node: id, input: FilterBox::IMAGE }));
                });
            }
            a.layers.canvas.fit(file);
            a.layers.dirty = true;
            vec![Wait(30)]
        }),
        Plan(|a, _| {
            let file = a.layers.source.as_ref().map_or(0, |x| x.id.0);
            if let Some(c) = find(a, "crop") {
                a.layers.set_open(file, c.0, true);
            }
            vec![Events(click_events_stay(box_rect(find(a, "sobel")).center())), Wait(30)]
        }),
        Check("the Crop opened out has an Edit rectangle button", |a, _| places::get(&format!("edit{}", find(a, "crop").map_or(0, |b| b.0))).is_some()),
        Plan(|a, s| {
            s.insert("selection", a.layers.selection().iter().map(|x| *x as f32).collect());
            vec![Events(click_events_stay(pos(&format!("edit{}", find(a, "crop").map_or(0, |b| b.0))))), Wait(30)]
        }),
        Check("pressing it brings the Crop's tool in hand and leaves the selection", |a, s| a.layers.in_hand() == find(a, "crop").map(|b| b.0) && s.get("selection") == Some(&a.layers.selection().iter().map(|x| *x as f32).collect::<Vec<_>>())),
        Check("the Crop's input is beside the picture of the selected box", |a, _| probe_of(a).is_some_and(|p| Some(p.0.node) == file_box(a) && p.1.node == find(a, "sobel").unwrap_or(BoxId(0)))),
        Plan(|a, _| vec![Events(click_events_stay(box_rect(find(a, "sobel")).center())), Wait(20)]),
        Check("the next click on a box ends it", |a, _| a.layers.in_hand() == a.layers.selected_one()),
    ]
}
