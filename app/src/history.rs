//! Undo and Redo. Undo undoes the last change made to the file, on any of its channels: each
//! file has one history, and each step is the whole recipe (every filter and box with its
//! settings, Bragg's spots and lattices and Strain's spots too), every measurement of the file and
//! the pixel size of the channel that was on screen. A change is recorded once it is finished: not
//! while a slider or anything else is being dragged.
//!
//! Moving boxes and Tidy are steps (one for a drag; moves made one after another are one). Opening
//! a box is none, and neither is what the window does by itself.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Duration;

use fsb_engine::graph::{BoxId, FileSpec, Graph, Recipe, What};
use eframe::egui;

use crate::App;
use crate::tools::measure_ui::{Item, Lists, Where};

/// The most steps kept for one file.
const MOST: usize = 200;

/// How long the status line says what was undone.
pub(crate) const NOTE_FOR: Duration = Duration::from_secs(4);

/// Where each box of a file sits on the canvas, by the box's number.
type Places = Vec<(u64, [f32; 2])>;

/// Whether a box that is in both has moved. A box in only one is no move: a line the other
/// channel made or lost has boxes of its own.
fn moved(old: &Places, new: &Places) -> bool {
    new.iter().any(|(id, p)| old.iter().find(|(o, _)| o == id).is_some_and(|(_, q)| q != p))
}

/// What a finished frame made of the state it was compared with.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Change {
    /// Nothing, or only what the window did by itself.
    Nothing,
    /// Boxes moved by hand.
    Move,
    /// The boxes laid out again after one was moved by hand.
    Tidy,
    /// Anything else.
    Other,
}

/// `same`: the fingerprint is the one of the state before; `moved`: a box is somewhere else;
/// `arranged`: a box has been placed by hand, so the places are the user's and not the window's.
fn classify(same: bool, moved: bool, arranged: bool, tidied: bool) -> Change {
    match (same, moved) {
        (false, _) => Change::Other,
        (true, false) => Change::Nothing,
        (true, true) if !arranged => Change::Nothing,
        (true, true) if tidied => Change::Tidy,
        (true, true) => Change::Move,
    }
}

/// A graph's state, and a fingerprint of it: the whole recipe, every measurement of the file and
/// the pixel size of the channel that was on screen.
#[derive(Clone)]
pub(crate) struct GraphSnap {
    recipe: Recipe,
    channel: usize,
    measures: Lists<Vec<Item>>,
    scale: Option<(f64, bool)>,
    places: Places,
    tidy: bool,
    print: u64,
}

impl GraphSnap {
    fn new(recipe: Recipe, channel: usize, measures: Lists<Vec<Item>>, scale: Option<(f64, bool)>) -> GraphSnap {
        let places = recipe_places(&recipe);
        let mut s = GraphSnap { recipe, channel, measures, scale, places, tidy: false, print: 0 };
        s.reprint();
        s
    }

    fn reprint(&mut self) {
        let refs: Lists<&[Item]> = self.measures.iter().map(|(w, o, v)| (*w, *o, v.as_slice())).collect();
        self.print = graph_print(work_of(&self.recipe), &refs, self.scale);
    }
}

/// What a recipe does, for comparing states: a recipe with no box in it (a file's channels with
/// nothing on them, however their ends were set up) is one state.
fn work_of(r: &Recipe) -> u64 {
    if r.graph().nodes().iter().any(|n| matches!(n.what, What::Box(_))) { r.fingerprint_of_work() } else { 0 }
}

/// What a file with no recipe yet is: nothing on its channels.
fn blank_recipe() -> Recipe {
    Recipe::new(Graph::of_file(FileSpec::Follow).0)
}

fn recipe_places(r: &Recipe) -> Places {
    r.graph().nodes().iter().map(|n| (n.id.0, n.pos)).collect()
}

/// One file's history.
pub(crate) struct GraphLine {
    undo: Vec<GraphSnap>,
    redo: Vec<GraphSnap>,
    now: GraphSnap,
    /// The step before was a move: the next move joins it.
    moved: bool,
}

impl GraphLine {
    fn new(now: GraphSnap) -> GraphLine {
        GraphLine { undo: Vec::new(), redo: Vec::new(), now, moved: false }
    }

    /// A change to the graph is finished: the state before it is a step back, unless both are
    /// moves of boxes.
    fn record(&mut self, snap: GraphSnap, change: Change) {
        let before = std::mem::replace(&mut self.now, snap);
        if !(change == Change::Move && self.moved) {
            self.undo.push(before);
            if self.undo.len() > MOST {
                self.undo.remove(0);
            }
            self.redo.clear();
        }
        self.moved = change == Change::Move;
    }

    /// The state a step goes to, with the state it left.
    fn step(&mut self, redo: bool) -> Option<(GraphSnap, GraphSnap)> {
        self.moved = false;
        let (from, to) = if redo { (&mut self.redo, &mut self.undo) } else { (&mut self.undo, &mut self.redo) };
        let snap = from.pop()?;
        let left = std::mem::replace(&mut self.now, snap.clone());
        to.push(left.clone());
        Some((snap, left))
    }

    fn can_step(&self, redo: bool) -> bool {
        if redo { !self.redo.is_empty() } else { !self.undo.is_empty() }
    }
}

#[derive(Default)]
pub(crate) struct History {
    /// One history for each file, by file key.
    graphs: HashMap<u64, GraphLine>,
}

/// Changes the window makes by itself are no steps of their own: the state a step goes back to
/// takes them in. They were steps, so Undo brought back a left-out list numbered for an earlier
/// Patch-PCA fit, and the window then made its change again, which cleared Redo.
impl History {
    /// The window changed the file's recipe (a refit's renumbered left-out list, a lattice's
    /// spacing handed from Bragg to Patch-PCA, the filters of the last image carried to this one):
    /// the state now takes it in.
    pub(crate) fn window_changed(&mut self, file: u64, recipe: &Recipe) {
        let Some(line) = self.graphs.get_mut(&file) else { return };
        line.now.recipe = recipe.clone();
        line.now.reprint();
    }

    /// The file's state has been taken, so a change made to it now is a step: its history has a
    /// state it is compared with.
    pub(crate) fn has_state(&self, file: u64) -> bool {
        self.graphs.contains_key(&file)
    }

    /// The window gave the file the graph it carried from the last one: the program's own, so it
    /// has no steps to undo.
    pub(crate) fn window_graph(&mut self, file: u64) {
        self.graphs.remove(&file);
    }

    /// A pixel size reached the image from a rule set on another one (or left with it): every
    /// state of its history that had the size before has this one, so Undo here doesn't take the
    /// rule away from every image alike.
    fn window_scale_graph(&mut self, file: u64, scale: Option<(f64, bool)>) {
        let Some(line) = self.graphs.get_mut(&file) else { return };
        let old = line.now.scale;
        if old == scale {
            return;
        }
        for s in line.undo.iter_mut().chain(line.redo.iter_mut()).chain(std::iter::once(&mut line.now)) {
            if s.scale == old {
                s.scale = scale;
                s.reprint();
            }
        }
    }

    /// The step Undo (or Redo) takes on a file, with the state it left.
    fn graph_step(&mut self, file: u64, redo: bool) -> Option<(GraphSnap, GraphSnap)> {
        self.graphs.get_mut(&file)?.step(redo)
    }
}

/// Nothing is recorded mid-drag, or while an angle or polygon is being placed: the step is the
/// whole of it. The point following the pointer changed the state every frame, and a few seconds
/// of placing made 180 steps, pushing earlier ones out.
fn waits(dragging: bool, pointer_down: bool, placing: bool) -> bool {
    dragging || pointer_down || placing
}

/// A graph's fingerprint: its work ([`Recipe::fingerprint_of_work`]), the measurements and the
/// pixel size. Where the boxes sit is not in it.
fn graph_print(work: u64, measures: &[(Where, u8, &[Item])], scale: Option<(f64, bool)>) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    work.hash(&mut h);
    for (w, on, items) in measures {
        (w, on).hash(&mut h);
        for it in items.iter() {
            crate::tools::measure_ui::item_print(it, &mut h);
        }
    }
    scale.map(|(nm, rule)| (nm.to_bits(), rule)).hash(&mut h);
    h.finish()
}

/// What a step changed, in the words of the status line, from the state before it and the state
/// after.
fn said_graph(before: &GraphSnap, after: &GraphSnap) -> String {
    if after.tidy {
        return "Tidy".into();
    }
    let (a, b) = (before.recipe.graph(), after.recipe.graph());
    let name = |n: &fsb_engine::graph::Node| match &n.what {
        What::Box(def) => def.name().to_string(),
        What::File(_) => "File".to_string(),
    };
    if let Some(n) = b.nodes().iter().find(|n| matches!(n.what, What::Box(_)) && a.node(n.id).is_none()) {
        return format!("added {}", name(n));
    }
    if let Some(n) = a.nodes().iter().find(|n| matches!(n.what, What::Box(_)) && b.node(n.id).is_none()) {
        return format!("deleted {}", name(n));
    }
    for old in a.nodes() {
        let Some(new) = b.node(old.id) else { continue };
        if old.v != new.v {
            let label = match &new.what {
                What::Box(def) => {
                    let at = old.v.iter().zip(&new.v).position(|(x, y)| x != y);
                    at.and_then(|i| def.params(&[]).get(i).map(|d| d.label))
                }
                What::File(_) => None,
            };
            return label.map_or_else(|| name(new), |l| format!("{}, {l}", name(new)));
        }
        if old.on != new.on {
            return format!("{} {}", name(new), if new.on { "on" } else { "off" });
        }
    }
    let wires = |g: &fsb_engine::graph::Graph| {
        let mut w: Vec<String> = g.wires().iter().map(|w| format!("{:?}{:?}{:?}", w.from, w.to, w.v)).collect();
        w.sort_unstable();
        w
    };
    if wires(a) != wires(b) {
        return "wire".into();
    }
    said_rest(before.print != after.print, moved(&before.places, &after.places), before.scale != after.scale)
}

fn said_rest(print: bool, moved: bool, scale: bool) -> String {
    match (scale, moved, print) {
        (true, ..) => "pixel size",
        (_, true, false) => "moved",
        (_, _, true) => "measurement",
        _ => "change",
    }
    .into()
}

impl App {
    /// The image whose history the keys act on: the one selected, once it is on screen.
    fn history_image(&self) -> Option<(u64, usize)> {
        let e = self.sel_entry()?;
        self.shown.as_ref().filter(|s| s.key == e.key && s.channel == self.channel).map(|s| (s.key, s.channel))
    }

    /// Once a frame: a finished change to the image on screen becomes a step back.
    pub(crate) fn history_step(&mut self, ctx: &egui::Context) {
        // The first row a scan or spectrum image was given is the program's own change.
        for file in self.layers.take_first_rows() {
            self.history.window_graph(file);
        }
        let Some(image) = self.history_image() else { return };
        if waits(self.layers.is_dragging(), ctx.input(|i| i.pointer.any_down()), self.measure_placing()) {
            return;
        }
        let by_hand = self.hand_scales.set_on.take() == Some(image.0);
        let tidied = self.layers.take_tidied();
        // Boxes the window moved to make room for one opened out were not moved by hand.
        let shifted = self.layers.take_shifted();
        self.graph_history_step(image, by_hand, tidied, shifted);
    }

    /// Once a frame: a finished change to the recipe, the measurements, the pixel size or where the boxes sit becomes a step back. Looking at another
    /// box, or opening one, is none.
    fn graph_history_step(&mut self, image: (u64, usize), by_hand: bool, tidied: bool, shifted: bool) {
        let file = image.0;
        let scale = self.loader.get(file, image.1).and_then(|r| r.ok()).and_then(|own| self.hand_scales.source(&own));
        if !by_hand {
            self.history.window_scale_graph(file, scale);
        }
        let work = self.layers.recipe(file).map_or(0, work_of);
        let print = graph_print(work, &self.measure_refs_file(file), scale);
        let places = self.layers.places(file);
        let known = self.history.graphs.get(&file).map(|l| (l.now.print, l.now.channel, work_of(&l.now.recipe), moved(&l.now.places, &places)));
        let change = match known {
            Some((p, _, _, mv)) => classify(p == print, mv, self.layers.arranged(file) && !shifted, tidied),
            None => Change::Other,
        };
        if change == Change::Nothing {
            if let Some(l) = self.history.graphs.get_mut(&file).filter(|l| l.now.places != places) {
                l.now.places = places;
            }
            return;
        }
        let recipe = self.layers.recipe(file).cloned().unwrap_or_else(blank_recipe);
        let mut snap = GraphSnap::new(recipe, image.1, self.measure_snapshot_file(file), scale);
        snap.tidy = change == Change::Tidy;
        match known {
            // Another channel on screen has its own pixel size: no change to the graph.
            Some((_, channel, was, mv)) if channel != image.1 && was == work && !mv => {
                if let Some(line) = self.history.graphs.get_mut(&file) {
                    line.now = snap;
                }
            }
            Some(_) => {
                if let Some(line) = self.history.graphs.get_mut(&file) {
                    line.record(snap, change);
                }
            }
            // The first state the file is seen in: nothing before it to go back to.
            None => {
                self.history.graphs.insert(file, GraphLine::new(snap));
            }
        }
    }

    pub(crate) fn can_undo(&self, redo: bool) -> bool {
        let Some(image) = self.history_image() else { return false };
        self.history.graphs.get(&image.0).is_some_and(|l| l.can_step(redo))
    }

    /// Undo (or Redo) one step on the file on screen: the last change made to it, on any channel.
    /// The channel and the file stay. A change on a channel that is not the one on screen says
    /// which.
    pub(crate) fn undo(&mut self, redo: bool) {
        let Some(image) = self.history_image() else { return };
        let word = if redo { "Redo" } else { "Undo" };
        if let Some((snap, from)) = self.history.graph_step(image.0, redo) {
            let mut said = if redo { said_graph(&from, &snap) } else { said_graph(&snap, &from) };
            let changed_on = if redo { snap.channel } else { from.channel };
            if changed_on != image.1 {
                if let Some(name) = self.shown.as_ref().and_then(|s| s.meta.channels.get(changed_on)) {
                    said = format!("{said} ({name})");
                }
            }
            self.restore_graph(image, snap);
            self.undone = Some((format!("{word}: {said}"), std::time::Instant::now()));
        }
    }

    /// Puts back a graph's state. Pixel sizes go back only on the channel they were set on. How
    /// much of each box is drawn stays as it is.
    fn restore_graph(&mut self, image: (u64, usize), snap: GraphSnap) {
        let sizes: Vec<(BoxId, u8)> = self.layers.recipe(image.0).map_or_else(Vec::new, |r| r.graph().nodes().iter().map(|n| (n.id, n.size)).collect());
        let mut recipe = snap.recipe;
        recipe.arrange(|g| sizes.iter().for_each(|(id, size)| g.set_size(*id, *size)));
        self.layers.set_recipe(image.0, recipe);
        self.measure_restore_file(image.0, snap.measures);
        if snap.channel == image.1 {
            if let Some(Ok(own)) = self.loader.get(image.0, image.1) {
                if self.hand_scales.source(&own) != snap.scale {
                    self.hand_scales.put(&own, snap.scale);
                    self.rescaled(own);
                }
            }
        }
    }
}

