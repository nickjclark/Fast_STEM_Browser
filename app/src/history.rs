//! Undo and Redo (Nick, 28 Nov). Undo undoes the last change to what is on screen. A file with
//! lines has a history for each image (file and channel): its filters with their settings (so
//! Bragg's spots and lattices and Strain's spots too), its measurements on the image and its FFT,
//! a pixel size set by hand, and where the boxes of the file sit on the canvas. A change is
//! recorded once it is finished: not while a slider or anything else is being dragged.
//!
//! A file whose filters are a graph (more than lines) has one history for the whole graph, not
//! one for each channel: each step is the whole recipe, every measurement of the file and the
//! pixel size. Undo past the step that made it a graph gives the lines back, and the next Undo is
//! the channel's own; Redo goes forward across the same join, until a new change is made to the
//! lines.
//!
//! Moving boxes and Tidy are steps (one for a drag; moves made one after another are one). Opening
//! a box is none, and neither is what the window does by itself.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Duration;

use fsb_engine::graph::{BoxId, Recipe, What};
use fsb_engine::layers::{ImageInfo, Layer, Value};
use eframe::egui;

use crate::App;
use crate::tools::measure_ui::{Item, Lists, Where};

/// The most steps kept for one image.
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

/// One image's state, and a fingerprint of it.
#[derive(Clone)]
pub(crate) struct Snap {
    layers: Vec<Layer>,
    measures: Lists<Vec<Item>>,
    /// A pixel size set by hand, and whether by a rule for images alike (`HandScales::source`).
    scale: Option<(f64, bool)>,
    /// Every box of the file, not the line's alone: any line on the canvas can be dragged whichever
    /// channel is on screen.
    places: Places,
    /// This state was made by laying the boxes out.
    tidy: bool,
    print: u64,
}

impl Snap {
    fn reprint(&mut self) {
        let refs: Lists<&[Item]> = self.measures.iter().map(|(w, o, v)| (*w, *o, v.as_slice())).collect();
        self.print = print_of(&self.layers, &refs, self.scale);
    }
}

#[derive(Default)]
struct Line {
    undo: Vec<Snap>,
    redo: Vec<Snap>,
    now: Option<Snap>,
    /// The step before was a move: the next move joins it.
    moved: bool,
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
        self.print = graph_print(self.recipe.fingerprint_of_work(), &refs, self.scale);
    }
}

fn recipe_places(r: &Recipe) -> Places {
    r.graph().nodes().iter().map(|n| (n.id.0, n.pos)).collect()
}

/// One file's graph history. `base` is the file's filters as lines, from before it was a graph.
pub(crate) struct GraphLine {
    base: Option<GraphSnap>,
    undo: Vec<GraphSnap>,
    redo: Vec<GraphSnap>,
    now: GraphSnap,
    /// The step before was a move: the next move joins it.
    moved: bool,
}

impl GraphLine {
    fn new(base: Option<GraphSnap>, now: GraphSnap) -> GraphLine {
        GraphLine { base, undo: Vec::new(), redo: Vec::new(), now, moved: false }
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

    /// The state a step goes to, with the state it left. Undo with nothing left to undo but the
    /// lines the graph was made from goes to them (true).
    fn step(&mut self, redo: bool) -> Option<(GraphSnap, GraphSnap, bool)> {
        self.moved = false;
        if redo {
            let snap = self.redo.pop()?;
            let from = std::mem::replace(&mut self.now, snap.clone());
            self.undo.push(from.clone());
            return Some((snap, from, false));
        }
        match self.undo.pop() {
            Some(snap) => {
                let from = std::mem::replace(&mut self.now, snap.clone());
                self.redo.push(from.clone());
                Some((snap, from, false))
            }
            None => self.base.clone().map(|b| (b, self.now.clone(), true)),
        }
    }

    fn can_step(&self, redo: bool) -> bool {
        if redo { !self.redo.is_empty() } else { !self.undo.is_empty() || self.base.is_some() }
    }
}

#[derive(Default)]
pub(crate) struct History {
    lines: HashMap<(u64, usize), Line>,
    /// One history for each file whose filters are a graph, by file key.
    graphs: HashMap<u64, GraphLine>,
    /// A graph's history after Undo gave the lines back: Redo takes it up again for as long as the
    /// lines are as they were.
    ahead: HashMap<u64, GraphLine>,
    /// The recipe of each file as it last was while its filters were lines, and where its boxes
    /// were: what a graph made of it goes back to.
    last_lines: HashMap<u64, (Recipe, Places)>,
}

/// Changes the window makes by itself are no steps of their own: the state a step goes back to
/// takes them in. They were steps, so Undo brought back a left-out list numbered for an earlier
/// Patch-PCA fit, and the window then made its change again, which cleared Redo.
impl History {
    /// The window set a layer's setting (a refit's renumbered left-out list, a lattice's spacing
    /// handed from Bragg to Patch-PCA).
    pub(crate) fn window_set(&mut self, image: (u64, usize), layer: u64, index: usize, v: &Value) {
        let Some(now) = self.lines.get_mut(&image).and_then(|l| l.now.as_mut()) else { return };
        if let Some(p) = now.layers.iter_mut().find(|l| l.id == layer).and_then(|l| l.params.get_mut(index)) {
            *p = v.clone();
            now.reprint();
        }
    }

    /// The file's state has been taken, so a change made to it now is a step: its history for the
    /// image (or for the file, when its filters are a graph) has a state it is compared with.
    pub(crate) fn has_state(&self, image: (u64, usize), graph: bool) -> bool {
        if graph { self.graphs.contains_key(&image.0) } else { self.lines.get(&image).is_some_and(|l| l.now.is_some()) }
    }

    /// The window gave the image the filters it carried from the last one.
    pub(crate) fn window_layers(&mut self, image: (u64, usize), layers: Vec<Layer>) {
        let Some(now) = self.lines.get_mut(&image).and_then(|l| l.now.as_mut()) else { return };
        now.layers = layers;
        now.reprint();
    }

    /// The window gave the file the graph it carried from the last one: the program's own, so it
    /// has no steps to undo and nothing before it to go back to.
    pub(crate) fn window_graph(&mut self, file: u64) {
        self.graphs.remove(&file);
        self.ahead.remove(&file);
        self.last_lines.remove(&file);
    }

    /// A pixel size reached the image from a rule set on another one (or left with it): every
    /// state of its history that had the size before has this one, so Undo here doesn't take the
    /// rule away from every image alike.
    fn window_scale(&mut self, image: (u64, usize), scale: Option<(f64, bool)>) {
        let Some(line) = self.lines.get_mut(&image) else { return };
        let Some(old) = line.now.as_ref().map(|n| n.scale).filter(|old| *old != scale) else { return };
        for s in line.undo.iter_mut().chain(line.redo.iter_mut()).chain(line.now.iter_mut()) {
            if s.scale == old {
                s.scale = scale;
                s.reprint();
            }
        }
    }
}

impl History {
    /// A pixel size reached the image from a rule set on another one: as [`History::window_scale`],
    /// for a file's graph.
    fn window_scale_graph(&mut self, file: u64, scale: Option<(f64, bool)>) {
        let Some(line) = self.graphs.get_mut(&file) else { return };
        let old = line.now.scale;
        if old == scale {
            return;
        }
        for s in line.base.iter_mut().chain(line.undo.iter_mut()).chain(line.redo.iter_mut()).chain(std::iter::once(&mut line.now)) {
            if s.scale == old {
                s.scale = scale;
                s.reprint();
            }
        }
    }

    /// The step Undo (or Redo) takes on a file whose filters are a graph, with the state it left.
    /// Undo past the first one gives the lines back; the graph's history waits for Redo.
    fn graph_step(&mut self, file: u64, redo: bool) -> Option<(GraphSnap, GraphSnap)> {
        let (snap, from, lines) = self.graphs.get_mut(&file)?.step(redo)?;
        if lines {
            if let Some(line) = self.graphs.remove(&file) {
                self.ahead.insert(file, line);
            }
        }
        Some((snap, from))
    }

    /// The graph Redo goes to from the lines, if the file's filters are still the lines it was made
    /// from.
    fn graph_ahead(&self, file: u64, now: Option<&Recipe>) -> bool {
        let Some(base) = self.ahead.get(&file).and_then(|g| g.base.as_ref()) else { return false };
        now.is_some_and(|r| r.fingerprint_of_work() == base.recipe.fingerprint_of_work())
    }

    /// A change in the lines of a file: what undone steps were ahead of it are gone.
    fn lines_changed(&mut self, file: u64) {
        self.ahead.remove(&file);
        self.graphs.remove(&file);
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
        (w, print_of(&[], &[(*w, *on, items)], None)).hash(&mut h);
    }
    scale.map(|(nm, rule)| (nm.to_bits(), rule)).hash(&mut h);
    h.finish()
}

fn print_of(layers: &[Layer], measures: &[(Where, u8, &[Item])], scale: Option<(f64, bool)>) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for l in layers {
        (l.id, l.filter.id(), l.on).hash(&mut h);
        for v in &l.params {
            match v {
                Value::Num(x) => (0u8, x.to_bits()).hash(&mut h),
                Value::Choice(c) => (1u8, *c).hash(&mut h),
                Value::Weights(w) => {
                    (2u8, w.len()).hash(&mut h);
                    w.iter().for_each(|x| x.to_bits().hash(&mut h));
                }
            }
        }
    }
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
    if let Some(n) = b.nodes().iter().find(|n| a.node(n.id).is_none()) {
        return format!("added {}", name(n));
    }
    if let Some(n) = a.nodes().iter().find(|n| b.node(n.id).is_none()) {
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

/// The same for a file with lines.
fn said_lines(before: &Snap, after: &Snap) -> String {
    if after.tidy {
        return "Tidy".into();
    }
    let (a, b) = (&before.layers, &after.layers);
    if let Some(l) = b.iter().find(|l| !a.iter().any(|o| o.id == l.id)) {
        return format!("added {}", l.filter.name());
    }
    if let Some(l) = a.iter().find(|l| !b.iter().any(|o| o.id == l.id)) {
        return format!("deleted {}", l.filter.name());
    }
    if a.iter().map(|l| l.id).ne(b.iter().map(|l| l.id)) {
        return "order".into();
    }
    for (old, new) in a.iter().zip(b) {
        if old.params != new.params {
            let at = old.params.iter().zip(&new.params).position(|(x, y)| x != y);
            let label = at.and_then(|i| new.filter.params(&ImageInfo::default()).get(i).map(|d| d.label));
            return label.map_or_else(|| new.filter.name().to_string(), |l| format!("{}, {l}", new.filter.name()));
        }
        if old.on != new.on {
            return format!("{} {}", new.filter.name(), if new.on { "on" } else { "off" });
        }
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

    /// The image's state now, and its fingerprint, taken without copying the measurements.
    fn print_now(&self, image: (u64, usize)) -> (Vec<Layer>, Option<(f64, bool)>, u64) {
        let layers = self.layers.as_layers(image);
        let scale = self.loader.get(image.0, image.1).and_then(|r| r.ok()).and_then(|own| self.hand_scales.source(&own));
        let print = print_of(&layers, &self.measure_refs(image), scale);
        (layers, scale, print)
    }

    /// Once a frame: a finished change to the image on screen becomes a step back.
    pub(crate) fn history_step(&mut self, ctx: &egui::Context) {
        // The first row a scan or spectrum image was given is the program's own change.
        for file in self.layers.take_first_rows() {
            if self.layers.graph_history(file) {
                self.history.window_graph(file);
            }
        }
        let Some(image) = self.history_image() else { return };
        if waits(self.layers.is_dragging(), ctx.input(|i| i.pointer.any_down()), self.measure_placing()) {
            return;
        }
        let by_hand = self.hand_scales.set_on.take() == Some(image.0);
        let tidied = self.layers.take_tidied();
        // Boxes the window moved to make room for one opened out were not moved by hand.
        let shifted = self.layers.take_shifted();
        if self.layers.graph_history(image.0) {
            self.graph_history_step(image, by_hand, tidied, shifted);
            return;
        }
        // Lines again (or still): a graph's history ends, and the recipe is kept for a graph made
        // of it.
        self.history.graphs.remove(&image.0);
        let places = self.layers.places(image.0);
        if let Some(r) = self.layers.recipe(image.0).filter(|r| self.history.last_lines.get(&image.0).is_none_or(|(l, p)| l.stamp() != r.stamp() || *p != places)) {
            self.history.last_lines.insert(image.0, (r.clone(), places.clone()));
        }
        let (layers, scale, print) = self.print_now(image);
        if !by_hand {
            self.history.window_scale(image, scale);
        }
        let change = match self.history.lines.get(&image).and_then(|l| l.now.as_ref()) {
            Some(n) => classify(n.print == print, moved(&n.places, &places), self.layers.arranged(image.0) && !shifted, tidied),
            None => Change::Other,
        };
        if change == Change::Nothing {
            if let Some(n) = self.history.lines.get_mut(&image).and_then(|l| l.now.as_mut()).filter(|n| n.places != places) {
                n.places = places;
            }
            return;
        }
        let snap = Snap { layers, measures: self.measure_snapshot(image), scale, places, tidy: change == Change::Tidy, print };
        let line = self.history.lines.entry(image).or_default();
        let Some(before) = line.now.replace(snap) else { return };
        if change == Change::Move && line.moved {
            return;
        }
        line.moved = change == Change::Move;
        line.undo.push(before);
        if line.undo.len() > MOST {
            line.undo.remove(0);
        }
        line.redo.clear();
        self.history.lines_changed(image.0);
    }

    /// Once a frame, for a file whose filters are a graph: a finished change to the recipe, the
    /// measurements, the pixel size or where the boxes sit becomes a step back. Looking at another
    /// box, or opening one, is none.
    fn graph_history_step(&mut self, image: (u64, usize), by_hand: bool, tidied: bool, shifted: bool) {
        let file = image.0;
        let scale = self.loader.get(file, image.1).and_then(|r| r.ok()).and_then(|own| self.hand_scales.source(&own));
        if !by_hand {
            self.history.window_scale_graph(file, scale);
        }
        let Some(work) = self.layers.recipe(file).map(Recipe::fingerprint_of_work) else { return };
        let print = graph_print(work, &self.measure_refs_file(file), scale);
        let places = self.layers.places(file);
        let known = self.history.graphs.get(&file).map(|l| (l.now.print, l.now.channel, l.now.recipe.fingerprint_of_work(), moved(&l.now.places, &places)));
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
        let Some(recipe) = self.layers.recipe(file).cloned() else { return };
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
            None => {
                // The step that made it a graph goes back to the lines it was made from. What was
                // undone in the lines is gone with it.
                let from = self.history.lines.get(&image).and_then(|l| l.now.as_ref());
                let (measures, scale) = (self.measure_snapshot_file(file), from.and_then(|n| n.scale));
                let base = self.history.last_lines.get(&file).map(|(r, _)| GraphSnap::new(r.clone(), image.1, measures, scale));
                self.history.ahead.remove(&file);
                self.history.lines.iter_mut().filter(|(k, _)| k.0 == file).for_each(|(_, l)| l.redo.clear());
                self.history.graphs.insert(file, GraphLine::new(base, snap));
            }
        }
    }

    pub(crate) fn can_undo(&self, redo: bool) -> bool {
        let Some(image) = self.history_image() else { return false };
        if self.layers.graph_history(image.0) {
            return self.history.graphs.get(&image.0).is_some_and(|l| l.can_step(redo));
        }
        self.history.lines.get(&image).is_some_and(|l| if redo { !l.redo.is_empty() } else { !l.undo.is_empty() }) || (redo && self.history.graph_ahead(image.0, self.layers.recipe(image.0)))
    }

    /// Undo (or Redo) one step on the image on screen. On a graph it is a step of the whole
    /// graph; the channel and the file stay.
    pub(crate) fn undo(&mut self, redo: bool) {
        let Some(image) = self.history_image() else { return };
        let word = if redo { "Redo" } else { "Undo" };
        if self.layers.graph_history(image.0) {
            if let Some((snap, from)) = self.history.graph_step(image.0, redo) {
                let said = if redo { said_graph(&from, &snap) } else { said_graph(&snap, &from) };
                self.restore_graph(image, snap);
                self.undone = Some((format!("{word}: {said}"), std::time::Instant::now()));
            }
            return;
        }
        // Redo across the join: the lines' own steps first, then the graph made of them.
        if redo && self.history.lines.get(&image).is_none_or(|l| l.redo.is_empty()) {
            if self.history.graph_ahead(image.0, self.layers.recipe(image.0)) {
                if let Some(line) = self.history.ahead.remove(&image.0) {
                    let snap = line.now.clone();
                    let said = line.base.as_ref().map(|b| said_graph(b, &snap)).unwrap_or_default();
                    self.history.graphs.insert(image.0, line);
                    self.restore_graph(image, snap);
                    self.undone = Some((format!("{word}: {said}"), std::time::Instant::now()));
                }
            }
            return;
        }
        let Some(line) = self.history.lines.get_mut(&image) else { return };
        line.moved = false;
        let (from, to) = if redo { (&mut line.redo, &mut line.undo) } else { (&mut line.undo, &mut line.redo) };
        let Some(snap) = from.pop() else { return };
        let was = line.now.replace(snap.clone());
        let said = was.as_ref().map(|w| if redo { said_lines(w, &snap) } else { said_lines(&snap, w) });
        if let Some(now) = was {
            to.push(now);
        }
        self.restore(image, snap);
        if let Some(said) = said {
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

    fn restore(&mut self, image: (u64, usize), snap: Snap) {
        self.layers.set_layers(image, snap.layers);
        // The line is laid out afresh with its boxes' numbers: every box goes back where it was.
        self.layers.set_places(image.0, &snap.places);
        self.measure_restore(image, snap.measures);
        if let Some(Ok(own)) = self.loader.get(image.0, image.1) {
            if self.hand_scales.source(&own) != snap.scale {
                self.hand_scales.put(&own, snap.scale);
                self.rescaled(own);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsb_engine::layers::{ImageInfo, Registry};

    #[test]
    fn a_change_to_any_setting_changes_the_fingerprint() {
        let info = ImageInfo { w: 16, h: 16, ..Default::default() };
        let reg = Registry::builtin();
        let mut a = vec![Layer::new(reg.get("gaussian").unwrap(), &info)];
        let p0 = print_of(&a, &[], None);
        assert_eq!(p0, print_of(&a, &[], None));
        a[0].params[0] = Value::Num(2.5);
        let p1 = print_of(&a, &[], None);
        assert_ne!(p0, p1);
        a[0].on = false;
        assert_ne!(p1, print_of(&a, &[], None));
        assert_ne!(print_of(&a, &[], None), print_of(&a, &[], Some((0.02, false))));
        assert_ne!(print_of(&a, &[], Some((0.02, true))), print_of(&a, &[], Some((0.02, false))));
        assert_ne!(print_of(&[], &[], None), print_of(&a, &[], None));
    }

    #[test]
    fn measurements_made_on_another_line_or_size_change_the_fingerprint() {
        use crate::tools::measure_ui::Start;
        let at = |start, w| Where { start, size: (w, 8, None) };
        let print = |w: Where| graph_print(1, &[(w, 0, &[][..])], None);
        assert_eq!(print(at(Start::Channel(0), 8)), print(at(Start::Channel(0), 8)));
        assert_ne!(print(at(Start::Channel(0), 8)), print(at(Start::Box(5), 8)));
        assert_ne!(print(at(Start::Channel(0), 8)), print(at(Start::Channel(0), 4)));
        assert_ne!(print(at(Start::Channel(0), 8)), graph_print(1, &[], None));
    }

    fn snap(layers: Vec<Layer>, scale: Option<(f64, bool)>) -> Snap {
        let print = print_of(&layers, &[], scale);
        Snap { layers, measures: Vec::new(), scale, places: Vec::new(), tidy: false, print }
    }

    #[test]
    fn a_change_the_window_makes_by_itself_is_no_step_of_its_own() {
        let info = ImageInfo { w: 16, h: 16, ..Default::default() };
        let reg = Registry::builtin();
        let a = vec![Layer::new(reg.get("gaussian").unwrap(), &info)];
        let mut h = History::default();
        let image = (1, 0);
        // A step made by the user, then the window's own change to the setting.
        h.lines.insert(image, Line { undo: vec![snap(Vec::new(), None)], redo: Vec::new(), now: Some(snap(a.clone(), None)), moved: false });
        h.window_set(image, a[0].id, 0, &Value::Num(3.0));
        let mut b = a.clone();
        b[0].params[0] = Value::Num(3.0);
        // The state now is the step's: nothing new to record.
        assert_eq!(h.lines[&image].now.as_ref().unwrap().print, print_of(&b, &[], None));
        assert_eq!(h.lines[&image].undo.len(), 1);
        // A rule's pixel size: every state that had none has it.
        h.window_scale(image, Some((0.02, true)));
        let l = &h.lines[&image];
        assert!(l.undo.iter().chain(l.now.iter()).all(|s| s.scale == Some((0.02, true))));
        assert_eq!(l.undo[0].print, print_of(&[], &[], Some((0.02, true))));
    }

    #[test]
    fn a_change_waits_until_the_image_has_a_state_to_be_compared_with() {
        let mut h = History::default();
        let (file, image) = (1, (1, 0));
        assert!(!h.has_state(image, false) && !h.has_state(image, true));
        h.lines.insert(image, Line { undo: Vec::new(), redo: Vec::new(), now: Some(snap(Vec::new(), None)), moved: false });
        assert!(h.has_state(image, false) && !h.has_state(image, true));
        h.graphs.insert(file, GraphLine::new(None, graph_snap(&lines(2.0))));
        assert!(h.has_state(image, true));
    }

    /// A file's recipe with one line: a Gaussian on the channel.
    fn lines(sigma: f64) -> Recipe {
        use fsb_engine::graph::{FileSpec, Graph};
        let info = fsb_engine::layers::ImageInfo { w: 16, h: 16, channels: vec!["A".into()], ..Default::default() };
        let mut g = Layer::new(Registry::builtin().get("gaussian").unwrap(), &info);
        g.params[0] = Value::Num(sigma);
        let (graph, end) = Graph::of_list(FileSpec::Follow, "A", &[g]);
        let mut r = Recipe::new(graph);
        let channel = r.graph().route(&end).start.unwrap();
        r.set_end(channel, end);
        r
    }

    /// The recipe made a graph: a box that joins, nothing wired in.
    fn made_graph(mut r: Recipe) -> Recipe {
        use fsb_engine::graph::{Maths, Node, What};
        r.edit(|g| g.add(Node::new(What::Box(std::sync::Arc::new(Maths)), vec![Value::Choice(0)])));
        assert!(r.is_graph());
        r
    }

    fn graph_snap(r: &Recipe) -> GraphSnap {
        GraphSnap::new(r.clone(), 0, Vec::new(), None)
    }

    #[test]
    fn a_graph_has_one_history_and_the_first_step_back_is_the_lines_it_was_made_from() {
        let mut h = History::default();
        let (file, image) = (1, (1, 0));
        // The channel's own history, with a step of its own.
        h.lines.insert(image, Line { undo: vec![snap(Vec::new(), None)], redo: Vec::new(), now: Some(snap(Vec::new(), None)), moved: false });
        let was = lines(2.0);
        let graph = made_graph(was.clone());
        let mut edited = graph.clone();
        let gaussian = edited.graph().nodes()[1].id;
        edited.edit(|g| g.set(gaussian, vec![Value::Num(5.0)]));
        h.graphs.insert(file, GraphLine::new(Some(graph_snap(&was)), graph_snap(&graph)));
        // A change is a step; looking at another box is none.
        let looked = {
            let mut r = edited.clone();
            r.show(r.ends().first().map(|e| e.out.clone()));
            r
        };
        assert_eq!(graph_snap(&looked).print, graph_snap(&edited).print);
        assert_ne!(graph_snap(&edited).print, graph_snap(&graph).print);
        h.graphs.get_mut(&file).unwrap().record(graph_snap(&edited), Change::Other);
        assert!(h.graphs[&file].can_step(false) && !h.graphs[&file].can_step(true));
        // Undo: the whole graph as it was, wires, settings and ends.
        let (back, _) = h.graph_step(file, false).unwrap();
        assert_eq!(back.recipe.fingerprint(), graph.fingerprint());
        assert!(h.graphs[&file].can_step(true));
        // Redo brings the change back.
        assert_eq!(h.graph_step(file, true).unwrap().0.recipe.fingerprint(), edited.fingerprint());
        h.graph_step(file, false).unwrap();
        // Undo past the first branch: the lines are given back and the graph's history ends.
        let (lines_back, _) = h.graph_step(file, false).unwrap();
        assert!(!lines_back.recipe.is_graph());
        assert_eq!(lines_back.recipe.fingerprint(), was.fingerprint());
        assert!(!h.graphs.contains_key(&file) && h.graph_step(file, false).is_none());
        // The next Undo is the channel's own: its history is as it was.
        assert_eq!((h.lines[&image].undo.len(), h.lines[&image].redo.len()), (1, 0));
    }

    #[test]
    fn a_graph_with_no_lines_before_it_has_nothing_to_go_back_to() {
        let mut h = History::default();
        let graph = made_graph(lines(2.0));
        h.graphs.insert(1, GraphLine::new(None, graph_snap(&graph)));
        assert!(!h.graphs[&1].can_step(false));
        assert!(h.graph_step(1, false).is_none() && h.graphs.contains_key(&1));
    }

    #[test]
    fn a_pixel_size_from_a_rule_is_in_every_state_of_a_graph_that_had_the_old_one() {
        let mut h = History::default();
        let graph = made_graph(lines(2.0));
        let mut line = GraphLine::new(Some(graph_snap(&lines(2.0))), graph_snap(&graph));
        let mut edited = graph.clone();
        let gaussian = edited.graph().nodes()[1].id;
        edited.edit(|g| g.set(gaussian, vec![Value::Num(5.0)]));
        line.record(graph_snap(&edited), Change::Other);
        h.graphs.insert(1, line);
        h.window_scale_graph(1, Some((0.02, true)));
        let line = &h.graphs[&1];
        assert!(std::iter::once(&line.now).chain(&line.undo).chain(line.base.iter()).all(|s| s.scale == Some((0.02, true))));
        // The change is no step: the print of the state now is what the next frame computes.
        assert_eq!(line.now.print, graph_print(edited.fingerprint_of_work(), &[], Some((0.02, true))));
    }

    #[test]
    fn moving_boxes_is_a_step_and_opening_one_is_none() {
        assert_eq!(classify(true, true, true, false), Change::Move);
        assert_eq!(classify(true, true, true, true), Change::Tidy);
        // Before any box was placed by hand the places are the window's own.
        assert_eq!(classify(true, true, false, false), Change::Nothing);
        assert_eq!(classify(true, false, true, false), Change::Nothing);
        assert_eq!(classify(false, true, true, false), Change::Other);
        let graph = made_graph(lines(2.0));
        let mut opened = graph.clone();
        let gaussian = opened.graph().nodes()[1].id;
        opened.arrange(|g| g.set_size(gaussian, 0));
        assert_eq!(graph_snap(&opened).print, graph_snap(&graph).print);
        assert!(!moved(&graph_snap(&graph).places, &graph_snap(&opened).places));
        let mut dragged = graph.clone();
        dragged.arrange(|g| g.set_pos(gaussian, [40.0, 9.0]));
        assert_eq!(graph_snap(&dragged).print, graph_snap(&graph).print);
        assert!(moved(&graph_snap(&graph).places, &graph_snap(&dragged).places));
        // A box only one of the two has is no move.
        assert!(!moved(&graph_snap(&graph).places, &Vec::new()));
    }

    #[test]
    fn moves_one_after_another_are_one_step_and_tidy_is_its_own() {
        let graph = made_graph(lines(2.0));
        let gaussian = graph.graph().nodes()[1].id;
        let at = |x: f32| {
            let mut r = graph.clone();
            r.arrange(|g| g.set_pos(gaussian, [x, 1.0]));
            graph_snap(&r)
        };
        let mut line = GraphLine::new(None, graph_snap(&graph));
        for x in [10.0, 20.0, 30.0] {
            line.record(at(x), Change::Move);
        }
        assert_eq!(line.undo.len(), 1);
        assert_eq!(line.now.places, at(30.0).places);
        // The state before the first move is what Undo goes back to.
        assert_eq!(line.undo[0].places, graph_snap(&graph).places);
        // Tidy, then a move: each a step; a step of Undo between ends the run.
        line.record(at(40.0), Change::Tidy);
        line.record(at(50.0), Change::Move);
        assert_eq!(line.undo.len(), 3);
        line.step(false);
        line.step(true);
        line.record(at(60.0), Change::Move);
        assert_eq!(line.undo.len(), 4);
    }

    #[test]
    fn redo_goes_forward_across_the_join_until_the_lines_change() {
        let mut h = History::default();
        let was = lines(2.0);
        let graph = made_graph(was.clone());
        h.graphs.insert(1, GraphLine::new(Some(graph_snap(&was)), graph_snap(&graph)));
        assert!(!h.graph_ahead(1, Some(&was)));
        let (back, _) = h.graph_step(1, false).unwrap();
        assert!(!back.recipe.is_graph());
        // The graph waits, and Redo is open while the lines are as they were.
        assert!(h.graph_ahead(1, Some(&was)));
        assert!(!h.graph_ahead(1, Some(&lines(3.0))));
        let line = h.ahead.remove(&1).unwrap();
        assert_eq!(line.now.recipe.fingerprint(), graph.fingerprint());
        h.ahead.insert(1, line);
        // A new change in the lines ends it.
        h.lines_changed(1);
        assert!(!h.graph_ahead(1, Some(&was)));
    }

    #[test]
    fn the_status_line_names_what_was_undone() {
        let was = made_graph(lines(2.0));
        let gaussian = was.graph().nodes()[1].id;
        let mut set = was.clone();
        set.edit(|g| g.set(gaussian, vec![Value::Num(5.0)]));
        assert_eq!(said_graph(&graph_snap(&was), &graph_snap(&set)), "Gaussian blur, Sigma");
        let mut off = was.clone();
        off.edit(|g| g.set_on(gaussian, false));
        assert_eq!(said_graph(&graph_snap(&was), &graph_snap(&off)), "Gaussian blur off");
        let mut gone = was.clone();
        gone.remove(gaussian);
        assert_eq!(said_graph(&graph_snap(&gone), &graph_snap(&was)), "added Gaussian blur");
        assert_eq!(said_graph(&graph_snap(&was), &graph_snap(&gone)), "deleted Gaussian blur");
        let mut moved_to = was.clone();
        moved_to.arrange(|g| g.set_pos(gaussian, [3.0, 4.0]));
        assert_eq!(said_graph(&graph_snap(&was), &graph_snap(&moved_to)), "moved");
        let mut tidy = graph_snap(&moved_to);
        tidy.tidy = true;
        assert_eq!(said_graph(&graph_snap(&was), &tidy), "Tidy");
        let one = layer_of(2.0);
        let mut other = one.clone();
        other.params[0] = Value::Num(4.0);
        let (a, b) = (snap(vec![one], None), snap(vec![other], None));
        assert_eq!(said_lines(&a, &b), "Gaussian blur, Sigma");
        assert_eq!(said_lines(&snap(Vec::new(), None), &a), "added Gaussian blur");
    }

    fn layer_of(sigma: f64) -> Layer {
        let info = ImageInfo { w: 16, h: 16, ..Default::default() };
        let mut l = Layer::new(Registry::builtin().get("gaussian").unwrap(), &info);
        l.params[0] = Value::Num(sigma);
        l
    }
}
