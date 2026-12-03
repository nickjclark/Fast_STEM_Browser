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
#[allow(dead_code)]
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

#[allow(dead_code)]
impl Snap {
    fn reprint(&mut self) {
        let refs: Lists<&[Item]> = self.measures.iter().map(|(w, o, v)| (*w, *o, v.as_slice())).collect();
        self.print = print_of(&self.layers, &refs, self.scale);
    }
}

#[derive(Default)]
#[allow(dead_code)]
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
    #[allow(dead_code)]
    lines: HashMap<(u64, usize), Line>,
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
    #[allow(dead_code)]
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

    /// A pixel size reached the image from a rule set on another one: as [`History::window_scale`],
    /// for a file's history.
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

/// The same for a file with lines.
#[allow(dead_code)]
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
    fn a_file_has_one_history_whatever_the_channel_and_the_first_step_goes_back_to_the_empty_line() {
        let mut h = History::default();
        let file = 1;
        assert!(!h.has_state(file));
        // The first state is taken as the file arrives, as an empty line.
        let empty = blank_recipe();
        h.graphs.insert(file, GraphLine::new(GraphSnap::new(empty.clone(), 0, Vec::new(), None)));
        assert!(h.has_state(file) && !h.graphs[&file].can_step(false));
        // A filter added on channel A, then its setting changed while channel B is on screen.
        let one = lines(2.0);
        let mut edited = one.clone();
        let gaussian = edited.graph().nodes()[1].id;
        edited.edit(|g| g.set(gaussian, vec![Value::Num(5.0)]));
        let b = |r: &Recipe, channel| GraphSnap::new(r.clone(), channel, Vec::new(), None);
        let line = h.graphs.get_mut(&file).unwrap();
        line.record(b(&one, 0), Change::Other);
        line.record(b(&edited, 1), Change::Other);
        assert!(line.can_step(false) && !line.can_step(true));
        // Undo from B takes back what was last done, which was on channel B; the next goes to the
        // empty line, whose steps are then Redo's.
        let (back, from) = h.graph_step(file, false).unwrap();
        assert_eq!((back.recipe.fingerprint(), from.channel), (one.fingerprint(), 1));
        let (back, _) = h.graph_step(file, false).unwrap();
        assert_eq!(back.recipe.fingerprint(), empty.fingerprint());
        assert!(h.graph_step(file, false).is_none() && h.graphs[&file].can_step(true));
        // Redo brings both back, in order.
        assert_eq!(h.graph_step(file, true).unwrap().0.recipe.fingerprint(), one.fingerprint());
        assert_eq!(h.graph_step(file, true).unwrap().0.recipe.fingerprint(), edited.fingerprint());
        assert!(h.graph_step(file, true).is_none());
    }

    #[test]
    fn a_line_with_nothing_on_it_is_one_state_whatever_its_ends() {
        let empty = blank_recipe();
        assert_eq!(work_of(&empty), 0);
        let with_end = lines(2.0);
        assert_ne!(work_of(&with_end), 0);
        let mut gone = with_end.clone();
        let gaussian = gone.graph().nodes()[1].id;
        gone.remove(gaussian);
        assert_eq!(work_of(&gone), work_of(&empty));
    }

    #[test]
    fn a_change_the_window_makes_is_no_step_and_redo_survives() {
        let mut h = History::default();
        let was = lines(2.0);
        let mut edited = was.clone();
        let gaussian = edited.graph().nodes()[1].id;
        edited.edit(|g| g.set(gaussian, vec![Value::Num(5.0)]));
        let mut line = GraphLine::new(graph_snap(&was));
        line.record(graph_snap(&edited), Change::Other);
        h.graphs.insert(1, line);
        h.graph_step(1, false).unwrap();
        assert!(h.graphs[&1].can_step(true));
        // The window sets the setting (a refit's list): the state now has it, and Redo is still there.
        let mut linked = was.clone();
        linked.edit(|g| g.set(gaussian, vec![Value::Num(3.0)]));
        h.window_changed(1, &linked);
        assert!(h.graphs[&1].can_step(true) && !h.graphs[&1].can_step(false));
        assert_eq!(h.graphs[&1].now.print, graph_snap(&linked).print);
        // Nothing is recorded for a file with no history yet.
        h.window_changed(2, &linked);
        assert!(!h.has_state(2));
    }

    #[test]
    fn a_file_keeps_two_hundred_steps() {
        let was = lines(2.0);
        let gaussian = was.graph().nodes()[1].id;
        let mut line = GraphLine::new(graph_snap(&was));
        for i in 0..(MOST + 20) {
            let mut r = was.clone();
            r.edit(|g| g.set(gaussian, vec![Value::Num(3.0 + i as f64)]));
            line.record(graph_snap(&r), Change::Other);
        }
        assert_eq!(line.undo.len(), MOST);
    }

    #[test]
    fn a_pixel_size_goes_back_only_on_the_channel_it_was_set_on() {
        let was = lines(2.0);
        let (mut h, mut line) = (History::default(), GraphLine::new(GraphSnap::new(was.clone(), 0, Vec::new(), None)));
        line.record(GraphSnap::new(was.clone(), 1, Vec::new(), Some((0.02, false))), Change::Other);
        h.graphs.insert(1, line);
        let (back, from) = h.graph_step(1, false).unwrap();
        // The state gone back to is channel 0's; the pixel size is for channel 1 (`restore_graph`).
        assert_eq!((back.channel, back.scale, from.channel, from.scale), (0, None, 1, Some((0.02, false))));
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
        let mut line = GraphLine::new(graph_snap(&graph));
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
    fn the_status_line_names_what_was_undone() {
        let was = lines(2.0);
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
        // The first change to an empty line.
        assert_eq!(said_graph(&graph_snap(&blank_recipe()), &graph_snap(&was)), "added Gaussian blur");
    }
}
