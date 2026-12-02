//! Undo and Redo (Nick, 28 Nov). Each image (file and channel) has its own history for as long as
//! the viewer is open: its filters with their settings (so Bragg's spots and lattices and Strain's
//! spots too), its measurements on the image and its FFT, and a pixel size set by hand. A change
//! is recorded once it is finished: not while a slider or anything else is being dragged.
//!
//! A file whose filters are a graph (more than lines) has one history for the whole graph, not
//! one for each channel: each step is the whole recipe. Undo past the step that made it a graph
//! gives the lines back, and the next Undo is the channel's own.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use fsb_engine::graph::Recipe;
use fsb_engine::layers::{Layer, Value};
use eframe::egui;

use crate::App;
use crate::tools::measure_ui::Item;

/// The most steps kept for one image.
const MOST: usize = 200;

/// One image's state, and a fingerprint of it.
#[derive(Clone)]
pub(crate) struct Snap {
    layers: Vec<Layer>,
    measures: Vec<(u8, Vec<Item>)>,
    /// A pixel size set by hand, and whether by a rule for images alike (`HandScales::source`).
    scale: Option<(f64, bool)>,
    print: u64,
}

impl Snap {
    fn reprint(&mut self) {
        let refs: Vec<(u8, &[Item])> = self.measures.iter().map(|(o, v)| (*o, v.as_slice())).collect();
        self.print = print_of(&self.layers, &refs, self.scale);
    }
}

#[derive(Default)]
struct Line {
    undo: Vec<Snap>,
    redo: Vec<Snap>,
    now: Option<Snap>,
}

/// A graph's state, and a fingerprint of it: the whole recipe, and the measurements and the
/// pixel size of the channel that was on screen.
#[derive(Clone)]
pub(crate) struct GraphSnap {
    recipe: Recipe,
    channel: usize,
    measures: Vec<(u8, Vec<Item>)>,
    scale: Option<(f64, bool)>,
    print: u64,
}

impl GraphSnap {
    fn new(recipe: Recipe, channel: usize, measures: Vec<(u8, Vec<Item>)>, scale: Option<(f64, bool)>) -> GraphSnap {
        let mut s = GraphSnap { recipe, channel, measures, scale, print: 0 };
        s.reprint();
        s
    }

    fn reprint(&mut self) {
        let refs: Vec<(u8, &[Item])> = self.measures.iter().map(|(o, v)| (*o, v.as_slice())).collect();
        self.print = graph_print(self.recipe.fingerprint_of_work(), &refs, self.scale);
    }
}

/// One file's graph history. `base` is the file's filters as lines, from before it was a graph.
pub(crate) struct GraphLine {
    base: Option<GraphSnap>,
    undo: Vec<GraphSnap>,
    redo: Vec<GraphSnap>,
    now: GraphSnap,
}

impl GraphLine {
    /// A change to the graph is finished: the state before it is a step back.
    fn record(&mut self, snap: GraphSnap) {
        let before = std::mem::replace(&mut self.now, snap);
        self.undo.push(before);
        if self.undo.len() > MOST {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    /// The state a step goes to. Undo with nothing left to undo but the lines the graph was made
    /// from goes to them (true).
    fn step(&mut self, redo: bool) -> Option<(GraphSnap, bool)> {
        if redo {
            let snap = self.redo.pop()?;
            self.undo.push(std::mem::replace(&mut self.now, snap.clone()));
            return Some((snap, false));
        }
        match self.undo.pop() {
            Some(snap) => {
                self.redo.push(std::mem::replace(&mut self.now, snap.clone()));
                Some((snap, false))
            }
            None => self.base.take().map(|b| (b, true)),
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
    /// The recipe of each file as it last was while its filters were lines: what a graph made of
    /// it goes back to.
    last_lines: HashMap<u64, Recipe>,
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

    /// The step Undo (or Redo) takes on a file whose filters are a graph. Undo past the first one
    /// gives the lines back, and the graph's history ends there.
    fn graph_step(&mut self, file: u64, redo: bool) -> Option<GraphSnap> {
        let (snap, lines) = self.graphs.get_mut(&file)?.step(redo)?;
        if lines {
            self.graphs.remove(&file);
        }
        Some(snap)
    }
}

/// Nothing is recorded mid-drag, or while an angle or polygon is being placed: the step is the
/// whole of it. The point following the pointer changed the state every frame, and a few seconds
/// of placing made 180 steps, pushing earlier ones out.
fn waits(dragging: bool, pointer_down: bool, placing: bool) -> bool {
    dragging || pointer_down || placing
}

/// A graph's fingerprint: its work ([`Recipe::fingerprint_of_work`]), the measurements and the
/// pixel size.
fn graph_print(work: u64, measures: &[(u8, &[Item])], scale: Option<(f64, bool)>) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (work, print_of(&[], measures, scale)).hash(&mut h);
    h.finish()
}

fn print_of(layers: &[Layer], measures: &[(u8, &[Item])], scale: Option<(f64, bool)>) -> u64 {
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
    for (on, items) in measures {
        on.hash(&mut h);
        for it in items.iter() {
            crate::tools::measure_ui::item_print(it, &mut h);
        }
    }
    scale.map(|(nm, rule)| (nm.to_bits(), rule)).hash(&mut h);
    h.finish()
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
        let Some(image) = self.history_image() else { return };
        if waits(self.layers.is_dragging(), ctx.input(|i| i.pointer.any_down()), self.measure_placing()) {
            return;
        }
        let by_hand = self.hand_scales.set_on.take() == Some(image.0);
        if self.layers.is_graph(image.0) {
            self.graph_history_step(image, by_hand);
            return;
        }
        // Lines again (or still): a graph's history ends, and the recipe is kept for a graph made
        // of it.
        self.history.graphs.remove(&image.0);
        if let Some(r) = self.layers.recipe(image.0).filter(|r| self.history.last_lines.get(&image.0).is_none_or(|l| l.stamp() != r.stamp())) {
            self.history.last_lines.insert(image.0, r.clone());
        }
        let (layers, scale, print) = self.print_now(image);
        if !by_hand {
            self.history.window_scale(image, scale);
        }
        if self.history.lines.get(&image).and_then(|l| l.now.as_ref()).is_some_and(|n| n.print == print) {
            return;
        }
        let snap = Snap { layers, measures: self.measure_snapshot(image), scale, print };
        let line = self.history.lines.entry(image).or_default();
        match &line.now {
            Some(_) => {
                let before = line.now.replace(snap).unwrap();
                line.undo.push(before);
                if line.undo.len() > MOST {
                    line.undo.remove(0);
                }
                line.redo.clear();
            }
            None => line.now = Some(snap),
        }
    }

    /// Once a frame, for a file whose filters are a graph: a finished change to the recipe, the
    /// measurements or the pixel size becomes a step back. Looking at another box is none.
    fn graph_history_step(&mut self, image: (u64, usize), by_hand: bool) {
        let scale = self.loader.get(image.0, image.1).and_then(|r| r.ok()).and_then(|own| self.hand_scales.source(&own));
        if !by_hand {
            self.history.window_scale_graph(image.0, scale);
        }
        let Some(work) = self.layers.recipe(image.0).map(Recipe::fingerprint_of_work) else { return };
        let print = graph_print(work, &self.measure_refs(image), scale);
        let known = self.history.graphs.get(&image.0).map(|l| (l.now.print, l.now.channel, l.now.recipe.fingerprint_of_work()));
        if known.is_some_and(|(p, ..)| p == print) {
            return;
        }
        let Some(recipe) = self.layers.recipe(image.0).cloned() else { return };
        let snap = GraphSnap::new(recipe, image.1, self.measure_snapshot(image), scale);
        match known {
            // Another channel on screen has its own measurements: no change to the graph.
            Some((_, channel, was)) if channel != image.1 && was == work => {
                if let Some(line) = self.history.graphs.get_mut(&image.0) {
                    line.now = snap;
                }
            }
            Some(_) => {
                if let Some(line) = self.history.graphs.get_mut(&image.0) {
                    line.record(snap);
                }
            }
            None => {
                // The step that made it a graph goes back to the lines it was made from.
                let from = self.history.lines.get(&image).and_then(|l| l.now.as_ref());
                let (measures, scale) = from.map_or((Vec::new(), None), |n| (n.measures.clone(), n.scale));
                let base = self.history.last_lines.get(&image.0).cloned().map(|r| GraphSnap::new(r, image.1, measures, scale));
                self.history.graphs.insert(image.0, GraphLine { base, undo: Vec::new(), redo: Vec::new(), now: snap });
            }
        }
    }

    pub(crate) fn can_undo(&self, redo: bool) -> bool {
        let Some(image) = self.history_image() else { return false };
        if self.layers.is_graph(image.0) {
            return self.history.graphs.get(&image.0).is_some_and(|l| l.can_step(redo));
        }
        self.history.lines.get(&image).is_some_and(|l| if redo { !l.redo.is_empty() } else { !l.undo.is_empty() })
    }

    /// Undo (or Redo) one step on the image on screen. On a graph it is a step of the whole
    /// graph; the channel and the file stay.
    pub(crate) fn undo(&mut self, redo: bool) {
        let Some(image) = self.history_image() else { return };
        if self.layers.is_graph(image.0) {
            if let Some(snap) = self.history.graph_step(image.0, redo) {
                self.restore_graph(image, snap);
            }
            return;
        }
        let Some(line) = self.history.lines.get_mut(&image) else { return };
        let (from, to) = if redo { (&mut line.redo, &mut line.undo) } else { (&mut line.undo, &mut line.redo) };
        let Some(snap) = from.pop() else { return };
        if let Some(now) = line.now.replace(snap.clone()) {
            to.push(now);
        }
        self.restore(image, snap);
    }

    /// Puts back a graph's state. Measurements go back only on the channel they were made on.
    fn restore_graph(&mut self, image: (u64, usize), snap: GraphSnap) {
        self.layers.set_recipe(image.0, snap.recipe);
        if snap.channel == image.1 {
            self.measure_restore(image, snap.measures);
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

    fn snap(layers: Vec<Layer>, scale: Option<(f64, bool)>) -> Snap {
        let print = print_of(&layers, &[], scale);
        Snap { layers, measures: Vec::new(), scale, print }
    }

    #[test]
    fn a_change_the_window_makes_by_itself_is_no_step_of_its_own() {
        let info = ImageInfo { w: 16, h: 16, ..Default::default() };
        let reg = Registry::builtin();
        let a = vec![Layer::new(reg.get("gaussian").unwrap(), &info)];
        let mut h = History::default();
        let image = (1, 0);
        // A step made by the user, then the window's own change to the setting.
        h.lines.insert(image, Line { undo: vec![snap(Vec::new(), None)], redo: Vec::new(), now: Some(snap(a.clone(), None)) });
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
        h.lines.insert(image, Line { undo: vec![snap(Vec::new(), None)], redo: Vec::new(), now: Some(snap(Vec::new(), None)) });
        let was = lines(2.0);
        let graph = made_graph(was.clone());
        let mut edited = graph.clone();
        let gaussian = edited.graph().nodes()[1].id;
        edited.edit(|g| g.set(gaussian, vec![Value::Num(5.0)]));
        h.graphs.insert(file, GraphLine { base: Some(graph_snap(&was)), undo: Vec::new(), redo: Vec::new(), now: graph_snap(&graph) });
        // A change is a step; looking at another box is none.
        let looked = {
            let mut r = edited.clone();
            r.show(r.ends().first().map(|e| e.out.clone()));
            r
        };
        assert_eq!(graph_snap(&looked).print, graph_snap(&edited).print);
        assert_ne!(graph_snap(&edited).print, graph_snap(&graph).print);
        h.graphs.get_mut(&file).unwrap().record(graph_snap(&edited));
        assert!(h.graphs[&file].can_step(false) && !h.graphs[&file].can_step(true));
        // Undo: the whole graph as it was, wires, settings and ends.
        let back = h.graph_step(file, false).unwrap();
        assert_eq!(back.recipe.fingerprint(), graph.fingerprint());
        assert!(h.graphs[&file].can_step(true));
        // Redo brings the change back.
        assert_eq!(h.graph_step(file, true).unwrap().recipe.fingerprint(), edited.fingerprint());
        h.graph_step(file, false).unwrap();
        // Undo past the first branch: the lines are given back and the graph's history ends.
        let lines_back = h.graph_step(file, false).unwrap();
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
        h.graphs.insert(1, GraphLine { base: None, undo: Vec::new(), redo: Vec::new(), now: graph_snap(&graph) });
        assert!(!h.graphs[&1].can_step(false));
        assert!(h.graph_step(1, false).is_none() && h.graphs.contains_key(&1));
    }

    #[test]
    fn a_pixel_size_from_a_rule_is_in_every_state_of_a_graph_that_had_the_old_one() {
        let mut h = History::default();
        let graph = made_graph(lines(2.0));
        let mut line = GraphLine { base: Some(graph_snap(&lines(2.0))), undo: Vec::new(), redo: Vec::new(), now: graph_snap(&graph) };
        let mut edited = graph.clone();
        let gaussian = edited.graph().nodes()[1].id;
        edited.edit(|g| g.set(gaussian, vec![Value::Num(5.0)]));
        line.record(graph_snap(&edited));
        h.graphs.insert(1, line);
        h.window_scale_graph(1, Some((0.02, true)));
        let line = &h.graphs[&1];
        assert!(std::iter::once(&line.now).chain(&line.undo).chain(line.base.iter()).all(|s| s.scale == Some((0.02, true))));
        // The change is no step: the print of the state now is what the next frame computes.
        assert_eq!(line.now.print, graph_print(edited.fingerprint_of_work(), &[], Some((0.02, true))));
    }
}
