//! A file's filters as a graph. Each file has one recipe: a file box, and for each channel that
//! has filters a line of boxes from that channel's output, ending at the channel's end. The rest
//! of the window works with a channel's list, which is read out of the graph here; every change
//! to a list is made to the graph here.

use std::sync::Arc;

use fsb_engine::graph::{BoxId, DataKind, FileSpec, FilterBox, Graph, InRef, Node, OutRef, Recipe, What, channel_keys};
use fsb_engine::layers::{Filter, ImageInfo, Kind, Layer, Params, Stack, Value};

use super::LayerPanel;

/// A channel's list as last read from its file's recipe, with the recipe's stamp then. Every
/// change to a recipe gives it a new stamp, so the list stands for as long as the stamp is the
/// recipe's.
pub(super) struct Kept {
    stamp: u64,
    /// None: the channel has no list.
    stack: Option<Arc<Stack>>,
}

/// A recipe for one file: only its file box, which reads the file the recipe belongs to.
fn new_recipe() -> Recipe {
    Recipe::new(Graph::of_file(FileSpec::Follow).0)
}

fn file_box(r: &Recipe) -> Option<BoxId> {
    r.graph().nodes().iter().find(|n| matches!(n.what, What::File(_))).map(|n| n.id)
}

/// The filter a box holds.
fn filter_of(node: &Node) -> Option<&Arc<dyn Filter>> {
    match &node.what {
        What::Box(def) => def.as_filter(),
        What::File(_) => None,
    }
}

/// Where among a filter's settings its "With", "Apply to" or "Patches from" is, if it has one.
fn level_setting(f: &Arc<dyn Filter>) -> Option<usize> {
    f.params(&ImageInfo::default()).iter().position(|d| matches!(d.kind, Kind::Level))
}

/// The input a list follows back through a box.
fn main_in(g: &Graph, id: BoxId) -> Option<InRef> {
    let What::Box(def) = &g.node(id)?.what else { return None };
    let main = def.inputs().into_iter().nth(def.main_input()?)?;
    Some(InRef { node: id, input: main.key })
}

/// The second input of a filter's box: what its "With", "Apply to" or "Patches from" reads.
fn second_in(id: BoxId) -> InRef {
    InRef { node: id, input: FilterBox::SECOND }
}

/// A channel's list, read from the graph: the route back from the channel's end, each row a
/// layer with its box's number. A "With", "Apply to" or "Patches from" setting says what the
/// box's wire says: the level the wire comes from, counted as the list counts levels (0 the
/// original, k after the k-th row that is on). With no wire the filter reads its own input, and
/// the setting says so. None if the channel has no list.
fn list_of(r: &Recipe, channel: &OutRef) -> Option<Vec<Layer>> {
    let g = r.graph();
    let route = g.route(r.end_of(channel)?);
    // What the list starts from and each row's output so far, with the level it is.
    let mut levels: Vec<(OutRef, usize)> = route.start.iter().map(|o| (o.clone(), 0)).collect();
    let mut on = 0;
    let mut out = Vec::with_capacity(route.rows.len());
    for row in &route.rows {
        let Some(node) = g.node(row.node) else { continue };
        let Some(f) = filter_of(node) else { continue };
        let mut params = node.v.clone();
        if let Some(at) = level_setting(f).filter(|at| *at < params.len()) {
            let level = match g.wires_into(second_in(row.node)).first() {
                // A wire from somewhere that isn't a level of this list leaves the setting be.
                Some(w) => levels.iter().find(|l| l.0 == w.from).map(|l| l.1),
                // Its own input: any level from the one just below it up.
                None => Some(params[at].choice().max(on)),
            };
            if let Some(level) = level {
                params[at] = Value::Choice(level);
            }
        }
        out.push(Layer { id: node.id.0, filter: f.clone(), params, on: node.on });
        on += node.on as usize;
        levels.push((OutRef { node: row.node, output: row.leaves_by.clone() }, on));
    }
    Some(out)
}

/// Where a row is in a channel's list, and the list's end.
fn row_of(r: &Recipe, channel: &OutRef, id: u64) -> Option<(OutRef, usize)> {
    let end = r.end_of(channel)?;
    let at = r.graph().route(end).rows.iter().position(|row| row.node == BoxId(id))?;
    Some((end.clone(), at))
}

/// Wires each row's second input to the level its setting names, as a list counts levels: after
/// a change to the list the number stays and the wire moves, as the choice did when the list was
/// kept as a list. A level that isn't below the row is its own input: no wire.
fn wire_levels(r: &mut Recipe, channel: &OutRef) {
    let Some(end) = r.end_of(channel) else { return };
    let g = r.graph();
    let route = g.route(end);
    let Some(start) = route.start.clone() else { return };
    let mut levels = vec![start];
    let mut changes = Vec::new();
    for row in &route.rows {
        let Some(node) = g.node(row.node) else { continue };
        if let Some(level) = filter_of(node).filter(|f| level_setting(f).is_some()).and_then(|f| f.second_input(&node.v)) {
            let want = (level + 1 < levels.len()).then(|| levels[level].clone());
            if want.as_ref() != g.wires_into(second_in(row.node)).first().map(|w| &w.from) {
                changes.push((second_in(row.node), want));
            }
        }
        if node.on {
            levels.push(OutRef { node: row.node, output: row.leaves_by.clone() });
        }
    }
    if changes.is_empty() {
        return;
    }
    r.edit(|g| {
        // Every wire that goes is taken out before one is put in, so that none is refused as a
        // loop through a wire about to go.
        for (to, _) in &changes {
            g.disconnect(*to, 0);
        }
        for (to, want) in changes {
            if let Some(from) = want {
                let made = g.connect(from, DataKind::Image, to);
                debug_assert!(made.is_ok(), "a wire from a lower row was refused");
            }
        }
    });
}

/// After a change to a row's settings: the row leaves by the output its settings choose (Bragg's
/// and Strain's Output), so the next row, or the channel's end, reads that one.
fn leave_by_choice(r: &mut Recipe, channel: &OutRef, id: BoxId) {
    let Some(end) = r.end_of(channel) else { return };
    let g = r.graph();
    let route = g.route(end);
    let Some(at) = route.rows.iter().position(|row| row.node == id) else { return };
    let Some(node) = g.node(id) else { return };
    let What::Box(def) = &node.what else { return };
    let outs = def.outputs(&node.v, &[]);
    let Some(key) = outs.get(def.default_output(&node.v)).or(outs.first()).map(|o| o.key.clone()) else { return };
    if key == route.rows[at].leaves_by {
        return;
    }
    let out = OutRef { node: id, output: key };
    match route.rows.get(at + 1).map(|next| main_in(g, next.node)) {
        Some(Some(next)) => drop(r.edit(|g| g.connect(out, DataKind::Image, next))),
        Some(None) => {}
        None => r.set_end(channel.clone(), out),
    }
}

impl LayerPanel {
    /// A file's channel names, when it comes on screen. A channel's key is its name as the file
    /// was first seen, and stays that: a list stays with its channel.
    pub(crate) fn know_channels(&mut self, file: u64, names: &[String]) {
        let keys = self.keys.entry(file).or_default();
        if names.len() > keys.len() {
            let all: Vec<String> = keys.iter().chain(&names[keys.len()..]).cloned().collect();
            *keys = channel_keys(&all);
        }
    }

    /// A channel's output of its file's box, from the channel's number. The one place a number
    /// becomes a key. None if the file has no recipe, or the channel no key yet: it has no list.
    fn channel_out(&self, k: (u64, usize)) -> Option<OutRef> {
        let key = self.keys.get(&k.0)?.get(k.1)?;
        Some(OutRef::new(file_box(self.recipes.get(&k.0)?)?, key))
    }

    /// A file's channel keys in its recipe, in the channels' order.
    pub(super) fn channel_keys(&self, file: u64) -> &[String] {
        self.keys.get(&file).map_or(&[], |keys| keys.as_slice())
    }

    /// The image after each switched-on row of a channel's list, the file's own first: where the
    /// list's result and the two sides of a comparison are asked for. None if the channel has no
    /// list.
    pub(super) fn points(&self, k: (u64, usize)) -> Option<Vec<OutRef>> {
        let channel = self.channel_out(k)?;
        let r = self.recipes.get(&k.0)?;
        let g = r.graph();
        let rows = g.route(r.end_of(&channel)?).rows;
        let on = rows.into_iter().filter(|row| g.node(row.node).is_some_and(|n| n.on)).map(|row| OutRef { node: row.node, output: row.leaves_by });
        Some(std::iter::once(channel).chain(on).collect())
    }

    /// For a change: the channel's output, with the file's recipe, the channel's key and its
    /// list made if they weren't there. A channel whose name isn't known is keyed by its place.
    fn open_list(&mut self, k: (u64, usize)) -> Option<OutRef> {
        let keys = self.keys.entry(k.0).or_default();
        if keys.len() <= k.1 {
            let mut names = keys.clone();
            names.resize(k.1 + 1, String::new());
            *keys = channel_keys(&names);
        }
        let r = self.recipes.entry(k.0).or_insert_with(new_recipe);
        if file_box(r).is_none() {
            r.edit(|g| g.add(Node::new(What::File(FileSpec::Follow), Vec::new())));
        }
        let channel = self.channel_out(k)?;
        let r = self.recipes.get_mut(&k.0)?;
        if r.end_of(&channel).is_none() {
            r.set_end(channel.clone(), channel.clone());
        }
        Some(channel)
    }

    /// The list of a file's channel, or None if it has none. Read from the file's recipe the
    /// first time and after each change to the recipe; otherwise the one read last.
    pub(crate) fn stack(&self, k: (u64, usize)) -> Option<Arc<Stack>> {
        let r = self.recipes.get(&k.0)?;
        if let Some(kept) = self.kept.borrow().get(&k).filter(|kept| kept.stamp == r.stamp()) {
            return kept.stack.clone();
        }
        let stack = self.channel_out(k).and_then(|channel| list_of(r, &channel)).map(|layers| Arc::new(Stack { layers }));
        self.kept.borrow_mut().insert(k, Kept { stamp: r.stamp(), stack: stack.clone() });
        stack
    }

    /// The list of a file's channel, empty if it has none.
    pub(crate) fn list(&self, k: (u64, usize)) -> Arc<Stack> {
        self.stack(k).unwrap_or_else(|| self.no_rows.clone())
    }

    /// A change to a channel's list, made to the graph. Each row's "With", "Apply to" or "Patches
    /// from" keeps its number through the change, as it did when the list was kept as a list.
    fn change_list(&mut self, k: (u64, usize), change: impl FnOnce(&mut Recipe, &OutRef)) {
        let Some(channel) = self.open_list(k) else { return };
        let Some(r) = self.recipes.get_mut(&k.0) else { return };
        // The number each wire stands for now, into its box's settings: that is what is kept.
        for l in list_of(r, &channel).unwrap_or_default() {
            let Some(at) = level_setting(&l.filter) else { continue };
            if r.graph().node(BoxId(l.id)).is_some_and(|n| n.v.get(at) != l.params.get(at)) {
                r.edit(|g| g.set(BoxId(l.id), l.params));
            }
        }
        change(r, &channel);
        wire_levels(r, &channel);
    }

    /// Gives a channel an empty list if it has none.
    pub(crate) fn begin_list(&mut self, k: (u64, usize)) {
        self.open_list(k);
    }

    /// Adds a row at the end of a channel's list. Gives its number.
    pub(crate) fn add_row(&mut self, k: (u64, usize), l: Layer) -> u64 {
        self.insert_row(k, l, usize::MAX)
    }

    /// Adds a row at place `at` of a channel's list (0 is the first applied), or at the end if
    /// the list is shorter. Gives its number.
    pub(crate) fn insert_row(&mut self, k: (u64, usize), l: Layer, at: usize) -> u64 {
        let id = l.id;
        self.change_list(k, |r, channel| {
            let Some(end) = r.end_of(channel).cloned() else { return };
            let end = r.edit(|g| g.add_chain(end, std::slice::from_ref(&l)));
            r.set_end(channel.clone(), end.clone());
            let rows = r.graph().route(&end).rows.len();
            r.move_row(&end, rows.saturating_sub(1), at);
        });
        id
    }

    pub(crate) fn remove_row(&mut self, k: (u64, usize), id: u64) {
        self.change_list(k, |r, channel| {
            if row_of(r, channel, id).is_some() {
                r.remove(BoxId(id));
            }
        });
    }

    /// Moves a row so that it ends up at place `to` of its list.
    pub(crate) fn move_row(&mut self, k: (u64, usize), id: u64, to: usize) {
        self.change_list(k, |r, channel| {
            if let Some((end, at)) = row_of(r, channel, id) {
                r.move_row(&end, at, to);
            }
        });
    }

    /// Switches a row on or off.
    pub(crate) fn switch_row(&mut self, k: (u64, usize), id: u64, on: bool) {
        self.change_list(k, |r, channel| {
            if row_of(r, channel, id).is_some() {
                r.edit(|g| g.set_on(BoxId(id), on));
            }
        });
    }

    /// Changes a row's settings. A changed "With", "Apply to" or "Patches from" moves its wire,
    /// and a changed Output the wire the row leaves by.
    pub(crate) fn set_params(&mut self, k: (u64, usize), id: u64, params: Params) {
        self.change_list(k, |r, channel| {
            if row_of(r, channel, id).is_some() {
                r.edit(|g| g.set(BoxId(id), params));
                leave_by_choice(r, channel, BoxId(id));
            }
        });
    }

    /// Changes one of a row's settings.
    pub(crate) fn set_param(&mut self, k: (u64, usize), id: u64, setting: usize, value: Value) {
        let Some(mut params) = self.stack(k).and_then(|st| st.layers.iter().find(|l| l.id == id).map(|l| l.params.clone())) else { return };
        if setting < params.len() {
            params[setting] = value;
            self.set_params(k, id, params);
        }
    }

    /// Removes every row of a channel's list. Only the scripted checks do, so far.
    #[cfg_attr(not(any(test, feature = "dev")), allow(dead_code))]
    pub(crate) fn clear_rows(&mut self, k: (u64, usize)) {
        self.replace_list(k, Vec::new());
    }

    /// Puts `layers` in the place of a channel's whole list: its boxes go, and the layers become
    /// a new line of boxes with the layers' numbers.
    pub(crate) fn replace_list(&mut self, k: (u64, usize), layers: Vec<Layer>) {
        self.change_list(k, |r, channel| {
            let Some(end) = r.end_of(channel) else { return };
            for row in r.graph().route(end).rows {
                r.remove(row.node);
            }
            let end = r.edit(|g| g.add_chain(channel.clone(), &layers));
            r.set_end(channel.clone(), end);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsb_engine::lattice::LatticeKind;
    use fsb_engine::layers::bragg;

    fn panel() -> LayerPanel {
        LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default())
    }

    fn layer(p: &LayerPanel, id: &str) -> Layer {
        let info = ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() };
        Layer::new(p.reg.get(id).unwrap(), &info)
    }

    /// A layer with the setting labelled `label` set.
    fn layer_with(p: &LayerPanel, id: &str, label: &str, value: Value) -> Layer {
        let mut l = layer(p, id);
        let at = setting(&l, label);
        l.params[at] = value;
        l
    }

    fn setting(l: &Layer, label: &str) -> usize {
        l.filter.params(&ImageInfo::default()).iter().position(|d| d.label == label).unwrap()
    }

    /// Everything a list says: each row's number, filter, settings, and whether it is on.
    fn said(layers: &[Layer]) -> Vec<(u64, &'static str, String, bool)> {
        layers.iter().map(|l| (l.id, l.filter.id(), format!("{:?}", l.params), l.on)).collect()
    }

    /// The channel's list is `want`, and its boxes are wired as that list's would be.
    fn check(p: &LayerPanel, k: (u64, usize), want: &[Layer], after: &str) {
        assert_eq!(said(&p.list(k).layers), said(want), "{after}");
        let r = &p.recipes[&k.0];
        let channel = p.channel_out(k).unwrap();
        let (mut g, file) = Graph::of_file(FileSpec::Follow);
        let end = g.add_chain(OutRef::new(file, &channel.output), want);
        assert_eq!(r.graph().fingerprint_of(r.end_of(&channel).unwrap()), g.fingerprint_of(&end), "{after}: the wires");
    }

    /// What a row's second input is wired to: the box's number, or 0 for the file's.
    fn second_from(p: &LayerPanel, k: (u64, usize), id: u64) -> Option<u64> {
        let r = &p.recipes[&k.0];
        let file = file_box(r).unwrap();
        r.graph().wires_into(second_in(BoxId(id))).first().map(|w| if w.from.node == file { 0 } else { w.from.node.0 })
    }

    /// Gaussian, Median, a Blend with Gaussian's result, Flatten switched off, a Mask applied to
    /// the original, a Patch-PCA with its patches from Median's result, a Blend with its own input.
    fn seven(p: &LayerPanel) -> Vec<Layer> {
        let mut flatten = layer(p, "flatten");
        flatten.on = false;
        let mut mask = layer_with(p, "mask", "Apply to", Value::Choice(0));
        let strength = setting(&mask, "Strength");
        mask.params[strength] = Value::Num(0.25);
        let mut gaussian = layer(p, "gaussian");
        gaussian.params[0] = Value::Num(3.0);
        vec![
            gaussian,
            layer(p, "median"),
            layer_with(p, "blend", "With", Value::Choice(1)),
            flatten,
            mask,
            layer_with(p, "patch_pca", "Patches from", Value::Choice(2)),
            layer_with(p, "blend", "With", Value::Choice(9)),
        ]
    }

    #[test]
    fn a_list_read_back_from_the_graph_is_the_list_put_in() {
        let mut p = panel();
        let k = (1, 0);
        assert!(p.stack(k).is_none() && p.list(k).layers.is_empty());
        let layers = seven(&p);
        p.replace_list(k, layers.clone());
        check(&p, k, &layers, "put in whole");
        // Each "With" is a wire: to Gaussian's box, to the file's, to Median's, and none.
        let from: Vec<Option<u64>> = [2, 4, 5, 6].iter().map(|i| second_from(&p, k, layers[*i].id)).collect();
        assert_eq!(from, [Some(layers[0].id), Some(0), Some(layers[1].id), None]);
        // Put in a row at a time, it is the same list.
        let mut q = panel();
        for l in &layers {
            assert_eq!(q.add_row(k, l.clone()), l.id);
        }
        check(&q, k, &layers, "put in row by row");
        // The setting says what the wire says, whatever the box's own settings hold.
        let blend = BoxId(layers[2].id);
        let r = p.recipes.get_mut(&1).unwrap();
        r.edit(|g| g.connect(OutRef::new(BoxId(layers[1].id), FilterBox::RESULT), DataKind::Image, second_in(blend)).unwrap());
        assert_eq!(r.graph().node(blend).unwrap().v[0], Value::Choice(1));
        assert_eq!(p.list(k).layers[2].params[0], Value::Choice(2));
        p.recipes.get_mut(&1).unwrap().edit(|g| g.disconnect(second_in(blend), 0));
        assert_eq!(p.list(k).layers[2].params[0], Value::Choice(2), "no wire: its own input, two rows up");
    }

    #[test]
    fn each_change_gives_the_list_the_same_change_to_a_list_gives() {
        let mut p = panel();
        let k = (7, 0);
        let mut m = Stack::default();
        for l in seven(&p) {
            m.add(l.clone());
            p.add_row(k, l);
        }
        check(&p, k, &m.layers, "rows added");
        let ids: Vec<u64> = m.layers.iter().map(|l| l.id).collect();
        let (gaussian, median, blend, mask, pca) = (ids[0], ids[1], ids[2], ids[4], ids[5]);

        // A lower row switched off: each number stays, and now names another level. The Blend's is
        // its own input; Patch-PCA's is the Blend's result.
        m.set_on(gaussian, false);
        p.switch_row(k, gaussian, false);
        check(&p, k, &m.layers, "a lower row off");
        assert_eq!((second_from(&p, k, blend), second_from(&p, k, pca)), (None, Some(blend)));
        m.set_on(gaussian, true);
        p.switch_row(k, gaussian, true);
        check(&p, k, &m.layers, "and on again");
        assert_eq!((second_from(&p, k, blend), second_from(&p, k, pca)), (Some(gaussian), Some(median)));

        // A row moved below what it read, to the top, past the end, and back.
        for (id, to) in [(blend, 0), (blend, 3), (gaussian, 6), (pca, 1), (gaussian, 99), (median, 0), (gaussian, 0), (median, 1)] {
            m.move_to(id, to);
            p.move_row(k, id, to);
            check(&p, k, &m.layers, &format!("row {id} moved to {to}"));
        }

        // The row a "With" reads removed, a row put in below it, and one past the end.
        m.remove(gaussian);
        p.remove_row(k, gaussian);
        check(&p, k, &m.layers, "a row removed");
        let (sobel, last) = (layer(&p, "sobel"), layer(&p, "gaussian"));
        m.layers.insert(1, sobel.clone());
        assert_eq!(p.insert_row(k, sobel.clone(), 1), sobel.id);
        check(&p, k, &m.layers, "a row put in");
        m.layers.push(last.clone());
        p.insert_row(k, last, 99);
        check(&p, k, &m.layers, "a row put in past the end");

        // Settings: one, a "With" (the wire moves), and a row's whole set.
        let at = m.index(blend).unwrap();
        m.layers[at].params[1] = Value::Num(0.75);
        p.set_param(k, blend, 1, Value::Num(0.75));
        m.layers[at].params[0] = Value::Choice(0);
        p.set_param(k, blend, 0, Value::Choice(0));
        check(&p, k, &m.layers, "a With changed");
        assert_eq!(second_from(&p, k, blend), Some(0));
        let at = m.index(mask).unwrap();
        m.layers[at].params[0] = Value::Choice(2);
        m.layers[at].params[2] = Value::Num(11.0);
        p.set_params(k, mask, m.layers[at].params.clone());
        check(&p, k, &m.layers, "a row's settings changed");
        // A row that isn't in the list changes nothing.
        p.remove_row(k, 0);
        p.switch_row(k, gaussian, false);
        p.set_param(k, gaussian, 0, Value::Num(1.0));
        p.move_row(k, gaussian, 0);
        check(&p, k, &m.layers, "rows that aren't there");

        // A row with a choice of outputs leaves by the one chosen.
        let mut lattice = layer(&p, "bragg");
        lattice.params[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true)]);
        let bragg_id = lattice.id;
        m.layers.insert(2, lattice.clone());
        p.insert_row(k, lattice, 2);
        for (output, key) in [(bragg::OUTPUT_REST, "rest"), (0, FilterBox::RESULT)] {
            let at = m.index(bragg_id).unwrap();
            m.layers[at].params[bragg::OUTPUT] = Value::Choice(output);
            p.set_param(k, bragg_id, bragg::OUTPUT, Value::Choice(output));
            check(&p, k, &m.layers, "an Output chosen");
            let next = BoxId(m.layers[at + 1].id);
            assert_eq!(p.recipes[&k.0].graph().wires_into(main_in(p.recipes[&k.0].graph(), next).unwrap())[0].from, OutRef::new(BoxId(bragg_id), key));
        }
        m.move_to(bragg_id, 99);
        p.move_row(k, bragg_id, 99);
        m.layers.last_mut().unwrap().params[bragg::OUTPUT] = Value::Choice(bragg::OUTPUT_REST);
        p.set_param(k, bragg_id, bragg::OUTPUT, Value::Choice(bragg::OUTPUT_REST));
        check(&p, k, &m.layers, "the last row's Output chosen");
        assert_eq!(p.recipes[&k.0].ends()[0].out, OutRef::new(BoxId(bragg_id), "rest"));

        // The whole list replaced, by one that keeps some rows; then cleared.
        let mut other: Vec<Layer> = m.layers.iter().rev().step_by(2).cloned().collect();
        other.push(layer_with(&p, "blend", "With", Value::Choice(1)));
        p.replace_list(k, other.clone());
        check(&p, k, &other, "replaced");
        p.clear_rows(k);
        check(&p, k, &[], "cleared");
        // Cleared, the channel still has a list, an empty one; nothing but the file's box is left.
        assert!(p.stack(k).is_some());
        assert_eq!((p.recipes[&k.0].graph().nodes().len(), p.recipes[&k.0].graph().wires().len()), (1, 0));
    }

    #[test]
    fn two_channels_of_a_file_keep_separate_lists_in_one_recipe() {
        let mut p = panel();
        p.know_channels(1, &["HAADF".to_string(), "BF".to_string(), "BF".to_string()]);
        let (a, b) = (seven(&p), vec![layer(&p, "sobel"), layer_with(&p, "blend", "With", Value::Choice(0))]);
        p.replace_list((1, 0), a.clone());
        for l in &b {
            p.add_row((1, 2), l.clone());
        }
        p.add_row((2, 0), layer(&p, "median"));
        check(&p, (1, 0), &a, "the first channel");
        check(&p, (1, 2), &b, "the third channel");
        assert!(p.stack((1, 1)).is_none(), "a channel with no filters has no list");
        // One recipe for the file, with one file box; a channel's key is its name.
        assert_eq!(p.recipes.len(), 2);
        let r = &p.recipes[&1];
        assert_eq!(r.graph().nodes().iter().filter(|n| matches!(n.what, What::File(FileSpec::Follow))).count(), 1);
        assert_eq!(r.graph().nodes().len(), 1 + a.len() + b.len());
        let keys: Vec<&str> = r.ends().iter().map(|e| e.channel.output.as_str()).collect();
        assert_eq!(keys, ["HAADF", "BF 2"]);
        // A change to one channel's list leaves the other's as it was.
        p.remove_row((1, 2), b[0].id);
        p.switch_row((1, 0), a[1].id, false);
        let mut a2 = a.clone();
        a2[1].on = false;
        check(&p, (1, 0), &a2, "the first channel, changed");
        check(&p, (1, 2), &b[1..], "the third channel, a row gone");
        // A row is removed only from the list it is in.
        p.remove_row((1, 2), a[0].id);
        check(&p, (1, 0), &a2, "the first channel, after a row of it was asked of the third");
        // The keys given stay when the file is seen again with other names.
        p.know_channels(1, &["DF4".to_string()]);
        check(&p, (1, 0), &a2, "the first channel, the file seen again");
        // A file never seen has its channels keyed by their place.
        assert_eq!(p.recipes[&2].ends()[0].channel.output, "Channel 1");
    }

    #[test]
    fn reading_a_list_twice_without_a_change_makes_nothing_new() {
        let mut p = panel();
        let (k, other) = ((1, 0), (1, 1));
        let layers = seven(&p);
        p.replace_list(k, layers.clone());
        let stamp = p.recipes[&1].stamp();
        let (first, second) = (p.list(k), p.list(k));
        assert!(Arc::ptr_eq(&first, &second) && Arc::ptr_eq(&first, &p.stack(k).unwrap()));
        assert_eq!(p.current_layers(1, 0).iter().map(|l| l.id).collect::<Vec<_>>(), layers.iter().map(|l| l.id).collect::<Vec<_>>());
        assert!(p.stack(other).is_none() && p.stack((2, 0)).is_none());
        // Reading changed nothing in the recipe: no new boxes, the same stamp.
        assert_eq!((p.recipes[&1].stamp(), p.recipes[&1].graph().nodes().len(), p.recipes.len()), (stamp, 1 + layers.len(), 1));
        // After a change the list is read again, with the same numbers for its rows.
        p.switch_row(k, layers[0].id, false);
        let third = p.list(k);
        assert!(!Arc::ptr_eq(&first, &third) && !third.layers[0].on && first.layers[0].on);
        assert_eq!(third.layers.iter().map(|l| l.id).collect::<Vec<_>>(), layers.iter().map(|l| l.id).collect::<Vec<_>>());
        assert!(Arc::ptr_eq(&third, &p.list(k)));
        // A change made to the recipe itself is seen too: the kept list goes by the recipe's stamp.
        p.recipes.get_mut(&1).unwrap().edit(|g| g.set_on(BoxId(layers[1].id), false));
        assert!(!p.list(k).layers[1].on);
    }
}
