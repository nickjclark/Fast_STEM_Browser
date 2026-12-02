//! A file's filters as a graph. Each file has one recipe: a file box, and for each channel that
//! has filters a line of boxes from that channel's output, ending at the channel's end. A
//! channel's rows are read from the graph here, box by box along the route back from its end,
//! and every change to a list is made to the graph here.

use std::sync::Arc;

use fsb_engine::graph::{BoxId, DataKind, FileSpec, Graph, Node, OutRef, Recipe, What, channel_keys};
use fsb_engine::layers::{Filter, Layer, Params, Value};

use super::LayerPanel;

/// A row of a channel's list, as its box in the graph has it.
#[derive(Clone)]
pub(crate) struct Row {
    /// The box's number.
    pub id: u64,
    pub filter: Arc<dyn Filter>,
    /// The box's settings. A "With", "Apply to" or "Patches from" among them is not what the row
    /// reads: the wire into its second input is ([`Row::with`]).
    pub params: Params,
    pub on: bool,
    /// Where the wire into its second input comes from. None: the filter reads its own input.
    pub with: Option<OutRef>,
}

/// A recipe for one file: only its file box, which reads the file the recipe belongs to.
fn new_recipe() -> Recipe {
    Recipe::new(Graph::of_file(FileSpec::Follow).0)
}

fn file_box(r: &Recipe) -> Option<BoxId> {
    r.graph().nodes().iter().find(|n| matches!(n.what, What::File(_))).map(|n| n.id)
}

/// The rows of the list ending at `end`, bottom first.
fn rows_to(g: &Graph, end: &OutRef) -> Vec<Row> {
    let mut out = Vec::new();
    for row in g.route(end).rows {
        let Some(node) = g.node(row.node) else { continue };
        let What::Box(def) = &node.what else { continue };
        let Some(filter) = def.as_filter() else { continue };
        let with = g.second_in(row.node).and_then(|i| g.wires_into(i).first().map(|w| w.from.clone()));
        out.push(Row { id: node.id.0, filter: filter.clone(), params: node.v.clone(), on: node.on, with });
    }
    out
}

/// Where a row is in a channel's list, and the list's end.
fn row_of(r: &Recipe, channel: &OutRef, id: u64) -> Option<(OutRef, usize)> {
    let end = r.end_of(channel)?;
    let at = r.graph().route(end).rows.iter().position(|row| row.node == BoxId(id))?;
    Some((end.clone(), at))
}

/// After a change to a row's settings: the row leaves by the output its settings choose
/// ([`Graph::leave_by_choice`]), so the next row, or the channel's end, reads that one.
fn leave_by_choice(r: &mut Recipe, channel: &OutRef, id: BoxId) {
    let Some(end) = r.end_of(channel).cloned() else { return };
    if let Some(out) = r.edit(|g| g.leave_by_choice(&end, id)) {
        r.set_end(channel.clone(), out);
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

    /// What a save of a file's channel works on: the file's graph and the end of the channel's
    /// list (with no list, a graph of the file alone and the channel itself), and the keys of
    /// the file's channels. `names` are the file's channel names, for a file with no keys yet.
    pub(crate) fn for_saving(&self, k: (u64, usize), names: &[String]) -> (Arc<Graph>, OutRef, Vec<String>) {
        let known = self.channel_keys(k.0);
        let keys = if known.len() > k.1 { known.to_vec() } else { fsb_engine::graph::keys_for(names, k.1 + 1) };
        if let Some((r, channel)) = self.recipes.get(&k.0).zip(self.channel_out(k)) {
            let out = r.end_of(&channel).cloned().unwrap_or(channel);
            return (Arc::new(r.graph().clone()), out, keys);
        }
        let (g, out) = Graph::of_list(FileSpec::Follow, &keys[k.1], &[]);
        (Arc::new(g), out, keys)
    }

    /// A file's channel keys in its recipe, in the channels' order.
    pub(super) fn channel_keys(&self, file: u64) -> &[String] {
        self.keys.get(&file).map_or(&[], |keys| keys.as_slice())
    }

    /// The image after each switched-on row of a channel's list, the file's own first: where the
    /// list's result and the two sides of a comparison are asked for. None if the channel has no
    /// list.
    pub(crate) fn points(&self, k: (u64, usize)) -> Option<Vec<OutRef>> {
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

    /// The end of a channel's list, with its file's recipe. None if the channel has no list.
    fn end(&self, k: (u64, usize)) -> Option<(&Recipe, &OutRef)> {
        let r = self.recipes.get(&k.0)?;
        Some((r, r.end_of(&self.channel_out(k)?)?))
    }

    /// The channel has a list, if only an empty one.
    pub(crate) fn has_list(&self, k: (u64, usize)) -> bool {
        self.end(k).is_some()
    }

    /// The rows of a channel's list, bottom first, read from its file's graph. Empty if it has no
    /// list.
    pub(crate) fn rows(&self, k: (u64, usize)) -> Vec<Row> {
        self.end(k).map_or_else(Vec::new, |(r, end)| rows_to(r.graph(), end))
    }

    /// One row of a channel's list, by its box's number.
    pub(crate) fn row(&self, k: (u64, usize), id: u64) -> Option<Row> {
        self.rows(k).into_iter().find(|l| l.id == id)
    }

    /// A channel's list as layers ([`Graph::list`]): what undo, Keep filters and a saved list
    /// carry, and what [`LayerPanel::replace_list`] makes boxes of again. Empty if it has no list.
    pub(crate) fn as_layers(&self, k: (u64, usize)) -> Vec<Layer> {
        self.end(k).map_or_else(Vec::new, |(r, end)| r.graph().list(end))
    }

    /// What a row's "With", "Apply to" or "Patches from" can read, bottom first: the file's own
    /// image, then the result of each row below it. The last is the row's own input, which it
    /// reads with no wire.
    pub(crate) fn with_choices(&self, k: (u64, usize), id: u64) -> Vec<(String, OutRef)> {
        let Some((r, end)) = self.end(k) else { return Vec::new() };
        let g = r.graph();
        let route = g.route(end);
        let mut out: Vec<(String, OutRef)> = route.start.iter().map(|s| ("Original".to_string(), s.clone())).collect();
        for row in route.rows.iter().take_while(|row| row.node != BoxId(id)) {
            let Some(n) = g.node(row.node) else { continue };
            let What::Box(def) = &n.what else { continue };
            let off = if n.on { "" } else { " (off)" };
            out.push((format!("After {}{off}", def.name()), OutRef { node: row.node, output: row.leaves_by.clone() }));
        }
        if let Some(last) = out.last_mut() {
            last.0 += " (this filter's input)";
        }
        out
    }

    /// Sets what a row's "With", "Apply to" or "Patches from" reads: a wire from `from` into its
    /// second input, or with None no wire, so that it reads its own input. The wire stays on the
    /// box it comes from when rows are moved or switched off.
    pub(crate) fn set_with(&mut self, k: (u64, usize), id: u64, from: Option<OutRef>) {
        self.change_list(k, |r, channel| {
            let Some(to) = row_of(r, channel, id).and_then(|_| r.graph().second_in(BoxId(id))) else { return };
            r.edit(|g| match from {
                Some(from) => drop(g.connect(from, DataKind::Image, to)),
                None => g.disconnect(to, 0),
            });
        });
    }

    /// A change to a channel's list, made to the graph.
    fn change_list(&mut self, k: (u64, usize), change: impl FnOnce(&mut Recipe, &OutRef)) {
        let Some(channel) = self.open_list(k) else { return };
        let Some(r) = self.recipes.get_mut(&k.0) else { return };
        change(r, &channel);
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
    /// the list is shorter. Gives its number. A "With", "Apply to" or "Patches from" in its
    /// settings names the level below its place that its wire comes from, as in a list of layers.
    pub(crate) fn insert_row(&mut self, k: (u64, usize), l: Layer, at: usize) -> u64 {
        let id = l.id;
        let level = l.filter.second_input(&l.params);
        self.change_list(k, |r, channel| {
            let Some(end) = r.end_of(channel).cloned() else { return };
            let end = r.edit(|g| g.add_chain(end, std::slice::from_ref(&l)));
            r.set_end(channel.clone(), end.clone());
            let rows = r.graph().route(&end).rows.len();
            r.move_row(&end, rows.saturating_sub(1), at);
            if let (Some(level), Some(end)) = (level, r.end_of(channel).cloned()) {
                r.edit(|g| g.wire_level(&end, BoxId(id), level));
            }
        });
        id
    }

    /// Removes a row. A "With", "Apply to" or "Patches from" that read it goes with it: that
    /// filter reads its own input.
    pub(crate) fn remove_row(&mut self, k: (u64, usize), id: u64) {
        self.open_rows.forget(id);
        self.change_list(k, |r, channel| {
            if row_of(r, channel, id).is_none() {
                return;
            }
            let g = r.graph();
            let reading: Vec<_> = g.wires().iter().filter(|w| w.from.node == BoxId(id) && g.second_in(w.to.node) == Some(w.to)).map(|w| w.to).collect();
            r.edit(|g| reading.into_iter().for_each(|to| g.disconnect(to, 0)));
            r.remove(BoxId(id));
        });
    }

    /// Moves a row so that it ends up at place `to` of its list. A "With" that the move would
    /// make read from above its own row goes: that filter reads its own input.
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

    /// Changes a row's settings. A changed Output moves the wire the row leaves by.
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
        let Some(mut params) = self.row(k, id).map(|l| l.params) else { return };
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
    use fsb_engine::graph::{FilterBox, InRef};
    use fsb_engine::lattice::LatticeKind;
    use fsb_engine::layers::{ImageInfo, bragg};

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
        assert_eq!(said(&p.as_layers(k)), said(want), "{after}");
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
        r.graph().wires_into(InRef { node: BoxId(id), input: FilterBox::SECOND }).first().map(|w| if w.from.node == file { 0 } else { w.from.node.0 })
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
        assert!(!p.has_list(k) && p.rows(k).is_empty());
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
        // The rows are the boxes, in order, each with where its wire comes from.
        let rows = p.rows(k);
        assert_eq!(rows.iter().map(|r| r.id).collect::<Vec<_>>(), layers.iter().map(|l| l.id).collect::<Vec<_>>());
        assert_eq!(rows[2].with, Some(OutRef::new(BoxId(layers[0].id), FilterBox::RESULT)));
        assert_eq!(rows[6].with, None);
    }

    #[test]
    fn a_with_stays_on_its_box_when_rows_move_switch_off_or_go() {
        let mut p = panel();
        let k = (7, 0);
        let layers = seven(&p);
        p.replace_list(k, layers.clone());
        let ids: Vec<u64> = layers.iter().map(|l| l.id).collect();
        let (gaussian, median, blend, pca) = (ids[0], ids[1], ids[2], ids[5]);
        // A lower row switched off, a row put in below, rows moved: each wire stays where it was.
        p.switch_row(k, gaussian, false);
        let sobel = layer(&p, "sobel");
        p.insert_row(k, sobel.clone(), 1);
        p.move_row(k, median, 0);
        assert_eq!((second_from(&p, k, blend), second_from(&p, k, pca)), (Some(gaussian), Some(median)));
        // Moved below the row it reads, a "With" would read from above: its wire goes.
        p.move_row(k, blend, 0);
        assert_eq!(second_from(&p, k, blend), None);
        // A row removed takes the wires from it with it; the others stay.
        p.remove_row(k, median);
        assert_eq!(second_from(&p, k, pca), None);
        assert!(p.rows(k).iter().all(|r| r.id != median));
        // Chosen in the list: a wire from that row, or none for the row's own input.
        let choices = p.with_choices(k, pca);
        let after_sobel = choices.iter().find(|c| c.1.node == BoxId(sobel.id)).unwrap().1.clone();
        p.set_with(k, pca, Some(after_sobel));
        assert_eq!(second_from(&p, k, pca), Some(sobel.id));
        p.set_with(k, pca, None);
        assert_eq!(second_from(&p, k, pca), None);
    }

    #[test]
    fn a_row_with_a_choice_of_outputs_leaves_by_the_one_chosen() {
        let mut p = panel();
        let k = (3, 0);
        p.replace_list(k, vec![layer(&p, "gaussian"), layer(&p, "median")]);
        let mut lattice = layer(&p, "bragg");
        lattice.params[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true)]);
        let bragg_id = lattice.id;
        p.insert_row(k, lattice, 1);
        let next = BoxId(p.rows(k)[2].id);
        for (output, key) in [(bragg::OUTPUT_REST, "rest"), (0, FilterBox::RESULT)] {
            p.set_param(k, bragg_id, bragg::OUTPUT, Value::Choice(output));
            let g = p.recipes[&k.0].graph();
            assert_eq!(g.wires_into(g.main_in(next).unwrap())[0].from, OutRef::new(BoxId(bragg_id), key));
        }
        p.move_row(k, bragg_id, 99);
        p.set_param(k, bragg_id, bragg::OUTPUT, Value::Choice(bragg::OUTPUT_REST));
        assert_eq!(p.recipes[&k.0].ends()[0].out, OutRef::new(BoxId(bragg_id), "rest"));
        // Cleared, the channel still has a list, an empty one; nothing but the file's box is left.
        p.clear_rows(k);
        assert!(p.has_list(k) && p.rows(k).is_empty());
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
        assert!(!p.has_list((1, 1)), "a channel with no filters has no list");
        // One recipe for the file, with one file box; a channel's key is its name.
        assert_eq!(p.recipes.len(), 2);
        let r = &p.recipes[&1];
        assert_eq!(r.graph().nodes().iter().filter(|n| matches!(n.what, What::File(FileSpec::Follow))).count(), 1);
        assert_eq!(r.graph().nodes().len(), 1 + a.len() + b.len());
        let keys: Vec<&str> = r.ends().iter().map(|e| e.channel.output.as_str()).collect();
        assert_eq!(keys, ["HAADF", "BF 2"]);
        // A change to one channel's list leaves the other's as it was.
        p.remove_row((1, 2), b[0].id);
        p.switch_row((1, 0), a[6].id, false);
        let mut a2 = a.clone();
        a2[6].on = false;
        check(&p, (1, 0), &a2, "the first channel, changed");
        assert_eq!(said(&p.as_layers((1, 2))), said(&b[1..]), "the third channel, a row gone");
        // Its Blend still reads the original, by a wire, now that the original is its input too.
        assert_eq!(second_from(&p, (1, 2), b[1].id), Some(0));
        // A row is removed only from the list it is in.
        p.remove_row((1, 2), a[0].id);
        check(&p, (1, 0), &a2, "the first channel, after a row of it was asked of the third");
        // The keys given stay when the file is seen again with other names.
        p.know_channels(1, &["DF4".to_string()]);
        check(&p, (1, 0), &a2, "the first channel, the file seen again");
        // A file never seen has its channels keyed by their place.
        assert_eq!(p.recipes[&2].ends()[0].channel.output, "Channel 1");
    }
}
