//! The menu of boxes on the canvas: from the strip's Add button, from a right click on empty
//! canvas, and from a wire let go on empty canvas (only the boxes that take what the wire
//! carries). What is chosen is added as the list's Add does, or where it was asked for.

use std::sync::Arc;

use eframe::egui;
use fsb_engine::graph::{BoxDef, DataKind, Feed, Node, OutRef, OutputDef, Shape, Values, What};

use super::canvas::{AddMenu, pos_for_input};
use super::recipes::takes_in;
use super::{add_label, filter_ui};
use super::around::{Around, Event};
use super::LayerPanel;

type Shapes = [(OutRef, OutputDef, Shape)];

/// A box in the menu, and whether it can be chosen.
type Entry = (Arc<dyn BoxDef>, bool);

fn label(d: &Arc<dyn BoxDef>) -> String {
    d.as_filter().map_or_else(|| d.name().to_string(), |f| add_label(f.as_ref()))
}

/// The search line and the boxes under their groups, or those the search finds with the best
/// first (Enter chooses it). Gives the box chosen.
fn contents(ui: &mut egui::Ui, search: &mut String, fresh: &mut bool, entries: &[Entry], file: &mut bool) -> Option<Arc<dyn BoxDef>> {
    ui.set_min_width(190.0);
    let line = ui.add(egui::TextEdit::singleline(search).hint_text("Search").desired_width(180.0));
    crate::dev::note_rect("add_search", line.rect);
    if std::mem::take(fresh) {
        line.request_focus();
    }
    let q = search.trim().to_lowercase();
    let mut chosen = None;
    if q.is_empty() || "add file".contains(&q) {
        let item = ui.button("Add file");
        crate::dev::note_rect("add_menu_file", item.rect);
        if item.clicked() {
            *file = true;
            ui.close();
        }
    }
    if q.is_empty() {
        let mut groups: Vec<&str> = Vec::new();
        for (d, _) in entries {
            if !groups.contains(&d.group()) {
                groups.push(d.group());
            }
        }
        for group in groups {
            let heading = ui.menu_button(group, |ui| {
                for (d, on) in entries.iter().filter(|e| e.0.group() == group) {
                    let item = ui.add_enabled(*on, egui::Button::new(label(d)));
                    crate::dev::note_rect(format_args!("add_menu_{}", d.id()), item.rect);
                    if item.clicked() {
                        chosen = Some(d.clone());
                        ui.close();
                    }
                }
            });
            crate::dev::note_rect(format_args!("add_group_{group}"), heading.response.rect);
        }
    } else {
        let by_name = |d: &Arc<dyn BoxDef>| d.name().to_lowercase().contains(&q);
        let mut hits: Vec<&Entry> = entries.iter().filter(|e| e.1 && by_name(&e.0)).collect();
        hits.extend(entries.iter().filter(|e| e.1 && !by_name(&e.0) && e.0.group().to_lowercase().contains(&q)));
        if hits.is_empty() {
            ui.label("No box");
        }
        for (i, (d, _)) in hits.iter().enumerate() {
            let item = ui.add(egui::Button::new(label(d)).selected(i == 0).shortcut_text(d.group()));
            crate::dev::note_rect(format_args!("add_hit_{}", d.id()), item.rect);
            if item.clicked() {
                chosen = Some(d.clone());
                ui.close();
            }
        }
        if line.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            chosen = chosen.or_else(|| hits.first().map(|e| e.0.clone()));
        }
    }
    chosen
}

impl LayerPanel {
    /// Every box with whether the menu lets it be chosen ([`offered`]). Without a wire, only the
    /// boxes that take something the line of the selected box (or of the list on screen) has an
    /// output of.
    pub(super) fn menu_entries(&self, shapes: &Shapes, from: Option<&OutRef>, on_line: bool) -> Vec<Entry> {
        let image = self.source.as_ref().map(|s| Shape::Image { info: s.info.clone(), frames: 1, values: Values::counts() });
        let wire = from.map(|o| shapes.iter().find(|s| s.0 == *o).map(|s| &s.2));
        let line = self.source.as_ref().filter(|_| on_line).and_then(|s| {
            let k = (s.id.0, s.id.1);
            Some((self.recipes.get(&k.0)?.graph(), self.add_end(k)?))
        });
        let reach = |kind: DataKind| match &line {
            Some((g, end)) => g.nearest(end, kind, shapes).is_some(),
            None => shapes.iter().any(|s| s.1.kind == kind),
        };
        offered(&self.boxes.defs, wire, image.as_ref(), &reach)
    }

    /// The menu opened by the strip's Add button. The box chosen goes at the end of the
    /// selected box's line.
    pub(super) fn strip_menu(&mut self, env: &Around, add: &egui::Response, shapes: &Shapes) {
        let entries = self.menu_entries(shapes, None, true);
        let mut menu = self.canvas.take_strip();
        let (mut chosen, mut file) = (None, false);
        egui::Popup::menu(add).show(|ui| chosen = contents(ui, &mut menu.search, &mut menu.fresh, &entries, &mut file));
        self.canvas.put_strip(menu);
        if file {
            self.add_file_from_dialog(&env.ctx, None);
        }
        if let Some(d) = chosen {
            self.add_from_menu(d);
        }
    }

    /// The menu opened on the canvas, drawn while it is open. The box chosen arrives where it
    /// was asked for, wired from the output a wire was let go from.
    pub(super) fn canvas_menu(&mut self, env: &Around, ui: &egui::Ui, k: (u64, usize), shapes: &Shapes) {
        let Some(mut menu) = self.canvas.take_menu() else { return };
        let entries = self.menu_entries(shapes, menu.from.as_ref().map(|f| &f.0), false);
        let (mut open, mut chosen, mut file) = (true, None, false);
        egui::Popup::new(ui.scope_id().with("canvas add menu"), ui.ctx().clone(), egui::PopupAnchor::Position(menu.screen), ui.layer_id())
            .kind(egui::PopupKind::Menu)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .open_bool(&mut open)
            .show(|ui| chosen = contents(ui, &mut menu.search, &mut menu.fresh, &entries, &mut file));
        if file {
            self.add_file_from_dialog(&env.ctx, Some(menu.at));
            return;
        }
        match chosen {
            Some(d) => self.add_at(k, shapes, d, &menu),
            None if open => self.canvas.put_menu(menu),
            None => {}
        }
    }

    /// The groups of boxes that read what is not an image (4D, Spectrum) that the line on screen
    /// can take, each with its boxes that can be chosen now: the menus beside the filters' own.
    pub(crate) fn data_menus(&self) -> Vec<(&'static str, Vec<Arc<dyn BoxDef>>)> {
        let Some(src) = self.source.clone() else { return Vec::new() };
        let Some(a) = self.asking(&src) else { return Vec::new() };
        let mut groups: Vec<(&'static str, Vec<Arc<dyn BoxDef>>)> = Vec::new();
        for (d, ok) in self.menu_entries(&a.shapes(), None, true) {
            if !ok || d.as_filter().is_some() || takes_in(&d).is_none_or(|i| i.kind == DataKind::Image) {
                continue;
            }
            match groups.iter_mut().find(|g| g.0 == d.group()) {
                Some(g) => g.1.push(d),
                None => groups.push((d.group(), vec![d])),
            }
        }
        groups
    }

    /// The box chosen from one of [`Self::data_menus`], added as the strip's Add menu adds it.
    pub(crate) fn add_from_data_menu(&mut self, d: Arc<dyn BoxDef>) {
        self.add_from_menu(d);
    }

    /// The one selected box filters an image (so its input and its result can be compared): not
    /// the file's own row, and not a box that reads a 4D scan or a spectrum image.
    pub(crate) fn selected_filters_image(&self) -> bool {
        let (Some(id), Some(src)) = (self.selected, self.source.as_ref()) else { return !self.original };
        let Some(node) = self.recipes.get(&src.id.0).and_then(|r| r.graph().node(fsb_engine::graph::BoxId(id))) else { return true };
        match &node.what {
            What::Box(def) => takes_in(def).is_none_or(|i| i.kind == DataKind::Image),
            _ => false,
        }
    }

    /// A box from a menu that is not the canvas's own: a filter added from a view of its own
    /// opens that view, as in the Filters menu; any other goes at the end of the line.
    fn add_from_menu(&mut self, d: Arc<dyn BoxDef>) {
        match open_view_of(&d) {
            Some(id) => self.tell(Event::OpenView(id)),
            None => drop(self.add_box(d)),
        }
    }

    /// A box chosen from the menu on the canvas, put where it was asked for.
    fn add_at(&mut self, k: (u64, usize), shapes: &Shapes, d: Arc<dyn BoxDef>, menu: &AddMenu) {
        let inputs = d.inputs();
        let mut feeds = vec![Vec::new(); inputs.len()];
        if let (Some((from, _)), Some(input)) = (&menu.from, takes_in(&d)) {
            let shape = shapes.iter().find(|s| s.0 == *from).map(|s| s.2.clone());
            if let (Some(shape), Some(at)) = (shape, inputs.iter().position(|i| i.key == input.key)) {
                feeds[at] = vec![Feed { shape, v: Vec::new() }];
            }
        }
        let mut node = Node::new(What::Box(d.clone()), d.params(&feeds).into_iter().map(|p| p.default).collect());
        node.pos = if menu.from.is_some() { pos_for_input(menu.at) } else { menu.at };
        node.size = size_added(&d);
        let id = node.id;
        if self.add_box_at(k, node, menu.from.clone()) && d.as_filter().is_some_and(|f| f.slow()) && self.on_list(k, id) {
            // One click gives a fully automatic result, on the current frame.
            self.slow_want.insert(id);
        }
    }
}

/// Every box with whether the menu lets it be chosen. With `wire` (an output a wire was let go
/// from: its shape, which is None if the output is not there) only the boxes whose first input
/// takes what it carries are there, enabled by [`BoxDef::available`] for what it brings. Without
/// one, every box is that takes an image or something `reach` says there is an output of (a 4D scan,
/// a spectrum image), enabled by what `image` (the image on screen) would bring.
fn offered(defs: &[Arc<dyn BoxDef>], wire: Option<Option<&Shape>>, image: Option<&Shape>, reach: &dyn Fn(DataKind) -> bool) -> Vec<Entry> {
    defs.iter()
        .filter(|d| d.as_filter().is_none_or(|f| f.offered()))
        .filter_map(|d| {
            let inputs = d.inputs();
            let mut feeds = vec![Vec::new(); inputs.len()];
            let target = takes_in(d).and_then(|i| inputs.iter().position(|x| x.key == i.key).map(|at| (at, i.kind)));
            if wire.is_none() && target.is_some_and(|t| t.1 != DataKind::Image && !reach(t.1)) {
                return None;
            }
            let brings = match wire {
                Some(shape) => {
                    let (shape, (_, kind)) = (shape?, target?);
                    if kind != shape.kind() {
                        return None;
                    }
                    Some(shape)
                }
                None => image.filter(|s| target.is_some_and(|t| t.1 == s.kind())),
            };
            if let (Some(shape), Some((at, _))) = (brings, target) {
                feeds[at] = vec![Feed { shape: shape.clone(), v: Vec::new() }];
            }
            Some((d.clone(), d.available(&feeds)))
        })
        .collect()
}

/// How much of a box is drawn when it is added: a filter that is trained in a view of its own has no
/// model then, and is opened out for its buttons.
fn size_added(d: &Arc<dyn BoxDef>) -> u8 {
    if d.as_filter().is_some_and(|f| f.added_from_view()) { 2 } else { 1 }
}

/// The view a filter is added from, if it is one that is.
fn open_view_of(d: &Arc<dyn BoxDef>) -> Option<&'static str> {
    let f = d.as_filter().filter(|f| f.added_from_view())?;
    filter_ui::of(f.as_ref()).filter(|x| x.open_view.is_some()).map(|x| x.id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsb_engine::graph::{Boxes, DataKind};
    use fsb_engine::filters::ImageInfo;

    fn image() -> Shape {
        Shape::Image { info: ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() }, frames: 1, values: Values::counts() }
    }

    #[test]
    fn a_wire_let_go_on_empty_canvas_is_offered_only_the_boxes_that_take_what_it_carries() {
        let defs = Boxes::builtin().defs;
        let shape = image();
        let names = |from: Option<Option<&Shape>>| offered(&defs, from, None, &|_| true).into_iter().map(|e| e.0.id()).collect::<Vec<_>>();
        // An image: every box takes it, the Mix and Maths among them.
        let all = names(Some(Some(&shape)));
        assert_eq!(all.len(), defs.iter().filter(|d| d.as_filter().is_none_or(|f| f.offered())).filter(|d| d.inputs().first().is_none_or(|i| i.kind == DataKind::Image)).count());
        assert!(!all.contains(&"channel_mix") && all.contains(&"mix") && all.contains(&"maths") && all.contains(&"gaussian"));
        // Something no box takes: none, and none for an output that is not there.
        assert!(names(Some(Some(&Shape::Unknown(DataKind::Spectrum)))).is_empty());
        assert!(names(Some(None)).is_empty());
    }

    #[test]
    fn a_filter_trained_in_a_view_is_added_opened_out_and_the_others_as_they_were() {
        let boxes = Boxes::builtin();
        assert_eq!(size_added(&boxes.get("noise2void").unwrap()), 2);
        assert_eq!(size_added(&boxes.get("gaussian").unwrap()), 1);
        assert_eq!(size_added(&boxes.get("mix").unwrap()), 1);
    }

    #[test]
    fn the_menu_holds_every_box_and_greys_the_ones_the_image_cannot_take() {
        let defs = Boxes::builtin().defs;
        let shape = image();
        let all = offered(&defs, None, Some(&shape), &|_| true);
        assert_eq!(all.len(), defs.iter().filter(|d| d.id() != "channel_mix").count());
        // The same image, as a filter's own check sees it.
        for (d, on) in &all {
            // Frames is offered for a series only, and this image is a single one.
            let want = if d.id() == "frames" { false } else { d.as_filter().is_none_or(|f| f.available(&ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() })) };
            assert_eq!(*on, want, "{}", d.id());
        }
        // With no scan or spectrum image on the line, the boxes that take one are not in the menu.
        let only_images = offered(&defs, None, Some(&shape), &|_| false);
        assert!(!only_images.is_empty() && only_images.iter().all(|e| takes_in(&e.0).is_none_or(|i| i.kind == DataKind::Image)));
        // A pattern's profile takes an image, so it is there; no other 4D box is.
        assert!(!only_images.iter().any(|e| e.0.group() == "4D" && e.0.id() != "pattern_profile") && only_images.iter().any(|e| e.0.id() == "pattern_profile"));
        let scans = offered(&defs, None, Some(&shape), &|k| k == DataKind::FourD);
        assert!(scans.iter().any(|e| e.0.id() == "fourd_pca") && !scans.iter().any(|e| e.0.group() == "Spectrum"));
        // The groups are the boxes' own, in the order the boxes are.
        let groups: Vec<&str> = all.iter().map(|e| e.0.group()).collect();
        assert_eq!(groups.last(), Some(&"Output"));
    }
}
