//! The settings of a box that is not a filter, drawn on its opened box (and in the list's open
//! row): the box's own settings, one line for each wire into an input that has settings of its own
//! (a Mix's Weight and Invert), and, for a box that saves, the ending of its file's name. What is
//! changed goes to the file's graph at once; the selection and the picture stay as they are.

use std::sync::Arc;

use eframe::egui::{self, Rect, RichText};
use fsb_engine::graph::{BoxDef, BoxId, Feed, InRef, OutRef, What};
use fsb_engine::filters::{ImageInfo, Kind, ParamDef, Params};

use super::controls::{auto_control, choice_control, flags_control, in_cell, num_control, typed_control, wire_control};
use super::graph_face::feeds_of;
use super::{LayerPanel, Touched};
use crate::style::Pal;

/// One wire into an input that has settings of its own, named by what is wired in.
pub(super) struct WireLine {
    pub to: InRef,
    /// Which of the wires into that input it is, in order.
    pub place: usize,
    pub name: String,
    /// What the wire's output is.
    pub from: OutRef,
    pub defs: Vec<ParamDef>,
    pub v: Params,
}

/// A plain box (not a filter's) as the graph has it now.
pub(super) struct PlainBox {
    pub def: Arc<dyn BoxDef>,
    pub vals: Params,
    pub feeds: Vec<Vec<Feed>>,
}

impl LayerPanel {
    /// A box anywhere in the file's graph that is not a filter's, with what drawing its settings
    /// needs. None for a filter's box, the file's own, or a file that is not on screen.
    pub(super) fn plain_box(&self, file: u64, id: u64) -> Option<PlainBox> {
        let src = self.source.clone().filter(|s| s.id.0 == file)?;
        let g = self.book.recipes.get(&file)?.graph();
        let node = g.node(BoxId(id))?;
        let What::Box(def) = &node.what else { return None };
        if def.as_filter().is_some() {
            return None;
        }
        let shapes = self.asking(&src).map(|a| a.shapes()).unwrap_or_default();
        Some(PlainBox { def: def.clone(), vals: node.v.clone(), feeds: feeds_of(g, &shapes, BoxId(id), def) })
    }

    /// A line for each wire into an input of the box that has settings of its own.
    pub(super) fn wire_lines(&self, file: u64, id: u64) -> Vec<WireLine> {
        let Some(g) = self.book.recipes.get(&file).map(|r| r.graph()) else { return Vec::new() };
        let Some(What::Box(def)) = g.node(BoxId(id)).map(|n| &n.what) else { return Vec::new() };
        let shapes = self.source.clone().filter(|s| s.id.0 == file).and_then(|s| self.asking(&s)).map(|a| a.shapes()).unwrap_or_default();
        let mut out = Vec::new();
        for input in def.inputs().into_iter().filter(|i| !i.per_wire.is_empty()) {
            let to = InRef { node: BoxId(id), input: input.key };
            for (place, w) in g.wires_into(to).into_iter().enumerate() {
                let name = match g.node(w.from.node).map(|n| &n.what) {
                    Some(What::Box(from)) => format!("After {}", from.name()),
                    _ => shapes.iter().find(|s| s.0 == w.from).map_or_else(|| w.from.output.clone(), |s| s.1.name.clone()),
                };
                out.push(WireLine { to, place, name, from: w.from.clone(), defs: input.per_wire.clone(), v: w.v.clone() });
            }
        }
        out
    }

    /// Changes the settings of the `place`-th wire into an input, in the file's graph.
    pub(crate) fn set_wire(&mut self, file: u64, to: InRef, place: usize, v: Params) {
        let Some(r) = self.book.recipes.get_mut(&file) else { return };
        if r.graph().wires_into(to).get(place).is_some() {
            r.edit(|g| g.set_wire(to, place, v));
        }
    }

    /// The settings of a box that is not a filter, drawn in `ui`: its own, each wire's, and the
    /// name a box that saves gives its file. A change is made to the graph here and one drag is
    /// one step of Undo, as a filter's slider is. `feeds`: what each input has wired in; `vals`:
    /// the box's own settings, changed as they are.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn box_controls(&mut self, ui: &mut egui::Ui, p: &Pal, file: u64, id: u64, def: &Arc<dyn BoxDef>, feeds: &[Vec<Feed>], vals: &mut Params) -> Touched {
        self.box_controls_in(ui, p, file, id, def, feeds, vals, false)
    }

    /// The settings bar of a box that has one and is not a detector: the box's settings side by side.
    pub(crate) fn bar_controls(&mut self, ui: &mut egui::Ui, p: &Pal, file: u64, id: u64) {
        let Some(PlainBox { def, mut vals, feeds }) = self.plain_box(file, id) else { return };
        ui.label(RichText::new(def.name()).size(12.5).strong().color(p.text));
        ui.add_space(4.0);
        self.box_controls_in(ui, p, file, id, &def, &feeds, &mut vals, true);
    }

    /// [`LayerPanel::box_controls`]; with `bar` each setting has a cell of its own, wrapping.
    #[allow(clippy::too_many_arguments)]
    fn box_controls_in(&mut self, ui: &mut egui::Ui, p: &Pal, file: u64, id: u64, def: &Arc<dyn BoxDef>, feeds: &[Vec<Feed>], vals: &mut Params, bar: bool) -> Touched {
        let to_global = ui.ctx().layer_transform_to_global(ui.layer_id());
        let place = |r: Rect| to_global.map_or(r, |t| t * r);
        let info = feeds.iter().flatten().find_map(|f| if let fsb_engine::graph::Shape::Image { info, .. } = &f.shape { Some(info.clone()) } else { None }).unwrap_or_else(ImageInfo::default);
        let mut own = Touched::default();
        let defs = def.params(feeds);
        // In the bar, Run and what goes with it come first, where a scrolled bar still shows them.
        if bar {
            own |= self.box_run_controls(ui, p, file, id, def, vals);
        }
        let mut cells = |ui: &mut egui::Ui, this: &mut Self| {
            for (pi, d) in defs.iter().enumerate().take(vals.len()) {
                if d.show_if.is_some_and(|(c, allowed)| !allowed.contains(&vals[c].choice())) {
                    continue;
                }
                let found = this.found_by_run(id, pi);
                let top = ui.cursor().min;
                own |= in_cell(ui, bar, |ui| {
                    let note = |r: Rect| this.note_rect(format_args!("box_slider:{id}:{pi}"), place(r));
                    match &d.kind {
                        Kind::Num { .. } => num_control(ui, p, d, &mut vals[pi], &info, &mut |_, r| note(r.rect)),
                        Kind::Auto { .. } => auto_control(ui, p, d, &mut vals[pi], &info, found, true, &|_| None, &mut |_, r| note(r.rect)),
                        Kind::Choice(_) => choice_control(ui, p, d, &mut vals[pi]),
                        Kind::Flags(_) => flags_control(ui, p, d, &mut vals[pi]),
                        Kind::Typed { .. } => typed_control(ui, p, d, &mut vals[pi]),
                        _ => Touched::default(),
                    }
                });
                this.note_rect(format_args!("box_setting:{id}:{pi}"), place(Rect::from_min_max(top, egui::pos2(ui.min_rect().right(), ui.cursor().min.y))));
            }
        };
        if bar {
            ui.with_layout(egui::Layout::left_to_right(egui::Align::TOP).with_main_wrap(true), |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(20.0, 10.0);
                cells(ui, self);
            });
        } else {
            cells(ui, self);
        }
        if !bar {
            own |= self.box_run_controls(ui, p, file, id, def, vals);
        }
        // A line for each wire.
        let mut t = own;
        let mut wires = Vec::new();
        let used = def.wire_ranges_used(vals);
        for mut line in self.wire_lines(file, id) {
            ui.add_space(3.0);
            let stats = self.pick.canvas.small_stats(&line.from);
            let w = wire_control(ui, p, &line.name, &line.defs, &mut line.v, stats.as_deref().map(|s| (s, used)), &mut |i, r| {
                self.note_rect(format_args!("wire_setting:{id}:{}:{i}", line.place), place(r));
            });
            if w.changed {
                wires.push((line.to, line.place, line.v));
            }
            t |= w;
        }
        // The ending of a file's name, for a box that saves.
        let label = def.saves_as(vals).and_then(|how| {
            let ext = match how {
                fsb_engine::graph::SaveAs::Hspy => "hspy",
                fsb_engine::graph::SaveAs::Tiff => "tif",
                fsb_engine::graph::SaveAs::Png => "png",
            };
            let g = self.book.recipes.get(&file)?.graph();
            let (now, hint) = (g.node(BoxId(id))?.label.clone(), g.default_ending(BoxId(id)));
            ui.add_space(3.0);
            name_field(ui, p, (file, id), &now, &hint, ext)
        });
        if own.changed {
            self.set_box(file, id, vals.clone());
        }
        for (to, at, v) in wires {
            self.set_wire(file, to, at, v);
        }
        if let Some(label) = label {
            self.set_box_label(file, id, label);
            t |= Touched::SET;
        }
        if t.changed {
            self.link.dirty = true;
        }
        self.link.dragging_slider |= t.dragging;
        self.link.released |= t.released;
        t
    }
}

/// The ending of a saved file's name, typed in a box: `now` is what the box has, `hint` what an
/// empty one means. Gives the new name when it is let go (Enter, or the pointer leaves it).
fn name_field(ui: &mut egui::Ui, p: &Pal, at: (u64, u64), now: &str, hint: &str, ext: &str) -> Option<String> {
    let keep = ui.make_persistent_id(("name being typed", at));
    let mut text = ui.data(|d| d.get_temp::<String>(keep)).unwrap_or_else(|| now.to_string());
    let mut done = None;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Name").size(12.0).color(p.text2));
        ui.label(RichText::new("name").size(12.0).color(p.text3));
        let width = (ui.available_width() - 40.0).max(60.0);
        let r = ui.add(egui::TextEdit::singleline(&mut text).hint_text(hint).desired_width(width).font(egui::FontId::proportional(12.0)));
        ui.label(RichText::new(format!(".{ext}")).size(12.0).color(p.text3));
        if r.has_focus() || r.changed() {
            ui.data_mut(|d| d.insert_temp(keep, text.clone()));
        }
        if r.lost_focus() {
            ui.data_mut(|d| d.remove_temp::<String>(keep));
            done = (text != now).then(|| text.clone());
        } else if !r.has_focus() {
            ui.data_mut(|d| d.remove_temp::<String>(keep));
        }
    });
    done
}
