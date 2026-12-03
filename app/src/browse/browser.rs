//! The file browser: its folder bar, grid and list.

use std::path::PathBuf;
use crate::*;
use crate::dev::Dev;
use super::{Browser, Event, Events, meta_filter, nav};

/// The most thumbnail columns the browser offers.
pub(crate) const MAX_COLUMNS: usize = 4;

/// What a click in the grid or the list asked for, done once the rows are drawn.
#[derive(Default)]
struct Clicks {
    /// A file to show.
    file: Option<usize>,
    /// A file to tick or untick.
    tick: Option<PathBuf>,
    /// A folder picked.
    dir: Option<PathBuf>,
    /// A folder to go into.
    open: Option<PathBuf>,
    /// A file's tile is being dragged: where the pointer is.
    drag: Option<Pos2>,
    /// A file's tile was let go: its path and where.
    drop: Option<(PathBuf, Pos2)>,
    /// A file to add to the graph, from the menu of its tile.
    add: Option<PathBuf>,
}

/// How far the pointer moves with a tile held before it is a drag and not a click.
const DRAG_START: f32 = 8.0;

/// A file's tile or row: what dragging it and its right-click menu say. The tile follows the
/// pointer while it is dragged.
fn tile_gestures(ui: &egui::Ui, resp: &egui::Response, e: &Entry, clicks: &mut Clicks, p: &crate::style::Pal) {
    crate::dev::note_rect(format_args!("tile:{}", e.key), resp.rect);
    let id = egui::Id::NULL.with("tile_drag_on");
    let pointer = ui.input(|i| (i.pointer.press_origin(), i.pointer.latest_pos()));
    if resp.dragged_by(egui::PointerButton::Primary) {
        if let (Some(from), Some(at)) = pointer {
            if from.distance(at) > DRAG_START || ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false) {
                ui.data_mut(|d| d.insert_temp(id, true));
                clicks.drag = Some(at);
                let chip = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::NULL.with("tile_drag_chip")));
                let g = chip.layout_no_wrap(e.name.clone(), egui::FontId::proportional(12.0), Color32::WHITE);
                let r = Rect::from_min_size(at + egui::vec2(10.0, 10.0), g.size() + egui::vec2(12.0, 8.0));
                chip.rect_filled(r, 4.0, p.accent);
                chip.galley(r.min + egui::vec2(6.0, 4.0), g, Color32::WHITE);
            }
        }
    }
    if resp.drag_stopped() {
        if ui.data_mut(|d| d.remove_temp::<bool>(id)).unwrap_or(false) {
            if let Some(at) = pointer.1 {
                clicks.drop = Some((e.path.clone(), at));
            }
        }
    }
    resp.context_menu(|ui| {
        if ui.button("Add to graph").clicked() {
            clicks.add = Some(e.path.clone());
            ui.close();
        }
    });
}

/// A ticked file's mark: a filled circle with a check.
fn tick_badge(pt: &egui::Painter, c: Pos2, r: f32, p: &crate::style::Pal) {
    pt.circle_filled(c, r, p.accent);
    let s = Stroke::new((r / 4.5).max(1.2), Color32::WHITE);
    pt.line_segment([c + egui::vec2(-r * 0.45, 0.0), c + egui::vec2(-r * 0.1, r * 0.38)], s);
    pt.line_segment([c + egui::vec2(-r * 0.1, r * 0.38), c + egui::vec2(r * 0.5, -r * 0.35)], s);
}

/// The mark on a file whose filters are a graph: three dots joined by lines, on a dark patch so
/// that it shows on any picture.
fn graph_mark(pt: &egui::Painter, r: Rect) {
    pt.rect_filled(r, 3.0, Color32::from_black_alpha(160));
    let c = r.center();
    let dots = [c + egui::vec2(-6.0, 3.0), c + egui::vec2(0.0, -3.5), c + egui::vec2(6.0, 3.0)];
    let s = Stroke::new(1.0, Color32::WHITE);
    pt.line_segment([dots[0], dots[1]], s);
    pt.line_segment([dots[1], dots[2]], s);
    for d in dots {
        pt.circle_filled(d, 1.8, Color32::WHITE);
    }
}

/// A 4D-STEM file's tile before its picture is made: "4D" in a rounded frame, `size` the text's.
fn fourd_icon(pt: &egui::Painter, at: Pos2, size: f32, c: Color32) {
    let g = pt.layout_no_wrap("4D".into(), egui::FontId::proportional(size), c);
    let r = Rect::from_center_size(at, g.size() + egui::vec2(size * 0.6, size * 0.2));
    pt.rect_stroke(r, size * 0.25, Stroke::new((size / 12.0).max(1.0), c), StrokeKind::Inside);
    pt.galley(r.center() - g.size() / 2.0, g, c);
}

/// Short label for files the browser cannot show as an image.
pub(crate) fn err_label(e: &str) -> &str {
    if e.contains("spectrum") {
        "spectrum"
    } else if e.contains("complex") {
        "complex"
    } else if e.contains("shorter") || e.contains("EOF") || e.contains("eof") {
        "truncated"
    } else {
        "unreadable"
    }
}

/// What a tile's corner says: several channels or frames, and any spectrum data in the file.
pub(crate) fn badge(channels: usize, frames: usize, spectra: &[String]) -> Option<String> {
    let mut parts = Vec::new();
    if channels > 1 {
        parts.push(format!("{channels} ch"));
    } else if frames > 1 {
        parts.push(format!("{frames} fr"));
    }
    parts.extend(spectra.iter().cloned());
    (!parts.is_empty()).then(|| parts.join(" · "))
}

/// The browser's order. Time (oldest first, the order they were taken) by default (Nick, 30 Nov).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Sort {
    Name,
    #[default]
    Time,
    Newest,
}

impl Sort {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Sort::Name => "Name",
            Sort::Time => "Time",
            Sort::Newest => "Newest",
        }
    }
    /// As saved in the settings file.
    pub(crate) fn key(self) -> &'static str {
        match self {
            Sort::Name => "name",
            Sort::Time => "time",
            Sort::Newest => "newest",
        }
    }
    pub(crate) fn from_key(k: &str) -> Option<Sort> {
        [Sort::Name, Sort::Time, Sort::Newest].into_iter().find(|s| s.key() == k)
    }
}

impl Browser {
    /// The browser's panel: the folder bar, the filters, then the grid or the list.
    pub(crate) fn side_bar(&mut self, ui: &mut egui::Ui, p: Pal, dev: &mut Dev, graphs: &HashSet<u64>) -> Events {
        let mut ev = Events::default();
        ui.horizontal(|ui| {
            ev.add(self.nav_buttons(ui));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.selectable_label(false, if self.grid { "List" } else { "Grid" }).clicked() {
                    self.grid = !self.grid;
                    self.scroll_to_sel_by(false);
                }
            });
        });
        ev.add(self.path_bar(ui, p));
        ui.add_space(4.0);
        ui.separator();
        // Right to left, so the filter box takes exactly the width left over (a fixed
        // guess made the panel widen itself every frame).
        ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), 24.0), egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if !self.ticked.is_empty() {
                let r = ui.selectable_label(self.only_ticked, format!("✓ {}", self.ticked.len())).on_hover_text("Only the ticked files");
                if r.clicked() {
                    self.only_ticked = !self.only_ticked;
                    self.reorder_keeping_selection();
                }
            }
            let was = self.sort;
            egui::ComboBox::from_id_salt("sort").selected_text(self.sort.label()).width(64.0).show_ui(ui, |ui| {
                for s in [Sort::Name, Sort::Time, Sort::Newest] {
                    ui.selectable_value(&mut self.sort, s, s.label());
                }
            });
            if self.sort != was {
                self.reorder_keeping_selection();
            }
            let mut rec = self.recursive;
            if ui.checkbox(&mut rec, "Subfolders").changed() {
                self.recursive = rec;
                ev.add(self.reload());
            }
            self.meta_menu(ui);
            let r = ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("Filter").desired_width(ui.available_width()));
            if r.changed() {
                self.reorder_keeping_selection();
            }
        });
        if self.grid {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Columns").size(11.5).color(p.text2));
                for n in 1..=MAX_COLUMNS {
                    ui.selectable_value(&mut self.grid_cols, n, n.to_string());
                }
            });
        }
        ui.add_space(2.0);
        if !self.list_message(ui, p) {
            ev.add(if self.grid { self.grid_view(ui, p, dev, graphs) } else { self.list_view(ui, p, dev, graphs) });
        }
        ev
    }

    /// The metadata filter: a field, then one of the values found in the folder so far.
    fn meta_menu(&mut self, ui: &mut egui::Ui) {
        let label = self.meta_want.as_ref().map_or_else(|| "All".to_string(), meta_filter::want_text);
        let mut pick: Option<Option<meta_filter::Want>> = None;
        let r = ui.menu_button(label, |ui| {
            // Only while the menu is open: every file's key, a set of thousands in a big folder.
            let keys: HashSet<u64> = self.files.iter().map(|e| e.key).collect();
            if ui.selectable_label(self.meta_want.is_none(), "All").clicked() {
                pick = Some(None);
                ui.close();
            }
            for field in meta_filter::Field::ALL {
                let found = meta_filter::values(field, self.metas.iter().filter(|(k, _)| keys.contains(k)).map(|(_, m)| m));
                ui.add_enabled_ui(!found.is_empty(), |ui| {
                    ui.menu_button(field.name(), |ui| {
                        for (w, n) in found {
                            let on = self.meta_want.as_ref() == Some(&w);
                            if ui.selectable_label(on, format!("{}   {n}", meta_filter::want_text(&w))).clicked() {
                                pick = Some(Some(w));
                                ui.close();
                            }
                        }
                    });
                });
            }
        });
        crate::dev::note_rect("meta_filter", r.response.rect);
        if let Some(w) = pick {
            self.meta_want = w;
            self.reorder_keeping_selection();
        }
    }

    pub(crate) fn tile_badges(&self, e: &Entry) -> (Option<String>, Option<&str>) {
        let t = self.tiles.get(&e.key);
        let meta = t.and_then(|t| t.meta.as_ref());
        let err = t.and_then(|t| t.err.as_deref()).map(err_label);
        (meta.and_then(|m| badge(m.channels.len(), m.frames, &m.spectra)), err)
    }

    /// The scroll area of the grid or the list, whose rows are `rh` apart, moved where it was
    /// asked to go: a jump, the next step of a glide, the selected file's row `sel_row`, or a place
    /// kept from before. Also the offset a glide asked for, to tell when it can go no further.
    fn rows_scroll(&mut self, ui: &egui::Ui, id: &str, rh: f32, sel_row: Option<usize>, dev: &Dev) -> (egui::ScrollArea, Option<f32>) {
        let mut sa = egui::ScrollArea::vertical().id_salt(id).auto_shrink([false, false]);
        let mut asked = None;
        if ui.rect_contains_pointer(ui.max_rect()) && ui.input(|i| i.smooth_scroll_delta.y != 0.0) {
            self.glide_to = None;
        }
        if let Some(y) = self.scroll_to.take() {
            sa = sa.vertical_scroll_offset(y * rh / self.row_h());
            self.glide_to = None;
        } else if let Some(y) = self.glide_to {
            let (next, arrived) = super::glide_step(self.scroll_y, y * rh / self.row_h(), ui.input(|i| i.stable_dt));
            sa = sa.vertical_scroll_offset(next);
            asked = Some(next);
            if arrived {
                self.glide_to = None;
            } else {
                ui.ctx().request_repaint();
            }
        }
        if std::mem::take(&mut self.scroll_sel_later) {
            if let Some(r) = sel_row {
                sa = sa.vertical_scroll_offset(r.saturating_sub(1) as f32 * rh);
            }
        }
        if let Some(y) = self.restore_scroll.take() {
            sa = sa.vertical_scroll_offset(y);
        }
        if let Some(y) = dev.scroll_to() {
            sa = sa.vertical_scroll_offset(y);
        }
        (sa, asked)
    }

    /// After the grid or the list is drawn: where it is scrolled to, which files are on show
    /// (`out` holds their positions and the rows), and what was clicked.
    fn rows_shown(&mut self, ctx: &egui::Context, out: egui::scroll_area::ScrollAreaOutput<(std::ops::Range<usize>, std::ops::Range<usize>)>, asked: Option<f32>, dirs: Vec<PathBuf>, clicks: Clicks, dev: &mut Dev) -> Events {
        self.dirs = dirs;
        self.visible = out.inner.0;
        self.view_rows = out.inner.1;
        self.scroll_y = out.state.clamped_offset().y;
        self.note_scroll(ctx, self.scroll_y);
        if asked.is_some_and(|a| (a - self.scroll_y).abs() > 0.5) {
            // The list can't scroll that far: stop rather than keep trying.
            self.glide_to = None;
        }
        dev.scrolled((out.content_size.y - out.inner_rect.height()).max(0.0), out.state.clamped_offset().y);
        let mut ev = Events::default();
        if let Some(t) = clicks.tick {
            self.toggle_tick(t);
        }
        if let Some(c) = clicks.file {
            ev.push(Event::FileClicked);
            ev.add(self.select(c));
        }
        if let Some(at) = clicks.drag {
            ev.push(Event::TileDragged { at });
        }
        if let Some((path, at)) = clicks.drop {
            ev.push(Event::TileDropped { path, at });
        }
        if let Some(path) = clicks.add {
            ev.push(Event::AddToGraph { path });
        }
        if clicks.dir.is_some() {
            self.sel_dir = clicks.dir;
        }
        if let Some(d) = clicks.open {
            ev.add(self.go(d));
        }
        ev
    }

    fn grid_view(&mut self, ui: &mut egui::Ui, p: Pal, dev: &mut Dev, graphs: &HashSet<u64>) -> Events {
        let gap = 6.0;
        let w = ui.available_width();
        let cols = self.grid_cols.clamp(1, MAX_COLUMNS);
        let tile = ((w + gap) / cols as f32 - gap).floor().max(16.0);
        self.cols = cols;
        // The row height the scrolling works from follows the width the tiles get.
        self.tile_px = tile;
        let dirs = std::mem::take(&mut self.dirs);
        let extra = dirs.len().div_ceil(cols);
        let rows = extra + self.order.len().div_ceil(cols);
        let rh = tile + 20.0;
        // Row pitch = row height + item spacing; set the spacing before the scroll area so its
        // arithmetic (visible rows, offsets) matches what is drawn.
        ui.spacing_mut().item_spacing = egui::vec2(gap, gap);
        let (sa, asked) = self.rows_scroll(ui, "grid", rh, self.sel.map(|s| extra + s / cols), dev);
        let mut clicks = Clicks::default();
        let out = sa.show_rows(ui, rh - gap, rows, |ui, range| {
            ui.spacing_mut().item_spacing = egui::vec2(gap, gap);
            let start = range.start.saturating_sub(extra) * cols;
            let end = (range.end.saturating_sub(extra) * cols).min(self.order.len());
            for r in range.clone() {
                ui.horizontal(|ui| {
                    if r < extra {
                        for c in 0..cols {
                            let Some(d) = dirs.get(r * cols + c) else { break };
                            let (rect, resp) = ui.allocate_exact_size(egui::vec2(tile, rh - gap), Sense::click());
                            if ui.is_rect_visible(rect) {
                                nav::folder_tile(ui, rect, &resp, &nav::dir_name(d), self.sel_dir.as_ref() == Some(d), &p, tile - gap);
                            }
                            if resp.double_clicked() {
                                clicks.open = Some(d.clone());
                            } else if resp.clicked() {
                                clicks.dir = Some(d.clone());
                            }
                            resp.on_hover_text(nav::dir_name(d));
                        }
                        return;
                    }
                    for c in 0..cols {
                        let pos = (r - extra) * cols + c;
                        let Some(e) = self.entry_at(pos).cloned() else { break };
                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(tile, rh - gap), Sense::click_and_drag());
                        if !ui.is_rect_visible(rect) {
                            continue;
                        }
                        let img_r = Rect::from_min_size(rect.min, egui::vec2(tile, tile - gap));
                        let sel = self.sel == Some(pos);
                        let pt = ui.painter();
                        pt.rect_filled(img_r, 4.0, p.bgv);
                        let t = self.tiles.get(&e.key);
                        if let Some(tex) = t.and_then(|t| t.tex.as_ref()) {
                            let [tw, th] = tex.size();
                            let s = (img_r.width() / tw as f32).min(img_r.height() / th as f32);
                            let r2 = Rect::from_center_size(img_r.center(), egui::vec2(tw as f32 * s, th as f32 * s));
                            pt.image(tex.id(), r2, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                        } else if let Some((uv, asp)) = self.atlas.uv(e.key) {
                            // Small picture from the atlas (while flinging, or before the full one).
                            let (w, h) = if asp >= 1.0 { (img_r.width(), img_r.width() / asp) } else { (img_r.height() * asp, img_r.height()) };
                            pt.image(self.atlas.tex.id(), Rect::from_center_size(img_r.center(), egui::vec2(w, h)), uv, Color32::WHITE);
                        }
                        let (badge, err) = self.tile_badges(&e);
                        if e.online {
                            pt.text(img_r.center(), egui::Align2::CENTER_CENTER, "☁", egui::FontId::proportional(28.0), p.text3);
                            pt.text(img_r.center() + egui::vec2(0.0, 24.0), egui::Align2::CENTER_CENTER, "online only", egui::FontId::proportional(11.0), p.text3);
                        } else if let Some(er) = err {
                            pt.text(img_r.center(), egui::Align2::CENTER_CENTER, er, egui::FontId::proportional(12.0), p.text3);
                        } else if t.is_none_or(|t| t.tex.is_none()) && self.atlas.uv(e.key).is_none() && self.sched.is_4d(&e) {
                            fourd_icon(pt, img_r.center(), 26.0, p.text3);
                        }
                        let mut mark_right = img_r.right() - 4.0;
                        if let Some(b) = badge {
                            let g = pt.layout_no_wrap(b, egui::FontId::proportional(10.5), Color32::WHITE);
                            let br = Rect::from_min_size(img_r.right_top() + egui::vec2(-g.size().x - 10.0, 4.0), g.size() + egui::vec2(6.0, 2.0));
                            pt.rect_filled(br, 3.0, Color32::from_black_alpha(160));
                            pt.galley(br.min + egui::vec2(3.0, 1.0), g, Color32::WHITE);
                            mark_right = br.left() - 4.0;
                        }
                        if graphs.contains(&e.key) {
                            graph_mark(pt, Rect::from_min_size(Pos2::new(mark_right - 20.0, img_r.top() + 4.0), egui::vec2(20.0, 16.0)));
                        }
                        let ticked = self.ticked.contains(&e.path);
                        if ticked {
                            tick_badge(pt, img_r.left_top() + egui::vec2(10.0, 10.0), 7.5, &p);
                        }
                        if sel {
                            pt.rect_stroke(img_r, 4.0, Stroke::new(2.0, p.accent), StrokeKind::Outside);
                        } else if ticked {
                            pt.rect_stroke(img_r, 4.0, Stroke::new(1.5, p.accent.gamma_multiply(0.7)), StrokeKind::Outside);
                        } else if resp.hovered() {
                            pt.rect_stroke(img_r, 4.0, Stroke::new(1.0, p.line2), StrokeKind::Outside);
                        }
                        let name_r = Rect::from_min_max(Pos2::new(rect.left(), img_r.bottom() + 2.0), rect.max);
                        let g = pt.layout(e.name.clone(), egui::FontId::proportional(11.5), if sel { p.text } else { p.text2 }, tile);
                        let g = if g.rows.len() > 1 {
                            // Keep one line: cut the middle of long names.
                            let n: Vec<char> = e.name.chars().collect();
                            let keep = ((tile / 6.5) as usize).max(6);
                            let s = if n.len() > keep { format!("{}…{}", n[..keep / 2].iter().collect::<String>(), n[n.len() - keep / 2..].iter().collect::<String>()) } else { e.name.clone() };
                            pt.layout_no_wrap(s, egui::FontId::proportional(11.5), if sel { p.text } else { p.text2 })
                        } else {
                            g
                        };
                        pt.galley(Pos2::new(name_r.center().x - g.size().x / 2.0, name_r.top()), g, Color32::WHITE);
                        if resp.clicked() && ui.input(|i| i.modifiers.command) {
                            clicks.tick = Some(e.path.clone());
                        } else if resp.clicked() {
                            clicks.file = Some(pos);
                        }
                        tile_gestures(ui, &resp, &e, &mut clicks, &p);
                        resp.on_hover_text(format!("{}\n{}{}", e.name, human_size(e.size), if e.sub.is_empty() { String::new() } else { format!("\n{}", e.sub) }));
                    }
                });
            }
            (start..end, range)
        });
        self.rows_shown(ui.ctx(), out, asked, dirs, clicks, dev)
    }

    fn list_view(&mut self, ui: &mut egui::Ui, p: Pal, dev: &mut Dev, graphs: &HashSet<u64>) -> Events {
        let rh = 34.0;
        let dirs = std::mem::take(&mut self.dirs);
        let extra = dirs.len();
        let (sa, asked) = self.rows_scroll(ui, "list", rh, self.sel.map(|s| extra + s), dev);
        self.cols = 1;
        let mut clicks = Clicks::default();
        ui.spacing_mut().item_spacing.y = 0.0;
        let out = sa.show_rows(ui, rh, extra + self.order.len(), |ui, range| {
            ui.spacing_mut().item_spacing.y = 0.0;
            for row in range.clone() {
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), rh), if row < extra { Sense::click() } else { Sense::click_and_drag() });
                if let Some(d) = dirs.get(row) {
                    nav::folder_row(ui, rect, &resp, &nav::dir_name(d), self.sel_dir.as_ref() == Some(d), &p);
                    if resp.double_clicked() {
                        clicks.open = Some(d.clone());
                    } else if resp.clicked() {
                        clicks.dir = Some(d.clone());
                    }
                    continue;
                }
                let pos = row - extra;
                let e = self.entry_at(pos).unwrap().clone();
                let sel = self.sel == Some(pos);
                let pt = ui.painter();
                if sel {
                    pt.rect_filled(rect, 3.0, p.accent_bg);
                } else if resp.hovered() {
                    pt.rect_filled(rect, 3.0, p.hover);
                }
                let ic = Rect::from_min_size(rect.min + egui::vec2(4.0, 3.0), egui::vec2(28.0, 28.0));
                pt.rect_filled(ic, 2.0, p.bgv);
                let t = self.tiles.get(&e.key);
                if let Some(tex) = t.and_then(|t| t.tex.as_ref()) {
                    pt.image(tex.id(), ic, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                } else if let Some((uv, _)) = self.atlas.uv(e.key) {
                    pt.image(self.atlas.tex.id(), ic, uv, Color32::WHITE);
                } else if e.online {
                    pt.text(ic.center(), egui::Align2::CENTER_CENTER, "☁", egui::FontId::proportional(15.0), p.text3);
                } else if self.sched.is_4d(&e) {
                    fourd_icon(pt, ic.center(), 11.0, p.text3);
                }
                let meta = t.and_then(|t| t.meta.as_ref());
                let (badge, err) = self.tile_badges(&e);
                pt.text(Pos2::new(ic.right() + 8.0, rect.top() + 10.0), egui::Align2::LEFT_CENTER, &e.name, egui::FontId::proportional(12.5), if sel { p.text } else { p.text2 });
                let mut info = human_size(e.size);
                if let Some(m) = meta {
                    info = format!("{} × {}  {}  {}", m.w, m.h, m.dtype, info);
                    if let Some(s) = m.scale {
                        info += &format!("  {}/px", fmt_len(s, &m.unit));
                    }
                }
                if let Some(b) = badge {
                    info += &format!("  {b}");
                }
                if let Some(er) = err {
                    info = format!("{er}  {info}");
                }
                if e.online {
                    info = format!("online only  {info}");
                }
                pt.text(Pos2::new(ic.right() + 8.0, rect.top() + 24.0), egui::Align2::LEFT_CENTER, info, egui::FontId::proportional(11.0), p.text3);
                if graphs.contains(&e.key) {
                    graph_mark(pt, Rect::from_min_size(Pos2::new(rect.right() - 26.0, rect.top() + 3.0), egui::vec2(20.0, 16.0)));
                }
                if self.ticked.contains(&e.path) {
                    tick_badge(pt, ic.left_top() + egui::vec2(5.0, 5.0), 5.5, &p);
                }
                if resp.clicked() && ui.input(|i| i.modifiers.command) {
                    clicks.tick = Some(e.path.clone());
                } else if resp.clicked() {
                    clicks.file = Some(pos);
                }
                tile_gestures(ui, &resp, &e, &mut clicks, &p);
            }
            let files = range.start.saturating_sub(extra)..range.end.saturating_sub(extra).min(self.order.len());
            (files, range)
        });
        self.rows_shown(ui.ctx(), out, asked, dirs, clicks, dev)
    }
}
