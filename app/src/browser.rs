//! The file browser: its folder bar, grid and list.

use std::path::PathBuf;
use super::*;

/// The most thumbnail columns the browser offers.
pub(crate) const MAX_COLUMNS: usize = 4;

/// A ticked file's mark: a filled circle with a check.
fn tick_badge(pt: &egui::Painter, c: Pos2, r: f32, p: &crate::style::Pal) {
    pt.circle_filled(c, r, p.accent);
    let s = Stroke::new((r / 4.5).max(1.2), Color32::WHITE);
    pt.line_segment([c + egui::vec2(-r * 0.45, 0.0), c + egui::vec2(-r * 0.1, r * 0.38)], s);
    pt.line_segment([c + egui::vec2(-r * 0.1, r * 0.38), c + egui::vec2(r * 0.5, -r * 0.35)], s);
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

impl App {
    pub(crate) fn side_bar(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        ui.horizontal(|ui| {
            self.nav_buttons(ui);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.selectable_label(false, if self.grid { "List" } else { "Grid" }).clicked() {
                    self.grid = !self.grid;
                    self.scroll_to_sel_by(false);
                }
            });
        });
        self.path_bar(ui);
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
                self.reload();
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
        if !self.list_message(ui) {
            if self.grid { self.grid_view(ui) } else { self.list_view(ui) }
        }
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
        self.layers.note_rect("meta_filter", r.response.rect);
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

    pub(crate) fn grid_view(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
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
        let mut sa = egui::ScrollArea::vertical().id_salt("grid").auto_shrink([false, false]);
        let mut asked = None;
        if ui.rect_contains_pointer(ui.max_rect()) && ui.input(|i| i.smooth_scroll_delta.y != 0.0) {
            self.glide_to = None;
        }
        if let Some(y) = self.scroll_to.take() {
            sa = sa.vertical_scroll_offset(y * rh / self.row_h());
            self.glide_to = None;
        } else if let Some(y) = self.glide_to {
            let (next, arrived) = crate::glide_step(self.scroll_y, y * rh / self.row_h(), ui.input(|i| i.stable_dt));
            sa = sa.vertical_scroll_offset(next);
            asked = Some(next);
            if arrived {
                self.glide_to = None;
            } else {
                ui.ctx().request_repaint();
            }
        }
        if std::mem::take(&mut self.scroll_sel_later) {
            if let Some(s) = self.sel {
                sa = sa.vertical_scroll_offset((extra + s / cols).saturating_sub(1) as f32 * rh);
            }
        }
        if let Some(y) = self.restore_scroll.take() {
            sa = sa.vertical_scroll_offset(y);
        }
        #[cfg(feature = "dev")]
        if let Some(b) = &self.bench {
            if let Some(y) = b.scroll_y {
                sa = sa.vertical_scroll_offset(y);
            }
        }
        let mut clicked = None;
        let mut tick: Option<PathBuf> = None;
        let (mut pick_dir, mut open_dir) = (None, None);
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
                                open_dir = Some(d.clone());
                            } else if resp.clicked() {
                                pick_dir = Some(d.clone());
                            }
                            resp.on_hover_text(nav::dir_name(d));
                        }
                        return;
                    }
                    for c in 0..cols {
                        let pos = (r - extra) * cols + c;
                        let Some(e) = self.entry_at(pos).cloned() else { break };
                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(tile, rh - gap), Sense::click());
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
                        if let Some(b) = badge {
                            let g = pt.layout_no_wrap(b, egui::FontId::proportional(10.5), Color32::WHITE);
                            let br = Rect::from_min_size(img_r.right_top() + egui::vec2(-g.size().x - 10.0, 4.0), g.size() + egui::vec2(6.0, 2.0));
                            pt.rect_filled(br, 3.0, Color32::from_black_alpha(160));
                            pt.galley(br.min + egui::vec2(3.0, 1.0), g, Color32::WHITE);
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
                            tick = Some(e.path.clone());
                        } else if resp.clicked() {
                            clicked = Some(pos);
                        }
                        resp.on_hover_text(format!("{}\n{}{}", e.name, human_size(e.size), if e.sub.is_empty() { String::new() } else { format!("\n{}", e.sub) }));
                    }
                });
            }
            (start..end, range)
        });
        self.dirs = dirs;
        self.visible = out.inner.0;
        self.view_rows = out.inner.1;
        self.scroll_y = out.state.clamped_offset().y;
        self.note_scroll(self.scroll_y);
        if asked.is_some_and(|a| (a - self.scroll_y).abs() > 0.5) {
            // The list can't scroll that far: stop rather than keep trying.
            self.glide_to = None;
        }
        #[cfg(feature = "dev")]
        if let Some(b) = &mut self.bench {
            b.scroll_max = (out.content_size.y - out.inner_rect.height()).max(0.0);
            b.scroll_now = out.state.clamped_offset().y;
        }
        if let Some(t) = tick {
            self.toggle_tick(t);
        }
        if let Some(c) = clicked {
            self.layers.deselect();
            self.select(c);
        }
        if pick_dir.is_some() {
            self.sel_dir = pick_dir;
        }
        if let Some(d) = open_dir {
            self.go(d);
        }
    }

    pub(crate) fn list_view(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let rh = 34.0;
        let dirs = std::mem::take(&mut self.dirs);
        let extra = dirs.len();
        let mut sa = egui::ScrollArea::vertical().id_salt("list").auto_shrink([false, false]);
        let mut asked = None;
        if ui.rect_contains_pointer(ui.max_rect()) && ui.input(|i| i.smooth_scroll_delta.y != 0.0) {
            self.glide_to = None;
        }
        if let Some(y) = self.scroll_to.take() {
            sa = sa.vertical_scroll_offset(y * rh / self.row_h());
            self.glide_to = None;
        } else if let Some(y) = self.glide_to {
            let (next, arrived) = crate::glide_step(self.scroll_y, y * rh / self.row_h(), ui.input(|i| i.stable_dt));
            sa = sa.vertical_scroll_offset(next);
            asked = Some(next);
            if arrived {
                self.glide_to = None;
            } else {
                ui.ctx().request_repaint();
            }
        }
        if std::mem::take(&mut self.scroll_sel_later) {
            if let Some(s) = self.sel {
                sa = sa.vertical_scroll_offset((extra + s).saturating_sub(1) as f32 * rh);
            }
        }
        if let Some(y) = self.restore_scroll.take() {
            sa = sa.vertical_scroll_offset(y);
        }
        #[cfg(feature = "dev")]
        if let Some(b) = &self.bench {
            if let Some(y) = b.scroll_y {
                sa = sa.vertical_scroll_offset(y);
            }
        }
        self.cols = 1;
        let mut clicked = None;
        let mut tick: Option<PathBuf> = None;
        let (mut pick_dir, mut open_dir) = (None, None);
        ui.spacing_mut().item_spacing.y = 0.0;
        let out = sa.show_rows(ui, rh, extra + self.order.len(), |ui, range| {
            ui.spacing_mut().item_spacing.y = 0.0;
            for row in range.clone() {
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), rh), Sense::click());
                if let Some(d) = dirs.get(row) {
                    nav::folder_row(ui, rect, &resp, &nav::dir_name(d), self.sel_dir.as_ref() == Some(d), &p);
                    if resp.double_clicked() {
                        open_dir = Some(d.clone());
                    } else if resp.clicked() {
                        pick_dir = Some(d.clone());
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
                if self.ticked.contains(&e.path) {
                    tick_badge(pt, ic.left_top() + egui::vec2(5.0, 5.0), 5.5, &p);
                }
                if resp.clicked() && ui.input(|i| i.modifiers.command) {
                    tick = Some(e.path.clone());
                } else if resp.clicked() {
                    clicked = Some(pos);
                }
            }
            let files = range.start.saturating_sub(extra)..range.end.saturating_sub(extra).min(self.order.len());
            (files, range)
        });
        self.dirs = dirs;
        self.visible = out.inner.0;
        self.view_rows = out.inner.1;
        self.scroll_y = out.state.clamped_offset().y;
        self.note_scroll(self.scroll_y);
        if asked.is_some_and(|a| (a - self.scroll_y).abs() > 0.5) {
            // The list can't scroll that far: stop rather than keep trying.
            self.glide_to = None;
        }
        #[cfg(feature = "dev")]
        if let Some(b) = &mut self.bench {
            b.scroll_max = (out.content_size.y - out.inner_rect.height()).max(0.0);
            b.scroll_now = out.state.clamped_offset().y;
        }
        if let Some(t) = tick {
            self.toggle_tick(t);
        }
        if let Some(c) = clicked {
            self.layers.deselect();
            self.select(c);
        }
        if pick_dir.is_some() {
            self.sel_dir = pick_dir;
        }
        if let Some(d) = open_dir {
            self.go(d);
        }
    }
}
