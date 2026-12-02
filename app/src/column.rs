//! The right-hand column, top to bottom: Info, the small pane (the FFT, or the image when they are
//! swapped), Display and Layers. Each section folds to its header, and Info and Display also have
//! a full view. Also the thin strips on the inner side of the browser and of this column, between
//! them and the image, whose arrows fold them away and bring them back.

use eframe::egui::{self, Align2, CursorIcon, FontId, Pos2, Rect, Sense, Stroke, UiBuilder, vec2};

use crate::App;
use crate::picture::compare::{Part, ViewMode};
use crate::picture::display::Active;
use crate::routing::ArrowsOn;
use crate::style::Pal;

/// What the right column shows. Lasts for the session.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Column {
    /// The whole column, or only the strip at the window's edge.
    pub open: bool,
    pub info: bool,
    pub info_full: bool,
    pub small: bool,
    pub display: bool,
    pub display_full: bool,
    pub layers: bool,
    /// The small pane's height, once its handle has been dragged.
    pub small_h: Option<f32>,
    /// The Display section's height last frame, so the small pane leaves room for it.
    display_h: f32,
    /// Where the Swap handle goes on the strip beside the column: the small pane's middle, this
    /// frame, while there is an image to swap with the FFT.
    pub swap_y: Option<f32>,
}

impl Default for Column {
    fn default() -> Self {
        Column { open: true, info: true, info_full: false, small: true, display: true, display_full: false, layers: true, small_h: None, display_h: 110.0, swap_y: None }
    }
}

const HEADER_H: f32 = 22.0;
const GRIP_H: f32 = 7.0;
/// The small pane is never shorter than this, unless the column itself is.
const SMALL_MIN: f32 = 120.0;
/// Room kept for the layers under everything else.
const LAYERS_MIN: f32 = 110.0;
/// The same for the graph: its header, the switch and the canvas at its least.
const GRAPH_MIN: f32 = HEADER_H + 40.0 + crate::filters::CANVAS_MIN;
/// With the Graph face, the column at least this wide puts the canvas beside Info, the FFT and
/// Display, which then stand in a strip this wide.
const WIDE_MIN: f32 = 640.0;
const STRIP_W: f32 = 300.0;
/// Width of the strips beside the browser and the right column.
pub(crate) const EDGE_W: f32 = 13.0;

#[derive(Clone, Copy)]
pub(crate) enum Dir {
    Left,
    Right,
    Down,
}

/// A small filled triangle pointing one way.
pub(crate) fn triangle(painter: &egui::Painter, c: Pos2, dir: Dir, size: f32, colour: egui::Color32) {
    let s = size;
    let pts = match dir {
        Dir::Right => vec![c + vec2(-s * 0.5, -s), c + vec2(-s * 0.5, s), c + vec2(s * 0.7, 0.0)],
        Dir::Left => vec![c + vec2(s * 0.5, -s), c + vec2(s * 0.5, s), c + vec2(-s * 0.7, 0.0)],
        Dir::Down => vec![c + vec2(-s, -s * 0.5), c + vec2(s, -s * 0.5), c + vec2(0.0, s * 0.7)],
    };
    painter.add(egui::Shape::convex_polygon(pts, colour, Stroke::NONE));
}

/// A section's header: a small triangle and the name. A click folds or opens the section. With
/// `full`, a More or Less button on the right switches the full view on and off. `note` is shown
/// after the name.
fn header(ui: &mut egui::Ui, p: &Pal, name: &str, note: &str, open: &mut bool, full: Option<&mut bool>) {
    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), HEADER_H), Sense::click());
    let more = match (*open, full) {
        (true, Some(full)) => {
            let mr = Rect::from_min_max(Pos2::new(r.right() - 46.0, r.top()), r.max);
            let m = ui.interact(mr, resp.id.with("more"), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
            if m.clicked() {
                *full = !*full;
            }
            Some((mr, if *full { "Less" } else { "More" }, m.hovered()))
        }
        _ => None,
    };
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    if resp.clicked() {
        *open = !*open;
    }
    let painter = ui.painter();
    painter.rect_filled(r, 0.0, if resp.hovered() { p.hover } else { p.bg3 });
    painter.line_segment([r.left_top(), r.right_top()], Stroke::new(1.0, p.line));
    triangle(painter, Pos2::new(r.left() + 11.0, r.center().y), if *open { Dir::Down } else { Dir::Right }, 3.5, p.text2);
    let name_rect = painter.text(Pos2::new(r.left() + 21.0, r.center().y), Align2::LEFT_CENTER, name, FontId::proportional(11.0), p.text2);
    if !note.is_empty() {
        painter.text(Pos2::new(name_rect.right() + 8.0, r.center().y), Align2::LEFT_CENTER, note, FontId::proportional(11.0), p.text3);
    }
    if let Some((mr, label, hovered)) = more {
        painter.text(Pos2::new(mr.right() - 8.0, r.center().y), Align2::RIGHT_CENTER, label, FontId::proportional(11.0), if hovered { p.text } else { p.text3 });
    }
}

/// The strip along the window's left or right edge. The small arrow in its middle folds the panel
/// beside it away, or brings it back. Only the arrow responds, so a stray click near the edge does
/// nothing. With `swap` (a height), a second button there, a double arrow, exchanges the image and
/// the FFT; whether it was clicked is returned.
pub(crate) fn edge_strip(ui: &mut egui::Ui, p: &Pal, left: bool, open: &mut bool, swap: Option<f32>) -> bool {
    let r = ui.max_rect();
    let painter = ui.painter();
    painter.rect_filled(r, 0.0, p.bg3);
    // The line on the side facing the image.
    let x = if left { r.right() - 0.5 } else { r.left() + 0.5 };
    painter.line_segment([Pos2::new(x, r.top()), Pos2::new(x, r.bottom())], Stroke::new(1.0, p.line));
    let hit = Rect::from_center_size(r.center(), vec2(r.width(), 56.0));
    let resp = ui.interact(hit, ui.scope_id().with("edge arrow"), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
    // A rounded button round the arrow, a little wider than the strip, so it bulges out on both
    // sides. Drawn above the panels next to it.
    let button = Rect::from_center_size(r.center(), vec2(EDGE_W + 8.0, 40.0));
    let top = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Middle, ui.scope_id().with("edge button")));
    top.rect_filled(button, 6.0, if resp.hovered() { p.hover } else { p.bg3 });
    top.rect_stroke(button, 6.0, Stroke::new(1.0, p.line), egui::StrokeKind::Inside);
    // Open, the arrow points towards the window's edge, where the panel goes; folded, away from it.
    let dir = if left == *open { Dir::Left } else { Dir::Right };
    triangle(&top, r.center(), dir, 4.5, if resp.hovered() { p.text } else { p.text2 });
    if resp.clicked() {
        *open = !*open;
    }
    let Some(y) = swap else { return false };
    // Kept clear of the fold button.
    let y = if (y - r.center().y).abs() < 48.0 { r.center().y - 48.0 } else { y }.clamp(r.top() + 24.0, r.bottom() - 24.0);
    let at = Pos2::new(r.center().x, y);
    let hit = Rect::from_center_size(at, vec2(EDGE_W + 8.0, 40.0));
    let resp = ui.interact(hit, ui.scope_id().with("swap handle"), Sense::click()).on_hover_cursor(CursorIcon::PointingHand).on_hover_text("Swap");
    top.rect_filled(hit, 6.0, if resp.hovered() { p.hover } else { p.bg3 });
    top.rect_stroke(hit, 6.0, Stroke::new(1.0, p.line), egui::StrokeKind::Inside);
    // One arrow pointing both ways: to the image on the left and the pane on the right.
    let c = if resp.hovered() { p.text } else { p.text2 };
    let stroke = Stroke::new(1.5, c);
    top.line_segment([at + vec2(-7.0, 0.0), at + vec2(7.0, 0.0)], stroke);
    for s in [-1.0, 1.0] {
        top.line_segment([at + vec2(7.5 * s, 0.0), at + vec2(3.5 * s, -4.0)], stroke);
        top.line_segment([at + vec2(7.5 * s, 0.0), at + vec2(3.5 * s, 4.0)], stroke);
    }
    resp.clicked()
}

impl App {
    /// The right column's sections, in the space given. With the Graph face and room (the column
    /// at least `WIDE_MIN` wide), the canvas takes the column's whole height on the left and Info,
    /// the FFT and Display stand in a strip on the right; otherwise they are stacked, with the
    /// canvas in the place of the list.
    pub(crate) fn right_column(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let normal = ui.spacing().item_spacing;
        ui.spacing_mut().item_spacing.y = 0.0;
        let mut c = self.col;
        let hidden = self.filters_hidden();
        let graph = !hidden && self.layers.graph_on_screen();
        if graph && c.layers && ui.available_width() >= WIDE_MIN {
            let full = ui.available_rect_before_wrap();
            let split = full.right() - STRIP_W;
            let (left, strip) = (Rect::from_min_max(full.min, Pos2::new(split, full.bottom())), Rect::from_min_max(Pos2::new(split, full.top()), full.max));
            ui.painter().line_segment([strip.left_top(), strip.left_bottom()], Stroke::new(1.0, p.line));
            ui.scope_builder(UiBuilder::new().max_rect(strip), |ui| self.column_top(ui, &mut c, normal, 0.0));
            ui.scope_builder(UiBuilder::new().max_rect(left), |ui| self.column_filters(ui, &mut c, normal, hidden, graph));
        } else {
            self.column_top(ui, &mut c, normal, if graph { GRAPH_MIN } else { LAYERS_MIN });
            self.column_filters(ui, &mut c, normal, hidden, graph);
        }
        c.display_h = c.display_h.max(HEADER_H);
        self.col = c;
    }

    /// Info, the small pane and Display. `below` is the room kept under them.
    fn column_top(&mut self, ui: &mut egui::Ui, c: &mut Column, normal: egui::Vec2, below: f32) {
        let p = self.pal;
        let margin = egui::Margin { left: 10, right: 10, top: 6, bottom: 8 };
        let inside = |ui: &mut egui::Ui, add: &mut dyn FnMut(&mut egui::Ui)| {
            egui::Frame::NONE.inner_margin(margin).show(ui, |ui| {
                ui.spacing_mut().item_spacing = normal;
                ui.set_width(ui.available_width());
                add(ui);
            });
        };

        header(ui, &p, "INFO", "", &mut c.info, Some(&mut c.info_full));
        if c.info {
            let full = c.info_full;
            inside(ui, &mut |ui| self.info_section(ui, full));
        }

        let (_, small) = self.parts();
        let name = if matches!(small, Part::Image(_)) { "IMAGE" } else { "FFT" };
        header(ui, &p, name, "", &mut c.small, None);
        if c.small {
            let display_h = if c.display { c.display_h } else { HEADER_H };
            let room = (ui.available_height() - GRIP_H - display_h - HEADER_H - below).max(60.0);
            let want = c.small_h.unwrap_or_else(|| ui.available_width().min(ui.available_height() * 0.45));
            let h = want.max(SMALL_MIN).min(room);
            let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::hover());
            ui.painter().rect_filled(r, 0.0, p.bgv);
            ui.scope_builder(UiBuilder::new().max_rect(r), |ui| self.small_pane(ui));
            if self.shown_is_selected() {
                c.swap_y = Some(r.center().y);
            }
            self.arrow_area(r, ArrowsOn::Images);
            // The handle under the pane: drag to make it taller or shorter.
            let (g, grip) = ui.allocate_exact_size(vec2(ui.available_width(), GRIP_H), Sense::drag());
            let grip = grip.on_hover_cursor(CursorIcon::ResizeVertical);
            let lit = grip.hovered() || grip.dragged();
            ui.painter().line_segment([Pos2::new(g.center().x - 16.0, g.center().y), Pos2::new(g.center().x + 16.0, g.center().y)], Stroke::new(2.0, if lit { p.accent } else { p.line2 }));
            if grip.dragged() {
                c.small_h = Some((h + grip.drag_delta().y).max(SMALL_MIN));
            } else if c.small_h.is_some_and(|s| s > room) {
                c.small_h = Some(h);
            }
        }

        let top = ui.cursor().top();
        let residual = self.pic.cmp.probe.is_some() && self.pic.cmp.mode == ViewMode::Residual;
        let note = match (self.pic.disp.active, residual) {
            _ if self.fourd_on() && self.fourd.on_pattern => "pattern",
            (Active::Image, false) => "image",
            (Active::Fft, false) => "FFT",
            (Active::Image, true) => "image residual",
            (Active::Fft, true) => "FFT residual",
        };
        header(ui, &p, "DISPLAY", note, &mut c.display, Some(&mut c.display_full));
        if c.display {
            let full = c.display_full;
            inside(ui, &mut |ui| self.display_section(ui, full));
        }
        self.pic.picker.end_frame(&mut self.pic.disp, ui.ctx().cumulative_frame_nr());
        c.display_h = ui.cursor().top() - top;
    }

    /// The Filters section: its header and, unless it is folded, the list or the graph.
    fn column_filters(&mut self, ui: &mut egui::Ui, c: &mut Column, normal: egui::Vec2, hidden: bool, graph: bool) {
        let p = self.pal;
        let layers_top = ui.cursor().top();
        if !hidden {
            header(ui, &p, "FILTERS", "", &mut c.layers, None);
        }
        if c.layers && !hidden {
            egui::Frame::NONE.inner_margin(egui::Margin::symmetric(10, 0)).show(ui, |ui| {
                ui.spacing_mut().item_spacing = normal;
                if graph {
                    // The canvas pans and zooms with the wheel, so it is not in a scroll area.
                    self.layers_section(ui);
                } else {
                    egui::ScrollArea::vertical().id_salt("layers column").auto_shrink([false, false]).show(ui, |ui| {
                        self.layers_section(ui);
                    });
                }
            });
        }
        // A click anywhere from the Layers header down gives the arrows to the layers.
        let all = ui.max_rect();
        self.arrow_area(Rect::from_min_max(Pos2::new(all.left(), layers_top), all.right_bottom()), ArrowsOn::Layers);
    }
}
