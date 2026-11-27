//! The colour-map control in the Display menu: a button showing the current map, a Reverse tick box,
//! and a drop-down list of maps with gradients. Hovering or arrowing through the list shows each map
//! on the image without choosing it. Click or Enter chooses it. Esc or a click elsewhere goes back.

use browse_core::Colormap;
use eframe::egui::{self, Align2, Color32, FontId, Key, Pos2, Rect, Response, Sense, Stroke, StrokeKind, Vec2, vec2};

use crate::display::{Display, Slot};
use crate::style::Pal;

const ROW: f32 = 22.0;
const LIST_WIDTH: f32 = 236.0;
const BUTTON_WIDTH: f32 = 158.0;
/// Rows the list shows before it scrolls.
const VISIBLE_ROWS: f32 = 16.0;
const PAGE: i32 = 8;

/// Keys the list takes for itself while it is open, so they don't also move through the images.
const LIST_KEYS: [Key; 10] = [Key::ArrowUp, Key::ArrowDown, Key::ArrowLeft, Key::ArrowRight, Key::PageUp, Key::PageDown, Key::Home, Key::End, Key::Enter, Key::Escape];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Row {
    Heading(&'static str),
    Map(Colormap),
}

fn rows_for(slot: Slot) -> Vec<Row> {
    let mut rows = Vec::new();
    for (group, maps) in Colormap::grouped(slot.family()) {
        rows.push(Row::Heading(group));
        rows.extend(maps.into_iter().map(Row::Map));
    }
    rows
}

struct Open {
    slot: Slot,
    rows: Vec<Row>,
    /// The highlighted row: always a map.
    at: usize,
    offset: f32,
    /// Scroll so the highlighted row is in view, in the middle if `centre`.
    follow: bool,
    centre: bool,
    frame: u64,
}

impl Open {
    fn new(slot: Slot, current: Colormap, frame: u64) -> Open {
        let rows = rows_for(slot);
        let forward = current.with_reversed(false);
        let at = rows.iter().position(|r| *r == Row::Map(forward)).or_else(|| rows.iter().position(|r| matches!(r, Row::Map(_)))).unwrap_or(0);
        Open { slot, rows, at, offset: 0.0, follow: true, centre: true, frame }
    }

    fn map_at(&self, row: usize) -> Option<Colormap> {
        match self.rows.get(row) {
            Some(Row::Map(m)) => Some(*m),
            _ => None,
        }
    }

    /// Move the highlight by this many maps, passing over headings and stopping at the ends.
    fn step(&mut self, by: i32) {
        let maps: Vec<usize> = (0..self.rows.len()).filter(|&r| self.map_at(r).is_some()).collect();
        if let Some(p) = maps.iter().position(|&r| r == self.at) {
            self.at = maps[(p as i32 + by).clamp(0, maps.len() as i32 - 1) as usize];
            self.follow = true;
        }
    }

    fn key(&mut self, k: Key) {
        match k {
            Key::ArrowDown => self.step(1),
            Key::ArrowUp => self.step(-1),
            Key::PageDown => self.step(PAGE),
            Key::PageUp => self.step(-PAGE),
            Key::Home => self.step(-(self.rows.len() as i32)),
            Key::End => self.step(self.rows.len() as i32),
            _ => {}
        }
    }
}

/// The list's state. Closed most of the time.
#[derive(Default)]
pub struct Picker {
    open: Option<Open>,
    keys: Vec<Key>,
}

impl Picker {
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Called before each frame: while the list is open, it gets the keys it uses. Releases still go
    /// through, so a key held when the list opened can't stay "down".
    pub fn take_keys(&mut self, raw: &mut egui::RawInput) {
        if self.open.is_none() {
            return;
        }
        let keys = &mut self.keys;
        raw.events.retain(|e| match e {
            egui::Event::Key { key, pressed, modifiers, .. } if LIST_KEYS.contains(key) && !modifiers.any() => {
                if *pressed {
                    keys.push(*key);
                }
                !*pressed
            }
            _ => true,
        });
    }

    /// Called after the Display menu: if the list wasn't drawn this frame, its menu has closed.
    pub fn end_frame(&mut self, disp: &mut Display, frame: u64) {
        if self.open.as_ref().is_some_and(|o| o.frame != frame) {
            self.close(disp);
        }
    }

    fn close(&mut self, disp: &mut Display) {
        self.open = None;
        self.keys.clear();
        disp.preview = None;
    }
}

/// The colour-map control for one of the display's choices.
pub fn show(ui: &mut egui::Ui, p: &Pal, picker: &mut Picker, disp: &mut Display, slot: Slot) {
    let frame = ui.ctx().cumulative_frame_nr();
    if picker.open.as_ref().is_some_and(|o| o.slot != slot) {
        picker.close(disp);
    }
    let mut committed = disp.map(slot);
    let mut reversed = committed.is_reversed();
    let shown = disp.shown(slot);
    let is_open = picker.is_open();
    let button = ui
        .horizontal(|ui| {
            let b = button(ui, p, shown, is_open);
            ui.checkbox(&mut reversed, "Reverse");
            b
        })
        .inner;
    if reversed != committed.is_reversed() {
        committed = committed.with_reversed(reversed);
        *disp.map_mut(slot) = committed;
    }
    if button.clicked() {
        if is_open {
            picker.close(disp);
            return;
        }
        picker.open = Some(Open::new(slot, committed, frame));
    }
    let keys = std::mem::take(&mut picker.keys);
    let Some(o) = picker.open.as_mut() else { return };
    o.frame = frame;
    let (mut choose, mut cancel) = (false, false);
    for k in keys {
        match k {
            Key::Enter => choose = true,
            Key::Escape => cancel = true,
            k => o.key(k),
        }
    }

    let height = (ui.ctx().content_rect().bottom() - button.rect.bottom() - 16.0).clamp(ROW * 5.0, ROW * VISIBLE_ROWS);
    let mut jump = None;
    if o.follow {
        let top = o.at as f32 * ROW;
        o.offset = if o.centre {
            top - (height - ROW) / 2.0
        } else if top < o.offset {
            top
        } else if top + ROW > o.offset + height {
            top + ROW - height
        } else {
            o.offset
        }
        .max(0.0);
        jump = Some(o.offset);
        (o.follow, o.centre) = (false, false);
    }

    let moved = ui.input(|i| i.pointer.delta() != Vec2::ZERO || i.smooth_scroll_delta != Vec2::ZERO);
    let mut clicked = None;
    let mut hovered = None;
    let list = egui::Area::new(egui::Id::NULL.with("colour map list")).order(egui::Order::Foreground).fixed_pos(button.rect.left_bottom() + vec2(0.0, 2.0)).constrain(true).show(ui.ctx(), |ui| {
        egui::Frame::popup(ui.style()).inner_margin(4.0).show(ui, |ui| {
            ui.set_width(LIST_WIDTH);
            ui.spacing_mut().item_spacing = Vec2::ZERO;
            let mut area = egui::ScrollArea::vertical().id_salt("colour map rows").max_height(height).auto_shrink([false, true]);
            if let Some(y) = jump {
                area = area.vertical_scroll_offset(y);
            }
            let out = area.show_rows(ui, ROW, o.rows.len(), |ui, range| {
                for i in range {
                    match o.rows[i] {
                        Row::Heading(name) => heading(ui, p, name),
                        Row::Map(m) => {
                            let r = map_row(ui, p, m.with_reversed(reversed), i == o.at, m == committed.with_reversed(false));
                            if r.hovered() {
                                hovered = Some(i);
                            }
                            if r.clicked() {
                                clicked = Some(i);
                            }
                        }
                    }
                }
            });
            o.offset = out.state.clamped_offset().y;
        });
    });
    ui.ctx().set_sublayer(ui.layer_id(), list.response.layer_id);
    if moved && let Some(i) = hovered {
        o.at = i;
    }
    if let Some(i) = clicked {
        o.at = i;
        choose = true;
    }
    let highlighted = o.map_at(o.at).map(|m| m.with_reversed(reversed));
    if choose {
        if let Some(m) = highlighted {
            *disp.map_mut(slot) = m;
        }
        picker.close(disp);
    } else if cancel || (list.response.clicked_elsewhere() && !button.hovered()) {
        picker.close(disp);
    } else {
        disp.preview = highlighted.filter(|m| *m != committed).map(|m| (slot, m));
    }
}

/// The button that opens the list.
fn button(ui: &mut egui::Ui, p: &Pal, m: Colormap, open: bool) -> Response {
    let (r, resp) = ui.allocate_exact_size(vec2(BUTTON_WIDTH, 24.0), Sense::click());
    let edge = if open {
        p.accent
    } else if resp.hovered() {
        p.text3
    } else {
        p.line2
    };
    let painter = ui.painter();
    painter.rect(r, 3.0, p.bg2, Stroke::new(1.0, edge), StrokeKind::Inside);
    gradient(painter, Rect::from_min_size(r.min + vec2(5.0, 6.0), vec2(58.0, 12.0)), m);
    painter.text(Pos2::new(r.left() + 69.0, r.center().y), Align2::LEFT_CENTER, m.name(), FontId::proportional(12.0), p.text);
    let c = Pos2::new(r.right() - 10.0, r.center().y);
    let arrow = vec![c + vec2(-4.0, -2.0), c + vec2(4.0, -2.0), c + vec2(0.0, 3.0)];
    painter.add(egui::Shape::convex_polygon(arrow, p.text2, Stroke::NONE));
    resp
}

fn heading(ui: &mut egui::Ui, p: &Pal, name: &str) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), ROW), Sense::hover());
    ui.painter().text(Pos2::new(r.left() + 6.0, r.bottom() - 5.0), Align2::LEFT_BOTTOM, name, FontId::proportional(11.0), p.text2);
}

fn map_row(ui: &mut egui::Ui, p: &Pal, m: Colormap, highlighted: bool, current: bool) -> Response {
    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), ROW), Sense::click());
    let painter = ui.painter();
    if highlighted {
        painter.rect_filled(r, 3.0, p.accent_bg);
        painter.rect_stroke(r, 3.0, Stroke::new(1.0, p.accent), StrokeKind::Inside);
    }
    gradient(painter, Rect::from_min_size(r.min + vec2(6.0, 5.0), vec2(92.0, ROW - 10.0)), m);
    painter.text(Pos2::new(r.left() + 106.0, r.center().y), Align2::LEFT_CENTER, m.name(), FontId::proportional(12.0), if current { p.text } else { p.text2 });
    if current {
        let c = Pos2::new(r.right() - 22.0, r.center().y);
        let stroke = Stroke::new(1.6, p.accent);
        painter.line_segment([c + vec2(-4.0, 0.0), c + vec2(-1.0, 3.5)], stroke);
        painter.line_segment([c + vec2(-1.0, 3.5), c + vec2(5.0, -4.0)], stroke);
    }
    resp
}

/// A strip of the map from left to right.
fn gradient(painter: &egui::Painter, r: Rect, m: Colormap) {
    const STEPS: usize = 48;
    let mut mesh = egui::Mesh::default();
    for k in 0..=STEPS {
        let t = k as f32 / STEPS as f32;
        let c = m.rgb((t * (m.len() - 1) as f32).round() as usize);
        let colour = Color32::from_rgb(c[0], c[1], c[2]);
        let x = r.left() + t * r.width();
        mesh.colored_vertex(Pos2::new(x, r.top()), colour);
        mesh.colored_vertex(Pos2::new(x, r.bottom()), colour);
        if k > 0 {
            let i = 2 * k as u32;
            mesh.add_triangle(i - 2, i - 1, i);
            mesh.add_triangle(i - 1, i, i + 1);
        }
    }
    painter.add(mesh);
}

#[cfg(test)]
mod tests {
    use super::*;
    use browse_core::Family;

    fn key_event(key: Key, pressed: bool) -> egui::Event {
        egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Default::default() }
    }

    #[test]
    fn every_map_of_the_family_is_listed_once() {
        for (slot, family) in [(Slot::Image, Family::Sequential), (Slot::Fft, Family::Sequential), (Slot::ImageResidual, Family::Diverging), (Slot::FftResidual, Family::Diverging), (Slot::Pattern, Family::Sequential)] {
            let listed: Vec<Colormap> = rows_for(slot).iter().filter_map(|r| if let Row::Map(m) = r { Some(*m) } else { None }).collect();
            let all: Vec<Colormap> = Colormap::all().filter(|m| m.family() == family).collect();
            assert_eq!(listed.len(), all.len());
            assert!(all.iter().all(|m| listed.contains(m)));
        }
    }

    #[test]
    fn the_list_opens_on_the_current_map_even_when_reversed() {
        let o = Open::new(Slot::Image, Colormap::TORCH.with_reversed(true), 0);
        assert_eq!(o.map_at(o.at), Some(Colormap::TORCH));
    }

    #[test]
    fn moving_passes_over_headings_and_stops_at_the_ends() {
        let mut o = Open::new(Slot::Image, Colormap::GREY, 0);
        o.key(Key::ArrowUp);
        assert_eq!(o.map_at(o.at), Some(Colormap::GREY));
        for _ in 0..200 {
            o.key(Key::ArrowDown);
            assert!(o.map_at(o.at).is_some());
        }
        assert_eq!(o.at, o.rows.len() - 1);
        o.key(Key::Home);
        assert_eq!(o.map_at(o.at), Some(Colormap::GREY));
        o.key(Key::End);
        assert_eq!(o.at, o.rows.len() - 1);
    }

    #[test]
    fn the_list_takes_its_keys_only_while_open() {
        let mut picker = Picker::default();
        let mut raw = egui::RawInput { events: vec![key_event(Key::ArrowDown, true)], ..Default::default() };
        picker.take_keys(&mut raw);
        assert_eq!(raw.events.len(), 1, "closed: the key is left for the rest of the program");

        picker.open = Some(Open::new(Slot::Image, Colormap::TORCH, 0));
        let mut raw = egui::RawInput { events: vec![key_event(Key::ArrowDown, true), key_event(Key::ArrowDown, false), key_event(Key::S, true)], ..Default::default() };
        picker.take_keys(&mut raw);
        assert_eq!(picker.keys, vec![Key::ArrowDown]);
        assert_eq!(raw.events.len(), 2, "the release and other keys still go through");
    }

    #[test]
    fn a_preview_never_changes_the_chosen_map() {
        let mut d = Display::new(Colormap::TORCH);
        d.preview = Some((Slot::Image, Colormap::INFERNO));
        assert_eq!(d.shown(Slot::Image), Colormap::INFERNO);
        assert_eq!(d.map(Slot::Image), Colormap::TORCH);
        assert_eq!(d.shown(Slot::Fft), Colormap::TORCH, "a preview applies to one view only");
        let mut picker = Picker { open: Some(Open::new(Slot::Image, Colormap::TORCH, 1)), keys: vec![] };
        picker.end_frame(&mut d, 2);
        assert!(!picker.is_open());
        assert_eq!(d.shown(Slot::Image), Colormap::TORCH, "closing the menu puts it back");
    }

    #[test]
    fn residuals_start_on_a_diverging_map_and_images_on_torch() {
        let d = Display::new(Colormap::TORCH);
        assert_eq!(d.map(Slot::Image), Colormap::TORCH);
        assert_eq!(d.map(Slot::Fft), Colormap::TORCH);
        for s in [Slot::ImageResidual, Slot::FftResidual] {
            assert_eq!(d.map(s), Colormap::ICEBURN);
            assert_eq!(s.family(), Family::Diverging);
        }
    }
}
