//! The scan's mask on the pattern pane: the pixels left out shown over the pattern (Mask, among the
//! pane's buttons), and their settings in the pattern's right-click menu. The mask belongs to the
//! file's scan: everything made from the scan leaves those pixels out.

use eframe::egui::{self, Color32, Rect, RichText};
use fsb_engine::fourd::mask::{self, CrossMode, MaskSettings, Marks};
use fsb_engine::graph::Scan;

use super::{Around, FourDUi};

/// A left-out pixel's colour over the pattern, by what it is left out for.
fn colour(kind: u8) -> Color32 {
    if kind & mask::CROSS != 0 {
        Color32::from_rgba_unmultiplied(255, 190, 0, 150)
    } else if kind & mask::HOT != 0 {
        Color32::from_rgba_unmultiplied(255, 40, 40, 220)
    } else if kind & mask::BLINKING != 0 {
        Color32::from_rgba_unmultiplied(230, 0, 255, 220)
    } else if kind & mask::FILE != 0 {
        Color32::from_rgba_unmultiplied(0, 200, 255, 150)
    } else {
        Color32::TRANSPARENT
    }
}

/// The marks as a picture: each left-out pixel coloured by its kind, the rest clear.
fn marks_picture(m: &Marks) -> egui::ColorImage {
    egui::ColorImage::new([m.det[1], m.det[0]], m.kind.iter().map(|k| colour(*k)).collect())
}

impl FourDUi {
    /// The pixels `scan` leaves out, over the pattern drawn in `r` (the whole pattern on screen).
    pub(super) fn draw_mask(&mut self, scan: &Scan, ui: &egui::Ui, painter: &egui::Painter, r: Rect) {
        if self.hide_mask {
            return;
        }
        let Some(m) = &scan.marks else { return };
        let key = std::sync::Arc::as_ptr(m) as usize;
        if self.mask_tex.as_ref().is_none_or(|(k, _)| *k != key) {
            let t = ui.ctx().load_texture("4d mask", marks_picture(m), egui::TextureOptions::NEAREST);
            self.mask_tex = Some((key, t));
        }
        if let Some((_, t)) = &self.mask_tex {
            painter.image(t.id(), r, Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)), Color32::WHITE);
        }
    }

    /// The mask's settings, in the pattern's right-click menu: the cross (Auto finds it in the
    /// file; a number typed in stays), hot and blinking pixels, and how many each leaves out. The
    /// new settings if they were changed.
    pub(super) fn mask_menu(&mut self, env: &Around, ui: &mut egui::Ui) -> Option<MaskSettings> {
        let p = env.pal;
        let now = env.layers.mask_settings();
        let scan = env.layers.scan_now().and_then(|n| n.scan()).cloned();
        let used = scan.as_ref().and_then(|s| s.cross);
        let mut m = now;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Pixels left out").size(11.0).color(p.text3));
            let mut show = !self.hide_mask;
            if ui.checkbox(&mut show, "Show").changed() {
                self.hide_mask = !show;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Cross");
            for (mode, name) in [(CrossMode::Auto, "Auto"), (CrossMode::Off, "Off"), (CrossMode::On, "On")] {
                if ui.selectable_label(m.cross == mode, name).clicked() {
                    m.cross = mode;
                }
            }
        });
        if m.cross != CrossMode::Off {
            let found = [used.map(|c| c.x), used.map(|c| c.y), used.map(|c| c.width), used.map(|c| c.height)];
            egui::Grid::new("mask cross").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                let rows = [("Column", &mut m.x, found[0], 4096.0), ("Row", &mut m.y, found[1], 4096.0), ("Width", &mut m.width, found[2], 64.0), ("Height", &mut m.height, found[3], 64.0)];
                for (name, val, shown, most) in rows {
                    ui.label(name);
                    let auto = val.is_nan();
                    let mut v = if auto { shown.unwrap_or(0.0) } else { *val };
                    let text = if auto { " px  Auto" } else { " px" };
                    let r = ui.add(egui::DragValue::new(&mut v).range(0.0..=most).speed(0.5).fixed_decimals(1).suffix(text).update_while_editing(false));
                    if r.changed() {
                        *val = v;
                    }
                    ui.end_row();
                }
            });
            if [m.x, m.y, m.width, m.height].iter().any(|v| v.is_finite()) && ui.small_button("Auto").clicked() {
                (m.x, m.y, m.width, m.height) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
            }
        }
        ui.checkbox(&mut m.hot, "Hot pixels");
        ui.checkbox(&mut m.blinking, "Blinking pixels");
        if let Some(marks) = scan.as_ref().and_then(|s| s.marks.as_ref()) {
            let c = marks.counts();
            let mut parts = vec![format!("cross {}", c[1]), format!("hot {}", c[2]), format!("blinking {}", c[3])];
            if c[0] > 0 {
                parts.insert(0, format!("file {}", c[0]));
            }
            ui.label(RichText::new(parts.join(", ")).size(11.0).color(p.text3));
        }
        (m != now).then_some(m)
    }
}
