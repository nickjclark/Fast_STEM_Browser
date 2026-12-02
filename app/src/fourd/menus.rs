//! The 4D menus on the tools bar: Detectors, Decompose, Phase and 4D filters.

use eframe::egui::{self, RichText, Sense};
use fsb_engine::fourd::reduce::Method;
use fsb_engine::fourd::session::{ComKind, Source};

use super::detectors::{COLOURS, Det, DetShape, NewDet, Preset, next_colour, ring_text};
use crate::App;

impl App {
    /// The 4D menus on the tools bar, where the image filters' menus are: Detectors, Decompose,
    /// Phase and 4D filters. Laid out from the right-hand edge.
    pub(crate) fn fourd_menus(&mut self, ui: &mut egui::Ui) {
        ui.menu_button("4D filters", |ui| self.fourd_filters_menu(ui));
        ui.menu_button("Phase", |ui| self.fourd_phase_menu(ui));
        ui.menu_button("Decompose", |ui| self.fourd_decompose_menu(ui));
        ui.menu_button("Detectors", |ui| self.fourd_detectors_menu(ui));
    }

    fn fourd_detectors_menu(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let k = self.fourd_mrad_per_px();
        let f = &mut self.fourd;
        ui.set_min_width(280.0);
        let ready = f.s.held.is_some();
        // Ready-made detectors on the bright disc, by the convergence angle, first; then the
        // shapes to draw by hand, under Custom.
        let full = f.s.held.as_ref().map(|h| [h.det[0] * h.bin, h.det[1] * h.bin]);
        let disc = f.disc_c.zip(f.disc_r);
        let mut place = None;
        ui.horizontal(|ui| {
            for pr in Preset::ALL {
                let shape = disc.zip(full).and_then(|((c, r), full)| pr.shape(c, r, full));
                let tip = match &shape {
                    Some(DetShape::Ring { r0, r1, .. }) => ring_text(*r0, *r1, k),
                    _ if disc.is_some() => "Beyond the pattern".into(),
                    _ => "No bright disc found".into(),
                };
                let on = f.s.source == Source::Detector && f.dets.get(f.active).is_some_and(|d| d.preset == Some(pr));
                if ui.add_enabled(ready && shape.is_some(), egui::Button::selectable(on, pr.name())).on_hover_text(tip).clicked() {
                    place = shape.map(|s| (pr, s));
                }
            }
        });
        ui.label(RichText::new("Custom").color(p.text3));
        ui.horizontal(|ui| {
            for t in NewDet::ALL {
                if ui.add_enabled(ready, egui::Button::selectable(f.tool == Some(t), t.name())).clicked() {
                    f.tool = if f.tool == Some(t) { None } else { Some(t) };
                    f.open_poly = None;
                    ui.close();
                }
            }
        });
        if let Some((pr, shape)) = place {
            let i = match f.dets.iter().position(|d| d.preset == Some(pr)) {
                Some(i) => i,
                None => {
                    f.dets.push(Det { shape: shape.clone(), colour: next_colour(&f.dets), preset: Some(pr) });
                    f.dets.len() - 1
                }
            };
            f.dets[i].shape = shape;
            f.active = i;
            f.s.source = Source::Detector;
        }
        ui.horizontal(|ui| {
            ui.label("Convergence");
            if ui.add(egui::DragValue::new(&mut f.s.mrad).range(1.0..=100.0).speed(0.1).fixed_decimals(2).suffix(" mrad")).changed() {
                f.s.mrad_set = true;
            }
            let note = if f.s.mic.semi_angle.is_some() { "from the file" } else if f.s.mrad_set { "" } else { "not set: pixels" };
            ui.label(RichText::new(note).color(p.text3));
        });
        if !f.dets.is_empty() {
            ui.separator();
        }
        let mut remove = None;
        for (i, d) in f.dets.iter().enumerate() {
            ui.horizontal(|ui| {
                let c = COLOURS[d.colour % COLOURS.len()];
                let (r, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), Sense::hover());
                ui.painter().circle_filled(r.center(), 5.0, c);
                if ui.selectable_label(f.active == i && f.s.source == Source::Detector, d.name()).clicked() {
                    f.active = i;
                    f.s.source = Source::Detector;
                }
                if let DetShape::Ring { r0, r1, .. } = &d.shape {
                    ui.label(RichText::new(ring_text(*r0, *r1, k)).color(p.text2));
                }
                if ui.small_button("×").on_hover_text("Delete").clicked() {
                    remove = Some(i);
                }
            });
        }
        if let Some(i) = remove {
            f.remove_det(i);
        }
        ui.separator();
        ui.label(RichText::new("Centre of mass").color(p.text3));
        ui.horizontal(|ui| {
            for k in ComKind::ALL {
                if ui.add_enabled(ready, egui::Button::selectable(f.s.source == Source::Com(k), k.name())).clicked() {
                    f.s.source = Source::Com(k);
                }
            }
        });
        ui.label(RichText::new("DPC, four quadrants").color(p.text3));
        ui.horizontal(|ui| {
            for k in ComKind::ALL {
                if ui.add_enabled(ready, egui::Button::selectable(f.s.source == Source::Dpc(k), k.name())).clicked() {
                    f.s.source = Source::Dpc(k);
                }
            }
        });
        let mut auto = false;
        if let Some((deg, flip)) = &mut f.s.turn {
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(deg).range(0.0..=360.0).speed(0.2).fixed_decimals(1).prefix("Turn ").suffix("°"));
                ui.checkbox(flip, "Mirror");
                auto = ui.small_button("Auto").clicked();
            });
        }
        if auto {
            f.s.turn = None;
        }
    }

    fn fourd_decompose_menu(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let f = &mut self.fourd;
        ui.set_min_width(260.0);
        let ready = f.s.data_held.is_some() && f.s.comp_job.is_none();
        let mut run = None;
        ui.horizontal(|ui| {
            if ui.add_enabled(ready, egui::Button::new("PCA")).clicked() {
                run = Some(Method::Pca);
                ui.close();
            }
            if ui.add_enabled(ready, egui::Button::new("NMF")).clicked() {
                run = Some(Method::Nmf);
                ui.close();
            }
            ui.add(egui::DragValue::new(&mut f.s.want).range(1..=32).suffix(" components"));
        });
        if let (None, Some(e)) = (&f.s.comp_job, &f.s.comp_note) {
            ui.label(RichText::new(e).color(p.warn));
        }
        if let Some(r) = f.s.comps.clone() {
            let m = if r.method == Method::Pca { "PCA" } else { "NMF" };
            let fit = r.misfit.map_or(String::new(), |m| format!("  ·  misfit {:.1} %", m * 100.0));
            ui.label(RichText::new(format!("{m}  ·  {} × {} patterns{fit}", r.det[1], r.det[0])).color(p.text3));
            ui.horizontal(|ui| {
                ui.checkbox(&mut f.s.rebuild, "Rebuild from");
                if f.s.rebuild_n == 0 {
                    f.s.rebuild_n = r.patterns.len();
                }
                ui.add(egui::DragValue::new(&mut f.s.rebuild_n).range(1..=r.patterns.len().max(1)).suffix(" components"));
            });
        }
        if let Some(m) = run {
            self.fourd.s.reduce(m);
        }
    }

    fn fourd_phase_menu(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let f = &mut self.fourd;
        ui.set_min_width(300.0);
        let ready = f.s.held.is_some() && f.s.ssb_job.is_none() && f.s.guess_job.is_none();
        let mut run = false;
        let mut guess = false;
        ui.horizontal(|ui| {
            run = ui.add_enabled(ready, egui::Button::new("SSB")).clicked();
            guess = ui.add_enabled(ready, egui::Button::new("Guess")).clicked();
            if f.s.ssb.is_some() && ui.selectable_label(f.s.source == Source::Ssb, "Show phase").clicked() {
                f.s.source = Source::Ssb;
            }
        });
        if let (None, Some(e)) = (&f.s.ssb_job, &f.s.ssb_note) {
            ui.label(RichText::new(e).color(p.warn));
        }
        ui.separator();
        egui::Grid::new("ssb settings").num_columns(3).spacing([8.0, 4.0]).show(ui, |ui| {
            ui.label("Beam");
            ui.add(egui::DragValue::new(&mut f.s.kv).range(10.0..=1000.0).speed(1.0).suffix(" kV"));
            ui.end_row();
            ui.label("Convergence");
            if ui.add(egui::DragValue::new(&mut f.s.mrad).range(1.0..=100.0).speed(0.1).fixed_decimals(2).suffix(" mrad")).changed() {
                f.s.mrad_set = true;
            }
            ui.end_row();
            ui.label("Scan step");
            ui.add(egui::DragValue::new(&mut f.s.step_pm).range(1.0..=10000.0).speed(0.5).fixed_decimals(2).suffix(" pm"));
            ui.end_row();
            ui.label("Defocus");
            ui.add(egui::DragValue::new(&mut f.s.defocus_nm).range(-1000.0..=1000.0).speed(0.1).fixed_decimals(1).suffix(" nm"));
            ui.end_row();
            ui.label("A1");
            ui.add(egui::DragValue::new(&mut f.s.astig.0).range(-1000.0..=1000.0).speed(0.1).fixed_decimals(1).suffix(" nm"));
            ui.add(egui::DragValue::new(&mut f.s.astig.1).range(-180.0..=180.0).speed(0.5).fixed_decimals(0).suffix("°"));
            ui.end_row();
            ui.label("A2");
            ui.add(egui::DragValue::new(&mut f.s.trefoil.0).range(-10000.0..=10000.0).speed(1.0).fixed_decimals(0).suffix(" nm"));
            ui.add(egui::DragValue::new(&mut f.s.trefoil.1).range(-180.0..=180.0).speed(0.5).fixed_decimals(0).suffix("°"));
            ui.end_row();
            ui.label("Cs");
            ui.add(egui::DragValue::new(&mut f.s.cs_um).range(-10000.0..=10000.0).speed(0.5).fixed_decimals(1).suffix(" µm"));
            ui.end_row();
        });
        if run {
            self.fourd.s.ssb();
            ui.close();
        }
        if guess {
            self.fourd.s.guess();
            ui.close();
        }
    }

    fn fourd_filters_menu(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let f = &mut self.fourd;
        ui.set_min_width(240.0);
        let ready = f.s.raw_held.is_some() && f.s.prep_job.is_none();
        ui.add_enabled(ready, egui::Checkbox::new(&mut f.s.hot, "Hot pixels"));
        if let (true, Some((_, m))) = (f.s.hot, &f.s.hot_mask) {
            ui.label(RichText::new(format!("{} found", m.iter().filter(|v| **v).count())).color(p.text3));
        }
        ui.add_enabled(ready, egui::Checkbox::new(&mut f.s.centre, "Centre patterns"));
        ui.horizontal(|ui| {
            ui.label("Bin");
            for (b, name) in [(1usize, "Off"), (2, "2 × 2"), (4, "4 × 4")] {
                if ui.add_enabled(ready, egui::Button::selectable(f.s.bin.max(1) == b, name)).clicked() {
                    f.s.bin = b;
                }
            }
        });
        let before = (f.s.cross, f.s.cross_width);
        ui.horizontal(|ui| {
            ui.checkbox(&mut f.s.cross, "Cross");
            if f.s.cross {
                ui.add(egui::DragValue::new(&mut f.s.cross_width).range(1..=8).suffix(" px"));
            }
        });
        if (f.s.cross, f.s.cross_width) != before {
            f.mask_changed();
        }
        ui.separator();
        ui.checkbox(&mut f.filters, "Image filters on the virtual image");
    }
}
