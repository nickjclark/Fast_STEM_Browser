//! Scripted checks of the layers (`--bench-layers`, `--bench-video`, `--bench-pca`), built only
//! with the `dev` feature. Nothing here runs unless one of those options is given. Kept beside the
//! layers because the checks read the panel's own state; what they keep between frames is in
//! `App::dev`.

use super::*;
use std::time::Instant;
use fsb_engine::filters::{Kind, ParamDef, Value, pca_layer};
use eframe::egui::Vec2;
use crate::App;
use crate::dev::{places, stats_json, trace};
use serde_json::json;

impl App {
    /// The scripted timing and control test (`--bench-layers`).
    pub(crate) fn bench_layers_step(&mut self, ctx: &egui::Context) {
        let Some(mut sc) = self.dev.script.take() else { return };
        let done = self.run_script(&mut sc, ctx);
        if done {
            // Impossible or missing timings fail the check: the file says why, and the program
            // ends with code 1.
            sc.res.insert("timing_ok".into(), sc.problems.is_empty().into());
            sc.res.insert("timing_problems".into(), sc.problems.clone().into());
            let text = serde_json::to_string_pretty(&serde_json::Value::Object(sc.res.clone())).unwrap();
            let _ = std::fs::write(&sc.out, &text);
            println!("{text}");
            if !sc.problems.is_empty() {
                eprintln!("TIMING CHECK FAILED:\n  {}", sc.problems.join("\n  "));
                std::process::exit(1);
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.dev.script = Some(sc);
    }

    pub(crate) fn run_script(&mut self, sc: &mut Script, ctx: &egui::Context) -> bool {
        ctx.request_repaint();
        let now = Instant::now();
        let el = now.duration_since(sc.t).as_secs_f64();
        let frame_ms = self.timing.frame_ms.back().copied().unwrap_or(0.0);
        let Some(src) = self.layers.source.clone() else { return false };
        let k = (src.id.0, src.id.1);
        match sc.step {
            0 => {
                // Wait for the image, then go through the filters one at a time.
                if self.pending.is_none() && el > 0.5 {
                    sc.res.insert("image".into(), format!("{} x {}", src.info.w, src.info.h).into());
                    sc.next(1);
                }
            }
            1 => {
                let Some(f) = self.layers.reg.filters.get(sc.filter).cloned() else {
                    sc.next(3);
                    return false;
                };
                if !f.available(&src.info) {
                    sc.filter += 1;
                    return false;
                }
                self.layers.clear_rows(k);
                let l = Layer::new(f.clone(), &src.info);
                // Drag the first slider visible with the default settings.
                sc.drag.param = drag_param(&l.params, &f, &src.info);
                let added = self.layers.add_row(k, l);
                self.layers.select_quietly(added);
                self.layers.link.dirty = true;
                self.drag_begin(&mut sc.drag);
                sc.next(2);
            }
            2 => {
                let name = self.layers.reg.filters[sc.filter].id();
                if self.drag_frame(&mut sc.drag, k, &src.info, frame_ms) {
                    let fr: Vec<f64> = sc.drag.frames.iter().skip(2).copied().collect();
                    sc.res.insert(format!("drag_{name}"), json!({"frame_ms": stats_json(&fr), "slider": sc.drag.param.is_some()}));
                    sc.next(70);
                }
            }
            70 => {
                // Wait for the final result on screen, and its FFT when the pane is open.
                let name = self.layers.reg.filters[sc.filter].id();
                let Some(end) = self.drag_wait(&mut sc.drag, &src, None) else { return false };
                eprintln!("{name}: done {}, errors {}, {el:.2} s, {:?}", end.done, end.errors, end.problems);
                sc.problems.extend(end.problems.into_iter().map(|p| format!("{name}: {p}")));
                if let Some(d) = sc.res.get_mut(&format!("drag_{name}")) {
                    d["timing"] = end.timing;
                }
                sc.filter += 1;
                sc.next(1);
            }
            3 => {
                // Real pointer input on the real controls: a stack of three layers.
                self.layers.clear_rows(k);
                for n in ["gaussian", "median", "flatten"] {
                    let l = Layer::new(self.layers.reg.get(n).unwrap(), &src.info);
                    let added = self.layers.add_row(k, l);
                    self.layers.select_quietly(added);
                }
                self.layers.link.dirty = true;
                sc.next(4);
            }
            4 if el > 0.4 => {
                // Drag the top row (last applied) to the bottom.
                let (Some(a), Some(b)) = (places::get("row0"), places::get("row2")) else { return false };
                let from = a.center();
                let to = Pos2::new(b.center().x, b.bottom() + 8.0);
                sc.events = drag_events(from, to, 12);
                sc.next(5);
            }
            5 if sc.events.is_empty() && el > 0.5 => {
                let names: Vec<&str> = self.layers.rows(k).iter().map(|l| l.filter.id()).collect();
                sc.res.insert("reorder_top_row_to_bottom".into(), json!({"order_first_applied_first": names, "ok": names == ["flatten", "gaussian", "median"]}));
                let e = places::at("eye0").center();
                sc.events = click_events(e);
                sc.next(6);
            }
            6 if sc.events.is_empty() && el > 0.3 => {
                // The eye of the top row (last applied, now "median") switched it off.
                let off: Vec<&str> = self.layers.rows(k).iter().filter(|l| !l.on).map(|l| l.filter.id()).collect();
                sc.res.insert("eye_click".into(), json!({"switched_off": off, "ok": off == ["median"]}));
                let e = places::at("del0").center();
                sc.events = click_events(e);
                sc.next(7);
            }
            7 if sc.events.is_empty() && el > 0.3 => {
                let names: Vec<&str> = self.layers.rows(k).iter().map(|l| l.filter.id()).collect();
                sc.res.insert("delete_click".into(), json!({"left": names, "ok": names == ["flatten", "gaussian"]}));
                // Select the Gaussian (now the top row) and drag its slider with the pointer.
                let id = self.layers.rows(k)[1].id;
                self.layers.select_quietly(id);
                sc.value0 = self.layers.rows(k)[1].params[0].num();
                sc.next(8);
            }
            8 if el > 0.3 => {
                let Some(r) = places::get("slider0") else { return false };
                sc.events = drag_events(Pos2::new(r.left() + r.width() * 0.3, r.center().y), Pos2::new(r.left() + r.width() * 0.7, r.center().y), 20);
                sc.next(9);
            }
            9 if sc.events.is_empty() && el > 0.8 => {
                let v = self.layers.rows(k)[1].params[0].num();
                let full = self.layers.settled(&self.pic.cmp);
                sc.res.insert("slider_drag_with_pointer".into(), json!({"sigma_before": sc.value0, "sigma_after": v, "ok": v != sc.value0, "full_result_after_release": full}));
                let group = self.layers.reg.grouped().into_iter().find(|g| g.1.iter().any(|f| f.id() == "sobel")).map(|g| g.0);
                let a = group.and_then(|g| places::get(&format!("menu_{g}"))).unwrap_or_else(|| places::at("add")).center();
                sc.value0 = self.layers.rows(k).len() as f64;
                sc.events = click_events_stay(a);
                sc.next(10);
            }
            10 if sc.events.is_empty() && el > 0.3 => {
                // The menu is open: click one of its items.
                let Some(r) = places::get("add_sobel") else {
                    sc.res.insert("add_menu".into(), json!({"ok": false, "why": "menu did not open"}));
                    sc.next(12);
                    return false;
                };
                sc.events = click_events(r.center());
                sc.next(11);
            }
            11 if sc.events.is_empty() && el > 0.3 => {
                let st = self.layers.rows(k);
                let top = st.last().map(|l| l.filter.id());
                sc.res.insert("add_menu".into(), json!({"top_layer": top, "ok": st.len() as f64 == sc.value0 + 1.0 && top == Some("sobel")}));
                sc.events = click_events(places::at("view_Before").center());
                sc.next(12);
            }
            12 if sc.events.is_empty() && el > 0.2 => {
                sc.res.insert("before_button".into(), json!({"ok": self.pic.cmp.mode == ViewMode::Before}));
                self.show_view(ViewMode::After);
                places::forget_if(|n| n.starts_with("add_"));
                sc.value0 = self.layers.rows(k).len() as f64;
                sc.events = click_events_stay(places::at("filters_menu").center());
                sc.next(14);
            }
            14 if sc.events.is_empty() && el > 0.25 => {
                let Some(r) = places::get("add_fourier_noise") else {
                    sc.res.insert("filters_menu".into(), json!({"ok": false, "why": "Filters menu did not open"}));
                    sc.next(16);
                    return false;
                };
                sc.events = click_events(r.center());
                sc.next(15);
            }
            15 if sc.events.is_empty() && el > 0.3 => {
                let st = self.layers.rows(k);
                let top = st.last().map(|l| l.filter.id());
                sc.res.insert("filters_menu".into(), json!({"top_layer": top, "ok": st.len() as f64 == sc.value0 + 1.0 && top == Some("fourier_noise")}));
                sc.next(16);
            }
            16 => {
                // The FFT filter: drag a cut-off line on its plot.
                self.layers.clear_rows(k);
                let l = Layer::new(self.layers.reg.get("fft").unwrap(), &src.info);
                sc.value0 = l.params[2].num();
                let added = self.layers.add_row(k, l);
                self.layers.select_quietly(added);
                places::forget("cut2");
                self.layers.link.dirty = true;
                sc.next(17);
            }
            17 if el > 0.5 => {
                let Some(r) = places::get("cut2") else {
                    sc.res.insert("fft_plot_cutoff_drag".into(), json!({"ok": false, "why": "no cut-off line drawn"}));
                    sc.next(19);
                    return false;
                };
                sc.events = drag_events(r.center(), r.center() + Vec2::new(-40.0, 0.0), 12);
                sc.next(18);
            }
            18 if sc.events.is_empty() && el > 0.6 => {
                let v = self.layers.rows(k)[0].params[2].num();
                let profile = self.layers.profile_for(&src, self.layers.rows(k)[0].id).is_some_and(|q| !q.power.is_empty());
                sc.res.insert("fft_plot_cutoff_drag".into(), json!({"period_before": sc.value0, "period_after": v, "ok": v > sc.value0, "radial_fft_drawn": profile, "full_result_after_release": self.layers.settled(&self.pic.cmp)}));
                // The band's slider: its upper handle dragged right, past the end of the track. The
                // sections above the filters are folded, as a user would, so that it is in view.
                (self.col.info, self.col.small, self.col.display) = (false, false, false);
                places::forget("range2");
                sc.next(51);
            }
            51 if el > 0.4 => {
                let Some(r) = places::get("range2") else {
                    sc.res.insert("fft_band_slider".into(), json!({"ok": false, "why": "no band slider in the row"}));
                    (self.col.info, self.col.small, self.col.display) = (true, true, true);
                    sc.next(19);
                    return false;
                };
                let p = self.layers.rows(k)[0].params.clone();
                sc.value0 = p[2].num();
                sc.value1 = p[3].num();
                let track = r.shrink2(Vec2::new(7.0, 0.0));
                let to_t = |v: f64, d: &ParamDef| match d.kind {
                    Kind::Num { min, max, .. } => ((v / min).ln() / (max / min).ln()) as f32,
                    _ => 0.5,
                };
                let defs = self.layers.rows(k)[0].filter.params(&src.info);
                let hx = track.left() + track.width() * to_t(sc.value1, &defs[3]);
                sc.events = drag_events(Pos2::new(hx, r.center().y), Pos2::new(r.right() + 60.0, r.center().y), 12);
                sc.next(50);
            }
            50 if sc.events.is_empty() && el > 0.6 => {
                let l = self.layers.rows(k)[0].clone();
                let (lo, hi) = (l.params[2].num(), l.params[3].num());
                let max = match l.filter.params(&src.info)[3].kind {
                    Kind::Num { max, .. } => max,
                    _ => f64::NAN,
                };
                // No settings bar: everything is in the row.
                let bar = self.settings_bar_wanted();
                let ok = lo == sc.value0 && hi > sc.value1 && (hi - max).abs() < 1e-9 * max && !bar;
                sc.res.insert("fft_band_slider".into(), json!({"smallest": [sc.value0, lo], "largest": [sc.value1, hi], "track_end": max, "settings_bar": bar, "ok": ok}));
                (self.col.info, self.col.small, self.col.display) = (true, true, true);
                sc.next(19);
            }
            19 => {
                // The mains layer reports what it measured.
                self.layers.clear_rows(k);
                self.layers.link.notes.clear();
                let l = Layer::new(self.layers.reg.get("mains").unwrap(), &src.info);
                let added = self.layers.add_row(k, l);
                self.layers.select_quietly(added);
                self.layers.link.dirty = true;
                sc.next(20);
            }
            20 => {
                let id = self.layers.pick.selected.unwrap();
                let note = self.layers.link.notes.get(&id).cloned();
                if note.is_some() || self.layers.link.errors.contains_key(&id) || el > 15.0 {
                    sc.res.insert("mains_layer".into(), json!({"ok": note.is_some(), "note": note, "error": self.layers.link.errors.get(&id)}));
                    sc.next(21);
                }
            }
            21 => {
                // Measuring with the pointer: Distance, dragged across the middle of the image.
                self.layers.clear_rows(k);
                self.layers.deselect();
                self.layers.link.dirty = true;
                self.measure.tool = Some(crate::tools::measure_ui::Tool::Distance);
                sc.next(22);
            }
            22 if el > 0.4 => {
                let Some(&(_, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Image(_))) else { return false };
                sc.value0 = self.pic.im.zoom as f64;
                sc.events = drag_events(r.center() - Vec2::new(100.0, 0.0), r.center() + Vec2::new(100.0, 0.0), 10);
                sc.next(23);
            }
            23 if sc.events.is_empty() && el > 0.3 => {
                let list = self.measure_list();
                let got = list.first().map(|(_, p)| (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]));
                // 200 points of drag at this zoom; the drag starts a little after the press.
                let want = 200.0 / sc.value0;
                let ok = list.len() == 1 && list[0].0 == crate::tools::measure_ui::Tool::Distance && got.is_some_and(|g| (g - want).abs() < 0.1 * want);
                sc.res.insert("measure_distance_drag".into(), json!({"measurements": list.len(), "length_px": got, "expected_px": want, "ok": ok}));
                sc.events = vec![vec![egui::Event::Key { key: egui::Key::Delete, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() }], vec![egui::Event::Key { key: egui::Key::Delete, physical_key: None, pressed: false, repeat: false, modifiers: Default::default() }], vec![]];
                sc.next(24);
            }
            24 if sc.events.is_empty() && el > 0.3 => {
                let left = self.measure_list().len();
                sc.res.insert("measure_delete_key".into(), json!({"left": left, "ok": left == 0}));
                // Angle: the first arm dragged, then a click for the second.
                self.measure.tool = Some(crate::tools::measure_ui::Tool::Angle);
                let Some(&(_, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Image(_))) else { return false };
                let mut ev = drag_events(r.center(), r.center() + Vec2::new(120.0, 0.0), 8);
                ev.pop();
                ev.extend(click_events_stay(r.center() + Vec2::new(0.0, -120.0)));
                sc.events = ev;
                sc.next(25);
            }
            25 if sc.events.is_empty() && el > 0.3 => {
                let list = self.measure_list();
                let angle = list.first().filter(|(t, p)| *t == crate::tools::measure_ui::Tool::Angle && p.len() == 3).and_then(|(_, p)| fsb_engine::measure::angle_at(p[0], p[1], p[2], &fsb_engine::measure::Scale::pixels()));
                sc.res.insert("measure_angle".into(), json!({"measurements": list.len(), "angle_deg": angle, "ok": list.len() == 1 && angle.is_some_and(|a| (a - 90.0).abs() < 5.0)}));
                // A line profile dragged slowly: the panel under the image keeps its height.
                self.measure.tool = Some(crate::tools::measure_ui::Tool::Profile);
                let Some(&(_, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Image(_))) else { return false };
                sc.value0 = places::get("measure_panel").map_or(0.0, |r| r.height() as f64);
                sc.events = drag_events(r.center() + Vec2::new(-150.0, 60.0), r.center() + Vec2::new(150.0, 60.0), 60);
                sc.next(36);
            }
            36 if sc.events.is_empty() && el > 0.3 => {
                let h = places::get("measure_panel").map_or(0.0, |r| r.height() as f64);
                let profiles = self.measure_list().iter().filter(|m| m.0 == crate::tools::measure_ui::Tool::Profile).count();
                sc.res.insert("measure_panel_keeps_height".into(), json!({"before": sc.value0, "after": h, "profiles": profiles, "ok": profiles == 1 && sc.value0 > 0.0 && (h - sc.value0).abs() < 2.0}));
                // Right-click on the profile's line: its menu, then Delete.
                sc.value0 = self.measure_list().len() as f64;
                let Some(&(_, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Image(_))) else { return false };
                let at = r.center() + Vec2::new(20.0, 60.0);
                let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Default::default() };
                sc.events = vec![vec![egui::Event::PointerMoved(at)], vec![egui::Event::PointerMoved(at)], vec![button(true)], vec![button(false)], vec![]];
                places::forget("measure_delete");
                sc.next(37);
            }
            37 if sc.events.is_empty() && el > 0.3 => {
                let Some(r) = places::get("measure_delete") else {
                    sc.res.insert("measure_right_click_delete".into(), json!({"ok": false, "why": "no menu"}));
                    self.measure.tool = None;
                    sc.next(26);
                    return false;
                };
                sc.events = click_events(r.center());
                sc.next(38);
            }
            38 if sc.events.is_empty() && el > 0.3 => {
                let left = self.measure_list().len() as f64;
                sc.res.insert("measure_right_click_delete".into(), json!({"before": sc.value0, "after": left, "ok": left == sc.value0 - 1.0}));
                self.measure.tool = None;
                sc.next(39);
            }
            39 => {
                // Distance on the FFT, swapped into the main area.
                sc.value1 = self.measure_list().len() as f64;
                self.swap_views();
                self.measure.tool = Some(crate::tools::measure_ui::Tool::Distance);
                sc.next(40);
            }
            40 if el > 0.8 => {
                let Some(&(part, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Fft(_))) else {
                    sc.res.insert("measure_on_fft".into(), json!({"ok": false, "why": "no FFT in the main area"}));
                    self.swap_views();
                    self.measure.tool = None;
                    sc.next(26);
                    return false;
                };
                let crate::picture::compare::Part::Fft(w) = part else { return false };
                // The picture, above the profiles' strip.
                let r = crate::picture::fft_pane::picture_and_strip(r, true).0;
                // The drag's length in cycles per pixel, as FFT measurements are kept: the view's
                // units (1/nm when calibrated) a point, over those units in a cycle per pixel.
                sc.value0 = self.fft.shown_of(w).map_or(0.0, |m| self.fft.view_of(&m).per_point(r) * 150.0 / crate::picture::fft_pane::unit_of(&m));
                sc.events = drag_events(r.center() + Vec2::new(-75.0, 40.0), r.center() + Vec2::new(75.0, 40.0), 10);
                sc.next(41);
            }
            41 if sc.events.is_empty() && el > 0.3 => {
                let on_fft = self.measure_on_fft();
                let list = self.measure_list();
                let got = list.first().map(|(_, p)| (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]));
                let want = sc.value0;
                let ok = on_fft && list.len() == 1 && want > 0.0 && got.is_some_and(|g| (g - want).abs() < 0.1 * want);
                self.swap_views();
                self.measure.tool = None;
                // The image's own measurements are a separate list.
                let on_image = self.measure_list().len();
                sc.res.insert("measure_on_fft".into(), json!({"measurements": list.len(), "g": got, "expected_g": want, "image_measurements": [sc.value1, on_image], "ok": ok && on_image as f64 == sc.value1}));
                sc.next(42);
            }
            42 if el > 0.5 => {
                // The small pane's zoom buttons: Fit, then 1:1.
                let Some(r) = places::get("small_fft_Fit") else {
                    sc.res.insert("fft_zoom_buttons".into(), json!({"ok": false, "why": "no Fit button on the small pane"}));
                    sc.next(26);
                    return false;
                };
                sc.events = click_events(r.center());
                sc.next(43);
            }
            43 if sc.events.is_empty() && el > 0.3 => {
                let small = self.pic.drawn.iter().find(|d| !d.2 && matches!(d.0, crate::picture::compare::Part::Fft(_))).map(|d| d.1);
                let m = self.fft.shown_of(crate::picture::compare::Which::Final);
                let (Some(rect), Some(m)) = (small, m) else {
                    sc.res.insert("fft_zoom_buttons".into(), json!({"ok": false, "why": "no FFT in the small pane"}));
                    sc.next(26);
                    return false;
                };
                let unit = crate::picture::fft_pane::unit_of(&m);
                let fit = self.fft.view_of(&m).span / (m.nyquist() * unit);
                sc.value0 = fit;
                sc.value1 = rect.width().min(rect.height()) as f64;
                let Some(r) = places::get("small_fft_1:1") else { return false };
                sc.events = click_events(r.center());
                sc.next(44);
            }
            44 if sc.events.is_empty() && el > 0.3 => {
                let Some(m) = self.fft.shown_of(crate::picture::compare::Which::Final) else { return false };
                let ppp = self.ctx.pixels_per_point() as f64;
                let v = self.fft.view_of(&m);
                let per_sample = m.df * crate::picture::fft_pane::unit_of(&m) * ppp;
                let actual = v.span / (sc.value1 / 2.0) / per_sample;
                let ok = (sc.value0 - 1.0).abs() < 1e-9 && (actual - 1.0).abs() < 0.02;
                sc.res.insert("fft_zoom_buttons".into(), json!({"fit_span_over_nyquist": sc.value0, "one_to_one_points_per_sample": actual, "ok": ok}));
                sc.next(60);
            }
            60 if el > 0.3 => {
                // Region statistics with each shape, drawn with the pointer.
                use crate::tools::measure_ui::Tool;
                use crate::tools::overlays::shapes::ShapeKind;
                self.measure_clear_for_script();
                self.measure.tool = Some(Tool::Region(ShapeKind::Rect));
                let Some(&(_, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Image(_))) else { sc.next(26); return false };
                let c = r.center();
                sc.events = drag_events(c + Vec2::new(-200.0, -150.0), c + Vec2::new(-60.0, -50.0), 8);
                sc.next(61);
            }
            61 if sc.events.is_empty() && el > 0.3 => {
                use crate::tools::measure_ui::Tool;
                use crate::tools::overlays::shapes::ShapeKind;
                self.measure.tool = Some(Tool::Region(ShapeKind::Circle));
                let Some(&(_, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Image(_))) else { sc.next(26); return false };
                let c = r.center();
                // From the centre out to the rim.
                sc.events = drag_events(c + Vec2::new(110.0, -100.0), c + Vec2::new(180.0, -100.0), 8);
                sc.next(62);
            }
            62..=65 if sc.events.is_empty() && el > 0.5 => {
                // A triangle clicked out corner by corner, closed on its first corner. The clicks are
                // spaced out so that none counts as a double-click.
                use crate::tools::measure_ui::Tool;
                use crate::tools::overlays::shapes::ShapeKind;
                self.measure.tool = Some(Tool::Region(ShapeKind::Polygon));
                let Some(&(_, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Image(_))) else { sc.next(26); return false };
                let c = r.center();
                let corners = [Vec2::new(-200.0, 40.0), Vec2::new(-60.0, 40.0), Vec2::new(-200.0, 140.0), Vec2::new(-200.0, 40.0)];
                sc.events = click_events_stay(c + corners[(sc.step - 62) as usize]);
                let next = sc.step + 1;
                sc.next(next);
            }
            66 if sc.events.is_empty() && el > 0.5 => {
                use crate::tools::overlays::shapes::{self, ShapeKind};
                let regions = self.measure_region_counts();
                let of = |k: ShapeKind| regions.iter().find(|x| x.0 == k).cloned();
                // The rectangle gives the pixel size of the picture the statistics read.
                let area = |k: ShapeKind, pts: &[[f64; 2]]| -> f64 {
                    let ring = shapes::outline(k, pts);
                    let n = ring.len();
                    (0..n).map(|i| ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1]).sum::<f64>().abs() / 2.0
                };
                let rect = of(ShapeKind::Rect);
                let per = rect.as_ref().and_then(|(k, p, n)| n.map(|n| area(*k, p) / n.max(1) as f64));
                let ratio = |k: ShapeKind| of(k).and_then(|(k, p, n)| Some(n? as f64 * per? / area(k, &p)));
                let (rc, rp) = (ratio(ShapeKind::Circle), ratio(ShapeKind::Polygon));
                let poly_corners = of(ShapeKind::Polygon).map(|x| x.1.len());
                let close = |x: Option<f64>| x.is_some_and(|v| (v - 1.0).abs() < 0.08);
                let ok = per.is_some_and(|v| v >= 0.9) && close(rc) && close(rp) && poly_corners == Some(3) && self.measure.tool.is_some();
                sc.res.insert("shape_regions".into(), json!({"regions": regions.len(), "image_px_per_counted_px": per, "circle_count_over_area": rc, "polygon_count_over_area": rp, "polygon_corners": poly_corners, "ok": ok}));
                // Drag the rectangle's far corner further out.
                self.measure.tool = None;
                let Some(&(_, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Image(_))) else { sc.next(26); return false };
                let Some((_, pts, _)) = rect else { sc.next(26); return false };
                let to_scr = |q: [f64; 2]| self.pic.im.to_screen(r, Vec2::new(q[0] as f32, q[1] as f32));
                let corner = to_scr(pts[1]);
                sc.value0 = (pts[1][0] - pts[0][0]).abs();
                sc.events = drag_events(corner, corner + Vec2::new(40.0, 30.0), 6);
                sc.next(67);
            }
            67 if sc.events.is_empty() && el > 0.3 => {
                use crate::tools::overlays::shapes::ShapeKind;
                let regions = self.measure_region_counts();
                let width = regions.iter().find(|x| x.0 == ShapeKind::Rect).map(|x| (x.1[1][0] - x.1[0][0]).abs());
                let grew = width.is_some_and(|w| w > sc.value0 * 1.05);
                sc.res.insert("shape_handle".into(), json!({"width_before": sc.value0, "width_after": width, "ok": grew}));
                // Right-click inside the circle, then Delete.
                let Some(&(_, r, _)) = self.pic.drawn.iter().find(|d| d.2 && matches!(d.0, crate::picture::compare::Part::Image(_))) else { sc.next(26); return false };
                let at = r.center() + Vec2::new(110.0, -100.0);
                let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Default::default() };
                sc.events = vec![vec![egui::Event::PointerMoved(at)], vec![egui::Event::PointerMoved(at)], vec![button(true)], vec![button(false)], vec![]];
                places::forget("measure_delete");
                sc.value0 = regions.len() as f64;
                sc.next(68);
            }
            68 if sc.events.is_empty() && el > 0.3 => {
                let Some(r) = places::get("measure_delete") else {
                    sc.res.insert("shape_delete".into(), json!({"ok": false, "why": "no menu"}));
                    sc.next(26);
                    return false;
                };
                sc.events = click_events(r.center());
                sc.next(69);
            }
            69 if sc.events.is_empty() && el > 0.3 => {
                use crate::tools::overlays::shapes::ShapeKind;
                let regions = self.measure_region_counts();
                let circle_left = regions.iter().any(|x| x.0 == ShapeKind::Circle);
                sc.res.insert("shape_delete".into(), json!({"before": sc.value0, "after": regions.len(), "ok": regions.len() as f64 == sc.value0 - 1.0 && !circle_left}));
                self.measure_clear_for_script();
                sc.next(26);
            }
            26 => {
                // Patch-PCA: the Peaks view, and the peaks following Peak distance as its slider
                // is dragged, without a run.
                self.layers.clear_rows(k);
                let l = Layer::new(self.layers.reg.get("patch_pca").unwrap(), &src.info);
                let id = self.layers.add_row(k, l);
                self.layers.set_selection(vec![id]);
                places::forget_if(|n| n.starts_with("view_") || n.starts_with("slider"));
                self.layers.link.dirty = true;
                sc.next(27);
            }
            27 if el > 0.5 => {
                let Some(r) = places::get("view_Peaks") else {
                    sc.res.insert("pca_peaks_view".into(), json!({"ok": false, "why": "no Peaks button on the bar"}));
                    sc.next(31);
                    return false;
                };
                sc.events = click_events(r.center());
                sc.next(28);
            }
            28 if sc.events.is_empty() && el > 1.0 => {
                let id = self.layers.selected_one().unwrap_or(0);
                let n = self.layers.extras.shown_for(id, Some(src.id)).and_then(|d| d.data.marks.as_ref().map(|m| m.points.len()));
                let view = self.pic.cmp.mode == ViewMode::Layer(fsb_engine::filters::ViewKind::Marks);
                sc.res.insert("pca_peaks_view".into(), json!({"peaks": n, "ok": view && n.is_some_and(|n| n > 0)}));
                sc.value0 = n.unwrap_or(0) as f64;
                let Some(r) = places::get("slider1") else {
                    sc.res.insert("pca_peaks_follow_distance".into(), json!({"ok": false, "why": "no Peak distance slider"}));
                    sc.next(31);
                    return false;
                };
                // Back to After, so that the drag has to open Peaks by itself.
                self.show_view(ViewMode::After);
                // Well to the right: a larger distance, so fewer peaks.
                sc.events = drag_events(Pos2::new(r.left() + r.width() * 0.45, r.center().y), Pos2::new(r.left() + r.width() * 0.8, r.center().y), 12);
                sc.next(29);
            }
            29 if sc.events.is_empty() && el > 1.0 => {
                let id = self.layers.selected_one().unwrap_or(0);
                let distance = self.layers.row(k, id).unwrap().params[1].num();
                let n = self.layers.extras.shown_for(id, Some(src.id)).and_then(|d| d.data.marks.as_ref().map(|m| (m.points.len(), m.text.clone())));
                let opened = self.pic.cmp.mode == ViewMode::Layer(fsb_engine::filters::ViewKind::Marks);
                let ok = opened && !distance.is_nan() && n.as_ref().is_some_and(|(c, _)| (*c as f64) < sc.value0);
                sc.res.insert("pca_peaks_follow_distance".into(), json!({"peaks_before": sc.value0, "distance_after": distance, "peaks_after": n.as_ref().map(|x| x.0), "label": n.map(|x| x.1), "peaks_view_opened": opened, "ok": ok}));
                // Split image: the pointer over the left half, echoed in the right.
                self.show_view(ViewMode::SplitImage);
                sc.next(45);
            }
            45 if el > 0.5 => {
                let halves: Vec<Rect> = self.pic.drawn.iter().filter(|d| d.2).map(|d| d.1).collect();
                let [a, b] = halves.as_slice() else {
                    sc.res.insert("cursor_echo".into(), json!({"ok": false, "why": "no split", "panes": halves.len()}));
                    sc.next(31);
                    return false;
                };
                let at = a.left_top() + Vec2::new(a.width() * 0.3, a.height() * 0.6);
                sc.value0 = (b.left() + a.width() * 0.3) as f64;
                sc.value1 = at.y as f64;
                sc.events = vec![vec![egui::Event::PointerMoved(at)], vec![egui::Event::PointerMoved(at)], vec![]];
                sc.next(46);
            }
            46 if sc.events.is_empty() && el > 0.2 => {
                let e = places::get("cursor_echo").filter(|r| r.is_positive());
                let ok = e.is_some_and(|r| (r.center().x as f64 - sc.value0).abs() < 1.5 && (r.center().y as f64 - sc.value1).abs() < 1.5);
                sc.res.insert("cursor_echo".into(), json!({"echo": e.map(|r| [r.center().x, r.center().y]), "expected": [sc.value0, sc.value1], "ok": ok}));
                self.show_view(ViewMode::After);
                // Run Patch-PCA, for its component bar.
                let id = self.layers.selected_one().unwrap_or(0);
                self.layers.runs.slow_want.insert(BoxId(id));
                places::forget("component_plot");
                sc.next(47);
            }
            47 => {
                let id = self.layers.selected_one().unwrap_or(0);
                let done = self.layers.engine.run_status(BoxId(id)).is_some_and(|x| x.complete && !x.running);
                let scree = self.layers.engine.run_detail(BoxId(id)).map_or(0, |d| d.0.scree.len());
                let plot = places::get("component_plot");
                if let (true, Some(r)) = (done && scree > 4 && el > 0.5, plot) {
                    // The handle dragged to three components.
                    let area = r.shrink2(Vec2::new(4.0, 6.0));
                    let bw = area.width() / scree as f32;
                    let from = Pos2::new(area.left() + 6.0 * bw, area.center().y);
                    let to = Pos2::new(area.left() + 3.0 * bw, area.center().y);
                    sc.value0 = scree as f64;
                    sc.events = drag_events(from, to, 12);
                    sc.next(48);
                } else if el > 90.0 {
                    sc.res.insert("component_handle".into(), json!({"ok": false, "why": "no component plot within 90 s", "finished": done, "scree": scree}));
                    sc.next(31);
                }
            }
            48 if sc.events.is_empty() && el > 0.5 => {
                let id = self.layers.selected_one().unwrap_or(0);
                let kept = self.layers.row(k, id).unwrap().params[fsb_engine::filters::pca_layer::COMPONENTS_PARAM].num();
                let plot = places::get("component_plot").map(|r| [r.left(), r.top(), r.right(), r.bottom()]);
                sc.res.insert("component_handle".into(), json!({"kept_after_drag": kept, "plot": plot, "ok": kept == 3.0}));
                // A click on the second bar: that component's map.
                let Some(r) = places::get("component_plot") else { sc.next(31); return false };
                let area = r.shrink2(Vec2::new(4.0, 6.0));
                let bw = area.width() / sc.value0 as f32;
                sc.events = click_events(Pos2::new(area.left() + 1.5 * bw, area.center().y));
                sc.next(49);
            }
            49 if sc.events.is_empty() && el > 0.3 => {
                let maps = self.pic.cmp.mode == ViewMode::Layer(fsb_engine::filters::ViewKind::Maps);
                let c = self.layers.extras.map_component;
                sc.res.insert("component_bar_click".into(), json!({"maps_view": maps, "component": c, "ok": maps && c == 1}));
                self.show_view(ViewMode::After);
                sc.next(31);
            }
            31 => {
                // The Original row: a click shows the file's own image, a second goes back.
                let Some(r) = places::get("original") else {
                    sc.res.insert("original_row".into(), json!({"ok": false, "why": "no Original row"}));
                    sc.next(35);
                    return false;
                };
                sc.events = click_events(r.center());
                sc.next(32);
            }
            32 if sc.events.is_empty() && el > 0.3 => {
                let (on, raw) = (self.layers.pick.original_selected(), !self.layers.showing_result());
                let r = places::at("original");
                sc.events = click_events(r.center());
                sc.value0 = f64::from(u8::from(on && raw));
                sc.next(33);
            }
            33 if sc.events.is_empty() && el > 0.3 => {
                let back = !self.layers.pick.original_selected() && self.layers.showing_result();
                sc.res.insert("original_row".into(), json!({"shows_the_original": sc.value0 == 1.0, "second_click_goes_back": back, "ok": sc.value0 == 1.0 && back}));
                sc.next(80);
            }
            80 => {
                // Strain (GPA): its two spots picked on the FFT beside the image with + Spots, one
                // dragged off its spot and let go, then + Hexagon.
                self.layers.clear_rows(k);
                let l = Layer::new(self.layers.reg.get("gpa").unwrap(), &src.info);
                let id = self.layers.add_row(k, l);
                self.layers.set_selection(vec![id]);
                self.show_view(ViewMode::After);
                places::forget_if(|n| n.starts_with("gpa_"));
                self.layers.link.dirty = true;
                sc.next(81);
            }
            81 if el > 0.5 => {
                // The FFT's picture, above its profiles.
                let pane = self.pic.drawn.iter().find(|d| d.0 == crate::picture::compare::Part::Fft(Which::Before) && d.2).map(|d| crate::picture::fft_pane::picture_and_strip(d.1, true).0);
                let (map, m, tool) = (self.layers.extras.gpa.fft.get(), self.fft.current_before(), places::get("gpa_spots"));
                let (Some(rect), Some(map), Some(m), Some(tool)) = (pane, map, m, tool) else {
                    if el > 30.0 {
                        let why = format!("FFT beside: {}, FFT for snapping: {}", pane.is_some(), self.layers.extras.gpa.fft.get().is_some());
                        sc.res.insert("strain_spots".into(), json!({"ok": false, "why": why}));
                        sc.next(35);
                    }
                    return false;
                };
                // The strongest spot past the centre's glare, and the next strongest not in line
                // with it, on screen.
                let peaks = map.strongest(0.02, 0.4, 12);
                let a = peaks.first().map(|p| p.freq);
                let b = a.and_then(|a| peaks.iter().map(|p| p.freq).find(|q| !crate::filter_tools::fft_spots::in_line(a, *q)));
                // A third, for spot 2 to be dragged onto.
                let c = a.zip(b).and_then(|(a, b)| peaks.iter().map(|p| p.freq).find(|q| *q != b && !crate::filter_tools::fft_spots::in_line(a, *q) && !crate::filter_tools::fft_spots::in_line(b, *q)));
                let (Some(a), Some(b), Some(c)) = (a, b, c) else {
                    sc.res.insert("strain_spots".into(), json!({"ok": false, "why": "no three spots in the FFT"}));
                    sc.next(35);
                    return false;
                };
                let (view, unit) = (self.fft.view_of(&m), crate::picture::fft_pane::unit_of(&m));
                let on_screen = |f: [f64; 2]| view.to_screen(rect, [f[0] * unit, f[1] * unit]);
                sc.store = json!({"clicked": [a, b], "third": c, "rect": [rect.left(), rect.top(), rect.right(), rect.bottom()]});
                sc.events = click_events(tool.center());
                sc.events.extend(click_events(on_screen(a)));
                sc.events.extend(click_events(on_screen(b)));
                sc.next(82);
            }
            82 if sc.events.is_empty() && el > 1.5 => {
                let id = self.layers.selected_one().unwrap_or(0);
                let spots = self.layers.row(k, id).and_then(|l| fsb_engine::filters::gpa::spots(&l.params));
                let f = |v: &serde_json::Value| [v[0].as_f64().unwrap_or(0.0), v[1].as_f64().unwrap_or(0.0)];
                let clicked = [f(&sc.store["clicked"][0]), f(&sc.store["clicked"][1])];
                let error = self.layers.link.errors.get(&id).cloned();
                // Spot 1 and spot 2 are the two clicked, in order, to within a bin of the FFT.
                let bin = 1.0 / src.info.w.max(1) as f64;
                let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < bin;
                let ok = spots.is_some_and(|g| near(g[0], clicked[0]) && near(g[1], clicked[1])) && error.is_none();
                sc.res.insert("strain_spots".into(), json!({"clicked": clicked, "spots": spots, "error": error, "ok": ok}));
                let (Some(g), Some(m)) = (spots, self.fft.current_before()) else {
                    sc.next(35);
                    return false;
                };
                let r = f(&sc.store["rect"]);
                let r2 = [sc.store["rect"][2].as_f64().unwrap_or(0.0), sc.store["rect"][3].as_f64().unwrap_or(0.0)];
                let rect = Rect::from_min_max(Pos2::new(r[0] as f32, r[1] as f32), Pos2::new(r2[0] as f32, r2[1] as f32));
                let (view, unit) = (self.fft.view_of(&m), crate::picture::fft_pane::unit_of(&m));
                // Spot 2 dragged to a few points off the third spot: let go, it goes onto it.
                let at = view.to_screen(rect, [g[1][0] * unit, g[1][1] * unit]);
                let c = f(&sc.store["third"]);
                let to = view.to_screen(rect, [c[0] * unit, c[1] * unit]) + Vec2::new(3.0, -2.0);
                // For + Hexagon after: the first spot's mirror, a spot of the FFT away from the two.
                let mirror = view.to_screen(rect, [-clicked[0][0] * unit, -clicked[0][1] * unit]);
                sc.store["mirror_on_screen"] = json!([mirror.x, mirror.y]);
                sc.events = drag_events(at, to, 12);
                sc.next(83);
            }
            83 if sc.events.is_empty() && el > 1.0 => {
                let id = self.layers.selected_one().unwrap_or(0);
                let spots = self.layers.row(k, id).and_then(|l| fsb_engine::filters::gpa::spots(&l.params));
                let c = [sc.store["third"][0].as_f64().unwrap_or(0.0), sc.store["third"][1].as_f64().unwrap_or(0.0)];
                let bin = 1.0 / src.info.w.max(1) as f64;
                let off = spots.map(|g| (g[1][0] - c[0]).hypot(g[1][1] - c[1]) / bin);
                sc.res.insert("strain_drag_snaps".into(), json!({"third_spot": c, "spots_after": spots, "bins_from_the_third": off, "ok": off.is_some_and(|d| d < 0.5)}));
                // + Hexagon from the first spot's mirror: a lattice's first two spots, not in line.
                let q = Pos2::new(sc.store["mirror_on_screen"][0].as_f64().unwrap_or(0.0) as f32, sc.store["mirror_on_screen"][1].as_f64().unwrap_or(0.0) as f32);
                sc.store["before_hexagon"] = json!(spots);
                sc.events = click_events(places::at("gpa_hexagon").center());
                sc.events.extend(click_events(q));
                sc.next(84);
            }
            84 if sc.events.is_empty() && el > 1.5 => {
                let id = self.layers.selected_one().unwrap_or(0);
                let spots = self.layers.row(k, id).and_then(|l| fsb_engine::filters::gpa::spots(&l.params));
                let error = self.layers.link.errors.get(&id).cloned();
                let changed = json!(spots) != sc.store["before_hexagon"];
                let ok = changed && spots.is_some_and(|g| !crate::filter_tools::fft_spots::in_line(g[0], g[1])) && error.is_none();
                sc.res.insert("strain_hexagon".into(), json!({"spots": spots, "changed": changed, "error": error, "ok": ok}));
                sc.next(35);
            }
            35 => return true,
            _ => {}
        }
        false
    }

    /// Scripted pointer events, delivered one per frame.
    pub(crate) fn script_events(&mut self, raw: &mut egui::RawInput) {
        if let Some(b) = &mut self.dev.video {
            if !b.events.is_empty() {
                raw.events.extend(b.events.remove(0));
            }
        }
        if let Some(sc) = &mut self.dev.script {
            if let Some(ev) = sc.events.first().cloned() {
                sc.events.remove(0);
                raw.events.extend(ev);
            }
        }
    }
}

impl LayerPanel {
    /// Puts a fixed graph on the image `k` (`--graph-demo`): `mix` (the first two channels into a
    /// Mix), `bands` (the FFT filter's Low, Band and High, a Gaussian on High, and all of them
    /// into a Mix that adds them as they are) or `overlay` (the first channel twice, white and red) or `branches` (a Gaussian, a Median and a Wiener
    /// filter, each off the channel).
    pub(crate) fn graph_demo(&mut self, name: &str, k: (u64, usize)) {
        use fsb_engine::graph::{DataKind, InRef, Mix, Node, Overlay, OutRef, What};
        let Some(info) = self.source.as_ref().map(|s| s.info.clone()) else { return };
        self.begin_list(k);
        let Some(channel) = self.channel_out(k) else { return };
        let keys = self.channel_keys(k.0).to_vec();
        let layer = |p: &LayerPanel, id: &str| Layer::new(p.reg.get(id).expect("a filter of that name"), &info);
        let (gaussian, median, wiener, fft) = (layer(self, "gaussian"), layer(self, "median"), layer(self, "local_wiener"), layer(self, "fft"));
        let twelve: Vec<Layer> = (0..12)
            .map(|i| {
                let mut l = layer(self, "gaussian");
                l.params[0] = Value::Num(0.5 + 0.25 * i as f64);
                l
            })
            .collect();
        let pca = [layer(self, "patch_pca"), layer(self, "patch_pca")];
        let mix = |normalise: bool| Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(usize::from(normalise))]);
        let Some(r) = self.book.recipes.get_mut(&k.0) else { return };
        let file = channel.node;
        let shows = match name {
            "mix" => {
                let node = mix(true);
                let id = node.id;
                let second = keys.get(1).or(keys.first()).cloned().unwrap_or_default();
                r.edit(|g| {
                    g.add(node);
                    for key in [keys.first().cloned().unwrap_or_default(), second] {
                        let _ = g.connect(OutRef::new(file, &key), DataKind::Image, InRef { node: id, input: Mix::IN });
                    }
                });
                Some(OutRef::new(id, Mix::RESULT))
            }
            "bands" => {
                let node = mix(false);
                let id = node.id;
                let (fft_id, gaussian_id) = (BoxId(fft.id), BoxId(gaussian.id));
                r.edit(|g| {
                    g.add_chain(channel.clone(), std::slice::from_ref(&fft));
                    g.add_chain(OutRef::new(fft_id, "high"), std::slice::from_ref(&gaussian));
                    g.add(node);
                    for from in [OutRef::new(fft_id, "low"), OutRef::new(fft_id, "band"), OutRef::new(gaussian_id, "result")] {
                        let _ = g.connect(from, DataKind::Image, InRef { node: id, input: Mix::IN });
                    }
                });
                Some(OutRef::new(id, Mix::RESULT))
            }
            // The first channel twice, white and red, each from 0 to 255: a picture whose colours can be worked out.
            "overlay" => {
                let node = Node::new(What::Box(Arc::new(Overlay)), vec![Value::Choice(1)]);
                let id = node.id;
                let first = keys.first().cloned().unwrap_or_default();
                r.edit(|g| {
                    g.add(node);
                    for colour in [6, 0] {
                        let _ = g.connect(OutRef::new(file, &first), DataKind::Image, InRef { node: id, input: Overlay::IN });
                        let at = g.wires_into(InRef { node: id, input: Overlay::IN }).len() - 1;
                        g.set_wire(InRef { node: id, input: Overlay::IN }, at, vec![Value::Num(1.0), Value::Choice(colour), Value::Num(0.0), Value::Num(255.0)]);
                    }
                });
                Some(OutRef::new(id, Overlay::PICTURE))
            }
            // Patch-PCA on each of the first two channels, as two branches.
            "two_runs" => {
                r.edit(|g| {
                    for (l, key) in pca.iter().zip(&keys) {
                        g.add_chain(OutRef::new(file, key), std::slice::from_ref(l));
                    }
                });
                None
            }
            "twelve" => {
                r.edit(|g| {
                    for l in &twelve {
                        g.add_chain(channel.clone(), std::slice::from_ref(l));
                    }
                });
                None
            }
            "branches" => {
                r.edit(|g| {
                    for l in [&gaussian, &median, &wiener] {
                        g.add_chain(channel.clone(), std::slice::from_ref(l));
                    }
                });
                None
            }
            other => {
                eprintln!("No graph called {other}");
                return;
            }
        };
        r.settle_ends();
        self.link.dirty = true;
        if shows.is_some() {
            self.look_at(k.0, shows);
        }
    }

    /// Asks for a slow layer's run, as its button does; with `again`, after stopping its last run and
    /// forgetting what was kept, so that the run does all its work again.
    pub(crate) fn busy_run(&mut self, id: u64, again: bool) {
        if again {
            self.engine.stop_run(BoxId(id));
            self.engine.forget_results();
            self.reg.filters.iter().for_each(|f| f.forget_kept());
        }
        self.runs.slow_want.insert(BoxId(id));
        self.link.dirty = true;
    }

    /// The image the layers are of.
    pub(crate) fn busy_source(&self) -> Option<Arc<super::asking::Source>> {
        self.source.clone()
    }

    /// The layer or box selected.
    pub(crate) fn busy_selected(&self) -> Option<u64> {
        self.pick.selected
    }

    /// The picture is to be worked out again.
    pub(crate) fn busy_dirty(&mut self) {
        self.link.dirty = true;
    }

    /// Brings the line through this box onto the screen, with the box selected.
    pub(crate) fn busy_show(&mut self, file: u64, id: u64) {
        self.look_at(file, Some(fsb_engine::graph::OutRef::new(BoxId(id), "result")));
        self.select_quietly(id);
        self.link.dirty = true;
    }

    /// What the picture is of.
    pub(crate) fn busy_shown(&self, file: u64) -> Option<fsb_engine::graph::OutRef> {
        self.recipe(file)?.shown().cloned()
    }

    /// Brings this output onto the screen.
    pub(crate) fn busy_look(&mut self, file: u64, out: fsb_engine::graph::OutRef) {
        self.look_at(file, Some(out));
        self.link.dirty = true;
    }

    /// How many channels the file has.
    pub(crate) fn channel_count(&self, file: u64) -> usize {
        self.channel_keys(file).len()
    }

    /// The canvas's small pictures are still being made.
    pub(crate) fn small_pending(&self) -> bool {
        let Some(src) = self.source.as_ref() else { return false };
        let Some(a) = self.asking(src) else { return false };
        self.small_wanted(&a).iter().any(|w| !self.pick.canvas.has_small(&w.0))
    }

    /// The selected layer's extras are still being worked out.
    pub(crate) fn tool_busy(&self) -> bool {
        self.extras.bragg.fft.busy() || self.extras.gpa.fft.busy() || self.extras.data_job.is_some()
    }

    /// The filters have run on every frame of the series `s` that they keep, where they run on
    /// the whole of it (for `--screenshot`).
    pub(crate) fn video_settled(&self, s: &Loaded) -> bool {
        let Some(src) = self.source.as_ref().filter(|x| (x.id.0, x.id.1) == (s.key, s.channel)) else { return true };
        let file = (src.id.0, src.id.1);
        let layers = self.as_layers(file);
        if !layers.iter().any(|l| l.on) {
            return self.runs.video_key.is_none();
        }
        if s.nframes < 2 || !s.complete || !self.runs_as_video(file, &layers) {
            return true;
        }
        self.runs.video_key.is_some() && self.runs.video_key == self.whole_key(file) && self.runs.video.status().is_some_and(|x| x.finished)
    }
}

pub(crate) fn click_events(p: Pos2) -> Vec<Vec<egui::Event>> {
    let button = |pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    vec![vec![egui::Event::PointerMoved(p)], vec![egui::Event::PointerMoved(p)], vec![button(true)], vec![button(false)], vec![egui::Event::PointerMoved(p + Vec2::new(0.0, 400.0))]]
}

/// A click that leaves the pointer where it is (so a menu stays open).
pub(crate) fn click_events_stay(p: Pos2) -> Vec<Vec<egui::Event>> {
    let button = |pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    vec![vec![egui::Event::PointerMoved(p)], vec![egui::Event::PointerMoved(p)], vec![button(true)], vec![button(false)]]
}

pub(crate) fn drag_events(a: Pos2, b: Pos2, steps: usize) -> Vec<Vec<egui::Event>> {
    let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    let mut v = vec![vec![egui::Event::PointerMoved(a)], vec![egui::Event::PointerMoved(a)], vec![button(a, true)]];
    for s in 1..=steps {
        v.push(vec![egui::Event::PointerMoved(a + (b - a) * (s as f32 / steps as f32))]);
    }
    v.push(vec![egui::Event::PointerMoved(b)]);
    v.push(vec![button(b, false)]);
    v.push(vec![egui::Event::PointerMoved(b + Vec2::new(0.0, 300.0))]);
    v
}


/// State of the scripted run.
pub(crate) struct Script {
    pub(crate) out: std::path::PathBuf,
    pub(crate) step: u32,
    pub(crate) t: Instant,
    pub(crate) filter: usize,
    /// The slider drag being timed.
    pub(crate) drag: Drag,
    pub(crate) events: Vec<Vec<egui::Event>>,
    pub(crate) value0: f64,
    pub(crate) value1: f64,
    pub(crate) res: serde_json::Map<String, serde_json::Value>,
    /// Impossible or missing timings: the check fails if there are any.
    pub(crate) problems: Vec<String>,
    /// What a check keeps between its steps.
    pub(crate) store: serde_json::Value,
}

impl Script {
    pub(crate) fn new(out: std::path::PathBuf) -> Self {
        trace::start();
        places::start();
        Script { out, step: 0, t: Instant::now(), filter: 0, drag: Drag::new(), events: vec![], value0: 0.0, value1: 0.0, res: Default::default(), problems: vec![], store: serde_json::Value::Null }
    }
    pub(crate) fn next(&mut self, s: u32) {
        self.step = s;
        self.t = Instant::now();
    }
}

// ---------------------------------------------------------------- one slider drag, timed

/// One slider dragged and let go, timed: `--bench-layers` makes one for each filter and
/// `--bench-busy` makes one while other work goes on.
pub(crate) struct Drag {
    /// The slider dragged: its place in the layer's settings and its range.
    pub(crate) param: Option<(usize, f64, f64, bool)>,
    /// The window's frame times from the start of the drag.
    pub(crate) frames: Vec<f64>,
    /// When the drag began.
    pub(crate) started: Instant,
    /// When the slider last moved.
    pub(crate) moved_at: Instant,
    /// T0 of letting the slider go.
    pub(crate) release: Instant,
    /// When the wait for the final result began.
    pub(crate) waiting: Instant,
    /// The layer is slow (runs only when asked).
    pub(crate) slow: bool,
}

impl Drag {
    pub(crate) fn new() -> Drag {
        Drag { param: None, frames: vec![], started: Instant::now(), moved_at: Instant::now(), release: Instant::now(), waiting: Instant::now(), slow: false }
    }
}

/// What a drag measured once its final result was drawn (or it gave up waiting).
pub(crate) struct DragEnd {
    pub(crate) timing: serde_json::Value,
    pub(crate) problems: Vec<String>,
    pub(crate) done: bool,
    pub(crate) errors: bool,
}

/// The first slider of the layer that is shown with its default settings: its place and range.
pub(crate) fn drag_param(params: &[Value], f: &Arc<dyn Filter>, info: &ImageInfo) -> Option<(usize, f64, f64, bool)> {
    f.params(info).iter().enumerate().find_map(|(i, d)| {
        let shown = d.show_if.is_none_or(|(c, a)| a.contains(&params[c].choice()));
        match d.kind {
            Kind::Num { min, max, log, .. } if shown => Some((i, min, max, log)),
            _ => None,
        }
    })
}

impl App {
    /// The layer is selected and in place: the drag starts. Without a slider, adding the layer is
    /// what is timed.
    pub(crate) fn drag_begin(&mut self, d: &mut Drag) {
        self.layers.link.dragging_slider = d.param.is_some();
        d.frames.clear();
        trace::take();
        trace::released();
        d.started = Instant::now();
        d.release = d.started;
        d.moved_at = d.started;
    }

    /// One frame of the drag of the selected layer: a slow sweep through the middle of the range,
    /// a new value every 16 ms as a mouse gives, and after 1.2 s the slider is let go on a value
    /// the sweep never reached, so that its full result can't have been worked out during a pause
    /// and, with the results held forgotten, isn't in the cache. Gives true on the frame it is
    /// let go.
    pub(crate) fn drag_frame(&mut self, d: &mut Drag, k: (u64, usize), info: &ImageInfo, frame_ms: f64) -> bool {
        d.frames.push(frame_ms);
        let now = Instant::now();
        let el = now.duration_since(d.started).as_secs_f64();
        let id = self.layers.pick.selected.unwrap();
        let release = el > 1.2;
        let t = if release { 0.85 } else { 0.5 + 0.2 * (el * 2.5).sin() };
        let move_now = release || now >= d.moved_at + std::time::Duration::from_millis(16);
        if let (true, Some((pi, min, max, log)), Some(l)) = (move_now, d.param, self.layers.row(k, id)) {
            d.moved_at = now;
            let v = if log { (min.ln() + t * (max.ln() - min.ln())).exp() } else { min + t * (max - min) };
            let v = if matches!(l.filter.params(info)[pi].kind, Kind::Num { int: true, .. }) { v.round() } else { v };
            self.layers.set_param(k, id, pi, Value::Num(v));
            self.layers.link.dirty = true;
            if !release {
                trace::moved();
            }
        }
        self.layers.link.dragging_slider = !release && d.param.is_some();
        if !release {
            return false;
        }
        self.layers.link.released = true;
        if d.param.is_some() {
            self.layers.engine.forget_results();
            self.layers.link.dirty = true;
            trace::released();
            d.release = Instant::now();
        }
        // A slow layer (Patch-PCA) runs only when asked: the check asks, as its button does.
        d.slow = self.layers.row(k, id).is_some_and(|l| l.filter.slow());
        if d.slow {
            self.layers.runs.slow_want.insert(BoxId(id));
        }
        d.waiting = Instant::now();
        true
    }

    /// After the release: waits for the final result on screen, and its FFT when the pane is open,
    /// and gives what was measured. A slow layer's wait is longer.
    pub(crate) fn drag_wait(&mut self, d: &mut Drag, src: &Arc<Source>, limit: Option<f64>) -> Option<DragEnd> {
        let el = d.waiting.elapsed().as_secs_f64();
        let id = self.layers.pick.selected.unwrap();
        let content = self.layers.asking(src).map_or(0, |a| a.plain());
        let key = d.slow.then(|| self.layers.result_key(src)).flatten();
        let complete = !d.slow || self.layers.engine.run_status(BoxId(id)).is_some_and(|s| s.complete);
        let fft = self.fft.asked.as_ref().is_some_and(|a| !a.is_empty());
        let image_key = |k: u64| k | RESULT_BIT;
        // A slow layer's run that ended in an error (Noise2Void without a model).
        let slow_error = if d.slow { self.layers.engine.run_detail(BoxId(id)).and_then(|d| d.2) } else { None };
        let (done, errors) = trace::peek(|l| {
            let f = trace::final_of(l, content, image_key, key);
            let fft_ok = !fft || f.is_some_and(|(g, _)| l.fft_shown.iter().any(|d| d.0 == image_key(g.key)));
            (complete && f.is_some() && fft_ok, slow_error.is_some() || l.got.iter().any(|g| g.content == content && g.errors))
        });
        let limit = limit.unwrap_or(if d.slow { 40.0 } else { 15.0 });
        if !(done || errors || el > limit) {
            return None;
        }
        let log = trace::take();
        let (mut v, mut problems) = trace::report(&log, d.release, content, image_key, fft, key);
        if d.slow {
            // A slow layer's first result (a preview), and its finished one.
            let after = |g: &&trace::Got| g.content == content && !g.passed_through && g.t3 >= d.release;
            let first = log.got.iter().find(after).map(|g| g.t3.duration_since(d.release).as_secs_f64() * 1e3);
            v["slow_first_result_taken_ms"] = first.into();
        }
        if errors && !done {
            // It could not run (Noise2Void without a model): nothing to time.
            v["could_not_run"] = slow_error.or_else(|| self.layers.link.errors.get(&id).cloned()).into();
            problems.clear();
        } else if !done {
            v["timed_out_after_s"] = limit.into();
        }
        Some(DragEnd { timing: v, problems, done, errors })
    }
}


// ---------------------------------------------------------------- scripted video test

/// `--bench-video`: how a video behaves once processed, and while it is being processed.
pub(crate) struct VideoBench {
    pub(crate) out: std::path::PathBuf,
    pub(crate) step: u32,
    pub(crate) t: Instant,
    pub(crate) events: Vec<Vec<egui::Event>>,
    pub(crate) res: serde_json::Map<String, serde_json::Value>,
    pub(crate) frames: Vec<f64>,
    pub(crate) wrong: usize,
    pub(crate) badge: bool,
    pub(crate) target: usize,
    /// Frames played through while comparing.
    pub(crate) moved: usize,
}

impl VideoBench {
    pub(crate) fn new(out: std::path::PathBuf) -> Self {
        VideoBench { out, step: 0, t: Instant::now(), events: vec![], res: Default::default(), frames: vec![], wrong: 0, badge: false, target: 0, moved: 0 }
    }
    pub(crate) fn next(&mut self, s: u32) {
        self.step = s;
        self.t = Instant::now();
        self.frames.clear();
        self.wrong = 0;
    }
}

/// What `--bench-video` says when the run never finishes: with no run started there are no
/// filters on the series (give `--layers`).
pub(crate) fn video_stall(run_started: bool) -> &'static str {
    if run_started { "run did not finish" } else { "no run started: no filters on the video (use --layers)" }
}

pub(crate) fn key_event(key: egui::Key, pressed: bool) -> egui::Event {
    egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Default::default() }
}

impl App {
    pub(crate) fn bench_video_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.dev.video.take() else { return };
        ctx.request_repaint();
        let done = self.video_script(&mut b);
        if done {
            let text = serde_json::to_string_pretty(&serde_json::Value::Object(b.res.clone())).unwrap();
            let _ = std::fs::write(&b.out, &text);
            println!("{text}");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.dev.video = Some(b);
    }

    pub(crate) fn video_script(&mut self, b: &mut VideoBench) -> bool {
        let el = b.t.elapsed().as_secs_f64();
        let frame_ms = self.timing.frame_ms.back().copied().unwrap_or(0.0);
        let Some(s) = self.shown.clone().filter(|s| s.complete && s.nframes > 1) else {
            if el > 20.0 {
                b.res.insert("error".into(), "no video on screen".into());
                return true;
            }
            return false;
        };
        let nf = s.nframes;
        let on_screen = self.layers.runs.video_frame.as_ref().map(|v| v.frame);
        match b.step {
            0 => {
                let st = self.layers.runs.video_key.and_then(|_| self.layers.runs.video.status());
                if let Some(st) = st.filter(|x| x.finished && x.ms.is_some()) {
                    b.res.insert("video".into(), json!({"frames": st.total, "size": format!("{} x {}", s.meta.w, s.meta.h), "layers": self.layers.source.as_ref().map(|x| self.layers.rows((x.id.0, x.id.1)).iter().map(|l| l.filter.id()).collect::<Vec<_>>())}));
                    // A filtered frame must differ from the file's own frame.
                    if let Some(v) = &self.layers.runs.video_frame {
                        let n = s.meta.w * s.meta.h;
                        b.res.insert("frame_differs_from_file".into(), s.data.get(v.frame * n..(v.frame + 1) * n).map(|f| f != v.data.as_slice()).into());
                    }
                    b.res.insert("whole_video_ms".into(), st.ms.into());
                    b.res.insert("memory_mb".into(), (st.bytes as f64 / (1u64 << 20) as f64).into());
                    b.res.insert("memory_limit_gb".into(), (st.budget as f64 / (1u64 << 30) as f64).into());
                    self.pic.frame = 0;
                    // With a layer selected the Up and Down keys belong to the layers.
                    self.layers.deselect();
                    b.next(1);
                } else if el > 30.0 || (el > 5.0 && self.layers.runs.video_key.is_none()) {
                    b.res.insert("error".into(), video_stall(self.layers.runs.video_key.is_some()).into());
                    return true;
                }
            }
            1 if on_screen == Some(0) && el > 0.1 => b.next(2),
            2 => {
                // Step through every frame with the Down key, one per window frame.
                if b.frames.len() > 2 && on_screen != Some(self.pic.frame) {
                    b.wrong += 1;
                }
                b.frames.push(frame_ms);
                if self.pic.frame + 1 >= nf {
                    let v: Vec<f64> = b.frames.iter().skip(3).copied().collect();
                    b.res.insert("step_with_down_key".into(), json!({"frame_ms": stats_json(&v), "frames_not_on_screen": b.wrong}));
                    self.pic.frame = 0;
                    self.pic.fps = 0.0;
                    self.pic.playing = true;
                    b.next(3);
                } else if b.events.is_empty() {
                    b.events.push(vec![key_event(egui::Key::ArrowDown, true), key_event(egui::Key::ArrowDown, false)]);
                }
            }
            3 => {
                b.frames.push(frame_ms);
                if on_screen != Some(self.pic.frame) && b.frames.len() > 2 {
                    b.wrong += 1;
                }
                if el > 1.5 {
                    self.pic.playing = false;
                    let v: Vec<f64> = b.frames.iter().skip(2).copied().collect();
                    b.res.insert("playback_every_refresh".into(), json!({"frame_ms": stats_json(&v), "frames_not_on_screen": b.wrong}));
                    self.pic.fps = 30.0;
                    self.pic.frame = 0;
                    b.events.push(vec![key_event(egui::Key::ArrowDown, true)]);
                    b.next(4);
                }
            }
            4 if el > 1.25 => {
                b.events.push(vec![key_event(egui::Key::ArrowDown, false)]);
                // One press, then 30 per second after the 0.25 s delay.
                b.res.insert("hold_down_key_1_25_s".into(), json!({"frames_moved": self.pic.frame, "expected_about": 31}));
                b.next(5);
            }
            5 if el > 0.2 => {
                // Change the stack, then jump to a frame that isn't ready.
                let k = self.layers.source.as_ref().map(|x| (x.id.0, x.id.1));
                if let Some((k, st)) = k.map(|k| (k, self.layers.rows(k))) {
                    if let Some(l) = st.last() {
                        let defs = l.filter.params(&ImageInfo::of(&s));
                        if let Some(i) = defs.iter().position(|d| matches!(d.kind, Kind::Num { .. })) {
                            self.layers.set_param(k, l.id, i, Value::Num(l.params[i].num() * 1.07));
                        }
                    }
                }
                self.layers.link.dirty = true;
                b.badge = false;
                b.target = nf * 4 / 5;
                b.next(6);
            }
            6 => {
                self.pic.frame = b.target;
                b.t = Instant::now();
                b.step = 7;
            }
            7 => {
                b.badge |= self.layers.video_badge(self.pic.frame, &self.pic.cmp).is_some();
                if on_screen == Some(b.target) {
                    b.res.insert("jump_to_unfinished_frame".into(), json!({"ms_until_on_screen": el * 1e3, "said_it_was_processing": b.badge}));
                    self.pic.playing = true;
                    b.next(8);
                } else if el > 10.0 {
                    b.res.insert("jump_to_unfinished_frame".into(), json!({"error": "never arrived"}));
                    return true;
                }
            }
            8 => {
                if on_screen != Some(self.pic.frame) {
                    b.wrong += 1;
                }
                b.frames.push(frame_ms);
                if el > 1.0 {
                    self.pic.playing = false;
                    b.res.insert("playback_during_processing".into(), json!({"window_frames": b.frames.len(), "frames_showing_something_else": b.wrong}));
                    b.next(9);
                }
            }
            9 => {
                let st = self.layers.runs.video.status();
                if st.as_ref().is_some_and(|x| x.finished) || el > 15.0 {
                    b.res.insert("second_run_ms".into(), st.and_then(|x| x.ms).into());
                    // Compare the lowest filter, in Split FFT, from the first frame.
                    let k = self.layers.source.as_ref().map(|x| (x.id.0, x.id.1));
                    let Some(id) = k.and_then(|k| self.layers.rows(k).first().map(|l| l.id)) else { return true };
                    self.layers.set_selection(vec![id]);
                    b.next(10);
                }
            }
            10 if el > 0.1 => {
                self.show_view(ViewMode::SplitFft);
                self.pic.frame = 0;
                b.next(11);
            }
            11 => {
                if self.layers.settled(&self.pic.cmp) && self.pic.cmp.pair.is_some() {
                    b.res.insert("comparison_first_frame_ms".into(), (el * 1e3).into());
                    self.pic.fps = 0.0;
                    self.pic.playing = true;
                    b.target = self.pic.frame;
                    b.moved = 0;
                    b.next(12);
                } else if el > 15.0 {
                    b.res.insert("playback_comparing".into(), json!({"error": "the comparison never came"}));
                    return true;
                }
            }
            12 => {
                // Every picture on screen of one frame, the one asked for.
                if self.pic.cmp.shown_frame() != Some(self.pic.frame) && b.frames.len() > 2 {
                    b.wrong += 1;
                }
                if self.pic.frame != b.target {
                    b.moved += 1;
                    b.target = self.pic.frame;
                }
                b.frames.push(frame_ms);
                if el > 1.5 {
                    self.pic.playing = false;
                    let v: Vec<f64> = b.frames.iter().skip(2).copied().collect();
                    let from_run = self.pic.cmp.pair.is_some();
                    b.res.insert("playback_comparing".into(), json!({"view": "Split FFT", "frame_ms": stats_json(&v), "frames_moved": b.moved, "frames_not_together": b.wrong, "from_background_run": from_run}));
                    return true;
                }
            }
            _ => {}
        }
        false
    }
}

// ---------------------------------------------------------------- scripted patch-PCA test

/// `--bench-pca` (use with `--layers patch_pca`): one automatic run, a new number of components,
/// and on a video, that other frames are left alone until the whole video is asked for.
pub(crate) struct PcaBench {
    pub(crate) out: std::path::PathBuf,
    pub(crate) step: u32,
    pub(crate) t: Instant,
    pub(crate) t0: Instant,
    pub(crate) first: Option<f64>,
    pub(crate) res: serde_json::Map<String, serde_json::Value>,
    pub(crate) done: usize,
}

impl PcaBench {
    pub(crate) fn new(out: std::path::PathBuf) -> Self {
        PcaBench { out, step: 0, t: Instant::now(), t0: Instant::now(), first: None, res: Default::default(), done: 0 }
    }
}

impl App {
    pub(crate) fn bench_pca_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.dev.pca.take() else { return };
        ctx.request_repaint();
        if self.pca_script(&mut b) {
            let text = serde_json::to_string_pretty(&serde_json::Value::Object(b.res.clone())).unwrap();
            let _ = std::fs::write(&b.out, &text);
            println!("{text}");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.dev.pca = Some(b);
    }

    pub(crate) fn pca_script(&mut self, b: &mut PcaBench) -> bool {
        let el = b.t.elapsed().as_secs_f64();
        let Some(s) = self.shown.clone().filter(|s| s.complete) else { return el > 25.0 };
        let Some(src) = self.layers.source.clone() else { return el > 25.0 };
        let k = (src.id.0, src.id.1);
        let Some(id) = self.layers.rows(k).iter().find(|l| l.filter.slow()).map(|l| l.id) else { return el > 25.0 };
        let status = self.layers.engine.run_status(BoxId(id));
        let detail = self.layers.engine.run_detail(BoxId(id));
        let frames = s.nframes;
        match b.step {
            0 => {
                // The clock starts when the layer has been sent off.
                if !self.layers.runs.slow_want.contains(&BoxId(id)) && status.is_some() {
                    b.t0 = Instant::now();
                    b.t = Instant::now();
                    b.step = 1;
                } else if el > 20.0 {
                    b.res.insert("error".into(), "never started".into());
                    return true;
                }
            }
            1 => {
                let its = status.as_ref().map_or(0, |x| x.iterations);
                if its > 0 && b.first.is_none() {
                    b.first = Some(b.t0.elapsed().as_secs_f64());
                }
                if let Some(e) = detail.as_ref().and_then(|d| d.2.clone()) {
                    b.res.insert("error".into(), e.into());
                    return true;
                }
                if !status.as_ref().is_some_and(|x| x.running) && self.layers.settled(&self.pic.cmp) {
                    let d = detail.unwrap().0;
                    b.res.insert("image".into(), format!("{} x {}, {} frames", s.meta.w, s.meta.h, frames).into());
                    b.res.insert("first_result_s".into(), b.first.into());
                    b.res.insert("final_result_on_screen_s".into(), b.t0.elapsed().as_secs_f64().into());
                    b.res.insert("automatic".into(), json!({"text": d.text, "values": d.values, "scree_points": d.scree.len(), "peaks": d.peaks.len()}));
                    // Choose another number of components, as a click on the plot does.
                    let n = if d.used > 3 { d.used - 2 } else { d.used + 2 };
                    self.layers.set_param(k, id, pca_layer::COMPONENTS_PARAM, Value::Num(n as f64));
                    self.layers.link.dirty = true;
                    b.done = n;
                    b.t = Instant::now();
                    b.step = 2;
                } else if el > 45.0 {
                    b.res.insert("error".into(), "did not finish".into());
                    return true;
                }
            }
            2 if el > 0.01 => {
                let used = detail.as_ref().map_or(0, |d| d.0.used);
                if used == b.done && !status.as_ref().is_some_and(|x| x.running) && self.layers.settled(&self.pic.cmp) {
                    b.res.insert("new_component_count".into(), json!({"components": used, "seconds": el}));
                    if frames < 2 {
                        return true;
                    }
                    // Another frame: nothing may start by itself.
                    self.pic.frame = (self.pic.frame + 1) % frames;
                    b.t = Instant::now();
                    b.step = 3;
                } else if el > 15.0 {
                    b.res.insert("error".into(), "rebuild did not finish".into());
                    return true;
                }
            }
            3 if el > 0.6 => {
                let st = self.layers.engine.run_status(BoxId(id));
                b.res.insert("next_frame_left_alone".into(), json!({"pca_started": st.as_ref().is_some_and(|x| x.running), "video_run_started": self.layers.runs.video_key.is_some(), "label": self.layers.video_badge(self.pic.frame, &self.pic.cmp)}));
                // The button: run on the whole video.
                self.layers.engine.stop_run(BoxId(id));
                self.layers.runs.whole = self.layers.whole_key(k);
                self.layers.link.dirty = true;
                b.t = Instant::now();
                b.step = 4;
            }
            4 => {
                let v = self.layers.runs.video.status();
                if el > 4.0 || v.as_ref().is_some_and(|x| x.finished) {
                    let before = v.as_ref().map_or(0, |x| x.done);
                    self.layers.runs.video.set_paused(true);
                    b.done = before;
                    b.res.insert("whole_video_after_4_s".into(), json!({"frames_done": before, "of": v.map(|x| x.total), "error": self.layers.runs.video.status().and_then(|x| x.error)}));
                    b.t = Instant::now();
                    b.step = 5;
                }
            }
            5 if el > 1.2 => {
                let after = self.layers.runs.video.status().map_or(0, |x| x.done);
                // One frame may have been finishing when Stop was pressed.
                b.res.insert("stop_keeps_frames".into(), json!({"at_stop": b.done, "1_s_later": after, "ok": after >= b.done && after <= b.done + 1 && after > 0}));
                return true;
            }
            _ => {}
        }
        false
    }
}

