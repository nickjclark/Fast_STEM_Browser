//! The Noise2Void panel: its settings, the image with the training area, and its buttons.

use super::*;

/// The losses as a chart: the training loss smoothed over 10 steps, and the held-out loss.
pub(super) fn loss_chart(st: &fsb_engine::n2v::client::State) -> Chart {
    let mut train = Vec::with_capacity(st.losses.len() / 10 + 1);
    for c in st.losses.chunks(10) {
        let x = c.last().unwrap().0 as f32;
        let y = c.iter().map(|q| q.1).sum::<f32>() / c.len() as f32;
        if y.is_finite() {
            train.push([x, y]);
        }
    }
    let held: Vec<[f32; 2]> = st.heldout.iter().map(|q| [q.0 as f32, q.1]).filter(|q| q[1].is_finite()).collect();
    let mut series = vec![Series { name: "Training".into(), points: train }];
    if !held.is_empty() {
        series.push(Series { name: "Held out".into(), points: held });
    }
    Chart { title: "Loss".into(), x_label: "Step".into(), y_label: "Loss".into(), series }
}

impl N2vUi {
    pub(super) fn image(&mut self, ui: &mut egui::Ui, rect: Rect, a: &Around) {
        let p = a.pal;
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, p.bgv);
        let Some((s, f)) = self.shown(a) else {
            let text = match &self.input {
                Input::Working(..) => "Working out the image…",
                Input::Failed(_, e) => e.as_str(),
                _ => "No image",
            };
            painter.text(rect.center(), Align2::CENTER_CENTER, text, FontId::proportional(13.0), p.text2);
            return;
        };
        let (w, h) = (s.meta.w, s.meta.h);
        let id = (s.key, s.channel, f, s.version);
        let map = a.map;
        let fold = shrink(ui.ctx(), w, h);
        let u = &mut *self;
        // Black and white levels from the original frame, for both halves.
        if u.levels.as_ref().is_none_or(|l| l.0 != id) {
            let frame = &s.data[f * w * h..(f + 1) * w * h];
            let mut sample: Vec<f32> = frame.iter().step_by((frame.len() / 262_144).max(1)).copied().filter(|v| v.is_finite()).collect();
            sample.sort_by(f32::total_cmp);
            let at = |q: f64| sample.get(((sample.len().max(1) - 1) as f64 * q) as usize).copied().unwrap_or(0.0);
            u.levels = Some((id, [at(0.002), at(0.998)]));
        }
        let [lo, hi] = u.levels.as_ref().unwrap().1;
        if u.tex_orig.as_ref().is_none_or(|t| t.1 != id) {
            match u.orig_job.as_mut().filter(|j| j.0 == id).map(|j| j.1.poll()) {
                Some(Poll::Done(img)) => {
                    u.orig_job = None;
                    u.tex_orig = Some((ui.ctx().load_texture("n2v original", img, egui::TextureOptions::NEAREST), id));
                    u.tex_live = None;
                    u.live_job = None;
                }
                Some(Poll::Running) => {}
                _ => {
                    let data = s.data.clone();
                    let t = Task::spawn(crate::repaint(ui.ctx()), move |_| picture_part(&data[f * w * h..(f + 1) * w * h], None, w, [0, 0, w, h], fold, lo, hi, map).1);
                    u.orig_job = Some((id, t));
                }
            }
        }
        // Training on several frames of this series: the live image moves to the frame on screen.
        let moved = u.training() && u.of.as_ref().is_some_and(|o| (o.key, o.channel, o.version) == (s.key, s.channel, s.version) && o.shown != f);
        if let (true, Some(n)) = (moved, u.run_frames.iter().position(|&x| x == f)) {
            if let Some(sess) = &u.session {
                let _ = sess.set_region(u.region_sent, Some(n));
            }
            if let Some(o) = u.of.as_mut() {
                o.shown = f;
            }
            u.live = Arc::new(vec![f32::NAN; w * h]);
            u.tex_live = None;
            u.live_job = None;
            u.live_dirty = None;
        }
        let of_here = u.of.as_ref().is_some_and(|o| (o.key, o.channel, o.shown, o.version) == id);
        if of_here && u.live.len() == w * h {
            // Only the part the trainer sent is redrawn, so a large image stays quick to pan
            // and zoom while it trains.
            let orig = &s.data[f * w * h..(f + 1) * w * h];
            match (&mut u.tex_live, u.live_dirty.take()) {
                (None, _) => match u.live_job.as_mut().map(|j| j.poll()) {
                    Some(Poll::Done(img)) => {
                        u.live_job = None;
                        u.tex_live = Some(ui.ctx().load_texture("n2v live", img, egui::TextureOptions::NEAREST));
                    }
                    Some(Poll::Running) => {}
                    _ => {
                        let (live, data) = (u.live.clone(), s.data.clone());
                        let t = Task::spawn(crate::repaint(ui.ctx()), move |_| picture_part(&live, Some(&data[f * w * h..(f + 1) * w * h]), w, [0, 0, w, h], fold, lo, hi, map).1);
                        u.live_job = Some(t);
                    }
                },
                (Some(t), Some(r)) if r[0] + r[2] <= w && r[1] + r[3] <= h && r[2] * r[3] > 0 => {
                    let (at, img) = picture_part(&u.live, Some(orig), w, r, fold, lo, hi, map);
                    t.set_partial(at, img, egui::TextureOptions::NEAREST);
                }
                _ => {}
            }
        }

        // Pan and zoom; a drag near the dividing line moves it.
        u.pz.apply_fit(rect, w as f32, h as f32);
        let split_x = rect.left() + u.split * rect.width();
        if resp.drag_started() && resp.interact_pointer_pos().is_some_and(|q| (q.x - split_x).abs() < 8.0) {
            u.dragging_split = true;
        }
        if u.dragging_split {
            if let Some(q) = resp.interact_pointer_pos() {
                u.split = ((q.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
            }
            if !resp.dragged() {
                u.dragging_split = false;
            }
        } else {
            // Wheel, pinch and two-finger pan as everywhere (`picture::pane::gesture`).
            u.pz.input(ui, &resp, rect, true);
        }
        if resp.hover_pos().is_some_and(|q| (q.x - split_x).abs() < 8.0) || u.dragging_split {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        let pz = u.pz;
        let img_rect = Rect::from_min_max(pz.to_screen(rect, Vec2::ZERO), pz.to_screen(rect, Vec2::new(w as f32, h as f32)));
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        let split_x = rect.left() + u.split * rect.width();
        let left = Rect::from_min_max(rect.min, Pos2::new(split_x, rect.bottom()));
        let right = Rect::from_min_max(Pos2::new(split_x, rect.top()), rect.max);
        if let Some((t, _)) = &u.tex_orig {
            ui.painter_at(left).image(t.id(), img_rect, uv, Color32::WHITE);
        }
        let live_tex = u.tex_live.as_ref().filter(|_| of_here);
        match live_tex {
            Some(t) => {
                ui.painter_at(right).image(t.id(), img_rect, uv, Color32::WHITE);
            }
            None => {
                if let Some((t, _)) = &u.tex_orig {
                    ui.painter_at(right).image(t.id(), img_rect, uv, Color32::from_gray(70));
                }
            }
        }
        painter.line_segment([Pos2::new(split_x, rect.top()), Pos2::new(split_x, rect.bottom())], Stroke::new(1.5, Color32::WHITE));
        let tag = |at: Pos2, align: Align2, text: String| {
            let g = painter.layout_no_wrap(text, FontId::proportional(12.0), Color32::WHITE);
            let r = align.anchor_size(at, g.size()).expand(4.0);
            painter.rect_filled(r, 3.0, Color32::from_black_alpha(150));
            painter.galley(r.min + Vec2::splat(4.0), g, Color32::WHITE);
        };
        tag(Pos2::new(left.left() + 10.0, rect.top() + 10.0), Align2::LEFT_TOP, "Original".into());
        let right_text = if !of_here {
            if u.training() { "Training on another image".into() } else { "Noise2Void: press Train".into() }
        } else if u.live_done {
            format!("Noise2Void · {} steps", u.live_step)
        } else {
            format!("Noise2Void · step {}", u.live_step)
        };
        tag(Pos2::new(right.right() - 10.0, rect.top() + 10.0), Align2::RIGHT_TOP, right_text);

        // Large images: while training, update only the part on screen.
        if of_here && u.training() && w * h > WHOLE_LIVE {
            let a = pz.to_image(rect, right.min);
            let b = pz.to_image(rect, right.max);
            let x0 = (a.x.floor().max(0.0) as usize).min(w - 1);
            let y0 = (a.y.floor().max(0.0) as usize).min(h - 1);
            let x1 = (b.x.ceil().max(0.0) as usize).clamp(x0 + 1, w);
            let y1 = (b.y.ceil().max(0.0) as usize).clamp(y0 + 1, h);
            let want = [x0, y0, x1 - x0, y1 - y0];
            let due = u.region_at.is_none_or(|t| t.elapsed() > Duration::from_millis(300));
            // Not while the frames are on their way: the message would wait behind them.
            if u.region_sent != Some(want) && due && !resp.dragged() && u.busy.is_none() {
                if let Some(s) = &u.session {
                    let _ = s.set_region(Some(want), None);
                }
                u.region_sent = Some(want);
                u.region_at = Some(Instant::now());
            }
        }
    }

    pub(super) fn panel(&mut self, ui: &mut egui::Ui, state: Option<&State>, a: &Around) {
        let p = a.pal;
        let shown = self.shown(a);
        let info = shown.as_ref().map(|(s, _)| ImageInfo::of(s));
        let nm = info.as_ref().and_then(|i| i.nm_per_px());
        let nframes = shown.as_ref().map_or(1, |(s, _)| s.nframes);
        let queue = self.each.running();
        let training = state.is_some_and(|st| st.training) || queue;
        let ticked = a.ticked.len();
        if ticked == 0 {
            self.train_on = TrainOn::Shown;
        }

        ui.horizontal(|ui| {
            ui.label(RichText::new("Noise2Void").size(15.0).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Close").clicked() {
                    self.open = false;
                }
            });
        });
        let device = state.and_then(|st| st.device.clone().map(|d| format!("{d}{}", st.precision.as_deref().map(|x| format!(" · {x}")).unwrap_or_default())));
        if let Some(d) = device {
            ui.label(RichText::new(d).size(11.0).color(p.text3));
        }
        ui.add_space(6.0);
        // Without the add-on, offer it first.
        if !self.addon.ready() || self.addon.installing() {
            self.addon_section(ui, p);
            if !self.addon.ready() {
                return;
            }
            self.problem = None;
            ui.add_space(8.0);
        }

        let u = &mut *self;
        ui.add_enabled_ui(!training, |ui| {
            // Preset
            ui.horizontal(|ui| {
                ui.label("Preset");
                let name = u.preset_name();
                egui::ComboBox::from_id_salt("n2v preset").selected_text(&name).width(190.0).show_ui(ui, |ui| {
                    let list: Vec<Preset> = u.builtin.iter().chain(&u.mine).cloned().collect();
                    for pr in list {
                        let needs_nm = pr.settings.deco && nm.is_none();
                        let r = ui.add_enabled_ui(!needs_nm, |ui| ui.selectable_label(pr.name == name, &pr.name)).inner;
                        let r = if needs_nm { r.on_disabled_hover_text("Needs a pixel size") } else { r };
                        if r.clicked() {
                            let keep = (u.settings.output.clone(), u.settings.average_flips, u.settings.update_seconds);
                            u.settings = pr.settings.clone();
                            (u.settings.output, u.settings.average_flips, u.settings.update_seconds) = keep;
                        }
                    }
                });
            });
            ui.horizontal(|ui| {
                match &mut u.naming {
                    None => {
                        if ui.small_button("Save preset…").clicked() {
                            u.naming = Some(String::new());
                        }
                        let name = u.preset_name();
                        if let Some(i) = u.mine.iter().position(|m| m.name == name) {
                            if ui.small_button("Remove preset").clicked() {
                                u.mine.remove(i);
                                u.message = save_presets(&u.mine);
                            }
                        }
                    }
                    Some(text) => {
                        let r = ui.add(egui::TextEdit::singleline(text).hint_text("Name").desired_width(150.0));
                        let ok = !text.trim().is_empty();
                        if ui.add_enabled(ok, egui::Button::new("Save").small()).clicked() || (ok && r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
                            let name = text.trim().to_string();
                            u.mine.retain(|m| m.name != name);
                            u.mine.push(Preset { name, settings: u.settings.clone() });
                            u.message = save_presets(&u.mine);
                            u.naming = None;
                        } else if ui.small_button("Cancel").clicked() {
                            u.naming = None;
                        }
                    }
                }
            });
            ui.add_space(4.0);
            let s = &mut u.settings;
            egui::Grid::new("n2v main").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                ui.label("Steps");
                ui.add(egui::DragValue::new(&mut s.steps).range(10..=200_000).speed(10.0));
                ui.end_row();
                ui.label("Struct length");
                egui::ComboBox::from_id_salt("n2v struct").selected_text(s.struct_length.to_string()).show_ui(ui, |ui| {
                    for l in STRUCT_LENGTHS {
                        ui.selectable_value(&mut s.struct_length, l, if l == 1 { "1 (plain)".to_string() } else { l.to_string() });
                    }
                });
                ui.end_row();
                ui.label("DecoNoising");
                ui.add_enabled_ui(nm.is_some() || s.deco, |ui| ui.checkbox(&mut s.deco, "")).response.on_disabled_hover_text("Needs a pixel size");
                ui.end_row();
                if s.deco {
                    ui.label("Output");
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut s.output, "denoised".to_string(), "Denoised");
                        ui.radio_value(&mut s.output, "deconvolved".to_string(), "Deconvolved");
                    });
                    ui.end_row();
                }
            });
            egui::CollapsingHeader::new("More").id_salt("n2v more").show(ui, |ui| {
                egui::Grid::new("n2v more grid").num_columns(2).spacing([10.0, 5.0]).show(ui, |ui| {
                    ui.label("Learning rate");
                    let speed = s.lr * 0.02;
                    ui.add(egui::DragValue::new(&mut s.lr).range(1e-6..=1e-1).speed(speed).custom_formatter(|v, _| format!("{v:.1e}")));
                    ui.end_row();
                    ui.label("Batch");
                    ui.add(egui::DragValue::new(&mut s.batch).range(1..=128));
                    ui.end_row();
                    ui.label("Crop");
                    // From the smallest crop that holds a blind pixel with its margin.
                    let least = (2 * (s.spacing + s.jitter) + 1).div_ceil(32).max(2);
                    let mut c = s.crop / 32;
                    ui.add(egui::DragValue::new(&mut c).range(least..=32).custom_formatter(|v, _| format!("{} px", v as u32 * 32)).custom_parser(|t| t.trim_end_matches("px").trim().parse::<f64>().ok().map(|v| (v / 32.0).round())));
                    s.crop = c * 32;
                    ui.end_row();
                    ui.label("Seed");
                    ui.add(egui::DragValue::new(&mut s.seed));
                    ui.end_row();
                    ui.label("Hold out");
                    let mut pc = s.holdout * 100.0;
                    ui.add(egui::DragValue::new(&mut pc).range(0.0..=40.0).speed(0.5).suffix(" %"));
                    s.holdout = pc / 100.0;
                    ui.end_row();
                    if s.deco {
                        ui.label("Base width");
                        ui.add(egui::DragValue::new(&mut s.base_nm).range(0.001..=10.0).speed(0.001).suffix(" nm"));
                        ui.end_row();
                        ui.label("Target width");
                        ui.add(egui::DragValue::new(&mut s.target_nm).range(0.0..=10.0).speed(0.001).suffix(" nm"));
                        ui.end_row();
                        ui.label("Learn widths");
                        ui.checkbox(&mut s.learn_widths, "");
                        ui.end_row();
                        if s.learn_widths {
                            ui.label("Widths rate");
                            let speed = s.widths_lr * 0.02;
                            ui.add(egui::DragValue::new(&mut s.widths_lr).range(1e-5..=1.0).speed(speed).custom_formatter(|v, _| format!("{v:.1e}")));
                            ui.end_row();
                        }
                    }
                    ui.label("Average flips");
                    ui.checkbox(&mut s.average_flips, "").on_hover_text("4× slower");
                    ui.end_row();
                    ui.label("Update every");
                    ui.add(egui::DragValue::new(&mut s.update_seconds).range(0.2..=30.0).speed(0.1).suffix(" s"));
                    ui.end_row();
                });
            });
            if ticked > 0 {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Train on");
                    ui.radio_value(&mut u.train_on, TrainOn::Shown, "This image");
                    ui.radio_value(&mut u.train_on, TrainOn::Ticked, format!("Ticked ({ticked})")).on_hover_text("One model from all of them");
                });
            }
            if nframes > 1 && u.train_on == TrainOn::Shown {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Frames");
                    ui.radio_value(&mut u.frames, Frames::This, "This");
                    ui.radio_value(&mut u.frames, Frames::All, format!("All {nframes}"));
                    ui.radio_value(&mut u.frames, Frames::Range, "From");
                });
                if u.frames == Frames::Range {
                    ui.horizontal(|ui| {
                        let last = nframes - 1;
                        let mut a = u.range[0] + 1;
                        let mut b = u.range[1].max(u.range[0]) + 1;
                        ui.add(egui::DragValue::new(&mut a).range(1..=last + 1));
                        ui.label("to");
                        ui.add(egui::DragValue::new(&mut b).range(1..=last + 1));
                        u.range = [a.min(b) - 1, a.max(b) - 1];
                    });
                }
            }
        });

        if let Some(st) = state {
            if !st.losses.is_empty() {
                ui.add_space(6.0);
                crate::filter_tools::tool_plots::chart(ui, &p, &loss_chart(st));
                let mut facts = Vec::new();
                if let Some(l) = st.heldout.last() {
                    facts.push(format!("held-out {:.4}", l.1));
                }
                if let Some(w) = st.widths {
                    facts.push(format!("widths {:.3} × {:.3} nm", w[0], w[1]));
                }
                if !facts.is_empty() {
                    ui.label(RichText::new(facts.join("  ·  ")).size(11.0).color(p.text2));
                }
            }
        }

        ui.add_space(8.0);
        ui.separator();
        let has_weights = self.trained || self.loaded.is_some();
        let idle = !training && self.busy.is_none();
        // Many images: the model applied to the ticked files through Batch, or each file (or
        // frame) trained on by itself.
        let series = nframes > 1;
        if ticked > 0 || series {
            ui.horizontal(|ui| {
                if ticked > 0 {
                    let r = ui.add_enabled(idle && has_weights, egui::Button::new(format!("Apply to ticked ({ticked})…")));
                    let r = r.on_hover_text("Use as filter, then File › Batch").on_disabled_hover_text("Train a model, or load one, first");
                    if r.clicked() {
                        self.then_batch = true;
                        self.for_filter(a);
                    }
                }
                if ui.add_enabled(!training && self.busy.is_none(), egui::Button::new("Each on its own…")).on_hover_text("Train on each file or frame by itself, and save each result").clicked() {
                    self.open_each(a);
                }
            });
        } else {
            ui.label(RichText::new("Tick files in the browser (T) to train on several or apply to many").size(11.0).color(p.text3));
        }
        if let Some((name, meta)) = &self.loaded {
            let steps = meta["steps_done"].as_u64().unwrap_or(0);
            ui.label(RichText::new(format!("Model: {name} · {steps} steps")).size(11.0).color(p.text2));
            if let Some(note) = meta["nm"].as_f64().zip(nm).and_then(|(a, b)| fsb_engine::n2v::filter::scale_note(a, b)) {
                ui.label(RichText::new(note).size(11.0).color(p.warn));
            }
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(idle && has_weights, egui::Button::new("Save model…")).clicked() {
                self.save_model(a);
            }
            if ui.add_enabled(idle, egui::Button::new("Load model…")).clicked() {
                self.load_model(a);
            }
        });
    }

    /// Train (Stop while training) and Use as filter, big at the foot of the panel, with how the
    /// run is going above them. Laid out from the bottom up.
    pub(super) fn actions(&mut self, ui: &mut egui::Ui, state: Option<&State>, a: &Around) {
        let p = a.pal;
        let info = self.shown(a).map(|(s, _)| ImageInfo::of(&s));
        let nm = info.as_ref().and_then(|i| i.nm_per_px());
        let queue = self.each.running();
        let training = state.is_some_and(|st| st.training);
        let idle = !training && self.busy.is_none() && !queue;
        let has_weights = self.trained || self.loaded.is_some();
        let problem = match &info {
            _ if queue => Some("Each on its own is running".to_string()),
            None => Some(match &self.input {
                Input::Working(..) => "Working out the image…".to_string(),
                Input::Failed(_, e) => e.clone(),
                _ => "No image to train on".to_string(),
            }),
            Some(i) => self.settings.problem(nm, i.w, i.h),
        };
        let w = ui.available_width();
        let big = |text: &str, fill: Color32, width: f32| egui::Button::new(RichText::new(text).size(15.0).strong().color(Color32::WHITE)).fill(fill).min_size(Vec2::new(width, BIG_H));
        let note = |ui: &mut egui::Ui, text: &str, colour: Color32| {
            ui.add(egui::Label::new(RichText::new(text).size(11.0).color(colour)).wrap());
        };

        // From the bottom: what the last action did, Use as filter, Train, then the run.
        if let Some((m, bad)) = &self.message {
            note(ui, m, if *bad { p.warn } else { p.text2 });
        }
        // Only once it has taken a moment, so that a quick one doesn't flash.
        if let Some((what, _, since)) = &self.busy {
            if since.elapsed() > Duration::from_millis(300) {
                note(ui, what, p.text2);
            }
        }
        let wait = if has_weights { "Wait until training ends" } else { "Train a model, or load one, first" };
        let for_box = self.box_here(a);
        let r = ui.add_enabled(idle && has_weights, big(if for_box.is_some() { "Use model" } else { "Use as filter" }, p.accent, w));
        if r.on_disabled_hover_text(wait).clicked() {
            self.then_batch = false;
            self.for_filter(a);
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if training && !queue {
                if ui.add(big("Stop", p.err, w)).clicked() {
                    self.stop();
                }
                return;
            }
            let from_model = self.loaded.is_some() && !self.trained;
            let can_continue = self.trained;
            let wide = if can_continue { w - CONTINUE_W - ui.spacing().item_spacing.x } else { w };
            let ok = problem.is_none() && self.busy.is_none();
            let why = problem.clone().unwrap_or_else(|| "Busy".into());
            let r = ui.add_enabled(ok, big(if from_model { "Train from model" } else { "Train" }, p.accent, wide));
            if r.on_disabled_hover_text(&why).clicked() {
                self.train(a, if from_model { From::Model } else { From::Scratch });
            }
            if can_continue {
                let r = ui.add_enabled(ok, egui::Button::new(RichText::new("Continue").size(13.0)).min_size(Vec2::new(CONTINUE_W, BIG_H)));
                if r.on_hover_text("Train Steps more").on_disabled_hover_text(&why).clicked() {
                    self.train(a, From::Current);
                }
            }
        });
        ui.add_space(4.0);
        // Before Train: how long it should take here, from earlier runs.
        if !training {
            if let Some(t) = state.and_then(|st| estimate(&self.times, st.device.as_deref()?, st.precision.as_deref(), &self.settings)) {
                note(ui, &format!("About {}", secs(t)), p.text2);
            }
        }
        if let Some(pr) = problem.as_ref().filter(|_| !training) {
            note(ui, pr, p.warn);
        }
        if let Some(e) = &self.problem {
            note(ui, e, p.warn);
        }
        if let Some(st) = state {
            if let Some(e) = &st.error {
                note(ui, e, p.err);
            }
            for n in st.notes.iter().rev() {
                note(ui, n, p.warn);
            }
            if st.training || st.finished.is_some() {
                let frac = if st.steps > 0 { st.step as f32 / st.steps as f32 } else { 0.0 };
                let text = match (st.training, st.finished) {
                    (true, _) if st.step == 0 => "Starting…".to_string(),
                    (true, _) => match st.seconds_left() {
                        Some(t) => format!("{}/{} · {} left", st.step, st.steps, secs(t)),
                        None => format!("{}/{}", st.step, st.steps),
                    },
                    (false, Some((n, true))) => format!("Stopped at step {n}"),
                    (false, Some((n, false))) => format!("Done: {n} steps"),
                    _ => String::new(),
                };
                ui.add(egui::ProgressBar::new(frac).desired_width(w).desired_height(14.0).text(RichText::new(text).size(11.0)));
            }
        }
        ui.add_space(4.0);
        ui.separator();
    }
}
