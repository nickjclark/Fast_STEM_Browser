//! The measurements panel under the image, and the pixel-size section of it.

use super::*;

impl Measure {
    /// The measurements panel under the image: a row per measurement, and the chosen profile.
    pub(crate) fn panel(&mut self, a: &Around, inn: &PanelIn, hand: &mut HandScales, ui: &mut egui::Ui) -> Vec<Event> {
        let p = a.pal;
        let mut events = Vec::new();
        if self.set_scale {
            events = self.set_scale_section(a, inn, hand, ui);
        }
        let Some(image) = self.key(a) else { return events };
        self.follow_image(image);
        let s = if image.1 == ON_PATTERN { inn.pattern_scale.clone() } else { self.scale.clone().unwrap_or_else(Scale::pixels) };
        self.hover = None;
        let mut remove = None;
        let mut recolour: Option<(usize, Option<[u8; 3]>)> = None;
        let map = Self::set_map(a, image.1);
        let mut chosen = self.chosen;
        let mut copy: Option<String> = None;
        let tool = self.tool;
        // In Split image both halves are measured: Before on the left, After on the right.
        let split = inn.split;
        let mut clear = false;
        let mut table: Option<(&'static str, String)> = None;
        if let Some(t) = (image.1 == ON_IMAGE).then(|| Self::lattice_line(&inn.lattices, &s)).flatten() {
            ui.label(RichText::new(t).size(11.5).color(p.text2));
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("Measurements").size(12.5).strong().color(p.text));
            if let Some(t) = tool {
                ui.label(RichText::new(t.name()).size(11.0).color(p.text2));
            }
            let any = self.sets.get(&image).is_some_and(|l| !l.is_empty());
            clear = ui.add_enabled(any, egui::Button::new("Clear all").small()).clicked();
            if ui.add_enabled(any, egui::Button::new("Save CSV…").small()).clicked() {
                // One row per quantity, as numbers: a measurement can have several (a line's length
                // and direction).
                let rows: Vec<Vec<String>> = self.sets.get(&image).map_or(vec![], |l| {
                    l.iter().enumerate().flat_map(|(n, it)| it.quantities(&s).into_iter().map(move |(what, v, unit)| vec![(n + 1).to_string(), it.tool.name().to_string(), what.to_string(), v.to_string(), unit])).collect()
                });
                table = Some(("measurements", crate::out::csv_out::csv(&["number", "tool", "quantity", "value", "unit"], &rows)));
            }
        });
        if let Some((what, text)) = table.take() {
            events.push(Event::SaveCsv { what, text });
        }
        if clear {
            self.clear(a);
            return events;
        }
        // The menu of a right-clicked measurement, or of the number in the list.
        if let Some((i, at)) = self.menu {
            let (current, auto) = {
                let list = self.sets.get(&image).map_or(&[][..], |l| l.as_slice());
                (list.get(i).and_then(|it| it.colour), contrast_colours(map, i + 1).pop().unwrap_or(Color32::WHITE))
            };
            let area = egui::Area::new(egui::Id::unique("measure menu")).order(egui::Order::Foreground).fixed_pos(at).show(ui.ctx(), |ui| {
                egui::Frame::menu(ui.style()).show(ui, |ui| colours::colour_menu(ui, current, auto)).inner
            });
            let (pick, _) = area.inner;
            let outside = ui.input(|q| q.pointer.any_pressed() && q.pointer.interact_pos().is_some_and(|x| !area.response.rect.contains(x)));
            match pick {
                Some(Pick::Delete) => remove = Some(i),
                Some(Pick::Colour(c)) => recolour = Some((i, c)),
                None => {}
            }
            if pick.is_some() {
                self.menu = None;
            } else if outside || ui.input(|q| q.key_pressed(egui::Key::Escape)) {
                self.menu = None;
            }
        }
        let Some(list) = self.sets.get_mut(&image) else { return events };
        if let Some((i, c)) = recolour {
            if let Some(it) = list.get_mut(i) {
                it.colour = c;
            }
        }
        let colours = item_colours(list, map);
        // Delete removes the chosen measurement, unless a text box has the keys.
        if !ui.ctx().text_edit_focused() && ui.input(|i| i.key_pressed(egui::Key::Delete)) {
            remove = chosen.filter(|c| *c < list.len());
        }
        // Which profile is plotted: the chosen one if it is a profile, else the one plotted last,
        // else the newest.
        let profiles: Vec<usize> = list.iter().enumerate().filter(|(_, it)| it.tool == Tool::Profile).map(|(i, _)| i).collect();
        let mut plotted = chosen.filter(|c| profiles.contains(c)).or(self.plotted.filter(|c| profiles.contains(c))).or(profiles.last().copied());
        let full = ui.available_rect_before_wrap();
        let list_w = if plotted.is_some() { (full.width() * 0.36).clamp(200.0, 460.0).min(full.width()) } else { full.width() };
        let list_rect = Rect::from_min_size(full.min, Vec2::new(list_w, full.height()));
        let plot_rect = Rect::from_min_max(Pos2::new(full.left() + list_w + 12.0, full.top()), full.max);
        ui.scope_builder(egui::UiBuilder::new().max_rect(list_rect), |ui| {
            egui::ScrollArea::vertical().id_salt("measure list").auto_shrink([false, false]).show(ui, |ui| {
                for (n, it) in list.iter_mut().enumerate() {
                    // Wrapped, so that a long row keeps its × on screen.
                    ui.horizontal_wrapped(|ui| {
                        let c = colours[n];
                        // The number is the measurement's colour: it opens the colours.
                        let digit = ui.add(egui::Button::new(RichText::new(format!("{}", n + 1)).size(12.0).strong().color(c)).frame(false)).on_hover_cursor(egui::CursorIcon::PointingHand);
                        if digit.clicked() {
                            self.menu = Some((n, digit.rect.left_bottom()));
                            chosen = Some(n);
                        }
                        let pick = ui.selectable_label(chosen == Some(n), RichText::new(it.tool.name()).size(12.0).color(c));
                        if pick.clicked() {
                            chosen = Some(n);
                        }
                        ui.label(RichText::new(it.value(&s)).size(12.0).color(p.text));
                        if let Some((_, _, _, Ok(Worked::Stats(st)))) = &it.result {
                            if let (Some(lo), Some(hi)) = (st.min, st.max) {
                                ui.label(RichText::new(format!("min {}  max {}  ·  {} px", number(lo), number(hi), st.count)).size(11.0).color(p.text2));
                            }
                        }
                        if let (true, Some(Worked::Stats(st))) = (split, it.other_now()) {
                            if let (Some(m), Some(sd)) = (st.mean, st.std) {
                                ui.label(RichText::new(format!("After: mean {}  ·  sd {}", number(m), number(sd))).size(11.0).color(p.accent));
                            }
                        }
                        if it.tool == Tool::Profile {
                            let mut w = it.width.max(1);
                            if ui.add(egui::DragValue::new(&mut w).range(1..=200).suffix(" px wide")).changed() {
                                it.width = w;
                            }
                        }
                        if ui.small_button("×").on_hover_text("Delete").clicked() {
                            remove = Some(n);
                        }
                    });
                }
            });
        });
        if let Some(i) = plotted.filter(|_| plot_rect.width() > 60.0) {
            ui.scope_builder(egui::UiBuilder::new().max_rect(plot_rect), |ui| {
                // With several profiles, one button each, in its colour, says which is plotted.
                ui.horizontal(|ui| {
                    if profiles.len() > 1 {
                        for &k in &profiles {
                            let c = colours[k];
                            if ui.selectable_label(k == i, RichText::new(format!("{}", k + 1)).size(12.0).strong().color(c)).clicked() {
                                plotted = Some(k);
                                chosen = Some(k);
                            }
                        }
                        ui.separator();
                    }
                    if let Some((_, _, _, Ok(Worked::Profile(prof, repeat)))) = &list[i].result {
                        if let Some((period, cycles)) = *repeat {
                            let unit_s = if prof.unit == "nm" { Scale::square(1.0, "nm") } else { Scale::pixels() };
                            ui.label(RichText::new(format!("Strongest repeat {}  ({cycles:.1}×)", length_text(period, &unit_s))).size(11.5).color(p.text));
                        }
                        if ui.small_button("Copy values").clicked() {
                            let mut text = format!("distance ({})\tvalue\n", prof.unit);
                            for (x, v) in prof.position.iter().zip(&prof.value) {
                                text += &format!("{x}\t{v}\n");
                            }
                            copy = Some(text);
                        }
                        if ui.small_button("Save CSV…").clicked() {
                            let rows: Vec<Vec<String>> = prof.position.iter().zip(&prof.value).map(|(x, v)| vec![x.to_string(), v.to_string()]).collect();
                            table = Some(("profile", crate::out::csv_out::csv(&[&format!("distance ({})", prof.unit), "value"], &rows)));
                        }
                    }
                    if !list[i].spans.is_empty() && ui.small_button("Clear spans").clicked() {
                        list[i].spans.clear();
                    }
                });
                let Some(it) = list.get_mut(i) else { return };
                let colour = colours[i];
                let after = match it.other_now() {
                    Some(Worked::Profile(a, _)) if split => Some(a.clone()),
                    _ => None,
                };
                match &it.result {
                    Some((_, _, _, Ok(Worked::Profile(prof, _)))) => {
                        // The plot takes exactly the height left, so the panel never grows to fit it.
                        if let Some(t) = profile_plot(ui, &p, prof, after.as_ref(), colour, &mut it.spans) {
                            self.hover = Some(t);
                        }
                    }
                    Some((_, _, _, Err(e))) => {
                        ui.label(RichText::new(e).size(11.5).color(p.warn));
                    }
                    _ => {}
                }
            });
        }
        ui.advance_cursor_after_rect(full);
        if let Some(n) = remove.filter(|n| *n < list.len()) {
            list.remove(n);
            self.menu = None;
            self.open_poly = None;
            self.moving = None;
            // Whatever was being dragged or drawn may have been this one, or moved down.
            self.drag = None;
            self.drawing_angle = false;
            self.creating = false;
            let shift = |x: Option<usize>| match x {
                Some(c) if c == n => None,
                Some(c) if c > n => Some(c - 1),
                c => c,
            };
            chosen = shift(chosen);
            plotted = shift(plotted);
            self.open_angle = None;
        }
        self.chosen = chosen;
        self.plotted = plotted;
        if let Some(t) = copy {
            ui.ctx().copy_text(t);
        }
        if let Some((what, text)) = table {
            events.push(Event::SaveCsv { what, text });
        }
        events
    }

    /// Set scale, at the top of the Measure panel. `hand` holds the pixel sizes set by hand; the
    /// window is told when one is set or cleared.
    pub(super) fn set_scale_section(&mut self, a: &Around, inn: &PanelIn, hand: &mut HandScales, ui: &mut egui::Ui) -> Vec<Event> {
        let p = a.pal;
        // The image as read, with its own calibration: what a rule for images like it is matched on.
        let Some(own) = inn.own.clone() else { return Vec::new() };
        let by_hand = hand.of(&own);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Set scale").size(12.5).strong().color(p.text));
            for (i, name) in ["Spot", "Line", "Pixel size", "Lattice"].iter().enumerate() {
                if ui.selectable_label(self.scale_how == i, *name).clicked() {
                    self.scale_how = i;
                }
            }
            if ui.small_button("×").on_hover_text("Close").clicked() {
                self.set_scale = false;
            }
        });
        let now = match (by_hand, own.meta.scale) {
            (Some(nm), _) => format!("{} nm a pixel, set by hand", number(nm)),
            (None, Some(s)) => format!("{} {} a pixel, from the file", number(s), own.meta.unit),
            (None, None) => "No pixel size".to_string(),
        };
        ui.label(RichText::new(now).size(11.0).color(p.text2));
        // What the known length is set against.
        let (measured, what, label) = match self.scale_how {
            0 => {
                let g = inn.last_spot;
                (g, g.map_or("Click an FFT spot".to_string(), |g| format!("Spot: {} px", number(1.0 / g))), "Spacing")
            }
            1 => {
                let lines: Vec<&Item> = a.line.and_then(|im| self.sets.get(&(im, ON_IMAGE))).map_or(vec![], |l| l.iter().filter(|i| i.tool == Tool::Distance && i.pts.len() == 2).collect());
                let pick = self.chosen.and_then(|c| a.line.and_then(|im| self.sets.get(&(im, ON_IMAGE)))?.get(c)).filter(|i| i.tool == Tool::Distance && i.pts.len() == 2).or(lines.last().copied());
                let len = pick.map(|i| (i.pts[1][0] - i.pts[0][0]).hypot(i.pts[1][1] - i.pts[0][1]));
                (len, len.map_or("Draw a Distance".to_string(), |l| format!("Line: {} px", number(l))), "Length")
            }
            3 => {
                let d = inn.lattices.first().and_then(fsb_engine::filters::spacing_of);
                (d.map(|d| 1.0 / d), d.map_or("Fit a lattice in the FFT peak mask".to_string(), |d| format!("Lattice: {} px", number(d))), "Spacing")
            }
            _ => (None, String::new(), "Pixel size"),
        };
        let mut set = None;
        ui.horizontal(|ui| {
            if !what.is_empty() {
                ui.label(RichText::new(what).size(11.5).color(p.text));
            }
            ui.label(RichText::new(label).size(11.5).color(p.text2));
            let r = ui.add(egui::TextEdit::singleline(&mut self.scale_text).desired_width(64.0));
            ui.label(RichText::new("nm").size(11.5).color(p.text2));
            let typed = self.scale_text.trim().replace(',', ".").parse::<f64>().ok();
            let nm = typed.and_then(|t| pixel_size_from(self.scale_how, measured, t));
            // A spot or a line measured on a binned result: its pixels are larger than the file's.
            let nm = if self.scale_how < 2 { nm.map(|n| n / inn.growth) } else { nm };
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if (ui.add_enabled(nm.is_some(), egui::Button::new("Set")).clicked() || enter) && nm.is_some() {
                set = nm;
            }
        });
        let mut clear = false;
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.scale_alike, "All like it in this folder");
            clear = ui.add_enabled(by_hand.is_some(), egui::Button::new("From file").small()).clicked();
        });
        let mut events = Vec::new();
        if let Some(nm) = set {
            hand.set(&own, nm, self.scale_alike);
        }
        if clear {
            hand.clear(&own);
        }
        if set.is_some() || clear {
            hand.set_on = Some(own.key);
            events.push(Event::Rescaled(own));
        }
        ui.separator();
        events
    }

    /// The Measure button on the tools bar, and its menu.
    pub(crate) fn button(&mut self, ui: &mut egui::Ui, pal: Pal) {
        let label = match self.tool {
            Some(t) => format!("Measure: {}", t.name()),
            None => "Measure".to_string(),
        };
        let text = if self.tool.is_some() { RichText::new(label).color(pal.accent) } else { RichText::new(label) };
        ui.menu_button(text, |ui| {
            ui.set_min_width(200.0);
            for t in Tool::ALL {
                if ui.selectable_label(self.tool == Some(t), t.name()).clicked() {
                    self.tool = if self.tool == Some(t) { None } else { Some(t) };
                    ui.close();
                }
            }
            ui.separator();
            if ui.selectable_label(self.set_scale, "Set scale").clicked() {
                self.set_scale = !self.set_scale;
                ui.close();
            }
        });
    }
}
