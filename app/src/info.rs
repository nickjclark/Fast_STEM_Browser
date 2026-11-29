//! The Info section. The short view has the key facts about the image on screen; the full view has
//! everything the file records, each with a pin that adds it to the short view or takes it off.
//!
//! Pixel size, image size and field of view come with the image. Everything else is read from the
//! file in the background, one file at a time, once its image is on screen, so browsing never
//! waits for it. A fact the file doesn't record is left out, never shown blank. Pins last for the
//! session.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use browse_core::fmt_len;
use browse_core::metadata::{self, Clock, Meta, Recorded};
use browse_core::thumb::ThumbMeta;
use eframe::egui::{self, Align2, CursorIcon, FontId, Pos2, Rect, RichText, Sense, Stroke, vec2};

use crate::App;
use crate::style::Pal;

/// Files whose facts are kept for going back to.
const KEEP: usize = 32;
/// Height of a row in the full list.
const ROW: f32 = 19.0;

/// What was read from one file.
pub(crate) struct Facts {
    pub meta: Option<Meta>,
    /// Everything each image records, in the order of `Meta::images`.
    pub tags: Vec<Vec<Recorded>>,
    /// The spectrum images in the file, one line each, in plain words.
    pub spectra: Vec<String>,
}

/// The file's spectrum images in plain words, or why they can't be read. Nothing for a file
/// without any.
fn spectrum_lines(path: &Path) -> Vec<String> {
    use browse_core::spectrum::{self, SpectrumError as E};
    match spectrum::open(path) {
        Ok(f) => f.summary(),
        Err(E::NotEmd | E::NoSpectrumImage | E::OnlineOnly) => Vec::new(),
        Err(E::EdsOnly(what)) => vec![format!("EDS: {what} (not supported)")],
        Err(e) => vec![format!("Spectrum data: {e}")],
    }
}

/// The Info section's state: what has been read, and the pins.
#[derive(Default)]
pub(crate) struct InfoState {
    read: HashMap<u64, Arc<Facts>>,
    order: VecDeque<u64>,
    job: Option<(u64, Receiver<Facts>)>,
    /// Key facts taken off the short view.
    hidden: Vec<&'static str>,
    /// Places in the file's tree pinned to the short view, in the order pinned.
    pinned: Vec<String>,
    /// The full view's search text.
    search: String,
}

impl InfoState {
    /// What was read from this file. If it hasn't been read, reading starts, unless another file
    /// is being read.
    pub(crate) fn get(&mut self, key: u64, path: &Path, ctx: &egui::Context) -> Option<Arc<Facts>> {
        self.collect();
        if let Some(f) = self.read.get(&key) {
            return Some(f.clone());
        }
        if self.job.is_none() {
            let (tx, rx) = channel();
            let (path, ctx) = (path.to_path_buf(), ctx.clone());
            std::thread::spawn(move || {
                let facts = Facts { meta: metadata::read(&path).ok(), tags: metadata::all_tags(&path).unwrap_or_default(), spectra: spectrum_lines(&path) };
                let _ = tx.send(facts);
                ctx.request_repaint();
            });
            self.job = Some((key, rx));
        }
        None
    }

    fn collect(&mut self) {
        let Some((key, rx)) = &self.job else { return };
        let got = match rx.try_recv() {
            Ok(f) => f,
            Err(TryRecvError::Disconnected) => Facts { meta: None, tags: vec![], spectra: vec![] },
            Err(TryRecvError::Empty) => return,
        };
        let key = *key;
        self.job = None;
        self.read.insert(key, Arc::new(got));
        self.order.push_back(key);
        while self.order.len() > KEEP {
            if let Some(old) = self.order.pop_front() {
                self.read.remove(&old);
            }
        }
    }

    fn toggle_pin(&mut self, place: &str) {
        if let Some(i) = self.pinned.iter().position(|p| p == place) {
            self.pinned.remove(i);
        } else {
            self.pinned.push(place.to_string());
        }
    }
}

/// The key facts, in the order Nick asked for. Facts not known are left out.
pub(crate) fn short_facts(m: &ThumbMeta, file: Option<&Meta>, channel: usize) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    let image = file.and_then(|f| f.images.get(channel));
    if let Some(sc) = m.scale {
        out.push(("Pixel size", fmt_len(sc, &m.unit)));
    }
    let frames = if m.frames > 1 { format!(", {} frames", m.frames) } else { String::new() };
    out.push(("Image size", format!("{} × {} px{frames}", m.w, m.h)));
    if let Some(sc) = m.scale {
        out.push(("Field of view", format!("{} × {}", fmt_len(sc * m.w as f64, &m.unit), fmt_len(sc * m.h as f64, &m.unit))));
    }
    if let Some(v) = file.and_then(|f| f.voltage_v).filter(|v| *v > 0.0) {
        out.push(("Voltage", if v >= 1000.0 { format!("{} kV", trim(v / 1000.0)) } else { format!("{} V", trim(v)) }));
    }
    if let Some(s) = image.and_then(|i| i.dwell_s).or(m.timing.dwell_s).filter(|s| *s > 0.0) {
        out.push(("Dwell time", dwell(s)));
    }
    if let Some(d) = image.and_then(|i| i.detector.clone()) {
        out.push(("Detector", d));
    }
    if let Some(a) = file.and_then(|f| f.acquired.as_ref()) {
        if let Some(date) = &a.date {
            let utc = if a.clock == Clock::Utc { " UTC" } else { "" };
            out.push(("Taken", a.time.as_ref().map_or(date.clone(), |t| format!("{date} {t}{utc}"))));
        }
    }
    out
}

/// A short name for a place in the file's tree: its last level, or the last two when the last
/// alone says little ("Value", "0").
pub(crate) fn short_name(place: &str) -> String {
    let parts: Vec<&str> = place.split('.').collect();
    let last = parts.last().copied().unwrap_or(place);
    let vague = last.eq_ignore_ascii_case("value") || last.eq_ignore_ascii_case("label") || last.chars().all(|c| c.is_ascii_digit());
    if vague && parts.len() > 1 { format!("{} {last}", parts[parts.len() - 2]) } else { last.to_string() }
}

/// The rows of the full list that match the search, by name or value, ignoring case.
pub(crate) fn matching<'a>(tags: &'a [Recorded], search: &str) -> Vec<&'a Recorded> {
    let s = search.trim().to_lowercase();
    if s.is_empty() {
        return tags.iter().collect();
    }
    tags.iter().filter(|(k, v)| k.to_lowercase().contains(&s) || v.to_lowercase().contains(&s)).collect()
}

/// A number with no more decimals than it needs, up to three significant figures.
fn trim(v: f64) -> String {
    let s = if v >= 100.0 { format!("{v:.0}") } else if v >= 10.0 { format!("{v:.1}") } else { format!("{v:.2}") };
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

fn dwell(s: f64) -> String {
    let us = s * 1e6;
    if us < 0.1 { format!("{} ns", trim(us * 1e3)) } else if us >= 1000.0 { format!("{} ms", trim(us / 1e3)) } else { format!("{} µs", trim(us)) }
}

/// A small drawn pin: filled when pinned. Returns true when clicked.
fn pin(ui: &mut egui::Ui, p: &Pal, at: Rect, pinned: bool, id: egui::Id) -> bool {
    let resp = ui.interact(at, id, Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
    let c = at.center() + vec2(0.0, -2.0);
    let colour = if resp.hovered() { p.text } else if pinned { p.accent } else { p.text3 };
    let painter = ui.painter();
    painter.line_segment([c + vec2(0.0, 2.5), c + vec2(0.0, 7.0)], Stroke::new(1.3, colour));
    if pinned {
        painter.circle_filled(c, 3.2, colour);
    } else {
        painter.circle_stroke(c, 3.0, Stroke::new(1.2, colour));
    }
    resp.clicked()
}

/// One row: a pin, a name and a value, each cut to its space. Hovering shows it all.
fn row(ui: &mut egui::Ui, p: &Pal, name: &str, value: &str, pinned: bool, full: &str, id: egui::Id) -> bool {
    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), ROW), Sense::hover());
    let pin_rect = Rect::from_min_size(r.min, vec2(16.0, ROW));
    let clicked = pin(ui, p, pin_rect, pinned, id);
    let split = r.left() + 18.0 + (r.width() - 18.0) * 0.45;
    let font = FontId::proportional(11.5);
    let name_rect = Rect::from_min_max(Pos2::new(r.left() + 18.0, r.top()), Pos2::new(split - 6.0, r.bottom()));
    let value_rect = Rect::from_min_max(Pos2::new(split, r.top()), r.max);
    ui.painter_at(name_rect).text(Pos2::new(name_rect.left(), r.center().y), Align2::LEFT_CENTER, name, font.clone(), p.text2);
    ui.painter_at(value_rect).text(Pos2::new(value_rect.left(), r.center().y), Align2::LEFT_CENTER, value, font, p.text);
    if resp.hovered() && !clicked {
        resp.on_hover_text(format!("{full}\n{value}"));
    }
    clicked
}

impl App {
    /// The Info section's contents: the short view, or with `full` everything in the file.
    pub(crate) fn info_section(&mut self, ui: &mut egui::Ui, full: bool) {
        let p = self.pal;
        let (Some(s), Some(e)) = (self.shown.clone(), self.sel_entry().cloned()) else {
            ui.label(RichText::new("No image").size(11.5).color(p.text3));
            return;
        };
        // The image on screen is still the last file's while this one is read, or when it can't
        // be: its facts would be shown as this file's.
        if s.key != e.key || s.channel != self.channel {
            ui.label(RichText::new(self.not_shown_note(e.key, e.online)).size(11.5).color(p.text3));
            return;
        }
        // Read the file only once its image is on screen, so flicking doesn't queue reads.
        let read = if s.key == e.key && !e.online { self.info.get(e.key, &e.path, ui.ctx()) } else { None };
        let tags: &[Recorded] = read.as_ref().and_then(|r| r.tags.get(self.channel)).map_or(&[], |t| t.as_slice());
        let base = ui.scope_id();
        let key_facts = short_facts(&s.meta, read.as_ref().and_then(|r| r.meta.as_ref()), self.channel);

        // The short view: key facts not taken off, then pinned places this file has.
        ui.spacing_mut().item_spacing.y = 0.0;
        let mut unpin_fact = None;
        let mut toggle = None;
        for (name, value) in key_facts.iter().filter(|f| !self.info.hidden.contains(&f.0)) {
            if full {
                if row(ui, &p, name, value, true, name, base.with(("fact", *name))) {
                    unpin_fact = Some(*name);
                }
            } else {
                short_row(ui, &p, name, value);
            }
        }
        for place in &self.info.pinned {
            let Some((_, value)) = tags.iter().find(|t| &t.0 == place) else { continue };
            if full {
                if row(ui, &p, &short_name(place), value, true, place, base.with(("pinned", place))) {
                    toggle = Some(place.clone());
                }
            } else {
                short_row(ui, &p, &short_name(place), value);
            }
        }
        if let Some(f) = unpin_fact {
            self.info.hidden.push(f);
        }
        if !full {
            if let Some(t) = toggle {
                self.info.toggle_pin(&t);
            }
            return;
        }

        // Key facts taken off can be put back.
        if !self.info.hidden.is_empty() {
            ui.add_space(4.0);
            let mut back = None;
            for name in self.info.hidden.iter().copied() {
                if let Some((_, value)) = key_facts.iter().find(|f| f.0 == name) {
                    if row(ui, &p, name, value, false, name, base.with(("hidden", name))) {
                        back = Some(name);
                    }
                }
            }
            if let Some(b) = back {
                self.info.hidden.retain(|h| *h != b);
            }
        }

        // What else the file holds: its other channels and its spectrum images.
        let channels = &s.meta.channels;
        let spectra = read.as_ref().map_or(&[][..], |r| r.spectra.as_slice());
        if channels.len() > 1 || !spectra.is_empty() {
            ui.add_space(8.0);
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(RichText::new("Contents").size(11.5).color(p.text2).strong());
            if channels.len() > 1 {
                let names = channels.iter().enumerate().map(|(k, c)| if k == self.channel { format!("{c} (shown)") } else { c.clone() }).collect::<Vec<_>>().join(", ");
                ui.add(egui::Label::new(RichText::new(format!("{} images: {names}", channels.len())).size(11.5).color(p.text)).wrap());
            }
            for l in spectra {
                ui.add(egui::Label::new(RichText::new(l).size(11.5).color(p.text)).wrap());
            }
        }

        // Everything in the file.
        ui.add_space(8.0);
        ui.spacing_mut().item_spacing.y = 4.0;
        if read.is_none() {
            ui.label(RichText::new(if e.online { "Online-only file" } else { "Reading…" }).size(11.5).color(p.text3));
        } else if tags.is_empty() {

        } else {
            ui.add(egui::TextEdit::singleline(&mut self.info.search).hint_text("Search").desired_width(ui.available_width()));
            let shown = matching(tags, &self.info.search);
            let height = (ui.ctx().content_rect().height() * 0.4).max(160.0);
            ui.spacing_mut().item_spacing.y = 0.0;
            egui::ScrollArea::vertical().id_salt("info all").max_height(height).auto_shrink([false, true]).show_rows(ui, ROW, shown.len(), |ui, range| {
                for (place, value) in &shown[range] {
                    let pinned = self.info.pinned.contains(place);
                    if row(ui, &p, &short_name(place), value, pinned, place, base.with(("tag", place))) {
                        toggle = Some(place.clone());
                    }
                }
            });
        }
        if let Some(t) = toggle {
            self.info.toggle_pin(&t);
        }
    }
}

/// A row of the short view: name and value, the value wrapping if it must.
fn short_row(ui: &mut egui::Ui, p: &Pal, name: &str, value: &str) {
    ui.horizontal_top(|ui| {
        let (r, _) = ui.allocate_exact_size(vec2(96.0, 17.0), Sense::hover());
        ui.painter_at(r).text(Pos2::new(r.left(), r.center().y), Align2::LEFT_CENTER, name, FontId::proportional(11.5), p.text2);
        ui.add(egui::Label::new(RichText::new(value).size(11.5).color(p.text)).wrap());
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use browse_core::metadata::{Acquired, Format, ImageMeta};

    fn thumb(scale: Option<f64>) -> ThumbMeta {
        ThumbMeta { w: 2048, h: 1024, frames: 1, scale, unit: "nm".into(), ..Default::default() }
    }

    #[test]
    fn info_leaves_out_what_the_file_does_not_record() {
        let names: Vec<_> = short_facts(&thumb(None), None, 0).into_iter().map(|f| f.0).collect();
        assert_eq!(names, ["Image size"]);
        let names: Vec<_> = short_facts(&thumb(Some(0.012)), None, 0).into_iter().map(|f| f.0).collect();
        assert_eq!(names, ["Pixel size", "Image size", "Field of view"]);
    }

    #[test]
    fn info_shows_the_files_facts_in_order() {
        let file = Meta {
            format: Format::Emd,
            images: vec![ImageMeta { detector: Some("HAADF".into()), dwell_s: Some(2e-6), ..Default::default() }],
            magnification: Some(1e6),
            voltage_v: Some(300_000.0),
            acquired: Some(Acquired { date: Some("2025-03-04".into()), time: Some("12:30:01".into()), clock: Clock::Utc, epoch_s: None, unclear_date: None }),
        };
        let f = short_facts(&thumb(Some(0.012)), Some(&file), 0);
        let names: Vec<_> = f.iter().map(|x| x.0).collect();
        assert_eq!(names, ["Pixel size", "Image size", "Field of view", "Voltage", "Dwell time", "Detector", "Taken"]);
        assert_eq!(f[3].1, "300 kV");
        assert_eq!(f[4].1, "2 µs");
        assert_eq!(f[6].1, "2025-03-04 12:30:01 UTC");
        // A date that can't be read for certain is left out.
        let mut unclear = file.clone();
        unclear.acquired.as_mut().unwrap().date = None;
        assert!(short_facts(&thumb(Some(0.012)), Some(&unclear), 0).iter().all(|x| x.0 != "Taken"));
    }

    #[test]
    fn dwell_times_read_naturally() {
        assert_eq!(dwell(2e-6), "2 µs");
        assert_eq!(dwell(0.5e-6), "0.5 µs");
        assert_eq!(dwell(50e-9), "50 ns");
        assert_eq!(dwell(12.5e-6), "12.5 µs");
    }

    #[test]
    fn pinned_places_get_short_names() {
        assert_eq!(short_name("Optics.AccelerationVoltage"), "AccelerationVoltage");
        assert_eq!(short_name("CustomProperties.StemMagnification.value"), "StemMagnification value");
        assert_eq!(short_name("Detectors.2"), "Detectors 2");
        assert_eq!(short_name("Name"), "Name");
    }

    #[test]
    fn search_matches_names_and_values_ignoring_case() {
        let tags = vec![("Optics.AccelerationVoltage".to_string(), "80000".to_string()), ("Scan.DwellTime".to_string(), "3e-6".to_string()), ("Detector".to_string(), "HAADF".to_string())];
        assert_eq!(matching(&tags, "").len(), 3);
        assert_eq!(matching(&tags, "voltage").len(), 1);
        assert_eq!(matching(&tags, "haadf")[0].0, "Detector");
        assert!(matching(&tags, "nothing like this").is_empty());
    }

    #[test]
    fn a_pin_goes_on_and_comes_off() {
        let mut s = InfoState::default();
        s.toggle_pin("Optics.AccelerationVoltage");
        s.toggle_pin("Scan.DwellTime");
        assert_eq!(s.pinned, ["Optics.AccelerationVoltage", "Scan.DwellTime"]);
        s.toggle_pin("Optics.AccelerationVoltage");
        assert_eq!(s.pinned, ["Scan.DwellTime"]);
    }
}
