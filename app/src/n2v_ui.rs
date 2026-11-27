//! The Noise2Void view: training a network on the image shown, with the result live beside the
//! original, and its settings, presets, loss plot and models in a panel on the right. It takes
//! over the image area while open. Applying a model is the Noise2Void filter
//! (`browse_core::n2v::filter`), added here with Add as filter.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use browse_core::layers::ImageInfo;
use browse_core::layers::tool_data::{Chart, Series};
use browse_core::loader::Loaded;
use browse_core::n2v::client::{Frame, From, Session};
use browse_core::n2v::filter::{Model, Noise2Void};
use browse_core::n2v::{self, Preset, Settings};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, UiBuilder, Vec2};
use serde_json::Value as Json;

use crate::App;
use crate::display::Slot;
use crate::pane::PanZoom;

const PANEL_W: f32 = 310.0;
/// Above this many pixels only the part on screen is updated while training.
const WHOLE_LIVE: usize = 2048 * 2048;
const STRUCT_LENGTHS: [u32; 5] = [1, 3, 5, 7, 9];

#[derive(Clone, Copy, PartialEq)]
enum Frames {
    This,
    All,
    Range,
}

/// The image a run is of: file, channel, the frames trained on and the one shown.
#[derive(Clone, PartialEq)]
struct Of {
    key: u64,
    channel: usize,
    version: u64,
    shown: usize,
    /// Width of the frame.
    w: usize,
}

/// Work done off the window's thread.
enum Done {
    Loaded(Result<(PathBuf, Vec<u8>, Json), String>),
    Saved(Result<PathBuf, String>),
    ForFilter(Result<(Vec<u8>, Json), String>),
    Preview(Of, Result<Vec<f32>, String>),
}

pub(crate) struct N2vUi {
    pub open: bool,
    settings: Settings,
    builtin: Vec<Preset>,
    mine: Vec<Preset>,
    naming: Option<String>,
    frames: Frames,
    range: [usize; 2],
    session: Option<Arc<Session>>,
    /// Why training can't start, from the last try.
    problem: Option<String>,
    /// What the live image is of, and the image itself, put together from the parts sent.
    of: Option<Of>,
    live: Vec<f32>,
    live_step: u32,
    live_done: bool,
    images_seen: u64,
    /// Weights to train on from: a loaded model, or a finished run (Continue).
    loaded: Option<(String, Json)>,
    trained: bool,
    pz: PanZoom,
    split: f32,
    dragging_split: bool,
    tex_orig: Option<(egui::TextureHandle, (u64, usize, usize, u64))>,
    tex_live: Option<egui::TextureHandle>,
    /// The part of the live picture to redraw: [x0, y0, w, h], or the whole of it.
    live_dirty: Option<[usize; 4]>,
    levels: Option<((u64, usize, usize, u64), [f32; 2])>,
    region_sent: Option<[usize; 4]>,
    region_at: Option<Instant>,
    busy: Option<(&'static str, Receiver<Done>)>,
    message: Option<(String, bool)>,
    pub(crate) addon: crate::n2v_addon_ui::AddonUi,
}

impl Default for N2vUi {
    fn default() -> Self {
        let mine = presets_file().and_then(|p| n2v::read_presets(&p).ok()).unwrap_or_default();
        crate::n2v_addon_ui::load_pointer();
        N2vUi {
            open: false,
            settings: Settings::default(),
            builtin: n2v::builtin_presets(),
            mine,
            naming: None,
            frames: Frames::This,
            range: [0, 0],
            session: None,
            problem: None,
            of: None,
            live: Vec::new(),
            live_step: 0,
            live_done: false,
            images_seen: 0,
            loaded: None,
            trained: false,
            pz: PanZoom::default(),
            split: 0.5,
            dragging_split: false,
            tex_orig: None,
            tex_live: None,
            live_dirty: None,
            levels: None,
            region_sent: None,
            region_at: None,
            busy: None,
            message: None,
            addon: Default::default(),
        }
    }
}

/// Where saved presets are kept: beside the viewer's settings file. Written only when the user
/// saves a preset.
fn presets_file() -> Option<PathBuf> {
    Some(crate::prefs::settings_file()?.parent()?.join("n2v_presets.json"))
}

fn info_of(s: &Loaded) -> ImageInfo {
    ImageInfo { w: s.meta.w, h: s.meta.h, scale: s.meta.scale, unit: s.meta.unit.clone(), channels: s.meta.channels.clone(), channel: s.channel, timing: s.meta.timing.clone() }
}

/// A picture of `v` between `lo` and `hi` in `map`.
fn picture(v: &[f32], w: usize, h: usize, lo: f32, hi: f32, map: browse_core::Colormap) -> egui::ColorImage {
    picture_part(v, None, w, [0, 0, w, h], lo, hi, map)
}

/// A picture of part `r` ([x0, y0, w, h]) of an image `w` wide. Where `v` has no value yet
/// (NaN), `under` is shown dimmed: the original, before the live result reaches that part.
fn picture_part(v: &[f32], under: Option<&[f32]>, w: usize, r: [usize; 4], lo: f32, hi: f32, map: browse_core::Colormap) -> egui::ColorImage {
    let n = map.len();
    let lut: Vec<Color32> = (0..n).map(|i| map.rgb(i)).map(|c| Color32::from_rgb(c[0], c[1], c[2])).collect();
    let g = (n - 1) as f32 / (hi - lo).max(1e-30);
    let colour = |x: f32| lut[((x - lo) * g).clamp(0.0, (n - 1) as f32) as usize];
    let mut pixels = Vec::with_capacity(r[2] * r[3]);
    for y in r[1]..r[1] + r[3] {
        for i in y * w + r[0]..y * w + r[0] + r[2] {
            let x = v[i];
            pixels.push(if x.is_finite() {
                colour(x)
            } else {
                match under.map(|u| u[i]).filter(|u| u.is_finite()) {
                    Some(u) => colour(u).gamma_multiply(0.3).to_opaque(),
                    None => Color32::BLACK,
                }
            });
        }
    }
    egui::ColorImage::new([r[2], r[3]], pixels)
}

/// The smallest region holding both.
fn union(a: Option<[usize; 4]>, b: [usize; 4]) -> [usize; 4] {
    let Some(a) = a else { return b };
    let (x0, y0) = (a[0].min(b[0]), a[1].min(b[1]));
    let (x1, y1) = ((a[0] + a[2]).max(b[0] + b[2]), (a[1] + a[3]).max(b[1] + b[3]));
    [x0, y0, x1 - x0, y1 - y0]
}

impl N2vUi {
    fn preset_name(&self) -> String {
        let all: Vec<Preset> = self.builtin.iter().chain(&self.mine).cloned().collect();
        n2v::preset_of(&self.settings, &all).unwrap_or("Custom").to_string()
    }

    /// End the trainers now (the view's and the filter's), freeing the add-on's libraries.
    pub(crate) fn stop_trainers(&mut self) {
        if let Some(s) = self.session.take() {
            s.kill();
        }
        self.trained = false;
        n2v::filter::end_apply();
    }

    fn training(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.with_state(|st| st.training))
    }

    /// The trainer, started if need be.
    fn session(&mut self, ctx: &egui::Context) -> Result<Arc<Session>, String> {
        if let Some(s) = self.session.as_ref().filter(|s| !s.with_state(|st| st.ended)) {
            return Ok(s.clone());
        }
        let t = n2v::find_trainer()?;
        let c = ctx.clone();
        let s = Arc::new(Session::start(&t, move || c.request_repaint())?);
        self.session = Some(s.clone());
        self.trained = false;
        Ok(s)
    }

    /// Take in what the trainer sent: new parts of the live image.
    fn take_images(&mut self) {
        let Some(s) = &self.session else { return };
        let (n, im) = s.with_state(|st| (st.images, st.image.clone()));
        if n == self.images_seen {
            return;
        }
        self.images_seen = n;
        let (Some(im), Some(of)) = (im, &self.of) else { return };
        let [x0, y0, w, h] = im.region;
        let full_w = of.w;
        if x0 + w > full_w {
            return;
        }
        for r in 0..h {
            let dst = (y0 + r) * full_w + x0;
            if dst + w <= self.live.len() {
                self.live[dst..dst + w].copy_from_slice(&im.data[r * w..(r + 1) * w]);
            }
        }
        self.live_step = im.step;
        self.live_done = im.done;
        self.live_dirty = Some(union(self.live_dirty, [x0, y0, w, h]));
    }

    fn take_done(&mut self) -> Option<Done> {
        let (_, rx) = self.busy.as_ref()?;
        match rx.try_recv() {
            Ok(d) => {
                // A loaded model is followed by its preview: keep listening for it.
                if matches!(d, Done::Loaded(Ok(_))) {
                    let rx = self.busy.take().unwrap().1;
                    self.busy = Some(("Denoising with the model…", rx));
                } else {
                    self.busy = None;
                }
                Some(d)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(_) => {
                self.busy = None;
                None
            }
        }
    }
}

impl App {
    pub(crate) fn open_n2v(&mut self) {
        self.n2v.open = true;
        self.n2v.addon.look_again();
        self.n2v.message = None;
    }

    /// The view, in the image area.
    pub(crate) fn n2v_view(&mut self, ui: &mut egui::Ui) {
        let all = ui.max_rect();
        let panel = Rect::from_min_max(Pos2::new(all.right() - PANEL_W, all.top()), all.max);
        let image = Rect::from_min_max(all.min, Pos2::new(panel.left(), all.bottom()));
        self.n2v.take_images();
        if let Some(d) = self.n2v.take_done() {
            self.n2v_done(d);
        }
        self.n2v_image(ui, image);
        ui.scope_builder(UiBuilder::new().max_rect(panel.shrink2(Vec2::new(10.0, 8.0))), |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.n2v_panel(ui));
        });
        if self.n2v.training() || self.n2v.busy.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }
    }

    fn n2v_shown(&self) -> Option<(Arc<Loaded>, usize)> {
        let s = self.shown.clone().filter(|s| s.channel == self.channel)?;
        let f = self.frame.min(s.nframes.saturating_sub(1));
        Some((s, f))
    }

    fn n2v_image(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, p.bgv);
        let Some((s, f)) = self.n2v_shown() else {
            painter.text(rect.center(), Align2::CENTER_CENTER, "No image", FontId::proportional(13.0), p.text2);
            return;
        };
        let (w, h) = (s.meta.w, s.meta.h);
        let id = (s.key, s.channel, f, s.version);
        let map = self.disp.shown(Slot::Image);
        let u = &mut self.n2v;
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
            let img = picture(&s.data[f * w * h..(f + 1) * w * h], w, h, lo, hi, map);
            u.tex_orig = Some((ui.ctx().load_texture("n2v original", img, egui::TextureOptions::NEAREST), id));
            u.tex_live = None;
        }
        let of_here = u.of.as_ref().is_some_and(|o| (o.key, o.channel, o.shown, o.version) == id);
        if of_here && u.live.len() == w * h {
            // Only the part the trainer sent is redrawn, so a large image stays quick to pan
            // and zoom while it trains.
            let orig = &s.data[f * w * h..(f + 1) * w * h];
            match (&mut u.tex_live, u.live_dirty.take()) {
                (None, _) => {
                    let img = picture_part(&u.live, Some(orig), w, [0, 0, w, h], lo, hi, map);
                    u.tex_live = Some(ui.ctx().load_texture("n2v live", img, egui::TextureOptions::NEAREST));
                }
                (Some(t), Some(r)) if r[0] + r[2] <= w && r[1] + r[3] <= h && r[2] * r[3] > 0 => {
                    t.set_partial([r[0], r[1]], picture_part(&u.live, Some(orig), w, r, lo, hi, map), egui::TextureOptions::NEAREST);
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
            u.pz.input(ui, &resp, rect, true);
            // Ctrl with the wheel, and a trackpad pinch, come as a zoom.
            let pinch = ui.input(|i| i.zoom_delta());
            if let (Some(ptr), true) = (resp.hover_pos(), pinch != 1.0) {
                let before = u.pz.to_image(rect, ptr);
                u.pz.zoom = (u.pz.zoom * pinch).clamp(0.02, 64.0);
                u.pz.center = before - (ptr - rect.center()) / u.pz.zoom;
                u.pz.fit = false;
            }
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
            if u.region_sent != Some(want) && due && !resp.dragged() {
                if let Some(s) = &u.session {
                    let _ = s.set_region(Some(want));
                }
                u.region_sent = Some(want);
                u.region_at = Some(Instant::now());
            }
        }
    }

    fn n2v_panel(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let shown = self.n2v_shown();
        let info = shown.as_ref().map(|(s, _)| info_of(s));
        let nm = info.as_ref().and_then(|i| i.nm_per_px());
        let nframes = shown.as_ref().map_or(1, |(s, _)| s.nframes);
        let training = self.n2v.training();
        let state = self.n2v.session.as_ref().map(|s| s.state());

        ui.horizontal(|ui| {
            ui.label(RichText::new("Noise2Void").size(15.0).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Close").clicked() {
                    self.n2v.open = false;
                }
            });
        });
        let device = state.as_ref().and_then(|st| st.device.clone().map(|d| format!("{d}{}", st.precision.as_deref().map(|x| format!(" · {x}")).unwrap_or_default())));
        if let Some(d) = device {
            ui.label(RichText::new(d).size(11.0).color(p.text3));
        }
        if let Some(e) = &self.n2v.problem {
            ui.label(RichText::new(e).color(p.warn));
        }
        ui.add_space(6.0);
        // Without the add-on, offer it first.
        if !self.n2v.addon.ready() || self.n2v.addon.installing() {
            self.n2v_addon_section(ui);
            if !self.n2v.addon.ready() {
                return;
            }
            self.n2v.problem = None;
            ui.add_space(8.0);
        }

        let u = &mut self.n2v;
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
                ui.add(egui::DragValue::new(&mut s.steps).range(10..=200_000).speed(10.0)).on_hover_text("The most steps a run takes. Stop ends it sooner.");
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
                    let mut c = s.crop / 32;
                    ui.add(egui::DragValue::new(&mut c).range(2..=32).custom_formatter(|v, _| format!("{} px", v as u32 * 32)).custom_parser(|t| t.trim_end_matches("px").trim().parse::<f64>().ok().map(|v| (v / 32.0).round())));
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
                    ui.checkbox(&mut s.average_flips, "").on_hover_text("Average the results of the four flips of the image. Four times the denoising time.");
                    ui.end_row();
                    ui.label("Update every");
                    ui.add(egui::DragValue::new(&mut s.update_seconds).range(0.2..=30.0).speed(0.1).suffix(" s"));
                    ui.end_row();
                });
            });
            if nframes > 1 {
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

        ui.add_space(8.0);
        let problem = info.as_ref().and_then(|i| self.n2v.settings.problem(nm, i.w, i.h));
        let can_continue = self.n2v.trained || self.n2v.loaded.is_some();
        ui.horizontal(|ui| {
            if training {
                if ui.button("Stop").clicked() {
                    if let Some(s) = &self.n2v.session {
                        let _ = s.stop();
                    }
                }
            } else {
                let label = if self.n2v.loaded.is_some() && !self.n2v.trained { "Train from model" } else { "Train" };
                let r = ui.add_enabled(problem.is_none() && shown.is_some() && self.n2v.busy.is_none(), egui::Button::new(label));
                if r.clicked() {
                    let from = if self.n2v.loaded.is_some() && !self.n2v.trained { From::Model } else { From::Scratch };
                    self.n2v_train(ui.ctx(), from);
                }
                if ui.add_enabled(can_continue && self.n2v.trained && problem.is_none() && self.n2v.busy.is_none(), egui::Button::new("Continue")).on_hover_text("Train a further Steps from where it stopped").clicked() {
                    self.n2v_train(ui.ctx(), From::Current);
                }
            }
        });
        if let Some(pr) = &problem {
            ui.label(RichText::new(pr).color(p.warn));
        }
        if let Some(st) = &state {
            if st.training || st.finished.is_some() {
                let frac = if st.steps > 0 { st.step as f32 / st.steps as f32 } else { 0.0 };
                let text = match (st.training, st.finished) {
                    (true, _) => match st.seconds_left() {
                        Some(t) => format!("{}/{} · {} left", st.step, st.steps, secs(t)),
                        None => format!("{}/{}", st.step, st.steps),
                    },
                    (false, Some((n, true))) => format!("Stopped at {n}"),
                    (false, Some((n, false))) => format!("Done: {n} steps"),
                    _ => String::new(),
                };
                ui.add(egui::ProgressBar::new(frac).desired_height(12.0).text(RichText::new(text).size(10.5)));
            }
            for n in &st.notes {
                ui.label(RichText::new(n).size(11.0).color(p.warn));
            }
            if let Some(e) = &st.error {
                ui.label(RichText::new(e).color(p.err));
            }
            if !st.losses.is_empty() {
                ui.add_space(6.0);
                crate::layers_ui::tool_plots::chart(ui, &p, &loss_chart(st));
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
        let has_weights = self.n2v.trained || self.n2v.loaded.is_some();
        let idle = !training && self.n2v.busy.is_none();
        if let Some((name, meta)) = &self.n2v.loaded {
            let steps = meta["steps_done"].as_u64().unwrap_or(0);
            ui.label(RichText::new(format!("Model: {name} · {steps} steps")).size(11.0).color(p.text2));
            if let (Some(a), Some(b)) = (meta["nm"].as_f64(), nm) {
                if (a / b - 1.0).abs() > 0.1 {
                    ui.label(RichText::new(format!("Trained at {a:.4} nm per pixel; this image is {b:.4}")).size(11.0).color(p.warn));
                }
            }
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(idle && has_weights, egui::Button::new("Save model…")).clicked() {
                self.n2v_save_model();
            }
            if ui.add_enabled(idle, egui::Button::new("Load model…")).clicked() {
                self.n2v_load_model(ui.ctx());
            }
        });
        let add = ui.add_enabled(idle && has_weights, egui::Button::new("Add as filter")).on_hover_text("Apply this model in the filter stack, to this image or any other");
        if add.clicked() {
            self.n2v_for_filter();
        }
        if let Some((what, _)) = &self.n2v.busy {
            ui.label(RichText::new(*what).size(11.0).color(p.text2));
        }
        if let Some((m, bad)) = &self.n2v.message {
            ui.label(RichText::new(m).size(11.0).color(if *bad { p.warn } else { p.text2 }));
        }
    }

    fn n2v_train(&mut self, ctx: &egui::Context, from: From) {
        let Some((s, f)) = self.n2v_shown() else { return };
        let session = match self.n2v.session(ctx) {
            Ok(x) => x,
            Err(e) => {
                self.n2v.problem = Some(e);
                return;
            }
        };
        self.n2v.problem = None;
        let (w, h) = (s.meta.w, s.meta.h);
        let nm = info_of(&s).nm_per_px();
        let list: Vec<usize> = match self.n2v.frames {
            _ if s.nframes == 1 => vec![0],
            Frames::This => vec![f],
            Frames::All => (0..s.nframes).collect(),
            Frames::Range => (self.n2v.range[0].min(s.nframes - 1)..=self.n2v.range[1].min(s.nframes - 1)).collect(),
        };
        let show = list.iter().position(|&i| i == f).unwrap_or(0);
        let shown_frame = list[show];
        let frames: Vec<Frame> = list.iter().map(|&i| Frame { w, h, nm, data: &s.data[i * w * h..(i + 1) * w * h] }).collect();
        let region = (w * h > WHOLE_LIVE).then(|| self.n2v.region_sent).flatten();
        let name = s.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let of = Of { key: s.key, channel: s.channel, version: s.version, shown: shown_frame, w };
        if self.n2v.of.as_ref() != Some(&of) || self.n2v.live.len() != w * h {
            self.n2v.live = vec![f32::NAN; w * h];
            self.n2v.tex_live = None;
        }
        self.n2v.of = Some(of);
        self.n2v.live_done = false;
        match session.train(&self.n2v.settings, &frames, show, region, from, &name) {
            Ok(()) => self.n2v.trained = true,
            Err(e) => self.n2v.problem = Some(e),
        }
    }

    fn n2v_save_model(&mut self) {
        let Some(session) = self.n2v.session.clone() else { return };
        let stem = self.shown.as_ref().and_then(|s| s.path.file_stem().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "model".into());
        let dir = self.shown.as_ref().and_then(|s| s.path.parent().map(|d| d.to_path_buf()));
        let mut d = rfd::AsyncFileDialog::new().set_file_name(format!("{stem}_n2v.safetensors")).add_filter("Noise2Void model", &["safetensors"]);
        if let Some(dir) = dir {
            d = d.set_directory(dir);
        }
        let future = d.save_file();
        let (tx, rx) = channel();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            if let Some(path) = pollster::block_on(future).map(|h| h.path().to_path_buf()) {
                let _ = tx.send(Done::Saved(session.save(Some(&path)).map(|_| path)));
            }
            ctx.request_repaint();
        });
        self.n2v.busy = Some(("Saving the model…", rx));
    }

    fn n2v_load_model(&mut self, ctx: &egui::Context) {
        let session = match self.n2v.session(ctx) {
            Ok(x) => x,
            Err(e) => {
                self.n2v.problem = Some(e);
                return;
            }
        };
        let future = rfd::AsyncFileDialog::new().add_filter("Noise2Void model", &["safetensors"]).pick_file();
        let shown = self.n2v_shown();
        let (tx, rx) = channel();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let Some(path) = pollster::block_on(future).map(|h| h.path().to_path_buf()) else {
                ctx.request_repaint();
                return;
            };
            let got = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display())).and_then(|bytes| session.load(Ok(&path)).map(|meta| (path.clone(), bytes, meta)));
            let ok = got.is_ok();
            let _ = tx.send(Done::Loaded(got));
            // Show what it does to the image on screen straight away.
            if let (true, Some((s, f))) = (ok, shown) {
                let (w, h) = (s.meta.w, s.meta.h);
                let nm = info_of(&s).nm_per_px();
                let frame = Frame { w, h, nm, data: &s.data[f * w * h..(f + 1) * w * h] };
                let of = Of { key: s.key, channel: s.channel, version: s.version, shown: f, w };
                let _ = tx.send(Done::Preview(of, session.denoise(&frame, None, None, &|| false)));
            }
            ctx.request_repaint();
        });
        self.n2v.busy = Some(("Loading the model…", rx));
    }

    fn n2v_for_filter(&mut self) {
        let Some(session) = self.n2v.session.clone() else { return };
        let (tx, rx) = channel();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let got = session.save(None).and_then(|b| {
                let b = b.ok_or("The trainer sent no model")?;
                let meta = n2v::model_meta(&b).ok_or("The trainer's model has no header")?;
                Ok((b, meta))
            });
            let _ = tx.send(Done::ForFilter(got));
            ctx.request_repaint();
        });
        self.n2v.busy = Some(("Handing the model over…", rx));
    }

    fn n2v_done(&mut self, d: Done) {
        let u = &mut self.n2v;
        match d {
            Done::Loaded(Ok((path, _bytes, meta))) => {
                if let Ok(s) = serde_json::from_value::<Settings>(meta["settings"].clone()) {
                    u.settings = s;
                }
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                u.loaded = Some((name, meta));
                u.trained = false;
                u.message = None;
            }
            Done::Loaded(Err(e)) | Done::Saved(Err(e)) | Done::ForFilter(Err(e)) => u.message = Some((e, true)),
            Done::Saved(Ok(path)) => u.message = Some((format!("Saved {}", path.display()), false)),
            Done::Preview(of, Ok(v)) => {
                u.of = Some(of);
                u.live = v;
                u.live_step = u.loaded.as_ref().and_then(|l| l.1["steps_done"].as_u64()).unwrap_or(0) as u32;
                u.live_done = true;
                u.live_dirty = None;
                u.tex_live = None;
            }
            Done::Preview(_, Err(e)) => u.message = Some((e, true)),
            Done::ForFilter(Ok((bytes, meta))) => {
                let name = match &u.loaded {
                    Some((n, _)) if !u.trained => n.clone(),
                    _ => meta["source"].as_str().map(|s| format!("trained on {s}")).unwrap_or_else(|| "model".into()),
                };
                let model = Model::new(name, bytes, meta);
                u.open = false;
                self.add_layer(Arc::new(Noise2Void::with(model)));
            }
        }
    }
}

fn save_presets(mine: &[Preset]) -> Option<(String, bool)> {
    let Some(path) = presets_file() else { return Some(("No settings folder for presets".into(), true)) };
    match n2v::write_presets(&path, mine) {
        Ok(()) => None,
        Err(e) => Some((e, true)),
    }
}

fn secs(t: f64) -> String {
    if t < 90.0 { format!("{t:.0} s") } else { format!("{:.0} min", t / 60.0) }
}

/// The losses as a chart: the training loss smoothed over 10 steps, and the held-out loss.
fn loss_chart(st: &browse_core::n2v::client::State) -> Chart {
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
