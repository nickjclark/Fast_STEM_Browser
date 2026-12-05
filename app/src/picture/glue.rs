//! The one place where the picture meets the rest of the window. What the picture's structs read
//! comes in as an [`Around`], built from the window's fields each time; what they need the window
//! to do (open a menu's choice, save a table, swap the views) comes back as an event, done here.
//!
//! What draws the panes stays here: it hands the pointer to the tools, the layers' inputs and the
//! 4D and spectrum views, which are other parts of the window, and puts the picture's own parts
//! between them.

use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Vec2};
use fsb_engine::filters::fft_view::{FftImage, angle_deg};
use fsb_engine::filters::ViewKind;
use fsb_engine::listing::Entry;
use fsb_engine::loader::Loaded;
use fsb_engine::fmt_len;

use crate::App;
use crate::picture::around::around;
use crate::picture::compare::{Part, ViewMode, Which};
use crate::picture::display::{Active, DisplayIn};
use crate::picture::fft_pane::{FftHover, FftPane, FftZoom, MenuEvent, MenuIn, StepIn, picture_and_strip, unit_of};
use crate::picture::main_view::{beside_mid, crosshair, echo_point, light_under, reciprocal_text, scale_bar};
use crate::picture::main_view::VersionView;
use crate::picture::pane;
use crate::picture::view;
use crate::picture::polar_view::{PolarInput, PolarView, g_at};
use crate::picture::side_view::{SideView, STRIP_H, jobs_box};
use crate::tools::overlays::{ImagePane, Shown};

impl App {
    // ---------------------------------------------------------------- what the picture reads

    /// What the main area and the small pane show now.
    pub(crate) fn parts(&self) -> (Vec<Part>, Part) {
        self.pic.parts(&around!(self))
    }

    /// The view beside the image now, if any.
    pub(crate) fn side_view(&self) -> Option<SideView> {
        SideView::of(&self.layers, self.shown.is_some())
    }

    /// The 4D view is on: a 4D file is shown.
    pub(crate) fn fourd_on(&self) -> bool {
        self.side_view() == Some(SideView::FourD)
    }

    /// The spectrum view is on: a file with a spectrum image is shown.
    pub(crate) fn spectrum_on(&self) -> bool {
        self.side_view() == Some(SideView::Spectrum)
    }

    /// The FFT is in the main area (not log-polar), so measuring there is on the FFT.
    pub(crate) fn measure_on_fft(&self) -> bool {
        self.fft.main_on(self.parts().0.first().copied())
    }

    /// The FFT is in the main area, given what comes first there.
    pub(crate) fn on_fft_with(&self, first: Option<Part>) -> bool {
        self.fft.main_on(first)
    }

    /// Fit: the image, or the FFT when it is in the main area.
    pub(crate) fn zoom_fit(&mut self) {
        let on_fft = self.measure_on_fft();
        self.pic.zoom_fit(&mut self.fft, on_fft);
    }

    /// 1:1: one image pixel, or one FFT sample, to a pixel of the screen.
    pub(crate) fn zoom_actual(&mut self, ppp: f32) {
        let on_fft = self.measure_on_fft();
        self.pic.zoom_actual(&mut self.fft, on_fft, ppp);
    }

    /// Exchange the image and the FFT. A split exchanges with the other split.
    pub(crate) fn swap_views(&mut self) {
        if let Some(mode) = self.pic.swap_views() {
            self.show_view(mode);
        }
    }

    /// The FFT, or the image when swapped, in the small pane.
    pub(crate) fn small_pane(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        let (_, small) = self.parts();
        let slot = self.pic.slots.slot("small pane");
        self.draw_part(ui, rect, small, false, slot, 0);
    }

    /// The Display section: the settings of the active view.
    pub(crate) fn display_section(&mut self, ui: &mut egui::Ui, full: bool) {
        if self.fourd_on() && self.fourd.on_pattern {
            return self.pattern_display(ui, full, full);
        }
        let residual = self.pic.cmp.probe.is_some() && self.pic.cmp.mode == ViewMode::Residual;
        // Only the selected file's image: the last file's stays on screen while the next is read.
        let stats = if self.pic.disp.active == Active::Image && !residual {
            let sel = self.sel_entry().map(|e| e.key);
            self.shown.clone().filter(|s| Some(s.key) == sel && s.channel == self.channel).map(|s| {
                let (parts, small) = self.parts();
                let which = parts.iter().chain([&small]).find_map(|q| if let Part::Image(w) = q { Some(*w) } else { None }).unwrap_or(Which::Final);
                self.layers.stats_for(which, &s, &self.pic.cmp)
            })
        } else {
            None
        };
        let d = DisplayIn { pal: self.pal, fft: &self.fft, colour: self.layers.colour_picture(), stats };
        self.pic.display_section(ui, full, &d);
    }

    /// Once a frame: take in finished FFTs and ask for what is needed.
    pub(crate) fn fft_step(&mut self, ctx: &egui::Context) {
        let unreadable = || self.browser.sel_entry().is_none_or(|e| e.online || matches!(self.loader.get(e.key, self.channel), Some(Err(_))));
        let parts = || self.pic.parts(&around!(self));
        let inn = StepIn { pic: &self.pic, layers: &self.layers, region: &self.region, shown: self.shown.as_ref(), channel: self.channel, selected: self.browser.sel_entry().map(|e| e.key), parts: &parts, unreadable: &unreadable };
        self.fft.step(ctx, &inn);
    }

    /// The FFT's right-click menu, and what it chose.
    pub(crate) fn fft_menu(&mut self, resp: &egui::Response, m: Option<&Arc<FftImage>>, which: Which) {
        let image = self.browser.sel_entry().map(|e| (e.key, self.channel));
        let marks = &self.marks;
        let any = || image.is_some_and(|i| !marks.of(i).is_empty());
        let inn = MenuIn { region_on: self.region.on, region_round: self.region.round, rulers: marks.rulers, across: marks.across, any_marks: &any };
        let events = self.fft.menu(resp, m, which, &self.pal, &mut self.pic.disp, &self.layers, &inn);
        self.menu_events(events);
    }

    /// Does what a menu of the picture chose.
    fn menu_events(&mut self, events: Vec<MenuEvent>) {
        for e in events {
            match e {
                MenuEvent::Region(None) => self.region.on = false,
                MenuEvent::Region(Some(round)) => {
                    self.region.on = true;
                    self.region.round = round;
                }
                MenuEvent::Rulers(on) => self.marks.rulers = on,
                MenuEvent::Across(on) => self.marks.across = on,
                MenuEvent::ClearMarks => {
                    if let Some(i) = self.marks_image() {
                        self.marks.clear(i);
                    }
                }
                MenuEvent::SwapViews => self.swap_views(),
                MenuEvent::Ask(wanted) => self.out.save.ask(wanted),
            }
        }
    }

    // ---------------------------------------------------------------- the main area

    /// What to say in place of the selected file's image while it isn't on screen: kept online
    /// only, the reason it can't be read, or that it is being read.
    pub(crate) fn not_shown_note(&self, key: u64, online: bool) -> String {
        if online {
            "Online-only file".to_string()
        } else if let Some(Err(er)) = self.loader.get(key, self.channel) {
            format!("Can't show: {er}")
        } else {
            "Reading…".to_string()
        }
    }

    /// The main area: the picture in the view its output has, and the work going on over it.
    pub(crate) fn main_area(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        let beside = self.main_pictures(ui);
        // The 4D and spectrum views list the work in their own box, with what they are doing.
        if !beside {
            let work = self.layers.engine.work();
            let p = self.pal;
            crate::picture::side_view::jobs_box(ui, rect, &p, &work, None, false);
        }
    }

    /// The picture or pictures in the main area. True when a side view drew them.
    fn main_pictures(&mut self, ui: &mut egui::Ui) -> bool {
        let rect = ui.max_rect();
        self.layers.note_rect("main_picture", rect);
        if self.layers.viewer() == crate::picture::viewer::Viewer::Plot {
            self.plot_view(ui, rect);
            return false;
        }
        let (parts, _) = self.parts();
        if self.pic.cmp.probe.is_some() && self.pic.cmp.mode == ViewMode::Layer(ViewKind::Tiles) {
            self.tiles_view(ui, rect);
            return false;
        }
        if self.pic.cmp.probe.as_ref().is_some_and(|p| !p.more.is_empty()) && parts.len() > 2 {
            self.side_by_side_many(ui, rect, &parts);
            return false;
        }
        if self.pic.cmp.probe.is_some() && self.pic.cmp.mode == ViewMode::Divider && matches!(parts.as_slice(), [Part::Image(_), Part::Image(_)]) {
            self.divider_view(ui, rect, &parts);
            return false;
        }
        if let (Some(view), [Part::Image(w)]) = (self.side_view(), parts.as_slice()) {
            // A 4D-STEM file or a spectrum image: the view's own pane on the left, the image on
            // the right, each with its own buttons; the components in a strip under both.
            self.side_by_side(ui, rect, view, *w);
            return true;
        } else if let [fft, left, right] = parts.as_slice() {
            // The FFT beside a split (Bragg): the FFT on the left, the two halves sharing the right.
            let mid = beside_mid(rect, self.pic.beside_split);
            let f = Rect::from_min_max(rect.min, Pos2::new(mid - 1.0, rect.bottom()));
            let rest = Rect::from_min_max(Pos2::new(mid + 1.0, rect.top()), rect.max);
            let m2 = rest.center().x;
            let (a, b) = (Rect::from_min_max(rest.min, Pos2::new(m2 - 1.0, rest.bottom())), Rect::from_min_max(Pos2::new(m2 + 1.0, rest.top()), rest.max));
            let (sf, sa, sb) = (self.pic.slots.slot("main left"), self.pic.slots.slot("main right"), self.pic.slots.slot("main third"));
            self.draw_part(ui, f, *fft, true, sf, 0);
            self.draw_part(ui, a, *left, true, sa, 0);
            self.draw_part(ui, b, *right, true, sb, 1);
            self.pic.beside_divider(ui, rect, mid);
            self.pic.part_label(ui, f, Which::Before, "Before", &around!(self));
            self.pic.part_label(ui, a, Which::Before, "Before", &around!(self));
            self.pic.part_label(ui, b, Which::After, "After", &around!(self));
            if let Some(e) = ui.input(|i| i.pointer.hover_pos()).and_then(|q| self.pic.echo(q, a, b, &around!(self))) {
                self.layers.note_rect("cursor_echo", Rect::from_center_size(e, egui::vec2(1.0, 1.0)));
                crosshair(ui, e);
            } else {
                self.layers.note_rect("cursor_echo", Rect::NOTHING);
            }
        } else if let [left, right] = parts.as_slice() {
            // An FFT beside an image (Bragg): the divider can be dragged, and the right half says
            // which version it is. Two of the same kind always get equal halves.
            let beside = matches!((left, right), (Part::Fft(_), Part::Image(_)));
            let mid = if beside { beside_mid(rect, self.pic.beside_split) } else { rect.center().x };
            let (a, b) = (Rect::from_min_max(rect.min, Pos2::new(mid - 1.0, rect.bottom())), Rect::from_min_max(Pos2::new(mid + 1.0, rect.top()), rect.max));
            let (sa, sb) = (self.pic.slots.slot("main left"), self.pic.slots.slot("main right"));
            self.draw_part(ui, a, *left, true, sa, 0);
            self.draw_part(ui, b, *right, true, sb, 1);
            if beside {
                self.pic.beside_divider(ui, rect, mid);
            }
            let name = |p: &Part| match p {
                Part::Image(Which::Before) | Part::Fft(Which::Before) => Which::Before,
                Part::Image(Which::Residual) | Part::Fft(Which::Residual) => Which::Residual,
                _ => Which::After,
            };
            let lw = name(left);
            let rw = if beside { name(right) } else { Which::After };
            self.pic.part_label(ui, a, lw, &self.layers.side_name(lw), &around!(self));
            self.pic.part_label(ui, b, rw, &self.layers.side_name(rw), &around!(self));
            // The pointer's place, echoed in the other half: only between two of the same kind.
            if let Some(e) = ui.input(|i| i.pointer.hover_pos()).filter(|_| !beside).and_then(|q| if matches!(left, Part::Image(_)) { self.pic.echo(q, a, b, &around!(self)) } else { echo_point(q, a, b) }) {
                self.layers.note_rect("cursor_echo", Rect::from_center_size(e, egui::vec2(1.0, 1.0)));
                crosshair(ui, e);
            } else {
                self.layers.note_rect("cursor_echo", Rect::NOTHING);
            }
        } else {
            let s = self.pic.slots.slot("main left");
            self.draw_part(ui, rect, parts[0], true, s, 0);
            if self.layers.pick.original_selected() && !self.layers.comparing_pair() {
                self.pic.part_label(ui, rect, Which::Final, &self.original_label(), &around!(self));
            } else if let (Some(text), Part::Image(_)) = (self.layer_view_label(), parts[0]) {
                self.pic.part_label(ui, rect, Which::Before, &text, &around!(self));
                self.map_controls(ui, rect);
            } else {
            match parts[0] {
                Part::Image(w @ (Which::Before | Which::After | Which::Residual)) | Part::Fft(w @ (Which::Before | Which::After | Which::Residual)) => self.pic.part_label(ui, rect, w, &self.layers.side_name(w), &around!(self)),
                _ => {}
            }
            }
        }
        false
    }

    /// Three or four outputs side by side, each with its box's name, and the pointer's place marked
    /// in the others.
    fn side_by_side_many(&mut self, ui: &mut egui::Ui, rect: Rect, parts: &[Part]) {
        const SLOTS: [&str; 4] = ["main left", "main right", "main third", "main fourth"];
        let cells = crate::picture::tiles::cells(rect, parts.len());
        for (i, (part, cell)) in parts.iter().zip(&cells).enumerate() {
            let slot = self.pic.slots.slot(SLOTS[i]);
            self.draw_part(ui, *cell, *part, true, slot, i);
        }
        let which = |p: &Part| match p {
            Part::Image(w) | Part::Fft(w) => *w,
        };
        for (part, cell) in parts.iter().zip(&cells) {
            let w = which(part);
            self.pic.part_label(ui, *cell, w, &self.layers.side_name(w), &around!(self));
        }
        // The pointer's place, echoed in each of the others: of images only.
        let echoes = match ui.input(|i| i.pointer.hover_pos()) {
            Some(q) if matches!(parts[0], Part::Image(_)) => self.pic.echoes(q, parts.iter().map(which).collect::<Vec<_>>().as_slice(), &cells, &around!(self)),
            _ => Vec::new(),
        };
        self.layers.note_rect("cursor_echo", echoes.first().map_or(Rect::NOTHING, |e| Rect::from_center_size(*e, egui::vec2(1.0, 1.0))));
        for e in echoes {
            crosshair(ui, e);
        }
    }

    /// Both versions in one picture: the first left of a line that is dragged, the second right
    /// of it, each drawn over the whole of the area and cut at the line, with the pan and zoom
    /// the split has.
    fn divider_view(&mut self, ui: &mut egui::Ui, rect: Rect, parts: &[Part]) {
        let x = rect.left() + rect.width() * self.pic.divide.clamp(0.0, 1.0);
        let (left, right) = (Rect::from_min_max(rect.min, Pos2::new(x, rect.bottom())), Rect::from_min_max(Pos2::new(x, rect.top()), rect.max));
        let (sa, sb) = (self.pic.slots.slot("main left"), self.pic.slots.slot("main right"));
        for (side, (part, clip, slot)) in [(parts[0], left, sa), (parts[1], right, sb)].into_iter().enumerate() {
            let mut half = ui.new_child(egui::UiBuilder::new().max_rect(rect).id_salt(("divider half", side)));
            half.set_clip_rect(clip.intersect(ui.clip_rect()));
            self.draw_part(&mut half, rect, part, true, slot, side);
        }
        self.pic.part_label(ui, left, Which::Before, &self.layers.side_name(Which::Before), &around!(self));
        self.pic.part_label(ui, right, Which::After, &self.layers.side_name(Which::After), &around!(self));
        let grip = Rect::from_x_y_ranges(x - 5.0..=x + 5.0, rect.y_range());
        let r = ui.interact(grip, ui.scope_id().with("divider line"), Sense::click_and_drag());
        if let (true, Some(q)) = (r.dragged(), r.interact_pointer_pos()) {
            self.pic.divide = ((q.x - rect.left()) / rect.width().max(1.0)).clamp(0.02, 0.98);
        }
        if r.double_clicked() {
            self.pic.divide = 0.5;
        }
        if r.hovered() || r.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        self.layers.note_rect("divider_line", grip);
        let painter = ui.painter_at(rect);
        painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], egui::Stroke::new(3.0, Color32::from_black_alpha(190)));
        painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], egui::Stroke::new(1.3, if r.hovered() || r.dragged() { Color32::WHITE } else { Color32::from_gray(210) }));
    }

    /// The image shown is the selected file's: there is something on screen to act on.
    pub(crate) fn shown_is_selected(&self) -> bool {
        self.sel_entry().is_some_and(|e| self.shown.as_ref().is_some_and(|s| s.key == e.key))
    }

    /// One picture: an image or an FFT, in `rect`. `side` is the half of a split.
    pub(crate) fn draw_part(&mut self, ui: &mut egui::Ui, rect: Rect, part: Part, in_main: bool, slot: usize, side: usize) {
        self.pic.drawn.push((part, rect, in_main));
        // An FFT newly on screen (its section opened, say): ask for it on the next frame.
        if let Part::Fft(w) = part {
            if self.fft.asked.as_ref().is_some_and(|a| !a.contains(&w)) {
                ui.ctx().request_repaint();
            }
        }
        match part {
            Part::Image(w) => self.image_in(ui, rect, in_main, w, slot, side, None),
            Part::Fft(w) if self.fft.polar.on => self.polar_in(ui, rect, slot, w, in_main, side),
            Part::Fft(w) => self.fft_in(ui, rect, slot, w, in_main, side),
        }
    }

    /// The image in `rect`, with its own pan and zoom: the main area's, or the small pane's.
    /// `beside`: the image is the one in the 4D or spectrum view, beside the view's own pane.
    pub(crate) fn image_in(&mut self, ui: &mut egui::Ui, rect: Rect, in_main: bool, which: Which, slot: usize, side: usize, beside: Option<SideView>) {
        let sel = self.sel_entry().cloned();
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        if resp.is_pointer_button_down_on() {
            self.pic.disp.active = Active::Image;
        }
        let ppp = ui.ctx().pixels_per_point();
        let Some(s) = self.image_placeholder(ui, rect, sel) else { return };
        let mut v = self.pic.version_view(&s, rect, in_main, which, side);
        self.image_input(ui, &resp, rect, in_main, which, beside, &mut v);
        let origin = v.view.origin(rect);
        let zoom = v.view.zoom;
        if which == Which::Final || in_main {
            self.layers_view_changed(&s, rect, origin, zoom);
        }
        let frame_now = self.pic.frame.min(s.nframes.saturating_sub(1));
        let pick = self.pic.pick_pixels(which, &s, frame_now, &v.at, &around!(self));
        let stats = self.layers.stats_for(which, &pick.image, &self.pic.cmp);
        let painted = self.pic.paint_version(ui, rect, slot, which, &s, &pick, origin, zoom, ppp, &stats, &mut self.layers, self.pal, self.args.software);
        // The frame really on screen. A comparison shows the frame all its versions are of.
        let want = pick.frame.min(pick.image.nframes.saturating_sub(1));
        let held = self.pic.gpu.frames_held(&pick.image);
        let drawn = if painted.past { want } else { self.pic.gpu.drawn_frame(view::gpu_id(&pick.image), want).min(held - 1) };
        self.pic.hover_value(&resp, which, &s, &pick, &v.at, origin, zoom, drawn, &around!(self));
        if which == Which::Before && in_main {
            self.layer_view_draw(ui, rect, origin, zoom);
            self.pic.kept_draw(ui, rect, &v.at, origin, zoom, &around!(self));
        }
        let shown = (!pick.hide_base).then_some(Shown { side, plane: pick.plane, pixels: &pick.pixels });
        if v.tools_here {
            self.image_tools_draw(ui, &ImagePane { rect, view: &v.view, w: v.at.w, h: v.at.h, nm_per_px: pick.pixels.nm_per_px, main: in_main }, shown);
        }
        // Says so when the frame asked for is not on screen yet.
        if self.pic.badge_on(which, in_main, &around!(self)) {
            self.pic.frame_badge(ui, rect, want, held, drawn, &around!(self));
        }
        let light = |area: Rect| light_under(&pick.pixels, origin, zoom, area, painted.looks_like);
        // An image without a pixel size says so in the scale bar's place; a click sets one.
        if let Some(r) = scale_bar(ui, rect, &v.at.unit, v.at.scale, zoom, &light) {
            if ui.interact(r, ui.scope_id().with(("unknown scale", slot)), Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                self.measure.set_scale = true;
            }
        }
        self.pic.pane_outline(ui, rect, Active::Image, &self.pal);
        let menu = self.pic.image_menu(&resp, self.measure.took_right);
        self.menu_events(menu);
    }

    /// What stands in for the image when there is none to draw: nothing selected, or the selected
    /// file not read yet. Returns the image when there is one.
    fn image_placeholder(&mut self, ui: &mut egui::Ui, rect: Rect, sel: Option<Arc<Entry>>) -> Option<Arc<Loaded>> {
        let Some(e) = sel else {
            self.empty_view(ui, rect);
            self.pic.pane_outline(ui, rect, Active::Image, &self.pal);
            return None;
        };
        let shown = self.shown.clone().filter(|s| s.key == e.key && s.channel == self.channel);
        let Some(s) = shown else {
            // Not read yet: show the thumbnail at once, sharpen when the image arrives.
            if let Some(tex) = self.browser.tiles.get(&e.key).and_then(|t| t.tex.as_ref()) {
                let [tw, th] = tex.size();
                let sc = (rect.width() / tw as f32).min(rect.height() / th as f32);
                let r2 = Rect::from_center_size(rect.center(), egui::vec2(tw as f32 * sc, th as f32 * sc));
                ui.painter().image(tex.id(), r2, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
            let msg = self.not_shown_note(e.key, e.online);
            let g = ui.painter().layout_no_wrap(msg, egui::FontId::proportional(12.0), Color32::WHITE);
            let br = Rect::from_min_size(rect.right_bottom() - g.size() - egui::vec2(24.0, 20.0), g.size() + egui::vec2(12.0, 6.0));
            ui.painter().rect_filled(br, 10.0, Color32::from_black_alpha(150));
            ui.painter().galley(br.min + egui::vec2(6.0, 3.0), g, Color32::WHITE);
            self.pic.pane_outline(ui, rect, Active::Image, &self.pal);
            return None;
        };
        Some(s)
    }

    /// The pointer on the image: the tools take it first, then what the selected layer draws on
    /// its input, then the 4D or spectrum view's picks. Panning and zooming get what they leave,
    /// and the pane's pan and zoom are kept.
    #[allow(clippy::too_many_arguments)]
    fn image_input(&mut self, ui: &mut egui::Ui, resp: &egui::Response, rect: Rect, in_main: bool, which: Which, beside: Option<SideView>, v: &mut VersionView) {
        let (w, h) = (v.at.w as f32, v.at.h as f32);
        let pane = ImagePane { rect, view: &v.view, w: v.at.w, h: v.at.h, nm_per_px: v.at.nm_per_px(), main: in_main };
        let held = v.tools_here && self.image_tools_input(ui, resp, &pane);
        // On the selected layer's input: what it draws there (Crop's rectangle).
        let held = held || (which == Which::Before && self.filter_input(ui, resp, &pane));
        // The 4D view's scan image: a left click or drag picks patterns instead of panning. The
        // spectrum view's image: the pointer gives its spectrum, a left drag sums.
        let beside = beside.filter(|_| in_main);
        let held = held
            || beside.is_some_and(|b| match b {
                SideView::FourD => self.fourd_scan_input(ui, resp, rect, &v.view, v.at.w),
                SideView::Spectrum => self.spectrum_scan_input(ui, resp, rect, &v.view),
            });
        let scan = beside.is_some();
        if !v.follower {
            v.view.input(ui, resp, rect, !held && !scan);
            v.view.apply_fit(rect, w, h);
            if in_main {
                self.pic.im = v.view;
            } else {
                self.pic.im_small = v.view;
            }
        }
    }

    /// One line at the bottom: what the file is and what is under the pointer. Video controls sit
    /// at its right, so that they never take space from the image.
    pub(crate) fn status_bar(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            self.transport(ui);
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                let small = |s: String, c: Color32| RichText::new(s).size(11.5).color(c);
                let sel = self.sel_entry().cloned();
                if let Some(e) = &sel {
                    let room = (ui.available_width() * 0.34).clamp(90.0, 340.0);
                    ui.allocate_ui(egui::vec2(room, 20.0), |ui| {
                        ui.add(egui::Label::new(small(e.name.clone(), p.text)).truncate()).on_hover_text(e.name.clone());
                    });
                }
                // The result's size and pixel size, which a crop, bin or rotate changes.
                let at = self.shown.as_ref().map(|s| self.pic.frame_info(Which::Final, s));
                if let (Some(_), Some(at)) = (self.shown.as_ref().filter(|s| sel.as_ref().is_some_and(|e| e.key == s.key)), &at) {
                    ui.label(small(format!("{} × {} px", at.w, at.h), p.text2));
                    let pixel = at.scale.map_or("not calibrated".to_string(), |sc| format!("{} per pixel", fmt_len(sc, &at.unit)));
                    ui.label(small(pixel, p.text2));
                }
                if let (Some(at), Some((x, y, v))) = (&at, self.pic.hover) {
                    let mut t = format!("x {x}  y {y}");
                    if let Some(sc) = at.scale {
                        t += &format!("   {} , {}", fmt_len(x as f64 * sc, &at.unit), fmt_len(y as f64 * sc, &at.unit));
                    }
                    t += &match self.pic.hover_rgb {
                        Some([r, g, b]) => format!("   value {r} {g} {b}"),
                        None => format!("   value {}", crate::tools::measure_ui::number(v as f64)),
                    };
                    ui.label(small(t, p.text));
                }
                if let Some(h) = self.fft.hover {
                    ui.label(small(reciprocal_text(h.g, h.calibrated), p.text));
                }
                if let Some((note, since)) = self.undone.as_ref().map(|(n, at)| (n.clone(), at.elapsed())) {
                    if since < crate::history::NOTE_FOR {
                        ui.label(small(note, p.text));
                        ui.ctx().request_repaint_after(crate::history::NOTE_FOR - since);
                    } else {
                        self.undone = None;
                    }
                }
                self.queue_note(ui);
                if self.pic.gpu.refused.load(std::sync::atomic::Ordering::Relaxed) {
                    ui.label(small("The graphics card couldn't show all of the image".into(), p.warn));
                }
            });
        });
    }

    /// What holds the heavy jobs' turn, when it is not on the file on screen, with a small Stop.
    fn queue_note(&mut self, ui: &mut egui::Ui) {
        let Some(held) = self.layers.queue.state().0 else { return };
        let on_screen = self.sel_entry().map(|e| e.key);
        if held.file.is_some() && held.file == on_screen {
            return;
        }
        let name = held.file.and_then(|k| self.browser.files.iter().find(|e| e.key == k)).map(|e| e.name.clone());
        let text = match name {
            Some(n) => format!("Running: {}, {n}", held.label),
            None => format!("Running: {}", held.label),
        };
        ui.label(RichText::new(text).size(11.5).color(self.pal.text2));
        if held.file.is_some() && self.layers.engine.holding() && ui.small_button("Stop").clicked() {
            self.layers.engine.stop_holding();
        }
    }

    /// Play, frame and speed controls for a series. Laid out right to left.
    fn transport(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let sel = self.sel_entry().cloned();
        let Some(s) = self.shown.clone().filter(|s| sel.as_ref().is_some_and(|e| e.key == s.key)) else { return };
        ui.spacing_mut().item_spacing.x = 6.0;
        if s.meta.frames > 1 {
            let fps_name = |v: f32| if v == 0.0 { "every refresh".to_string() } else { format!("{v:.0} fps") };
            egui::ComboBox::from_id_salt("fps").selected_text(fps_name(self.pic.fps)).show_ui(ui, |ui| {
                for v in [5.0, 10.0, 30.0, 60.0, 0.0] {
                    ui.selectable_value(&mut self.pic.fps, v, fps_name(v));
                }
            });
            let nf = s.nframes.max(1);
            let mut f = self.pic.frame.min(nf - 1);
            let read = match self.loader.reading() {
                // The rest of the series on its way.
                Some((k, c, done, of)) if k == s.key && c == s.channel => format!("  (reading {done} of {of})"),
                _ if s.nframes < s.meta.frames => format!("  ({} read)", s.nframes),
                _ => String::new(),
            };
            ui.label(RichText::new(format!("{} / {}{read}{}", f + 1, s.meta.frames, self.layers.video_label())).size(11.5).color(p.text2));
            ui.spacing_mut().slider_width = 170.0;
            let frames = ui.add(egui::Slider::new(&mut f, 0..=nf - 1).show_value(false));
            if frames.changed() {
                self.pic.frame = f;
                self.pic.playing = false;
                self.layers_step(&ui.ctx().clone());
            }
            self.layers.draw_frame_bar(ui, &frames, nf, &p);
            if ui.small_button(if self.pic.playing { "Pause" } else { "Play" }).clicked() {
                self.pic.playing = !self.pic.playing;
            }
        }
    }

    /// Draw the FFT of this version in `rect`, with its pan, zoom and right-click menu.
    pub(crate) fn fft_in(&mut self, ui: &mut egui::Ui, rect: Rect, slot: usize, which: Which, in_main: bool, side: usize) {
        let p = self.pal;
        // In the main area its radial and angle profiles take a strip under it.
        let (rect, under) = picture_and_strip(rect, in_main);
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        if resp.is_pointer_button_down_on() {
            self.pic.disp.active = Active::Fft;
        }
        // A comparison's FFT with nothing to work from yet shows no old picture in its place.
        let waiting = which != Which::Final && !self.fft.has_target(which);
        let Some(m) = self.fft.shown_of(which).filter(|_| !waiting) else {
            let none = which == Which::Residual && self.pic.cmp.no_residual;
            let text = if none { "No residual: Before and After differ in size" } else if waiting { "Working…" } else { "" };
            ui.painter_at(rect).text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(12.0), p.text3);
            self.pic.pane_outline(ui, rect, Active::Fft, &self.pal);
            self.fft_menu(&resp, None, which);
            return;
        };
        let mut v = self.fft.view_for(&m);
        if in_main {
            if let Some(z) = self.fft.zoom_to.take() {
                v = z.view(&m, v, rect, ui.ctx().pixels_per_point());
                if z == FftZoom::Open {
                    self.fft.polar.reset_view();
                }
            }
        }
        // Measuring on the FFT in the main area takes the pointer first.
        // Bragg's apertures and Strain's spots go on the FFT of its input; measuring on the FFT in
        // the main area.
        let held = (which == Which::Before && self.fft.is_current(which) && self.filter_fft_input(ui, &resp, rect, &m, &v))
            || (in_main && self.fft.is_current(which) && self.measure_input_fft(ui, &resp, rect, &v, unit_of(&m)));
        if !held && resp.dragged_by(egui::PointerButton::Primary) {
            let k = v.per_point(rect);
            v.centre[0] -= resp.drag_delta().x as f64 * k;
            v.centre[1] -= resp.drag_delta().y as f64 * k;
        }
        // A click reads the frequency with this FFT's pixel size, so it must be of this image.
        if !held && resp.clicked() && self.fft.is_current(which) {
            if let (Some(q), Some(find_in)) = (resp.interact_pointer_pos(), self.fft.spots_in(&m)) {
                self.fft_tools_click(&find_in, &v, rect, q);
            }
        }
        if let Some(q) = resp.hover_pos() {
            // Wheel or pinch zooms about the pointer, two fingers on a trackpad pan.
            let (by, moved) = pane::gesture(ui);
            if by != 1.0 {
                let under = v.to_g(rect, q);
                let top = 2.0 * m.nyquist() * unit_of(&m);
                v.span = (v.span / by as f64).clamp(top / 4000.0, top);
                let k = v.per_point(rect);
                v.centre = [under[0] - (q.x - rect.center().x) as f64 * k, under[1] - (q.y - rect.center().y) as f64 * k];
            }
            if moved != Vec2::ZERO {
                let k = v.per_point(rect);
                v.centre[0] -= moved.x as f64 * k;
                v.centre[1] -= moved.y as f64 * k;
            }
            self.fft.hover = Some(FftHover { g: v.to_g(rect, q), calibrated: m.nm_per_px.is_some() });
        }
        self.fft.set_view(&m, v);
        // Before and After share one set of limits, unless the filter's output is another quantity.
        let shared = which.follows_before() && self.pic.cmp.shared;
        let levels = if shared { self.fft.current_before().map_or(m.levels, |b| b.levels) } else { m.levels };
        self.pic.draw_fft(ui, rect, slot, &m, &v, levels, self.args.software);
        self.fft_tools_draw(ui, rect, &m, &v);
        if under.is_some() {
            self.fft.draw_bands_on_fft(ui, rect, &v);
        }
        if in_main {
            self.measure_draw_fft(ui, rect, &v, unit_of(&m));
        } else {
            if self.fft.small_zoom_buttons(ui, rect, &m, v, &self.pal, self.region.on, &self.layers) {
                self.region.on = !self.region.on;
            }
        }
        self.fft.caption(ui, rect, &m, which);
        self.pic.pane_outline(ui, rect, Active::Fft, &self.pal);
        if let Some(s) = under {
            let out = self.fft.profiles_under_fft(ui, &p, s, &m, slot, side);
            if out.pressed {
                self.pic.disp.active = Active::Fft;
            }
            if let Some(text) = out.csv {
                self.save_csv("fft_profiles", text);
            }
        }
        if !self.layers.bragg_took_right() {
            self.marks_right_fft(&resp, &v, rect, unit_of(&m));
        }
        if !self.measure.took_right && !self.layers.bragg_took_right() {
            self.fft_menu(&resp, Some(&m), which);
        }
    }

    /// The log-polar FFT in `rect`, with profiles if it is in the main area.
    pub(crate) fn polar_in(&mut self, ui: &mut egui::Ui, rect: Rect, slot: usize, which: Which, in_main: bool, side: usize) {
        let p = self.pal;
        let latest = self.fft.shown_of(which).filter(|_| which == Which::Final || self.fft.has_target(which));
        let impossible = latest.as_ref().is_some_and(|x| x.polar_impossible());
        // The picture and the FFT it was made from, which may be a step behind the latest.
        let m = self.fft.polar.from[which.index()].clone().filter(|_| latest.is_some() && !impossible);
        let polar = self.fft.polar.shown[which.index()].clone();
        let (Some(m), Some(polar)) = (m, polar) else {
            let resp = ui.allocate_rect(rect, Sense::click());
            if resp.is_pointer_button_down_on() {
                self.pic.disp.active = Active::Fft;
            }
            let text = if impossible { "Image too narrow" } else { "Working…" };
            ui.painter_at(rect).text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(12.0), p.text3);
            self.pic.pane_outline(ui, rect, Active::Fft, &p);
            let shown = self.fft.shown_of(which);
            self.fft_menu(&resp, shown.as_ref(), which);
            return;
        };
        let up_to_date = latest.as_ref().is_some_and(|x| Arc::ptr_eq(x, &m));
        let unit = unit_of(&m);
        let PolarInput { v, pic, radial, angle, resp, pressed } = self.fft.polar_input(ui, rect, slot, in_main, &m, &polar);
        if pressed {
            self.pic.disp.active = Active::Fft;
        }
        // A click reads the frequency with this FFT's pixel size, so it must be of this image.
        if resp.clicked() && up_to_date && self.fft.is_current(which) {
            if let (Some(q), Some(find_in)) = (resp.interact_pointer_pos(), self.fft.spots_in(&m)) {
                self.polar_tools_click(&find_in, &v, pic, q);
            }
        }
        self.fft.draw_polar(ui, pic, slot, which, &m, &polar, &v, &self.pic, self.args.software);
        self.fft.draw_bands(ui, pic, &v);
        self.polar_tools_draw(ui, pic, &m, &v);
        FftPane::polar_caption(ui, pic, &m, !up_to_date || self.fft.says_out_of_date(which));
        if let (Some(r), Some(a)) = (radial, angle) {
            self.fft.draw_profiles(ui, &p, pic, r, a, &polar, unit, m.nm_per_px.is_some(), &v, side);
        }
        self.pic.pane_outline(ui, rect, Active::Fft, &p);
        self.marks_right_polar(&resp, &v, pic, unit);
        if !self.measure.took_right {
            self.fft_menu(&resp, Some(&m), which);
        }
    }

    /// A click on the picture: remove the mark there, or look for a spot.
    pub(crate) fn polar_click(&mut self, m: &Arc<FftImage>, v: &PolarView, pic: Rect, q: Pos2) {
        let Some(image) = self.marks_image() else { return };
        let unit = unit_of(m);
        if self.remove_mark_where(image, |f| {
            let at = Pos2::new(v.x_of(pic, angle_deg(f)), v.y_of(pic, (f[0].hypot(f[1]) * unit).ln()));
            at.distance(q) <= 9.0
        }) {
            return;
        }
        let (angle, log_g) = (v.angle_at(pic, q.x), v.log_at(pic, q.y));
        let g = g_at(angle, log_g.exp());
        let click = [g[0] / unit, g[1] / unit];
        // Ten screen points, along the arc and along the radius, in FFT pixels.
        let size = log_g.exp() / unit / m.df;
        let along_arc = 10.0 / pic.width() as f64 * (v.a[1] - v.a[0]).to_radians() * size;
        let along_r = 10.0 / pic.height() as f64 * (v.y[1] - v.y[0]) * size;
        self.ask_spot(image, m, click, along_arc.max(along_r).max(2.0));
    }

    /// The main area in a side view: its own pane on the left, the image (`w`) on the right.
    pub(crate) fn side_by_side(&mut self, ui: &mut egui::Ui, rect: Rect, view: SideView, w: Which) {
        let comps = match view {
            SideView::FourD => self.fourd_comps_shown(),
            SideView::Spectrum => self.spectrum_comps_shown(),
        };
        let strip = if comps { STRIP_H } else { 0.0 };
        let panes = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.bottom() - strip));
        let mid = crate::picture::main_view::beside_mid(panes, self.pic.beside_split);
        let a = Rect::from_min_max(panes.min, Pos2::new(mid - 1.0, panes.bottom()));
        let b = Rect::from_min_max(Pos2::new(mid + 1.0, panes.top()), panes.max);
        match view {
            SideView::FourD => {
                // Measuring goes to the pane last pressed.
                if let Some(q) = ui.input(|i| if i.pointer.any_pressed() { i.pointer.press_origin() } else { None }) {
                    if a.contains(q) {
                        self.fourd.on_pattern = true;
                    } else if b.contains(q) {
                        self.fourd.on_pattern = false;
                    }
                }
                self.fourd_pattern(ui, a);
                self.arrow_area(a, crate::routing::ArrowsOn::Pattern);
                self.arrow_area(b, crate::routing::ArrowsOn::Scan);
            }
            SideView::Spectrum => {
                self.spectrum_plot(ui, a);
                // Said again by the image's input while the pointer is on it.
                self.spec.hover = None;
            }
        }
        self.layers.note_rect("4d_pattern", a);
        self.layers.note_rect("4d_image", b);
        let slot = self.pic.slots.slot("main right");
        self.pic.drawn.push((Part::Image(w), b, true));
        self.image_in(ui, b, true, w, slot, 0, Some(view));
        let pz = self.pic.im;
        let name = match view {
            SideView::FourD => {
                self.fourd_scan_draw(ui, b, &pz);
                self.fourd_image_name()
            }
            SideView::Spectrum => {
                self.spectrum_scan_draw(ui, b, &pz);
                self.spectrum_image_name()
            }
        };
        if let Some(name) = name {
            self.pic.part_label(ui, b, Which::Final, &name, &around!(self));
        }
        self.side_corner(ui, a, view, true);
        self.side_corner(ui, b, view, false);
        self.pic.beside_divider(ui, panes, mid);
        let p = self.pal;
        let work = self.layers.engine.work();
        jobs_box(ui, panes, &p, &work, None, false);
        if strip > 0.0 {
            let r = Rect::from_min_max(Pos2::new(rect.left(), panes.bottom()), rect.max);
            ui.painter().rect_filled(r, 0.0, p.bg2);
            match view {
                SideView::FourD => self.fourd_strip(ui, r),
                SideView::Spectrum => self.spectrum_strip(ui, r),
            }
        }
        self.layers.note_rect("cursor_echo", Rect::NOTHING);
    }

    /// A pane's buttons at its top right: the view's own on its pane (`left`); on the image, 1:1
    /// and Fit, then the view's.
    fn side_corner(&mut self, ui: &mut egui::Ui, rect: Rect, view: SideView, left: bool) {
        let right = rect.right() - 6.0 * f32::from(!left);
        let area = Rect::from_min_size(Pos2::new(right - 262.0, rect.top() + 6.0), egui::vec2(256.0, 22.0));
        let ppp = ui.ctx().pixels_per_point();
        ui.scope_builder(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
            if !left {
                if ui.small_button("1:1").clicked() {
                    self.pic.im.actual_pixels(ppp);
                }
                if ui.small_button("Fit").clicked() {
                    self.pic.im.fit = true;
                }
            }
            match view {
                SideView::FourD => self.fourd_corner(ui, left),
                SideView::Spectrum => self.spectrum_corner(ui, left),
            }
        });
    }
}
