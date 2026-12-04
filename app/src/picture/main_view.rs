//! The main area of the window, and the status line under it.

use fsb_engine::loader::Loaded;
use fsb_engine::{fmt_len, nice_scalebar};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense};

use std::sync::Arc;

use crate::picture::compare::{self, Part, ViewMode, Which};
use fsb_engine::filters::fft_view::Pixels;
use fsb_engine::filters::{ImageInfo, ViewKind};
use fsb_engine::listing::Entry;
use crate::picture::display::Active;
use crate::tools::overlays::{ImagePane, Shown};
use crate::picture::side_view::SideView;
use crate::picture::view;
use crate::{App, picture::pane};

impl App {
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

    /// What the main area and the small pane show now.
    pub(crate) fn parts(&self) -> (Vec<Part>, Part) {
        if let Some(p) = self.pic.cmp.probe.as_ref().filter(|p| !p.more.is_empty()) {
            return crate::picture::tiles::layout(self.pic.cmp.mode, p.count(), self.pic.swapped, self.pic.cmp.blink_which());
        }
        compare::layout_beside(self.pic.cmp.probe.is_some(), self.pic.cmp.mode, self.pic.swapped, self.layers.fft_beside(), self.pic.cmp.blink_after())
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
            self.beside_divider(ui, rect, mid);
            self.part_label(ui, f, Which::Before, "Before");
            self.part_label(ui, a, Which::Before, "Before");
            self.part_label(ui, b, Which::After, "After");
            if let Some(e) = ui.input(|i| i.pointer.hover_pos()).and_then(|q| self.echo(q, a, b)) {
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
                self.beside_divider(ui, rect, mid);
            }
            let name = |p: &Part| match p {
                Part::Image(Which::Before) | Part::Fft(Which::Before) => Which::Before,
                Part::Image(Which::Residual) | Part::Fft(Which::Residual) => Which::Residual,
                _ => Which::After,
            };
            let lw = name(left);
            let rw = if beside { name(right) } else { Which::After };
            self.part_label(ui, a, lw, &self.layers.side_name(lw));
            self.part_label(ui, b, rw, &self.layers.side_name(rw));
            // The pointer's place, echoed in the other half: only between two of the same kind.
            if let Some(e) = ui.input(|i| i.pointer.hover_pos()).filter(|_| !beside).and_then(|q| if matches!(left, Part::Image(_)) { self.echo(q, a, b) } else { echo_point(q, a, b) }) {
                self.layers.note_rect("cursor_echo", Rect::from_center_size(e, egui::vec2(1.0, 1.0)));
                crosshair(ui, e);
            } else {
                self.layers.note_rect("cursor_echo", Rect::NOTHING);
            }
        } else {
            let s = self.pic.slots.slot("main left");
            self.draw_part(ui, rect, parts[0], true, s, 0);
            if self.layers.original_selected() && !self.layers.comparing_pair() {
                self.part_label(ui, rect, Which::Final, &self.original_label());
            } else if let (Some(text), Part::Image(_)) = (self.layer_view_label(), parts[0]) {
                self.part_label(ui, rect, Which::Before, &text);
                self.map_controls(ui, rect);
            } else {
            match parts[0] {
                Part::Image(w @ (Which::Before | Which::After | Which::Residual)) | Part::Fft(w @ (Which::Before | Which::After | Which::Residual)) => self.part_label(ui, rect, w, &self.layers.side_name(w)),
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
            self.part_label(ui, *cell, w, &self.layers.side_name(w));
        }
        // The pointer's place, echoed in each of the others: of images only.
        let echoes = match ui.input(|i| i.pointer.hover_pos()) {
            Some(q) if matches!(parts[0], Part::Image(_)) => self.echoes(q, parts.iter().map(which).collect::<Vec<_>>().as_slice(), &cells),
            _ => Vec::new(),
        };
        self.layers.note_rect("cursor_echo", echoes.first().map_or(Rect::NOTHING, |e| Rect::from_center_size(*e, egui::vec2(1.0, 1.0))));
        for e in echoes {
            crosshair(ui, e);
        }
    }

    /// Where a pointer at `q` over one of the pictures `versions`, in `cells`, falls in each of the
    /// others: the same place of the image, through a crop, bin or rotate between.
    fn echoes(&self, q: Pos2, versions: &[Which], cells: &[Rect]) -> Vec<Pos2> {
        let Some(s) = self.shown.as_ref() else { return Vec::new() };
        let Some(here) = cells.iter().position(|c| c.contains(q)) else { return Vec::new() };
        // Each picture's pan and zoom: Before's, and the others' following it.
        let view = |i: usize| {
            let w = versions[i];
            let mut v = if w == Which::Before { None } else { self.pic.follow_view(self.pic.im, s, w) }.unwrap_or(self.pic.im);
            let at = self.pic.frame_info(w, s);
            v.apply_fit(cells[i], at.w as f32, at.h as f32);
            v
        };
        let p = view(here).to_image(cells[here], q);
        let mut out = Vec::new();
        for i in (0..cells.len()).filter(|i| *i != here) {
            let Some(m) = self.pic.map_between(versions[here], versions[i], [p.x as f64, p.y as f64], s) else { continue };
            let e = view(i).to_screen(cells[i], egui::vec2(m[0] as f32, m[1] as f32));
            if cells[i].contains(e) {
                out.push(e);
            }
        }
        out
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
        self.part_label(ui, left, Which::Before, &self.layers.side_name(Which::Before));
        self.part_label(ui, right, Which::After, &self.layers.side_name(Which::After));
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

    /// Where a pointer at `q` over one half of a split of images, `a` (Before) or `b` (After),
    /// falls in the other: the same place of the image, through a crop, bin or rotate between.
    fn echo(&self, q: Pos2, a: Rect, b: Rect) -> Option<Pos2> {
        let s = self.shown.as_ref()?;
        let Some(right) = self.pic.split_view(self.pic.im, s) else { return echo_point(q, a, b) };
        let (fa, fb) = (self.pic.frame_info(Which::Before, s), self.pic.frame_info(Which::After, s));
        let mut left = self.pic.im;
        left.apply_fit(a, fa.w as f32, fa.h as f32);
        let mut right = right;
        right.apply_fit(b, fb.w as f32, fb.h as f32);
        let (from, to, there, here, back) = if a.contains(q) { (left, right, b, a, false) } else if b.contains(q) { (right, left, a, b, true) } else { return None };
        let p = from.to_image(here, q);
        let m = self.pic.map_split([p.x as f64, p.y as f64], s, back)?;
        let e = to.to_screen(there, egui::vec2(m[0] as f32, m[1] as f32));
        there.contains(e).then_some(e)
    }

    /// The outline of what the selected layer keeps (a crop, rotate), drawn on its input.
    fn kept_draw(&self, ui: &egui::Ui, rect: Rect, at: &fsb_engine::filters::ImageInfo, origin: Pos2, zoom: f32) {
        let Some(corners) = self.layers.kept_outline(at) else { return };
        let pts: Vec<Pos2> = corners.iter().map(|c| origin + egui::vec2(c[0] as f32, c[1] as f32) * zoom).collect();
        let painter = ui.painter_at(rect);
        for (w, c) in [(3.0, Color32::from_black_alpha(190)), (1.3, Color32::WHITE)] {
            painter.add(egui::Shape::closed_line(pts.clone(), egui::Stroke::new(w, c)));
        }
    }

    /// The image shown is the selected file's: there is something on screen to act on.
    pub(crate) fn shown_is_selected(&self) -> bool {
        self.sel_entry().is_some_and(|e| self.shown.as_ref().is_some_and(|s| s.key == e.key))
    }

    /// The line between the FFT and the image (Bragg), at `mid`: drag it to share the width
    /// differently, double-click it for equal halves.
    pub(crate) fn beside_divider(&mut self, ui: &egui::Ui, rect: Rect, mid: f32) {
        let grip = Rect::from_x_y_ranges(mid - 4.0..=mid + 4.0, rect.y_range());
        let r = ui.interact(grip, ui.scope_id().with("beside divider"), Sense::click_and_drag());
        if let (true, Some(q)) = (r.dragged(), r.interact_pointer_pos()) {
            self.pic.beside_split = beside_share(rect, q.x);
        }
        if r.hovered() || r.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        if r.double_clicked() {
            self.pic.beside_split = 0.5;
        }
        let c = if r.hovered() || r.dragged() { Color32::from_gray(200) } else { Color32::from_gray(90) };
        ui.painter().line_segment([Pos2::new(mid, rect.top()), Pos2::new(mid, rect.bottom())], egui::Stroke::new(2.0, c));
    }

    /// A small label saying which version a picture is, and if it isn't the finished result, what
    /// it is instead. It sits below the caption row.
    pub(crate) fn part_label(&self, ui: &egui::Ui, rect: Rect, which: Which, name: &str) {
        let text = match self.layers.compare_note(which, &self.pic.cmp) {
            Some(note) => format!("{name}  ·  {note}"),
            None => name.to_string(),
        };
        let painter = ui.painter_at(rect);
        let g = painter.layout_no_wrap(text, egui::FontId::proportional(12.0), Color32::WHITE);
        let r = Rect::from_min_size(rect.left_top() + egui::vec2(6.0, 30.0), g.size() + egui::vec2(10.0, 5.0));
        painter.rect_filled(r, 3.0, Color32::from_black_alpha(170));
        painter.galley(r.min + egui::vec2(5.0, 2.0), g, Color32::WHITE);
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
        let mut v = self.version_view(&s, rect, in_main, which, side);
        self.image_input(ui, &resp, rect, in_main, which, beside, &mut v);
        let origin = v.view.origin(rect);
        let zoom = v.view.zoom;
        if which == Which::Final || in_main {
            self.layers_view_changed(&s, rect, origin, zoom);
        }
        let frame_now = self.pic.frame.min(s.nframes.saturating_sub(1));
        let pick = self.pick_pixels(which, &s, frame_now, &v.at);
        let painted = self.paint_version(ui, rect, slot, which, &s, &pick, origin, zoom, ppp);
        // The frame really on screen. A comparison shows the frame all its versions are of.
        let want = pick.frame.min(pick.image.nframes.saturating_sub(1));
        let held = self.pic.gpu.frames_held(&pick.image);
        let drawn = if painted.past { want } else { self.pic.gpu.drawn_frame(view::gpu_id(&pick.image), want).min(held - 1) };
        self.hover_value(&resp, which, &s, &pick, &v.at, origin, zoom, drawn);
        if which == Which::Before && in_main {
            self.layer_view_draw(ui, rect, origin, zoom);
            self.kept_draw(ui, rect, &v.at, origin, zoom);
        }
        let shown = (!pick.hide_base).then_some(Shown { side, plane: pick.plane, pixels: &pick.pixels });
        if v.tools_here {
            self.image_tools_draw(ui, &ImagePane { rect, view: &v.view, w: v.at.w, h: v.at.h, nm_per_px: pick.pixels.nm_per_px, main: in_main }, shown);
        }
        // Says so when the frame asked for is not on screen yet.
        if self.badge_on(which, in_main) {
            self.frame_badge(ui, rect, want, held, drawn);
        }
        let light = |area: Rect| light_under(&pick.pixels, origin, zoom, area, painted.looks_like);
        // An image without a pixel size says so in the scale bar's place; a click sets one.
        if let Some(r) = scale_bar(ui, rect, &v.at.unit, v.at.scale, zoom, &light) {
            if ui.interact(r, ui.scope_id().with(("unknown scale", slot)), Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                self.measure.set_scale = true;
            }
        }
        self.pane_outline(ui, rect, Active::Image);
        self.image_menu(&resp);
    }

    /// What stands in for the image when there is none to draw: nothing selected, or the selected
    /// file not read yet. Returns the image when there is one.
    fn image_placeholder(&mut self, ui: &mut egui::Ui, rect: Rect, sel: Option<Arc<Entry>>) -> Option<Arc<Loaded>> {
        let Some(e) = sel else {
            self.empty_view(ui, rect);
            self.pane_outline(ui, rect, Active::Image);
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
            self.pane_outline(ui, rect, Active::Image);
            return None;
        };
        Some(s)
    }

    /// One version of the image in its pane: its own size, whether the tools apply to it, and
    /// its pan and zoom, fitted to `rect`.
    fn version_view(&self, s: &Arc<Loaded>, rect: Rect, in_main: bool, which: Which, side: usize) -> VersionView {
        // The pane's own pixels: this version's, which a crop, bin or rotate changes.
        let at = self.pic.frame_info(which, s);
        let (w, h) = (at.w as f32, at.h as f32);
        // Measuring and rulers are in the result's pixels: not on a version of another size.
        let tools_here = same_frame(&at, &self.pic.frame_info(Which::Final, s));
        // The second half of a split across a size change follows the first.
        let follower = match which {
            Which::Third | Which::Fourth if in_main => self.pic.follow_view(self.pic.im, s, which),
            _ if side == 1 && in_main => self.pic.split_view(self.pic.im, s),
            _ => None,
        };
        let mut view = follower.unwrap_or(if in_main { self.pic.im } else { self.pic.im_small });
        view.apply_fit(rect, w, h);
        VersionView { at, tools_here, follower: follower.is_some(), view }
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
                SideView::FourD => self.fourd_scan_input(ui, resp, rect, &v.view),
                SideView::Spectrum => self.spectrum_scan_input(ui, resp, rect, &v.view),
            });
        let scan = beside.is_some();
        // A click no tool took: Blink swaps on it.
        if resp.clicked() && !held && in_main {
            self.pic.clicked = true;
        }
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

    /// Whether the note about the frame on screen goes on this picture: the image, or with a
    /// comparison, the last image in the main area (or the small pane's, if the main area has
    /// none).
    fn badge_on(&self, which: Which, in_main: bool) -> bool {
        if which == Which::Final {
            return true;
        }
        let (parts, small) = self.parts();
        match parts.iter().rev().find_map(|p| if let Part::Image(w) = p { Some(*w) } else { None }) {
            Some(w) => in_main && w == which,
            None => !in_main && small == Part::Image(which),
        }
    }

    /// What to draw. A version whose result hasn't arrived shows no picture: the file's image
    /// is still handed over, undrawn, so that GPU copies keep moving. `at`: this version's size.
    fn pick_pixels(&self, which: Which, raw: &Arc<Loaded>, frame_now: usize, at: &ImageInfo) -> Picked {
        let nm = crate::graph::nm_of(raw);
        let is_source = self.pic.cmp.is_source(which);
        // A comparison's versions are all of one frame: the file's own image too.
        let shown = self.pic.cmp.shown_frame().map_or(frame_now, |f| f.min(raw.nframes.saturating_sub(1)));
        let paired = self.pic.cmp.pair_pixels(which, nm);
        let (image, frame, plane, pixels, hide_base) = match (self.pic.cmp.side(which), paired) {
            (Some(_), _) if is_source => {
                let (plane, pixels) = compare::raw_pixels(raw, shown, nm);
                (raw.clone(), shown, plane, pixels, false)
            }
            // The background run's version of a video's frame, drawn over that frame.
            (Some(_), Some((plane, pixels))) => (raw.clone(), shown, plane, pixels, false),
            (Some(q), None) => {
                let found = self.pic.cmp.pixels_of(which, raw, frame_now, nm);
                let hide = q.full.is_none();
                let (plane, pixels) = found.unwrap_or_else(|| compare::raw_pixels(raw, frame_now, nm));
                let (img, fr) = match &q.full {
                    Some(f) if Arc::ptr_eq(f, raw) => (f.clone(), q.frame),
                    Some(f) => (f.clone(), 0),
                    None => (raw.clone(), frame_now),
                };
                (img, fr, plane, pixels, hide)
            }
            (None, _) => {
                let (plane, pixels) = self.layers.final_pixels(raw, frame_now);
                (self.layers.base_image(raw), self.pic.frame, plane, pixels, false)
            }
        };
        // A result of another size than this version's (the stack has changed since) isn't
        // drawn: its quick preview, or "Working", shows until the new one comes.
        let hide_base = hide_base || (image.meta.w, image.meta.h) != (at.w, at.h);
        Picked { image, frame, plane, pixels, hide_base, is_source }
    }

    /// The picture: what `pick_pixels` chose, in this pane's colours, with the quick preview or
    /// a frame the graphics card doesn't hold drawn over it, or a note where there is nothing yet.
    #[allow(clippy::too_many_arguments)]
    fn paint_version(&mut self, ui: &mut egui::Ui, rect: Rect, slot: usize, which: Which, raw: &Arc<Loaded>, pick: &Picked, origin: Pos2, zoom: f32, ppp: f32) -> Painted {
        // A colour result is drawn from its own bytes: the grey picture under it is not.
        let in_colour = self.pic.cmp.side(which).is_none() && self.layers.colour_picture();
        let (s, hide_base) = (&pick.image, pick.hide_base || in_colour);
        // A frame past what the card holds is drawn on its own.
        let mut past = false;
        let d = self.layers.stats_for(which, s, &self.pic.cmp);
        let l = self.image_limits(&d, which);
        let shown_map = l.map.unwrap_or_else(|| self.pic.disp.shown(l.slot));
        let colouring = fsb_engine::Look { lo: l.lo, hi: l.hi, gamma: l.gamma, map: shown_map, mode: l.mode };
        // How values become colours here, to pick the scale bar label's colour.
        let looks_like = colouring;
        let u = pane::uniforms(&self.pic.gpu, s, pick.frame, origin, [zoom, zoom], ppp, colouring, if self.args.software { 2 } else { 6 });
        let overlay = match self.pic.cmp.side(which) {
            // The file's own image is already exact on any frame.
            Some(_) if pick.is_source => None,
            Some(q) => self.pic.cmp.pair_overlay(which, &u).or_else(|| q.overlay(&u, zoom * ppp)),
            None => self.layers.overlay(&u, zoom * ppp),
        };
        // Nothing larger than the card allows is ever asked of it.
        let overlay = overlay.filter(|o| self.pic.gpu.fits(o.w, o.h) && !in_colour);
        let overlay = match overlay {
            None if !hide_base && Arc::ptr_eq(s, raw) => {
                let o = self.frame_past_gpu(raw, pick.frame, &u);
                past = o.is_some();
                o
            }
            o => o,
        };
        let nothing = hide_base && overlay.is_none() && !in_colour;
        let primary = !self.pic.primary_drawn;
        self.pic.primary_drawn = true;
        pane::paint_part(ui, rect, slot, s, u, overlay, primary, hide_base);
        if in_colour {
            let painter = ui.painter_at(rect);
            for (part, id) in self.layers.colour.textures(ui.ctx(), self.pic.gpu.max_side as usize, zoom * ppp) {
                painter.image(id, crate::picture::colour::screen_rect(part, origin, zoom), Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
            // The key to its colours, in the corner of the picture area.
            if let Some(id) = self.layers.colour.key_texture(ui.ctx()) {
                let at = Rect::from_min_size(rect.right_bottom() - egui::vec2(92.0, 92.0), egui::vec2(80.0, 80.0));
                painter.image(id, at, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
        }
        if nothing {
            let note = self.layers.compare_note(which, &self.pic.cmp);
            let text = match note.as_deref() {
                Some(crate::graph::NO_RESIDUAL) => "No residual: Before and After differ in size",
                Some(n) if n.contains("stopped") => "Stopped",
                _ => "Working…",
            };
            ui.painter_at(rect).text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(12.0), self.pal.text3);
        }
        Painted { past, looks_like }
    }

    /// Pixel under the pointer: its place and value, for the status line. `drawn`: the frame
    /// really on screen.
    #[allow(clippy::too_many_arguments)]
    fn hover_value(&mut self, resp: &egui::Response, which: Which, raw: &Arc<Loaded>, pick: &Picked, at: &ImageInfo, origin: Pos2, zoom: f32, drawn: usize) {
        let (s, w, h) = (&pick.image, at.w as f32, at.h as f32);
        if let Some(ptr) = resp.hover_pos() {
            let q = (ptr - origin) / zoom;
            if q.x >= 0.0 && q.y >= 0.0 && q.x < w && q.y < h {
                let (x, y) = (q.x as usize, q.y as usize);
                if self.pic.cmp.side(which).is_none() && self.layers.colour_picture() {
                    self.pic.hover_rgb = self.layers.colour.rgb_at(x, y);
                    self.pic.hover = self.pic.hover_rgb.map(|_| (x, y, 0.0));
                    return;
                }
                let v = match self.pic.cmp.side(which) {
                    Some(_) if pick.is_source => raw.data.get((drawn * raw.meta.h + y) * raw.meta.w + x).copied(),
                    Some(_) => self.pic.cmp.value_at(which, x, y),
                    None => self.layers.value_at(x, y).or_else(|| if (s.meta.w, s.meta.h) == (at.w, at.h) { s.data.get(drawn * s.meta.w * s.meta.h + y * s.meta.w + x).copied() } else { None }),
                };
                if let Some(v) = v {
                    self.pic.hover = Some((x, y, v));
                }
            }
        }
    }

    /// Says so when the frame asked for is not on screen yet. `want`: the frame asked for;
    /// `held`: how many frames the graphics card holds; `drawn`: the one really on screen.
    fn frame_badge(&self, ui: &egui::Ui, rect: Rect, want: usize, held: usize, drawn: usize) {
        let arriving = (drawn != want).then(|| {
            if want >= held {
                format!("Frame {} too large for the graphics card  ·  showing {}", want + 1, drawn + 1)
            } else {
                format!("Frame {} loading  ·  showing {}", want + 1, drawn + 1)
            }
        });
        if let Some(t) = self.layers.video_badge(self.pic.frame, &self.pic.cmp).or(arriving) {
            let g = ui.painter().layout_no_wrap(t, egui::FontId::proportional(12.0), Color32::WHITE);
            let br = Rect::from_min_size(Pos2::new(rect.right() - g.size().x - 24.0, rect.top() + 10.0), g.size() + egui::vec2(12.0, 6.0));
            ui.painter().rect_filled(br, 10.0, Color32::from_black_alpha(180));
            ui.painter().galley(br.min + egui::vec2(6.0, 3.0), g, Color32::WHITE);
        }
    }

    /// The image's right-click menu.
    fn image_menu(&mut self, resp: &egui::Response) {
        // A right-click a measuring tool used doesn't open the image's menu.
        if !self.measure.took_right {
            resp.context_menu(|ui| {
                if ui.button("Swap with the FFT").clicked() {
                    self.swap_views();
                    ui.close();
                }
                if ui.button("Copy image").clicked() {
                    self.out.save.ask(crate::out::pane_export::Wanted::CopyImage);
                    ui.close();
                }
                if ui.button("Copy all panels").clicked() {
                    self.out.save.ask(crate::out::pane_export::Wanted::CopyAll);
                    ui.close();
                }
            });
        }
    }

    /// A frame past what the graphics card holds, drawn on its own over the image. `None` if the
    /// frame is on the card, or is too large for a single texture.
    fn frame_past_gpu(&mut self, raw: &Arc<Loaded>, frame: usize, u: &view::Uniforms) -> Option<view::Overlay> {
        let f = frame.min(raw.nframes.saturating_sub(1));
        let (w, h) = (raw.meta.w, raw.meta.h);
        if f < self.pic.gpu.frames_held(raw) || !self.pic.gpu.fits(w, h) {
            return None;
        }
        let id = (raw.key, raw.channel, f);
        if self.pic.past_frame.as_ref().is_none_or(|x| x.0 != id) {
            // Where it lies in the series: not copied on the window's thread.
            self.pic.past_frame = Some((id, fsb_engine::filters::PlaneData::frame(raw.data.clone(), f * w * h, w * h)));
        }
        let data = self.pic.past_frame.as_ref()?.1.clone();
        let mut o = *u;
        o.w = w as u32;
        o.h = h as u32;
        o.ts = w.max(h).max(1) as u32;
        o.ntx = 1;
        o.frame = 0;
        o.ntiles = 1;
        o.sf = 0;
        o.sw = 0;
        o.sh = 0;
        Some(view::Overlay { w, h, data, version: compare::raw_id(raw, f), u: o })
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
}

/// One version of the image in its pane (`App::version_view`).
struct VersionView {
    /// The pane's own pixels: this version's, which a crop, bin or rotate changes.
    at: ImageInfo,
    /// The measuring tools and rulers apply here: this version is in the result's pixels.
    tools_here: bool,
    /// The second half of a split across a size change, which follows the first.
    follower: bool,
    /// Its pan and zoom, fitted to the pane.
    view: pane::PanZoom,
}

/// What a pane draws of one version of the image (`App::pick_pixels`).
struct Picked {
    /// The image handed to the graphics card, and the frame of it to draw.
    image: Arc<Loaded>,
    frame: usize,
    /// The pixels under the tools, and the number they are known by.
    plane: u64,
    pixels: Pixels,
    /// The image itself is left undrawn: a preview over it, or a note, shows instead.
    hide_base: bool,
    /// This version is the file's own image.
    is_source: bool,
}

/// What painting a version found out, for what is drawn after it (`App::paint_version`).
struct Painted {
    /// A frame past what the graphics card holds was drawn on its own.
    past: bool,
    /// How values become colours here: the limits, gamma, colour map and mode.
    looks_like: fsb_engine::Look,
}

/// Two versions of the image are in the same pixels: the same size and pixel size.
pub(crate) fn same_frame(a: &fsb_engine::filters::ImageInfo, b: &fsb_engine::filters::ImageInfo) -> bool {
    (a.w, a.h, a.scale) == (b.w, b.h, b.scale)
}

/// The narrowest either side of the FFT-and-image divider may get, as a share of the width.
const BESIDE_MIN: f32 = 0.2;

/// Where the divider sits in `rect` for a share `s` of the width.
pub(crate) fn beside_mid(rect: Rect, s: f32) -> f32 {
    rect.left() + rect.width() * s.clamp(BESIDE_MIN, 1.0 - BESIDE_MIN)
}

/// The share of the width for a divider dragged to `x`.
fn beside_share(rect: Rect, x: f32) -> f32 {
    if rect.width() > 0.0 { ((x - rect.left()) / rect.width()).clamp(BESIDE_MIN, 1.0 - BESIDE_MIN) } else { 0.5 }
}

/// Where a pointer at `q` over one half of a split, `a` or `b`, falls in the other. Both halves
/// are the same size and show the same view, so it is the same place relative to the half.
pub(crate) fn echo_point(q: Pos2, a: Rect, b: Rect) -> Option<Pos2> {
    if a.contains(q) {
        Some(b.min + (q - a.min))
    } else if b.contains(q) {
        Some(a.min + (q - b.min))
    } else {
        None
    }
}

/// A small crosshair, white on a dark edge, with a gap at its centre.
fn crosshair(ui: &egui::Ui, at: Pos2) {
    let painter = ui.painter();
    for (w, c) in [(3.0, Color32::from_black_alpha(190)), (1.2, Color32::WHITE)] {
        let s = egui::Stroke::new(w, c);
        for d in [egui::vec2(1.0, 0.0), egui::vec2(-1.0, 0.0), egui::vec2(0.0, 1.0), egui::vec2(0.0, -1.0)] {
            painter.line_segment([at + d * 3.0, at + d * 10.0], s);
        }
    }
}

/// A point of the FFT in words: |g|, the d-spacing, and the direction from the image's horizontal.
pub(crate) fn reciprocal_text(g: [f64; 2], calibrated: bool) -> String {
    let size = g[0].hypot(g[1]);
    let (per, len) = if calibrated { ("/nm", "nm") } else { ("/px", "px") };
    if size <= 0.0 {
        return format!("|g| 0 {per}");
    }
    let angle = fsb_engine::filters::fft_view::angle_deg(g);
    format!("|g| {size:.3} {per}   d {:.4} {len}   {angle:.1}°", 1.0 / size)
}

/// A scale bar at the bottom left of `rect`.
/// Whether the image is light under `area` (screen points), as it is coloured on screen: the mean
/// luminance of a grid of samples, each in the colour `look` gives it.
fn light_under(pixels: &fsb_engine::filters::fft_view::Pixels, origin: Pos2, zoom: f32, area: Rect, look: fsb_engine::Look) -> bool {
    let (mut sum, mut count) = (0.0f32, 0usize);
    for j in 0..4 {
        for i in 0..8 {
            let q = Pos2::new(area.left() + area.width() * (i as f32 + 0.5) / 8.0, area.top() + area.height() * (j as f32 + 0.5) / 4.0);
            let v = (q - origin) / zoom;
            if v.x < 0.0 || v.y < 0.0 {
                continue;
            }
            let (x, y) = (v.x as usize / pixels.step.max(1), v.y as usize / pixels.step.max(1));
            if x >= pixels.w || y >= pixels.h {
                continue;
            }
            let Some(&val) = pixels.data.get(pixels.offset + y * pixels.w + x) else { continue };
            if !val.is_finite() {
                continue;
            }
            let c = look.rgb(val);
            sum += (0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32) / 255.0;
            count += 1;
        }
    }
    count > 0 && sum / count as f32 > 0.5
}

/// Text with a one-point outline in `edge` all round it.
fn outlined_text(painter: &egui::Painter, at: Pos2, text: &str, font: egui::FontId, fill: Color32, edge: Color32) {
    for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0)] {
        painter.text(at + egui::vec2(dx, dy), egui::Align2::LEFT_BOTTOM, text, font.clone(), edge);
    }
    painter.text(at, egui::Align2::LEFT_BOTTOM, text, font, fill);
}

/// A scale bar at the bottom left of `rect`: a black bar with a white edge, its label above it
/// from the bar's left end, white on a dark image and black on a light one (`light` tells which,
/// for the area the label covers), each with an edge of the other colour.
/// The scale bar, or "Unknown scale" in its place, in the contrast colour, without a pixel size:
/// then the label's rect, for a click.
pub(crate) fn scale_bar(ui: &egui::Ui, rect: Rect, unit: &str, scale: Option<f64>, zoom: f32, light: &dyn Fn(Rect) -> bool) -> Option<Rect> {
    let font = egui::FontId::proportional(17.0);
    let Some(sc) = scale.filter(|s| *s > 0.0 && !unit.is_empty()) else {
        let painter = ui.painter_at(rect);
        let label = "Unknown scale";
        let size = painter.layout_no_wrap(label.into(), font.clone(), Color32::WHITE).size();
        let at = rect.left_bottom() + egui::vec2(20.0, -20.0);
        let r = Rect::from_min_size(at - egui::vec2(0.0, size.y), size);
        let (fill, edge) = if light(r) { (Color32::BLACK, Color32::WHITE) } else { (Color32::WHITE, Color32::BLACK) };
        outlined_text(&painter, at, label, font, fill, edge);
        return Some(r);
    };
    let field = rect.width() as f64 / zoom as f64 * sc;
    let (len, label) = nice_scalebar(field, unit);
    if len <= 0.0 {
        return None;
    }
    let px = (len / sc) as f32 * zoom;
    let painter = ui.painter_at(rect);
    let size = painter.layout_no_wrap(label.clone(), font.clone(), Color32::WHITE).size();
    let base = rect.left_bottom() + egui::vec2(20.0, -20.0);
    let bar = Rect::from_min_size(base + egui::vec2(0.0, -6.0), egui::vec2(px, 6.0));
    painter.rect_filled(bar.expand(1.5), 1.0, Color32::WHITE);
    painter.rect_filled(bar, 0.0, Color32::BLACK);
    let at = Pos2::new(bar.left(), bar.top() - 4.0);
    let (fill, edge) = if light(Rect::from_min_size(at - egui::vec2(0.0, size.y), size)) { (Color32::BLACK, Color32::WHITE) } else { (Color32::WHITE, Color32::BLACK) };
    outlined_text(&painter, at, &label, font, fill, edge);
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fft_and_image_divider_stays_inside_the_area() {
        let r = Rect::from_min_max(Pos2::new(100.0, 0.0), Pos2::new(1100.0, 500.0));
        assert_eq!(beside_mid(r, 0.5), 600.0);
        assert_eq!(beside_share(r, 800.0), 0.7);
        // Dragged right to the edge, each side keeps a fifth.
        assert_eq!(beside_share(r, 1090.0), 0.8);
        assert_eq!(beside_mid(r, 0.0), 300.0);
    }

    #[test]
    fn the_echo_is_at_the_same_place_in_the_other_half() {
        let a = Rect::from_min_max(Pos2::new(0.0, 20.0), Pos2::new(99.0, 220.0));
        let b = Rect::from_min_max(Pos2::new(101.0, 20.0), Pos2::new(200.0, 220.0));
        assert_eq!(echo_point(Pos2::new(10.0, 50.0), a, b), Some(Pos2::new(111.0, 50.0)));
        assert_eq!(echo_point(Pos2::new(150.0, 60.0), a, b), Some(Pos2::new(49.0, 60.0)));
        assert_eq!(echo_point(Pos2::new(100.0, 60.0), a, b), None);
    }
}
