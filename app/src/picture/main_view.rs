//! The main area of the window, and the status line under it.

use fsb_engine::loader::Loaded;
use fsb_engine::nice_scalebar;
use eframe::egui::{self, Color32, Pos2, Rect, Sense};

use std::sync::Arc;

use crate::picture::compare::{self, Part, Which};
use fsb_engine::filters::fft_view::Pixels;
use fsb_engine::filters::ImageInfo;
use crate::picture::view;
use crate::graph::{LayerPanel, Stats};
use crate::style::Pal;
use crate::picture::around::Around;
use crate::picture::fft_pane::MenuEvent;
use crate::picture::panel::Picture;
use crate::out::pane_export::Wanted;
use crate::picture::pane;

impl Picture {
    /// What the main area and the small pane show now.
    pub(crate) fn parts(&self, env: &Around) -> (Vec<Part>, Part) {
        if let Some(p) = self.cmp.probe.as_ref().filter(|p| !p.more.is_empty()) {
            return crate::picture::tiles::layout(self.cmp.mode, p.count(), self.swapped, self.cmp.blink_which());
        }
        compare::layout_beside(self.cmp.probe.is_some(), self.cmp.mode, self.swapped, env.layers.fft_beside(), self.cmp.blink_after())
    }

    /// Where a pointer at `q` over one of the pictures `versions`, in `cells`, falls in each of the
    /// others: the same place of the image, through a crop, bin or rotate between.
    pub(crate) fn echoes(&self, q: Pos2, versions: &[Which], cells: &[Rect], env: &Around) -> Vec<Pos2> {
        let Some(s) = env.shown else { return Vec::new() };
        let Some(here) = cells.iter().position(|c| c.contains(q)) else { return Vec::new() };
        // Each picture's pan and zoom: Before's, and the others' following it.
        let view = |i: usize| {
            let w = versions[i];
            let mut v = if w == Which::Before { None } else { self.follow_view(self.im, s, w) }.unwrap_or(self.im);
            let at = self.frame_info(w, s);
            v.apply_fit(cells[i], at.w as f32, at.h as f32);
            v
        };
        let p = view(here).to_image(cells[here], q);
        let mut out = Vec::new();
        for i in (0..cells.len()).filter(|i| *i != here) {
            let Some(m) = self.map_between(versions[here], versions[i], [p.x as f64, p.y as f64], s) else { continue };
            let e = view(i).to_screen(cells[i], egui::vec2(m[0] as f32, m[1] as f32));
            if cells[i].contains(e) {
                out.push(e);
            }
        }
        out
    }

    /// Where a pointer at `q` over one half of a split of images, `a` (Before) or `b` (After),
    /// falls in the other: the same place of the image, through a crop, bin or rotate between.
    pub(crate) fn echo(&self, q: Pos2, a: Rect, b: Rect, env: &Around) -> Option<Pos2> {
        let s = env.shown?;
        let Some(right) = self.split_view(self.im, s) else { return echo_point(q, a, b) };
        let (fa, fb) = (self.frame_info(Which::Before, s), self.frame_info(Which::After, s));
        let mut left = self.im;
        left.apply_fit(a, fa.w as f32, fa.h as f32);
        let mut right = right;
        right.apply_fit(b, fb.w as f32, fb.h as f32);
        let (from, to, there, here, back) = if a.contains(q) { (left, right, b, a, false) } else if b.contains(q) { (right, left, a, b, true) } else { return None };
        let p = from.to_image(here, q);
        let m = self.map_split([p.x as f64, p.y as f64], s, back)?;
        let e = to.to_screen(there, egui::vec2(m[0] as f32, m[1] as f32));
        there.contains(e).then_some(e)
    }

    /// The outline of what the selected layer keeps (a crop, rotate), drawn on its input.
    pub(crate) fn kept_draw(&self, ui: &egui::Ui, rect: Rect, at: &fsb_engine::filters::ImageInfo, origin: Pos2, zoom: f32, env: &Around) {
        let Some(corners) = env.layers.kept_outline(at) else { return };
        let pts: Vec<Pos2> = corners.iter().map(|c| origin + egui::vec2(c[0] as f32, c[1] as f32) * zoom).collect();
        let painter = ui.painter_at(rect);
        for (w, c) in [(3.0, Color32::from_black_alpha(190)), (1.3, Color32::WHITE)] {
            painter.add(egui::Shape::closed_line(pts.clone(), egui::Stroke::new(w, c)));
        }
    }

    /// The line between the FFT and the image (Bragg), at `mid`: drag it to share the width
    /// differently, double-click it for equal halves.
    pub(crate) fn beside_divider(&mut self, ui: &egui::Ui, rect: Rect, mid: f32) {
        let grip = Rect::from_x_y_ranges(mid - 4.0..=mid + 4.0, rect.y_range());
        let r = ui.interact(grip, ui.scope_id().with("beside divider"), Sense::click_and_drag());
        if let (true, Some(q)) = (r.dragged(), r.interact_pointer_pos()) {
            self.beside_split = beside_share(rect, q.x);
        }
        if r.hovered() || r.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        if r.double_clicked() {
            self.beside_split = 0.5;
        }
        let c = if r.hovered() || r.dragged() { Color32::from_gray(200) } else { Color32::from_gray(90) };
        ui.painter().line_segment([Pos2::new(mid, rect.top()), Pos2::new(mid, rect.bottom())], egui::Stroke::new(2.0, c));
    }

    /// A small label saying which version a picture is, and if it isn't the finished result, what
    /// it is instead. It sits below the caption row.
    pub(crate) fn part_label(&self, ui: &egui::Ui, rect: Rect, which: Which, name: &str, env: &Around) {
        let text = match env.layers.compare_note(which, &self.cmp) {
            Some(note) => format!("{name}  ·  {note}"),
            None => name.to_string(),
        };
        let painter = ui.painter_at(rect);
        let g = painter.layout_no_wrap(text, egui::FontId::proportional(12.0), Color32::WHITE);
        let r = Rect::from_min_size(rect.left_top() + egui::vec2(6.0, 30.0), g.size() + egui::vec2(10.0, 5.0));
        painter.rect_filled(r, 3.0, Color32::from_black_alpha(170));
        painter.galley(r.min + egui::vec2(5.0, 2.0), g, Color32::WHITE);
    }

    /// One version of the image in its pane: its own size, whether the tools apply to it, and
    /// its pan and zoom, fitted to `rect`.
    pub(crate) fn version_view(&self, s: &Arc<Loaded>, rect: Rect, in_main: bool, which: Which, side: usize) -> VersionView {
        // The pane's own pixels: this version's, which a crop, bin or rotate changes.
        let at = self.frame_info(which, s);
        let (w, h) = (at.w as f32, at.h as f32);
        // Measuring and rulers are in the result's pixels: not on a version of another size.
        let tools_here = same_frame(&at, &self.frame_info(Which::Final, s));
        // The second half of a split across a size change follows the first.
        let follower = match which {
            Which::Third | Which::Fourth if in_main => self.follow_view(self.im, s, which),
            _ if side == 1 && in_main => self.split_view(self.im, s),
            _ => None,
        };
        let mut view = follower.unwrap_or(if in_main { self.im } else { self.im_small });
        view.apply_fit(rect, w, h);
        VersionView { at, tools_here, follower: follower.is_some(), view }
    }

    /// Whether the note about the frame on screen goes on this picture: the image, or with a
    /// comparison, the last image in the main area (or the small pane's, if the main area has
    /// none).
    pub(crate) fn badge_on(&self, which: Which, in_main: bool, env: &Around) -> bool {
        if which == Which::Final {
            return true;
        }
        let (parts, small) = self.parts(env);
        match parts.iter().rev().find_map(|p| if let Part::Image(w) = p { Some(*w) } else { None }) {
            Some(w) => in_main && w == which,
            None => !in_main && small == Part::Image(which),
        }
    }

    /// What to draw. A version whose result hasn't arrived shows no picture: the file's image
    /// is still handed over, undrawn, so that GPU copies keep moving. `at`: this version's size.
    pub(crate) fn pick_pixels(&self, which: Which, raw: &Arc<Loaded>, frame_now: usize, at: &ImageInfo, env: &Around) -> Picked {
        let nm = crate::graph::nm_of(raw);
        let is_source = self.cmp.is_source(which);
        // A comparison's versions are all of one frame: the file's own image too.
        let shown = self.cmp.shown_frame().map_or(frame_now, |f| f.min(raw.nframes.saturating_sub(1)));
        let paired = self.cmp.pair_pixels(which, nm);
        let (image, frame, plane, pixels, hide_base) = match (self.cmp.side(which), paired) {
            (Some(_), _) if is_source => {
                let (plane, pixels) = compare::raw_pixels(raw, shown, nm);
                (raw.clone(), shown, plane, pixels, false)
            }
            // The background run's version of a video's frame, drawn over that frame.
            (Some(_), Some((plane, pixels))) => (raw.clone(), shown, plane, pixels, false),
            (Some(q), None) => {
                let found = self.cmp.pixels_of(which, raw, frame_now, nm);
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
                let (plane, pixels) = env.layers.final_pixels(raw, frame_now);
                (env.layers.base_image(raw), self.frame, plane, pixels, false)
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
    pub(crate) fn paint_version(&mut self, ui: &mut egui::Ui, rect: Rect, slot: usize, which: Which, raw: &Arc<Loaded>, pick: &Picked, origin: Pos2, zoom: f32, ppp: f32, d: &Stats, layers: &mut LayerPanel, pal: Pal, software: bool) -> Painted {
        // A colour result is drawn from its own bytes: the grey picture under it is not.
        let in_colour = self.cmp.side(which).is_none() && layers.colour_picture();
        let (s, hide_base) = (&pick.image, pick.hide_base || in_colour);
        // A frame past what the card holds is drawn on its own.
        let mut past = false;
        let l = self.disp.image_limits(d, which, || layers.shading_for(which));
        let shown_map = l.map.unwrap_or_else(|| self.disp.shown(l.slot));
        let colouring = fsb_engine::Look { lo: l.lo, hi: l.hi, gamma: l.gamma, map: shown_map, mode: l.mode };
        // How values become colours here, to pick the scale bar label's colour.
        let looks_like = colouring;
        let u = pane::uniforms(&self.gpu, s, pick.frame, origin, [zoom, zoom], ppp, colouring, if software { 2 } else { 6 });
        let overlay = match self.cmp.side(which) {
            // The file's own image is already exact on any frame.
            Some(_) if pick.is_source => None,
            Some(q) => self.cmp.pair_overlay(which, &u).or_else(|| q.overlay(&u, zoom * ppp)),
            None => layers.overlay(&u, zoom * ppp),
        };
        // Nothing larger than the card allows is ever asked of it.
        let overlay = overlay.filter(|o| self.gpu.fits(o.w, o.h) && !in_colour);
        let overlay = match overlay {
            None if !hide_base && Arc::ptr_eq(s, raw) => {
                let o = self.frame_past_gpu(raw, pick.frame, &u);
                past = o.is_some();
                o
            }
            o => o,
        };
        let nothing = hide_base && overlay.is_none() && !in_colour;
        let primary = !self.primary_drawn;
        self.primary_drawn = true;
        pane::paint_part(ui, rect, slot, s, u, overlay, primary, hide_base);
        if in_colour {
            let painter = ui.painter_at(rect);
            for (part, id) in layers.colour.textures(ui.ctx(), self.gpu.max_side as usize, zoom * ppp) {
                painter.image(id, crate::picture::colour::screen_rect(part, origin, zoom), Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
            // The key to its colours, in the corner of the picture area.
            if let Some(id) = layers.colour.key_texture(ui.ctx()) {
                let at = Rect::from_min_size(rect.right_bottom() - egui::vec2(92.0, 92.0), egui::vec2(80.0, 80.0));
                painter.image(id, at, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
        }
        if nothing {
            let note = layers.compare_note(which, &self.cmp);
            let text = match note.as_deref() {
                Some(crate::graph::NO_RESIDUAL) => "No residual: Before and After differ in size",
                Some(n) if n.contains("stopped") => "Stopped",
                _ => "Working…",
            };
            ui.painter_at(rect).text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(12.0), pal.text3);
        }
        Painted { past, looks_like }
    }

    /// Pixel under the pointer: its place and value, for the status line. `drawn`: the frame
    /// really on screen.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hover_value(&mut self, resp: &egui::Response, which: Which, raw: &Arc<Loaded>, pick: &Picked, at: &ImageInfo, origin: Pos2, zoom: f32, drawn: usize, env: &Around) {
        let (s, w, h) = (&pick.image, at.w as f32, at.h as f32);
        if let Some(ptr) = resp.hover_pos() {
            let q = (ptr - origin) / zoom;
            if q.x >= 0.0 && q.y >= 0.0 && q.x < w && q.y < h {
                let (x, y) = (q.x as usize, q.y as usize);
                if self.cmp.side(which).is_none() && env.layers.colour_picture() {
                    self.hover_rgb = env.layers.colour.rgb_at(x, y);
                    self.hover = self.hover_rgb.map(|_| (x, y, 0.0));
                    return;
                }
                let v = match self.cmp.side(which) {
                    Some(_) if pick.is_source => raw.data.get((drawn * raw.meta.h + y) * raw.meta.w + x).copied(),
                    Some(_) => self.cmp.value_at(which, x, y),
                    None => env.layers.value_at(x, y).or_else(|| if (s.meta.w, s.meta.h) == (at.w, at.h) { s.data.get(drawn * s.meta.w * s.meta.h + y * s.meta.w + x).copied() } else { None }),
                };
                if let Some(v) = v {
                    self.hover = Some((x, y, v));
                }
            }
        }
    }

    /// Says so when the frame asked for is not on screen yet. `want`: the frame asked for;
    /// `held`: how many frames the graphics card holds; `drawn`: the one really on screen.
    pub(crate) fn frame_badge(&self, ui: &egui::Ui, rect: Rect, want: usize, held: usize, drawn: usize, env: &Around) {
        let arriving = (drawn != want).then(|| {
            if want >= held {
                format!("Frame {} too large for the graphics card  ·  showing {}", want + 1, drawn + 1)
            } else {
                format!("Frame {} loading  ·  showing {}", want + 1, drawn + 1)
            }
        });
        if let Some(t) = env.layers.video_badge(self.frame, &self.cmp).or(arriving) {
            let g = ui.painter().layout_no_wrap(t, egui::FontId::proportional(12.0), Color32::WHITE);
            let br = Rect::from_min_size(Pos2::new(rect.right() - g.size().x - 24.0, rect.top() + 10.0), g.size() + egui::vec2(12.0, 6.0));
            ui.painter().rect_filled(br, 10.0, Color32::from_black_alpha(180));
            ui.painter().galley(br.min + egui::vec2(6.0, 3.0), g, Color32::WHITE);
        }
    }

    /// The image's right-click menu, which a right-click a measuring tool used doesn't open.
    pub(crate) fn image_menu(&self, resp: &egui::Response, took_right: bool) -> Vec<MenuEvent> {
        let mut events = Vec::new();
        if !took_right {
            resp.context_menu(|ui| {
                if ui.button("Swap with the FFT").clicked() {
                    events.push(MenuEvent::SwapViews);
                    ui.close();
                }
                if ui.button("Copy image").clicked() {
                    events.push(MenuEvent::Ask(Wanted::CopyImage));
                    ui.close();
                }
                if ui.button("Copy all panels").clicked() {
                    events.push(MenuEvent::Ask(Wanted::CopyAll));
                    ui.close();
                }
            });
        }
        events
    }

    /// A frame past what the graphics card holds, drawn on its own over the image. `None` if the
    /// frame is on the card, or is too large for a single texture.
    pub(crate) fn frame_past_gpu(&mut self, raw: &Arc<Loaded>, frame: usize, u: &view::Uniforms) -> Option<view::Overlay> {
        let f = frame.min(raw.nframes.saturating_sub(1));
        let (w, h) = (raw.meta.w, raw.meta.h);
        if f < self.gpu.frames_held(raw) || !self.gpu.fits(w, h) {
            return None;
        }
        let id = (raw.key, raw.channel, f);
        if self.past_frame.as_ref().is_none_or(|x| x.0 != id) {
            // Where it lies in the series: not copied on the window's thread.
            self.past_frame = Some((id, fsb_engine::filters::PlaneData::frame(raw.data.clone(), f * w * h, w * h)));
        }
        let data = self.past_frame.as_ref()?.1.clone();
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
}

/// One version of the image in its pane (`Picture::version_view`).
pub(crate) struct VersionView {
    /// The pane's own pixels: this version's, which a crop, bin or rotate changes.
    pub(crate) at: ImageInfo,
    /// The measuring tools and rulers apply here: this version is in the result's pixels.
    pub(crate) tools_here: bool,
    /// The second half of a split across a size change, which follows the first.
    pub(crate) follower: bool,
    /// Its pan and zoom, fitted to the pane.
    pub(crate) view: pane::PanZoom,
}

/// What a pane draws of one version of the image (`Picture::pick_pixels`).
pub(crate) struct Picked {
    /// The image handed to the graphics card, and the frame of it to draw.
    pub(crate) image: Arc<Loaded>,
    pub(crate) frame: usize,
    /// The pixels under the tools, and the number they are known by.
    pub(crate) plane: u64,
    pub(crate) pixels: Pixels,
    /// The image itself is left undrawn: a preview over it, or a note, shows instead.
    pub(crate) hide_base: bool,
    /// This version is the file's own image.
    pub(crate) is_source: bool,
}

/// What painting a version found out, for what is drawn after it (`Picture::paint_version`).
pub(crate) struct Painted {
    /// A frame past what the graphics card holds was drawn on its own.
    pub(crate) past: bool,
    /// How values become colours here: the limits, gamma, colour map and mode.
    pub(crate) looks_like: fsb_engine::Look,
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
pub(crate) fn crosshair(ui: &egui::Ui, at: Pos2) {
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
pub(crate) fn light_under(pixels: &fsb_engine::filters::fft_view::Pixels, origin: Pos2, zoom: f32, area: Rect, look: fsb_engine::Look) -> bool {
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
