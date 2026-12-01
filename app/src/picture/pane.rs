//! One image pane: where a picture sits in its rectangle, and how it is handed to the GPU. Several
//! can be on screen, each with its own place in `view::Paint`.

use std::sync::Arc;

use fsb_engine::loader::Loaded;
use eframe::egui::{self, Pos2, Rect, Vec2};
use eframe::egui_wgpu;

use crate::picture::view::{self, Gpu, Overlay, Paint, Uniforms};

/// Pan and zoom of an image. One of these can be shared by several panes.
#[derive(Clone, Copy, Debug)]
pub struct PanZoom {
    /// Screen points per image pixel.
    pub zoom: f32,
    /// The image position at the centre of the pane, in image pixels.
    pub center: Vec2,
    /// Keep the whole image in the pane.
    pub fit: bool,
}

impl Default for PanZoom {
    fn default() -> Self {
        PanZoom { zoom: 1.0, center: Vec2::ZERO, fit: true }
    }
}

impl PanZoom {
    /// Where image position (0, 0) is on screen.
    pub fn origin(&self, r: Rect) -> Pos2 {
        r.center() - self.center * self.zoom
    }

    pub fn to_image(&self, r: Rect, q: Pos2) -> Vec2 {
        (q - r.center()) / self.zoom + self.center
    }

    pub fn to_screen(&self, r: Rect, p: Vec2) -> Pos2 {
        r.center() + (p - self.center) * self.zoom
    }

    /// While fitting, follow the size of the pane and the image.
    pub fn apply_fit(&mut self, r: Rect, w: f32, h: f32) {
        if self.fit {
            self.zoom = (r.width() / w).min(r.height() / h);
            self.center = egui::vec2(w / 2.0, h / 2.0);
        }
    }

    /// One image pixel to one screen pixel.
    pub fn actual_pixels(&mut self, pixels_per_point: f32) {
        self.fit = false;
        self.zoom = 1.0 / pixels_per_point;
    }

    /// Drag to pan (a left drag only when `pan` is true; a right or middle drag always), wheel or
    /// pinch to zoom about the pointer, two fingers on a trackpad to pan, double-click to fit.
    pub fn input(&mut self, ui: &egui::Ui, resp: &egui::Response, r: Rect, pan: bool) {
        let other = resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle);
        if (pan && resp.dragged_by(egui::PointerButton::Primary)) || other {
            self.center -= resp.drag_delta() / self.zoom;
            self.fit = false;
        }
        if resp.double_clicked() {
            self.fit = true;
        }
        if let Some(ptr) = resp.hover_pos() {
            let (by, moved) = gesture(ui);
            if by != 1.0 {
                let before = self.to_image(r, ptr);
                self.zoom = zoomed(self.zoom, by);
                self.center = before - (ptr - r.center()) / self.zoom;
                self.fit = false;
            }
            if moved != Vec2::ZERO {
                self.center -= moved / self.zoom;
                self.fit = false;
            }
        }
    }
}

/// What the wheel and trackpad ask of a picture under the pointer this frame: a zoom factor (a
/// pinch, Ctrl with the wheel, or a mouse wheel) and a pan in screen points (two fingers on a
/// trackpad, as in Preview). A trackpad is told from a wheel by its scrolling, which comes in
/// points rather than lines; the last kind seen is kept while the scroll glides on.
pub fn gesture(ui: &egui::Ui) -> (f32, Vec2) {
    let id = egui::Id::unique("trackpad scrolling");
    let (pinch, scroll, unit) = ui.input(|i| {
        let unit = i.raw.events.iter().rev().find_map(|e| match e {
            egui::Event::MouseWheel { unit, modifiers, .. } if !modifiers.ctrl && !modifiers.command => Some(*unit == egui::MouseWheelUnit::Point),
            _ => None,
        });
        (i.zoom_delta(), i.smooth_scroll_delta, unit)
    });
    let trackpad = match unit {
        Some(t) => {
            ui.ctx().data_mut(|d| d.insert_temp(id, t));
            t
        }
        None => ui.ctx().data(|d| d.get_temp(id)).unwrap_or(false),
    };
    if trackpad {
        (pinch, scroll)
    } else {
        (pinch * (scroll.y / 300.0).exp(), Vec2::ZERO)
    }
}

/// `zoom` times `by`, kept between 1/50 and 64 screen points a pixel, or wherever fitting put it:
/// a tiny image fits above 64, a huge one below 1/50, and the wheel mustn't then jump the other
/// way.
pub fn zoomed(zoom: f32, by: f32) -> f32 {
    (zoom * by).clamp(0.02f32.min(zoom), 64.0f32.max(zoom))
}

/// How one picture is coloured.
#[derive(Clone, Copy, Debug)]
pub struct Colouring {
    pub lo: f32,
    pub hi: f32,
    pub gamma: f32,
    /// Row of the colour-map texture.
    pub cmap: u32,
    pub mode: u32,
}

/// The drawing numbers of `image` with its top-left corner at `origin`, in screen points.
#[allow(clippy::too_many_arguments)]
pub fn uniforms(gpu: &Gpu, image: &Loaded, frame: usize, origin: Pos2, zoom: [f32; 2], ppp: f32, c: Colouring, kmax: u32) -> Uniforms {
    let (ts, ntx, nty, nf) = gpu.tiling(image.meta.w, image.meta.h, image.nframes);
    Uniforms {
        origin: [origin.x * ppp, origin.y * ppp],
        pps: 1.0 / (zoom[0] * ppp),
        lo: c.lo,
        hi: c.hi,
        gamma: c.gamma,
        cmap: c.cmap,
        w: image.meta.w as u32,
        h: image.meta.h as u32,
        ts,
        ntx,
        frame: (frame as u32).min(nf - 1),
        ntiles: ntx * nty,
        sf: if gpu.small_ok(image) { fsb_engine::loader::small_factor(image.meta.w, image.meta.h) as u32 } else { 0 },
        sw: image.small_wh.0 as u32,
        sh: image.small_wh.1 as u32,
        smooth: 0,
        kmax,
        ppsy: 1.0 / (zoom[1] * ppp),
        mode: c.mode,
    }
}

/// The GPU's drawing places, handed out to panes by name. A pane keeps its place while it is
/// drawn every frame, so its image stays on the graphics card; a place not used for a whole frame
/// is free for another pane. Two panes can then never share one and overwrite each other.
#[derive(Default)]
pub struct PaneSlots {
    names: [Option<&'static str>; view::SLOTS],
    used: [bool; view::SLOTS],
}

impl PaneSlots {
    /// Call at the start of drawing: places not used last frame are freed.
    pub fn begin_frame(&mut self) {
        for (n, u) in self.names.iter_mut().zip(self.used.iter_mut()) {
            if !*u {
                *n = None;
            }
            *u = false;
        }
    }

    /// The place for the pane with this name: the one it had, or a free one.
    pub fn slot(&mut self, name: &'static str) -> usize {
        let i = match self.names.iter().position(|n| *n == Some(name)) {
            Some(i) => i,
            None => {
                let free = self.names.iter().position(|n| n.is_none());
                debug_assert!(free.is_some(), "more panes than drawing places");
                let i = free.unwrap_or(view::SLOTS - 1);
                self.names[i] = Some(name);
                i
            }
        };
        self.used[i] = true;
        i
    }
}

/// Add a picture to the frame, clipped to `rect`.
pub fn paint(ui: &egui::Ui, rect: Rect, slot: usize, image: &Arc<Loaded>, u: Uniforms, overlay: Option<Overlay>, primary: bool) {
    paint_part(ui, rect, slot, image, u, overlay, primary, false);
}

/// When no main image was drawn this frame: moves the copies waiting for the GPU along
/// ([`view::Pump`]), with a callback one pixel square that draws nothing.
pub fn pump(ctx: &egui::Context) {
    let rect = Rect::from_min_size(Pos2::ZERO, Vec2::splat(1.0));
    ctx.layer_painter(egui::LayerId::background()).add(egui_wgpu::Callback::new_paint_callback(rect, view::Pump));
}

/// As [`paint`]. With `hide_base`, `image` isn't drawn and only the overlay shows, while the GPU
/// work that goes with drawing still happens.
#[allow(clippy::too_many_arguments)]
pub fn paint_part(ui: &egui::Ui, rect: Rect, slot: usize, image: &Arc<Loaded>, u: Uniforms, overlay: Option<Overlay>, primary: bool, hide_base: bool) {
    debug_assert!(slot < view::SLOTS);
    ui.painter_at(rect).add(egui_wgpu::Callback::new_paint_callback(rect, Paint { slot, image: image.clone(), u, overlay, primary, hide_base }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pane_keeps_its_place_and_a_gone_pane_frees_it() {
        let mut s = PaneSlots::default();
        s.begin_frame();
        let (a, b) = (s.slot("main left"), s.slot("small pane"));
        assert_ne!(a, b);
        // Asked again in the same frame or the next: the same place.
        assert_eq!(s.slot("main left"), a);
        s.begin_frame();
        assert_eq!((s.slot("small pane"), s.slot("main left")), (b, a));
        // "main left" isn't drawn for a frame: its place goes to the next new pane.
        s.begin_frame();
        s.slot("small pane");
        s.begin_frame();
        assert_eq!(s.slot("main right"), a);
        assert_eq!(s.slot("small pane"), b);
    }

    #[test]
    fn the_wheel_never_zooms_the_wrong_way() {
        // Fitted beyond the usual limits: zooming on moves the right way, never back.
        assert!(zoomed(100.0, 1.1) >= 100.0 && zoomed(100.0, 0.9) < 100.0);
        assert!(zoomed(0.01, 0.9) <= 0.01 && zoomed(0.01, 1.1) > 0.01);
        assert_eq!(zoomed(1.0, 1000.0), 64.0);
    }

    #[test]
    fn screen_and_image_positions_are_inverse() {
        let r = Rect::from_min_size(Pos2::new(40.0, 30.0), egui::vec2(800.0, 600.0));
        let v = PanZoom { zoom: 2.5, center: egui::vec2(120.0, 77.0), fit: false };
        let q = Pos2::new(333.0, 222.0);
        let back = v.to_screen(r, v.to_image(r, q));
        assert!((back - q).length() < 1e-3);
        assert!((v.origin(r) - v.to_screen(r, Vec2::ZERO)).length() < 1e-3);
    }
}
