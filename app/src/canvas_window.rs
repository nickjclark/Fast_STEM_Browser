//! The canvas in a window of its own (Windows). The window is opened with `show_viewport_immediate`
//! at the end of the main window's frame, so that it can borrow the program as the rest of the
//! frame does; its close button is read in its own frame. Keys are read in either window's frame,
//! and a tile dragged from the browser is handed across at button-up (egui's drag stays in the
//! window it began in).

use eframe::egui::{self, Pos2, Rect, ViewportBuilder, ViewportClass, ViewportId};

use crate::App;
use crate::identity;
use crate::routing::ArrowsOn;

/// The canvas window's id.
fn window_id() -> ViewportId {
    ViewportId::from_hash_of("canvas window")
}

/// Where a window is on the desktop: the inner area in its own points, and its points' size in pixels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    pub inner: Rect,
    pub ppp: f32,
}

/// A point of one window (in its own points) as a point of another window, if it is inside that
/// window's area. The two windows can be on screens of different scaling.
pub(crate) fn hand_off(pos: Pos2, from: Place, to: Place) -> Option<Pos2> {
    let desktop = (from.inner.min.to_vec2() + pos.to_vec2()) * from.ppp;
    let local = (desktop / to.ppp - to.inner.min.to_vec2()).to_pos2();
    (local.x >= 0.0 && local.y >= 0.0 && local.x < to.inner.width() && local.y < to.inner.height()).then_some(local)
}

/// Where a window is, from what egui was told of it.
fn place_of(ctx: &egui::Context, id: ViewportId) -> Option<Place> {
    let zoom = ctx.zoom_factor();
    ctx.input(|i| {
        let v = i.raw.viewports.get(&id)?;
        Some(Place { inner: v.inner_rect?, ppp: v.native_pixels_per_point.unwrap_or(1.0) * zoom })
    })
}

impl App {
    /// A point of the main window as a point where the canvas is: the same point while the canvas is
    /// in the panel (or drawn inside the main window), else where the canvas window has it, none if
    /// it is not over that window.
    pub(crate) fn canvas_point(&self, at: Pos2) -> Option<Pos2> {
        if !self.layers.pick.window_open || self.layers.pick.window_embedded {
            return Some(at);
        }
        hand_off(at, place_of(&self.ctx, ViewportId::ROOT)?, place_of(&self.ctx, window_id())?)
    }

    /// Once a frame, at the end of the main window's: draws the canvas window while it is open.
    pub(crate) fn canvas_window(&mut self, ctx: &egui::Context) {
        if !self.layers.pick.window_open {
            self.arrow.window_keys_held = false;
            return;
        }
        let title = match self.layers.image_on_screen() {
            Some((_, n)) => format!("{n} \u{2014} Graph"),
            None => "Graph".to_string(),
        };
        let mut builder = ViewportBuilder::default().with_title(title).with_inner_size([1000.0, 720.0]).with_min_inner_size([480.0, 360.0]).with_app_id(identity::APP_ID).with_icon(identity::window_icon());
        if self.args.offscreen {
            builder = builder.with_position([-3900.0, -2900.0]).with_active(false);
        }
        let mut closed = false;
        ctx.show_viewport_immediate(window_id(), builder, |ui, class| {
            let embedded = class == ViewportClass::EmbeddedWindow;
            self.layers.pick.window_embedded = embedded;
            let ctx = ui.ctx().clone();
            if !embedded {
                self.window_keys(&ctx);
                self.window_click(&ctx);
                closed = ctx.input(|i| i.viewport().close_requested());
            }
            let fill = self.pal.bg2;
            egui::CentralPanel::default().frame(egui::Frame::NONE.fill(fill)).show(ui, |ui| {
                let free = ui.available_rect_before_wrap();
                let rect = if embedded { Rect::from_min_size(free.min, egui::vec2(free.width().max(640.0), free.height().max(480.0))) } else { free };
                match self.layers.image_on_screen() {
                    Some((k, _)) => self.layer_graph(ui, k, rect),
                    None => {
                        ui.label("No image");
                    }
                }
            });
        });
        if closed {
            self.dock_canvas();
        }
    }

    /// The keys pressed in the canvas window act as they do in the main window: the shortcuts, the
    /// arrows, Esc, Home and End. Only a window that has keys is read, so that holding one in this
    /// window is not undone by the main window's frame finding none.
    fn window_keys(&mut self, ctx: &egui::Context) {
        let keyed = ctx.input(|i| !i.keys_down.is_empty() || i.events.iter().any(|e| matches!(e, egui::Event::Key { .. } | egui::Event::Text(_))));
        if keyed {
            self.keys(ctx, true);
        } else if self.arrow.window_keys_held {
            self.layers.link.nudge_held(false);
            self.arrow.window_keys_held = false;
        }
    }

    /// A press in the canvas window gives it the arrow keys, as a press on the canvas in the panel does.
    fn window_click(&mut self, ctx: &egui::Context) {
        let Some(q) = ctx.input(|i| if i.pointer.primary_pressed() { i.pointer.interact_pos() } else { None }) else { return };
        if ctx.layer_id_at(q).is_some_and(|l| l.order == egui::Order::Background) {
            self.arrow.on = ArrowsOn::Canvas;
        }
    }
}

