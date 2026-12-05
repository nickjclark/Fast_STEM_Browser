//! The keyboard: shortcuts, and what the arrow keys move through.

use super::*;

/// The listed file a key moves to from place `target`, of `n` listed: past either end, the last
/// one that way, or for a file the name filter hides (`held`) nowhere, as it is already the last
/// one that way (Left on one that sorts before every listed file went to the first listed one).
pub(super) fn move_target(target: isize, n: usize, held: bool) -> Option<usize> {
    if held && !(0..n as isize).contains(&target) {
        return None;
    }
    Some(target.clamp(0, n as isize - 1) as usize)
}

impl App {
    /// What the arrow keys act on now.
    pub(crate) fn arrows_now(&self) -> ArrowsOn {
        let on = self.arrow.on.now(self.layers.selected_one(), self.layers.pick.has_selection(), |id| self.layers.row_open(id));
        // With no canvas on screen the arrows can't be on it.
        match on {
            ArrowsOn::Canvas if !self.layers.graph_on_screen() => ArrowsOn::Images,
            // Off a 4D scan, or with nothing picked on its image, the arrows go back to the images.
            ArrowsOn::Scan | ArrowsOn::Pattern if self.layers.scan_view().is_none() => ArrowsOn::Images,
            ArrowsOn::Scan if self.fourd.pick.is_none() => ArrowsOn::Images,
            on => on,
        }
    }

    /// Record where a place the arrows can belong to is drawn this frame.
    pub(crate) fn arrow_area(&mut self, r: egui::Rect, on: ArrowsOn) {
        self.arrow.areas.push(([r.left(), r.top(), r.right(), r.bottom()], on));
    }

    /// A press on a panel gives the arrows to the place under it. Presses in menus, popups and
    /// windows don't, so adding a layer from a menu leaves them where they were.
    pub(super) fn arrow_click(&mut self, ctx: &egui::Context) {
        let Some(q) = ctx.input(|i| if i.pointer.primary_pressed() { i.pointer.interact_pos() } else { None }) else { return };
        if !ctx.layer_id_at(q).is_some_and(|l| l.order == egui::Order::Background) {
            return;
        }
        if let Some(on) = clicked_area(&self.arrow.areas, q.x, q.y) {
            self.arrow.on = on;
        }
    }

    /// Called by the layout once the menu, status line and browser are drawn, before anything that
    /// draws an image. The status line therefore shows what was under the pointer last frame.
    pub(crate) fn start_drawing_images(&mut self) {
        self.pic.slots.begin_frame();
        self.pic.hover = None;
        self.pic.hover_rgb = None;
        self.fft.hover = None;
        self.pic.primary_drawn = false;
        self.pic.drawn.clear();
        self.layers.link.begin_controls();
    }
}

impl App {
    /// The keys pressed in the window whose frame is running (`in_window`: the canvas window's).
    pub(super) fn keys(&mut self, ctx: &egui::Context, in_window: bool) {
        let ev = self.browser.nav_keys(ctx);
        self.browser_events(ev);
        self.shortcut_keys(ctx);
        let esc = ctx.input(|i| i.key_pressed(Key::Escape));
        if ctx.text_edit_focused() {
            // The arrows belong to the text box.
            if esc {
                ctx.memory_mut(|m| m.stop_text_input());
            }
            self.pic.hold = None;
            return;
        }
        if let Some(id) = ctx.memory(|m| m.focused()) {
            // A control just used keeps no hold on the arrows: one key does one thing.
            let wanted = ctx.input(|i| [Key::ArrowLeft, Key::ArrowRight, Key::ArrowUp, Key::ArrowDown, Key::Escape].iter().any(|k| i.key_down(*k)));
            if !wanted {
                self.pic.hold = None;
                return;
            }
            ctx.memory_mut(|m| m.surrender_focus(id));
        }
        // Esc closes an open menu first, then drops a wire in hand, and otherwise backs out of the layers.
        if esc && !egui::Popup::is_any_open(ctx) && !self.layers.wire_in_hand() {
            if self.layers.pick.group().is_empty() {
                self.layers.deselect();
                self.arrow.on = ArrowsOn::Images;
            } else {
                // Several selected together: back to the one clicked last.
                self.layers.pick.clear_group();
            }
        }
        let n = self.browser.order.len();
        let cols = if self.browser.grid { self.browser.cols.max(1) } else { 1 };
        let on = self.arrows_now();
        // On a video, Up and Down step through its frames, while the arrows are on the images.
        let video = self.shown.clone().filter(|s| s.meta.frames > 1 && self.sel_entry().is_some_and(|e| e.key == s.key));
        match &video {
            Some(v) if on == ArrowsOn::Images => {
                let layers = &self.layers;
                self.pic.frame_keys(ctx, self.shown.as_deref(), v.nframes, &|f| layers.frame_ready(f))
            }
            _ => self.pic.hold = None,
        }
        // Left or Right held on a setting: previews while it repeats, the full result once let go.
        let nudges = |a| matches!(route(a, false, on, video.is_some()), Action::NudgeLess(_) | Action::NudgeMore(_));
        let held = ctx.input(|i| (i.key_down(Key::ArrowLeft) && nudges(Arrow::Left)) || (i.key_down(Key::ArrowRight) && nudges(Arrow::Right)));
        // Held in the canvas window: the main window's frame, which has no key, doesn't let go.
        self.layers.link.nudge_held(held || (!in_window && self.arrow.window_keys_held));
        if in_window {
            self.arrow.window_keys_held = held;
        }
        let (home, end, pd, pu) = ctx.input(|i| (i.key_pressed(Key::Home), i.key_pressed(Key::End), i.key_pressed(Key::PageDown), i.key_pressed(Key::PageUp)));
        let pressed = ctx.input(|i| {
            [(Key::ArrowLeft, Arrow::Left), (Key::ArrowRight, Arrow::Right), (Key::ArrowUp, Arrow::Up), (Key::ArrowDown, Arrow::Down)].into_iter().find(|(k, _)| i.key_pressed(*k)).map(|(_, a)| a)
        });
        let action = pressed.map_or(Action::None, |a| route(a, false, on, video.is_some()));
        match action {
            Action::Move(dx, dy) if on == ArrowsOn::Scan => self.fourd.scan_nudge = Some([dx, dy]),
            Action::Move(dx, dy) => self.fourd.det_nudge = Some([dx as f64, dy as f64]),
            Action::PrevView | Action::NextView => self.show_view(self.pic.cmp.mode.step_among(action == Action::NextView, &self.layers.view_modes())),
            Action::NudgeLess(pi) | Action::NudgeMore(pi) => {
                // A slider's own layer, which may be open without being selected.
                let id = match on {
                    ArrowsOn::Slider(id, _) => Some(id),
                    _ => None,
                };
                self.nudge_setting(id, pi, matches!(action, Action::NudgeMore(_)));
            }
            Action::LayerAbove | Action::LayerBelow => {
                let order = self.layers.row_order();
                if let Some(id) = step_selection(&order, &self.layers.pick.selection(), action == Action::LayerAbove) {
                    self.layers.set_selection(vec![id]);
                    // Left and Right then go to the newly selected layer, not to a slider left
                    // open in another row.
                    if matches!(self.arrow.on, ArrowsOn::Slider(..)) {
                        self.arrow.on = ArrowsOn::Layers;
                    }
                }
            }
            _ => {}
        }
        if n > 0 {
            // A file the filter hides sits between two listed ones: forward from the one before
            // its place, back from the one after.
            let (fwd, back) = match &self.browser.held {
                Some((_, at)) => (*at as isize - 1, *at as isize),
                None => (self.browser.sel.unwrap_or(0) as isize, self.browser.sel.unwrap_or(0) as isize),
            };
            let page = self.browser.visible.len().max(1) as isize;
            let target = match action {
                Action::NextImage => Some(fwd + 1),
                Action::PrevImage => Some(back - 1),
                Action::RowDown => Some(fwd + cols as isize),
                Action::RowUp => Some(back - cols as isize),
                _ if home => Some(0),
                _ if end => Some(n as isize - 1),
                _ if pd => Some(fwd + page),
                _ if pu => Some(back - page),
                _ => None,
            };
            if let Some(t) = target.and_then(|t| move_target(t, n, self.browser.held.is_some())) {
                if Some(t) != self.browser.sel || self.browser.held.is_some() {
                    self.select(t);
                }
            }
        }
    }

    pub(super) fn next_channel(&mut self) {
        let nch = self.shown.as_ref().map_or(1, |s| s.meta.channels.len());
        if nch > 1 {
            self.set_channel((self.channel + 1) % nch);
        }
    }

    pub(super) fn set_channel(&mut self, ch: usize) {
        // A channel picked shows that channel's own end, whatever else was looked at.
        if let Some(e) = self.sel_entry() {
            self.layers.picked_channel(e.key);
        }
        if ch == self.channel {
            return;
        }
        self.channel = ch;
        self.request_loads(true);
        if let Some(e) = self.sel_entry() {
            self.pending = Some((e.key, ch, Instant::now(), self.loader.get(e.key, ch).is_some()));
            self.pending_frames = 0;
        }
    }
}
