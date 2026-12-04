//! The Noise2Void panel in the window: what it is given of the rest of the window each frame
//! (`Around`), and what it asks of it done (`Event`). The only `impl App` of this folder.

use std::sync::Arc;
use std::time::Instant;

use eframe::egui;
use fsb_engine::graph::FilterBox;

use super::around::{Around, Event, Parts};
use crate::App;
use crate::graph::filter_ui::FilterUi;
use crate::graph::rows::OpenLayer;
use crate::picture::display::Slot;

/// Noise2Void is added from its view, where it is trained.
pub(crate) const FILTER_UI: FilterUi = FilterUi { id: "noise2void", open_view: Some(App::open_n2v), buttons: Some(n2v_buttons), ..FilterUi::NONE };

/// Under the settings of a Noise2Void row or box.
fn n2v_buttons(a: &crate::graph::around::Around, ui: &mut egui::Ui, o: &OpenLayer) -> Option<crate::graph::around::Event> {
    a.n2v.rows(ui, o, a.pal).map(|ask| crate::graph::around::Event::N2v(ask, o.k.0, o.id))
}

impl App {
    /// The window as the panel reads it this frame, except the graph (`Around::of` takes it).
    fn n2v_parts(&self) -> Parts {
        let sel = self.sel_entry().map(|e| e.key);
        let shown_file = self.shown.clone().filter(|s| s.channel == self.channel && Some(s.key) == sel).map(|s| {
            let f = self.pic.frame.min(s.nframes.saturating_sub(1));
            (s, f)
        });
        Parts {
            pal: self.pal,
            shown: self.shown.clone(),
            shown_file,
            frame: self.pic.frame,
            map: self.pic.disp.shown(Slot::Image),
            ticked: self.ticked_files(),
            folder: self.browser.folder.clone(),
            look: self.batch_look(),
            threads: self.batch_threads(),
        }
    }

    /// Does what the panel asked.
    fn n2v_events(&mut self, events: Vec<Event>) {
        for e in events {
            match e {
                Event::SetBox { file, id, filter } => {
                    if self.layers.box_row(file, id).is_some() {
                        self.layers.set_box_def(file, id, Arc::new(FilterBox(filter)), &[]);
                    }
                }
                Event::UseModel { on, filter, set } => {
                    let done = match on {
                        Some((file, id)) => {
                            self.layers.set_box_def(file, id, Arc::new(FilterBox(filter)), &set);
                            true
                        }
                        None => self.use_model_filter(filter, &set),
                    };
                    let more = self.n2v.added(done);
                    self.n2v_events(more);
                }
                Event::OpenBatch => self.open_batch(),
                Event::Status(text) => self.undone = Some((text, Instant::now())),
            }
        }
    }

    pub(crate) fn open_n2v(&mut self) {
        self.n2v.open_for(None);
    }

    /// Once a frame: acts on the buttons of Noise2Void rows and boxes.
    pub(crate) fn n2v_box_step(&mut self) {
        let ctx = self.ctx.clone();
        let parts = self.n2v_parts();
        let events = self.n2v.box_step(&Around::of(&ctx, parts, &self.layers));
        self.n2v_events(events);
    }

    /// The view, in the image area.
    pub(crate) fn n2v_view(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let parts = self.n2v_parts();
        let events = self.n2v.step(&Around::of(&ctx, parts, &self.layers));
        self.n2v_events(events);
        let parts = self.n2v_parts();
        self.n2v.show(ui, &Around::of(&ctx, parts, &self.layers));
    }

    /// The Each on its own window, when it is open.
    pub(crate) fn n2v_each_window(&mut self, ctx: &egui::Context) {
        self.n2v.poll_each();
        if self.n2v.each.show {
            let parts = self.n2v_parts();
            self.n2v.each_window(&Around::of(ctx, parts, &self.layers));
        }
    }

    /// The add-on's section in Settings.
    pub(crate) fn n2v_addon_section(&mut self, ui: &mut egui::Ui) {
        self.n2v.addon_section(ui, self.pal);
    }
}
