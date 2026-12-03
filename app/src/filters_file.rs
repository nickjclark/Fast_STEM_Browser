//! Filters › Save filters… and Load filters…: the filters of the file on screen written to a file of
//! the user's, and read from one onto the file on screen in the place of what it has. The reading
//! is done on a thread; what it brings is written to the file's filters on the frame after the
//! file's own state was taken for Undo, so that one Undo brings back what was there.

use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use fsb_engine::graph::{FileId, Load, Recipe};
use fsb_engine::layers::ImageInfo;
use fsb_engine::loader::Loaded;
use fsb_engine::task::{Poll, Task};

use crate::App;
use crate::filters::saved::{filters_from, filters_text};
use crate::jobs;

/// What saving gives: the name of the file written, or why it could not be.
type Saved = Option<Result<String, String>>;
/// What reading gives: the name of the file read and its filters, or the words for why not.
type Read = Option<Result<(String, Recipe), String>>;

/// Where saving and loading filters have got to.
#[derive(Default)]
pub(crate) struct FiltersIo {
    saving: Option<Task<Saved>>,
    reading: Option<Task<Read>>,
    /// Read, and waiting for the file's own state to be taken for Undo.
    arrived: Option<(String, Recipe)>,
}

/// The result of a task that has ended, once.
fn finished<T>(slot: &mut Option<Task<T>>) -> Option<T> {
    match slot.as_mut()?.poll() {
        Poll::Done(v) => {
            *slot = None;
            Some(v)
        }
        Poll::Lost => {
            *slot = None;
            None
        }
        Poll::Running => None,
    }
}

fn name_of(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Why a filters file was not read, in the words the status line has.
fn said(e: &Load) -> String {
    e.to_string()
}

impl App {
    /// The image on screen, once it is the one selected.
    fn on_screen(&self) -> Option<Arc<Loaded>> {
        self.shown.clone().filter(|s| s.channel == self.channel && self.sel_entry().is_some_and(|e| e.key == s.key))
    }

    fn say(&mut self, text: String) {
        self.undone = Some((text, Instant::now()));
    }

    /// Save filters… can be asked: the file on screen has filters.
    pub(crate) fn can_save_filters(&self) -> bool {
        self.filters_io.saving.is_none() && self.on_screen().is_some_and(|s| self.layers.has_filters(s.key))
    }

    /// Load filters… can be asked: there is a file on screen to put them on.
    pub(crate) fn can_load_filters(&self) -> bool {
        self.filters_io.reading.is_none() && self.filters_io.arrived.is_none() && self.on_screen().is_some()
    }

    /// Asks where, then writes the whole of the file's filters there.
    pub(crate) fn save_filters(&mut self) {
        let Some(s) = self.on_screen() else { return };
        let Some(r) = self.layers.recipe(s.key).filter(|_| self.layers.has_filters(s.key)) else { return };
        let file = FileId { key: s.key, path: s.path.clone(), version: s.version };
        let made_on = self.layers.made_on(&file, &name_of(&s.path), &ImageInfo::of(&s), s.nframes);
        let text = filters_text(r, made_on.as_ref());
        let stem = s.path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
        let mut d = rfd::AsyncFileDialog::new().set_file_name(format!("{stem} filters.json")).add_filter("Filters", &["json"]);
        if let Some(dir) = s.path.parent() {
            d = d.set_directory(dir);
        }
        self.filters_io.saving = Some(jobs::ask_then(&self.ctx, d.save_file(), move |path, _| {
            let path = path?;
            let path = if path.extension().is_none() { path.with_extension("json") } else { path };
            // Written beside it and moved into place, so that a full disk never leaves part of a file where a good one was.
            Some(
                fsb_save::safe::write_atomic(&path, fsb_save::IfExists::Replace, |w| {
                    w.write_all(text.as_bytes())?;
                    Ok(())
                })
                .map(|_| name_of(&path))
                .map_err(|e| e.to_string()),
            )
        }));
    }

    /// Asks which file, then reads its filters.
    pub(crate) fn load_filters(&mut self) {
        let Some(s) = self.on_screen() else { return };
        let info = ImageInfo::of(&s);
        let channel = fsb_engine::graph::keys_for(&info.channels, s.channel + 1).get(s.channel).cloned().unwrap_or_default();
        let d = rfd::AsyncFileDialog::new().add_filter("Filters", &["json"]);
        let d = match s.path.parent() {
            Some(dir) => d.set_directory(dir),
            None => d,
        };
        self.filters_io.reading = Some(jobs::ask_then(&self.ctx, d.pick_file(), move |path, _| {
            let path = path?;
            let text = match std::fs::read_to_string(&path) {
                Ok(t) => t,
                Err(_) => return Some(Err(said(&Load::NotFilters))),
            };
            Some(filters_from(&text, &info, &channel).map(|r| (name_of(&path), r)).map_err(|e| said(&e)))
        }));
    }

    /// Once a frame, after the frame's step of Undo: takes in what the dialogs and the thread
    /// brought, and puts loaded filters on the file once its state has been taken.
    pub(crate) fn filters_file_step(&mut self) {
        match finished(&mut self.filters_io.saving) {
            Some(Some(Ok(name))) => self.say(format!("Saved {name}")),
            Some(Some(Err(e))) => self.say(e),
            _ => {}
        }
        match finished(&mut self.filters_io.reading) {
            Some(Some(Ok(got))) => self.filters_io.arrived = Some(got),
            Some(Some(Err(e))) => self.say(e),
            _ => {}
        }
        if self.filters_io.arrived.is_none() {
            return;
        }
        let Some(s) = self.on_screen() else { return };
        // Until the file's own state is taken, a change written would become that state.
        if !self.history.has_state((s.key, s.channel), self.layers.graph_history(s.key)) {
            self.ctx.request_repaint();
            return;
        }
        let Some((name, recipe)) = self.filters_io.arrived.take() else { return };
        let file = FileId { key: s.key, path: s.path.clone(), version: s.version };
        let parked = self.layers.follow.parked_boxes();
        match self.layers.load_filters(recipe, &file, &ImageInfo::of(&s), s.nframes, &parked) {
            Ok(off) => {
                self.layers.follow.loaded_graph(s.key, &off);
                self.say(format!("Filters from {name}"));
            }
            Err(e) => self.say(e),
        }
    }
}
