//! Filters › Save filters… and Load filters…: the filters of the file on screen written to a file of
//! the user's, and read from one onto the file on screen in the place of what it has. The reading
//! is done on a thread; what it brings is written to the file's filters on the frame after the
//! file's own state was taken for Undo, so that one Undo brings back what was there.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fsb_engine::graph::{Boxes, FileId, Hooks, Load, OldList, Recipe, What};
use fsb_engine::n2v::filter::{Model, file_of};
use fsb_engine::layers::ImageInfo;
use fsb_engine::loader::Loaded;
use fsb_engine::task::{Poll, Task};

use crate::App;
use crate::filters::places;
use crate::filters::saved::{filters_from, filters_json, model_from};
use crate::jobs;

/// What saving gives: the name of the file written and how many model files were written with it, or why it could not be.
type Saved = Option<Result<(PathBuf, usize), String>>;
/// What reading gives: the name of the file read and its filters, or the words for why not.
type Read = Option<Result<(PathBuf, Recipe), String>>;

/// Where saving and loading filters have got to.
#[derive(Default)]
pub(crate) struct FiltersIo {
    saving: Option<Task<Saved>>,
    reading: Option<Task<Read>>,
    /// Read, and waiting for the file's own state to be taken for Undo.
    arrived: Option<(PathBuf, Recipe)>,
    /// A file chosen from Recent filters, to be read on the next step.
    pub(crate) asked: Option<PathBuf>,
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

/// The filters in a file of filters or in an image saved by the program, onto the channel
/// `channel_name` (key `channel`) of an image of `info`: of an image with several, the one made from
/// the channel of that name, else the first. A second file or model is looked for beside the filters
/// file, at its full path, and by name in `image_dir`.
fn filters_in(path: &Path, info: &ImageInfo, channel: &str, channel_name: &str, image_dir: Option<&Path>) -> Result<Recipe, String> {
    let saved = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("hspy"));
    if !saved {
        let text = std::fs::read_to_string(path).map_err(|_| said(&Load::NotFilters))?;
        return filters_from(&text, info, channel, (path.parent(), image_dir)).map_err(|e| said(&e));
    }
    let records = fsb_save::read_filter_records(path).map_err(|_| said(&Load::NotFilters))?;
    let record = records.iter().find(|r| r.title == channel_name).or(records.first()).ok_or("No filters in this file")?;
    let reg = fsb_engine::layers::Registry::builtin();
    let mut record = record.record.clone();
    places::found(&mut record, None, image_dir);
    // A model the record names is read from its file, as for remembered filters.
    let hooks = Hooks { model_from: &model_from, list: Some(OldList { reg: &reg, info, channel }) };
    Recipe::from_json(&record, &Boxes::builtin(), &hooks).map_err(|e| said(&e))
}

/// Why a filters file was not read, in the words the status line has.
fn said(e: &Load) -> String {
    e.to_string()
}

/// The boxes whose Noise2Void model has no file yet, by their place in the record's boxes.
fn unsaved_models(r: &Recipe) -> Vec<(usize, Arc<Model>)> {
    let nodes = r.graph().nodes().iter().enumerate();
    nodes.filter_map(|(i, n)| match &n.what {
        What::Box(d) => d.as_filter().and_then(|f| f.model()).filter(|m| file_of(m.uid).is_none()).map(|m| (i, m)),
        _ => None,
    }).collect()
}

/// Writes a filters file: the record with where each second file and model is, and the models that
/// had no file beside it. How many model files were written for it.
fn write_filters(mut json: serde_json::Value, path: &Path, unsaved: &[(usize, Arc<Model>)]) -> Result<usize, String> {
    let models = places::write_models(&mut json, path, unsaved)?;
    places::add_beside(&mut json, path.parent().unwrap_or(Path::new(".")));
    let text = serde_json::to_string_pretty(&json).unwrap_or_default() + "
";
    // Written beside it and moved into place, so that a full disk never leaves part of a file where a good one was.
    fsb_save::safe::write_atomic(path, fsb_save::IfExists::Replace, |w| {
        w.write_all(text.as_bytes())?;
        Ok(())
    })
    .map(|_| models)
    .map_err(|e| e.to_string())
}

impl App {
    /// The image on screen, once it is the one selected.
    fn on_screen(&self) -> Option<Arc<Loaded>> {
        self.shown.clone().filter(|s| s.channel == self.channel && self.sel_entry().is_some_and(|e| e.key == s.key))
    }

    fn say(&mut self, text: String) {
        self.undone = Some((text, Instant::now()));
    }

    /// A filters file saved or loaded is the newest of Recent filters (with Remember on).
    fn remember_filters_file(&mut self, path: &Path) {
        if self.prefs.remember {
            self.keep_recent_filters(path);
        }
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
        let json = filters_json(r, made_on.as_ref());
        // The models that have no file yet: written beside the filters file.
        let unsaved = unsaved_models(r);
        let stem = s.path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
        let mut d = rfd::AsyncFileDialog::new().set_file_name(format!("{stem} filters.json")).add_filter("Filters", &["json"]);
        if let Some(dir) = s.path.parent() {
            d = d.set_directory(dir);
        }
        self.filters_io.saving = Some(jobs::ask_then(&self.ctx, d.save_file(), move |path, _| {
            let path = path?;
            let path = if path.extension().is_none() { path.with_extension("json") } else { path };
            Some(write_filters(json, &path, &unsaved).map(|models| (path.clone(), models)))
        }));
    }

    /// Asks which file, then reads its filters.
    pub(crate) fn load_filters(&mut self) {
        let Some(s) = self.on_screen() else { return };
        let d = rfd::AsyncFileDialog::new().add_filter("Filters", &["json", "hspy"]);
        let d = match s.path.parent() {
            Some(dir) => d.set_directory(dir),
            None => d,
        };
        let (info, channel, name) = self.channel_of(&s);
        let image_dir = s.path.parent().map(Path::to_path_buf);
        self.filters_io.reading = Some(jobs::ask_then(&self.ctx, d.pick_file(), move |path, _| {
            let path = path?;
            Some(filters_in(&path, &info, &channel, &name, image_dir.as_deref()).map(|r| (path, r)))
        }));
    }

    /// Reads the filters of a file named, without asking.
    fn load_filters_from(&mut self, path: PathBuf) {
        let Some(s) = self.on_screen() else { return };
        let (info, channel, name) = self.channel_of(&s);
        let image_dir = s.path.parent().map(Path::to_path_buf);
        self.filters_io.reading = Some(Task::spawn(crate::repaint(&self.ctx), move |_| Some(filters_in(&path, &info, &channel, &name, image_dir.as_deref()).map(|r| (path, r)))));
    }

    /// The image on screen's information, its channel's key and its channel's name.
    fn channel_of(&self, s: &Loaded) -> (ImageInfo, String, String) {
        let info = ImageInfo::of(s);
        let channel = fsb_engine::graph::keys_for(&info.channels, s.channel + 1).get(s.channel).cloned().unwrap_or_default();
        let name = info.channels.get(s.channel).cloned().unwrap_or_default();
        (info, channel, name)
    }

    /// Once a frame, after the frame's step of Undo: takes in what the dialogs and the thread
    /// brought, and puts loaded filters on the file once its state has been taken.
    pub(crate) fn filters_file_step(&mut self) {
        match finished(&mut self.filters_io.saving) {
            Some(Some(Ok((path, models)))) => {
                self.remember_filters_file(&path);
                let models = match models {
                    0 => String::new(),
                    1 => " and 1 model".to_string(),
                    n => format!(" and {n} models"),
                };
                self.say(format!("Saved {}{models}", name_of(&path)));
            }
            Some(Some(Err(e))) => self.say(e),
            _ => {}
        }
        match finished(&mut self.filters_io.reading) {
            Some(Some(Ok(got))) => self.filters_io.arrived = Some(got),
            Some(Some(Err(e))) => self.say(e),
            _ => {}
        }
        if self.filters_io.reading.is_none() && self.filters_io.arrived.is_none() && self.can_load_filters() {
            if let Some(path) = self.filters_io.asked.take() {
                self.load_filters_from(path);
            }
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
        let Some((path, recipe)) = self.filters_io.arrived.take() else { return };
        let name = name_of(&path);
        let file = FileId { key: s.key, path: s.path.clone(), version: s.version };
        let parked = self.layers.follow.parked_boxes();
        match self.layers.load_filters(recipe, &file, &ImageInfo::of(&s), s.nframes, &parked) {
            Ok(off) => {
                self.layers.follow.loaded_graph(s.key, &off);
                self.remember_filters_file(&path);
                self.say(format!("Filters from {name}"));
            }
            Err(e) => self.say(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use fsb_engine::graph::{Graph, FileSpec, What};
    use fsb_engine::layers::{Layer, Registry};
    use fsb_save::{Hdf5Options, Job, Signal};

    use super::*;

    fn info() -> ImageInfo {
        ImageInfo { w: 8, h: 6, scale: Some(0.5), unit: "nm".into(), channels: vec!["HAADF".into(), "DF".into()], ..Default::default() }
    }

    fn the_filters(r: &Recipe) -> Vec<String> {
        r.graph().nodes().iter().filter_map(|n| match &n.what {
            What::Box(d) => Some(d.id().to_string()),
            _ => None,
        }).collect()
    }

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fsb_filters_file_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_model_with_no_file_is_written_beside_the_filters_and_found_again_when_they_move_together() {
        use fsb_engine::n2v::filter::Noise2Void;
        let d = folder("model");
        let (from, to) = (d.join("a"), d.join("b"));
        std::fs::create_dir_all(&from).unwrap();
        let meta = serde_json::json!({"steps_done": 7});
        let model = Model::new("trained on x.emd".into(), fsb_engine::n2v::stand_in::model_file(&meta), meta);
        let reg = Registry::builtin();
        let mut layer = Layer::new(reg.get("noise2void").unwrap(), &info());
        layer.filter = Arc::new(Noise2Void::with(model.clone()));
        let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer]);
        let mut r = Recipe::new(g);
        r.show(Some(end));
        let unsaved = unsaved_models(&r);
        assert_eq!(unsaved.len(), 1);
        let written = write_filters(filters_json(&r, None), &from.join("x filters.json"), &unsaved).unwrap();
        assert_eq!(written, 1);
        assert!(from.join("x filters model 1.safetensors").is_file());
        // It has a file now, and is not written again.
        assert!(unsaved_models(&r).is_empty());
        // The folder moved with both files in it: the model is read from its new place.
        std::fs::rename(&from, &to).unwrap();
        let back = filters_in(&to.join("x filters.json"), &info(), "HAADF", "HAADF", None).unwrap();
        let box_model = |r: &Recipe| r.graph().nodes().iter().find_map(|n| match &n.what {
            What::Box(d) => d.as_filter().map(|f| (f.model().map(|m| m.uid), f.file_lost())),
            _ => None,
        });
        assert_eq!(box_model(&back), Some((Some(model.uid), false)));
        // The model's file gone: the box says so.
        std::fs::remove_file(to.join("x filters model 1.safetensors")).unwrap();
        let lost = filters_in(&to.join("x filters.json"), &info(), "HAADF", "HAADF", None).unwrap();
        assert_eq!(box_model(&lost), Some((None, true)));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_filters_of_a_saved_image_go_onto_another_image_by_the_channel_s_name() {
        let d = folder("hspy");
        let reg = Registry::builtin();
        let line = |id: &str| [Layer::new(reg.get(id).unwrap(), &info())];
        let pixels = vec![1.0f32; 48];
        // HAADF was saved with a plain line of filters, DF with a graph.
        let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &line("gaussian"));
        let mut a = Signal::image("HAADF", 6, 8, &pixels);
        a.recipe = Some(fsb_engine::export::recipe_of(&g, &end, &info()).unwrap());
        let (g, end) = Graph::of_list(FileSpec::Follow, "DF", &line("median"));
        let mut b = Signal::image("DF", 6, 8, &pixels);
        let mut graph = Recipe::new(g.behind(&end));
        graph.show(Some(end));
        b.graph = Some(graph.to_json(&Hooks::plain()));
        let path = d.join("saved.hspy");
        fsb_save::save_hdf5(&path, &[a, b], &Hdf5Options::default(), &Job::new()).unwrap();
        let on = |channel: &str, name: &str| filters_in(&path, &info(), channel, name, None).unwrap();
        // The one whose title is the channel on screen's name, as a line on that channel or as the graph.
        let got = on("HAADF", "HAADF");
        assert_eq!(the_filters(&got), ["gaussian"]);
        assert!(got.graph().nodes().iter().any(|n| matches!(n.what, What::File(FileSpec::Follow))));
        assert_eq!(the_filters(&on("DF", "DF")), ["median"]);
        // A name it has not got: the first.
        assert_eq!(the_filters(&on("HAADF", "Other")), ["gaussian"]);
        // An image saved with no filters, and a file that is not an image of ours.
        let plain = d.join("plain.hspy");
        fsb_save::save_hdf5(&plain, &[Signal::image("HAADF", 6, 8, &pixels)], &Hdf5Options::default(), &Job::new()).unwrap();
        assert_eq!(filters_in(&plain, &info(), "HAADF", "HAADF", None).err().unwrap(), "No filters in this file");
        let junk = d.join("junk.hspy");
        std::fs::write(&junk, "not hdf5").unwrap();
        assert_eq!(filters_in(&junk, &info(), "HAADF", "HAADF", None).err().unwrap(), "Not a filters file");
        let _ = std::fs::remove_dir_all(&d);
    }
}
