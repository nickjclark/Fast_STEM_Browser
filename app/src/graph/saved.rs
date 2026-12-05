//! The recipe of the image on screen (its lines or its graph, with the boxes' places and any second
//! file), kept with the other settings while "Remember my folders and settings" is on, and put back
//! on that image at the next start. Only the build that saved it puts it back: another build's
//! boxes may take other settings. Anything that doesn't fit what the boxes take now means no
//! filters at all, never some of them.

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use fsb_engine::graph::{Boxes, Hooks, Load, MadeOn, OldList, Recipe, What};
use serde_json::json;

use super::LayerPanel;

type Json = serde_json::Value;

/// Changes whenever the program is rebuilt: the size and time of its own file.
pub(crate) fn build_stamp() -> Option<String> {
    let m = std::env::current_exe().ok()?.metadata().ok()?;
    let t = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some(format!("{}-{}", m.len(), t.as_nanos()))
}

/// A recipe waiting for its image to come on screen.
pub(crate) struct Waiting {
    pub file: PathBuf,
    /// As saved, to write back unchanged until it is put back.
    pub raw: Json,
}

/// The Noise2Void filter a model's reference names (`Filter::model_ref`): with the model read from
/// its file, or saying why there is none. A reference an earlier build wrote (the model's own copy
/// in a folder beside the settings) is read as it was.
pub(crate) fn model_from(j: &Json) -> Option<std::sync::Arc<dyn fsb_engine::filters::Filter>> {
    use fsb_engine::n2v::filter::{Lost, Model, Noise2Void, set_file};
    if let Some(copy) = j["file"].as_str() {
        let model = Model::new(j["name"].as_str()?.to_string(), std::fs::read(copy).ok()?, j["meta"].clone());
        return Some(std::sync::Arc::new(Noise2Void::with(model)));
    }
    let name = j["name"].as_str().unwrap_or("model").to_string();
    let Some(path) = j["path"].as_str().map(PathBuf::from) else { return Some(std::sync::Arc::new(Noise2Void::without(Lost::NotSaved { name }))) };
    let read = std::fs::read(&path).ok().and_then(|bytes| fsb_engine::n2v::model_meta(&bytes).map(|meta| (bytes, meta)));
    Some(std::sync::Arc::new(match read {
        Some((bytes, meta)) => {
            let model = Model::new(path.file_stem().map_or(name, |s| s.to_string_lossy().into_owned()), bytes, meta);
            set_file(model.uid, path);
            Noise2Void::with(model)
        }
        None => Noise2Void::without(Lost::NotFound { name, path }),
    }))
}

/// What the saved file holds: the file's whole recipe, with the build's stamp and the file it
/// belongs to. Null if the recipe has no filters.
pub(crate) fn recipe_json(file: &Path, r: &Recipe, build: Option<String>) -> Json {
    if !r.graph().nodes().iter().any(|n| matches!(n.what, What::Box(_))) {
        return Json::Null;
    }
    let hooks = Hooks { model_from: &model_from, list: None };
    json!({ "build": build, "file": file.to_string_lossy(), "recipe": r.to_json(&hooks) })
}

/// The recipe `recipe_json` kept, or `None` if any of it doesn't fit what the boxes take now.
pub(crate) fn recipe_from(raw: &Json) -> Option<Recipe> {
    let hooks = Hooks { model_from: &model_from, list: None };
    Recipe::from_json(&raw["recipe"], &Boxes::builtin(), &hooks).ok()
}

/// A filters file: the file's whole recipe and the file it was made on. A Noise2Void box's model is
/// named by its reference (`Filter::model_ref`), as the remembered filters name it.
pub(crate) fn filters_json(r: &Recipe, made_on: Option<&MadeOn>) -> Json {
    let hooks = Hooks { model_from: &model_from, list: None };
    r.to_filters_json(&hooks, fsb_save::software(), made_on)
}

/// The filters in a filters file's text, or why it is refused. A list of filters from a saved file
/// is read as a line on the channel `channel` of an image of `info`. A second file or model is
/// looked for where `places` says (the filters file's folder, the image on screen's folder).
pub(crate) fn filters_from(text: &str, info: &fsb_engine::filters::ImageInfo, channel: &str, places: (Option<&Path>, Option<&Path>)) -> Result<Recipe, Load> {
    let mut raw: Json = serde_json::from_str(text).map_err(|_| Load::NotFilters)?;
    super::places::found(&mut raw, places.0, places.1);
    let reg = fsb_engine::filters::Registry::builtin();
    let hooks = Hooks { model_from: &model_from, list: Some(OldList { reg: &reg, info, channel }) };
    Recipe::from_json(&raw, &Boxes::builtin(), &hooks)
}

impl LayerPanel {
    /// What to save: the recipe of the image on screen, or the saved one still waiting for its image.
    pub(crate) fn saved_json(&self) -> Json {
        if let Some(w) = &self.book.waiting {
            return w.raw.clone();
        }
        let Some(src) = self.source.as_ref() else { return Json::Null };
        self.book.recipes.get(&src.id.0).map_or(Json::Null, |r| recipe_json(&src.path, r, build_stamp()))
    }

    /// Filters saved last time, to put back when their image comes on screen. Ignored unless this
    /// is the build that saved them.
    pub(crate) fn wait_for(&mut self, raw: &Json) {
        let same_build = build_stamp().is_some_and(|b| raw["build"].as_str() == Some(b.as_str()));
        if let (true, Some(file)) = (same_build, raw["file"].as_str()) {
            self.book.waiting = Some(Waiting { file: PathBuf::from(file), raw: raw.clone() });
        }
    }

    /// Gives `file` the saved recipe, fitted to its channels, as the recipe it had on arriving.
    /// False if it doesn't fit: the file then has none of it.
    pub(crate) fn put_back(&mut self, file: u64, raw: &Json, channels: &[String]) -> bool {
        let Some(recipe) = recipe_from(raw) else { return false };
        for n in recipe.graph().nodes().iter().filter(|n| n.on) {
            if matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.slow())) {
                self.runs.slow_want.insert(n.id);
            }
        }
        self.book.recipes.insert(file, recipe);
        self.know_channels(file, channels);
        self.link.dirty = true;
        true
    }
}

#[cfg(test)]
#[path = "saved_tests.rs"]
mod tests;
