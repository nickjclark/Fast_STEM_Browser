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
mod tests {
    use super::super::asking::Source;
    use super::*;
    use fsb_engine::graph::{DataKind, FileId, FileSpec, Graph, InRef, Mix, Node, OutRef};
    use fsb_engine::filters::{ImageInfo, Layer, Plane, Value};
    use std::sync::Arc;

    fn info() -> ImageInfo {
        ImageInfo { w: 4, h: 4, channels: vec!["A".into(), "B".into()], ..Default::default() }
    }

    /// A panel with an image on screen, as the file `x.emd`.
    fn panel() -> LayerPanel {
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        p.know_channels(1, &info().channels);
        p.source = Some(Arc::new(Source { id: (1, 0, 0), version: 0, info: info(), plane: Plane::new(4, 4, vec![0.0; 16]), path: PathBuf::from("x.emd"), frames: 1 }));
        p
    }

    /// Through text, as on disk.
    fn on_disk(j: &Json) -> Json {
        serde_json::from_str(&j.to_string()).unwrap()
    }

    fn said(p: &LayerPanel) -> Vec<(&'static str, String, bool)> {
        p.as_layers((1, 0)).iter().map(|l| (l.filter.id(), format!("{:?}", l.params), l.on)).collect()
    }

    /// A panel whose image has a Noise2Void filter holding `model`.
    fn with_model(model: Option<std::sync::Arc<fsb_engine::n2v::filter::Model>>) -> LayerPanel {
        use fsb_engine::n2v::filter::Noise2Void;
        let mut p = panel();
        let mut l = Layer::new(p.reg.get("noise2void").unwrap(), &info());
        l.filter = Arc::new(model.map_or_else(Noise2Void::default, Noise2Void::with));
        p.add_row((1, 0), l);
        p
    }

    fn model_saved_in(dir: &Path, name: &str, steps: u64) -> (std::sync::Arc<fsb_engine::n2v::filter::Model>, PathBuf) {
        let meta = json!({"steps_done": steps});
        let bytes = fsb_engine::n2v::stand_in::model_file(&meta);
        let path = dir.join(format!("{name}.safetensors"));
        std::fs::write(&path, &bytes).unwrap();
        (fsb_engine::n2v::filter::Model::new("trained on x.emd".into(), bytes, meta), path)
    }

    fn model_line(p: &LayerPanel) -> (String, Option<Json>) {
        let l = p.as_layers((1, 0)).remove(0);
        (l.filter.summary(&l.params, &info()), l.filter.model_ref())
    }

    #[test]
    fn a_noise2void_model_comes_back_from_its_file_with_the_same_fingerprint() {
        let d = std::env::temp_dir().join(format!("stem_saved_model_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let (m, path) = model_saved_in(&d, "HAADF_n2v", 400);
        fsb_engine::n2v::filter::set_file(m.uid, path.clone());
        let p = with_model(Some(m.clone()));
        let print = p.recipe(1).unwrap().fingerprint();
        let raw = on_disk(&p.saved_json());
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        assert!(q.put_back(1, &raw, &info().channels));
        assert_eq!(q.recipe(1).unwrap().fingerprint(), print);
        q.source = p.source.clone();
        let (line, r) = model_line(&q);
        assert_eq!(line, "HAADF_n2v · 400 steps");
        assert_eq!(r.unwrap()["path"], json!(path.to_string_lossy()));
        // The file gone: the filter says so, and a record written again names the same file.
        std::fs::remove_file(&path).unwrap();
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        assert!(q.put_back(1, &raw, &info().channels));
        q.source = p.source.clone();
        let (line, r) = model_line(&q);
        assert_eq!(line, "Model file not found");
        assert_eq!(r.as_ref().unwrap()["path"], json!(path.to_string_lossy()));
        let again = on_disk(&q.saved_json());
        let mut q2 = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        assert!(q2.put_back(1, &again, &info().channels));
        q2.source = p.source.clone();
        assert_eq!(model_line(&q2).1, r);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_model_never_saved_comes_back_saying_so_and_keeps_saying_it() {
        let m = fsb_engine::n2v::filter::Model::new("trained on x.emd".into(), fsb_engine::n2v::stand_in::model_file(&json!({"steps_done": 9, "never": "saved"})), json!({"steps_done": 9}));
        let p = with_model(Some(m));
        let raw = on_disk(&p.saved_json());
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        assert!(q.put_back(1, &raw, &info().channels));
        q.source = p.source.clone();
        assert_eq!(model_line(&q).0, "Model not saved");
        let again = on_disk(&q.saved_json());
        // The same reference but for the number, which only a model has.
        let mut was = raw["recipe"]["boxes"][1]["model"].clone();
        was.as_object_mut().unwrap().remove("id");
        assert_eq!(again["recipe"]["boxes"][1]["model"], was);
    }

    #[test]
    fn a_record_of_the_earlier_form_still_reads() {
        let d = std::env::temp_dir().join(format!("stem_saved_copy_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let (m, path) = model_saved_in(&d, "copy", 12);
        let old = json!({"file": path.to_string_lossy(), "name": "run 3", "meta": m.meta});
        let back = model_from(&old).unwrap().model().unwrap();
        assert_eq!((back.name.as_str(), back.steps_done(), back.uid), ("run 3", 12, m.uid));
        // Its copy gone: no model, as before.
        std::fs::remove_dir_all(&d).unwrap();
        assert!(model_from(&old).is_none());
    }

    #[test]
    fn lines_come_back_as_saved() {
        let mut p = panel();
        let mut a = Layer::new(p.reg.get("patch_pca").unwrap(), &info());
        a.params[1] = Value::Num(9.0);
        a.on = false;
        p.add_row((1, 0), a);
        p.add_row((1, 0), Layer::new(p.reg.get("gaussian").unwrap(), &info()));
        let raw = on_disk(&p.saved_json());
        assert_eq!(raw["file"], json!("x.emd"));
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        q.wait_for(&raw);
        let w = q.book.waiting.take().unwrap();
        assert_eq!(w.file, PathBuf::from("x.emd"));
        assert!(q.put_back(1, &w.raw, &info().channels));
        q.source = p.source.clone();
        assert_eq!(said(&q), said(&p));
        assert_eq!(said(&q)[0].0, "patch_pca");
        assert!(!said(&q)[0].2);
    }

    #[test]
    fn a_graph_with_a_mix_and_a_second_file_comes_back() {
        let mut p = panel();
        let (mut g, f) = Graph::of_file(FileSpec::Follow);
        let other = Node::new(What::File(FileSpec::Fixed(FileId { key: 4, path: PathBuf::from("no_such_file_b.emd"), version: 2 })), Vec::new());
        let o = other.id;
        g.add(other);
        let mix = {
            let def = Boxes::builtin().get("mix").unwrap();
            let v = def.params(&[]).into_iter().map(|d| d.default).collect();
            Node::new(What::Box(def), v)
        };
        let m = mix.id;
        g.add(mix);
        let to = InRef { node: m, input: Mix::IN };
        g.connect(OutRef::new(f, "A"), DataKind::Image, to).unwrap();
        g.connect(OutRef::new(o, "B"), DataKind::Image, to).unwrap();
        g.set_wire(to, 1, vec![Value::Num(3.0), Value::Choice(1), Value::Num(0.25), Value::Num(f64::NAN)]);
        let mut r = Recipe::new(g);
        r.show(Some(OutRef::new(m, Mix::RESULT)));
        let print = r.fingerprint();
        p.book.recipes.insert(1, r);
        assert!(p.is_graph(1));
        let raw = on_disk(&p.saved_json());
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        assert!(q.put_back(1, &raw, &info().channels));
        assert!(q.is_graph(1));
        let back = q.recipe(1).unwrap();
        assert_eq!(back.fingerprint(), print);
        // The second file has gone: its box is still there, and its wire.
        assert!(back.graph().nodes().iter().any(|n| matches!(&n.what, What::File(FileSpec::Fixed(f)) if f.path == PathBuf::from("no_such_file_b.emd"))));
        assert!(back.graph().wires().iter().any(|w| w.from.output == "B"));
        assert!(back.shown().is_some());
    }

    #[test]
    fn another_builds_record_and_the_old_list_are_not_read() {
        let mut p = panel();
        p.add_row((1, 0), Layer::new(p.reg.get("gaussian").unwrap(), &info()));
        let raw = on_disk(&p.saved_json());
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        q.wait_for(&raw);
        assert!(q.book.waiting.is_some());
        let mut other = raw.clone();
        other["build"] = json!("another-build");
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        q.wait_for(&other);
        assert!(q.book.waiting.is_none());
        other["build"] = Json::Null;
        q.wait_for(&other);
        assert!(q.book.waiting.is_none());
        // A list as an earlier build wrote it: no filters, whatever the build.
        let old = json!({ "build": build_stamp(), "file": "x.emd", "layers": [{ "filter": "gaussian", "on": true, "settings": [1.0] }] });
        assert!(recipe_from(&old).is_none());
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        assert!(!q.put_back(1, &old, &info().channels));
        assert!(q.recipe(1).is_none());
    }

    #[test]
    fn a_setting_that_no_longer_fits_means_no_filters_at_all() {
        let mut p = panel();
        p.add_row((1, 0), Layer::new(p.reg.get("gaussian").unwrap(), &info()));
        p.add_row((1, 0), Layer::new(p.reg.get("median").unwrap(), &info()));
        let raw = on_disk(&p.saved_json());
        let mut gone = raw.clone();
        let boxes = gone["recipe"]["boxes"].as_array_mut().unwrap();
        let at = boxes.iter().position(|b| b["id"] == json!("median")).unwrap();
        boxes[at]["id"] = json!("no_such_filter");
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        assert!(!q.put_back(1, &gone, &info().channels));
        assert!(q.recipe(1).is_none());
        assert!(q.put_back(1, &raw, &info().channels));
    }

    #[test]
    fn a_file_with_no_filters_writes_nothing() {
        let mut p = panel();
        assert_eq!(p.saved_json(), Json::Null);
        p.begin_list((1, 0));
        assert_eq!(p.saved_json(), Json::Null);
    }
}
