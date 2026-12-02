//! The layers of the image on screen, kept with the other settings while "Remember my folders and
//! settings" is on, and put back on that image at the next start. Only the build that saved them
//! puts them back: another build's filters may take other settings. Anything that doesn't fit
//! what the filters take now means no layers at all, never some of them.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use fsb_engine::layers::{Filter, ImageInfo, Kind, Layer, Registry, Value};
use serde_json::json;

use super::LayerPanel;

type Json = serde_json::Value;

/// Changes whenever the program is rebuilt: the size and time of its own file.
pub(crate) fn build_stamp() -> Option<String> {
    let m = std::env::current_exe().ok()?.metadata().ok()?;
    let t = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some(format!("{}-{}", m.len(), t.as_nanos()))
}

/// Layers waiting for their image to come on screen.
pub(crate) struct Waiting {
    pub file: PathBuf,
    /// As saved, to write back unchanged until they are put back.
    pub raw: Json,
}

fn value_json(v: &Value) -> Json {
    match v {
        Value::Num(x) if x.is_nan() => json!("auto"),
        Value::Num(x) => json!(x),
        Value::Choice(c) => json!({ "choice": c }),
        Value::Weights(w) => json!({ "weights": w }),
    }
}

/// A saved setting, if it is one the filter takes now.
fn value_from(j: &Json, kind: &Kind, default: &Value) -> Option<Value> {
    let v = match default {
        Value::Num(_) if j.as_str() == Some("auto") => Value::Num(f64::NAN),
        Value::Num(_) => Value::Num(j.as_f64()?),
        Value::Choice(_) => Value::Choice(usize::try_from(j["choice"].as_u64()?).ok()?),
        Value::Weights(d) => {
            let w: Vec<f64> = j["weights"].as_array()?.iter().map(|x| x.as_f64()).collect::<Option<_>>()?;
            // Picked points are any number; weights are one per channel.
            if !matches!(kind, Kind::Points) && w.len() != d.len() {
                return None;
            }
            Value::Weights(w)
        }
    };
    let fits = match (kind, &v) {
        (Kind::Num { min, max, .. } | Kind::Typed { min, max, .. }, Value::Num(x)) => (*min..=*max).contains(x),
        (Kind::Auto { min, max, .. }, Value::Num(x)) => x.is_nan() || (*min..=*max).contains(x),
        (Kind::Choice(names), Value::Choice(c)) => *c < names.len(),
        (Kind::Flags(names), Value::Choice(c)) => *c >> names.len() == 0,
        (Kind::Level, Value::Choice(_)) => true,
        (Kind::Weights | Kind::Points, Value::Weights(_)) => true,
        _ => false,
    };
    fits.then_some(v)
}

/// Where Noise2Void models kept with the remembered layers go: beside the settings file.
fn models_dir() -> Option<PathBuf> {
    Some(crate::prefs::settings_file()?.parent()?.join("n2v_models"))
}

/// A Noise2Void model kept with the layers (`layers_json`): its file and what it is. A filter
/// stack came back with its Noise2Void filter but not the model, and said "no model".
fn model_json(m: &fsb_engine::n2v::filter::Model, dir: Option<&Path>) -> Option<Json> {
    let dir = dir?;
    let file = dir.join(format!("{:016x}.n2v", fsb_engine::thumb::fnv(&[m.bytes.as_slice()])));
    if !file.is_file() {
        std::fs::create_dir_all(dir).ok()?;
        std::fs::write(&file, m.bytes.as_slice()).ok()?;
    }
    Some(json!({ "file": file.to_string_lossy(), "name": m.name, "meta": m.meta }))
}

/// The model `model_json` kept, as the filter that uses it.
fn model_from(j: &Json) -> Option<std::sync::Arc<dyn fsb_engine::layers::Filter>> {
    let bytes = std::fs::read(j["file"].as_str()?).ok()?;
    let model = fsb_engine::n2v::filter::Model::new(j["name"].as_str()?.to_string(), bytes, j["meta"].clone());
    Some(std::sync::Arc::new(fsb_engine::n2v::filter::Noise2Void::with(model)))
}

/// The saved layers, made for `info`, or `None` if any of them doesn't fit.
pub(crate) fn layers_from(raw: &Json, reg: &Registry, info: &ImageInfo) -> Option<Vec<Layer>> {
    let mut layers = layers_as_saved(raw, reg, info)?;
    // Strain (GPA) took its spots from a lattice in the list then.
    fsb_engine::layers::gpa::spots_from_old_lattice(&mut layers, info);
    Some(layers)
}

/// A filter by its id, or by an old id that stood for the same filter with the same settings.
fn filter_named(reg: &Registry, name: &str) -> Option<Arc<dyn Filter>> {
    reg.by_name(name).filter(|(_, renamed)| renamed.is_empty()).map(|(f, _)| f)
}

/// Each saved layer as it was saved, or `None` if any of them doesn't fit.
fn layers_as_saved(raw: &Json, reg: &Registry, info: &ImageInfo) -> Option<Vec<Layer>> {
    raw["layers"]
        .as_array()?
        .iter()
        .map(|l| {
            let filter = match l.get("model").filter(|m| !m.is_null()) {
                // A model that has gone: the filter comes back without it, as before.
                Some(m) => model_from(m).or_else(|| filter_named(reg, l["filter"].as_str()?))?,
                None => filter_named(reg, l["filter"].as_str()?)?,
            };
            let defs = filter.params(info);
            let saved = l["settings"].as_array()?;
            // A filter that has gained settings at its end since: the list has them at their defaults.
            if saved.len() > defs.len() || saved.len() + filter.added_settings() < defs.len() {
                return None;
            }
            let params = saved.iter().zip(&defs).map(|(j, d)| value_from(j, &d.kind, &d.default)).chain(defs[saved.len()..].iter().map(|d| Some(d.default.clone()))).collect::<Option<Vec<_>>>()?;
            let mut layer = Layer::new(filter.clone(), info);
            layer.params = params;
            filter.upgrade(&mut layer.params);
            layer.on = l["on"].as_bool()?;
            Some(layer)
        })
        .collect()
}

/// What `layers_from` reads, for these layers on this file.
pub(crate) fn layers_json(file: &Path, layers: &[Layer], build: Option<String>) -> Json {
    let dir = models_dir();
    let list: Vec<Json> = layers
        .iter()
        .map(|l| {
            let mut j = json!({ "filter": l.filter.id(), "on": l.on, "settings": l.params.iter().map(value_json).collect::<Vec<_>>() });
            if let Some(m) = l.filter.model().and_then(|m| model_json(&m, dir.as_deref())) {
                j["model"] = m;
            }
            j
        })
        .collect();
    json!({ "build": build, "file": file.to_string_lossy(), "layers": list })
}

impl LayerPanel {
    /// The layers to save: those of the image on screen, or the saved ones still waiting for it.
    /// A file whose filters are a graph writes nothing new: what was last written stays.
    pub(crate) fn saved_json(&self) -> Json {
        if let Some(w) = &self.waiting {
            return w.raw.clone();
        }
        let Some(src) = self.source.as_ref() else { return Json::Null };
        if self.is_graph(src.id.0) {
            return self.saved_last.borrow().clone();
        }
        // As layers: a "With" is saved as the level its wire comes from.
        let layers = self.as_layers((src.id.0, src.id.1));
        let json = if layers.is_empty() { Json::Null } else { layers_json(&src.path, &layers, build_stamp()) };
        *self.saved_last.borrow_mut() = json.clone();
        json
    }

    /// Layers saved last time, to put back when their image comes on screen. Ignored unless this
    /// is the build that saved them.
    pub(crate) fn wait_for(&mut self, raw: &Json) {
        let same_build = build_stamp().is_some_and(|b| raw["build"].as_str() == Some(b.as_str()));
        if let (true, Some(file)) = (same_build, raw["file"].as_str()) {
            *self.saved_last.borrow_mut() = raw.clone();
            self.waiting = Some(Waiting { file: PathBuf::from(file), raw: raw.clone() });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_strain_kept_before_it_picked_its_own_spots_takes_the_lattice_in_its_list() {
        use fsb_engine::lattice::LatticeKind;
        use fsb_engine::layers::{bragg, gpa};
        let reg = Registry::builtin();
        let info = ImageInfo { w: 64, h: 64, ..Default::default() };
        let mut b = Layer::new(reg.get("bragg").unwrap(), &info);
        b.params[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.05]], 1, true)]);
        let strain = Layer::new(reg.get("gpa").unwrap(), &info);
        let raw = layers_json(Path::new("a.dm4"), &[b, strain], None);
        let back = layers_from(&raw, &reg, &info).unwrap();
        assert_eq!(gpa::spots(&back[1].params), Some([[0.1, 0.0], [0.0, 0.05]]));
    }

    #[test]
    fn a_noise2void_model_comes_back_with_its_filter() {
        let d = std::env::temp_dir().join(format!("stem_saved_model_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let m = fsb_engine::n2v::filter::Model::new("run 3".into(), vec![1, 2, 3, 4], json!({"steps_done": 400}));
        let j = model_json(&m, Some(&d)).unwrap();
        let back = model_from(&j).unwrap().model().unwrap();
        assert_eq!((back.name.as_str(), back.bytes.as_slice(), back.steps_done()), ("run 3", &[1u8, 2, 3, 4][..], 400));
        // The file gone: nothing to bring back.
        let _ = std::fs::remove_dir_all(&d);
        assert!(model_from(&j).is_none());
    }

    #[test]
    fn layers_come_back_as_saved_or_not_at_all() {
        let reg = Registry::builtin();
        let info = ImageInfo { w: 64, h: 64, ..Default::default() };
        let mut a = Layer::new(reg.get("patch_pca").unwrap(), &info);
        a.params[1] = Value::Num(9.0);
        a.on = false;
        let b = Layer::new(reg.get(reg.filters[0].id()).unwrap(), &info);
        let raw = layers_json(Path::new("x.emd"), &[a.clone(), b.clone()], Some("s".into()));
        // Through text, as on disk.
        let raw: Json = serde_json::from_str(&raw.to_string()).unwrap();
        let back = layers_from(&raw, &reg, &info).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].filter.id(), "patch_pca");
        assert!(!back[0].on);
        for (x, y) in back[0].params.iter().zip(&a.params).chain(back[1].params.iter().zip(&b.params)) {
            match (x, y) {
                (Value::Num(p), Value::Num(q)) => assert!(p.to_bits() == q.to_bits()),
                _ => assert_eq!(x, y),
            }
        }
        // A filter that has gone, a setting more or fewer, or a value out of range: none at all.
        let mut gone = raw.clone();
        gone["layers"][1]["filter"] = json!("no_such_filter");
        assert!(layers_from(&gone, &reg, &info).is_none());
        let mut short = raw.clone();
        short["layers"][0]["settings"].as_array_mut().unwrap().pop();
        assert!(layers_from(&short, &reg, &info).is_none());
        let mut wide = raw.clone();
        wide["layers"][0]["settings"][1] = json!(1e9);
        assert!(layers_from(&wide, &reg, &info).is_none());
    }

    #[test]
    fn a_list_saved_before_the_fft_filter_had_its_output_comes_back_with_the_result() {
        let reg = Registry::builtin();
        let info = ImageInfo { w: 64, h: 64, ..Default::default() };
        let mut fft = Layer::new(reg.get("fft").unwrap(), &info);
        fft.params[0] = Value::Choice(1);
        let mut raw = layers_json(Path::new("x.emd"), &[fft.clone()], None);
        assert_eq!(raw["layers"][0]["settings"].as_array().unwrap().len(), 5);
        raw["layers"][0]["settings"].as_array_mut().unwrap().pop();
        let back = layers_from(&raw, &reg, &info).unwrap();
        assert_eq!(back[0].params, fft.params);
        assert_eq!(back[0].params[4], Value::Choice(0));
        // Two settings short, or one too many: not read.
        raw["layers"][0]["settings"].as_array_mut().unwrap().pop();
        assert!(layers_from(&raw, &reg, &info).is_none());
        let mut long = layers_json(Path::new("x.emd"), &[fft], None);
        long["layers"][0]["settings"].as_array_mut().unwrap().push(json!(0));
        assert!(layers_from(&long, &reg, &info).is_none());
    }

    #[test]
    fn a_list_saved_with_channel_mix_under_its_old_name_comes_back() {
        let reg = Registry::builtin();
        let info = ImageInfo { w: 64, h: 64, channels: vec!["A".into(), "B".into()], ..Default::default() };
        let mix = Layer::new(reg.get("channel_mix").unwrap(), &info);
        let mut raw = layers_json(Path::new("x.emd"), &[mix], None);
        assert_eq!(raw["layers"][0]["filter"], json!("channel_mix"));
        raw["layers"][0]["filter"] = json!("mix");
        let back = layers_from(&raw, &reg, &info).unwrap();
        assert_eq!(back[0].filter.id(), "channel_mix");
        // A name that stood for a setting of another filter is still refused.
        raw["layers"][0]["filter"] = json!("wiener");
        assert!(layers_from(&raw, &reg, &info).is_none());
    }

    #[test]
    fn a_file_with_a_graph_writes_nothing_new_and_what_was_last_written_stays() {
        use super::super::asking::Source;
        use fsb_engine::graph::{Maths, Node, What};
        use fsb_engine::layers::Plane;
        use std::sync::Arc;
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        let info = ImageInfo { w: 4, h: 4, channels: vec!["A".into()], ..Default::default() };
        p.know_channels(1, &info.channels);
        p.source = Some(Arc::new(Source { id: (1, 0, 0), version: 0, info: info.clone(), plane: Plane::new(4, 4, vec![0.0; 16]), path: PathBuf::from("x.emd"), frames: 1 }));
        // Lines: written as the list on screen.
        assert_eq!(p.saved_json(), Json::Null);
        p.add_row((1, 0), Layer::new(p.reg.get("gaussian").unwrap(), &info));
        let written = p.saved_json();
        assert_eq!(written["layers"][0]["filter"], json!("gaussian"));
        // A box with nothing wired in makes it a graph: the lines are not written again, and a
        // change to them does not change what was written.
        let loose = Node::new(What::Box(Arc::new(Maths)), vec![fsb_engine::layers::Value::Choice(0)]);
        let loose_id = loose.id;
        p.recipes.get_mut(&1).unwrap().edit(|g| g.add(loose));
        assert!(p.is_graph(1));
        p.add_row((1, 0), Layer::new(p.reg.get("median").unwrap(), &info));
        assert_eq!(p.saved_json(), written);
        // Lines again: the list as it is now.
        p.recipes.get_mut(&1).unwrap().remove(loose_id);
        assert!(!p.is_graph(1));
        assert_eq!(p.saved_json()["layers"].as_array().map(|l| l.len()), Some(2));
    }
}
