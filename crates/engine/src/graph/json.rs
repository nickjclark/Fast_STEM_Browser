//! A recipe as JSON: each box by its `id` with its settings by name and its place on the canvas,
//! each wire by the keys it joins with its own settings, each channel's end and what the picture
//! shows. Loading adds the boxes, then the wires, so a box's settings are read against what it
//! takes now, not what it took when written. Also the coding of one setting's value, which the
//! remembered filters and the record in a saved file use as well.

use std::path::PathBuf;
use std::sync::Arc;

use fsb_save::RecipeValue;
use serde_json::{Value as Json, json};

use super::FilterBox;
use super::def::Boxes;
use super::filters_file::{FORMAT, Load, MadeOn};
use super::graph::{BoxId, FileId, FileSpec, Graph, InRef, Node, OutRef, Recipe, Refused, What};
use crate::filters::{Filter, ImageInfo, Kind, ParamDef, Params, Registry, Value};

/// The version of the form written; a newer one is refused. Raised only when a program of the
/// version before could not read what is written: a new box or setting does not raise it.
pub(super) const VERSION: u64 = 1;

/// A number as JSON: a finite one as it is, NaN, infinity as text.
pub(super) fn num_json(x: f64) -> Json {
    if x.is_finite() { json!(x) } else { json!(x.to_string()) }
}

pub(super) fn num_from(j: &Json) -> Option<f64> {
    j.as_f64().or_else(|| j.as_str()?.parse().ok())
}

/// One setting's value: a number as it is (Auto, which is NaN, as "auto"), a choice as
/// `{"choice": n}`, weights as `{"weights": [...]}`.
pub fn value_json(v: &Value) -> Json {
    match v {
        Value::Num(x) if x.is_nan() => json!("auto"),
        Value::Num(x) => num_json(*x),
        Value::Choice(c) => json!({ "choice": c }),
        Value::Weights(w) => json!({ "weights": w.iter().map(|x| num_json(*x)).collect::<Vec<_>>() }),
    }
}

/// A value of the kind `default` is, or None if `j` isn't one.
pub fn value_of_kind(j: &Json, default: &Value) -> Option<Value> {
    Some(match default {
        Value::Num(_) if j.as_str() == Some("auto") => Value::Num(f64::NAN),
        Value::Num(_) => Value::Num(num_from(j)?),
        Value::Choice(_) => Value::Choice(usize::try_from(j["choice"].as_u64()?).ok()?),
        Value::Weights(_) => Value::Weights(j["weights"].as_array()?.iter().map(num_from).collect::<Option<_>>()?),
    })
}

/// A saved setting, if it is one the filter takes now: of the right kind, in range, and for
/// weights as many as there should be.
pub fn value_from(j: &Json, kind: &Kind, default: &Value) -> Option<Value> {
    let v = value_of_kind(j, default)?;
    if let (Value::Weights(w), Value::Weights(d)) = (&v, default) {
        // Picked points are any number; weights are one per channel.
        if !matches!(kind, Kind::Points) && w.len() != d.len() {
            return None;
        }
    }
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

/// A value as the record in a saved file holds it.
pub fn recipe_value(v: &Value) -> RecipeValue {
    match v {
        Value::Num(x) => RecipeValue::Num(*x),
        Value::Choice(c) => RecipeValue::Choice(*c),
        Value::Weights(w) => RecipeValue::Weights(w.clone()),
    }
}

/// What a saved file's record holds as a value of the kind `current` is, or None if it is another kind.
pub fn value_of_recipe(r: &RecipeValue, current: &Value) -> Option<Value> {
    match (r, current) {
        (RecipeValue::Num(x), Value::Num(_)) => Some(Value::Num(*x)),
        (RecipeValue::Choice(c), Value::Choice(_)) => Some(Value::Choice(*c)),
        (RecipeValue::Weights(w), Value::Weights(_)) => Some(Value::Weights(w.clone())),
        _ => None,
    }
}

/// The names settings are stored under: each setting's key, and a number after the second of any
/// that share one.
fn keys_of(defs: &[ParamDef]) -> Vec<String> {
    let mut keys: Vec<String> = Vec::with_capacity(defs.len());
    for d in defs {
        let base = d.key();
        let mut key = base.clone();
        let mut n = 1;
        while keys.contains(&key) {
            n += 1;
            key = format!("{base}_{n}");
        }
        keys.push(key);
    }
    keys
}

fn settings_json(defs: &[ParamDef], v: &Params) -> Json {
    Json::Object(keys_of(defs).into_iter().zip(v).map(|(k, x)| (k, value_json(x))).collect())
}

/// Settings read by name against `defs`, by an old name (`old`: pairs of old name and name now) where
/// the name now isn't there: one the record lacks at its default, one of the wrong kind an error.
fn settings_from(j: &Json, defs: &[ParamDef], owner: &str, old: &[(&'static str, &'static str)]) -> Result<Params, String> {
    keys_of(defs)
        .into_iter()
        .zip(defs)
        .map(|(key, d)| match crate::filters::stored_as(&key, old).find_map(|k| j.get(k)) {
            None => Ok(d.default.clone()),
            Some(x) => value_of_kind(x, &d.default).ok_or_else(|| format!("{owner}: \"{key}\" is not the kind of setting it was")),
        })
        .collect()
}

/// A key as it is now: an old one listed in `old` (pairs of old key and key now) is replaced.
fn key_now(key: &str, old: &[(&'static str, &'static str)]) -> String {
    old.iter().find(|o| o.0 == key).map_or(key, |o| o.1).to_string()
}

/// What the caller supplies to read and write what a box holds that is not a setting (Noise2Void's
/// model: the engine doesn't know where models are kept), and, for a list from an earlier version,
/// what it needs to read one.
pub struct Hooks<'a> {
    /// The filter a model's reference (`Filter::model_ref`) makes, or None: the box then comes back
    /// without a model.
    pub model_from: &'a dyn Fn(&Json) -> Option<Arc<dyn Filter>>,
    /// For a list of filters from an earlier version ([`Recipe::from_json`]): None refuses one.
    pub list: Option<OldList<'a>>,
}

/// What a list of filters needs to be read: the filters, the image it was made for, and the
/// channel it goes on.
pub struct OldList<'a> {
    pub reg: &'a Registry,
    pub info: &'a ImageInfo,
    pub channel: &'a str,
}

fn no_model_from(_: &Json) -> Option<Arc<dyn Filter>> {
    None
}

impl Hooks<'static> {
    /// No model read back, and no earlier list read.
    pub fn plain() -> Hooks<'static> {
        Hooks { model_from: &no_model_from, list: None }
    }
}

impl Recipe {
    /// The recipe as JSON. A box is named by its place in `boxes`.
    pub fn to_json(&self, _hooks: &Hooks) -> Json {
        let g = self.graph();
        let place = |id: BoxId| g.nodes().iter().position(|n| n.id == id);
        let out = |o: &OutRef| place(o.node).map(|b| json!({ "box": b, "output": o.output }));
        let boxes: Vec<Json> = g
            .nodes()
            .iter()
            .map(|n| {
                let mut j = match &n.what {
                    What::File(FileSpec::Follow) => json!({ "file": "follow" }),
                    What::File(FileSpec::Fixed(f)) => json!({ "file": { "path": f.path.to_string_lossy(), "key": f.key, "version": f.version } }),
                    What::Box(def) => {
                        let mut j = json!({ "id": def.id(), "on": n.on, "settings": settings_json(&def.params(&[]), &n.v) });
                        if let Some(m) = def.as_filter().and_then(|f| f.model_ref()) {
                            j["model"] = m;
                        }
                        j
                    }
                };
                j["pos"] = json!(n.pos);
                j["size"] = json!(n.size);
                if !n.label.is_empty() {
                    j["label"] = json!(n.label);
                }
                j
            })
            .collect();
        let wires: Vec<Json> = g
            .wires()
            .iter()
            .filter_map(|w| {
                let per_wire = g.def(w.to.node)?.inputs().into_iter().find(|i| i.key == w.to.input)?.per_wire;
                Some(json!({ "from": out(&w.from)?, "to": { "box": place(w.to.node)?, "input": w.to.input }, "settings": settings_json(&per_wire, &w.v) }))
            })
            .collect();
        let ends: Vec<Json> = self.ends().iter().filter_map(|e| Some(json!({ "channel": out(&e.channel)?, "end": out(&e.out)? }))).collect();
        let fitted: Vec<Json> = self.fitted.iter().filter_map(|(id, keys)| Some(json!({ "box": place(*id)?, "outputs": keys }))).collect();
        json!({ "graph_version": VERSION, "boxes": boxes, "wires": wires, "ends": ends, "shown": self.shown().and_then(out), "fitted": fitted, "arranged": self.arranged() })
    }

    /// A recipe from what `to_json` wrote, with new numbers for its boxes. A box that isn't in
    /// `boxes` is an error naming it; a setting the record lacks takes its default and one of the
    /// wrong kind is an error; settings of an earlier version are made into what they mean now. A
    /// wire from an output its box no longer has is kept, as a broken wire; a wire that would
    /// make a loop is an error.
    ///
    /// The record of the filters in a saved file (`{"layers": [...]}`) loads as a straight line
    /// from the channel of `hooks.list`.
    ///
    /// A version above the program's is `Load::Newer`; what is neither a graph, nor a list of
    /// filters with its version, is `Load::NotFilters`. A graph that holds `made_on` keeps it
    /// ([`Recipe::made_on`]).
    pub fn from_json(j: &Json, boxes: &Boxes, hooks: &Hooks) -> Result<Recipe, Load> {
        if j.get("format").is_some_and(|f| f.as_str() != Some(FORMAT)) {
            return Err(Load::NotFilters);
        }
        if j.get("boxes").is_none() && j.get("layers").is_some() {
            return match j.get("recipe_version").and_then(Json::as_u64) {
                None | Some(0) => Err(Load::NotFilters),
                Some(n) if n > fsb_save::RECIPE_VERSION => Err(Load::Newer),
                Some(_) => from_list(j, hooks),
            };
        }
        match j.get("graph_version").and_then(Json::as_u64) {
            Some(VERSION) => {}
            Some(n) if n > VERSION => return Err(Load::Newer),
            _ => return Err(Load::NotFilters),
        }
        let bad = |what: &str| Load::Bad(format!("The graph is not readable: {what}"));
        let mut g = Graph::default();
        let mut ids: Vec<BoxId> = Vec::new();
        let mut olds: Vec<&'static [(&'static str, &'static str)]> = Vec::new();
        for b in j["boxes"].as_array().ok_or_else(|| bad("no boxes"))? {
            let what;
            let v;
            let mut on = b["on"].as_bool().unwrap_or(true);
            if let Some(f) = b.get("file") {
                what = What::File(match f.as_str() {
                    Some("follow") => FileSpec::Follow,
                    _ => FileSpec::Fixed(FileId { key: f["key"].as_u64().unwrap_or(0), path: PathBuf::from(f["path"].as_str().ok_or_else(|| bad("a file with no path"))?), version: f["version"].as_u64().unwrap_or(0) }),
                });
                v = Params::new();
                on = true;
            } else {
                let id = b["id"].as_str().ok_or_else(|| bad("a box with no id"))?;
                let mut def = boxes.get(id).ok_or_else(|| Load::Bad(format!("No filter \"{id}\"")))?;
                // A model that cannot be read back: the box comes back without it.
                if let Some(f) = b.get("model").filter(|m| !m.is_null()).and_then(|m| (hooks.model_from)(m)).filter(|f| f.id() == id) {
                    def = Arc::new(FilterBox(f));
                }
                let mut params = settings_from(&b["settings"], &def.params(&[]), def.name(), def.old_settings())?;
                def.upgrade(&mut params);
                v = params;
                what = What::Box(def);
            }
            let pos = b["pos"].as_array().and_then(|p| Some([p.first()?.as_f64()? as f32, p.get(1)?.as_f64()? as f32])).unwrap_or([0.0, 0.0]);
            let size = b["size"].as_u64().map_or(1, |s| s.min(2) as u8);
            let label = b["label"].as_str().unwrap_or_default().to_string();
            let id = BoxId::fresh();
            ids.push(id);
            olds.push(match &what {
                What::Box(def) => def.old_keys(),
                _ => &[],
            });
            g.add(Node { id, what, v, on, pos, size, label });
        }
        let id_of = |b: &Json| b.as_u64().and_then(|b| ids.get(b as usize).copied()).ok_or_else(|| bad("a wire or end on a box that isn't there"));
        let old_of = |b: BoxId| ids.iter().position(|i| *i == b).map_or(&[][..], |p| olds[p]);
        let out_of = |o: &Json| {
            let node = id_of(&o["box"])?;
            Ok::<_, Load>(OutRef { node, output: key_now(o["output"].as_str().ok_or_else(|| bad("an output with no key"))?, old_of(node)) })
        };
        for w in j["wires"].as_array().map_or(&[][..], Vec::as_slice) {
            let from = out_of(&w["from"])?;
            let to_box = id_of(&w["to"]["box"])?;
            let key = key_now(w["to"]["input"].as_str().ok_or_else(|| bad("a wire with no input"))?, old_of(to_box));
            let def = g.def(to_box).ok_or_else(|| bad("a wire into a file"))?.clone();
            let input = def.inputs().into_iter().find(|i| i.key == key).ok_or_else(|| Load::Bad(format!("{}: no input \"{key}\"", def.name())))?;
            let v = settings_from(&w["settings"], &input.per_wire, def.name(), def.old_settings())?;
            let to = InRef { node: to_box, input: input.key };
            g.connect(from, input.kind, to).map_err(|r| if r == Refused::Loop { Load::Bad("The wires make a loop".to_string()) } else { bad("a wire that joins nothing") })?;
            let place = g.wires_into(to).len() - 1;
            g.set_wire(to, place, v);
        }
        let mut r = Recipe::new(g);
        for e in j["ends"].as_array().map_or(&[][..], Vec::as_slice) {
            r.set_end(out_of(&e["channel"])?, out_of(&e["end"])?);
        }
        if let Some(s) = j.get("shown").filter(|s| !s.is_null()) {
            r.show(Some(out_of(s)?));
        }
        for f in j["fitted"].as_array().map_or(&[][..], Vec::as_slice) {
            let keys = f["outputs"].as_array().map(|k| k.iter().filter_map(|k| k.as_str().map(str::to_string)).collect()).unwrap_or_default();
            r.fitted.push((id_of(&f["box"])?, keys));
        }
        r.arranged = j["arranged"].as_bool().unwrap_or(false);
        r.made_on = j.get("made_on").and_then(MadeOn::from_json);
        Ok(r)
    }
}

// ---------------------------------------------------------------- old records
// Records from before the graph form: a saved file's list of filters is read by `from_list` here and
// `crate::export::layers_of_recipe`; settings and boxes under their old names by `old_keys`,
// `old_settings` and `key_now`. Tests: `old_records` below and `tests/saving/old_records.rs`.

/// The record of the filters in a saved file as a line of boxes from a channel of the file the
/// browser is on, with the list's end as the channel's end.
fn from_list(j: &Json, hooks: &Hooks) -> Result<Recipe, Load> {
    let list = hooks.list.as_ref().ok_or_else(|| Load::Bad("A list of filters can only be read for an image".to_string()))?;
    let record = fsb_save::Recipe::from_json(j).map_err(|e| Load::Bad(e.to_string()))?;
    let layers = crate::export::layers_of_recipe(&record, list.reg, list.info)?;
    let (g, end) = Graph::of_list(FileSpec::Follow, list.channel, &layers);
    let channel = OutRef::new(g.nodes()[0].id, list.channel);
    let mut r = Recipe::new(g);
    r.set_end(channel, end);
    Ok(r)
}

#[cfg(test)]
#[path = "json_tests.rs"]
mod tests;
