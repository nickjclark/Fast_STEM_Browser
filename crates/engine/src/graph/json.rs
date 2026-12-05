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
                if let Some(f) = def.as_filter() {
                    f.upgrade(&mut params);
                }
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
// `old_settings` and `key_now`. Tests: `old_records` below and `tests/old_records.rs`.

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
mod tests {
    use super::*;
    use crate::graph::{DataKind, Mix};
    use crate::lattice::LatticeKind;
    use crate::filters::{Layer, bragg};
    use crate::n2v::filter::{Model, Noise2Void};

    fn info() -> ImageInfo {
        ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), channels: vec!["HAADF".into(), "DF".into()], ..Default::default() }
    }

    fn layer(id: &str) -> Layer {
        Layer::new(Registry::builtin().get(id).unwrap(), &info())
    }

    fn boxed(id: &str) -> Node {
        let def = Boxes::builtin().get(id).unwrap();
        let v = def.params(&[]).into_iter().map(|d| d.default).collect();
        Node::new(What::Box(def), v)
    }

    /// Through text, as on disk, and back.
    fn round(r: &Recipe, hooks: &Hooks) -> Recipe {
        let text = r.to_json(hooks).to_string();
        Recipe::from_json(&serde_json::from_str(&text).unwrap(), &Boxes::builtin(), hooks).unwrap()
    }

    fn same(r: &Recipe) -> Recipe {
        let back = round(r, &Hooks::plain());
        assert_eq!(back.fingerprint(), r.fingerprint());
        assert_eq!(back.graph().nodes().len(), r.graph().nodes().len());
        assert_eq!(back.graph().wires().len(), r.graph().wires().len());
        back
    }

    #[test]
    fn pca_and_nmf_saved_before_poisson_and_the_zero_level_load_with_their_defaults() {
        for id in ["fourd_pca", "fourd_nmf", "spectrum_pca", "spectrum_nmf"] {
            let (mut g, _) = Graph::of_file(FileSpec::Follow);
            let mut node = boxed(id);
            node.v[0] = Value::Num(5.0);
            g.add(node);
            let mut j = Recipe::new(g).to_json(&Hooks::plain());
            let settings = j["boxes"][1]["settings"].as_object_mut().unwrap();
            for key in ["poisson", "zero_level", "level"] {
                settings.remove(key);
            }
            let back = Recipe::from_json(&j, &Boxes::builtin(), &Hooks::plain()).unwrap();
            let n = back.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == id)).unwrap();
            let What::Box(def) = &n.what else { unreachable!() };
            let labels: Vec<&str> = def.params(&[]).iter().map(|d| d.label).collect();
            let at = |l: &str| labels.iter().position(|x| *x == l).unwrap();
            assert_eq!(n.v.len(), labels.len());
            assert_eq!(n.v[0].num(), 5.0);
            assert_eq!(n.v[at("Poisson")].choice(), id.ends_with("nmf") as usize, "{id}");
            if id.starts_with("spectrum") {
                assert_eq!((n.v[at("Zero level")].choice(), n.v[at("Level")].num()), (0, 0.0));
            }
        }
    }

    #[test]
    fn a_4d_filters_box_saved_before_heal_loads_with_heal_off() {
        let (mut g, _) = Graph::of_file(FileSpec::Follow);
        let mut node = boxed("prepare");
        node.v[1] = Value::Choice(1);
        g.add(node);
        let mut j = Recipe::new(g).to_json(&Hooks::plain());
        assert!(j["boxes"][1]["settings"].as_object_mut().unwrap().remove("heal").is_some());
        let back = Recipe::from_json(&j, &Boxes::builtin(), &Hooks::plain()).unwrap();
        let n = back.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == "prepare")).unwrap();
        assert_eq!(n.v.len(), 6);
        assert_eq!((n.v[1].choice(), n.v[5].choice()), (1, 0));
    }

    #[test]
    fn a_line_with_a_with_wire_comes_back() {
        let mut with = layer("blend");
        let at = with.filter.params(&info()).iter().position(|d| matches!(d.kind, Kind::Level)).unwrap();
        with.params[at] = Value::Choice(1);
        let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer("gaussian"), layer("median"), with]);
        let mut r = Recipe::new(g);
        let channel = OutRef::new(r.graph().nodes()[0].id, "HAADF");
        r.set_end(channel, end.clone());
        r.show(Some(end));
        let back = same(&r);
        assert_eq!(back.graph().wires().iter().filter(|w| w.to.input == FilterBox::SECOND).count(), 1);
        assert!(back.shown().is_some());
        // New numbers for every box.
        assert!(back.graph().nodes().iter().all(|n| r.graph().node(n.id).is_none()));
    }

    #[test]
    fn a_mix_of_three_wires_keeps_their_settings() {
        let (mut g, f) = Graph::of_file(FileSpec::Follow);
        let mix = boxed("mix");
        let id = mix.id;
        g.add(mix);
        let to = InRef { node: id, input: Mix::IN };
        for key in ["HAADF", "DF", "HAADF"] {
            g.connect(OutRef::new(f, key), DataKind::Image, to).unwrap();
        }
        g.set_wire(to, 0, vec![Value::Num(1.5), Value::Choice(0), Value::Num(f64::NAN), Value::Num(2.0)]);
        g.set_wire(to, 1, vec![Value::Num(3.0), Value::Choice(1), Value::Num(f64::NAN), Value::Num(f64::NAN)]);
        g.set_wire(to, 2, vec![Value::Num(0.0), Value::Choice(1), Value::Num(0.25), Value::Num(f64::NAN)]);
        let mut r = Recipe::new(g);
        r.show(Some(OutRef::new(id, Mix::RESULT)));
        let back = same(&r);
        let mix = back.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == "mix")).unwrap().id;
        let read: Vec<_> = back.graph().wires_into(InRef { node: mix, input: Mix::IN }).iter().map(|w| (w.from.output.clone(), w.v.clone())).collect();
        let was: Vec<_> = r.graph().wires().iter().map(|w| (w.from.output.clone(), w.v.clone())).collect();
        assert_eq!(read.len(), 3);
        for (a, b) in read.iter().zip(&was) {
            assert_eq!(a.0, b.0);
            assert_eq!(format!("{:?}", a.1), format!("{:?}", b.1));
        }
    }

    #[test]
    fn a_fork_a_broken_wire_and_a_second_file_come_back() {
        let (mut g, f) = Graph::of_file(FileSpec::Follow);
        let other = Node::new(What::File(FileSpec::Fixed(FileId { key: 4, path: PathBuf::from("b.emd"), version: 2 })), Vec::new());
        let o = other.id;
        g.add(other);
        let end = g.add_chain(OutRef::new(f, "HAADF"), &[layer("gaussian")]);
        g.add_chain(end.clone(), &[layer("median")]);
        g.add_chain(end, &[layer("local_wiener")]);
        // A wire from a channel the box doesn't have.
        let tail = g.add_chain(OutRef::new(o, "Gone"), &[layer("gaussian")]);
        let mut r = Recipe::new(g);
        r.set_end(OutRef::new(f, "HAADF"), tail);
        let back = same(&r);
        assert!(back.graph().wires().iter().any(|w| w.from.output == "Gone"));
        assert!(back.graph().nodes().iter().any(|n| matches!(&n.what, What::File(FileSpec::Fixed(f)) if f.path == PathBuf::from("b.emd") && f.version == 2)));
    }

    #[test]
    fn a_bragg_with_two_lattices_comes_back() {
        let mut b = layer("bragg");
        b.params[bragg::OBJECTS] = bragg::with_rest(
            &[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true), bragg::Object::lattice(LatticeKind::Rectangular, [[0.2, 0.0], [0.0, 0.25]], 1, true)],
            true,
        );
        b.params[bragg::OUTPUT] = Value::Choice(bragg::lattice_output(2));
        let (mut g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[b]);
        let tail = g.add_chain(OutRef::new(end.node, &end.output), &[layer("gaussian")]);
        let mut r = Recipe::new(g);
        r.show(Some(tail));
        let back = same(&r);
        let node = back.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == "bragg")).unwrap();
        assert_eq!(bragg::objects(&node.v[bragg::OBJECTS]).len(), 2);
    }

    #[test]
    fn a_noise2void_names_its_model_and_comes_back_with_it_through_the_hooks() {
        let model = Model::new("run 3".into(), crate::n2v::stand_in::model_file(&json!({ "steps_done": 400 })), json!({ "steps_done": 400 }));
        crate::n2v::filter::set_file(model.uid, PathBuf::from("some/where/run3.safetensors"));
        let mut n2v = layer("noise2void");
        n2v.filter = Arc::new(Noise2Void::with(model.clone()));
        let (g, _) = Graph::of_list(FileSpec::Follow, "HAADF", &[n2v]);
        let r = Recipe::new(g);
        let kept = model.clone();
        let read_refs = std::sync::Mutex::new(Vec::new());
        let read = |j: &Json| {
            read_refs.lock().unwrap().push(j.clone());
            (j["id"].as_u64() == Some(kept.uid)).then(|| Arc::new(Noise2Void::with(kept.clone())) as Arc<dyn Filter>)
        };
        let hooks = Hooks { model_from: &read, list: None };
        let text = r.to_json(&hooks);
        let boxed = text["boxes"].as_array().unwrap().iter().find(|b| b["id"] == "noise2void").unwrap();
        assert_eq!(boxed["model"], json!({ "name": "run3", "id": model.uid, "path": "some/where/run3.safetensors" }));
        let back = round(&r, &hooks);
        assert_eq!(read_refs.lock().unwrap().len(), 1);
        assert_eq!(back.fingerprint(), r.fingerprint());
        let f = back.graph().nodes().iter().find_map(|n| if let What::Box(d) = &n.what { d.as_filter().filter(|f| f.model().is_some()) } else { None }).unwrap();
        assert_eq!(f.model().unwrap().name, "run 3");
        // The model gone: the box comes back without it, and says nothing but what the hook gives.
        let gone = |_: &Json| None;
        let back = round(&r, &Hooks { model_from: &gone, list: None });
        assert!(back.graph().nodes().iter().all(|n| !matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.model().is_some()))));
    }

    #[test]
    fn what_cannot_be_read_is_an_error() {
        let (g, _) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer("gaussian")]);
        let r = Recipe::new(g);
        let good = r.to_json(&Hooks::plain());
        let read = |j: &Json| Recipe::from_json(j, &Boxes::builtin(), &Hooks::plain());

        let mut unknown = good.clone();
        unknown["boxes"][1]["id"] = json!("no_such_box");
        assert!(read(&unknown).err().unwrap().to_string().contains("no_such_box"));

        let mut wrong = good.clone();
        let key = wrong["boxes"][1]["settings"].as_object().unwrap().keys().next().unwrap().clone();
        wrong["boxes"][1]["settings"][&key] = json!({ "choice": 1 });
        assert!(read(&wrong).err().unwrap().to_string().contains(&key));

        // A setting the record lacks is its default.
        let mut lacking = good.clone();
        lacking["boxes"][1]["settings"] = json!({});
        assert_eq!(read(&lacking).unwrap().fingerprint(), r.fingerprint());

        let mut looped = good.clone();
        looped["wires"].as_array_mut().unwrap().push(json!({ "from": { "box": 1, "output": "result" }, "to": { "box": 1, "input": "image" }, "settings": {} }));
        assert!(read(&looped).err().unwrap().to_string().contains("loop"));
        let (g, _) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer("gaussian"), layer("median")]);
        let mut round_about = Recipe::new(g).to_json(&Hooks::plain());
        round_about["wires"].as_array_mut().unwrap().push(json!({ "from": { "box": 2, "output": "result" }, "to": { "box": 1, "input": "image" }, "settings": {} }));
        assert!(read(&round_about).err().unwrap().to_string().contains("loop"));

        let mut newer = good;
        newer["graph_version"] = json!(VERSION + 1);
        assert!(read(&newer).err().unwrap().to_string().contains("newer"));
    }

    #[test]
    fn a_list_from_a_saved_file_loads_as_a_line_like_add_chain_makes() {
        let mut a = layer("gaussian");
        a.params[0] = Value::Num(2.5);
        let mut b = layer("median");
        b.on = false;
        let layers = [a, b, layer("local_wiener")];
        let (g, channel, end) = {
            let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &layers);
            let c = OutRef::new(g.nodes()[0].id, "HAADF");
            (g, c, end)
        };
        let mut want = Recipe::new(g);
        want.set_end(channel, end.clone());
        let g = want.graph().clone();
        let record = crate::export::recipe_of(&g, &end, &info()).unwrap().to_json();
        let reg = Registry::builtin();
        let info = info();
        let hooks = Hooks { list: Some(OldList { reg: &reg, info: &info, channel: "HAADF" }), ..Hooks::plain() };
        let got = Recipe::from_json(&record, &Boxes::builtin(), &hooks).unwrap();
        assert_eq!(got.fingerprint(), want.fingerprint());
        assert!(Recipe::from_json(&record, &Boxes::builtin(), &Hooks::plain()).is_err());
    }

    /// The forms of record that earlier versions wrote, each as the JSON text they wrote (small, made here).
    mod old_records {
        use super::*;
        use crate::filters::bragg;

        fn read_list(j: &Json, info: &ImageInfo) -> Result<Recipe, Load> {
            let reg = Registry::builtin();
            let hooks = Hooks { list: Some(OldList { reg: &reg, info, channel: "HAADF" }), ..Hooks::plain() };
            Recipe::from_json(j, &Boxes::builtin(), &hooks)
        }

        fn list_record() -> Json {
            json!({"recipe_version": 2, "layers": [
                {"filter": "gaussian", "on": true, "settings": {"sigma": {"num": 2.5}}},
                {"filter": "median", "on": false, "settings": {}},
            ]})
        }

        fn filter_ids(r: &Recipe) -> Vec<&'static str> {
            r.graph().nodes().iter().filter_map(|n| match &n.what { What::Box(d) => d.as_filter().map(|f| f.id()), _ => None }).collect()
        }

        #[test]
        fn a_list_record_loads_as_a_line_on_the_channel() {
            let got = read_list(&list_record(), &info()).unwrap();
            assert_eq!(filter_ids(&got), ["gaussian", "median"]);
            let mut a = layer("gaussian");
            a.params[0] = Value::Num(2.5);
            let mut b = layer("median");
            b.on = false;
            let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[a, b]);
            let mut want = Recipe::new(g);
            want.set_end(OutRef::new(want.graph().nodes()[0].id, "HAADF"), end);
            assert_eq!(got.fingerprint(), want.fingerprint());
        }

        #[test]
        fn a_graph_record_loads_as_it_was_written() {
            let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer("gaussian"), layer("local_wiener")]);
            let mut r = Recipe::new(g);
            r.set_end(OutRef::new(r.graph().nodes()[0].id, "HAADF"), end);
            let text = r.to_json(&Hooks::plain()).to_string();
            let got = Recipe::from_json(&serde_json::from_str(&text).unwrap(), &Boxes::builtin(), &Hooks::plain()).unwrap();
            assert_eq!(got.fingerprint(), r.fingerprint());
            assert_eq!(filter_ids(&got), ["gaussian", "local_wiener"]);
        }

        #[test]
        fn an_old_filters_file_is_a_list_record_with_its_version_and_loads_for_the_channel_on_screen() {
            let text = r#"{"recipe_version": 2, "layers": [{"filter": "gaussian", "on": true, "settings": {"sigma": {"num": 1.5}}}]}"#;
            let got = read_list(&serde_json::from_str(text).unwrap(), &info()).unwrap();
            assert_eq!(filter_ids(&got), ["gaussian"]);
            let (n, v) = got.graph().nodes().iter().find_map(|n| matches!(&n.what, What::Box(_)).then(|| (n.id, n.v.clone()))).unwrap();
            assert_eq!((n.0 > 0, v[0].num()), (true, 1.5));
            // Without an image to put it on, or without its version, it is refused.
            assert!(Recipe::from_json(&serde_json::from_str(text).unwrap(), &Boxes::builtin(), &Hooks::plain()).err().unwrap().to_string().contains("only be read for an image"));
            let unversioned = json!({"layers": [{"filter": "gaussian", "on": true, "settings": {}}]});
            assert!(matches!(read_list(&unversioned, &info()), Err(Load::NotFilters)));
            let newer = json!({"recipe_version": fsb_save::RECIPE_VERSION + 1, "layers": []});
            assert!(matches!(read_list(&newer, &info()), Err(Load::Newer)));
        }

        #[test]
        fn a_renamed_filter_and_old_setting_names_are_read_as_what_they_became() {
            let info = ImageInfo { w: 64, h: 64, channels: vec!["HAADF".into(), "DF".into()], ..Default::default() };
            let lattice = bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.1]], 1, true);
            let Value::Weights(w) = bragg::to_value(&[lattice]) else { unreachable!() };
            let text = json!({"recipe_version": 2, "layers": [
                {"filter": "wiener", "on": true, "settings": {}},
                {"filter": "mix", "on": true, "settings": {"weights": {"weights": [0.25, 0.75]}}},
                {"filter": "bragg", "on": true, "settings": {"aperture": {"num": 6.0}, "apertures": {"weights": w}, "output": {"choice": 2}}},
            ]});
            let got = read_list(&text, &info).unwrap();
            assert_eq!(filter_ids(&got), ["fourier_noise", "channel_mix", "bragg"]);
            let params = |id: &str| got.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.id() == id))).unwrap().v.clone();
            assert_eq!(params("fourier_noise")[crate::filters::basic::FOURIER_METHOD].choice(), 0);
            assert_eq!(params("channel_mix")[0], Value::Weights(vec![0.25, 0.75]));
            assert_eq!((params("bragg")[bragg::RADIUS].num(), params("bragg")[bragg::OUTPUT].choice()), (6.0, 0));
        }

        #[test]
        fn a_list_record_read_then_written_is_a_graph_record_that_loads_again() {
            let got = read_list(&list_record(), &info()).unwrap();
            let written = got.to_json(&Hooks::plain());
            assert!(written.get("boxes").is_some() && written.get("layers").is_none());
            let again = Recipe::from_json(&written, &Boxes::builtin(), &Hooks::plain()).unwrap();
            assert_eq!(again.fingerprint(), got.fingerprint());
        }
    }
}
