//! What a filters file holds besides the recipe: its format name, the program that saved it, and
//! what file it was made on (`made_on`: the file's name, its kind, and each output's key, size,
//! pixel size and frames), which is what carrying the filters to another file needs of the file
//! they came from. Also why a file is refused ([`Load`]).
//!
//! The file is the recipe's JSON ([`Recipe::to_json`]) with these added; [`Recipe::from_json`]
//! reads it, and also a graph as a saved image records it and a list of filters from a saved file.

use std::fmt;

use serde_json::{Value as Json, json};

use super::data::{DataKind, Shape, Values};
use super::def::OutputDef;
use super::graph::{OutRef, Recipe, What};
use super::json::{Hooks, num_from, num_json};
use crate::filters::ImageInfo;
use crate::spectrum::EnergyAxis;

/// The `format` of a filters file.
pub const FORMAT: &str = "Fast STEM Browser filters";

/// Why a filters file is not read. Nothing is half-loaded.
#[derive(Debug, Clone, PartialEq)]
pub enum Load {
    /// Saved by a program with a newer version of the file.
    Newer,
    /// Neither a graph, nor a list of filters.
    NotFilters,
    /// A filters file with something in it that does not fit: a filter that is not there, a setting
    /// of the wrong kind, a wire that makes a loop.
    Bad(String),
}

impl fmt::Display for Load {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Load::Newer => f.write_str("Saved by a newer version"),
            Load::NotFilters => f.write_str("Not a filters file"),
            Load::Bad(s) => f.write_str(s),
        }
    }
}

impl From<String> for Load {
    fn from(s: String) -> Load {
        Load::Bad(s)
    }
}

/// What kind of file filters were made on, as the kinds of its outputs say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    Image,
    FourD,
    Spectrum,
}

impl FileKind {
    /// The kind of a file whose outputs are of these kinds.
    pub fn of_outputs(kinds: impl IntoIterator<Item = DataKind>) -> FileKind {
        let kinds: Vec<DataKind> = kinds.into_iter().collect();
        if kinds.contains(&DataKind::FourD) {
            FileKind::FourD
        } else if kinds.iter().any(|k| matches!(k, DataKind::SpectrumImage | DataKind::Spectrum)) {
            FileKind::Spectrum
        } else {
            FileKind::Image
        }
    }

    fn name(self) -> &'static str {
        match self {
            FileKind::Image => "image",
            FileKind::FourD => "4d",
            FileKind::Spectrum => "spectrum",
        }
    }

    fn from_name(s: &str) -> Option<FileKind> {
        [FileKind::Image, FileKind::FourD, FileKind::Spectrum].into_iter().find(|k| k.name() == s)
    }

    /// For the message when filters are loaded on a file of another kind.
    pub fn made_for(self) -> &'static str {
        match self {
            FileKind::Image => "Made for an image file",
            FileKind::FourD => "Made for a 4D file",
            FileKind::Spectrum => "Made for a spectrum file",
        }
    }
}

/// One output of the file the filters were made on.
#[derive(Clone, Debug)]
pub struct MadeOnOutput {
    pub key: String,
    pub shape: Shape,
}

/// The file the filters were made on, as the filters file keeps it.
#[derive(Clone, Debug)]
pub struct MadeOn {
    /// The file's name.
    pub name: String,
    pub kind: FileKind,
    pub outputs: Vec<MadeOnOutput>,
}

fn step_json(s: &Option<(f64, String)>) -> Json {
    s.as_ref().map_or(Json::Null, |(v, u)| json!({ "value": num_json(*v), "unit": u }))
}

fn step_from(j: &Json) -> Option<(f64, String)> {
    Some((num_from(j.get("value")?)?, j.get("unit")?.as_str()?.to_string()))
}

fn opt_json(x: Option<f64>) -> Json {
    x.map_or(Json::Null, num_json)
}

fn pair(j: &Json) -> Option<[usize; 2]> {
    Some([j.get(0)?.as_u64()? as usize, j.get(1)?.as_u64()? as usize])
}

/// One output's shape as it is kept: its kind, its size and calibration. None for a kind that is
/// not kept (a colour picture, a model, one not known yet).
fn shape_json(key: &str, shape: &Shape) -> Option<Json> {
    Some(match shape {
        Shape::Image { info, frames, .. } => json!({ "key": key, "kind": "image", "size": [info.w, info.h], "pixel_size": opt_json(info.scale), "unit": info.unit, "frames": frames }),
        Shape::FourD { scan, det, scan_step, det_step, convergence, kv, quad } => json!({
            "key": key, "kind": "4d", "scan": scan, "det": det, "scan_step": step_json(scan_step), "det_step": step_json(det_step),
            "convergence": opt_json(*convergence), "kv": opt_json(*kv), "quad": quad,
        }),
        Shape::SpectrumImage { nx, ny, energy, step } => json!({
            "key": key, "kind": "spectrum_image", "size": [nx, ny], "step": step_json(step),
            "energy": { "offset": num_json(energy.offset), "dispersion": num_json(energy.dispersion), "unit": energy.unit, "channels": energy.channels, "calibrated": energy.calibrated },
        }),
        Shape::Spectrum { n, curves, unit } => json!({ "key": key, "kind": "spectrum", "n": n, "curves": curves, "unit": unit }),
        Shape::Colour { .. } | Shape::Model { .. } | Shape::Unknown(_) => return None,
    })
}

fn shape_from(j: &Json) -> Option<(String, Shape)> {
    let key = j.get("key")?.as_str()?.to_string();
    let opt = |name: &str| j.get(name).filter(|x| !x.is_null()).and_then(num_from);
    let shape = match j.get("kind")?.as_str()? {
        "image" => {
            let [w, h] = pair(j.get("size")?)?;
            let info = ImageInfo { w, h, scale: opt("pixel_size"), unit: j.get("unit")?.as_str()?.to_string(), ..Default::default() };
            Shape::Image { info, frames: j.get("frames")?.as_u64()? as usize, values: Values::counts() }
        }
        "4d" => Shape::FourD {
            scan: pair(j.get("scan")?)?,
            det: pair(j.get("det")?)?,
            scan_step: j.get("scan_step").and_then(step_from),
            det_step: j.get("det_step").and_then(step_from),
            convergence: opt("convergence"),
            kv: opt("kv"),
            quad: j.get("quad")?.as_bool()?,
        },
        "spectrum_image" => {
            let [nx, ny] = pair(j.get("size")?)?;
            let e = j.get("energy")?;
            let energy = EnergyAxis { offset: num_from(e.get("offset")?)?, dispersion: num_from(e.get("dispersion")?)?, unit: e.get("unit")?.as_str()?.to_string(), channels: e.get("channels")?.as_u64()? as usize, calibrated: e.get("calibrated")?.as_bool()? };
            Shape::SpectrumImage { nx, ny, energy, step: j.get("step").and_then(step_from) }
        }
        "spectrum" => Shape::Spectrum { n: j.get("n")?.as_u64()? as usize, curves: j.get("curves")?.as_u64()? as usize, unit: j.get("unit")?.as_str()?.to_string() },
        _ => return None,
    };
    Some((key, shape))
}

impl MadeOn {
    /// What the recipe's first file box gives on the file named `name`: `shapes` is what
    /// [`super::Graph::shapes`] gave for the recipe on that file. None if the recipe has no file
    /// box or it has no outputs known.
    pub fn of(recipe: &Recipe, name: &str, shapes: &[(OutRef, OutputDef, Shape)]) -> Option<MadeOn> {
        let file = recipe.graph().nodes().iter().find(|n| matches!(n.what, What::File(_)))?.id;
        let mine: Vec<&(OutRef, OutputDef, Shape)> = shapes.iter().filter(|s| s.0.node == file).collect();
        let outputs: Vec<MadeOnOutput> = mine.iter().filter(|s| shape_json(&s.0.output, &s.2).is_some()).map(|s| MadeOnOutput { key: s.0.output.clone(), shape: s.2.clone() }).collect();
        (!outputs.is_empty()).then(|| MadeOn { name: name.to_string(), kind: FileKind::of_outputs(mine.iter().map(|s| s.1.kind)), outputs })
    }

    pub(super) fn to_json(&self) -> Json {
        json!({ "file": self.name, "kind": self.kind.name(), "outputs": self.outputs.iter().filter_map(|o| shape_json(&o.key, &o.shape)).collect::<Vec<_>>() })
    }

    /// None if what is there doesn't read: the filters are then read without it.
    pub(super) fn from_json(j: &Json) -> Option<MadeOn> {
        let outputs: Vec<MadeOnOutput> = j.get("outputs")?.as_array()?.iter().map(|o| shape_from(o).map(|(key, shape)| MadeOnOutput { key, shape })).collect::<Option<_>>()?;
        Some(MadeOn { name: j.get("file")?.as_str()?.to_string(), kind: FileKind::from_name(j.get("kind")?.as_str()?)?, outputs })
    }
}

impl Recipe {
    /// The recipe as a filters file: [`Recipe::to_json`] with the format, the program that saved
    /// it (`saved_by`) and the file it was made on.
    pub fn to_filters_json(&self, hooks: &Hooks, saved_by: &str, made_on: Option<&MadeOn>) -> Json {
        let mut j = self.to_json(hooks);
        j["format"] = json!(FORMAT);
        j["saved_by"] = json!(saved_by);
        if let Some(m) = made_on {
            j["made_on"] = m.to_json();
        }
        j
    }

    /// The file the filters were made on, if the file they were read from says.
    pub fn made_on(&self) -> Option<&MadeOn> {
        self.made_on.as_ref()
    }

    /// What the first file box gave on the file the filters were made on, in the form
    /// [`super::Graph::shapes`] gives, for [`Recipe::carried`] to carry the settings from. None
    /// when the file didn't say (a list, or a graph from a saved image): the settings are then taken as they are.
    pub fn made_on_shapes(&self) -> Vec<(OutRef, OutputDef, Shape)> {
        let Some((made, file)) = self.made_on.as_ref().zip(self.graph().nodes().iter().find(|n| matches!(n.what, What::File(_)))) else { return Vec::new() };
        let keys: Vec<&str> = made.outputs.iter().filter(|o| matches!(o.shape, Shape::Image { .. })).map(|o| o.key.as_str()).collect();
        made.outputs
            .iter()
            .map(|o| {
                let mut shape = o.shape.clone();
                if let Shape::Image { info, .. } = &mut shape {
                    info.channels = keys.iter().map(|k| k.to_string()).collect();
                    info.channel = keys.iter().position(|k| *k == o.key).unwrap_or(0);
                }
                (OutRef { node: file.id, output: o.key.clone() }, OutputDef { key: o.key.clone(), name: o.key.clone(), kind: shape.kind() }, shape)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::sync::Arc;

    use super::super::FilterBox;
    use super::super::def::{BoxDef, Boxes, InputDef, Job, Made};
    use super::super::graph::{FileId, FileSpec, Graph, InRef, Node};
    use super::super::json::VERSION;
    use super::*;
    use crate::filters::{Cx, Filter, FilterError, Kind, ParamDef, Params, Plane, Quality, Registry, Value};

    const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/saved_filters");

    /// A setting's value that is not its default and that its kind takes.
    fn moved(d: &ParamDef) -> Value {
        match (&d.kind, &d.default) {
            (Kind::Num { min, max, .. } | Kind::Typed { min, max, .. }, Value::Num(x)) => Value::Num([(min + max) / 2.0, *max, *min].into_iter().find(|c| c != x).unwrap_or(*x)),
            (Kind::Auto { min, max, .. }, Value::Num(x)) => Value::Num(if x.is_nan() { (min + max) / 2.0 } else { f64::NAN }),
            (Kind::Choice(names), Value::Choice(c)) => Value::Choice((c + 1) % names.len().max(1)),
            (Kind::Flags(names), Value::Choice(c)) => Value::Choice(if names.is_empty() { *c } else { c ^ 1 }),
            (Kind::Weights, Value::Weights(w)) => Value::Weights((0..w.len()).map(|i| 0.5 + 0.25 * i as f64).collect()),
            (Kind::Points, Value::Weights(_)) => Value::Weights(vec![3.0, 4.0, 5.0, 6.0]),
            (_, v) => v.clone(),
        }
    }

    /// One of each box in `Boxes::builtin()`, every setting moved off its default, wired where it
    /// can be (an image from the first file, a scan and a spectrum image from a second, then
    /// whatever an earlier box gives), with the settings of each wire, and the file they were made on.
    /// The newest file in `tests/saved_filters` is made from it.
    pub(super) fn every_box() -> Recipe {
        let boxes = Boxes::builtin();
        let (mut g, f) = Graph::of_file(FileSpec::Follow);
        let second = Node::new(What::File(FileSpec::Fixed(FileId { key: 2, path: PathBuf::from("second.emd"), version: 1 })), Vec::new());
        let s = second.id;
        g.add(second);
        let mut pool: Vec<(OutRef, DataKind)> = vec![(OutRef::new(f, "HAADF"), DataKind::Image), (OutRef::new(f, "DF"), DataKind::Image), (OutRef::new(s, "4D scan"), DataKind::FourD), (OutRef::new(s, "EELS low-loss"), DataKind::SpectrumImage)];
        let mut first_out = None;
        for (i, def) in boxes.defs.iter().enumerate() {
            let mut v: Params = def.params(&[]).iter().map(moved).collect();
            if let Some(f) = def.as_filter() {
                f.upgrade(&mut v);
            }
            let mut node = Node::new(What::Box(def.clone()), v.clone());
            node.pos = [40.0 * i as f32, 25.0 + i as f32];
            node.size = 1 + (i % 2) as u8;
            node.on = i % 5 != 3;
            if i % 7 == 0 {
                node.label = format!("box {i}");
            }
            let id = node.id;
            g.add(node);
            for input in def.inputs() {
                let from: Vec<&(OutRef, DataKind)> = pool.iter().filter(|p| p.1 == input.kind).collect();
                if from.is_empty() {
                    continue;
                }
                for k in 0..if input.many { 2 } else { 1 } {
                    let to = InRef { node: id, input: input.key };
                    if g.connect(from[k % from.len()].0.clone(), input.kind, to).is_ok() {
                        let place = g.wires_into(to).len() - 1;
                        g.set_wire(to, place, input.per_wire.iter().map(moved).collect());
                    }
                }
            }
            for o in def.outputs(&v, &[]) {
                first_out.get_or_insert_with(|| OutRef::new(id, &o.key));
                pool.push((OutRef::new(id, &o.key), o.kind));
            }
        }
        let mut r = Recipe::new(g);
        r.set_end(OutRef::new(f, "HAADF"), first_out.clone().unwrap());
        r.show(first_out);
        let image = |w, h| Shape::Image { info: ImageInfo { w, h, scale: Some(0.0125), unit: "nm".into(), ..Default::default() }, frames: 1, values: Values::counts() };
        r.made_on = Some(MadeOn { name: "every box.emd".into(), kind: FileKind::Image, outputs: vec![MadeOnOutput { key: "HAADF".into(), shape: image(64, 48) }, MadeOnOutput { key: "DF".into(), shape: image(64, 48) }] });
        r
    }

    fn read(j: &Json) -> Result<Recipe, Load> {
        Recipe::from_json(j, &Boxes::builtin(), &Hooks::plain())
    }

    /// The graph as text and a number made from it by a sum written here (FNV-1a), which Rust's
    /// versions cannot change as they can change the standard hasher. The file's own version
    /// number is left out: raising it for a new form changes no old file's graph.
    fn stable_print(r: &Recipe) -> String {
        print_of(r.to_json(&Hooks::plain()))
    }

    /// [`stable_print`] of `r` read from the file `saved`, without the settings added to a box
    /// since: those it lacks, read at their defaults. A setting renamed is still caught: its old
    /// name is missing from what is read.
    fn print_as_saved(r: &Recipe, saved: &Json) -> String {
        let mut j = r.to_json(&Hooks::plain());
        for (b, was) in j["boxes"].as_array_mut().unwrap().iter_mut().zip(saved["boxes"].as_array().unwrap()) {
            if let (Some(now), Some(was)) = (b.get_mut("settings").and_then(Json::as_object_mut), was.get("settings").and_then(Json::as_object)) {
                now.retain(|k, _| was.contains_key(k));
            }
        }
        print_of(j)
    }

    fn print_of(mut j: Json) -> String {
        j.as_object_mut().unwrap().remove("graph_version");
        let mut h: u64 = 0xcbf29ce484222325;
        for b in j.to_string().bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        format!("{h:016x}")
    }

    /// Through text, as on disk.
    fn on_disk(j: &Json) -> Json {
        serde_json::from_str(&j.to_string()).unwrap()
    }

    /// The saved files, oldest first, with the number in each name.
    fn saved_files() -> Vec<(u32, PathBuf)> {
        let mut files: Vec<(u32, PathBuf)> = std::fs::read_dir(FOLDER)
            .unwrap()
            .filter_map(|e| {
                let p = e.ok()?.path();
                let n = p.file_name()?.to_str()?.strip_prefix('v')?.strip_suffix(".json")?.parse().ok()?;
                Some((n, p))
            })
            .collect();
        files.sort();
        files
    }

    /// Makes the file of every box, once: `SAVED_FILTERS_FILE=v2 cargo test -p fsb_engine write_the_file_of_every_box -- --ignored`.
    /// A file already there is never replaced: it is what the next builds are held to.
    #[test]
    #[ignore]
    fn write_the_file_of_every_box() {
        let name = std::env::var("SAVED_FILTERS_FILE").expect("name the file: SAVED_FILTERS_FILE=v1");
        let (json, print) = (PathBuf::from(FOLDER).join(format!("{name}.json")), PathBuf::from(FOLDER).join(format!("{name}.fingerprint")));
        assert!(!json.exists(), "{name} is already there");
        let r = every_box();
        let text = serde_json::to_string_pretty(&r.to_filters_json(&Hooks::plain(), "Fast STEM Browser", r.made_on())).unwrap();
        std::fs::create_dir_all(FOLDER).unwrap();
        std::fs::write(&json, text + "\n").unwrap();
        let back = read(&on_disk(&serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap())).unwrap();
        assert_eq!(back.fingerprint(), r.fingerprint());
        assert_eq!(stable_print(&back), stable_print(&r));
        std::fs::write(&print, format!("{}\n", stable_print(&r))).unwrap();
    }

    #[test]
    fn the_file_of_every_box_reads_back_as_it_was_made() {
        let r = every_box();
        let back = read(&on_disk(&r.to_filters_json(&Hooks::plain(), "test", r.made_on()))).unwrap();
        let (a, b) = (r.to_json(&Hooks::plain()), back.to_json(&Hooks::plain()));
        for (i, (x, y)) in a["boxes"].as_array().unwrap().iter().zip(b["boxes"].as_array().unwrap()).enumerate() {
            assert_eq!(x, y, "box {i}");
        }
        assert_eq!(a, b);
        assert_eq!(back.fingerprint(), r.fingerprint());
        assert_eq!(back.graph().nodes().len(), r.graph().nodes().len());
        assert_eq!(back.graph().wires().len(), r.graph().wires().len());
        // Every wire of a Mix keeps its settings.
        assert!(r.graph().wires().iter().any(|w| !w.v.is_empty()));
        assert!(back.graph().wires().iter().zip(r.graph().wires()).all(|(a, b)| format!("{:?}", a.v) == format!("{:?}", b.v)));
        assert_eq!(back.made_on().unwrap().name, "every box.emd");
        assert_eq!(back.made_on_shapes().len(), 2);
    }

    #[test]
    fn every_saved_file_still_loads_to_the_graph_it_was() {
        let files = saved_files();
        assert!(!files.is_empty(), "no saved filters in {FOLDER}");
        for (n, path) in files {
            let j: Json = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let r = read(&j).unwrap_or_else(|e| panic!("v{n}.json: {e}"));
            let kept = std::fs::read_to_string(path.with_extension("fingerprint")).unwrap();
            assert_eq!(print_as_saved(&r, &j), kept.trim(), "v{n}.json no longer loads to the graph it was: a filter's id, a setting's name or an input's or output's key has been changed; keep the old one in its old-names table");
        }
    }

    #[test]
    fn the_newest_saved_file_holds_every_box() {
        let (n, path) = saved_files().pop().unwrap();
        let j: Json = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let held: BTreeSet<&str> = j["boxes"].as_array().unwrap().iter().filter_map(|b| b["id"].as_str()).collect();
        let missing: Vec<&str> = Boxes::builtin().defs.iter().map(|d| d.id()).filter(|id| !held.contains(id)).collect();
        assert!(missing.is_empty(), "v{n}.json lacks {missing:?}: add them to every_box and make the next file with the ignored test write_the_file_of_every_box");
    }

    #[test]
    fn a_newer_version_and_what_is_not_filters_are_refused_whole() {
        let r = every_box();
        let good = on_disk(&r.to_filters_json(&Hooks::plain(), "test", None));
        assert!(read(&good).is_ok());
        let mut newer = good.clone();
        newer["graph_version"] = json!(VERSION + 1);
        assert_eq!(read(&newer).err(), Some(Load::Newer));
        assert_eq!(Load::Newer.to_string(), "Saved by a newer version");
        for not in [json!([1, 2]), json!({}), json!({ "hello": 1 }), json!({ "boxes": [] }), json!({ "layers": [] })] {
            assert_eq!(read(&not).err(), Some(Load::NotFilters), "{not}");
        }
        let mut other = good.clone();
        other["format"] = json!("Something else");
        assert_eq!(read(&other).err(), Some(Load::NotFilters));
        // A list a program of today saves with a file, and one of a newer version.
        let list = json!({ "recipe_version": fsb_save::RECIPE_VERSION + 1, "layers": [] });
        assert_eq!(read(&list).err(), Some(Load::Newer));
        // Without the filters' list of an image to read it against, a list is no filters.
        let list = json!({ "recipe_version": fsb_save::RECIPE_VERSION, "layers": [] });
        assert!(matches!(read(&list), Err(Load::Bad(_))));
        let mut unknown = good;
        unknown["boxes"][2]["id"] = json!("no_such_box");
        assert_eq!(read(&unknown).err().unwrap().to_string(), "No filter \"no_such_box\"");
    }

    #[test]
    fn a_setting_the_file_lacks_is_its_default() {
        let (g, _) = Graph::of_list(FileSpec::Follow, "HAADF", &[crate::filters::Layer::new(Registry::builtin().get("gaussian").unwrap(), &ImageInfo { w: 8, h: 8, ..Default::default() })]);
        let r = Recipe::new(g);
        let mut j = on_disk(&r.to_filters_json(&Hooks::plain(), "test", None));
        let at = j["boxes"].as_array().unwrap().iter().position(|b| b["id"] == json!("gaussian")).unwrap();
        j["boxes"][at]["settings"] = json!({});
        assert_eq!(read(&j).unwrap().fingerprint(), r.fingerprint());
        j["boxes"][at].as_object_mut().unwrap().remove("settings");
        assert_eq!(read(&j).unwrap().fingerprint(), r.fingerprint());
    }

    /// A filter with a setting that has been renamed.
    struct Renamed;
    impl Filter for Renamed {
        fn id(&self) -> &'static str {
            "renamed_test"
        }
        fn name(&self) -> &'static str {
            "Renamed"
        }
        fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
            vec![ParamDef { label: "Strength", kind: Kind::Num { min: 0.0, max: 10.0, log: false, int: false, unit: crate::filters::Unit::None }, default: Value::Num(1.0), show_if: None }]
        }
        fn summary(&self, _: &Params, _: &ImageInfo) -> String {
            String::new()
        }
        fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
            None
        }
        fn apply(&self, input: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
            Ok(input.data.to_vec())
        }
        fn old_keys(&self) -> &'static [(&'static str, &'static str)] {
            &[("power", "strength")]
        }
    }

    /// That filter's box with an output that has been renamed.
    struct RenamedOut(FilterBox);
    impl BoxDef for RenamedOut {
        fn id(&self) -> &'static str {
            "renamed_test"
        }
        fn name(&self) -> &'static str {
            "Renamed"
        }
        fn group(&self) -> &'static str {
            self.0.group()
        }
        fn inputs(&self) -> Vec<InputDef> {
            self.0.inputs()
        }
        fn outputs(&self, v: &Params, i: &[Vec<super::super::data::Feed>]) -> Vec<OutputDef> {
            self.0.outputs(v, i)
        }
        fn params(&self, i: &[Vec<super::super::data::Feed>]) -> Vec<ParamDef> {
            self.0.params(i)
        }
        fn shapes(&self, v: &Params, i: &[Vec<super::super::data::Feed>]) -> Vec<Shape> {
            self.0.shapes(v, i)
        }
        fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
            self.0.run(job, emit)
        }
        fn old_keys(&self) -> &'static [(&'static str, &'static str)] {
            &[("answer", "result"), ("picture", "image")]
        }
        fn old_settings(&self) -> &'static [(&'static str, &'static str)] {
            Renamed.old_keys()
        }
    }

    #[test]
    fn a_renamed_setting_input_and_output_are_found_by_their_old_names() {
        let mut boxes = Boxes::builtin();
        boxes.defs.push(Arc::new(RenamedOut(FilterBox(Arc::new(Renamed)))));
        let mut j = json!({
            "graph_version": VERSION, "format": FORMAT,
            "boxes": [
                { "file": "follow" },
                { "id": "renamed_test", "on": true, "settings": { "power": 4.5 } },
                { "id": "renamed_test", "on": true, "settings": { "strength": 2.0, "power": 9.0 } },
            ],
            "wires": [
                { "from": { "box": 0, "output": "HAADF" }, "to": { "box": 1, "input": "picture" }, "settings": {} },
                { "from": { "box": 1, "output": "answer" }, "to": { "box": 2, "input": "image" }, "settings": {} },
            ],
            "ends": [], "shown": null, "fitted": [],
        });
        let r = Recipe::from_json(&j, &boxes, &Hooks::plain()).unwrap();
        let v: Vec<f64> = r.graph().nodes().iter().filter_map(|n| if let Value::Num(x) = n.v.first()? { Some(*x) } else { None }).collect();
        // A name now beats an old one.
        assert_eq!(v, vec![4.5, 2.0]);
        assert_eq!(r.graph().wires().len(), 2);
        assert!(r.graph().wires().iter().all(|w| w.to.input == "image"));
        assert!(r.graph().wires().iter().any(|w| w.from.output == "result"));
        // Written again, it has the names now.
        let text = r.to_json(&Hooks::plain()).to_string();
        assert!(!text.contains("power") && !text.contains("answer") && !text.contains("picture"), "{text}");
        j["wires"][0]["to"]["input"] = json!("nonsense");
        assert!(Recipe::from_json(&j, &boxes, &Hooks::plain()).is_err());
    }

    #[test]
    fn what_the_filters_were_made_on_comes_back_as_the_shapes_they_had() {
        let r = every_box();
        let file = r.graph().nodes().iter().find(|n| matches!(n.what, What::File(FileSpec::Follow))).unwrap().id;
        let scan = Shape::FourD { scan: [16, 12], det: [64, 64], scan_step: Some((0.5, "nm".into())), det_step: None, convergence: Some(21.5), kv: Some(200.0), quad: true };
        let energy = EnergyAxis { offset: -10.0, dispersion: 0.25, unit: "eV".into(), channels: 2048, calibrated: true };
        let outs = vec![
            (OutRef::new(file, "HAADF"), OutputDef { key: "HAADF".into(), name: "HAADF".into(), kind: DataKind::Image }, r.made_on_shapes().remove(0).2),
            (OutRef::new(file, "4D scan"), OutputDef { key: "4D scan".into(), name: "4D scan".into(), kind: DataKind::FourD }, scan),
            (OutRef::new(file, "EELS"), OutputDef { key: "EELS".into(), name: "EELS".into(), kind: DataKind::SpectrumImage }, Shape::SpectrumImage { nx: 8, ny: 9, energy, step: Some((2.0, "nm".into())) }),
            (OutRef::new(file, "Sum"), OutputDef { key: "Sum".into(), name: "Sum".into(), kind: DataKind::Spectrum }, Shape::Spectrum { n: 2048, curves: 1, unit: "eV".into() }),
        ];
        let made = MadeOn::of(&r, "x.emd", &outs).unwrap();
        assert_eq!((made.kind, made.name.as_str(), made.outputs.len()), (FileKind::FourD, "x.emd", 4));
        let mut with = Recipe::new(r.graph().clone());
        with.made_on = Some(made);
        let back = read(&on_disk(&with.to_filters_json(&Hooks::plain(), "test", with.made_on()))).unwrap();
        let shapes = back.made_on_shapes();
        let file = back.graph().nodes().iter().find(|n| matches!(n.what, What::File(FileSpec::Follow))).unwrap().id;
        assert!(shapes.iter().all(|s| s.0.node == file && s.1.kind == s.2.kind()));
        assert_eq!(shapes.iter().map(|s| s.1.kind).collect::<Vec<_>>(), vec![DataKind::Image, DataKind::FourD, DataKind::SpectrumImage, DataKind::Spectrum]);
        for (a, b) in shapes.iter().zip(&outs) {
            assert_eq!(a.0.output, b.0.output);
            match (&a.2, &b.2) {
                (Shape::Image { info: x, frames: f, .. }, Shape::Image { info: y, frames: g, .. }) => assert_eq!((x.w, x.h, x.scale, &x.unit, f), (y.w, y.h, y.scale, &y.unit, g)),
                (x, y) => assert_eq!(format!("{x:?}"), format!("{y:?}")),
            }
        }
        // A list or a record from a saved image says nothing of where it was made.
        assert!(Recipe::new(r.graph().clone()).made_on_shapes().is_empty());
        assert_eq!(FileKind::of_outputs([DataKind::Image]).made_for(), "Made for an image file");
        assert_eq!(FileKind::of_outputs([DataKind::Spectrum]).made_for(), "Made for a spectrum file");
    }
}
