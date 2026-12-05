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
#[path = "filters_file_tests.rs"]
mod tests;
