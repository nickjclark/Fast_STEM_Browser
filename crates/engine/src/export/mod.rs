//! Saving and exporting what the viewer has open, with no GUI code. The window calls [`run`] on
//! a background thread. The test tool `export_check` (crates/devtools) calls the same function.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use openreadout_em::dm::DmDataset;
use rayon::prelude::*;
use fsb_save::render::{self, BarColour, Colormap, Contrast, Corner, RenderOptions, RgbaImage, ScaleBar};
use fsb_save::tiff::{self, TiffDepth, TiffOptions, U16Scaling};
use fsb_save::{Axis, BlockSource, Compression, Hdf5Options, IfExists, Job, Meta, PixelType, Recipe, RecipeLayer, SaveError, Signal, Source, save_hdf5};
use serde_json::{Value, json};

use crate::graph::{BoxId, DataKind, FileId, Files, Graph, Hooks, OnDisk, OutRef, OutputDef, SaveAs, Shape};
use crate::filters::video::{self, LayerFailure};
pub use crate::filters::outputs_of;
use crate::filters::{ImageInfo, Layer, Value as LayerValue};
use crate::task::Stop;
pub use crate::reader::Cal;
use crate::reader::{self, Px};

mod frames;
use frames::{FrameMaker, ProcessedFrames, process_frames};
pub mod series;
mod source_info;

pub use source_info::source_info;
pub(crate) use source_info::{dm_info, emd_info, hspy_info, tiff_info};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    Hspy,
    Tiff { ty: TiffType },
    Png,
    Clipboard,
}

/// How a TIFF holds the pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TiffType {
    /// The data's own type, as it is: a 16-bit image stays 16-bit, a filtered result 32-bit float.
    /// 64-bit numbers and 8-bit signed integers go as 32-bit floats: ImageJ and Fiji can't read
    /// the first and read the second as unsigned.
    #[default]
    Own,
    Float32,
    /// 16-bit integers, the data's range scaled to 0 to 65535.
    Scaled16,
}

/// One way of saving the capture as TIFF, with what it would cost: for the dialog.
#[derive(Clone, Debug, PartialEq)]
pub struct TiffChoice {
    pub ty: TiffType,
    /// The type in the file: "uint16", "float32", ...
    pub type_name: &'static str,
    pub scaled: bool,
    /// Rounding error, root mean square, as a share of the image's spread (standard deviation),
    /// in percent: 0 when every value is kept. A fast estimate from a sample of the frame shown;
    /// NaN when that frame's filtered result isn't made yet.
    pub loss_pct: f64,
    /// The pixels in the file, every frame.
    pub bytes: u64,
}

impl TiffChoice {
    /// "uint16 (0% information loss, 32.0 MB)".
    pub fn label(&self) -> String {
        let p = self.loss_pct;
        if p.is_nan() {
            let b = self.bytes as f64;
            let size = if b >= 1e9 { format!("{:.1} GB", b / 1e9) } else { format!("{:.1} MB", b / 1e6) };
            return format!("{}{} (loss not known yet, {size})", self.type_name, if self.scaled { ", scaled" } else { "" });
        }
        let pct = if p == 0.0 {
            "0%".to_string()
        } else if p < 1e-4 {
            "under 0.0001%".to_string()
        } else {
            let decimals = (1 - p.log10().floor() as i32).max(0) as usize;
            format!("{p:.decimals$}%")
        };
        let b = self.bytes as f64;
        let size = if b >= 1e9 { format!("{:.1} GB", b / 1e9) } else { format!("{:.1} MB", b / 1e6) };
        format!("{}{} ({pct} information loss, {size})", self.type_name, if self.scaled { ", scaled" } else { "" })
    }
}

/// The TIFF choices for saving `c` as `what`: its own type first, then 32-bit float and 16-bit
/// scaled where they differ from it (16-bit scaled isn't offered for 8- and 16-bit data, which
/// it can't make smaller).
pub fn tiff_choices(c: &Capture, what: What) -> Vec<TiffChoice> {
    let made = what == What::Processed || c.made.is_some();
    let file_own: &'static str = if made { "float32" } else { own_type_name(&c.own_type) };
    let own = if matches!(file_own, "float64" | "int8") { "float32" } else { file_own };
    let bytes_of = |name: &str| -> u64 {
        let per = match name {
            "uint8" | "int8" => 1,
            "uint16" | "int16" => 2,
            "float64" => 8,
            _ => 4,
        };
        let i = if what == What::Processed { result_info(&c.graph, c.files.as_ref(), c.following.as_ref(), &c.out).unwrap_or_else(|| c.info.clone()) } else { c.info.clone() };
        (i.w * i.h * c.total_frames.max(1) * per) as u64
    };
    let integer = own.contains("int");
    // The frame shown, as it would be saved.
    let n = c.info.w * c.info.h;
    let frame = c.frame.min(c.nframes.saturating_sub(1));
    let processed = what == What::Processed && !c.graph.route(&c.out).rows.is_empty();
    let shown = processed.then(|| c.finished.get(frame).cloned().flatten()).flatten();
    let px: &[f32] = match &shown {
        Some(f) => f,
        None => c.data.get(frame * n..(frame + 1) * n).unwrap_or(&[]),
    };
    let step = (px.len() / 65536).max(1);
    let sample: Vec<f64> = px.iter().step_by(step).map(|v| *v as f64).filter(|v| v.is_finite()).collect();
    let mean = sample.iter().sum::<f64>() / sample.len().max(1) as f64;
    let sd = (sample.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / sample.len().max(1) as f64).sqrt();
    // A filtered frame not made yet: what the unfiltered image would lose says nothing about it.
    let known = !processed || shown.is_some();
    let pct = |rms: f64| if !known { f64::NAN } else if sd > 0.0 && rms > 0.0 { 100.0 * rms / sd } else { 0.0 };
    // Integers above 2^24 and 64-bit floats lose their last bits as 32-bit floats.
    let float_rms = (sample.iter().map(|v| {
        let e = if integer && v.abs() < 16_777_216.0 { 0.0 } else { v.abs() * f32::EPSILON as f64 / 2.0 };
        e * e
    }).sum::<f64>() / sample.len().max(1) as f64).sqrt();
    let own_loss = if file_own == "float64" { pct(float_rms) } else { 0.0 };
    let mut out = vec![TiffChoice { ty: TiffType::Own, type_name: own, scaled: false, loss_pct: own_loss, bytes: bytes_of(own) }];
    if own != "float32" {
        out.push(TiffChoice { ty: TiffType::Float32, type_name: "float32", scaled: false, loss_pct: pct(float_rms), bytes: bytes_of("float32") });
    }
    if !matches!(own, "uint8" | "int8" | "uint16" | "int16") {
        let (lo, hi) = sample.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
        let level = if hi > lo { (hi - lo) / 65535.0 } else { 0.0 };
        // Whole numbers a level or more apart all keep their own level.
        let rms = if integer && level <= 1.0 { 0.0 } else { level / 12f64.sqrt() };
        out.push(TiffChoice { ty: TiffType::Scaled16, type_name: "uint16", scaled: true, loss_pct: pct(rms), bytes: bytes_of("uint16") });
    }
    out
}

/// The reader's name for a pixel type, as a fixed string ("float32" when not known).
fn own_type_name(name: &str) -> &'static str {
    ["uint8", "int8", "uint16", "int16", "uint32", "int32", "float32", "float64"].into_iter().find(|n| *n == name).unwrap_or("float32")
}

/// The original pixels, or the result of the layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum What {
    Original,
    Processed,
}

/// How a picture (PNG or clipboard) looks.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    /// Its colours: the map, the limits, gamma, and plain, log or about zero, as on screen.
    pub look: fsb_colormaps::Look,
    pub scale_bar: bool,
    /// Use these percentiles of the data instead of the look's limits.
    pub percentiles: Option<(f64, f64)>,
}

impl Look {
    /// A plain look with its limits at these percentiles of the data.
    pub fn at_percentiles(map: Colormap, gamma: f32, low: f64, high: f64, scale_bar: bool) -> Look {
        Look { look: fsb_colormaps::Look { map, lo: 0.0, hi: 0.0, gamma, mode: fsb_colormaps::Mode::Plain }, scale_bar, percentiles: Some((low, high)) }
    }

    /// What the picture is drawn with.
    pub(crate) fn options(&self, scale_bar: Option<ScaleBar>) -> RenderOptions {
        let l = self.look;
        let contrast = self.percentiles.map_or(Contrast::Range { min: l.lo, max: l.hi }, |(low, high)| Contrast::Percentile { low, high });
        RenderOptions { colormap: l.map, contrast, gamma: l.gamma, mode: l.mode, scale_bar, frame: 0 }
    }
}

/// Everything needed to save, copied from the window so it can keep working.
#[derive(Clone)]
pub struct Request {
    /// Where to save. Unused for the clipboard.
    pub path: PathBuf,
    pub if_exists: IfExists,
    pub format: Format,
    pub what: What,
    /// Save every channel of the file (original data only).
    pub all_channels: bool,
    pub file: PathBuf,
    pub file_key: u64,
    pub channel: usize,
    /// The frame on screen, for pictures.
    pub frame: usize,
    /// Frames the viewer holds in `data`. The file can have more: a processed save covers them all.
    pub nframes: usize,
    pub info: ImageInfo,
    /// The frames as the viewer holds them.
    pub data: Arc<Vec<f32>>,
    /// The graph, and the output of it saved: for the original, the file's channel itself.
    pub graph: Arc<Graph>,
    pub out: OutRef,
    /// What the graph's files are read through, and the file a box that follows the browser
    /// reads: this one.
    pub files: Arc<dyn Files>,
    pub following: Option<FileId>,
    /// Frames the viewer has already processed with this graph.
    pub finished: Vec<Option<Arc<Vec<f32>>>>,
    pub look: Look,
    pub threads: usize,
    /// The image was made in the viewer (a 4D-STEM result), not read from the file: what it is
    /// called. Its pixels are `data`; the file isn't read.
    pub made: Option<String>,
    /// A pixel size set by hand in the viewer, in nm: saved in place of the file's.
    pub pixel_size: Option<f64>,
}

/// What the user chose to save, copied when they chose Save. The save uses this copy, so
/// selecting another image, frame or channel while a dialog is open changes nothing.
#[derive(Clone)]
pub struct Capture {
    pub file: PathBuf,
    pub file_key: u64,
    pub channel: usize,
    /// The frame on screen, for pictures.
    pub frame: usize,
    pub nframes: usize,
    pub info: ImageInfo,
    pub data: Arc<Vec<f32>>,
    /// See [`Request::graph`]: `out` is the end of the channel's filters.
    pub graph: Arc<Graph>,
    pub out: OutRef,
    pub files: Arc<dyn Files>,
    pub following: Option<FileId>,
    pub finished: Vec<Option<Arc<Vec<f32>>>>,
    /// Outputs the engine holds at full size for the frame on screen, each with its pixels: what
    /// is saved when it is the output chosen.
    pub held: Vec<(OutRef, Arc<Vec<f32>>)>,
    /// Frames in the file, which can be more than the viewer holds (`nframes`).
    pub total_frames: usize,
    /// The layers' result was on screen.
    pub shows_processed: bool,
    /// How the image on screen is coloured: the map, the limits, gamma, and plain, log or about
    /// zero.
    pub look: fsb_colormaps::Look,
    /// For saving what was not on screen (the original while the result shows, or the other way
    /// round): the image's own map, gamma and scale, plain or log. Its limits are `percentiles`
    /// of the data saved.
    pub unseen: fsb_colormaps::Look,
    pub percentiles: (f64, f64),
    /// For saving a box's Removed output: the residual's map and gamma, about zero, as on screen.
    pub removed: fsb_colormaps::Look,
    pub threads: usize,
    /// See [`Request::made`].
    pub made: Option<String>,
    /// See [`Request::pixel_size`].
    pub pixel_size: Option<f64>,
    /// Where the channel's filters end on screen: the output the frames the viewer has already
    /// processed (`finished`) are of.
    pub line_end: OutRef,
    /// What the picture shows and what else can be saved from it, each with its name; `out` is
    /// one of them. Empty for a tool's capture.
    pub choices: Vec<(String, OutRef)>,
    /// The file's pixel type ("uint16", "float32", ...), for the TIFF choices.
    pub own_type: String,
}

impl Capture {
    /// The filters made a list of `layers` on the channel: for tools and tests.
    pub fn set_list(&mut self, layers: &[Layer]) {
        (self.graph, self.out, self.files, self.following) = list_on(&self.file, self.file_key, &self.info, self.info.channels.len(), self.total_frames, &self.data, layers);
        self.line_end = self.out.clone();
        self.choices.clear();
    }

    /// Save what the `i`-th of the choices is. The frames the viewer has processed are of the
    /// line's end, and the contrast on screen is the picture's: another output has neither.
    pub fn choose(&mut self, i: usize) {
        if let Some((_, out)) = self.choices.get(i) {
            self.out = out.clone();
        }
    }

    /// Which of the choices `out` is, if it is one.
    pub fn chosen(&self) -> Option<usize> {
        self.choices.iter().position(|c| c.1 == self.out)
    }

    /// The name of the saved output, when it is a box's.
    pub fn out_name(&self) -> Option<&str> {
        let i = self.chosen()?;
        matches!(self.graph.node(self.out.node).map(|n| &n.what), Some(crate::graph::What::Box(_))).then(|| self.choices[i].0.as_str())
    }

    /// The saved output is the line's end, which the viewer has worked on and shows.
    fn at_line_end(&self) -> bool {
        self.out == self.line_end
    }

    /// The key of the file's own channel in the graph.
    pub fn channel_key(&self) -> String {
        let keys = crate::graph::keys_for(&self.info.channels, self.info.channels.len().max(self.channel + 1));
        keys[self.channel.min(keys.len() - 1)].clone()
    }

    /// One save for each box that saves in the graph, beside `chosen`: its name with the box's
    /// ending, in the box's format. A name already taken is kept and the new file gets another.
    pub fn save_box_requests(&self, chosen: &Path, scale_bar: bool) -> Vec<Request> {
        let stem = chosen.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        self.graph
            .savers()
            .into_iter()
            .map(|(id, how, from)| {
                let (format, ext) = match how {
                    SaveAs::Hspy => (Format::Hspy, "hspy"),
                    SaveAs::Tiff => (Format::Tiff { ty: TiffType::Own }, "tif"),
                    SaveAs::Png => (Format::Png, "png"),
                };
                let path = chosen.with_file_name(format!("{stem}{}.{ext}", self.graph.ending_of(id)));
                let mut c = self.clone();
                c.out = from.clone();
                let route = c.graph.route(&from);
                let own = route.rows.is_empty() && from.output == self.channel_key() && matches!(c.graph.node(from.node).map(|n| &n.what), Some(crate::graph::What::File(_)));
                c.request(format, if own { What::Original } else { What::Processed }, false, path, IfExists::KeepBoth, scale_bar)
            })
            .collect()
    }

    /// The filters saved, as a list: the rows from the file's channel to `out`.
    pub fn layers(&self) -> Vec<Layer> {
        self.graph.list(&self.out)
    }

    /// How many filters are switched on between the file's channel and `out`: none, and the
    /// processed image is the original.
    pub fn filters_on(&self) -> usize {
        self.graph.route(&self.out).rows.iter().filter(|r| self.graph.node(r.node).is_some_and(|n| n.on)).count()
    }

    /// The save of this image with the options chosen in the dialog.
    pub fn request(&self, format: Format, what: What, all_channels: bool, path: PathBuf, if_exists: IfExists, scale_bar: bool) -> Request {
        let processed = what == What::Processed;
        // The contrast on screen if that is what is saved, otherwise the same percentiles of
        // the data being saved.
        let on_screen = if processed { self.shows_processed && self.at_line_end() } else { !self.shows_processed };
        let removed = processed && self.out.output == crate::graph::REMOVED;
        let look = if removed { self.removed } else if on_screen { self.look } else { self.unseen };
        Request {
            path,
            if_exists,
            format,
            what,
            all_channels,
            file: self.file.clone(),
            file_key: self.file_key,
            channel: self.channel,
            frame: self.frame,
            nframes: self.nframes,
            info: self.info.clone(),
            data: self.data.clone(),
            graph: self.graph.clone(),
            // The original is what the filters start from.
            out: if processed { self.out.clone() } else { self.graph.route(&self.out).start.unwrap_or_else(|| self.out.clone()) },
            files: self.files.clone(),
            following: self.following.clone(),
            finished: if !processed {
                Vec::new()
            } else if self.at_line_end() {
                self.finished.clone()
            } else {
                // What the engine holds of this output, for the frame on screen.
                match self.held.iter().find(|h| h.0 == self.out) {
                    Some(h) => {
                        let mut done = vec![None; self.nframes.max(self.frame + 1)];
                        done[self.frame] = Some(h.1.clone());
                        done
                    }
                    None => Vec::new(),
                }
            },
            look: Look { look, scale_bar, percentiles: if removed { Some((0.2, 99.8)) } else { (!on_screen).then_some(self.percentiles) } },
            threads: self.threads,
            made: self.made.clone(),
            pixel_size: self.pixel_size,
        }
    }

    /// One save for each output of the layer [`outputs_of`] finds (a Bragg filter with lattices):
    /// its first output in the file chosen, then the others beside it, each with its own ending
    /// (`name_lattice1.ext`, ..., `name_rest.ext`). Frames the viewer already made, and the
    /// contrast on screen, are used only for the output they were made with. Without such a
    /// layer, the one save.
    pub fn each_output(&self, format: Format, path: PathBuf, if_exists: IfExists, scale_bar: bool) -> Vec<Request> {
        let r = self.request(format, What::Processed, false, path, if_exists, scale_bar);
        let layers = self.layers();
        let Some((i, outs)) = outputs_of(&layers) else { return vec![r] };
        let now = layers[i].params[outs.setting].choice();
        let stem = r.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let ext = r.path.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
        // The file chosen was confirmed in the system's dialog; the others beside it are replaced
        // likewise, or kept beside under a new name, so the set never stops part way.
        let others = if if_exists == IfExists::Refuse { IfExists::KeepBoth } else { if_exists };
        outs.each
            .into_iter()
            .map(|(out, tail, _, _)| {
                let mut q = r.clone();
                // The row's Output changed as the Filters panel changes it.
                let mut params = layers[i].params.clone();
                params[outs.setting] = LayerValue::Choice(out);
                let mut g = (*r.graph).clone();
                q.out = g.set_row(&r.out, BoxId(layers[i].id), params);
                q.graph = Arc::new(g);
                if !tail.is_empty() {
                    q.path = r.path.with_file_name(format!("{stem}{tail}{ext}"));
                    q.if_exists = others;
                }
                if out != now {
                    q.finished = Vec::new();
                    q.look = Look { look: self.unseen, percentiles: Some(self.percentiles), ..q.look };
                }
                q
            })
            .collect()
    }
}


/// What a finished save produced.
#[derive(Debug, Default)]
pub struct Outcome {
    pub path: Option<PathBuf>,
    pub bytes: u64,
    pub notes: Vec<String>,
    /// For the clipboard.
    pub image: Option<RgbaImage>,
}

/// Progress for the window: fraction done and what is happening.
pub type Status = Arc<Mutex<(f64, String)>>;

/// What the source file says about one of its images.
#[derive(Clone, Debug, Default)]
pub struct SourceInfo {
    pub title: String,
    pub y: Cal,
    pub x: Cal,
    pub frame: Cal,
    pub original: Value,
    pub beam_kv: Option<f64>,
    /// The facts Info shows, read as Info reads them ([`crate::metadata::read`]), so a saved file
    /// keeps them where HyperSpy and the viewer look.
    pub facts: Facts,
}

/// Dwell time, detector, magnification and when an image was acquired, for a saved file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Facts {
    pub dwell_s: Option<f64>,
    pub detector: Option<String>,
    pub magnification: Option<f64>,
    /// "YYYY-MM-DD" and "HH:MM:SS", as HyperSpy writes them.
    pub date: Option<String>,
    pub time: Option<String>,
}

/// The filters from the file's channel to `out`, in the form stored in saved files, each
/// setting under its name.
pub fn recipe_of(graph: &Graph, out: &OutRef, info: &ImageInfo) -> Result<Recipe, String> {
    let layers = graph.list(out);
    let mut out = Vec::with_capacity(layers.len());
    for l in &layers {
        let defs = l.filter.params(info);
        if defs.len() != l.params.len() {
            return Err(format!("{}: {} settings for {} names, so they can't be stored safely", l.filter.name(), l.params.len(), defs.len()));
        }
        let mut settings = BTreeMap::new();
        for (d, p) in defs.iter().zip(&l.params) {
            if settings.insert(d.key(), crate::graph::recipe_value(p)).is_some() {
                return Err(format!("{}: two settings share the name \"{}\", so they can't be stored safely", l.filter.name(), d.key()));
            }
        }
        out.push(RecipeLayer { filter: l.filter.id().to_string(), on: l.on, settings, about: l.filter.about(), model: l.filter.model_ref() });
    }
    Ok(Recipe { layers: out })
}

/// How a saved file records what was done to its image.
#[derive(Clone)]
pub enum Record {
    /// The filters from the file's channel to the output, when that is a plain line of them.
    List(Recipe),
    /// The part of the graph behind the output as JSON ([`crate::graph::Recipe::to_json`]), with
    /// the output shown, when it is more than a plain line.
    Graph(Value),
}

/// The record of what made `out`: its list of filters if the graph behind it is a plain line,
/// else that graph.
pub fn record_of(graph: &Graph, out: &OutRef, info: &ImageInfo) -> Result<Record, String> {
    let mut behind = crate::graph::Recipe::new(graph.behind(out));
    if !behind.is_graph() {
        return recipe_of(graph, out, info).map(Record::List);
    }
    behind.show(Some(out.clone()));
    Ok(Record::Graph(behind.to_json(&Hooks::plain())))
}

// ---------------------------------------------------------------- old records
// Reading a record written before the graph form: a list of filters, with the names and settings
// those versions used.

/// The filters in a saved file's record ([`recipe_of`]) as layers for an image `info`: each
/// setting by its name, one the record lacks at its default, and settings stored by an earlier
/// version made into what they mean now ([`Filter::upgrade`](crate::filters::Filter::upgrade),
/// and Strain's spots from a lattice in the list, [`spots_from_old_lattice`](crate::filters::gpa::spots_from_old_lattice)).
/// A filter that is no longer there, or a setting of the wrong kind, is refused.
pub fn layers_of_recipe(recipe: &Recipe, reg: &crate::filters::Registry, info: &ImageInfo) -> Result<Vec<Layer>, String> {
    let mut out = Vec::with_capacity(recipe.layers.len());
    for r in &recipe.layers {
        let (filter, renamed) = reg.by_name(&r.filter).ok_or_else(|| format!("No filter \"{}\"", r.filter))?;
        let mut layer = Layer::new(filter.clone(), info);
        for (i, v) in renamed {
            layer.params[i] = v;
        }
        for (d, p) in filter.params(info).iter().zip(layer.params.iter_mut()) {
            let key = d.key();
            let Some(v) = crate::filters::stored_as(&key, filter.old_keys()).find_map(|k| r.settings.get(k)) else { continue };
            *p = crate::graph::value_of_recipe(v, p).ok_or_else(|| format!("{}: \"{}\" is not the kind of setting it was", filter.name(), d.key()))?;
        }
        filter.upgrade(&mut layer.params);
        layer.on = r.on;
        out.push(layer);
    }
    // Strain (GPA) took its spots from a lattice in the list then.
    crate::filters::gpa::spots_from_old_lattice(&mut out, info);
    Ok(out)
}

// ---------------------------------------------------------------- what the source file says

/// The details of an image made in the viewer, from what the viewer knows: its name, its pixel
/// size, and the file it was made from.
fn made_info(r: &Request, title: &str) -> SourceInfo {
    let axis = || reader::Cal { scale: r.info.scale.filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(1.0), offset: 0.0, unit: if r.info.calibrated() { r.info.unit.clone() } else { String::new() } };
    let cal = reader::Calibration { y: axis(), x: axis(), frame: reader::Cal::default() }.in_nm();
    let from = r.file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let original = serde_json::json!({ "Made in the viewer": title, "From": from });
    SourceInfo { title: title.to_string(), y: cal.y, x: cal.x, frame: cal.frame, original, beam_kv: None, facts: Facts::default() }
}

fn pixel_type(p: Px) -> PixelType {
    match p {
        Px::U8 => PixelType::U8,
        Px::I8 => PixelType::I8,
        Px::U16 => PixelType::U16,
        Px::I16 => PixelType::I16,
        Px::U32 => PixelType::U32,
        Px::I32 => PixelType::I32,
        Px::F32 => PixelType::F32,
        Px::F64 => PixelType::F64,
    }
}

// ---------------------------------------------------------------- saving

fn signal<'a>(title: &str, ty: PixelType, n: usize, h: usize, w: usize, pixels: Source<'a>, src: &SourceInfo, file: &Path, record: Option<Record>) -> Signal<'a> {
    let (mut shape, mut axes) = (
        vec![h, w],
        vec![Axis::new("y", src.y.scale, src.y.offset, &src.y.unit, false), Axis::new("x", src.x.scale, src.x.offset, &src.x.unit, false)],
    );
    if n > 1 {
        shape.insert(0, n);
        axes.insert(0, Axis::new("frame", src.frame.scale, src.frame.offset, &src.frame.unit, true));
    }
    let mut s = Signal::new(title, ty, shape, axes, pixels);
    s.metadata.set("General.original_filename", Meta::Str(file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()));
    if let Some(kv) = src.beam_kv {
        s.metadata.set("Acquisition_instrument.TEM.beam_energy", Meta::Float(kv));
    }
    // Where HyperSpy's own readers put them. HyperSpy has no place for an image's detector, so
    // it goes beside them, where the viewer reads it back.
    let f = &src.facts;
    if let Some(d) = f.dwell_s {
        s.metadata.set("Acquisition_instrument.TEM.dwell_time", Meta::Float(d));
    }
    if let Some(m) = f.magnification {
        s.metadata.set("Acquisition_instrument.TEM.magnification", Meta::Float(m));
    }
    if let Some(d) = &f.detector {
        s.metadata.set("Acquisition_instrument.TEM.detector", Meta::Str(d.clone()));
    }
    if let Some(d) = &f.date {
        s.metadata.set("General.date", Meta::Str(d.clone()));
    }
    if let Some(t) = &f.time {
        s.metadata.set("General.time", Meta::Str(t.clone()));
    }
    s.original_metadata = Meta::from_json(&src.original);
    match record {
        Some(Record::List(r)) => s.recipe = Some(r),
        Some(Record::Graph(g)) => s.graph = Some(g),
        None => {}
    }
    s
}

fn err(e: SaveError) -> String {
    match e {
        SaveError::Cancelled => "Cancelled".to_string(),
        other => other.to_string(),
    }
}

/// One channel's pixels, as bytes in their own type.
struct Pixels {
    title: String,
    ty: PixelType,
    frames: usize,
    h: usize,
    w: usize,
    bytes: Vec<u8>,
    info: SourceInfo,
}

/// Why a save stopped: which layer failed, and where.
fn failure_text(e: &LayerFailure, frame: usize, total: usize) -> String {
    let place = if total > 1 { format!("frame {} of {total}", frame + 1) } else { "this image".to_string() };
    format!("{} could not run on {place}: {}. Nothing was saved.", e.layer, e.message)
}

/// The files a save reads: the file as the viewer has it, each channel known by its key in
/// `keys` and taken to be like `info` with `frames` frames, with the frames of the channel shown
/// that the viewer holds (`data`) handed over. Anything else is read from disk, a batch of frames
/// at a time.
pub fn held_files(file: &FileId, keys: &[String], info: &ImageInfo, frames: usize, data: Arc<Vec<f32>>) -> Arc<dyn Files> {
    held_files_with(file, keys, info, frames, data, &[])
}

/// What a file has besides its image channels: a 4D file's scan and a file's spectrum images, as
/// the file says. Opens the file's header; a file of a kind that has none gives nothing.
pub fn scans_of(file: &FileId) -> Vec<(OutputDef, Shape)> {
    if !crate::formats::of(&file.path).is_some_and(|f| f.fourd() != crate::formats::FourD::No || f.spectra()) {
        return Vec::new();
    }
    OnDisk::new().outputs(file).into_iter().filter(|o| o.0.kind != DataKind::Image).collect()
}

/// As [`held_files`], with the file's scan and spectrum images (`more`, as [`scans_of`] gives
/// them) told, so that a graph that starts from them can be saved. A channel whose key is one of
/// theirs is the rough picture of the file's scan: it is told as the scan, and `data` is not its.
pub fn held_files_with(file: &FileId, keys: &[String], info: &ImageInfo, frames: usize, data: Arc<Vec<f32>>, more: &[(OutputDef, Shape)]) -> Arc<dyn Files> {
    let mut disk = OnDisk::new().reading_ahead();
    disk.tell_like(file, keys, info, frames);
    disk.tell_also(file, more);
    if let Some(key) = keys.get(info.channel).filter(|key| !more.iter().any(|m| m.0.key == **key)) {
        disk.hold_series(file, key, info.w, info.h, data);
    }
    Arc::new(disk)
}

/// A Filters list on the channel shown of a file as the viewer has it: the graph, its end, the
/// files ([`held_files`]) and the file followed.
/// `channels`: how many the file has, at least.
fn list_on(file: &Path, key: u64, info: &ImageInfo, channels: usize, frames: usize, data: &Arc<Vec<f32>>, layers: &[Layer]) -> (Arc<Graph>, OutRef, Arc<dyn Files>, Option<FileId>) {
    let keys = crate::graph::keys_for(&info.channels, channels.max(info.channel + 1));
    let id = FileId { key, path: file.to_path_buf(), version: 0 };
    let (g, out) = Graph::of_list(crate::graph::FileSpec::Follow, &keys[info.channel], layers);
    let files = held_files(&id, &keys, info, frames, data.clone());
    (Arc::new(g), out, files, Some(id))
}

impl Request {
    /// The filters saved made a list of `layers` on the channel: for tools and tests. The frames
    /// in `data` are handed over; the file says how many more there are, and how many channels.
    pub fn set_list(&mut self, layers: &[Layer]) {
        let im = reader::open(&self.file, self.channel).ok();
        let frames = im.as_ref().map_or(0, |im| im.frames).max(self.nframes).max(1);
        let channels = im.as_ref().map_or(0, |im| im.channels.len());
        (self.graph, self.out, self.files, self.following) = list_on(&self.file, self.file_key, &self.info, channels, frames, &self.data, layers);
    }
}

/// What an output of a graph will be, if it is an image.
fn result_info(graph: &Graph, files: &dyn Files, following: Option<&FileId>, out: &OutRef) -> Option<ImageInfo> {
    graph.shapes(files, following).into_iter().find(|s| s.0 == *out).and_then(|s| match s.2 {
        Shape::Image { info, .. } => Some(info),
        _ => None,
    })
}

/// The files of `files` with a pixel 1 long, and a scan's or a spectrum image's step 1 long: what a
/// graph makes of them says how many times larger its pixels are.
struct UnitPixels<'a>(&'a dyn Files);

impl Files for UnitPixels<'_> {
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)> {
        let mut outs = self.0.outputs(file);
        for o in &mut outs {
            match &mut o.1 {
                Shape::Image { info, .. } => info.scale = Some(1.0),
                Shape::FourD { scan_step, .. } => *scan_step = Some((1.0, scan_step.take().map(|s| s.1).unwrap_or_default())),
                Shape::SpectrumImage { step, .. } => *step = Some((1.0, step.take().map(|s| s.1).unwrap_or_default())),
                _ => {}
            }
        }
        outs
    }
    fn image(&self, file: &FileId, output: &str, frame: usize) -> Result<crate::filters::Plane, String> {
        self.0.image(file, output, frame)
    }
}

/// Run a save, turning a crash inside it into an ordinary failure with a message.
pub fn guarded<T>(work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|crash| {
        let why = crash.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| crash.downcast_ref::<String>().cloned());
        Err(match why {
            Some(w) => format!("it stopped unexpectedly ({w})"),
            None => "it stopped unexpectedly".to_string(),
        })
    })
}

/// Tells the cancel watcher to end, however the save ends.
struct EndWatcher(Arc<AtomicBool>);

impl Drop for EndWatcher {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// `info` with the pixel size set by hand, if there is one.
fn hand_calibrated(mut info: SourceInfo, nm: Option<f64>) -> SourceInfo {
    if let Some(nm) = nm {
        let cal = reader::Cal { scale: nm, offset: 0.0, unit: "nm".into() };
        (info.x, info.y) = (cal.clone(), cal);
    }
    info
}

/// The processed image's size and pixel size, which crop, bin and rotate change, and how many
/// times larger its pixels are than the file's.
fn processed_info(r: &Request) -> (ImageInfo, f64) {
    let out = result_info(&r.graph, r.files.as_ref(), r.following.as_ref(), &r.out).unwrap_or_else(|| r.info.clone());
    let k = result_info(&r.graph, &UnitPixels(r.files.as_ref()), r.following.as_ref(), &r.out).and_then(|i| i.scale).unwrap_or(1.0);
    (out, k)
}

/// `info` with pixels `k` times larger.
fn grown(mut info: SourceInfo, k: f64) -> SourceInfo {
    if k != 1.0 {
        info.x.scale *= k;
        info.y.scale *= k;
    }
    info
}

/// Save or export. Runs until done, failed or cancelled; call it on a background thread.
pub fn run(r: &Request, cancel: Arc<AtomicBool>, status: Status) -> Result<Outcome, String> {
    let src = match &r.made {
        Some(t) => made_info(r, t),
        // A 4D file has no metadata to copy: it is saved with the facts the window has.
        None => match source_info(&r.file, r.channel) {
            Err(_) if crate::formats::of(&r.file).is_some_and(|f| f.fourd() != crate::formats::FourD::No) => made_info(r, r.info.channels.get(r.channel).map_or("Sum", |c| c.as_str())),
            found => found?,
        },
    };
    let src = hand_calibrated(src, r.pixel_size);
    let (w, h) = (r.info.w, r.info.h);
    let picture = matches!(r.format, Format::Png | Format::Clipboard);
    let needs_processing = r.what == What::Processed;
    let share = if needs_processing && picture { 0.8 } else { 0.0 };
    let stage = if needs_processing && !picture { "Processing and writing" } else { "Writing" };
    let st2 = status.clone();
    let job = Job::with_progress(move |p| {
        *st2.lock().unwrap() = (share + (1.0 - share) * p.fraction(), stage.to_string());
    });
    // Pass a cancel from the window on to the writer.
    let finished = Arc::new(AtomicBool::new(false));
    let stop_frames = Arc::new(AtomicBool::new(false));
    let end_watcher = EndWatcher(finished.clone());
    let (j2, c2, f2, s2) = (job.clone(), cancel.clone(), finished.clone(), stop_frames.clone());
    let watcher = std::thread::spawn(move || {
        while !f2.load(Ordering::Relaxed) {
            if c2.load(Ordering::Relaxed) {
                s2.store(true, Ordering::Relaxed);
                j2.cancel();
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    });
    let result = (|| -> Result<Outcome, String> {
        // The channel's name as the viewer shows it. The detector alone is often shared.
        let name = match &r.made {
            Some(t) => t.clone(),
            None => r.info.channels.get(r.channel).cloned().unwrap_or_else(|| src.title.clone()),
        };
        // Pixels, as bytes in their own type.
        let mut channels: Vec<Pixels> = Vec::new();
        let mut stream: Option<ProcessedFrames> = None;
        match r.what {
            What::Processed => {
                // The file says how many frames there are; the viewer may hold fewer. An image
                // made in the viewer has only the frames it holds.
                let total = if r.made.is_some() {
                    r.nframes.max(1)
                } else {
                    let im = reader::open(&r.file, r.channel)?;
                    if (im.w, im.h) != (w, h) || im.frames.max(1) < r.nframes {
                        return Err("The image in the file has changed since it was opened".into());
                    }
                    im.frames.max(1)
                };
                // At the result's size and pixel size.
                let (out, k) = processed_info(r);
                let (w, h, info) = (out.w, out.h, grown(src.clone(), k));
                if picture {
                    let d = process_frames(r, r.frame..r.frame + 1, total, &stop_frames, &status, share)?;
                    if d.len() != w * h {
                        return Err(format!("The filters gave {} values for a {w} x {h} image", d.len()));
                    }
                    channels.push(Pixels { title: name.clone(), ty: PixelType::F32, frames: 1, h, w, bytes: bytemuck_bytes(&d), info });
                } else {
                    stream = Some(ProcessedFrames::start(r, total, stop_frames.clone())?);
                    channels.push(Pixels { title: name.clone(), ty: PixelType::F32, frames: total, h, w, bytes: Vec::new(), info });
                }
            }
            What::Original if r.made.is_some() => {
                let n = r.nframes.max(1);
                let d = &r.data[..(n * w * h).min(r.data.len())];
                channels.push(Pixels { title: name.clone(), ty: PixelType::F32, frames: n, h, w, bytes: bytemuck_bytes(d), info: src.clone() });
            }
            What::Original if picture => {
                let plane = w * h;
                let d = &r.data[r.frame * plane..(r.frame + 1) * plane];
                channels.push(Pixels { title: name.clone(), ty: PixelType::F32, frames: 1, h, w, bytes: bytemuck_bytes(d), info: src.clone() });
            }
            What::Original => {
                *status.lock().unwrap() = (0.0, "Reading the original data".to_string());
                let list: Vec<usize> = if r.all_channels { (0..r.info.channels.len().max(1)).collect() } else { vec![r.channel] };
                for ch in list {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("Cancelled".into());
                    }
                    let im = reader::open(&r.file, ch)?;
                    // A pixel size set by hand is the file's: every channel of the same size has
                    // it, not only the one on screen.
                    let same_size = (im.w, im.h) == (w, h);
                    let info = if ch == r.channel { src.clone() } else { hand_calibrated(source_info(&r.file, ch)?, r.pixel_size.filter(|_| same_size)) };
                    let title = r.info.channels.get(ch).cloned().unwrap_or_else(|| info.title.clone());
                    let held = channels.iter().map(|c| c.bytes.len() as u64).sum();
                    let bytes = im.raw_frames(held)?;
                    if (im.w, im.h) != (w, h) && !r.all_channels {
                        return Err("The image size in the file has changed".into());
                    }
                    // Channels of different sizes are fine in one file.
                    channels.push(Pixels { title, ty: pixel_type(im.px), frames: im.frames, h: im.h, w: im.w, bytes, info });
                }
            }
        }
        let record = (r.what == What::Processed).then(|| record_of(&r.graph, &r.out, &r.info)).transpose()?;
        let signals: Vec<Signal> = channels
            .iter()
            .map(|c| {
                let source = match &stream {
                    Some(s) => Source::Blocks(s),
                    None => Source::Memory(&c.bytes),
                };
                signal(&c.title, c.ty, c.frames, c.h, c.w, source, &c.info, &r.file, record.as_ref().map(|r| match r {
                    Record::List(l) => Record::List(l.clone()),
                    Record::Graph(g) => Record::Graph(g.clone()),
                }))
            })
            .collect();
        // A failure while making frames says more than the writer's error about it.
        let why = |e: SaveError| stream.as_ref().and_then(ProcessedFrames::failure).unwrap_or_else(|| err(e));
        match r.format {
            Format::Hspy => {
                let opt = Hdf5Options { compression: Compression::default(), if_exists: r.if_exists, threads: r.threads.clamp(1, 8), ..Default::default() };
                let rep = crate::lanes::install(crate::lanes::Lane::Heavy, || save_hdf5(&r.path, &signals, &opt, &job)).map_err(why)?;
                Ok(Outcome { path: Some(rep.path), bytes: rep.file_bytes, notes: rep.notes, image: None })
            }
            Format::Tiff { ty } => {
                let depth = match ty {
                    // The types ImageJ reads as they are; anything else as 32-bit float (`tiff_choices`).
                    TiffType::Own if matches!(signals[0].pixel_type, PixelType::U8 | PixelType::U16 | PixelType::I16 | PixelType::U32 | PixelType::I32 | PixelType::F32) => TiffDepth::Native,
                    TiffType::Own => TiffDepth::Float32,
                    TiffType::Float32 => TiffDepth::Float32,
                    TiffType::Scaled16 => TiffDepth::U16(U16Scaling::Auto),
                };
                let p = tiff::export_tiff(&r.path, &signals[0], &TiffOptions { depth, if_exists: r.if_exists }, &job).map_err(why)?;
                let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                Ok(Outcome { path: Some(p), bytes, ..Default::default() })
            }
            Format::Png | Format::Clipboard => {
                let scale_bar = (r.look.scale_bar && !src.x.unit.is_empty()).then_some(ScaleBar { corner: Corner::default(), colour: BarColour::default(), length: None });
                let opt = r.look.options(scale_bar);
                if r.format == Format::Clipboard {
                    let image = render::clipboard_image(&signals[0], &opt).map_err(err)?;
                    return Ok(Outcome { image: Some(image), ..Default::default() });
                }
                let p = render::export_png(&r.path, &signals[0], &opt, r.if_exists, &job).map_err(err)?;
                let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                Ok(Outcome { path: Some(p), bytes, ..Default::default() })
            }
        }
    })();
    drop(end_watcher);
    let _ = watcher.join();
    result
}

fn bytemuck_bytes(d: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; d.len() * 4];
    out.par_chunks_mut(4 << 16).zip(d.par_chunks(1 << 16)).for_each(|(o, s)| {
        for (b, v) in o.chunks_exact_mut(4).zip(s) {
            b.copy_from_slice(&v.to_ne_bytes());
        }
    });
    out
}

#[cfg(test)]
mod tests;

