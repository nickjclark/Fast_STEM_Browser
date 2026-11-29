//! Saving and exporting what the viewer has open, with no GUI code. The window calls [`run`] on
//! a background thread. The test tool `examples/export_check.rs` calls the same function.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use openreadout_em::dm::DmDataset;
use rayon::prelude::*;
use save_core::render::{self, BarColour, Colormap, Contrast, Corner, RenderOptions, RgbaImage, ScaleBar};
use save_core::tiff::{self, TiffDepth, TiffOptions, U16Scaling};
use save_core::{Axis, BlockSource, Compression, Hdf5Options, IfExists, Job, Meta, PixelType, Recipe, RecipeLayer, RecipeValue, SaveError, Signal, Source, save_hdf5};
use serde_json::{Value, json};

use crate::layers::bragg;
use crate::layers::video::{self, LayerFailure};
use crate::layers::{Channels, ImageInfo, Layer, Plane, Stop, Value as LayerValue};
pub use crate::reader::Cal;
use crate::reader::{self, Px};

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
        (c.info.w * c.info.h * c.total_frames.max(1) * per) as u64
    };
    let integer = own.contains("int");
    // The frame shown, as it would be saved.
    let n = c.info.w * c.info.h;
    let frame = c.frame.min(c.nframes.saturating_sub(1));
    let processed = what == What::Processed && !c.layers.is_empty();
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
    pub colormap: Colormap,
    pub lo: f32,
    pub hi: f32,
    pub gamma: f32,
    pub scale_bar: bool,
    /// Use these percentiles of the data instead of `lo` and `hi`.
    pub percentiles: Option<(f64, f64)>,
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
    pub layers: Vec<Layer>,
    /// Frames the viewer has already processed with these layers.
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
    pub layers: Vec<Layer>,
    pub finished: Vec<Option<Arc<Vec<f32>>>>,
    /// Frames in the file, which can be more than the viewer holds (`nframes`).
    pub total_frames: usize,
    /// The layers' result was on screen.
    pub shows_processed: bool,
    /// Colour map, contrast limits on screen and gamma.
    pub colormap: Colormap,
    pub lo: f32,
    pub hi: f32,
    pub gamma: f32,
    /// The contrast limits as percentiles, for saving what was not on screen.
    pub percentiles: (f64, f64),
    pub threads: usize,
    /// See [`Request::made`].
    pub made: Option<String>,
    /// See [`Request::pixel_size`].
    pub pixel_size: Option<f64>,
    /// The file's pixel type ("uint16", "float32", ...), for the TIFF choices.
    pub own_type: String,
}

impl Capture {
    /// The save of this image with the options chosen in the dialog.
    pub fn request(&self, format: Format, what: What, all_channels: bool, path: PathBuf, if_exists: IfExists, scale_bar: bool) -> Request {
        let processed = what == What::Processed;
        // The contrast on screen if that is what is saved, otherwise the same percentiles of
        // the data being saved.
        let on_screen = self.shows_processed == processed;
        let (lo, hi) = if on_screen { (self.lo, self.hi) } else { (0.0, 0.0) };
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
            layers: if processed { self.layers.clone() } else { Vec::new() },
            finished: if processed { self.finished.clone() } else { Vec::new() },
            look: Look { colormap: self.colormap, lo, hi, gamma: self.gamma, scale_bar, percentiles: (!on_screen).then_some(self.percentiles) },
            threads: self.threads,
            made: self.made.clone(),
            pixel_size: self.pixel_size,
        }
    }

    /// One save for each output of the Bragg filter [`bragg_outputs_of`] finds: Keep/Remove in
    /// the file chosen, then each lattice alone and the rest beside it (`name_lattice1.ext`, ...,
    /// `name_rest.ext`). Frames the viewer already made, and the contrast on screen, are used only
    /// for the output they were made with. Without such a filter, the one save.
    pub fn each_bragg_output(&self, format: Format, path: PathBuf, if_exists: IfExists, scale_bar: bool) -> Vec<Request> {
        let r = self.request(format, What::Processed, false, path, if_exists, scale_bar);
        let Some((i, n)) = bragg_outputs_of(&r.layers) else { return vec![r] };
        if r.layers[i].params.len() <= bragg::OUTPUT {
            return vec![r];
        }
        let now = r.layers[i].params[bragg::OUTPUT].choice();
        let stem = r.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let ext = r.path.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
        // The file chosen was confirmed in the system's dialog; the others beside it are replaced
        // likewise, or kept beside under a new name, so the set never stops part way.
        let others = if if_exists == IfExists::Refuse { IfExists::KeepBoth } else { if_exists };
        std::iter::once((0, String::new()))
            .chain((1..=n).map(|k| (k, format!("_lattice{k}"))))
            .chain([(bragg::OUTPUT_REST, "_rest".to_string())])
            .map(|(out, tail)| {
                let mut q = r.clone();
                q.layers[i].params[bragg::OUTPUT] = LayerValue::Choice(out);
                if !tail.is_empty() {
                    q.path = r.path.with_file_name(format!("{stem}{tail}{ext}"));
                    q.if_exists = others;
                }
                if out != now {
                    q.finished = Vec::new();
                    q.look = Look { lo: 0.0, hi: 0.0, percentiles: Some(self.percentiles), ..q.look };
                }
                q
            })
            .collect()
    }
}

/// The Bragg filter whose outputs can be saved one file each: the last one switched on that has
/// a lattice. Its place among `layers`, and how many of its lattices have an output (up to 4).
pub fn bragg_outputs_of(layers: &[Layer]) -> Option<(usize, usize)> {
    layers.iter().enumerate().rev().filter(|(_, l)| l.on && l.filter.id() == "bragg").find_map(|(i, l)| {
        let n = l.params.get(bragg::OBJECTS).map_or(0, |v| bragg::objects(v).iter().filter(|o| matches!(o.shape, bragg::Shape::Lattice(_))).count());
        (n > 0).then_some((i, n.min(4)))
    })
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
}

/// The layer stack in the form stored in saved files, each setting under its name.
pub fn recipe_of(layers: &[Layer], info: &ImageInfo) -> Result<Recipe, String> {
    let mut out = Vec::with_capacity(layers.len());
    for l in layers {
        let defs = l.filter.params(info);
        if defs.len() != l.params.len() {
            return Err(format!("{}: {} settings for {} names, so they can't be stored safely", l.filter.name(), l.params.len(), defs.len()));
        }
        let mut settings = BTreeMap::new();
        for (d, p) in defs.iter().zip(&l.params) {
            let value = match p {
                LayerValue::Num(v) => RecipeValue::Num(*v),
                LayerValue::Choice(c) => RecipeValue::Choice(*c),
                LayerValue::Weights(w) => RecipeValue::Weights(w.clone()),
            };
            if settings.insert(d.key(), value).is_some() {
                return Err(format!("{}: two settings share the name \"{}\", so they can't be stored safely", l.filter.name(), d.key()));
            }
        }
        out.push(RecipeLayer { filter: l.filter.id().to_string(), on: l.on, settings, about: l.filter.about() });
    }
    Ok(Recipe { layers: out })
}

// ---------------------------------------------------------------- what the source file says

fn is_dm(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("dm3") || e.eq_ignore_ascii_case("dm4"))
}

/// The details of an image made in the viewer, from what the viewer knows: its name, its pixel
/// size, and the file it was made from.
fn made_info(r: &Request, title: &str) -> SourceInfo {
    let axis = || reader::Cal { scale: r.info.scale.filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(1.0), offset: 0.0, unit: if r.info.calibrated() { r.info.unit.clone() } else { String::new() } };
    let cal = reader::Calibration { y: axis(), x: axis(), frame: reader::Cal::default() }.in_nm();
    let from = r.file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let original = serde_json::json!({ "Made in the viewer": title, "From": from });
    SourceInfo { title: title.to_string(), y: cal.y, x: cal.x, frame: cal.frame, original, beam_kv: None }
}

/// Calibration, metadata and title of a channel of a file.
pub fn source_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
    if is_dm(path) {
        dm_info(path, channel)
    } else if reader::hdf5_named(path) {
        // A HyperSpy file named .hdf5 or .h5 was taken for an EMD, and saving from it failed.
        hspy_info(path, channel).or_else(|e| emd_info(path, channel).map_err(|_| e))
    } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff")) {
        tiff_info(path, channel)
    } else {
        emd_info(path, channel)
    }
}

/// A HyperSpy file's image: its axes, title and beam energy. Its original metadata goes on as
/// the original metadata of what is saved.
fn hspy_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
    use reader::hspy::{Kind, names, signals, tree};
    let f = hdf5_pure::File::open_streaming(path).map_err(|e| e.to_string())?;
    let all = signals(&f)?;
    let images: Vec<_> = all.iter().filter(|s| matches!(s.kind, Kind::Image { .. })).collect();
    let k = channel.min(images.len().checked_sub(1).ok_or("no image in file")?);
    let s = images[k];
    let title = names(&images).swap_remove(k);
    let md = tree(&f, &format!("Experiments/{}/metadata", s.group));
    let beam_kv = md["Acquisition_instrument"]["TEM"]["beam_energy"].as_f64();
    let original = tree(&f, &format!("Experiments/{}/original_metadata", s.group));
    let cal = s.cal.clone().in_nm();
    Ok(SourceInfo { title, y: cal.y, x: cal.x, frame: cal.frame, original, beam_kv })
}

/// A TIFF file's image. The Velox metadata, the TIFF tags, ImageJ's description and the FEI text
/// block go on as the original metadata of what is saved.
fn tiff_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
    let t = reader::tif::scan(path)?;
    let names = t.channels();
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let title = if names.len() > 1 { names[channel.min(names.len() - 1)].clone() } else { t.detector().unwrap_or(stem) };
    let num = |v: &Value| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()).or(v.as_f64());
    let beam_kv = t.velox.as_ref().and_then(|v| num(&v["Optics"]["AccelerationVoltage"])).map(|v| v / 1000.0);
    let mut original = match &t.velox {
        Some(Value::Object(m)) => m.clone(),
        _ => serde_json::Map::new(),
    };
    original.extend(t.other.clone());
    let cal = t.cal.clone().in_nm();
    Ok(SourceInfo { title, y: cal.y, x: cal.x, frame: cal.frame, original: Value::Object(original), beam_kv })
}

/// The DM reader decodes arrays up to 4096 values and only describes longer ones. Read those
/// from the file too, except the pixel data itself.
fn expand_dm_arrays(v: &mut Value, parent: &str, f: &std::fs::File) -> Result<(), String> {
    match v {
        Value::Object(o) => {
            let described = o.len() == 4 && ["array_of", "count", "offset", "bytes"].iter().all(|k| o.contains_key(*k));
            if described && parent != "Data" {
                let kind = o["array_of"].as_str().unwrap_or("").to_string();
                let (offset, bytes) = (o["offset"].as_u64().unwrap_or(0), o["bytes"].as_u64().unwrap_or(0));
                let width = match kind.as_str() {
                    "octet" | "char" | "bool" => 1,
                    "i16" | "u16" => 2,
                    "i32" | "u32" | "f32" => 4,
                    "f64" | "i64" | "u64" => 8,
                    _ => 0,
                };
                if width > 0 && bytes <= 16 << 20 {
                    let mut raw = vec![0u8; bytes as usize];
                    read_exact_at(f, offset, &mut raw).map_err(|e| e.to_string())?;
                    let items: Vec<Value> = raw
                        .chunks_exact(width)
                        .map(|c| match kind.as_str() {
                            "octet" | "char" | "bool" => json!(c[0]),
                            "i16" => json!(i16::from_le_bytes([c[0], c[1]])),
                            "u16" => json!(u16::from_le_bytes([c[0], c[1]])),
                            "i32" => json!(i32::from_le_bytes(c.try_into().unwrap())),
                            "u32" => json!(u32::from_le_bytes(c.try_into().unwrap())),
                            "f32" => json!(f32::from_le_bytes(c.try_into().unwrap()) as f64),
                            "i64" => json!(i64::from_le_bytes(c.try_into().unwrap())),
                            "u64" => json!(u64::from_le_bytes(c.try_into().unwrap())),
                            _ => json!(f64::from_le_bytes(c.try_into().unwrap())),
                        })
                        .collect();
                    *v = Value::Array(items);
                }
                return Ok(());
            }
            for (k, x) in o.iter_mut() {
                expand_dm_arrays(x, k, f)?;
            }
        }
        Value::Array(a) => {
            for x in a.iter_mut() {
                expand_dm_arrays(x, parent, f)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Unnamed groups of tags become `TagGroup0`, `TagGroup1` ..., the names HyperSpy gives them, so
/// that a path into the metadata is the same in both.
fn name_tag_groups(v: &mut Value) {
    match v {
        Value::Object(o) => o.values_mut().for_each(name_tag_groups),
        Value::Array(a) => {
            a.iter_mut().for_each(name_tag_groups);
            if !a.is_empty() && a.iter().all(Value::is_object) {
                let named = a.drain(..).enumerate().map(|(i, x)| (format!("TagGroup{i}"), x)).collect();
                *v = Value::Object(named);
            }
        }
        _ => {}
    }
}

fn read_exact_at(f: &std::fs::File, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = f.seek_read(&mut buf[done..], off + done as u64)?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(buf, off)
    }
}

fn dm_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
    let ds = DmDataset::open(path).map_err(|e| e.to_string())?;
    let ims: Vec<_> = ds.images().iter().filter(|i| !i.thumbnail && i.dimensions.len() >= 2).collect();
    let im = *ims.get(channel.min(ims.len().saturating_sub(1))).ok_or("no image in file")?;
    let mut tags = ds.tags().to_json();
    let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    expand_dm_arrays(&mut tags, "", &f)?;
    // As HyperSpy does, keep only this image's entry of the image list, as `TagGroup0`.
    if let Some(entry) = tags.get("ImageList").and_then(|l| l.get(im.list_index)).cloned() {
        tags["ImageList"] = json!([entry]);
    }
    name_tag_groups(&mut tags);
    let group = ds.tags().group("ImageList").and_then(|l| l.children().get(im.list_index).copied());
    let cal = reader::dm_calibration(&im.calibrations, group);
    let beam_kv = group.and_then(|g| g.value("ImageTags.Microscope Info.Voltage")).and_then(|v| v.as_f64()).map(|v| v / 1000.0);
    let title = im.name.clone().filter(|n| !n.is_empty()).unwrap_or_else(|| path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    Ok(SourceInfo { title, y: cal.y, x: cal.x, frame: cal.frame, original: tags, beam_kv })
}

fn emd_json(f: &hdf5_pure::File, path: &str) -> Value {
    let Ok(d) = f.dataset(path) else { return Value::Null };
    let Ok(sh) = d.shape() else { return Value::Null };
    if !reader::text_fits(&d, if sh.len() == 2 { &sh[..1] } else { &sh }) {
        return Value::Null;
    }
    let raw = if sh.len() == 2 { d.read_raw_region(&[0, 0], &[sh[0], 1]) } else { d.read_raw() };
    let Ok(raw) = raw else { return Value::Null };
    let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    serde_json::from_slice(&raw[..end]).unwrap_or(Value::Null)
}

fn emd_text_json(f: &hdf5_pure::File, path: &str) -> Value {
    f.dataset(path)
        .ok()
        .filter(|d| d.shape().is_ok_and(|s| reader::text_fits(d, &s)))
        .and_then(|d| d.read_string().ok())
        .and_then(|v| v.into_iter().next())
        .and_then(|t| serde_json::from_str(t.trim_matches(char::from(0))).ok())
        .unwrap_or(Value::Null)
}

/// The file-wide metadata groups Velox keeps beside the images.
fn emd_file_meta(f: &hdf5_pure::File) -> serde_json::Map<String, Value> {
    let mut out = serde_json::Map::new();
    for key in ["Displays", "Operations", "SharedProperties", "Features"] {
        // Older files keep their displays under Presentation.
        let from = if key == "Displays" && f.group(key).is_err() { "Presentation/Displays" } else { key };
        let Ok(g) = f.group(from) else { continue };
        let mut d = serde_json::Map::new();
        for name in g.datasets().unwrap_or_default() {
            d.insert(name.clone(), emd_text_json(f, &format!("{from}/{name}")));
        }
        for name in g.groups().unwrap_or_default() {
            let Ok(sub) = f.group(&format!("{from}/{name}")) else { continue };
            let mut m = serde_json::Map::new();
            for item in sub.datasets().unwrap_or_default() {
                m.insert(item.clone(), emd_text_json(f, &format!("{from}/{name}/{item}")));
            }
            d.insert(name, Value::Object(m));
        }
        out.insert(key.to_string(), Value::Object(d));
    }
    out
}

fn emd_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
    let f = hdf5_pure::File::open_streaming(path).map_err(|e| e.to_string())?;
    let g = f.group("Data/Image").map_err(|e| e.to_string())?;
    let ids = g.groups().map_err(|e| e.to_string())?;
    let id = ids.get(channel.min(ids.len().saturating_sub(1))).ok_or("no image in file")?;
    let mut md = emd_json(&f, &format!("Data/Image/{id}/Metadata"));
    if let Value::Object(m) = &mut md {
        m.extend(emd_file_meta(&f));
    }
    let cal = reader::emd_calibration(&md).in_nm();
    let num = |v: &Value| v.as_str().and_then(|s| s.parse::<f64>().ok()).or(v.as_f64());
    let beam_kv = num(&md["Optics"]["AccelerationVoltage"]).map(|v| v / 1000.0);
    let title = md["BinaryResult"]["Detector"].as_str().unwrap_or("image").to_string();
    Ok(SourceInfo { title, y: cal.y, x: cal.x, frame: cal.frame, original: md, beam_kv })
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

fn signal<'a>(title: &str, ty: PixelType, n: usize, h: usize, w: usize, pixels: Source<'a>, src: &SourceInfo, file: &Path, recipe: Option<Recipe>) -> Signal<'a> {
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
    s.original_metadata = Meta::from_json(&src.original);
    s.recipe = recipe;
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

/// Most memory for frames read ahead from the file, per channel.
const FEED_BYTES: usize = 512 << 20;
/// Most memory for processed frames waiting to be written.
const READY_BYTES: usize = 1 << 30;

/// Reads a channel's frames from the file, a limited batch at a time.
struct FrameFeed {
    im: reader::Image,
    first: usize,
    count: usize,
    data: Vec<f32>,
}

impl FrameFeed {
    fn new(im: reader::Image) -> Self {
        FrameFeed { im, first: 0, count: 0, data: Vec::new() }
    }

    fn frame(&mut self, f: usize) -> Result<&[f32], String> {
        let plane = self.im.w * self.im.h;
        if f < self.first || f >= self.first + self.count {
            let count = (FEED_BYTES / (plane * 4).max(1)).clamp(1, self.im.frames.max(1).saturating_sub(f).max(1));
            self.data = self.im.frames_range(f, count)?;
            (self.first, self.count) = (f, count);
        }
        let k = f - self.first;
        Ok(&self.data[k * plane..(k + 1) * plane])
    }
}

/// The file's other channels at the frame being saved.
struct SaveChannels<'a> {
    feeds: &'a Mutex<HashMap<usize, FrameFeed>>,
    path: &'a Path,
    frame: usize,
}

impl Channels for SaveChannels<'_> {
    fn get(&self, ch: usize) -> Result<Plane, String> {
        let mut feeds = self.feeds.lock().unwrap();
        if !feeds.contains_key(&ch) {
            feeds.insert(ch, FrameFeed::new(reader::open(self.path, ch)?));
        }
        let feed = feeds.get_mut(&ch).unwrap();
        let f = reader::channel_frame(feed.im.frames, self.frame)?;
        let (w, h) = (feed.im.w, feed.im.h);
        let d = feed.frame(f)?.to_vec();
        Ok(Plane::new(w, h, d))
    }
}

/// Makes processed frames one at a time: from the viewer's finished frames where it has them,
/// otherwise from its copy of the pixels or the file.
struct FrameMaker {
    r: Request,
    total: usize,
    stop: Stop,
    pool: rayon::ThreadPool,
    feeds: Mutex<HashMap<usize, FrameFeed>>,
}

impl FrameMaker {
    fn new(r: &Request, total: usize, stop: Arc<AtomicBool>) -> Result<Self, String> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(r.threads.max(1))
            .thread_name(|i| format!("save{i}"))
            .start_handler(|_| crate::background_priority(2))
            .build()
            .map_err(|e| e.to_string())?;
        Ok(FrameMaker { r: r.clone(), total, stop: Stop::flag(stop), pool, feeds: Mutex::new(HashMap::new()) })
    }

    fn frame(&self, f: usize) -> Result<Arc<Vec<f32>>, String> {
        let r = &self.r;
        if let Some(d) = r.finished.get(f).cloned().flatten() {
            return Ok(d);
        }
        let (w, h) = (r.info.w, r.info.h);
        let input = if f < r.nframes {
            r.data[f * w * h..(f + 1) * w * h].to_vec()
        } else {
            let mut feeds = self.feeds.lock().unwrap();
            if !feeds.contains_key(&r.channel) {
                feeds.insert(r.channel, FrameFeed::new(reader::open(&r.file, r.channel)?));
            }
            feeds.get_mut(&r.channel).unwrap().frame(f)?.to_vec()
        };
        let chans = SaveChannels { feeds: &self.feeds, path: &r.file, frame: f };
        let done = self.pool.install(|| video::process_plane(Plane::new(w, h, input), &r.info, &r.layers, &chans, &self.stop, true, true)).map_err(|_| "Cancelled".to_string())?;
        match done.1 {
            Some(e) => Err(failure_text(&e, f, self.total)),
            None => Ok(done.0),
        }
    }
}

/// Some frames with the layers applied, in memory: for pictures, which are one frame.
fn process_frames(r: &Request, frames: std::ops::Range<usize>, total: usize, cancel: &Arc<AtomicBool>, status: &Status, share: f64) -> Result<Vec<f32>, String> {
    let maker = FrameMaker::new(r, total, cancel.clone())?;
    let count = frames.len();
    let mut out = Vec::with_capacity(r.info.w * r.info.h * count);
    for (k, f) in frames.enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        *status.lock().unwrap() = (share * k as f64 / count as f64, format!("Processing frame {} of {count}", k + 1));
        out.extend_from_slice(&maker.frame(f)?);
    }
    Ok(out)
}

#[derive(Default)]
struct StreamState {
    wanted: BTreeSet<usize>,
    running: Option<usize>,
    ready: HashMap<usize, Arc<Vec<f32>>>,
    /// Frames in `ready`, oldest first.
    order: VecDeque<usize>,
    failure: Option<String>,
    quit: bool,
}

struct Stream {
    m: Mutex<StreamState>,
    cv: Condvar,
}

/// Processed frames for the file writer, made as it asks for them, so that a video of any length
/// is saved in limited memory. They are made on a thread of their own: the writer's threads only
/// wait here, so a filter's parallel work can't end up waiting on itself.
struct ProcessedFrames {
    stream: Arc<Stream>,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    w: usize,
}

impl ProcessedFrames {
    fn start(r: &Request, total: usize, stop: Arc<AtomicBool>) -> Result<Self, String> {
        let maker = FrameMaker::new(r, total, stop.clone())?;
        let keep = (READY_BYTES / (r.info.w * r.info.h * 4).max(1)).clamp(4, total.max(4));
        let stream = Arc::new(Stream { m: Mutex::new(StreamState::default()), cv: Condvar::new() });
        let s = stream.clone();
        let worker = std::thread::Builder::new()
            .name("save frames".into())
            .spawn(move || {
                crate::background_priority(1);
                loop {
                    let f = {
                        let mut g = s.m.lock().unwrap();
                        loop {
                            if g.quit || g.failure.is_some() {
                                return;
                            }
                            if let Some(f) = g.wanted.pop_first() {
                                g.running = Some(f);
                                break f;
                            }
                            g = s.cv.wait(g).unwrap();
                        }
                    };
                    let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| maker.frame(f))).unwrap_or_else(|_| Err(format!("A filter crashed on frame {} of {total}. Nothing was saved.", f + 1)));
                    let mut g = s.m.lock().unwrap();
                    g.running = None;
                    match done {
                        Ok(d) => {
                            g.ready.insert(f, d);
                            g.order.push_back(f);
                            while g.order.len() > keep {
                                if let Some(old) = g.order.pop_front() {
                                    g.ready.remove(&old);
                                }
                            }
                        }
                        Err(e) => g.failure = Some(e),
                    }
                    drop(g);
                    s.cv.notify_all();
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(ProcessedFrames { stream, stop, worker: Some(worker), w: r.info.w })
    }

    fn get(&self, f: usize) -> Result<Arc<Vec<f32>>, String> {
        let mut g = self.stream.m.lock().unwrap();
        loop {
            if let Some(d) = g.ready.get(&f) {
                return Ok(d.clone());
            }
            if let Some(e) = &g.failure {
                return Err(e.clone());
            }
            if g.running != Some(f) && g.wanted.insert(f) {
                self.stream.cv.notify_all();
            }
            g = self.stream.cv.wait(g).unwrap();
        }
    }

    /// Why the frames stopped coming, in words for the user.
    fn failure(&self) -> Option<String> {
        self.stream.m.lock().unwrap().failure.clone()
    }
}

impl Drop for ProcessedFrames {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.stream.m.lock().unwrap().quit = true;
        self.stream.cv.notify_all();
        if let Some(t) = self.worker.take() {
            let _ = t.join();
        }
    }
}

impl BlockSource for ProcessedFrames {
    fn read_block(&self, start: &[usize], count: &[usize], out: &mut [u8]) -> Result<(), String> {
        let (f0, nf, y0, ny, x0, nx) = match (start, count) {
            (&[y, x], &[ny, nx]) => (0, 1, y, ny, x, nx),
            (&[f, y, x], &[nf, ny, nx]) => (f, nf, y, ny, x, nx),
            _ => return Err("unexpected block of pixels asked for".into()),
        };
        let mut o = 0;
        for f in f0..f0 + nf {
            let d = self.get(f)?;
            for y in y0..y0 + ny {
                let a = y * self.w + x0;
                for v in &d[a..a + nx] {
                    out[o..o + 4].copy_from_slice(&v.to_ne_bytes());
                    o += 4;
                }
            }
        }
        Ok(())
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

/// Save or export. Runs until done, failed or cancelled; call it on a background thread.
pub fn run(r: &Request, cancel: Arc<AtomicBool>, status: Status) -> Result<Outcome, String> {
    let src = match &r.made {
        Some(t) => made_info(r, t),
        None => source_info(&r.file, r.channel)?,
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
                if picture {
                    let d = process_frames(r, r.frame..r.frame + 1, total, &stop_frames, &status, share)?;
                    channels.push(Pixels { title: name.clone(), ty: PixelType::F32, frames: 1, h, w, bytes: bytemuck_bytes(&d), info: src.clone() });
                } else {
                    stream = Some(ProcessedFrames::start(r, total, stop_frames.clone())?);
                    channels.push(Pixels { title: name.clone(), ty: PixelType::F32, frames: total, h, w, bytes: Vec::new(), info: src.clone() });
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
        let recipe = (r.what == What::Processed).then(|| recipe_of(&r.layers, &r.info)).transpose()?;
        let signals: Vec<Signal> = channels
            .iter()
            .map(|c| {
                let source = match &stream {
                    Some(s) => Source::Blocks(s),
                    None => Source::Memory(&c.bytes),
                };
                signal(&c.title, c.ty, c.frames, c.h, c.w, source, &c.info, &r.file, recipe.clone())
            })
            .collect();
        // A failure while making frames says more than the writer's error about it.
        let why = |e: SaveError| stream.as_ref().and_then(ProcessedFrames::failure).unwrap_or_else(|| err(e));
        match r.format {
            Format::Hspy => {
                let opt = Hdf5Options { compression: Compression::default(), if_exists: r.if_exists, threads: r.threads.clamp(1, 8), ..Default::default() };
                let rep = save_hdf5(&r.path, &signals, &opt, &job).map_err(why)?;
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
                let l = r.look;
                let scale_bar = (l.scale_bar && !src.x.unit.is_empty()).then_some(ScaleBar { corner: Corner::default(), colour: BarColour::default(), length: None });
                let opt = RenderOptions { colormap: l.colormap, contrast: l.percentiles.map_or(Contrast::Range { min: l.lo, max: l.hi }, |(low, high)| Contrast::Percentile { low, high }), gamma: l.gamma as f64, scale_bar, frame: 0 };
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
mod tests {
    use super::*;
    use crate::layers::Registry;

    #[test]
    fn a_hand_set_pixel_size_goes_on_both_axes_in_nm() {
        let info = SourceInfo { x: reader::Cal { scale: 3.0, offset: 1.0, unit: "px".into() }, ..Default::default() };
        let got = hand_calibrated(info.clone(), Some(0.02));
        assert_eq!((got.x.scale, got.y.scale, got.x.unit.as_str(), got.y.unit.as_str(), got.x.offset), (0.02, 0.02, "nm", "nm", 0.0));
        assert_eq!(hand_calibrated(info, None).x.scale, 3.0);
    }

    #[test]
    fn a_crash_inside_a_save_becomes_a_failure() {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let text: Result<(), String> = guarded(|| panic!("no such frame"));
        let other: Result<(), String> = guarded(|| std::panic::panic_any(7));
        std::panic::set_hook(hook);
        assert_eq!(text.unwrap_err(), "it stopped unexpectedly (no such frame)");
        assert_eq!(other.unwrap_err(), "it stopped unexpectedly");
        assert_eq!(guarded(|| Ok(3)), Ok(3));
        assert_eq!(guarded::<()>(|| Err("Cancelled".into())), Err("Cancelled".to_string()));
    }

    fn capture(name: &str, key: u64, channel: usize, frame: usize) -> Capture {
        let info = ImageInfo { w: 2, h: 1, channels: vec!["A".into(), "B".into()], channel, ..Default::default() };
        let layers = vec![Layer::new(Registry::builtin().get("gaussian").unwrap(), &info)];
        Capture {
            file: PathBuf::from(name),
            file_key: key,
            channel,
            frame,
            nframes: 4,
            info,
            data: Arc::new(vec![key as f32; 8]),
            layers,
            finished: vec![None; 4],
            total_frames: 4,
            shows_processed: true,
            colormap: Colormap::INFERNO,
            lo: 1.0,
            hi: 2.0,
            gamma: 1.0,
            percentiles: (1.0, 99.0),
            threads: 2,
            made: None,
            pixel_size: None,
            own_type: "uint16".into(),
        }
    }

    #[test]
    fn tiff_choices_name_each_type_with_its_loss_and_size() {
        let mut c = capture("a.emd", 1, 0, 0);
        c.info.w = 64;
        c.info.h = 64;
        c.nframes = 1;
        c.total_frames = 1;
        c.data = Arc::new((0..64 * 64).map(|i| (i % 3000) as f32).collect());
        // A 16-bit file as it is: its own type and 32-bit float, nothing lost by either.
        let ch = tiff_choices(&c, What::Original);
        assert_eq!(ch.iter().map(|c| (c.ty, c.type_name)).collect::<Vec<_>>(), [(TiffType::Own, "uint16"), (TiffType::Float32, "float32")]);
        assert_eq!(ch[0].label(), "uint16 (0% information loss, 0.0 MB)");
        assert_eq!((ch[0].bytes, ch[1].bytes, ch[1].loss_pct), (8192, 16384, 0.0));
        // 32-bit counts above 2^24 lose their last bits as floats; scaled to 16 bits, more.
        c.own_type = "uint32".into();
        c.data = Arc::new((0..64 * 64).map(|i| 3.0e7 + (i * 977) as f32).collect());
        let ch = tiff_choices(&c, What::Original);
        assert_eq!(ch.iter().map(|c| c.ty).collect::<Vec<_>>(), [TiffType::Own, TiffType::Float32, TiffType::Scaled16]);
        assert!(ch[1].loss_pct > 0.0 && ch[1].loss_pct < ch[2].loss_pct, "{ch:?}");
        // 64-bit floats and signed bytes go as 32-bit floats, which ImageJ reads.
        for (t, want) in [("float64", "float32"), ("int8", "float32"), ("int16", "int16")] {
            c.own_type = t.into();
            assert_eq!(tiff_choices(&c, What::Original)[0].type_name, want, "{t}");
        }
        c.own_type = "uint32".into();
        // 32-bit counts that fit 16 bits lose nothing either way.
        c.data = Arc::new((0..64 * 64).map(|i| (i % 5000) as f32).collect());
        assert!(tiff_choices(&c, What::Original).iter().all(|c| c.loss_pct == 0.0));
        // A filtered result is 32-bit float; 16-bit scaled rounds it.
        c.data = Arc::new((0..64 * 64).map(|i| (i as f32 * 0.37).sin()).collect());
        c.finished = vec![Some(c.data.clone())];
        let ch = tiff_choices(&c, What::Processed);
        assert_eq!(ch.iter().map(|c| (c.ty, c.type_name)).collect::<Vec<_>>(), [(TiffType::Own, "float32"), (TiffType::Scaled16, "uint16")]);
        assert!(ch[1].loss_pct > 0.0 && ch[1].loss_pct < 0.01, "{}", ch[1].label());
        assert!(ch[1].label().starts_with("uint16, scaled (0.00"), "{}", ch[1].label());
        // With no filtered result made yet, the loss isn't guessed from the unfiltered image.
        c.finished = vec![None];
        c.layers = vec![Layer::new(Registry::builtin().get("gaussian").unwrap(), &c.info)];
        let ch = tiff_choices(&c, What::Processed);
        assert!(ch[1].loss_pct.is_nan() && ch[1].label() == "uint16, scaled (loss not known yet, 0.0 MB)", "{}", ch[1].label());
        let big = TiffChoice { ty: TiffType::Own, type_name: "float32", scaled: false, loss_pct: 2.345, bytes: 3_400_000_000 };
        assert_eq!(big.label(), "float32 (2.3% information loss, 3.4 GB)");
    }

    #[test]
    fn a_save_is_of_what_was_chosen_whatever_is_selected_later() {
        let chosen = capture("first.dm4", 1, 1, 3);
        // The user moves on to another image while the file dialog is open.
        let _now_on_screen = capture("second.dm4", 2, 0, 0);
        let r = chosen.request(Format::Hspy, What::Processed, false, PathBuf::from("out.hspy"), IfExists::Replace, false);
        assert_eq!((r.file.to_str(), r.file_key, r.channel, r.frame), (Some("first.dm4"), 1, 1, 3));
        assert!(Arc::ptr_eq(&r.data, &chosen.data));
        assert_eq!(r.layers.iter().map(|l| l.id).collect::<Vec<_>>(), chosen.layers.iter().map(|l| l.id).collect::<Vec<_>>());
    }

    /// A layer that fails on the frame whose pixels hold this value.
    struct FailsOn(f32);
    impl crate::layers::Filter for FailsOn {
        fn id(&self) -> &'static str {
            "fails_on"
        }
        fn name(&self) -> &'static str {
            "Test filter"
        }
        fn params(&self, _: &ImageInfo) -> Vec<crate::layers::ParamDef> {
            Vec::new()
        }
        fn summary(&self, _: &crate::layers::Params, _: &ImageInfo) -> String {
            String::new()
        }
        fn reach(&self, _: &crate::layers::Params, _: &ImageInfo) -> Option<usize> {
            None
        }
        fn apply(&self, p: &crate::layers::Plane, _: &crate::layers::Params, _: &crate::layers::Cx) -> Result<Vec<f32>, crate::layers::FilterError> {
            if p.data[0] == self.0 {
                return Err(crate::layers::FilterError::Msg("no peaks found".into()));
            }
            Ok(p.data.iter().map(|v| v + 100.0).collect())
        }
    }

    fn failing_request() -> Request {
        let info = ImageInfo { w: 2, h: 1, channels: vec!["A".into()], ..Default::default() };
        let layers = vec![Layer::new(Arc::new(FailsOn(2.0)), &info)];
        let c = Capture {
            file: PathBuf::from("none.dm4"),
            file_key: 1,
            channel: 0,
            frame: 0,
            nframes: 3,
            info,
            data: Arc::new(vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0]),
            layers,
            finished: vec![None; 3],
            total_frames: 3,
            shows_processed: true,
            colormap: Colormap::GREY,
            lo: 0.0,
            hi: 1.0,
            gamma: 1.0,
            percentiles: (1.0, 99.0),
            threads: 1,
            made: None,
            pixel_size: None,
            own_type: "uint16".into(),
        };
        c.request(Format::Hspy, What::Processed, false, PathBuf::from("never.hspy"), IfExists::Refuse, false)
    }

    #[test]
    fn a_failed_layer_stops_the_save_and_names_the_layer_and_frame() {
        let r = failing_request();
        let e = process_frames(&r, 0..3, 3, &Arc::new(AtomicBool::new(false)), &Arc::new(Mutex::new((0.0, String::new()))), 0.8).err().expect("the save must stop");
        assert!(e.contains("Test filter") && e.contains("frame 3 of 3") && e.contains("no peaks found"), "{e}");
    }

    /// An image's `ImageList` entry with these X and Y pixel sizes in `plane info`, one per frame.
    fn planes(sizes: &[(f64, f64)]) -> openreadout_em::dm::TagGroup {
        use openreadout_em::dm::{Tag, TagGroup, TagValue};
        let data = |v: Value| Tag::Data(TagValue::Json(v));
        let group = |e: Vec<(&str, Tag)>| Tag::Group(TagGroup { entries: e.into_iter().map(|(n, t)| (n.to_string(), t)).collect() });
        let axis = |s: f64| group(vec![("scale", data(json!(s))), ("unit", data(json!("nm"))), ("origin", data(json!(0.0)))]);
        let entries = sizes.iter().map(|&(x, y)| (String::new(), group(vec![("calibration", group(vec![("X", axis(x)), ("Y", axis(y))]))]))).collect();
        let list = Tag::Group(TagGroup { entries });
        TagGroup { entries: vec![("ImageTags".to_string(), group(vec![("plane info", list)]))] }
    }

    #[test]
    fn a_stack_whose_frames_disagree_is_not_given_one_of_their_scales() {
        let c = reader::dm_calibration(&[], Some(&planes(&[(0.05, 0.05), (0.07, 0.07)])));
        assert_eq!(c, reader::Calibration::default());
    }

    #[test]
    fn a_stack_calibrated_in_plane_info_gets_both_axes() {
        let c = reader::dm_calibration(&[], Some(&planes(&[(0.05, 0.06)])));
        assert_eq!((c.x.scale, c.y.scale, c.x.unit.as_str(), c.y.unit.as_str()), (0.05, 0.06, "nm", "nm"));
    }

    #[test]
    fn saved_settings_are_stored_by_name_with_a_format_version() {
        let info = ImageInfo { w: 8, h: 8, channels: vec!["A".into()], ..Default::default() };
        let layers = vec![Layer::new(Registry::builtin().get("gaussian").unwrap(), &info)];
        let v = recipe_of(&layers, &info).unwrap().to_json();
        assert_eq!(v["recipe_version"], 2);
        let names: Vec<String> = layers[0].filter.params(&info).iter().map(|d| d.key()).collect();
        assert!(!names.is_empty() && names.iter().all(|k| v["layers"][0]["settings"].get(k).is_some()), "{v}");
    }

    #[test]
    fn every_filter_has_distinct_names_for_its_settings() {
        for channels in [1, 3] {
            let info = ImageInfo { w: 64, h: 64, scale: Some(0.1), unit: "nm".into(), channels: (0..channels).map(|i| format!("c{i}")).collect(), ..Default::default() };
            for f in Registry::builtin().filters {
                let keys: Vec<String> = f.params(&info).iter().map(|d| d.key()).collect();
                let distinct: std::collections::HashSet<&String> = keys.iter().collect();
                assert_eq!(distinct.len(), keys.len(), "{}: {keys:?}", f.id());
                assert!(keys.iter().all(|k| !k.is_empty()), "{}: {keys:?}", f.id());
            }
        }
    }

    #[test]
    fn moving_a_setting_does_not_change_what_is_stored() {
        struct TwoSettings(bool);
        impl crate::layers::Filter for TwoSettings {
            fn id(&self) -> &'static str {
                "two"
            }
            fn name(&self) -> &'static str {
                "Two"
            }
            fn params(&self, _: &ImageInfo) -> Vec<crate::layers::ParamDef> {
                let def = |label| crate::layers::ParamDef { label, kind: crate::layers::Kind::Typed { min: 0.0, max: 9.0, suffix: "" }, default: LayerValue::Num(0.0), show_if: None };
                if self.0 { vec![def("Low cut"), def("High cut")] } else { vec![def("High cut"), def("Low cut")] }
            }
            fn summary(&self, _: &crate::layers::Params, _: &ImageInfo) -> String {
                String::new()
            }
            fn reach(&self, _: &crate::layers::Params, _: &ImageInfo) -> Option<usize> {
                None
            }
            fn apply(&self, p: &crate::layers::Plane, _: &crate::layers::Params, _: &crate::layers::Cx) -> Result<Vec<f32>, crate::layers::FilterError> {
                Ok(p.data.to_vec())
            }
        }
        let info = ImageInfo::default();
        let mut a = Layer::new(Arc::new(TwoSettings(true)), &info);
        a.params = vec![LayerValue::Num(1.0), LayerValue::Num(2.0)];
        let mut b = Layer::new(Arc::new(TwoSettings(false)), &info);
        b.params = vec![LayerValue::Num(2.0), LayerValue::Num(1.0)];
        assert_eq!(recipe_of(&[a], &info).unwrap(), recipe_of(&[b], &info).unwrap());
    }

    #[test]
    fn each_bragg_output_is_a_file_of_its_own() {
        use crate::lattice::LatticeKind;
        let mut c = capture("a.dm4", 1, 0, 0);
        let mut b = Layer::new(Registry::builtin().get("bragg").unwrap(), &c.info);
        let lattice = |g| bragg::Object::lattice(LatticeKind::Rectangular, g, 1, true);
        b.params[bragg::OBJECTS] = bragg::to_value(&[lattice([[0.1, 0.0], [0.0, 0.1]]), bragg::Object::spot([0.2, 0.2], false), lattice([[0.15, 0.0], [0.0, 0.15]])]);
        c.layers.push(b);
        c.finished = vec![Some(Arc::new(vec![0.0; 2])); 4];
        let rs = c.each_bragg_output(Format::Tiff { ty: TiffType::Own }, PathBuf::from("dir/out.tif"), IfExists::Refuse, false);
        let names: Vec<String> = rs.iter().map(|r| r.path.to_string_lossy().replace('\\', "/")).collect();
        assert_eq!(names, ["dir/out.tif", "dir/out_lattice1.tif", "dir/out_lattice2.tif", "dir/out_rest.tif"]);
        let outputs: Vec<usize> = rs.iter().map(|r| r.layers[1].params[bragg::OUTPUT].choice()).collect();
        assert_eq!(outputs, [0, 1, 2, bragg::OUTPUT_REST]);
        // The output on screen keeps the frames already made and the contrast; the others start
        // afresh, with the same percentiles.
        assert!(rs[0].finished.iter().all(|f| f.is_some()) && rs[0].look.lo == 1.0);
        assert!(rs[1..].iter().all(|r| r.finished.is_empty() && r.look.percentiles == Some((1.0, 99.0))));
        // The chosen file was new; the others are never refused part way.
        assert_eq!(rs[0].if_exists, IfExists::Refuse);
        assert!(rs[1..].iter().all(|r| r.if_exists == IfExists::KeepBoth));
        // Switched off, or with only spots: the one save.
        c.layers[1].on = false;
        assert_eq!(c.each_bragg_output(Format::Hspy, PathBuf::from("o.hspy"), IfExists::Replace, false).len(), 1);
        assert_eq!(bragg_outputs_of(&c.layers), None);
    }

    #[test]
    fn original_saves_carry_no_layers_and_use_percentile_contrast() {
        let r = capture("a.dm4", 1, 0, 0).request(Format::Png, What::Original, false, PathBuf::from("o.png"), IfExists::Refuse, true);
        assert!(r.layers.is_empty() && r.finished.is_empty());
        assert_eq!(r.look.percentiles, Some((1.0, 99.0)));
    }
}
