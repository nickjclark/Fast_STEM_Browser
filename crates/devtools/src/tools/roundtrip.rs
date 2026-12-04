//! Test program: saves synthetic and real data, recording what it wrote in `expect.json`
//! for `verify/save/check.py` to compare against HyperSpy, tifffile and Pillow.
//!
//!     roundtrip <out_dir> synth | real | compress | speed | safety | export | all
//!
//! Real input files are checked first and skipped if they are online-only.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fsb_save::csv::{LineProfile, export_profile};
use fsb_save::render::{BarColour, Colormap, Contrast, Corner, RenderOptions, ScaleBar, clipboard_image, export_png};
use fsb_save::tiff::{TiffDepth, TiffOptions, U16Scaling, export_tiff};
use fsb_save::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const THREADS: usize = 4;
/// The folder holding this project and the sample-data projects beside it.
const PROJECTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn sha(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

#[cfg(windows)]
fn is_local(p: &Path) -> bool {
    use std::os::windows::fs::MetadataExt;
    std::fs::metadata(p).is_ok_and(|m| m.file_attributes() & (0x400000 | 0x40000 | 0x1000) == 0)
}
#[cfg(not(windows))]
fn is_local(p: &Path) -> bool {
    p.exists()
}

fn opts(c: Compression) -> Hdf5Options {
    Hdf5Options { compression: c, threads: THREADS, if_exists: IfExists::Replace, ..Default::default() }
}
const GZ: Compression = Compression::ShuffleGzip { level: 2 };

/// Everything `check.py` needs to know about a saved file.
#[derive(Default)]
struct Expect {
    files: Vec<Value>,
}

impl Expect {
    fn add(&mut self, out: &Path, name: &str, signals: &[Signal], source: Option<&Path>, c: Compression, r: &SaveReport) {
        let mut list = Vec::new();
        for (i, s) in signals.iter().enumerate() {
            let hash = match s.source {
                Source::Memory(b) => sha(b),
                Source::Blocks(_) => String::new(),
            };
            let om_name = format!("{name}.{i}.om.json");
            std::fs::write(out.join(&om_name), s.original_metadata.to_json().to_string()).unwrap();
            list.push(json!({
                "title": s.title, "dtype": s.pixel_type.name(), "shape": s.shape, "sha256": hash,
                "signal_type": s.signal_type, "quantity": s.quantity,
                "axes": s.axes.iter().zip(&s.shape).map(|(a, &n)| json!({
                    "name": a.name, "size": n, "scale": a.scale, "offset": a.offset, "units": a.units,
                    "navigate": a.navigate})).collect::<Vec<_>>(),
                "metadata": s.metadata.to_json(), "om_file": om_name,
                "recipe": s.recipe.as_ref().map(Recipe::to_json),
            }));
        }
        self.files.push(json!({"file": name, "source": source, "compression": format!("{c:?}"),
                               "seconds": r.seconds, "file_bytes": r.file_bytes, "data_bytes": r.data_bytes,
                               "notes": r.notes, "signals": list}));
    }
    fn save(&self, out: &Path, name: &str) {
        std::fs::write(out.join(name), serde_json::to_string_pretty(&self.files).unwrap()).unwrap();
    }
}

// ---------------------------------------------------------------- synthetic data

/// Deterministic pseudo-random numbers.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Pixels of each type: a smooth pattern plus noise, reaching the type's extremes.
fn pattern(ty: PixelType, n: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let mut out = Vec::with_capacity(n * ty.bytes());
    for i in 0..n {
        let t = (i as f64 * 0.01).sin() * 0.5 + 0.5 * r.unit();
        macro_rules! int {
            ($t:ty) => {{
                let v: $t = match i { 0 => <$t>::MIN, 1 => <$t>::MAX, _ => (t * (<$t>::MAX as f64 * 0.9)) as $t };
                out.extend_from_slice(&v.to_le_bytes());
            }};
        }
        match ty {
            PixelType::U8 => int!(u8),
            PixelType::I8 => int!(i8),
            PixelType::U16 => int!(u16),
            PixelType::I16 => int!(i16),
            PixelType::U32 => int!(u32),
            PixelType::I32 => int!(i32),
            PixelType::U64 => int!(u64),
            PixelType::I64 => int!(i64),
            PixelType::F32 => {
                let v = match i { 0 => f32::NAN, 1 => f32::INFINITY, 2 => f32::NEG_INFINITY, 3 => 1e-42, _ => (t * 1e4) as f32 };
                out.extend_from_slice(&v.to_le_bytes());
            }
            PixelType::F64 => {
                let v = match i { 0 => f64::NAN, 1 => f64::INFINITY, 2 => f64::NEG_INFINITY, 3 => 5e-324, _ => t * 1e200 };
                out.extend_from_slice(&v.to_le_bytes());
            }
            PixelType::C64 => {
                out.extend_from_slice(&(t as f32).to_le_bytes());
                out.extend_from_slice(&((1.0 - t) as f32 * -3.0).to_le_bytes());
            }
            PixelType::C128 => {
                out.extend_from_slice(&t.to_le_bytes());
                out.extend_from_slice(&((1.0 - t) * -3.0).to_le_bytes());
            }
        }
    }
    out
}

fn image_axes(scale: f64, units: &str) -> Vec<Axis> {
    vec![Axis::new("y", scale, -1.5 * scale, units, false), Axis::new("x", scale * 1.25, 2.5, units, false)]
}

fn torture_metadata() -> Meta {
    let mut m = Meta::map();
    m.set("Scalars.none", Meta::None);
    m.set("Scalars.yes", Meta::Bool(true));
    m.set("Scalars.no", Meta::Bool(false));
    m.set("Scalars.int", Meta::Int(-1234567890123));
    m.set("Scalars.max_int", Meta::Int(i64::MAX));
    m.set("Scalars.tiny", Meta::Float(1e-300));
    m.set("Scalars.pi", Meta::Float(std::f64::consts::PI));
    m.set("Text.plain", Meta::Str("hello".into()));
    m.set("Text.unicode", Meta::Str("Å µm Ω 电子 \u{2028} end".into()));
    m.set("Text.empty", Meta::Str(String::new()));
    m.set("Text.long", Meta::Str("0123456789".repeat(30_000)));
    m.set("Text.quotes", Meta::Str("a \"b\" 'c' \\ d\n\ttab".into()));
    m.set("Arrays.ints", Meta::Ints((0..1000).map(|v| v * v - 7).collect()));
    m.set("Arrays.floats", Meta::Floats((0..1000).map(|v| v as f64 * 0.125 - 3.0).collect()));
    m.set("Arrays.short", Meta::Floats(vec![1.5, -2.0, 1e-9]));
    m.set("Arrays.strings", Meta::Strs(vec!["one".into(), "twó".into(), String::new()]));
    m.set("Arrays.mixed", Meta::List((0..12).map(|i| match i % 4 {
        0 => Meta::Int(i),
        1 => Meta::Str(format!("s{i}")),
        2 => Meta::Bool(i % 3 == 0),
        _ => { let mut g = Meta::map(); g.set("inner.value", Meta::Float(i as f64 / 3.0)); g }
    }).collect()));
    m.set("Arrays.empty", Meta::List(vec![]));
    m.set("Empty_group", Meta::map());
    let mut many = Meta::map();
    for i in 0..2000 {
        many.set(&format!("key_{i:04}"), Meta::Float(i as f64 * 1.5));
    }
    m.set("Many", many);
    let mut deep = Meta::Str("bottom".into());
    for i in (0..24).rev() {
        let mut g = Meta::map();
        g.set(&format!("level{i}"), deep);
        deep = g;
    }
    m.set("Deep", deep);
    // Names that HDF5 or HyperSpy would otherwise misread.
    if let Meta::Map(map) = &mut m {
        let mut odd = MetaMap::new();
        for k in ["a/b", "", ".", "..", "_list_x", "_sig_y", "with space", "dotted.name", "Ünï"] {
            odd.insert(k.to_string(), Meta::Str(format!("value of [{k}]")));
        }
        map.insert("Odd_names".into(), Meta::Map(odd));
    }
    m
}

fn named(v: Vec<(&str, RecipeValue)>) -> std::collections::BTreeMap<String, RecipeValue> {
    v.into_iter().map(|(k, x)| (k.to_string(), x)).collect()
}

fn sample_recipe(n: usize) -> Recipe {
    Recipe { layers: vec![
        RecipeLayer { filter: "gaussian".into(), on: true, settings: named(vec![("sigma", RecipeValue::Num(1.0 / 3.0 + n as f64))]), about: None, model: None },
        RecipeLayer { filter: "fft_filter".into(), on: false, settings: named(vec![
            ("shape", RecipeValue::Choice(2)), ("low", RecipeValue::Num(1e-7)), ("high", RecipeValue::Num(f64::INFINITY))]), about: None, model: None },
        RecipeLayer { filter: "channel_mix".into(), on: true, settings: named(vec![
            ("weights", RecipeValue::Weights(vec![0.1, -0.25, 1e300])), ("mode", RecipeValue::Choice(5))]), about: None, model: None },
    ] }
}

fn synth(out: &Path) {
    let dir = out.join("rt");
    std::fs::create_dir_all(&dir).unwrap();
    let mut ex = Expect::default();
    let saved = |ex: &mut Expect, name: &str, sigs: &[Signal], c: Compression| {
        let r = save_hdf5(&dir.join(name), sigs, &opts(c), &Job::new()).unwrap_or_else(|e| panic!("{name}: {e}"));
        ex.add(&dir, name, sigs, None, c, &r);
    };
    for c in [Compression::None, GZ] {
        let tag = if c == Compression::None { "plain" } else { "gzip" };
        for ty in PixelType::ALL {
            let (h, w) = (37, 53);
            let b = pattern(ty, h * w, 11);
            let mut s = Signal::new(&format!("image {}", ty.name()), ty, vec![h, w], image_axes(0.0123, "nm"), Source::Memory(&b));
            s.quantity = "Counts".into();
            saved(&mut ex, &format!("syn_image_{}_{tag}.hspy", ty.name()), &[s], c);

            let (n, h, w) = (5, 33, 21);
            let b = pattern(ty, n * h * w, 22);
            let mut axes = vec![Axis::new("time", 0.5, 10.0, "s", true)];
            axes.extend(image_axes(0.25, "µm"));
            let s = Signal::new(&format!("series {}", ty.name()), ty, vec![n, h, w], axes, Source::Memory(&b));
            saved(&mut ex, &format!("syn_series_{}_{tag}.hspy", ty.name()), &[s], c);

            let (ny, nx, ne) = (7, 9, 64);
            let b = pattern(ty, ny * nx * ne, 33);
            let axes = vec![Axis::new("y", 0.5, 0.0, "nm", true), Axis::new("x", 0.75, -2.0, "nm", true),
                            Axis::new("Energy loss", 0.25, -12.5, "eV", false)];
            let mut s = Signal::new(&format!("SI {}", ty.name()), ty, vec![ny, nx, ne], axes, Source::Memory(&b));
            if !ty.is_complex() {
                s.signal_type = "EELS".into();
            }
            saved(&mut ex, &format!("syn_si_{}_{tag}.hspy", ty.name()), &[s], c);
        }

        // Several chunks with partial chunks at the edges.
        let b = pattern(PixelType::U16, 2517 * 3103, 44);
        let s = Signal::new("big image", PixelType::U16, vec![2517, 3103], image_axes(0.05, "nm"), Source::Memory(&b));
        saved(&mut ex, &format!("syn_tiled_u16_{tag}.hspy"), &[s], c);
        let b = pattern(PixelType::F32, 13 * 1501 * 1103, 55);
        let mut axes = vec![Axis::new("frame", 1.0, 0.0, "", true)];
        axes.extend(image_axes(0.1, "nm"));
        let s = Signal::new("big series", PixelType::F32, vec![13, 1501, 1103], axes, Source::Memory(&b));
        saved(&mut ex, &format!("syn_tiled_series_f32_{tag}.hspy"), &[s], c);
        let b = pattern(PixelType::U16, 131 * 117 * 2048, 66);
        let axes = vec![Axis::new("y", 0.5, 0.0, "nm", true), Axis::new("x", 0.5, 0.0, "nm", true),
                        Axis::new("Energy loss", 0.1, 200.0, "eV", false)];
        let mut s = Signal::new("big SI", PixelType::U16, vec![131, 117, 2048], axes, Source::Memory(&b));
        s.signal_type = "EELS".into();
        saved(&mut ex, &format!("syn_tiled_si_u16_{tag}.hspy"), &[s], c);

        // Several channels, each with its own type, recipe and metadata.
        let (a, b_, d) = (pattern(PixelType::U16, 64 * 64, 1), pattern(PixelType::F32, 64 * 64, 2), pattern(PixelType::I32, 64 * 64, 3));
        let mut sigs = vec![
            Signal::new("HAADF", PixelType::U16, vec![64, 64], image_axes(0.02, "nm"), Source::Memory(&a)),
            Signal::new("BF/ABF Å", PixelType::F32, vec![64, 64], image_axes(0.02, "nm"), Source::Memory(&b_)),
            Signal::new("iDPC", PixelType::I32, vec![64, 64], image_axes(0.02, "nm"), Source::Memory(&d)),
        ];
        for (i, s) in sigs.iter_mut().enumerate() {
            s.recipe = Some(sample_recipe(i));
            s.original_metadata.set("Detector.index", Meta::Int(i as i64));
        }
        saved(&mut ex, &format!("syn_channels_{tag}.hspy"), &sigs, c);

        // Metadata of every kind.
        let b = pattern(PixelType::U8, 16 * 16, 7);
        let mut s = Signal::new("metadata test", PixelType::U8, vec![16, 16], image_axes(1.0, "nm"), Source::Memory(&b));
        s.original_metadata = torture_metadata();
        s.metadata.set("General.original_filename", Meta::Str("sourcé.emd".into()));
        s.metadata.set("Acquisition_instrument.TEM.beam_energy", Meta::Float(200.0));
        saved(&mut ex, &format!("syn_metadata_{tag}.hspy"), &[s], c);

        // Data that doesn't compress at all.
        let mut r = Rng(99);
        let noise: Vec<u64> = (0..600 * 600).map(|_| r.next()).collect();
        let s = Signal::image("noise", 600, 600, &noise);
        saved(&mut ex, &format!("syn_noise_{tag}.hspy"), &[s], c);
    }
    ex.save(&dir, "expect_synth.json");

    // The recipes read back in Rust.
    for tag in ["plain", "gzip"] {
        let got = read_recipes(&dir.join(format!("syn_channels_{tag}.hspy"))).unwrap();
        let ok = got.len() == 3 && got.iter().enumerate().all(|(i, r)| r.index == i && r.recipe == sample_recipe(i));
        println!("recipe read back in Rust ({tag}): {}", if ok { "PASS" } else { "FAIL" });
    }
    let none = read_recipes(&dir.join("syn_noise_plain.hspy")).unwrap();
    println!("file without a recipe reads as empty: {}", if none.is_empty() { "PASS" } else { "FAIL" });
}

// ---------------------------------------------------------------- real files

struct RealSignal {
    title: String,
    ty: PixelType,
    shape: Vec<usize>,
    axes: Vec<Axis>,
    bytes: Vec<u8>,
    signal_type: String,
    metadata: Meta,
    original: Meta,
}

impl RealSignal {
    fn signal(&self) -> Signal<'_> {
        let mut s = Signal::new(&self.title, self.ty, self.shape.clone(), self.axes.clone(), Source::Memory(&self.bytes));
        s.signal_type = self.signal_type.clone();
        s.metadata = self.metadata.clone();
        s.original_metadata = self.original.clone();
        s
    }
}

fn base_meta(p: &Path, kv: Option<f64>) -> Meta {
    let mut m = Meta::map();
    m.set("General.original_filename", Meta::Str(p.file_name().unwrap().to_string_lossy().into()));
    if let Some(kv) = kv {
        m.set("Acquisition_instrument.TEM.beam_energy", Meta::Float(kv));
    }
    m
}

/// The DM reader decodes arrays up to 4096 values and only describes longer ones. Read those
/// from the file too, except the pixel data itself.
fn expand_dm_arrays(v: &mut Value, parent: &str, f: &mut std::fs::File) -> Result<(), String> {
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
                    f.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
                    f.read_exact(&mut raw).map_err(|e| e.to_string())?;
                    let items: Vec<Value> = raw.chunks_exact(width).map(|c| match kind.as_str() {
                        "octet" | "char" | "bool" => json!(c[0]),
                        "i16" => json!(i16::from_le_bytes([c[0], c[1]])),
                        "u16" => json!(u16::from_le_bytes([c[0], c[1]])),
                        "i32" => json!(bytemuck::pod_read_unaligned::<i32>(c)),
                        "u32" => json!(bytemuck::pod_read_unaligned::<u32>(c)),
                        "f32" => json!(bytemuck::pod_read_unaligned::<f32>(c) as f64),
                        "i64" => json!(bytemuck::pod_read_unaligned::<i64>(c)),
                        "u64" => json!(bytemuck::pod_read_unaligned::<u64>(c)),
                        _ => json!(bytemuck::pod_read_unaligned::<f64>(c)),
                    }).collect();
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

fn read_dm(p: &Path) -> Result<Vec<RealSignal>, String> {
    use openreadout_em::dm::{DmDataset, ImageDataType as T};
    let ds = DmDataset::open(p).map_err(|e| e.to_string())?;
    let mut tags = ds.tags().to_json();
    let mut tag_file = std::fs::File::open(p).map_err(|e| e.to_string())?;
    expand_dm_arrays(&mut tags, "", &mut tag_file)?;
    let mut out = Vec::new();
    for im in ds.images().iter().filter(|i| !i.thumbnail && i.dimensions.len() == 2) {
        let ty = match im.data_type {
            T::Uint8 => PixelType::U8, T::Int8 => PixelType::I8, T::Uint16 => PixelType::U16, T::Int16 => PixelType::I16,
            T::Uint32 => PixelType::U32, T::Int32 => PixelType::I32, T::Float32 => PixelType::F32, T::Float64 => PixelType::F64,
            t => return Err(format!("DM type {t:?}")),
        };
        let (w, h) = (im.dimensions[0] as usize, im.dimensions[1] as usize);
        let mut bytes = vec![0u8; w * h * ty.bytes()];
        let mut f = std::fs::File::open(p).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(im.data_offset.ok_or("no data")?)).map_err(|e| e.to_string())?;
        f.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let axis = |i: usize, name: &str| {
            let c = im.calibrations.get(i).cloned().unwrap_or_default();
            let scale = c.scale.unwrap_or(1.0);
            Axis::new(name, scale, -c.origin.unwrap_or(0.0) * scale, &c.units, false)
        };
        let group = ds.tags().group("ImageList").and_then(|l| l.children().get(im.list_index).copied());
        let kv = group.and_then(|g| g.value("ImageTags.Microscope Info.Voltage")).and_then(|v| v.as_f64()).map(|v| v / 1000.0);
        out.push(RealSignal {
            title: im.name.clone().filter(|n| !n.is_empty()).unwrap_or_else(|| p.file_stem().unwrap().to_string_lossy().into()),
            ty, shape: vec![h, w], axes: vec![axis(1, "y"), axis(0, "x")], bytes,
            signal_type: String::new(), metadata: base_meta(p, kv), original: Meta::from_json(&tags),
        });
    }
    Ok(out)
}

fn emd_json(f: &hdf5_pure::File, path: &str) -> Value {
    let Ok(d) = f.dataset(path) else { return Value::Null };
    let Ok(sh) = d.shape() else { return Value::Null };
    let raw = if sh.len() == 2 {
        d.read_raw_region(&[0, 0], &[sh[0], 1])
    } else {
        d.read_raw()
    };
    let Ok(raw) = raw else { return Value::Null };
    let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    serde_json::from_slice(&raw[..end]).unwrap_or(Value::Null)
}

fn num(v: &Value) -> Option<f64> {
    v.as_str().and_then(|s| s.parse().ok()).or(v.as_f64())
}

fn dtype(d: hdf5_pure::DType) -> Result<PixelType, String> {
    use hdf5_pure::DType as D;
    Ok(match d {
        D::U8 => PixelType::U8, D::I8 => PixelType::I8, D::U16 => PixelType::U16, D::I16 => PixelType::I16,
        D::U32 => PixelType::U32, D::I32 => PixelType::I32, D::F32 => PixelType::F32, D::F64 => PixelType::F64,
        other => return Err(format!("type {other}")),
    })
}

/// A JSON text stored as the first item of a string dataset.
fn emd_text_json(f: &hdf5_pure::File, path: &str) -> Value {
    f.dataset(path).ok().and_then(|d| d.read_string().ok())
        .and_then(|v| v.into_iter().next())
        .and_then(|t| serde_json::from_str(t.trim_matches(char::from(0))).ok())
        .unwrap_or(Value::Null)
}

/// The file-wide metadata groups Velox keeps beside the images.
fn emd_file_meta(f: &hdf5_pure::File) -> serde_json::Map<String, Value> {
    let mut out = serde_json::Map::new();
    for key in ["Displays", "Operations", "SharedProperties", "Features"] {
        let Ok(g) = f.group(key) else { continue };
        let mut d = serde_json::Map::new();
        for name in g.datasets().unwrap_or_default() {
            d.insert(name.clone(), emd_text_json(f, &format!("{key}/{name}")));
        }
        for name in g.groups().unwrap_or_default() {
            let Ok(sub) = f.group(&format!("{key}/{name}")) else { continue };
            let mut m = serde_json::Map::new();
            for item in sub.datasets().unwrap_or_default() {
                m.insert(item.clone(), emd_text_json(f, &format!("{key}/{name}/{item}")));
            }
            d.insert(name, Value::Object(m));
        }
        out.insert(key.to_string(), Value::Object(d));
    }
    out
}

fn read_emd_images(p: &Path) -> Result<Vec<RealSignal>, String> {
    let f = hdf5_pure::File::open_streaming(p).map_err(|e| e.to_string())?;
    let Ok(g) = f.group("Data/Image") else { return Ok(Vec::new()) };
    let mut ids = g.groups().map_err(|e| e.to_string())?;
    ids.sort();
    let file_meta = emd_file_meta(&f);
    let mut out = Vec::new();
    for id in ids {
        let d = f.dataset(&format!("Data/Image/{id}/Data")).map_err(|e| e.to_string())?;
        let sh: Vec<usize> = d.shape().map_err(|e| e.to_string())?.iter().map(|&n| n as usize).collect();
        if sh.len() != 3 || sh[2] != 1 {
            continue;
        }
        let ty = dtype(d.dtype().map_err(|e| e.to_string())?)?;
        let bytes = d.read_raw().map_err(|e| e.to_string())?;
        let mut md = emd_json(&f, &format!("Data/Image/{id}/Metadata"));
        if let Value::Object(m) = &mut md {
            m.extend(file_meta.clone());
        }
        let px = num(&md["BinaryResult"]["PixelSize"]["width"]);
        let py = num(&md["BinaryResult"]["PixelSize"]["height"]);
        let unit = md["BinaryResult"]["PixelUnitX"].as_str().unwrap_or("");
        let cal = |v: Option<f64>| match (v, unit) {
            (Some(v), "m") => (v * 1e9, "nm"),
            (Some(v), _) => (v, unit),
            _ => (1.0, ""),
        };
        let ((sy, uy), (sx, ux)) = (cal(py), cal(px));
        // Velox stores the position of the first pixel in the same unit as the pixel size.
        let origin = |k: &str| {
            let v = num(&md["BinaryResult"]["Offset"][k]).unwrap_or(0.0);
            if unit == "m" { v * 1e9 } else { v }
        };
        let kv = num(&md["Optics"]["AccelerationVoltage"]).map(|v| v / 1000.0);
        let det = md["BinaryResult"]["Detector"].as_str().unwrap_or("image");
        out.push(RealSignal {
            title: format!("{det} {}", &id[..8]), ty, shape: vec![sh[0], sh[1]],
            axes: vec![Axis::new("y", sy, origin("y"), uy, false), Axis::new("x", sx, origin("x"), ux, false)],
            bytes, signal_type: String::new(), metadata: base_meta(p, kv), original: Meta::from_json(&md),
        });
    }
    Ok(out)
}

fn read_emd_eels(p: &Path) -> Result<Vec<RealSignal>, String> {
    let f = hdf5_pure::File::open_streaming(p).map_err(|e| e.to_string())?;
    let Ok(g) = f.group("Data/EelsSpectrumImage") else { return Ok(Vec::new()) };
    let mut ids = g.groups().map_err(|e| e.to_string())?;
    ids.sort();
    let mut out = Vec::new();
    for id in ids {
        let root = format!("Data/EelsSpectrumImage/{id}");
        let d = f.dataset(&format!("{root}/Data")).map_err(|e| e.to_string())?;
        let sh: Vec<usize> = d.shape().map_err(|e| e.to_string())?.iter().map(|&n| n as usize).collect();
        let (nx, ne, ny) = (sh[0], sh[1], sh[2]);
        let ty = dtype(d.dtype().map_err(|e| e.to_string())?)?;
        let raw = d.read_raw().map_err(|e| e.to_string())?;
        // Stored (x, energy, y); saved as (y, x, energy).
        let b = ty.bytes();
        let mut bytes = vec![0u8; raw.len()];
        for y in 0..ny {
            for x in 0..nx {
                let from = (x * ne * ny + y) * b;
                let to = (y * nx + x) * ne * b;
                for e in 0..ne {
                    bytes[to + e * b..to + (e + 1) * b].copy_from_slice(&raw[from + e * ny * b..from + e * ny * b + b]);
                }
            }
        }
        let acq = emd_json(&f, &format!("{root}/AcquisitionMetadata"));
        let acq = acq.get("Data").cloned().unwrap_or(Value::Null);
        let md = emd_json(&f, &format!("{root}/Metadata"));
        let fov = &md["Optics"]["FullScanFieldOfView"];
        let (fx, fy) = (num(&fov["x"]), num(&fov["y"]));
        let units = if fx.is_some() && fy.is_some() { "nm" } else { "px" };
        let (disp, off) = (num(&acq["dispersion"]).unwrap_or(1.0), num(&acq["offset"]).unwrap_or(0.0));
        let kv = num(&md["Optics"]["AccelerationVoltage"]).map(|v| v / 1000.0);
        out.push(RealSignal {
            title: format!("EELS {off:.0} eV {}", &id[..8]), ty, shape: vec![ny, nx, ne],
            axes: vec![
                Axis::new("y", fy.map_or(1.0, |v| v / ny as f64 * 1e9), 0.0, units, true),
                Axis::new("x", fx.map_or(1.0, |v| v / nx as f64 * 1e9), 0.0, units, true),
                Axis::new("Energy loss", disp, off, "eV", false),
            ],
            bytes, signal_type: "EELS".into(), metadata: base_meta(p, kv),
            original: Meta::from_json(&json!({"AcquisitionMetadata": acq, "Metadata": md})),
        });
    }
    Ok(out)
}

fn real_inputs() -> Vec<(&'static str, PathBuf)> {
    let p = Path::new(PROJECTS);
    vec![
        ("dm4_4k", p.join(r"TMDfinder\inputs\HAADF_0333.dm4")),
        ("dm4_bf_4k", p.join(r"TMDfinder\inputs\BF_4MX_0337.dm4")),
        ("emd_11ch", p.join(r"Patch_PCA_denoise\test_data\1531 DPC HAADF-DF 12.0 Mx.emd")),
        ("emd_crop512", p.join(r"n2v_options\example_data\DPC HAADF-DF 18.5 Mx 1323 crop512.emd")),
        ("emd_1k", p.join(r"n2v_options\example_data\STEM HAADF 6.50 Mx 1320 0001.emd")),
        ("emd_512", p.join(r"n2v_options\example_data\STEM HAADF 6.50 Mx 1320.emd")),
        ("si_small", p.join(r"HS_load\SI DF 1638.emd")),
        ("si_10nm", p.join(r"HS_load\09102025 Data\20251009 2339 SI 10 nm.emd")),
    ]
}

fn read_real(p: &Path) -> Result<(Vec<RealSignal>, Vec<RealSignal>), String> {
    if !is_local(p) {
        return Err("online-only or missing: skipped".into());
    }
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dm4") || e.eq_ignore_ascii_case("dm3")) {
        Ok((read_dm(p)?, Vec::new()))
    } else {
        Ok((read_emd_images(p)?, read_emd_eels(p)?))
    }
}

fn real(out: &Path) {
    let dir = out.join("rt");
    std::fs::create_dir_all(&dir).unwrap();
    let mut ex = Expect::default();
    for (tag, p) in real_inputs() {
        let (images, eels) = match read_real(&p) {
            Ok(v) => v,
            Err(e) => {
                println!("{tag}: {e}");
                continue;
            }
        };
        for (kind, list) in [("img", &images), ("eels", &eels)] {
            if list.is_empty() {
                continue;
            }
            let mut sigs: Vec<Signal> = list.iter().map(RealSignal::signal).collect();
            for (i, s) in sigs.iter_mut().enumerate() {
                s.recipe = Some(sample_recipe(i));
            }
            for c in [GZ, Compression::None] {
                let name = format!("real_{tag}_{kind}_{}.hspy", if c == GZ { "gzip" } else { "plain" });
                let r = save_hdf5(&dir.join(&name), &sigs, &opts(c), &Job::new()).unwrap_or_else(|e| panic!("{name}: {e}"));
                println!("{name}: {} signals, {:.0} MB data, {:.0} MB file, {:.2} s {:?}",
                         sigs.len(), r.data_bytes as f64 / 1e6, r.file_bytes as f64 / 1e6, r.seconds, r.notes);
                ex.add(&dir, &name, &sigs, Some(&p), c, &r);
            }
        }
    }
    ex.save(&dir, "expect_real.json");
}

// ---------------------------------------------------------------- compression table

fn compress(out: &Path) {
    let dir = out.join("cmp");
    std::fs::create_dir_all(&dir).unwrap();
    let inputs = real_inputs();
    let mut cases: Vec<(String, RealSignal)> = Vec::new();
    for (tag, p) in &inputs {
        if !["dm4_4k", "emd_11ch", "emd_1k", "si_10nm"].contains(tag) {
            continue;
        }
        let Ok((mut images, mut eels)) = read_real(p) else { continue };
        if *tag == "emd_11ch" {
            // One integer detector image and one floating-point (processed) image.
            let i = images.iter().position(|s| s.ty == PixelType::U16).unwrap();
            let a = images.swap_remove(i);
            let j = images.iter().position(|s| s.ty == PixelType::F32).unwrap();
            let b = images.swap_remove(j);
            cases.push(("2k u16 detector (EMD)".into(), a));
            cases.push(("2k f32 processed (EMD)".into(), b));
        } else if *tag == "si_10nm" {
            cases.push(("EELS cube 128x128x2048 u16".into(), eels.remove(0)));
        } else {
            let s = images.remove(0);
            let label = format!("{}x{} {} ({})", s.shape[1], s.shape[0], s.ty.name(), if *tag == "dm4_4k" { "DM4" } else { "EMD" });
            cases.push((label, s));
        }
    }
    let levels = [Compression::None, Compression::ShuffleGzip { level: 1 }, GZ,
                  Compression::ShuffleGzip { level: 4 }, Compression::ShuffleGzip { level: 6 },
                  Compression::ShuffleGzip { level: 9 }];
    let mut rows = Vec::new();
    println!("{:<34} {:>10} {:>9} {:>9} {:>9}", "data", "setting", "seconds", "MB/s", "% size");
    for (label, rs) in &cases {
        let s = rs.signal();
        for c in levels {
            let p = dir.join("c.hspy");
            let mut best = f64::INFINITY;
            let mut bytes = 0;
            for _ in 0..3 {
                let r = save_hdf5(&p, std::slice::from_ref(&s), &opts(c), &Job::new()).unwrap();
                best = best.min(r.seconds);
                bytes = r.file_bytes;
            }
            let raw = s.total_bytes();
            let name = match c { Compression::None => "none".to_string(), Compression::ShuffleGzip { level } => format!("gzip {level}") };
            println!("{label:<34} {name:>10} {best:>9.3} {:>9.0} {:>9.1}", raw as f64 / 1e6 / best, 100.0 * bytes as f64 / raw as f64);
            rows.push(json!({"data": label, "setting": name, "seconds": best, "raw_bytes": raw, "file_bytes": bytes}));
        }
    }
    std::fs::remove_file(dir.join("c.hspy")).ok();
    std::fs::write(dir.join("compression.json"), serde_json::to_string_pretty(&rows).unwrap()).unwrap();
}

// ---------------------------------------------------------------- speed

/// A long series made from one real image, shifted a little each frame.
struct ShiftedSeries {
    base: Vec<f32>,
    h: usize,
    w: usize,
}

impl BlockSource for ShiftedSeries {
    fn read_block(&self, start: &[usize], count: &[usize], out: &mut [u8]) -> Result<(), String> {
        let out: &mut [f32] = bytemuck::cast_slice_mut(out);
        let (h, w) = (self.h, self.w);
        let mut o = 0;
        for f in start[0]..start[0] + count[0] {
            let (dy, dx) = (f * 7 % h, f * 3 % w);
            for y in start[1]..start[1] + count[1] {
                let row = (y + h - dy) % h * w;
                let mut x = (start[2] + w - dx) % w;
                let mut left = count[2];
                while left > 0 {
                    let run = left.min(w - x);
                    out[o..o + run].copy_from_slice(&self.base[row + x..row + x + run]);
                    o += run;
                    left -= run;
                    x = 0;
                }
            }
        }
        Ok(())
    }
}

fn as_f32(ty: PixelType, b: &[u8]) -> Vec<f32> {
    match ty {
        PixelType::F32 => b.chunks_exact(4).map(bytemuck::pod_read_unaligned::<f32>).collect(),
        PixelType::U16 => b.chunks_exact(2).map(|c| bytemuck::pod_read_unaligned::<u16>(c) as f32).collect(),
        PixelType::I32 => b.chunks_exact(4).map(|c| bytemuck::pod_read_unaligned::<i32>(c) as f32).collect(),
        PixelType::U32 => b.chunks_exact(4).map(|c| bytemuck::pod_read_unaligned::<u32>(c) as f32).collect(),
        t => panic!("unexpected {t:?}"),
    }
}

fn speed(out: &Path) {
    let dir = out.join("speed");
    std::fs::create_dir_all(&dir).unwrap();
    let inputs: BTreeMap<_, _> = real_inputs().into_iter().collect();
    let k1 = read_real(&inputs["emd_1k"]).unwrap().0.remove(0);
    let k4 = read_real(&inputs["dm4_4k"]).unwrap().0.remove(0);
    let mut rows = Vec::new();
    for c in [Compression::None, GZ] {
        let name = if c == Compression::None { "none" } else { "gzip 2" };
        for (label, s) in [("1k image", k1.signal()), ("4k image", k4.signal())] {
            let p = dir.join("s.hspy");
            let mut best = f64::INFINITY;
            let mut bytes = 0;
            for _ in 0..5 {
                let r = save_hdf5(&p, std::slice::from_ref(&s), &opts(c), &Job::new()).unwrap();
                best = best.min(r.seconds);
                bytes = r.file_bytes;
            }
            println!("{label:<28} {name:>7}: {:>7.1} ms, {:.1} MB file", best * 1e3, bytes as f64 / 1e6);
            rows.push(json!({"what": label, "compression": name, "seconds": best, "data_bytes": s.total_bytes(), "file_bytes": bytes}));
        }
    }
    let base = as_f32(k4.ty, &k4.bytes);
    let (h, w) = (k4.shape[0], k4.shape[1]);
    let src = ShiftedSeries { base, h, w };
    let frames = 64;
    let axes = vec![Axis::new("frame", 1.0, 0.0, "", true), Axis::new("y", k4.axes[0].scale, 0.0, &k4.axes[0].units, false),
                    Axis::new("x", k4.axes[1].scale, 0.0, &k4.axes[1].units, false)];
    let s = Signal::new("long series", PixelType::F32, vec![frames, h, w], axes, Source::Blocks(&src));
    let mut ex = Expect::default();
    for c in [Compression::None, GZ] {
        let tag = if c == Compression::None { "plain" } else { "gzip" };
        let n = format!("series_{tag}.hspy");
        let r = save_hdf5(&dir.join(&n), std::slice::from_ref(&s), &opts(c), &Job::new()).unwrap();
        println!("series {frames} x {h} x {w} f32 ({:.2} GB) {tag}: {:.1} s, {:.0} MB/s, {:.2} GB file", r.data_bytes as f64 / 1e9,
                 r.seconds, r.data_bytes as f64 / 1e6 / r.seconds, r.file_bytes as f64 / 1e9);
        rows.push(json!({"what": format!("series {frames} x {h} x {w} f32"), "compression": tag, "seconds": r.seconds,
                         "data_bytes": r.data_bytes, "file_bytes": r.file_bytes}));
        ex.add(&dir, &n, std::slice::from_ref(&s), Some(&inputs["dm4_4k"]), c, &r);
    }
    let t = Instant::now();
    let tp = dir.join("series.tif");
    export_tiff(&tp, &s, &TiffOptions { if_exists: IfExists::Replace, ..Default::default() }, &Job::new()).unwrap();
    let secs = t.elapsed().as_secs_f64();
    let size = std::fs::metadata(&tp).unwrap().len();
    println!("series as float32 TIFF: {secs:.1} s, {:.0} MB/s, {:.2} GB", size as f64 / 1e6 / secs, size as f64 / 1e9);
    rows.push(json!({"what": "series TIFF float32", "seconds": secs, "file_bytes": size}));
    std::fs::remove_file(dir.join("s.hspy")).ok();
    ex.save(&dir, "expect_speed.json");
    std::fs::write(dir.join("speed.json"), serde_json::to_string_pretty(&rows).unwrap()).unwrap();
}

// ---------------------------------------------------------------- safety

fn leftovers(dir: &Path) -> usize {
    std::fs::read_dir(dir).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().ends_with(".partial")).count()
}

/// Fails after a number of blocks.
struct Failing {
    data: Vec<u16>,
    shape: Vec<usize>,
    calls: AtomicU64,
    fail_at: u64,
}

impl BlockSource for Failing {
    fn read_block(&self, start: &[usize], count: &[usize], out: &mut [u8]) -> Result<(), String> {
        if self.calls.fetch_add(1, Ordering::SeqCst) >= self.fail_at {
            return Err("simulated read failure".into());
        }
        let (y0, x0) = (start[0], start[1]);
        let o: &mut [u16] = bytemuck::cast_slice_mut(out);
        for y in 0..count[0] {
            let a = (y0 + y) * self.shape[1] + x0;
            o[y * count[1]..(y + 1) * count[1]].copy_from_slice(&self.data[a..a + count[1]]);
        }
        Ok(())
    }
}

fn safety(out: &Path) {
    let dir = out.join("safety");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut failed = 0;
    let mut check = |name: &str, ok: bool| {
        println!("{}: {name}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            failed += 1;
        }
    };
    let (h, w) = (3000, 3000);
    let data: Vec<u16> = (0..h * w).map(|i| ((i * 31) ^ (i >> 3)) as u16).collect();
    let other: Vec<u16> = data.iter().map(|v| v.wrapping_add(1)).collect();
    let s = Signal::image("safety", h, w, &data).calibrated(0.1, "nm");
    let s2 = Signal::image("safety2", h, w, &other).calibrated(0.1, "nm");
    let refuse = Hdf5Options { threads: THREADS, ..Default::default() };
    let replace = Hdf5Options { threads: THREADS, if_exists: IfExists::Replace, ..Default::default() };
    let keep = Hdf5Options { threads: THREADS, if_exists: IfExists::KeepBoth, ..Default::default() };
    let p = dir.join("a.hspy");

    check("first save works", save_hdf5(&p, std::slice::from_ref(&s), &refuse, &Job::new()).is_ok());
    let original = std::fs::read(&p).unwrap();
    check("existing file is refused", matches!(save_hdf5(&p, std::slice::from_ref(&s2), &refuse, &Job::new()), Err(SaveError::Exists(_))));
    check("  and left unchanged", std::fs::read(&p).unwrap() == original);
    let r = save_hdf5(&p, std::slice::from_ref(&s2), &keep, &Job::new()).unwrap();
    check("keep both saves as a (1).hspy", r.path == dir.join("a (1).hspy") && std::fs::read(&p).unwrap() == original);
    let r = save_hdf5(&p, std::slice::from_ref(&s2), &keep, &Job::new()).unwrap();
    check("keep both again saves as a (2).hspy", r.path == dir.join("a (2).hspy"));
    check("wrong extension is refused", matches!(
        save_hdf5(&dir.join("a.h5"), std::slice::from_ref(&s), &refuse, &Job::new()), Err(SaveError::Invalid(_))));

    // Cancel half way, from the progress callback.
    let cancel_at_half = |frac: f64| {
        let slot: Arc<Mutex<Option<Job>>> = Arc::default();
        let slot2 = slot.clone();
        let job = Job::with_progress(move |pr| {
            if pr.stage == Stage::Writing && pr.fraction() >= frac {
                if let Some(j) = &*slot2.lock().unwrap() {
                    j.cancel();
                }
            }
        });
        *slot.lock().unwrap() = Some(job.clone());
        job
    };
    let q = dir.join("cancelled.hspy");
    let r = save_hdf5(&q, std::slice::from_ref(&s), &refuse, &cancel_at_half(0.5));
    check("cancel stops the save", matches!(r, Err(SaveError::Cancelled)));
    check("  and leaves no file", !q.exists());
    check("  and no temporary file", leftovers(&dir) == 0);
    let r = save_hdf5(&p, std::slice::from_ref(&s2), &replace, &cancel_at_half(0.5));
    check("cancelled replace returns cancelled", matches!(r, Err(SaveError::Cancelled)));
    check("  and keeps the old file intact", std::fs::read(&p).unwrap() == original);
    check("  and no temporary file", leftovers(&dir) == 0);

    let qt = dir.join("cancelled.tif");
    let (fh, fw, n) = (512, 512, 8);
    let series: Vec<u16> = (0..n * fh * fw).map(|i| (i % 60000) as u16).collect();
    let ss = Signal::series("series", n, fh, fw, &series);
    let r = export_tiff(&qt, &ss, &TiffOptions::default(), &cancel_at_half(0.5));
    check("cancel a TIFF export", matches!(r, Err(SaveError::Cancelled)) && !qt.exists() && leftovers(&dir) == 0);
    let job = Job::new();
    job.cancel();
    let qp = dir.join("cancelled.png");
    check("cancel a PNG export", matches!(export_png(&qp, &s, &RenderOptions::default(), IfExists::Refuse, &job), Err(SaveError::Cancelled))
          && !qp.exists() && leftovers(&dir) == 0);
    let prof = LineProfile { distance: (0..20000).map(|i| i as f64).collect(), columns: vec![("v".into(), vec![1.0; 20000])], ..Default::default() };
    let qc = dir.join("cancelled.csv");
    check("cancel a CSV export", matches!(export_profile(&qc, &prof, IfExists::Refuse, &job), Err(SaveError::Cancelled))
          && !qc.exists() && leftovers(&dir) == 0);

    // A read failure half way through.
    let fsrc = Failing { data: data.clone(), shape: vec![h, w], calls: AtomicU64::new(0), fail_at: 6 };
    let axes = vec![Axis::new("y", 1.0, 0.0, "", false), Axis::new("x", 1.0, 0.0, "", false)];
    let fs = Signal::new("failing", PixelType::U16, vec![h, w], axes, Source::Blocks(&fsrc));
    let qf = dir.join("failed.hspy");
    let r = save_hdf5(&qf, std::slice::from_ref(&fs), &refuse, &Job::new());
    check("a read failure is reported", matches!(r, Err(SaveError::Source(_))));
    check("  and leaves no file", !qf.exists() && leftovers(&dir) == 0);
    fsrc.calls.store(0, Ordering::SeqCst);
    let r = save_hdf5(&p, std::slice::from_ref(&fs), &replace, &Job::new());
    check("failed replace keeps the old file", r.is_err() && std::fs::read(&p).unwrap() == original && leftovers(&dir) == 0);

    // Progress.
    let seen: Arc<Mutex<Vec<Progress>>> = Arc::default();
    let seen2 = seen.clone();
    let job = Job::with_progress(move |pr| seen2.lock().unwrap().push(pr));
    let qq = dir.join("progress.hspy");
    save_hdf5(&qq, std::slice::from_ref(&s), &refuse, &job).unwrap();
    let v = seen.lock().unwrap();
    let rising = v.windows(2).all(|a| a[1].done >= a[0].done);
    let last = v.last().unwrap();
    check(&format!("progress rises and ends complete ({} updates)", v.len()),
          rising && v.len() > 3 && last.stage == Stage::Done && last.done == s.total_bytes() && v.iter().all(|x| x.total == s.total_bytes()));
    drop(v);

    // The destination is locked by another program at the moment of the final move.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        let lock = std::fs::OpenOptions::new().read(true).share_mode(0).open(&p).unwrap();
        let r = save_hdf5(&p, std::slice::from_ref(&s2), &replace, &Job::new());
        check("a locked destination gives an error", r.is_err());
        check("  and no temporary file", leftovers(&dir) == 0);
        drop(lock);
        check("  and the old file is intact", std::fs::read(&p).unwrap() == original);
    }

    // Two saves racing for one name: exactly one gets it.
    let race = dir.join("race.hspy");
    let wins = AtomicU64::new(0);
    let refused = AtomicU64::new(0);
    std::thread::scope(|sc| {
        for (i, d) in [&data, &other, &data, &other].into_iter().enumerate() {
            let (race, wins, refused, refuse) = (&race, &wins, &refused, &refuse);
            sc.spawn(move || {
                let t = format!("r{i}");
                let s = Signal::image(&t, 3000, 3000, d.as_slice());
                let o = Hdf5Options { threads: 1, ..refuse.clone() };
                match save_hdf5(race, std::slice::from_ref(&s), &o, &Job::new()) {
                    Ok(_) => { wins.fetch_add(1, Ordering::SeqCst); }
                    Err(SaveError::Exists(_)) => { refused.fetch_add(1, Ordering::SeqCst); }
                    Err(e) => println!("race error: {e}"),
                }
            });
        }
    });
    check("two saves to one name: one wins, others refused",
          wins.load(Ordering::SeqCst) == 1 && refused.load(Ordering::SeqCst) == 3 && leftovers(&dir) == 0);

    // The save is killed outright by the operating system.
    let exe = std::env::current_exe().unwrap();
    let killed = dir.join("killed.hspy");
    let mut child = std::process::Command::new(exe).arg(&dir).arg("kill-child").stdout(std::process::Stdio::piped()).spawn().unwrap();
    let mut line = [0u8; 1];
    child.stdout.as_mut().unwrap().read_exact(&mut line).unwrap();
    child.kill().unwrap();
    child.wait().unwrap();
    check("killed mid-save: no file at the destination", !killed.exists());
    let left = leftovers(&dir);
    println!("note: a killed save leaves {left} hidden .partial file(s), because nothing can run to delete it");
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        if e.file_name().to_string_lossy().ends_with(".partial") {
            let _ = std::fs::remove_file(e.path());
        }
    }
    println!("safety checks failed: {failed}");
}

/// Saves slowly until killed by `safety`.
fn kill_child(dir: &Path) {
    let n = 40_000_000usize;
    let data: Vec<u16> = (0..n).map(|i| (i ^ (i >> 5)) as u16).collect();
    let s = Signal::new("killed", PixelType::U16, vec![10, 2000, 2000],
                        vec![Axis::new("frame", 1.0, 0.0, "", true), Axis::new("y", 1.0, 0.0, "", false), Axis::new("x", 1.0, 0.0, "", false)],
                        Source::Memory(bytemuck::cast_slice(&data)));
    let said = AtomicBool::new(false);
    let job = Job::with_progress(move |pr| {
        if pr.done > 0 && !said.swap(true, Ordering::SeqCst) {
            print!("x");
            std::io::stdout().flush().unwrap();
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    });
    let o = Hdf5Options { threads: 1, compression: Compression::ShuffleGzip { level: 9 }, ..Default::default() };
    let _ = save_hdf5(&dir.join("killed.hspy"), &[s], &o, &job);
}

// ---------------------------------------------------------------- exports

fn export(out: &Path) {
    let dir = out.join("export");
    std::fs::create_dir_all(&dir).unwrap();
    let inputs: BTreeMap<_, _> = real_inputs().into_iter().collect();
    let k4 = read_real(&inputs["dm4_4k"]).unwrap().0.remove(0);
    let k1 = read_real(&inputs["emd_1k"]).unwrap().0.remove(0);
    let mut rows = Vec::new();
    let tiff = |depth| TiffOptions { depth, if_exists: IfExists::Replace };
    let tif = |name: &str, s: &Signal, depth: TiffDepth, rows: &mut Vec<Value>| {
        let t = Instant::now();
        let p = export_tiff(&dir.join(name), s, &tiff(depth), &Job::new()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let secs = t.elapsed().as_secs_f64();
        rows.push(json!({"file": name, "kind": "tiff", "depth": format!("{depth:?}"), "dtype": s.pixel_type.name(), "shape": s.shape,
                         "scale_x": s.axes[s.axes.len() - 1].scale, "scale_y": s.axes[s.axes.len() - 2].scale,
                         "offset_x": s.axes[s.axes.len() - 1].offset, "offset_y": s.axes[s.axes.len() - 2].offset,
                         "units": s.axes[s.axes.len() - 1].units, "frame_scale": s.axes[0].scale, "frame_units": s.axes[0].units,
                         "sha256": match s.source { Source::Memory(b) => sha(b), _ => String::new() },
                         "seconds": secs, "bytes": std::fs::metadata(p).unwrap().len()}));
    };
    tif("dm4_float32.tif", &k4.signal(), TiffDepth::Float32, &mut rows);
    tif("dm4_u16_auto.tif", &k4.signal(), TiffDepth::U16(U16Scaling::Auto), &mut rows);
    let v = as_f32(k4.ty, &k4.bytes);
    let mut sorted: Vec<f32> = v.iter().step_by(17).copied().collect();
    sorted.sort_unstable_by(f32::total_cmp);
    let (lo, hi) = (sorted[sorted.len() / 100] as f64, sorted[sorted.len() * 99 / 100] as f64);
    tif("dm4_u16_range.tif", &k4.signal(), TiffDepth::U16(U16Scaling::Range { min: lo, max: hi }), &mut rows);
    rows.last_mut().unwrap()["range"] = json!([lo, hi]);
    tif("emd_u16_exact.tif", &k1.signal(), TiffDepth::U16(U16Scaling::Exact), &mut rows);
    tif("emd_float32.tif", &k1.signal(), TiffDepth::Float32, &mut rows);

    // Units and origins ImageJ must understand.
    for (name, unit) in [("unit_um", "µm"), ("unit_angstrom", "Å"), ("unit_pm", "pm"), ("unit_none", "")] {
        let b = pattern(PixelType::F32, 40 * 60, 5);
        let mut s = Signal::new(name, PixelType::F32, vec![40, 60], image_axes(0.0375, unit), Source::Memory(&b));
        if unit.is_empty() {
            s.axes = vec![Axis::new("y", 1.0, 0.0, "", false), Axis::new("x", 1.0, 0.0, "", false)];
        }
        tif(&format!("{name}.tif"), &s, TiffDepth::Float32, &mut rows);
    }
    let (n, h, w) = (12, 128, 200);
    let b = pattern(PixelType::U16, n * h * w, 8);
    let mut axes = vec![Axis::new("time", 0.25, 0.0, "s", true)];
    axes.extend(image_axes(0.02, "nm"));
    let s = Signal::new("series", PixelType::U16, vec![n, h, w], axes, Source::Memory(&b));
    tif("series_float32.tif", &s, TiffDepth::Float32, &mut rows);
    tif("series_u16.tif", &s, TiffDepth::U16(U16Scaling::Exact), &mut rows);

    // PNG, clipboard, CSV.
    let mut pngs = Vec::new();
    let s4 = k4.signal();
    let bar = ScaleBar::default();
    let cases: [(&str, RenderOptions); 5] = [
        ("grey", RenderOptions::default()),
        ("grey_bar", RenderOptions { scale_bar: Some(bar), ..Default::default() }),
        ("inferno_bar", RenderOptions { colormap: Colormap::INFERNO, scale_bar: Some(ScaleBar { corner: Corner::BottomLeft, ..bar }), ..Default::default() }),
        ("viridis_gamma", RenderOptions { colormap: Colormap::VIRIDIS, gamma: 0.7, ..Default::default() }),
        ("black_bar_range", RenderOptions { contrast: Contrast::Range { min: lo as f32, max: hi as f32 },
                                            scale_bar: Some(ScaleBar { colour: BarColour::Black, corner: Corner::TopRight, length: None }), ..Default::default() }),
    ];
    for (name, o) in &cases {
        let t = Instant::now();
        let f = format!("png_{name}.png");
        let p = export_png(&dir.join(&f), &s4, o, IfExists::Replace, &Job::new()).unwrap();
        pngs.push(json!({"file": f, "seconds": t.elapsed().as_secs_f64(), "bytes": std::fs::metadata(p).unwrap().len(),
                         "width": s4.shape[1], "height": s4.shape[0], "bar": o.scale_bar.is_some()}));
    }
    let o = RenderOptions { colormap: Colormap::INFERNO, scale_bar: Some(bar), ..Default::default() };
    let t = Instant::now();
    let clip = clipboard_image(&k1.signal(), &o).unwrap();
    let dib = clip.to_dib();
    let clip_secs = t.elapsed().as_secs_f64();
    let mut bmp = Vec::with_capacity(dib.len() + 14);
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&(dib.len() as u32 + 14).to_le_bytes());
    bmp.extend_from_slice(&[0; 4]);
    bmp.extend_from_slice(&54u32.to_le_bytes());
    bmp.extend_from_slice(&dib);
    std::fs::write(dir.join("clipboard.bmp"), &bmp).unwrap();
    std::fs::write(dir.join("clipboard.rgba"), &clip.rgba).unwrap();
    std::fs::write(dir.join("clipboard.png"), clip.to_png().unwrap()).unwrap();

    let n = 257;
    let dist: Vec<f64> = (0..n).map(|i| i as f64 * 0.0123).collect();
    let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin() * 1234.5678901234).collect();
    let b: Vec<f64> = (0..n).map(|i| if i == 5 { f64::NAN } else { 1.0 / (i as f64 + 3.0) }).collect();
    let prof = LineProfile {
        title: "Profile of HAADF, 3 nm".into(), distance: dist.clone(), distance_units: "µm".into(),
        columns: vec![("HAADF".into(), a.clone()), ("BF, inverted \"x\"".into(), b.clone())],
        start: (10.5, 20.0), end: (200.25, 30.0), width_px: 3.0,
    };
    export_profile(&dir.join("profile.csv"), &prof, IfExists::Replace, &Job::new()).unwrap();
    let doc = json!({"tiffs": rows, "pngs": pngs,
        "clipboard": {"width": clip.width, "height": clip.height, "seconds": clip_secs, "sha256_rgba": sha(&clip.rgba)},
        "profile": {"distance": dist, "a": a,
                    "b": b.iter().map(|v| if v.is_nan() { Value::Null } else { json!(v) }).collect::<Vec<_>>()},
        "lut_inferno": Colormap::INFERNO.lut(), "lut_viridis": Colormap::VIRIDIS.lut(),
        "contrast_range": [lo, hi]});
    std::fs::write(dir.join("expect_export.json"), serde_json::to_string(&doc).unwrap()).unwrap();
    println!("exports written");
}

pub fn main() {
    let args: Vec<String> = crate::args().collect();
    if args.len() < 3 {
        eprintln!("usage: roundtrip <out_dir> synth|real|compress|speed|safety|export|all");
        std::process::exit(2);
    }
    let out = PathBuf::from(&args[1]);
    std::fs::create_dir_all(&out).unwrap();
    match args[2].as_str() {
        "synth" => synth(&out),
        "real" => real(&out),
        "compress" => compress(&out),
        "speed" => speed(&out),
        "safety" => safety(&out),
        "export" => export(&out),
        "kill-child" => kill_child(&out),
        "all" => {
            synth(&out);
            real(&out);
            safety(&out);
            export(&out);
        }
        other => panic!("unknown command {other}"),
    }
}
