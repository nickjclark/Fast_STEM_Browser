//! HDF5 files that HyperSpy opens directly, in its file layout (version 3.3):
//!
//! ```text
//! /  @file_format="HyperSpy" @file_format_version="3.3"
//! /Experiments/000_<title>   one group per signal, in order
//!     axis-0, axis-1, ...    calibration
//!     data                   the pixels, chunked
//!     metadata/              HyperSpy's metadata
//!     original_metadata/     the source file's metadata
//!     attributes/, learning_results/
//! /viewer/recipes_json       the layer stacks, as JSON in a byte dataset
//! ```
//!
//! HyperSpy reads only `/Experiments` and `/Analysis`, so `/viewer` doesn't affect it.

use std::collections::HashSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use rust_hdf5::{Complex32, Complex64, H5Dataset, H5File, H5Group, H5Type, HBool};
use serde_json::{Value, json};

use crate::model::{Axis, PixelType, Signal};
use crate::safe::{IfExists, TempFile};
use crate::{HDF5_EXTENSION, Job, Meta, MetaMap, Recipe, SaveError, Stage};

/// How the pixel data is compressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    None,
    /// Byte shuffle then gzip, `level` 1 (fastest) to 9 (smallest).
    ShuffleGzip { level: u32 },
}

impl Default for Compression {
    fn default() -> Self {
        Compression::ShuffleGzip { level: 2 }
    }
}

#[derive(Clone, Debug)]
pub struct Hdf5Options {
    pub compression: Compression,
    pub if_exists: IfExists,
    /// Threads used to prepare and compress chunks.
    pub threads: usize,
    /// Largest size of one chunk, in bytes.
    pub chunk_bytes: usize,
}

impl Default for Hdf5Options {
    fn default() -> Self {
        let cores = rayon::current_num_threads();
        Hdf5Options {
            compression: Compression::default(),
            if_exists: IfExists::Refuse,
            threads: cores.clamp(1, 8),
            chunk_bytes: 2 << 20,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SaveReport {
    /// Where the file ended up.
    pub path: PathBuf,
    pub file_bytes: u64,
    /// Size of the pixel data before compression.
    pub data_bytes: u64,
    pub seconds: f64,
    /// Things the user may want to know, such as metadata names that had to change.
    pub notes: Vec<String>,
}

/// A layer stack read back from a saved file.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedRecipe {
    /// Position of the signal in the file.
    pub index: usize,
    pub title: String,
    pub recipe: Recipe,
}

/// Save one or more signals (channels) to one file.
pub fn save_hdf5(path: &Path, signals: &[Signal], opt: &Hdf5Options, job: &Job) -> Result<SaveReport, SaveError> {
    let t = Instant::now();
    if signals.is_empty() {
        return Err(SaveError::Invalid("Nothing to save".into()));
    }
    let ext_ok = path.extension().is_some_and(|e| e.eq_ignore_ascii_case(HDF5_EXTENSION));
    if !ext_ok {
        return Err(SaveError::Invalid(format!("The file name must end in .{HDF5_EXTENSION}")));
    }
    if let Compression::ShuffleGzip { level } = opt.compression {
        if !(1..=9).contains(&level) {
            return Err(SaveError::Invalid(format!("Compression level {level} is not between 1 and 9")));
        }
    }
    for s in signals {
        s.validate()?;
    }
    let tmp = TempFile::begin(path, opt.if_exists)?;
    let mut notes = Vec::new();
    let data_bytes = write_file(tmp.path(), signals, opt, job, &mut notes)?;
    job.check()?;
    let done = tmp.commit()?;
    job.report(data_bytes, data_bytes, Stage::Done);
    Ok(SaveReport {
        // The file is saved: a share that can't say its size just then doesn't make it a failure.
        file_bytes: std::fs::metadata(&done).map_or(data_bytes, |m| m.len()),
        path: done,
        data_bytes,
        seconds: t.elapsed().as_secs_f64(),
        notes,
    })
}

fn write_file(path: &Path, signals: &[Signal], opt: &Hdf5Options, job: &Job, notes: &mut Vec<String>) -> Result<u64, SaveError> {
    let total: u64 = signals.iter().map(Signal::total_bytes).sum();
    // Called from a pool's thread, the writing works in that pool; else in a pool made for it.
    let pool = match rayon::current_thread_index() {
        Some(_) => None,
        None => Some(rayon::ThreadPoolBuilder::new().num_threads(opt.threads.max(1)).build().map_err(|e| SaveError::Hdf5(e.to_string()))?),
    };
    let file = H5File::options().best_effort_locking().create(path)?;
    file.set_attr_string("file_format", "HyperSpy")?;
    file.set_attr_string("file_format_version", "3.3")?;
    file.set_attr_string("software", crate::software())?;
    let exps = file.create_group("Experiments")?;
    let names = group_names(signals);
    let mut done = 0u64;
    let mut shared = Vec::new();
    job.report(0, total, Stage::Writing);
    for (s, name) in signals.iter().zip(&names) {
        job.check()?;
        let g = exps.create_group(name)?;
        g.set_attr_string("package", "hyperspy")?;
        g.set_attr_string("package_version", "2.4.0")?;
        write_tree(&g, &format!("/Experiments/{name}"), s, &mut shared, notes)?;
        write_data(&g, s, opt, pool.as_ref(), job, &mut done, total)?;
    }
    let recipes: Vec<Value> = signals.iter().enumerate()
        .filter_map(|(i, s)| match (&s.recipe, &s.graph) {
            (Some(r), _) => Some(json!({"index": i, "title": s.title, "recipe": r.to_json()})),
            (None, Some(g)) => Some(json!({"index": i, "title": s.title, "graph": g})),
            (None, None) => None,
        })
        .collect();
    if !recipes.is_empty() {
        let v = file.create_group("viewer")?;
        v.set_attr_numeric("format_version", &1i64)?;
        let bytes = serde_json::to_vec(&json!({"format_version": 1, "software": crate::software(), "signals": recipes}))
            .map_err(|e| SaveError::Hdf5(e.to_string()))?;
        let ds = v.new_dataset::<u8>().shape([bytes.len()]).create("recipes_json")?;
        ds.write_raw(&bytes)?;
    }
    job.check()?;
    job.report(total, total, Stage::Finishing);
    file.close()?;
    Ok(total)
}

/// A graph stored in a file in place of a layer stack, as JSON.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedGraph {
    /// Position of the signal in the file.
    pub index: usize,
    pub title: String,
    pub graph: Value,
}

/// The record of how each signal was made, as it is stored.
fn read_record(path: &Path) -> Result<Vec<Value>, SaveError> {
    let file = H5File::options().best_effort_locking().open(path)?;
    let Ok(ds) = file.dataset("viewer/recipes_json") else {
        return Ok(Vec::new());
    };
    let bytes: Vec<u8> = ds.read_raw()?;
    let bad = || SaveError::Invalid("The filters stored in this file are not readable".into());
    let doc: Value = serde_json::from_slice(&bytes).map_err(|_| bad())?;
    Ok(doc.get("signals").and_then(Value::as_array).ok_or_else(bad)?.clone())
}

/// Read the graphs stored in a file in place of layer stacks. Empty if it has none.
pub fn read_graphs(path: &Path) -> Result<Vec<SavedGraph>, SaveError> {
    let bad = || SaveError::Invalid("The graph stored in this file is not readable".into());
    let mut out = Vec::new();
    for e in read_record(path)? {
        let Some(graph) = e.get("graph") else { continue };
        out.push(SavedGraph {
            index: e.get("index").and_then(Value::as_u64).ok_or_else(bad)? as usize,
            title: e.get("title").and_then(Value::as_str).ok_or_else(bad)?.to_string(),
            graph: graph.clone(),
        });
    }
    Ok(out)
}

/// Read the layer stacks stored in a file. Empty if it has none.
pub fn read_recipes(path: &Path) -> Result<Vec<SavedRecipe>, SaveError> {
    let bad = || SaveError::Invalid("The filters stored in this file are not readable".into());
    let mut out = Vec::new();
    for e in read_record(path)? {
        if e.get("recipe").is_none() {
            continue;
        }
        out.push(SavedRecipe {
            index: e.get("index").and_then(Value::as_u64).ok_or_else(bad)? as usize,
            title: e.get("title").and_then(Value::as_str).ok_or_else(bad)?.to_string(),
            recipe: Recipe::from_json(e.get("recipe").ok_or_else(bad)?)?,
        });
    }
    Ok(out)
}

/// The record of how one signal of a saved file was made, as it is stored: a graph, or a layer
/// stack, as JSON that the engine's reader takes.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedFilters {
    /// Position of the signal in the file.
    pub index: usize,
    pub title: String,
    pub record: Value,
}

/// Read the filters stored in a file, a graph or a layer stack for each signal that has one,
/// without reading them. Empty if it has none.
pub fn read_filter_records(path: &Path) -> Result<Vec<SavedFilters>, SaveError> {
    let bad = || SaveError::Invalid("The filters stored in this file are not readable".into());
    let mut out = Vec::new();
    for e in read_record(path)? {
        let Some(record) = e.get("graph").or_else(|| e.get("recipe")) else { continue };
        out.push(SavedFilters {
            index: e.get("index").and_then(Value::as_u64).ok_or_else(bad)? as usize,
            title: e.get("title").and_then(Value::as_str).ok_or_else(bad)?.to_string(),
            record: record.clone(),
        });
    }
    Ok(out)
}

/// Group names that keep the signals in order, since readers list groups by name.
fn group_names(signals: &[Signal]) -> Vec<String> {
    signals.iter().enumerate().map(|(i, s)| {
        let t: String = s.title.chars().take(60)
            .map(|c| if c.is_alphanumeric() || " -_".contains(c) { c } else { '_' })
            .collect();
        format!("{i:03}_{t}")
    }).collect()
}

// ------------------------------------------------------------------- metadata

/// Longest numeric list stored as an attribute; longer ones become datasets.
const ATTR_ARRAY_MAX: usize = 256;

/// Names HyperSpy's reader treats specially; a source key starting with one gets a prefix.
const RESERVED: [&str; 8] = ["_sig_", "_list_", "_tuple_", "_bs_", "_datetime_", "_hspy_AxesManager_",
                             "_ragged_shapes_", "_None_"];

/// Original-metadata groups already in the file: (name, content, path).
type Shared<'a> = Vec<(String, &'a Meta, String)>;

fn write_tree<'a>(g: &H5Group, path: &str, s: &'a Signal, shared: &mut Shared<'a>, notes: &mut Vec<String>) -> Result<(), SaveError> {
    for (i, a) in s.axes.iter().enumerate() {
        write_axis(&g.create_group(&format!("axis-{i}"))?, a, s.shape[i])?;
    }
    let attrs = g.create_group("attributes")?;
    attrs.set_attr_numeric("_lazy", &HBool::from(false))?;
    attrs.set_attr_numeric("ragged", &HBool::from(false))?;
    g.create_group("learning_results")?;

    let mut md = Meta::map();
    md.set("General.title", Meta::Str(s.title.clone()));
    md.set("Signal.signal_type", Meta::Str(s.signal_type.clone()));
    if !s.quantity.is_empty() {
        md.set("Signal.quantity", Meta::Str(s.quantity.clone()));
    }
    md.set("_HyperSpy.Folding.original_axes_manager", Meta::None);
    md.set("_HyperSpy.Folding.original_shape", Meta::None);
    md.set("_HyperSpy.Folding.signal_unfolded", Meta::Bool(false));
    md.set("_HyperSpy.Folding.unfolded", Meta::Bool(false));
    md.merge(&s.metadata);

    let mut st = MetaStats::default();
    let Meta::Map(m) = &md else { unreachable!() };
    write_map(&g.create_group("metadata")?, m, &mut st)?;
    let om = g.create_group("original_metadata")?;
    if let Meta::Map(m) = &s.original_metadata {
        write_original(&om, &format!("{path}/original_metadata"), m, shared, &mut st)?;
    }
    if st.renamed > 0 {
        notes.push(format!("{}: {} metadata names changed to fit HDF5", s.title, st.renamed));
    }
    if st.nul_strings > 0 {
        notes.push(format!("{}: {} metadata texts had NUL characters removed", s.title, st.nul_strings));
    }
    Ok(())
}

fn write_axis(g: &H5Group, a: &Axis, size: usize) -> Result<(), SaveError> {
    let text = |v: &str| if v.is_empty() { "_None_".to_string() } else { v.to_string() };
    g.set_attr_string("_type", "UniformDataAxis")?;
    g.set_attr_string("name", &text(&a.name))?;
    g.set_attr_string("units", &text(&a.units))?;
    g.set_attr_numeric("size", &(size as i64))?;
    g.set_attr_numeric("scale", &a.scale)?;
    g.set_attr_numeric("offset", &a.offset)?;
    g.set_attr_numeric("navigate", &HBool::from(a.navigate))?;
    g.set_attr_numeric("is_binned", &HBool::from(false))?;
    Ok(())
}

#[derive(Default)]
struct MetaStats {
    renamed: usize,
    nul_strings: usize,
}

fn clean_key(k: &str) -> String {
    let mut s: String = k.chars().map(|c| if c == '/' || c == '\0' { '_' } else { c }).collect();
    if s.is_empty() {
        s = "_empty".into();
    }
    // HDF5 reserves these two names, and HyperSpy can't tell "_." from "_..".
    if s == "." {
        s = "_dot".into();
    } else if s == ".." {
        s = "_dotdot".into();
    }
    if RESERVED.iter().any(|p| s.starts_with(p)) {
        s = format!("key{s}");
    }
    s
}

/// The entries of a map with names that are safe to store and unique.
fn clean_entries<'a>(m: &'a MetaMap, st: &mut MetaStats) -> Vec<(String, &'a String, &'a Meta)> {
    let mut used = HashSet::new();
    m.iter().map(|(k, v)| {
        let mut key = clean_key(k);
        let mut n = 2;
        while !used.insert(key.clone()) {
            key = format!("{}_{n}", clean_key(k));
            n += 1;
        }
        if key != *k {
            st.renamed += 1;
        }
        (key, k, v)
    }).collect()
}

fn write_map(g: &H5Group, m: &MetaMap, st: &mut MetaStats) -> Result<(), SaveError> {
    for (key, _, v) in clean_entries(m, st) {
        write_value(g, &key, v, st)?;
    }
    Ok(())
}

/// Channels of one file often carry the same file-wide metadata. A group identical to one
/// already written is stored as a link to it, which keeps the file small and the save fast.
/// HyperSpy reads a link like any other group.
fn write_original<'a>(g: &H5Group, path: &str, m: &'a MetaMap, shared: &mut Shared<'a>, st: &mut MetaStats) -> Result<(), SaveError> {
    for (key, k, v) in clean_entries(m, st) {
        if !matches!(v, Meta::Map(_)) {
            write_value(g, &key, v, st)?;
            continue;
        }
        if let Some((_, _, target)) = shared.iter().find(|(n, c, _)| n == k && *c == v) {
            g.link(&key, target)?;
        } else {
            write_value(g, &key, v, st)?;
            shared.push((k.clone(), v, format!("{path}/{key}")));
        }
    }
    Ok(())
}

fn write_numbers<T: H5Type>(g: &H5Group, key: &str, v: &[T]) -> Result<(), SaveError> {
    if v.len() <= ATTR_ARRAY_MAX {
        g.set_attr_array_numeric(key, v)?;
    } else {
        g.new_dataset::<T>().shape([v.len()]).create(key)?.write_raw(v)?;
    }
    Ok(())
}

fn write_value(g: &H5Group, key: &str, v: &Meta, st: &mut MetaStats) -> Result<(), SaveError> {
    let empty_list = |g: &H5Group| g.set_attr_string(&format!("_list_empty_{key}"), "_None_");
    let clean = |s: &str, st: &mut MetaStats| -> String {
        if s.contains('\0') {
            st.nul_strings += 1;
            s.replace('\0', "")
        } else {
            s.to_string()
        }
    };
    match v {
        Meta::None => g.set_attr_string(key, "_None_")?,
        Meta::Bool(b) => g.set_attr_numeric(key, &HBool::from(*b))?,
        Meta::Int(i) => g.set_attr_numeric(key, i)?,
        Meta::Float(f) => g.set_attr_numeric(key, f)?,
        Meta::Str(s) => g.set_attr_string(key, &clean(s, st))?,
        Meta::Ints(x) if x.is_empty() => empty_list(g)?,
        Meta::Floats(x) if x.is_empty() => empty_list(g)?,
        Meta::Strs(x) if x.is_empty() => empty_list(g)?,
        Meta::List(x) if x.is_empty() => empty_list(g)?,
        Meta::Ints(x) => write_numbers(g, key, x)?,
        Meta::Floats(x) => write_numbers(g, key, x)?,
        Meta::Strs(x) => {
            let owned: Vec<String> = x.iter().map(|s| clean(s, st)).collect();
            let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
            g.write_vlen_strings(&format!("_list_{key}"), &refs)?;
        }
        Meta::List(x) => {
            // HyperSpy sorts the items by name, so the numbers are zero-padded.
            let sub = g.create_group(&format!("_list_{}_{key}", x.len()))?;
            let width = (x.len() - 1).to_string().len();
            for (i, item) in x.iter().enumerate() {
                write_value(&sub, &format!("{i:0width$}"), item, st)?;
            }
        }
        Meta::Map(m) => write_map(&g.create_group(key)?, m, st)?,
    }
    Ok(())
}

// ------------------------------------------------------------------- pixels

/// A chunk shape: whole signals where they fit in `target` bytes, otherwise tiles, and as
/// many navigation positions as fit.
pub(crate) fn choose_chunks(shape: &[usize], axes: &[Axis], elem: usize, target: usize) -> Vec<usize> {
    let bytes = |c: &[usize]| c.iter().product::<usize>() * elem;
    let mut c: Vec<usize> = shape.iter().zip(axes).map(|(&n, a)| if a.navigate { 1 } else { n }).collect();
    while bytes(&c) > target {
        let (i, &largest) = c.iter().enumerate().max_by_key(|&(_, v)| *v).unwrap();
        if largest <= 1 {
            break;
        }
        c[i] = largest.div_ceil(2);
    }
    loop {
        let grow = (0..c.len()).filter(|&i| axes[i].navigate && c[i] < shape[i]).min_by_key(|&i| c[i]);
        let Some(i) = grow else { break };
        if bytes(&c) * 2 > target {
            break;
        }
        c[i] = (c[i] * 2).min(shape[i]);
    }
    c
}

fn create_dataset(g: &H5Group, s: &Signal, chunk: &[usize], comp: Compression) -> Result<H5Dataset, SaveError> {
    fn make<T: H5Type>(g: &H5Group, shape: &[usize], chunk: &[usize], comp: Compression) -> rust_hdf5::Result<H5Dataset> {
        let mut b = g.new_dataset::<T>().shape(shape).chunk(chunk);
        if let Compression::ShuffleGzip { level } = comp {
            b = b.shuffle_deflate(level);
        }
        b.create("data")
    }
    let sh = &s.shape;
    Ok(match s.pixel_type {
        PixelType::U8 => make::<u8>(g, sh, chunk, comp),
        PixelType::I8 => make::<i8>(g, sh, chunk, comp),
        PixelType::U16 => make::<u16>(g, sh, chunk, comp),
        PixelType::I16 => make::<i16>(g, sh, chunk, comp),
        PixelType::U32 => make::<u32>(g, sh, chunk, comp),
        PixelType::I32 => make::<i32>(g, sh, chunk, comp),
        PixelType::U64 => make::<u64>(g, sh, chunk, comp),
        PixelType::I64 => make::<i64>(g, sh, chunk, comp),
        PixelType::F32 => make::<f32>(g, sh, chunk, comp),
        PixelType::F64 => make::<f64>(g, sh, chunk, comp),
        PixelType::C64 => make::<Complex32>(g, sh, chunk, comp),
        PixelType::C128 => make::<Complex64>(g, sh, chunk, comp),
    }?)
}

fn write_data(g: &H5Group, s: &Signal, opt: &Hdf5Options, pool: Option<&rayon::ThreadPool>, job: &Job,
              done: &mut u64, total: u64) -> Result<(), SaveError> {
    let elem = s.pixel_type.bytes();
    let chunk = choose_chunks(&s.shape, &s.axes, elem, opt.chunk_bytes.max(elem));
    let ds = create_dataset(g, s, &chunk, opt.compression)?;
    let grid: Vec<usize> = s.shape.iter().zip(&chunk).map(|(&n, &c)| n.div_ceil(c)).collect();
    let n_chunks: usize = grid.iter().product();
    let coords_of = |mut idx: usize| -> Vec<usize> {
        let mut c = vec![0; grid.len()];
        for d in (0..grid.len()).rev() {
            c[d] = idx % grid[d];
            idx /= grid[d];
        }
        c
    };
    let batch = (opt.threads.max(1) * 2).max(4);
    let mut i = 0;
    while i < n_chunks {
        job.check()?;
        let end = (i + batch).min(n_chunks);
        let prepare = || {
            (i..end).into_par_iter()
                .map(|idx| prepare_chunk(s, &coords_of(idx), &chunk, opt.compression))
                .collect::<Vec<Result<Prepared, SaveError>>>()
        };
        let prepared = match pool {
            Some(p) => p.install(prepare),
            None => prepare(),
        };
        for (k, p) in prepared.into_iter().enumerate() {
            let p = p?;
            let coords = coords_of(i + k);
            match opt.compression {
                Compression::None => ds.write_chunk_at(&coords, &p.bytes)?,
                Compression::ShuffleGzip { .. } => ds.write_chunk_raw_at(&coords, &p.bytes, p.filter_mask)?,
            }
            *done += p.raw_bytes;
        }
        job.report(*done, total, Stage::Writing);
        i = end;
    }
    Ok(())
}

struct Prepared {
    bytes: Vec<u8>,
    filter_mask: u32,
    /// Pixel bytes this chunk holds, without the padding of chunks at the edge.
    raw_bytes: u64,
}

fn prepare_chunk(s: &Signal, coords: &[usize], chunk: &[usize], comp: Compression) -> Result<Prepared, SaveError> {
    let elem = s.pixel_type.bytes();
    let start: Vec<usize> = coords.iter().zip(chunk).map(|(&c, &n)| c * n).collect();
    let count: Vec<usize> = start.iter().zip(chunk).zip(&s.shape).map(|((&a, &c), &n)| c.min(n - a)).collect();
    let full = chunk.iter().product::<usize>() * elem;
    let raw_bytes = (count.iter().product::<usize>() * elem) as u64;
    let mut buf = vec![0u8; full];
    if count == chunk {
        s.read_block(&start, &count, &mut buf)?;
    } else {
        let mut part = vec![0u8; raw_bytes as usize];
        s.read_block(&start, &count, &mut part)?;
        place_block(&part, &count, chunk, elem, &mut buf);
    }
    let Compression::ShuffleGzip { level } = comp else {
        return Ok(Prepared { bytes: buf, filter_mask: 0, raw_bytes });
    };
    let shuffled = shuffle(&buf, elem);
    let mut enc = flate2::write::ZlibEncoder::new(Vec::with_capacity(full / 2), flate2::Compression::new(level));
    enc.write_all(&shuffled)?;
    let packed = enc.finish()?;
    // Data that doesn't shrink is stored as it is, with both filters marked as skipped.
    if packed.len() >= full {
        Ok(Prepared { bytes: buf, filter_mask: 0b11, raw_bytes })
    } else {
        Ok(Prepared { bytes: packed, filter_mask: 0, raw_bytes })
    }
}

/// Put a smaller block at the start of a full chunk.
fn place_block(part: &[u8], count: &[usize], chunk: &[usize], elem: usize, out: &mut [u8]) {
    let n = chunk.len();
    let mut stride = vec![elem; n];
    for d in (0..n - 1).rev() {
        stride[d] = stride[d + 1] * chunk[d + 1];
    }
    let run = count[n - 1] * elem;
    let mut idx = vec![0usize; n - 1];
    let mut from = 0;
    loop {
        let off: usize = idx.iter().zip(&stride).map(|(&i, &s)| i * s).sum();
        out[off..off + run].copy_from_slice(&part[from..from + run]);
        from += run;
        let mut d = n - 1;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            idx[d] += 1;
            if idx[d] < count[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

/// HDF5's shuffle filter: all first bytes of the elements, then all second bytes, and so on.
fn shuffle(src: &[u8], elem: usize) -> Vec<u8> {
    if elem == 1 {
        return src.to_vec();
    }
    let n = src.len() / elem;
    let mut out = vec![0u8; src.len()];
    for (b, part) in out.chunks_exact_mut(n).enumerate() {
        for (x, e) in part.iter_mut().zip(src.chunks_exact(elem)) {
            *x = e[b];
        }
    }
    out
}
