//! HyperSpy files (`.hspy`): HDF5 with one group per signal under `/Experiments`, each holding
//! `data`, one `axis-N` group per dimension of `data` (in its order) and `metadata` /
//! `original_metadata` trees. The viewer's own saved files have the same layout.
//!
//! A signal with two signal axes is an image; one navigation axis before them makes it a series
//! of frames. Spectra and data with more dimensions are left out. Compressed or chunked data is
//! decompressed into memory once, at open.

use std::path::Path;

use serde_json::{Map, Value};

use super::{Cal, Calibration, Image, Layout, Px, ScanTiming, channel_names, err, file_size, gb, image_bytes, little_endian, open_pixels, too_large, MOST_PER_FILE_BYTE};

/// One `axis-N` group.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Axis {
    pub scale: f64,
    pub offset: f64,
    pub units: String,
    pub navigate: bool,
}

/// What a signal in the file is.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Kind {
    /// Rows, columns and frames.
    Image { h: usize, w: usize, frames: usize },
    Spectrum,
    /// Anything else, by its number of dimensions.
    Other(usize),
}

/// One signal of the file.
#[derive(Clone, Debug)]
pub(crate) struct Signal {
    /// Its group under `/Experiments`.
    pub group: String,
    /// `metadata/General/title`, if it has one.
    pub title: Option<String>,
    pub kind: Kind,
    pub cal: Calibration,
}

/// Units HyperSpy writes for an axis without any.
fn unit(s: &str) -> String {
    match s.trim() {
        "_None_" | "<undefined>" | "None" => String::new(),
        t => t.to_string(),
    }
}

fn num(v: Option<&hdf5_pure::AttrValue>) -> Option<f64> {
    let v = v?;
    v.as_f64().or_else(|| v.as_i64().map(|i| i as f64))
}

pub(crate) fn axis(f: &hdf5_pure::File, path: &str) -> Option<Axis> {
    let a = f.group(path).ok()?.attrs().ok()?;
    let scale = num(a.get("scale")).filter(|s| s.is_finite()).unwrap_or(1.0);
    let offset = num(a.get("offset")).filter(|s| s.is_finite()).unwrap_or(0.0);
    let units = a.get("units").and_then(|u| u.as_str()).map(unit).unwrap_or_default();
    // h5py writes booleans as 8-bit integers.
    let navigate = a.get("navigate").and_then(|n| n.as_i64()).is_some_and(|n| n != 0);
    Some(Axis { scale, offset, units, navigate })
}

/// Which of the shape's dimensions are frames and which the image, from the axes' `navigate`.
fn kind_of(shape: &[u64], axes: &[Axis]) -> Kind {
    let n = shape.len();
    let signal: Vec<usize> = (0..n).filter(|&i| !axes[i].navigate).collect();
    let side = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
    match (n, signal.as_slice()) {
        (2, [0, 1]) => Kind::Image { h: side(shape[0]), w: side(shape[1]), frames: 1 },
        (3, [1, 2]) => Kind::Image { h: side(shape[1]), w: side(shape[2]), frames: side(shape[0]) },
        (_, [_]) => Kind::Spectrum,
        _ => Kind::Other(n),
    }
}

/// The signals in the file, in the order of their groups.
pub(crate) fn signals(f: &hdf5_pure::File) -> Result<Vec<Signal>, String> {
    let groups = f.group("Experiments").map_err(|_| "not a HyperSpy file".to_string())?.groups().map_err(err)?;
    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        let base = format!("Experiments/{g}");
        let Ok(shape) = f.dataset(&format!("{base}/data")).and_then(|d| d.shape()) else { continue };
        // Every dimension needs its axis; a file without them is read as plain dimensions.
        let axes: Vec<Axis> = (0..shape.len())
            .map(|i| axis(f, &format!("{base}/axis-{i}")).unwrap_or(Axis { scale: 1.0, offset: 0.0, units: String::new(), navigate: shape.len() == 3 && i == 0 }))
            .collect();
        let kind = kind_of(&shape, &axes);
        let cal = match kind {
            Kind::Image { .. } => {
                let k = axes.len();
                let c = |a: &Axis| Cal { scale: a.scale, offset: a.offset, unit: a.units.clone() };
                Calibration { y: c(&axes[k - 2]), x: c(&axes[k - 1]), frame: if k == 3 { c(&axes[0]) } else { Cal::default() } }
            }
            _ => Calibration::default(),
        };
        let title = f
            .group(&format!("{base}/metadata/General"))
            .ok()
            .and_then(|m| m.attrs().ok())
            .and_then(|a| a.get("title").and_then(|t| t.as_str()).map(|t| t.trim().to_string()))
            .filter(|t| !t.is_empty());
        out.push(Signal { group: g, title, kind, cal });
    }
    Ok(out)
}

/// Why a file has no image to show.
fn no_image(all: &[Signal]) -> String {
    if all.iter().any(|s| s.kind == Kind::Spectrum) {
        "spectrum only".into()
    } else if let Some(Kind::Other(n)) = all.iter().map(|s| s.kind.clone()).next() {
        format!("{n}-D data")
    } else {
        "no image in file".into()
    }
}

/// The name shown for each image: its title, or its group's name. HyperSpy calls the group of a
/// signal without a title `__unnamed__`; that one is numbered instead ("Image 1").
pub(crate) fn names(images: &[&Signal]) -> Vec<String> {
    let label = |s: &Signal| s.title.clone().or_else(|| (!s.group.starts_with("__unnamed__")).then(|| s.group.clone()));
    channel_names(images.iter().map(|s| (label(s), None)).collect())
}

pub(crate) fn open(path: &Path, channel: usize) -> Result<Image, String> {
    let f = hdf5_pure::File::open_streaming(path).map_err(err)?;
    let all = signals(&f)?;
    let images: Vec<&Signal> = all.iter().filter(|s| matches!(s.kind, Kind::Image { .. })).collect();
    if images.is_empty() {
        return Err(no_image(&all));
    }
    let channel = channel.min(images.len() - 1);
    let channels = names(&images);
    let sig = images[channel];
    let Kind::Image { h, w, frames } = sig.kind else { unreachable!() };
    let ds = f.dataset(&format!("Experiments/{}/data", sig.group)).map_err(err)?;
    use hdf5_pure::DType as D;
    let px = match ds.dtype().map_err(err)? {
        D::U8 => Px::U8, D::I8 => Px::I8, D::U16 => Px::U16, D::I16 => Px::I16,
        D::U32 => Px::U32, D::I32 => Px::I32, D::F32 => Px::F32, D::F64 => Px::F64,
        D::Compound(_) => return Err("complex image".into()),
        d => return Err(format!("data type {d}")),
    };
    if !little_endian(&ds.datatype().map_err(err)?) {
        return Err("big-endian data".into());
    }
    let bytes = image_bytes(w, h, frames, px)?;
    let file_len = file_size(path)?;
    if bytes > file_len.saturating_mul(MOST_PER_FILE_BYTE) {
        return Err(too_large(w, h, frames));
    }
    // Frames come one after another, as in DM files. Plain contiguous data is read where it lies;
    // anything chunked or compressed is read whole into memory, in the same order.
    let contiguous = match ds.layout().map_err(err)? {
        hdf5_pure::Layout::Contiguous { address, .. } if ds.filters().map_err(err)?.is_empty() => {
            let offset = address.ok_or("no data written")?;
            if offset.checked_add(bytes).is_none_or(|end| end > file_len) {
                return Err("the file is shorter than its header says".into());
            }
            Some(offset)
        }
        _ => None,
    };
    let dataset = format!("Experiments/{}/data", sig.group);
    // A compressed series: its first frame now, the rest from the file when asked for.
    let lazy = (contiguous.is_none() && frames > 1).then(|| super::Lazy { dataset: dataset.clone(), axis: 0 });
    let (offset, mem) = match (contiguous, &lazy) {
        (Some(o), _) => (o, None),
        (None, Some(l)) => (0, Some(l.read(path, 0, 1, w, h, px.bytes())?)),
        (None, None) => {
            if let Some(room) = crate::memory_room(0).filter(|r| bytes > *r) {
                return Err(format!("it needs {} of memory and {} is available", gb(bytes), gb(room)));
            }
            let m = super::read_raw_parallel(&ds).map_err(err)?;
            if (m.len() as u64) < bytes {
                return Err("the file holds fewer pixels than it declares".into());
            }
            (0, Some(m))
        }
    };
    let good = |s: f64| s.is_finite() && s > 0.0;
    let scale = (!sig.cal.x.unit.is_empty() && good(sig.cal.x.scale)).then_some(sig.cal.x.scale);
    let unit = if scale.is_some() { sig.cal.x.unit.clone() } else { String::new() };
    let file = open_pixels(path).map_err(err)?;
    Ok(Image {
        w,
        h,
        frames,
        px,
        scale,
        unit,
        channels,
        channel,
        timing: ScanTiming::default(),
        missing_tiles: 0,
        spectra: Vec::new(),
        layout: Layout::Contiguous { offset, frame_stride: 1 },
        stack: None,
        file,
        path: path.to_path_buf(),
        lazy,
        facts: None,
        mem,
    })
}

// ---------------------------------------------------------------- metadata trees

/// Deepest level of a metadata tree that is read.
const MOST_DEPTH: usize = 16;

fn attr_json(v: &hdf5_pure::AttrValue) -> Value {
    if let Some(s) = v.as_str() {
        return Value::String(s.to_string());
    }
    if let Some(list) = v.as_strings() {
        return Value::Array(list.iter().map(|s| Value::String(s.clone())).collect());
    }
    if let Some(i) = v.as_i64() {
        return Value::from(i);
    }
    if let Some(list) = v.to_i64s() {
        return Value::Array(list.into_iter().map(Value::from).collect());
    }
    match v.to_f64s() {
        Some(list) if list.len() == 1 => serde_json::Number::from_f64(list[0]).map_or(Value::Null, Value::Number),
        Some(list) => Value::Array(list.into_iter().filter_map(serde_json::Number::from_f64).map(Value::Number).collect()),
        None => Value::Null,
    }
}

/// A group's attributes and subgroups as JSON, names sorted. Datasets inside it are given by
/// their size.
pub(crate) fn tree(f: &hdf5_pure::File, path: &str) -> Value {
    fn walk(f: &hdf5_pure::File, path: &str, depth: usize) -> Value {
        let mut m = Map::new();
        let Ok(g) = f.group(path) else { return Value::Object(m) };
        if let Ok(a) = g.attrs() {
            let mut keys: Vec<&String> = a.keys().collect();
            keys.sort();
            for k in keys {
                m.insert(k.clone(), attr_json(&a[k]));
            }
        }
        if let Ok(ds) = g.datasets() {
            for d in ds {
                let n = f.dataset(&format!("{path}/{d}")).and_then(|x| x.shape()).map(|s| s.iter().product::<u64>()).unwrap_or(0);
                m.insert(d, Value::String(format!("({n} values)")));
            }
        }
        if depth < MOST_DEPTH {
            let mut subs = g.groups().unwrap_or_default();
            subs.sort();
            for s in subs {
                let v = walk(f, &format!("{path}/{s}"), depth + 1);
                m.insert(s, v);
            }
        }
        Value::Object(m)
    }
    walk(f, path, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ax(navigate: bool) -> Axis {
        Axis { scale: 1.0, offset: 0.0, units: String::new(), navigate }
    }

    #[test]
    fn images_series_and_others_are_told_apart() {
        assert_eq!(kind_of(&[48, 64], &[ax(false), ax(false)]), Kind::Image { h: 48, w: 64, frames: 1 });
        assert_eq!(kind_of(&[5, 32, 40], &[ax(true), ax(false), ax(false)]), Kind::Image { h: 32, w: 40, frames: 5 });
        assert_eq!(kind_of(&[100], &[ax(false)]), Kind::Spectrum);
        assert_eq!(kind_of(&[8, 8, 100], &[ax(true), ax(true), ax(false)]), Kind::Spectrum);
        assert_eq!(kind_of(&[3, 4, 16, 16], &[ax(true), ax(true), ax(false), ax(false)]), Kind::Other(4));
        assert_eq!(unit("_None_"), "");
        assert_eq!(unit("<undefined>"), "");
        assert_eq!(unit("nm"), "nm");
    }
}
