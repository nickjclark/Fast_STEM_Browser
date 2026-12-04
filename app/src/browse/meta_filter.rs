//! Filtering the browser by what the thumbnails read from each file: pixel size, image size,
//! frames, channel, beam energy and detector. The values offered are those found in the folder so far. A file whose
//! thumbnail hasn't been made yet stays listed until it has.

use std::collections::BTreeMap;

use fsb_engine::filters::ImageInfo;
use fsb_engine::thumb::ThumbMeta;

/// Pixel sizes within this share of each other count as the same.
const SAME_PIXEL: f64 = 0.005;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Field {
    PixelSize,
    Size,
    Frames,
    Channel,
    Voltage,
    Detector,
}

impl Field {
    pub(crate) const ALL: [Field; 6] = [Field::PixelSize, Field::Size, Field::Frames, Field::Channel, Field::Voltage, Field::Detector];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Field::PixelSize => "Pixel size",
            Field::Size => "Size",
            Field::Frames => "Frames",
            Field::Channel => "Channel",
            Field::Voltage => "Voltage",
            Field::Detector => "Detector",
        }
    }
}

/// The value a file must have.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Want {
    /// Pixel size in nm; `None` for files with no calibration in a unit of length.
    PixelSize(Option<f64>),
    Size(usize, usize),
    Frames(usize),
    Channel(String),
    /// Beam energy in whole kV; `None` for files that don't record it.
    Voltage(Option<i64>),
    Detector(String),
}

fn kv(m: &ThumbMeta) -> Option<i64> {
    m.voltage_v.map(|v| (v / 1000.0).round() as i64)
}

/// Pixel size in nm.
pub(crate) fn pixel_nm(m: &ThumbMeta) -> Option<f64> {
    ImageInfo { scale: m.scale, unit: m.unit.clone(), ..Default::default() }.nm_per_px()
}

fn same_pixel(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => (a - b).abs() <= SAME_PIXEL * a.max(b),
        (None, None) => true,
        _ => false,
    }
}

/// Whether a file is listed. `None` (not read yet) always is.
pub(crate) fn matches(want: &Want, m: Option<&ThumbMeta>) -> bool {
    let Some(m) = m else { return true };
    match want {
        Want::PixelSize(nm) => same_pixel(*nm, pixel_nm(m)),
        Want::Size(w, h) => m.w == *w && m.h == *h,
        Want::Frames(n) => m.frames.max(1) == *n,
        Want::Channel(c) => m.channels.iter().any(|x| x == c),
        // Beam energy and detector come with the finished thumbnail: until then, listed.
        Want::Voltage(_) | Want::Detector(_) if !m.facts => true,
        Want::Voltage(v) => kv(m) == *v,
        Want::Detector(d) => m.detectors.iter().any(|x| x == d),
    }
}

/// A pixel size to three significant figures.
pub(crate) fn nm_text(nm: f64) -> String {
    let (v, unit) = if nm < 0.1 { (nm * 1000.0, "pm") } else if nm >= 1000.0 { (nm / 1000.0, "µm") } else { (nm, "nm") };
    let decimals = (2 - v.abs().log10().floor() as i32).clamp(0, 4) as usize;
    format!("{v:.decimals$} {unit}")
}

pub(crate) fn want_text(w: &Want) -> String {
    match w {
        Want::PixelSize(Some(nm)) => nm_text(*nm),
        Want::PixelSize(None) => "uncalibrated".into(),
        Want::Size(w, h) => format!("{w} × {h}"),
        Want::Frames(n) => format!("{n} frames"),
        Want::Channel(c) => c.clone(),
        Want::Voltage(Some(v)) => format!("{v} kV"),
        Want::Voltage(None) => "none".into(),
        Want::Detector(d) => d.clone(),
    }
}

/// The values of a field found among `metas`, with how many files have each, in order.
pub(crate) fn values<'a>(field: Field, metas: impl Iterator<Item = &'a ThumbMeta>) -> Vec<(Want, usize)> {
    match field {
        Field::PixelSize => {
            let mut nms: Vec<Option<f64>> = metas.map(pixel_nm).collect();
            nms.sort_by(|a, b| a.unwrap_or(f64::INFINITY).total_cmp(&b.unwrap_or(f64::INFINITY)));
            let mut out: Vec<(Want, usize)> = Vec::new();
            for nm in nms {
                match out.last_mut() {
                    Some((Want::PixelSize(first), n)) if same_pixel(*first, nm) => *n += 1,
                    _ => out.push((Want::PixelSize(nm), 1)),
                }
            }
            out
        }
        Field::Size => count(metas.map(|m| (m.w, m.h)), |(w, h)| Want::Size(w, h)),
        Field::Frames => count(metas.map(|m| m.frames.max(1)), Want::Frames),
        Field::Channel => count(metas.flat_map(|m| m.channels.iter().cloned()), Want::Channel),
        Field::Voltage => count(metas.filter(|m| m.facts).map(kv), Want::Voltage),
        Field::Detector => count(metas.filter(|m| m.facts).flat_map(|m| m.detectors.iter().cloned()), Want::Detector),
    }
}

fn count<K: Ord>(keys: impl Iterator<Item = K>, make: impl Fn(K) -> Want) -> Vec<(Want, usize)> {
    let mut m: BTreeMap<K, usize> = BTreeMap::new();
    for k in keys {
        *m.entry(k).or_default() += 1;
    }
    m.into_iter().map(|(k, n)| (make(k), n)).collect()
}

