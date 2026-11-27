//! Filtering the browser by what the thumbnails read from each file: pixel size, image size,
//! frames, channel, beam energy and detector. The values offered are those found in the folder so far. A file whose
//! thumbnail hasn't been made yet stays listed until it has.

use std::collections::BTreeMap;

use browse_core::layers::ImageInfo;
use browse_core::thumb::ThumbMeta;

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

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(scale: Option<f64>, unit: &str, w: usize, frames: usize, ch: &[&str]) -> ThumbMeta {
        ThumbMeta { w, h: w, frames, scale, unit: unit.into(), channels: ch.iter().map(|s| s.to_string()).collect(), ..Default::default() }
    }

    #[test]
    fn pixel_sizes_group_across_units_and_unread_files_stay() {
        let a = meta(Some(0.0125), "nm", 1024, 1, &["HAADF"]);
        let b = meta(Some(12.5), "pm", 1024, 1, &["HAADF", "DF4"]);
        let c = meta(Some(0.01251), "nm", 2048, 10, &["DF4"]);
        let d = meta(Some(0.05), "nm", 512, 1, &[]);
        let e = meta(None, "", 512, 1, &[]);
        let all = [&a, &b, &c, &d, &e];
        let v = values(Field::PixelSize, all.iter().copied());
        assert_eq!(v.len(), 3, "{v:?}");
        assert_eq!(v[0].1, 3);
        assert_eq!(v[2], (Want::PixelSize(None), 1));
        assert_eq!(want_text(&v[0].0), "12.5 pm");
        assert_eq!(want_text(&v[1].0), "50.0 pm");
        let want = &v[0].0;
        assert!(matches(want, Some(&a)) && matches(want, Some(&b)) && matches(want, Some(&c)));
        assert!(!matches(want, Some(&d)) && !matches(want, Some(&e)));
        assert!(matches(want, None), "a file not read yet stays listed");
        // Channels: a file matches if it has the channel.
        let v = values(Field::Channel, all.iter().copied());
        assert_eq!(v, vec![(Want::Channel("DF4".into()), 2), (Want::Channel("HAADF".into()), 2)]);
        assert!(matches(&v[0].0, Some(&b)) && !matches(&v[0].0, Some(&a)));
        assert_eq!(values(Field::Frames, all.iter().copied())[1], (Want::Frames(10), 1));
        assert!(matches(&Want::Size(512, 512), Some(&d)) && !matches(&Want::Size(512, 512), Some(&a)));
        // Beam energy: files whose metadata isn't read yet stay listed and aren't counted.
        let mut f = meta(Some(0.0125), "nm", 1024, 1, &[]);
        f.voltage_v = Some(299_800.0);
        f.detectors = vec!["HAADF".into()];
        f.facts = true;
        let v = values(Field::Voltage, [&f, &a].into_iter());
        assert_eq!(v, vec![(Want::Voltage(Some(300)), 1)]);
        assert_eq!(want_text(&v[0].0), "300 kV");
        assert!(matches(&v[0].0, Some(&f)) && matches(&v[0].0, Some(&a)));
        assert!(matches(&Want::Detector("HAADF".into()), Some(&f)) && !matches(&Want::Detector("BF".into()), Some(&f)));
        assert_eq!(nm_text(0.316), "0.316 nm");
        assert_eq!(nm_text(2.0), "2.00 nm");
    }
}
