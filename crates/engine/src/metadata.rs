//! The key facts about an image file, for browsing, filtering and sorting, read without touching
//! its pixel data: magnification, detector, dwell time, voltage, date and time, image size, pixel
//! size and frame count, for DM3, DM4, Velox EMD (old and new layouts), HyperSpy and TIFF.
//!
//! A field the file does not record is `None`. Nothing is guessed. In particular, DM files write
//! the date in the PC's local style, so "05/04/2025" could be two different days: the date is
//! taken from the exact clock value stored beside it, or from another record in the file, and is
//! left empty if only the ambiguous text is there.
//!
//! A Dropbox or OneDrive online-only file is refused before it is opened, so it is never
//! downloaded.

use std::path::Path;

use openreadout_em::dm::{Tag, TagGroup};

use crate::reader::{Calibration, dm_calibration, emd_calibration};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Emd,
    Dm3,
    Dm4,
    Hspy,
    Tiff,
}

/// One image in a file. A Velox file holds one per detector.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImageMeta {
    /// The name shown for the image: Velox's display label, or the image's name in a DM file.
    pub name: Option<String>,
    pub detector: Option<String>,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    /// Pixel size [x, y] in `unit`. Lengths in metres are given in nanometres.
    pub pixel_size: Option<[f64; 2]>,
    pub unit: Option<String>,
    pub dwell_s: Option<f64>,
}

/// Which clock a date and time are on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clock {
    Utc,
    /// The local time of the PC that took the image.
    Local,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Acquired {
    /// "YYYY-MM-DD". `None` if the file's date can't be read without guessing.
    pub date: Option<String>,
    /// "HH:MM:SS".
    pub time: Option<String>,
    pub clock: Clock,
    /// Seconds since 1970 (UTC), when the file gives an exact moment. The value to sort by.
    pub epoch_s: Option<i64>,
    /// The date as written in the file, when it could not be read for certain.
    pub unclear_date: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    pub format: Format,
    /// In the same order as the reader's channels.
    pub images: Vec<ImageMeta>,
    pub magnification: Option<f64>,
    pub voltage_v: Option<f64>,
    pub acquired: Option<Acquired>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetaError {
    /// The file is in the cloud only. It has not been opened.
    OnlineOnly,
    NotAnImageFile,
    Unreadable(String),
}

impl std::fmt::Display for MetaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetaError::OnlineOnly => write!(f, "the file is online-only"),
            MetaError::NotAnImageFile => write!(f, "not an image file"),
            MetaError::Unreadable(e) => write!(f, "could not read the file: {e}"),
        }
    }
}

#[cfg(windows)]
fn online_only(m: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    // RECALL_ON_DATA_ACCESS | RECALL_ON_OPEN | OFFLINE
    m.file_attributes() & (0x0040_0000 | 0x0004_0000 | 0x0000_1000) != 0
}
#[cfg(target_os = "macos")]
fn online_only(m: &std::fs::Metadata) -> bool {
    use std::os::macos::fs::MetadataExt;
    // SF_DATALESS: a cloud placeholder; reading it downloads it.
    m.st_flags() & 0x4000_0000 != 0
}
#[cfg(not(any(windows, target_os = "macos")))]
fn online_only(_: &std::fs::Metadata) -> bool {
    false
}

/// Read the key facts about a file. Safe to call on any file: an online-only one is refused
/// unopened, and a damaged one gives an error.
pub fn read(path: &Path) -> Result<Meta, MetaError> {
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
    let format = match ext.as_deref() {
        Some("emd") => Format::Emd,
        Some("dm3") => Format::Dm3,
        Some("dm4") => Format::Dm4,
        // HyperSpy files named .hdf5 or .h5 too: Info was empty for them.
        Some("hspy" | "hdf5" | "h5") => Format::Hspy,
        Some("tif" | "tiff") => Format::Tiff,
        _ => return Err(MetaError::NotAnImageFile),
    };
    let info = std::fs::metadata(path).map_err(|e| MetaError::Unreadable(e.to_string()))?;
    if online_only(&info) {
        return Err(MetaError::OnlineOnly);
    }
    // The file parsers meet damaged files here first: a crash in one is that file's error.
    let run = std::panic::AssertUnwindSafe(|| match format {
        Format::Emd => read_emd(path),
        Format::Hspy => read_hspy(path),
        Format::Tiff => read_tiff(path),
        _ => read_dm(path, format),
    });
    let r = std::panic::catch_unwind(run).unwrap_or_else(|_| Err("the file is damaged".into()));
    // An .hdf5 or .h5 that isn't HyperSpy's (a 4D scan's raw data) has no facts of this kind.
    if r.is_err() && ext.as_deref() != Some("hspy") && format == Format::Hspy {
        return Err(MetaError::NotAnImageFile);
    }
    r.map_err(MetaError::Unreadable)
}

fn text(s: Option<&str>) -> Option<String> {
    s.map(|t| t.trim_matches(|c: char| c.is_whitespace() || c == '\0' || c == '\u{2028}')).filter(|t| !t.is_empty()).map(str::to_string)
}

/// The pixel size of a calibration, with `None` when it has no unit or an unusable scale.
fn pixel_size(cal: Calibration) -> (Option<[f64; 2]>, Option<String>) {
    let c = cal.in_nm();
    let good = |s: f64| s.is_finite() && s > 0.0;
    if c.x.unit.is_empty() || !good(c.x.scale) || !good(c.y.scale) {
        return (None, None);
    }
    (Some([c.x.scale, c.y.scale]), Some(c.x.unit))
}

// ---------------------------------------------------------------- dates

/// Days since 1970-01-01 of a calendar date.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Calendar date of a day count since 1970-01-01.
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn date_text(y: i64, m: i64, d: i64) -> String {
    format!("{y:04}-{m:02}-{d:02}")
}

fn valid_date(y: i64, m: i64, d: i64) -> bool {
    (1980..=2200).contains(&y) && (1..=12).contains(&m) && d >= 1 && civil_from_days(days_from_civil(y, m, d)) == (y, m, d)
}

/// (date, time) of a moment, `offset_s` ahead of UTC.
fn clock_text(epoch_s: i64, offset_s: i64) -> (String, String) {
    let t = epoch_s + offset_s;
    let (y, m, d) = civil_from_days(t.div_euclid(86400));
    let s = t.rem_euclid(86400);
    (date_text(y, m, d), format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60))
}

/// A date in a DM file's text. `Ok` when certain. `Err` with the possible dates (day first,
/// month first) when the text could be either, which is empty if it isn't a date at all.
fn parse_date(s: &str) -> Result<(i64, i64, i64), Vec<(i64, i64, i64)>> {
    let parts: Vec<i64> = s.split(['/', '-', '.']).map(|p| p.trim().parse::<i64>().unwrap_or(-1)).collect();
    let &[a, b, c] = parts.as_slice() else { return Err(vec![]) };
    if a >= 1000 {
        return if valid_date(a, b, c) { Ok((a, b, c)) } else { Err(vec![]) };
    }
    if c < 1000 {
        return Err(vec![]); // A two-digit year adds a third reading.
    }
    // A dotted date is day first wherever it is used.
    if s.contains('.') {
        return if valid_date(c, b, a) { Ok((c, b, a)) } else { Err(vec![]) };
    }
    match (valid_date(c, b, a), valid_date(c, a, b)) {
        (true, true) if a != b => Err(vec![(c, b, a), (c, a, b)]),
        (true, _) => Ok((c, b, a)),
        (_, true) => Ok((c, a, b)),
        _ => Err(vec![]),
    }
}

/// A clock time such as "17:19:19" or "5:19:19 PM", as seconds into the day.
fn parse_time(s: &str) -> Option<i64> {
    let t = s.trim().to_ascii_uppercase();
    let (clock, pm) = match (t.strip_suffix("PM"), t.strip_suffix("AM")) {
        (Some(c), _) => (c.trim(), Some(true)),
        (_, Some(c)) => (c.trim(), Some(false)),
        _ => (t.as_str(), None),
    };
    let p: Vec<i64> = clock.split(':').map(|v| v.trim().parse::<i64>().unwrap_or(-1)).collect();
    let (hh, mm, ss) = match p.as_slice() {
        &[h, m] => (h, m, 0),
        &[h, m, s] => (h, m, s),
        _ => return None,
    };
    if !(0..60).contains(&mm) || !(0..60).contains(&ss) {
        return None;
    }
    let hh = match pm {
        Some(after_noon) if (1..=12).contains(&hh) => hh % 12 + if after_noon { 12 } else { 0 },
        Some(_) => return None,
        None if (0..24).contains(&hh) => hh,
        None => return None,
    };
    Some(hh * 3600 + mm * 60 + ss)
}

/// The date in a stamp such as "Sat Apr  5 17:19:04 2025".
fn parse_stamp(s: &str) -> Option<(i64, i64, i64)> {
    let p: Vec<&str> = s.split_whitespace().collect();
    let &[_, month, day, _, year] = p.as_slice() else { return None };
    let m = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"].iter().position(|n| n.eq_ignore_ascii_case(month))? as i64 + 1;
    let (d, y) = (day.parse().ok()?, year.parse().ok()?);
    valid_date(y, m, d).then_some((y, m, d))
}

/// Seconds since 1970 of a Windows file time (100 ns units since 1601), if it is plausible.
fn from_file_time(v: f64) -> Option<i64> {
    if !v.is_finite() || v <= 0.0 {
        return None;
    }
    let s = (v / 1e7 - 11_644_473_600.0).floor() as i64;
    (days_from_civil(1990, 1, 1) * 86400..days_from_civil(2200, 1, 1) * 86400).contains(&s).then_some(s)
}

/// The acquisition date and time of a DM image, from what its tags hold.
fn dm_acquired(os_time: Option<f64>, date: Option<&str>, time: Option<&str>, stamp: Option<&str>) -> Option<Acquired> {
    let date = text(date);
    let time = text(time);
    let clock_s = time.as_deref().and_then(parse_time);
    if let Some(epoch) = os_time.and_then(from_file_time) {
        // The exact moment is in UTC. The clock time beside it gives the PC's offset from UTC,
        // to the nearest quarter of an hour.
        return Some(match clock_s {
            Some(c) => {
                let diff = (c - epoch.rem_euclid(86400) + 43200).rem_euclid(86400) - 43200;
                let offset = (diff as f64 / 900.0).round() as i64 * 900;
                let (d, t) = clock_text(epoch, offset);
                Acquired { date: Some(d), time: Some(t), clock: Clock::Local, epoch_s: Some(epoch), unclear_date: None }
            }
            None => {
                let (d, t) = clock_text(epoch, 0);
                Acquired { date: Some(d), time: Some(t), clock: Clock::Utc, epoch_s: Some(epoch), unclear_date: None }
            }
        });
    }
    let time_text = clock_s.map(|s| format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60));
    let (day, unclear) = match date.as_deref().map(parse_date) {
        None => (None, None),
        Some(Ok(d)) => (Some(d), None),
        Some(Err(options)) => {
            // Another record of the date settles it, if it agrees with one of the two readings.
            let settled = stamp.and_then(|s| parse_stamp(text(Some(s))?.as_str())).filter(|d| options.contains(d));
            (settled, if settled.is_some() { None } else { date.clone() })
        }
    };
    if day.is_none() && time_text.is_none() && unclear.is_none() {
        return None;
    }
    Some(Acquired { date: day.map(|(y, m, d)| date_text(y, m, d)), time: time_text, clock: Clock::Local, epoch_s: None, unclear_date: unclear })
}

// ---------------------------------------------------------------- DM3 / DM4

/// Where an image's microscope tags are. A normal image has them in `ImageTags`. A stack or movie
/// built by a script keeps them per frame under `plane info`, and those of the moment it was
/// created under `source`.
fn dm_tag_groups(image: &TagGroup) -> Vec<&TagGroup> {
    let Some(tags) = image.group("ImageTags") else { return vec![] };
    let mut out = vec![tags];
    if let Some(Tag::Group(planes)) = tags.get("plane info") {
        out.extend(planes.children().first().and_then(|p| p.group("source tags")));
    }
    out.extend(tags.group("source").and_then(|s| s.group("Tags at creation")));
    out
}

fn read_dm(path: &Path, format: Format) -> Result<Meta, String> {
    use openreadout_em::dm::DmDataset;
    let ds = DmDataset::open(path).map_err(|e| e.to_string())?;
    let list = ds.tags().group("ImageList").map(|l| l.children());
    let tags_of = |index: usize| list.as_ref().and_then(|l| l.get(index).copied());
    let main: Vec<_> = ds.images().iter().filter(|i| !i.thumbnail && i.dimensions.len() >= 2).collect();
    let mut images = Vec::with_capacity(main.len());
    for im in &main {
        let t = tags_of(im.list_index);
        let groups = t.map(dm_tag_groups).unwrap_or_default();
        let s = |p: &str| groups.iter().find_map(|g| text(g.value(p).and_then(|v| v.as_str())));
        let n = |p: &str| groups.iter().find_map(|g| g.value(p).and_then(|v| v.as_f64()));
        let (pixel, unit) = pixel_size(dm_calibration(&im.calibrations, t));
        // DigiScan records its times in microseconds.
        let dwell_s = ["Sample Time", "Pixel Time", "Dwell Time"].iter().find_map(|k| n(&format!("DigiScan.{k}"))).filter(|v| *v > 0.0).map(|v| v * 1e-6);
        let device = s("DataBar.Device Name").or_else(|| s("Acquisition.Device.Name"));
        // DigiScan is the scan unit, not a detector: without a signal name the detector is unknown.
        let detector = s("DataBar.Signal Name").or(device.filter(|d| !d.eq_ignore_ascii_case("DigiScan")));
        images.push(ImageMeta {
            name: text(im.name.as_deref()),
            detector,
            width: im.dimensions[0] as usize,
            height: im.dimensions[1] as usize,
            frames: im.dimensions[2..].iter().product::<u64>().max(1) as usize,
            pixel_size: pixel,
            unit,
            dwell_s,
        });
    }
    // Microscope state from the first image that records each field. A file holding only a
    // spectrum still has one.
    let sources: Vec<&TagGroup> = if main.is_empty() {
        ds.images().iter().filter(|i| !i.thumbnail).filter_map(|i| tags_of(i.list_index)).flat_map(dm_tag_groups).collect()
    } else {
        main.iter().filter_map(|i| tags_of(i.list_index)).flat_map(dm_tag_groups).collect()
    };
    let first_num = |p: &str| sources.iter().find_map(|g| g.value(p).and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v > 0.0));
    // Date, time and exact clock must come from the same record.
    let when = sources.iter().find(|g| g.value("DataBar.Acquisition Date").is_some() || g.value("DataBar.Acquisition Time (OS)").is_some());
    let field = |p: &str| when.and_then(|g| g.value(p));
    let stamp = when.and_then(|g| g.value("DigiScan.TimeStamp")).and_then(|v| v.as_str());
    Ok(Meta {
        format,
        images,
        magnification: first_num("Microscope Info.Indicated Magnification").or_else(|| first_num("Microscope Info.Actual Magnification")),
        voltage_v: first_num("Microscope Info.Voltage"),
        acquired: dm_acquired(
            field("DataBar.Acquisition Time (OS)").and_then(|v| v.as_f64()),
            field("DataBar.Acquisition Date").and_then(|v| v.as_str()),
            field("DataBar.Acquisition Time").and_then(|v| v.as_str()),
            stamp,
        ),
    })
}

// ---------------------------------------------------------------- EMD (Velox)

fn json_text(f: &hdf5_pure::File, path: &str) -> Option<serde_json::Value> {
    let d = f.dataset(path).ok()?;
    // Read only at a size a real file has: a damaged one can declare any.
    if !crate::reader::text_fits(&d, &d.shape().ok()?) {
        return None;
    }
    let s = d.read_string().ok()?;
    serde_json::from_str(s.first()?.trim_matches(char::from(0))).ok()
}

/// The image a display entry shows, and its label. Older files give both in the entry. Newer ones
/// give a title and point to a reference that holds the image's path.
fn display_entry(v: &serde_json::Value, follow: impl Fn(&str) -> Option<serde_json::Value>) -> Option<(String, String)> {
    let (path, label) = match (v["dataPath"].as_str(), v["display"]["label"].as_str()) {
        (Some(p), Some(l)) => (p.to_string(), l),
        _ => (follow(v["data"].as_str()?)?["dataPath"].as_str()?.to_string(), v["title"].as_str()?),
    };
    let id = path.rsplit('/').next().filter(|s| !s.is_empty())?;
    Some((id.to_string(), label.to_string()))
}

fn display_labels(f: &hdf5_pure::File) -> std::collections::HashMap<String, String> {
    let mut labels = std::collections::HashMap::new();
    for base in ["Presentation/Displays/ImageDisplay", "Displays/ImageDisplay"] {
        let Ok(g) = f.group(base) else { continue };
        for k in g.datasets().unwrap_or_default() {
            let Some(v) = json_text(f, &format!("{base}/{k}")) else { continue };
            if let Some((id, label)) = display_entry(&v, |p| json_text(f, p.trim_start_matches('/'))) {
                labels.insert(id, label);
            }
        }
    }
    labels
}

/// The metadata of an image's first frame: one JSON text per frame, stored as a column of bytes.
fn emd_frame_json(f: &hdf5_pure::File, uuid: &str) -> Option<serde_json::Value> {
    let md = f.dataset(&format!("Data/Image/{uuid}/Metadata")).ok()?;
    let shape = md.shape().ok()?;
    if shape.len() != 2 || shape[1] == 0 || !crate::reader::text_fits(&md, &shape[..1]) {
        return None;
    }
    let raw = md.read_raw_region(&[0, 0], &[shape[0], 1]).ok()?;
    let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    serde_json::from_slice(&raw[..end]).ok()
}

/// Velox stores numbers as strings.
fn num(v: &serde_json::Value) -> Option<f64> {
    v.as_str().and_then(|s| s.trim().parse().ok()).or(v.as_f64()).filter(|x: &f64| x.is_finite())
}

fn read_emd(path: &Path) -> Result<Meta, String> {
    // open_streaming reads only the parts asked for.
    let f = hdf5_pure::File::open_streaming(path).map_err(|e| e.to_string())?;
    let mut meta = Meta { format: Format::Emd, images: vec![], magnification: None, voltage_v: None, acquired: None };
    // A file holding only spectra has no images, which is not an error.
    let Ok(group) = f.group("Data/Image") else { return Ok(meta) };
    let uuids = group.groups().map_err(|e| e.to_string())?;
    let labels = if uuids.len() > 1 { display_labels(&f) } else { Default::default() };
    for id in &uuids {
        let ds = f.dataset(&format!("Data/Image/{id}/Data")).map_err(|e| e.to_string())?;
        let shape = ds.shape().map_err(|e| e.to_string())?;
        let (height, width, frames) = match *shape.as_slice() {
            [h, w, n] => (h as usize, w as usize, n as usize),
            [h, w] => (h as usize, w as usize, 1),
            _ => continue,
        };
        let mut im = ImageMeta { name: labels.get(id.as_str()).cloned(), width, height, frames, ..Default::default() };
        if let Some(v) = emd_frame_json(&f, id) {
            (im.pixel_size, im.unit) = pixel_size(emd_calibration(&v));
            im.detector = text(v["BinaryResult"]["Detector"].as_str());
            im.dwell_s = num(&v["Scan"]["DwellTime"]).filter(|d| *d > 0.0);
            // The microscope state from the first image that records each field. An image
            // made by processing holds empty values, and a date of 0 means none.
            if meta.magnification.is_none() {
                meta.magnification = num(&v["CustomProperties"]["StemMagnification"]["value"]).or(num(&v["Optics"]["NominalMagnification"])).filter(|m| *m > 0.0);
            }
            if meta.voltage_v.is_none() {
                meta.voltage_v = num(&v["Optics"]["AccelerationVoltage"]).filter(|x| *x > 0.0);
            }
            if meta.acquired.is_none() {
                let a = &v["Acquisition"];
                let when = num(&a["AcquisitionStartDatetime"]["DateTime"]).filter(|t| *t > 0.0).or(num(&a["AcquisitionDatetime"]["DateTime"]).filter(|t| *t > 0.0));
                meta.acquired = when.map(|t| {
                    let epoch = t.floor() as i64;
                    let (d, c) = clock_text(epoch, 0);
                    Acquired { date: Some(d), time: Some(c), clock: Clock::Utc, epoch_s: Some(epoch), unclear_date: None }
                });
            }
        }
        meta.images.push(im);
    }
    Ok(meta)
}

// ---------------------------------------------------------------- HyperSpy

/// A value in a HyperSpy metadata tree by its path, such as "Acquisition_instrument.TEM.beam_energy".
fn at<'a>(v: &'a serde_json::Value, path: &str) -> &'a serde_json::Value {
    path.split('.').fold(v, |x, k| &x[k])
}

fn read_hspy(path: &Path) -> Result<Meta, String> {
    use crate::reader::hspy::{Kind, names, signals, tree};
    let f = hdf5_pure::File::open_streaming(path).map_err(|e| e.to_string())?;
    let mut meta = Meta { format: Format::Hspy, images: vec![], magnification: None, voltage_v: None, acquired: None };
    let all = signals(&f)?;
    let images: Vec<_> = all.iter().filter(|s| matches!(s.kind, Kind::Image { .. })).collect();
    let shown = names(&images);
    for (s, name) in images.iter().zip(shown) {
        let Kind::Image { h, w, frames } = s.kind else { continue };
        let md = tree(&f, &format!("Experiments/{}/metadata", s.group));
        let mut im = ImageMeta { name: Some(name), width: w, height: h, frames, ..Default::default() };
        (im.pixel_size, im.unit) = pixel_size(s.cal.clone());
        im.dwell_s = num(at(&md, "Acquisition_instrument.TEM.dwell_time")).filter(|d| *d > 0.0);
        if meta.magnification.is_none() {
            meta.magnification = num(at(&md, "Acquisition_instrument.TEM.magnification")).filter(|m| *m > 0.0);
        }
        if meta.voltage_v.is_none() {
            meta.voltage_v = num(at(&md, "Acquisition_instrument.TEM.beam_energy")).filter(|e| *e > 0.0).map(|kev| kev * 1000.0);
        }
        if meta.acquired.is_none() {
            // HyperSpy writes the date as YYYY-MM-DD and the time as the microscope PC's clock.
            let date = at(&md, "General.date").as_str().and_then(|d| parse_date(d).ok()).map(|(y, m, d)| date_text(y, m, d));
            let time = at(&md, "General.time").as_str().and_then(parse_time).map(|s| format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60));
            if date.is_some() || time.is_some() {
                meta.acquired = Some(Acquired { date, time, clock: Clock::Local, epoch_s: None, unclear_date: None });
            }
        }
        meta.images.push(im);
    }
    Ok(meta)
}

fn hspy_tags(path: &Path) -> Result<Vec<Vec<Recorded>>, String> {
    use crate::reader::hspy::{Kind, signals, tree};
    let f = hdf5_pure::File::open_streaming(path).map_err(|e| e.to_string())?;
    let mut all = Vec::new();
    for s in signals(&f)?.iter().filter(|s| matches!(s.kind, Kind::Image { .. })) {
        let mut out = Vec::new();
        for part in ["metadata", "original_metadata"] {
            flatten(&tree(&f, &format!("Experiments/{}/{part}", s.group)), part.to_string(), &mut out);
        }
        all.push(out);
    }
    Ok(all)
}

// ---------------------------------------------------------------- TIFF

/// A moment such as "2026-11-14T16:39:29.000Z", as seconds since 1970. It must say its offset
/// from UTC. Velox writes 1970-01-01 for "none", so that is left out.
fn parse_iso(s: &str) -> Option<i64> {
    let (date, rest) = s.trim().split_once('T')?;
    let (y, m, d) = parse_date(date).ok()?;
    let (clock, offset) = match rest.strip_suffix('Z') {
        Some(c) => (c, 0),
        None => {
            let i = rest.rfind(['+', '-'])?;
            let (c, zone) = rest.split_at(i);
            let (hh, mm) = zone[1..].split_once(':').unwrap_or((zone.get(1..3)?, zone.get(3..).unwrap_or("0")));
            let off = hh.parse::<i64>().ok()? * 3600 + mm.parse::<i64>().ok()? * 60;
            (c, if zone.starts_with('-') { -off } else { off })
        }
    };
    let secs = parse_time(clock.split('.').next()?)?;
    let epoch = days_from_civil(y, m, d) * 86400 + secs - offset;
    (epoch > 0).then_some(epoch)
}

/// The TIFF DateTime tag, "YYYY:MM:DD HH:MM:SS" on the clock of the PC that wrote the file.
fn tiff_date(s: &str) -> Option<Acquired> {
    let (date, time) = s.trim().split_once(' ')?;
    let (y, m, d) = parse_date(&date.replace(':', "-")).ok()?;
    let t = parse_time(time)?;
    Some(Acquired { date: Some(date_text(y, m, d)), time: Some(format!("{:02}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60)), clock: Clock::Local, epoch_s: None, unclear_date: None })
}

fn read_tiff(path: &Path) -> Result<Meta, String> {
    let t = crate::reader::tif::scan(path)?;
    let v = t.velox.clone().unwrap_or_default();
    let (pixel_size, unit) = pixel_size(t.cal.clone());
    let colour = t.channels().len() > 1;
    let images = t
        .channels()
        .into_iter()
        .map(|name| ImageMeta {
            name: colour.then_some(name),
            detector: t.detector(),
            width: t.w,
            height: t.h,
            frames: t.frames(),
            pixel_size,
            unit: unit.clone(),
            dwell_s: num(&v["ScanSettings"]["DwellTime"]).filter(|d| *d > 0.0),
        })
        .collect();
    let a = &v["Acquisition"];
    let acquired = [&a["AcquisitionStartDatetime"], &a["AcquisitionDatetime"]]
        .iter()
        .find_map(|w| w.as_str().and_then(parse_iso))
        .map(|epoch| {
            let (d, c) = clock_text(epoch, 0);
            Acquired { date: Some(d), time: Some(c), clock: Clock::Utc, epoch_s: Some(epoch), unclear_date: None }
        })
        .or_else(|| t.other["TIFF"]["DateTime"].as_str().and_then(tiff_date));
    Ok(Meta {
        format: Format::Tiff,
        images,
        magnification: num(&v["CustomPropertyGroup"]["CustomProperties"]["StemMagnification"]["value"]).or(num(&v["Optics"]["NominalMagnification"])).filter(|m| *m > 0.0),
        voltage_v: num(&v["Optics"]["AccelerationVoltage"]).filter(|x| *x > 0.0),
        acquired,
    })
}

/// The Velox metadata as in an EMD, then "TIFF", "ImageJ" and "FEI". The same list for each
/// channel of a colour image.
fn tiff_tags(path: &Path) -> Result<Vec<Vec<Recorded>>, String> {
    let t = crate::reader::tif::scan(path)?;
    let mut out = Vec::new();
    if let Some(v) = &t.velox {
        flatten(v, String::new(), &mut out);
    }
    flatten(&serde_json::Value::Object(t.other.clone()), String::new(), &mut out);
    Ok(vec![out; t.channels().len()])
}

// ---------------------------------------------------------------- Everything in the file

/// One recorded value: its place in the file's tree, with dots between the levels, and the value
/// as text.
pub type Recorded = (String, String);

/// Most values listed for one image. A file with more has the rest left off.
pub const MAX_TAGS: usize = 20_000;
/// Arrays up to this long are shown in full; longer ones by their length.
const SHORT_ARRAY: usize = 8;

/// Everything each image in a file records, as name and value, in the file's own order. One list
/// per image, in the same order as `Meta::images`. Empty values are left out. Large blocks of
/// numbers (the pixels, look-up tables) are given by their length.
pub fn all_tags(path: &Path) -> Result<Vec<Vec<Recorded>>, MetaError> {
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
    let format = match ext.as_deref() {
        Some("emd") => Format::Emd,
        Some("dm3" | "dm4") => Format::Dm4,
        Some("hspy" | "hdf5" | "h5") => Format::Hspy,
        Some("tif" | "tiff") => Format::Tiff,
        _ => return Err(MetaError::NotAnImageFile),
    };
    let info = std::fs::metadata(path).map_err(|e| MetaError::Unreadable(e.to_string()))?;
    if online_only(&info) {
        return Err(MetaError::OnlineOnly);
    }
    let run = std::panic::AssertUnwindSafe(|| match format {
        Format::Emd => emd_tags(path),
        Format::Hspy => hspy_tags(path),
        Format::Tiff => tiff_tags(path),
        _ => dm_tags(path),
    });
    let r = std::panic::catch_unwind(run).unwrap_or_else(|_| Err("the file is damaged".into()));
    if r.is_err() && ext.as_deref() != Some("hspy") && format == Format::Hspy {
        return Err(MetaError::NotAnImageFile);
    }
    r.map_err(MetaError::Unreadable)
}

fn dm_tags(path: &Path) -> Result<Vec<Vec<Recorded>>, String> {
    use openreadout_em::dm::DmDataset;
    let ds = DmDataset::open(path).map_err(|e| e.to_string())?;
    let list = ds.tags().group("ImageList").map(|l| l.children()).unwrap_or_default();
    Ok(ds
        .images()
        .iter()
        .filter(|i| !i.thumbnail && i.dimensions.len() >= 2)
        .map(|im| {
            let mut out = Vec::new();
            if let Some(t) = list.get(im.list_index) {
                flatten(&t.to_json(), String::new(), &mut out);
            }
            out
        })
        .collect())
}

fn emd_tags(path: &Path) -> Result<Vec<Vec<Recorded>>, String> {
    let f = hdf5_pure::File::open_streaming(path).map_err(|e| e.to_string())?;
    let Ok(group) = f.group("Data/Image") else { return Ok(vec![]) };
    let mut all = Vec::new();
    for id in group.groups().map_err(|e| e.to_string())? {
        // Only what `read_emd` lists as an image, so the lists line up.
        let Ok(shape) = f.dataset(&format!("Data/Image/{id}/Data")).and_then(|d| d.shape()) else { continue };
        if !matches!(shape.len(), 2 | 3) {
            continue;
        }
        let mut out = Vec::new();
        if let Some(v) = emd_frame_json(&f, &id) {
            flatten(&v, String::new(), &mut out);
        }
        all.push(out);
    }
    Ok(all)
}

/// A DM array too long to read in, as `TagGroup::to_json` gives it.
fn dm_array_length(m: &serde_json::Map<String, serde_json::Value>) -> Option<u64> {
    (m.len() == 4 && m.contains_key("array_of") && m.contains_key("offset")).then(|| m["count"].as_u64()).flatten()
}

fn flatten(v: &serde_json::Value, at: String, out: &mut Vec<Recorded>) {
    use serde_json::Value;
    if out.len() >= MAX_TAGS {
        return;
    }
    let join = |k: &str| if at.is_empty() { k.to_string() } else { format!("{at}.{k}") };
    match v {
        Value::Null => {}
        Value::Bool(b) => out.push((at, if *b { "yes" } else { "no" }.into())),
        Value::Number(n) => out.push((at, n.to_string())),
        Value::String(s) => {
            let s = s.trim_matches(|c: char| c.is_whitespace() || c == '\0' || c == '\u{2028}');
            if !s.is_empty() {
                out.push((at, s.to_string()));
            }
        }
        Value::Object(m) => {
            if let Some(n) = dm_array_length(m) {
                out.push((at, format!("({n} values)")));
                return;
            }
            for (k, x) in m {
                flatten(x, join(k), out);
            }
        }
        Value::Array(a) => {
            let scalars = a.iter().all(|x| !x.is_object() && !x.is_array());
            if a.is_empty() {
            } else if scalars && a.len() <= SHORT_ARRAY {
                let parts: Vec<String> = a.iter().map(|x| x.as_str().map_or_else(|| x.to_string(), str::to_string)).collect();
                out.push((at, parts.join(", ")));
            } else if scalars {
                out.push((at, format!("({} values)", a.len())));
            } else {
                for (i, x) in a.iter().enumerate() {
                    flatten(x, join(&i.to_string()), out);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_round_trip() {
        for z in (-3000..40000).step_by(13) {
            let (y, m, d) = civil_from_days(z);
            assert_eq!(days_from_civil(y, m, d), z);
        }
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(days_from_civil(2024, 3, 1) - days_from_civil(2024, 2, 28), 2);
        assert_eq!(clock_text(1782138674, 0), ("2026-06-22".to_string(), "14:31:14".to_string()));
        assert_eq!(clock_text(86399, 3600), ("1970-01-02".to_string(), "00:59:59".to_string()));
    }

    #[test]
    fn only_a_certain_date_is_read() {
        assert_eq!(parse_date("2025-04-05"), Ok((2025, 4, 5)));
        assert_eq!(parse_date("25/04/2025"), Ok((2025, 4, 25)));
        assert_eq!(parse_date("04/25/2025"), Ok((2025, 4, 25)));
        assert_eq!(parse_date("05.04.2025"), Ok((2025, 4, 5)));
        assert_eq!(parse_date("05/05/2025"), Ok((2025, 5, 5)));
        assert_eq!(parse_date("05/04/2025"), Err(vec![(2025, 4, 5), (2025, 5, 4)]));
        assert_eq!(parse_date("05/04/25"), Err(vec![]));
        assert_eq!(parse_date("31/02/2025"), Err(vec![]));
        assert_eq!(parse_date("rubbish"), Err(vec![]));
    }

    #[test]
    fn clock_times() {
        assert_eq!(parse_time("17:19:19"), Some(17 * 3600 + 19 * 60 + 19));
        assert_eq!(parse_time("5:19:19 PM"), Some(17 * 3600 + 19 * 60 + 19));
        assert_eq!(parse_time("12:00:01 am"), Some(1));
        assert_eq!(parse_time("12:30 PM"), Some(12 * 3600 + 30 * 60));
        assert_eq!(parse_time("25:00:00"), None);
        assert_eq!(parse_time("13:00:00 PM"), None);
        assert_eq!(parse_time(""), None);
    }

    #[test]
    fn dm_date_uses_the_exact_clock() {
        // The tags of HAADF_0306.dm4: taken on 5 April 2025 at 17:19:19 British Summer Time.
        let a = dm_acquired(Some(1.3388343559619586e17), Some("05/04/2025"), Some("17:19:19"), Some("Sat Apr  5 17:19:04 2025\u{2028}")).unwrap();
        assert_eq!((a.date.as_deref(), a.time.as_deref(), a.clock), (Some("2025-04-05"), Some("17:19:19"), Clock::Local));
        assert_eq!(a.epoch_s, Some(1743869959));
        // Without the exact clock, the other record settles the ambiguous text.
        let a = dm_acquired(None, Some("05/04/2025"), Some("17:19:19"), Some("Sat Apr  5 17:19:04 2025\u{2028}")).unwrap();
        assert_eq!((a.date.as_deref(), a.unclear_date), (Some("2025-04-05"), None));
        assert_eq!(a.epoch_s, None);
        // With nothing to settle it, the date is left empty and the text is kept.
        let a = dm_acquired(None, Some("05/04/2025"), Some("17:19:19"), None).unwrap();
        assert_eq!((a.date, a.unclear_date.as_deref(), a.time.as_deref()), (None, Some("05/04/2025"), Some("17:19:19")));
        // A record that agrees with neither reading settles nothing.
        let a = dm_acquired(None, Some("05/04/2025"), None, Some("Sat Apr  6 01:00:00 2025")).unwrap();
        assert_eq!(a.date, None);
        assert_eq!(dm_acquired(None, None, None, None), None);
        // An impossible clock value is ignored.
        let a = dm_acquired(Some(5.0), Some("25/04/2025"), None, None).unwrap();
        assert_eq!((a.date.as_deref(), a.epoch_s), (Some("2025-04-25"), None));
    }

    #[test]
    fn velox_display_names_from_either_layout() {
        let old = serde_json::json!({"dataPath": "/Data/Image/abc", "display": {"label": "iDPC"}});
        assert_eq!(display_entry(&old, |_| None), Some(("abc".into(), "iDPC".into())));
        let new = serde_json::json!({"title": "Ref DF-S", "data": "/SharedProperties/ImageSeriesDataReference/r1"});
        let follow = |p: &str| (p == "/SharedProperties/ImageSeriesDataReference/r1").then(|| serde_json::json!({"dataPath": "/Data/Image/def"}));
        assert_eq!(display_entry(&new, follow), Some(("def".into(), "Ref DF-S".into())));
    }

    #[test]
    fn numbers_stored_as_text() {
        assert_eq!(num(&serde_json::json!("300000")), Some(300000.0));
        assert_eq!(num(&serde_json::json!(2.5)), Some(2.5));
        assert_eq!(num(&serde_json::json!("")), None);
        assert_eq!(num(&serde_json::json!("nan")), None);
        assert_eq!(num(&serde_json::Value::Null), None);
    }

    #[test]
    fn everything_in_a_file_is_listed_by_its_place_in_the_tree() {
        let v = serde_json::json!({
            "Optics": {"AccelerationVoltage": "80000", "Empty": "", "Nothing": null},
            "Scan": {"DwellTime": 2.5, "Size": [512, 512]},
            "Lut": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "Detectors": [{"Name": "HAADF"}, {"Name": "BF"}],
            "ImageData": {"Data": {"array_of": "f32", "count": 4194304, "offset": 1000, "bytes": 16777216}},
            "On": true,
        });
        let mut out = Vec::new();
        flatten(&v, String::new(), &mut out);
        let find = |k: &str| out.iter().find(|t| t.0 == k).map(|t| t.1.as_str());
        assert_eq!(find("Optics.AccelerationVoltage"), Some("80000"));
        assert_eq!(find("Scan.DwellTime"), Some("2.5"));
        assert_eq!(find("Scan.Size"), Some("512, 512"));
        assert_eq!(find("Lut"), Some("(9 values)"));
        assert_eq!(find("Detectors.1.Name"), Some("BF"));
        assert_eq!(find("ImageData.Data"), Some("(4194304 values)"));
        assert_eq!(find("On"), Some("yes"));
        // Empty values are left out.
        assert_eq!(find("Optics.Empty"), None);
        assert_eq!(find("Optics.Nothing"), None);
    }

    #[test]
    fn files_that_cannot_be_read_are_errors() {
        assert_eq!(read(Path::new("a.txt")), Err(MetaError::NotAnImageFile));
        assert!(matches!(read(Path::new("no such file.dm4")), Err(MetaError::Unreadable(_))));
        let dir = std::env::temp_dir().join(format!("metadata_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["junk.dm4", "junk.dm3", "junk.emd"] {
            let p = dir.join(name);
            std::fs::write(&p, b"this is not an image file at all").unwrap();
            assert!(matches!(read(&p), Err(MetaError::Unreadable(_))), "{name}");
            std::fs::write(&p, b"").unwrap();
            assert!(matches!(read(&p), Err(MetaError::Unreadable(_))), "{name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
