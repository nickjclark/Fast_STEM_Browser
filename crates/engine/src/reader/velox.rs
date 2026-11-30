//! Velox metadata, read in one place: the JSON Velox keeps beside each image of an EMD, and the
//! XML it writes into a TIFF (made into the same kind of tree by `tif.rs`). The image reader, the
//! metadata reader, saving and the spectrum-image reader all take it from here. Velox stores most
//! numbers as text.

use std::collections::HashMap;

use serde_json::Value;

use super::{Cal, Calibration, ScanTiming, text_fits};

/// A number stored as a number or as text (Velox, ImageJ and HyperSpy all do both). Text with
/// spaces around it is read; anything that isn't a finite number is `None`.
pub(crate) fn num(v: &Value) -> Option<f64> {
    v.as_str().and_then(|s| s.trim().parse().ok()).or(v.as_f64()).filter(|x: &f64| x.is_finite())
}

/// JSON text up to its first zero byte. Text that isn't valid on its own (stray bytes, other
/// lines around it) is read as well as it can be.
fn parse(raw: &[u8]) -> Option<Value> {
    let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    serde_json::from_slice(&raw[..end]).ok().or_else(|| {
        let text = String::from_utf8_lossy(&raw[..end]);
        let t = text.trim();
        serde_json::from_str(t).ok().or_else(|| t.lines().find_map(|l| serde_json::from_str(l.trim()).ok()))
    })
}

/// One JSON text from a dataset of bytes: a single text, or one per column (an image's
/// `Metadata` has one per frame; a spectrum image's `AcquisitionMetadata` one per scan row). A
/// column past the last gives the last.
pub(crate) fn json_column(f: &hdf5_pure::File, path: &str, column: u64) -> Option<Value> {
    let ds = f.dataset(path).ok()?;
    let shape = ds.shape().ok()?;
    let raw = match *shape.as_slice() {
        [n] if text_fits(&ds, &[n]) => ds.read_raw().ok()?,
        [n, c] if c > 0 && text_fits(&ds, &[n]) => ds.read_raw_region(&[0, column.min(c - 1)], &[n, 1]).ok()?,
        _ => return None,
    };
    parse(&raw)
}

/// How many columns (frames, or scan rows) a JSON dataset has.
pub(crate) fn json_columns(f: &hdf5_pure::File, path: &str) -> u64 {
    f.dataset(path).ok().and_then(|d| d.shape().ok()).and_then(|s| s.get(1).copied()).unwrap_or(1)
}

/// The metadata of an image's first frame.
pub(crate) fn image_json(f: &hdf5_pure::File, uuid: &str) -> Option<Value> {
    json_column(f, &format!("Data/Image/{uuid}/Metadata"), 0)
}

/// One JSON text stored as a string (displays, operations and the other file-wide records).
pub(crate) fn json_text(f: &hdf5_pure::File, path: &str) -> Option<Value> {
    let d = f.dataset(path).ok()?;
    if !text_fits(&d, &d.shape().ok()?) {
        return None;
    }
    let s = d.read_string().ok()?;
    serde_json::from_str(s.first()?.trim_matches(char::from(0))).ok()
}

/// The image a display entry shows, and its label. Older files give both in the entry. Newer ones
/// give a title and point to a reference that holds the image's path.
fn display_entry(v: &Value, follow: impl Fn(&str) -> Option<Value>) -> Option<(String, String)> {
    let (path, label) = match (v["dataPath"].as_str(), v["display"]["label"].as_str()) {
        (Some(p), Some(l)) => (p.to_string(), l),
        _ => (follow(v["data"].as_str()?)?["dataPath"].as_str()?.to_string(), v["title"].as_str()?),
    };
    let id = path.rsplit('/').next().filter(|s| !s.is_empty())?;
    Some((id.to_string(), label.to_string()))
}

/// The labels Velox's displays give a file's images, by UUID, from either file layout.
pub(crate) fn display_labels(f: &hdf5_pure::File) -> HashMap<String, String> {
    let mut labels = HashMap::new();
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

/// The names Velox shows for a file's images, by UUID: the display labels, then what each
/// operation made.
pub(crate) fn labels(f: &hdf5_pure::File) -> HashMap<String, String> {
    let mut labels = display_labels(f);
    // How an image was made says more than its display label: Velox labels a filtered iDPC "iDPC",
    // and leaves the unfiltered one under its detector's name.
    let mut made: HashMap<String, String> = Default::default();
    for op in ["SurfaceReconstructionOperation", "MathematicsOperation"] {
        let base = format!("Operations/{op}");
        let Ok(g) = f.group(&base) else { continue };
        for k in g.datasets().unwrap_or_default() {
            let Some(v) = json_text(f, &format!("{base}/{k}")) else { continue };
            for (id, name) in operation_names(op, &v) {
                made.entry(id).or_insert(name);
            }
        }
    }
    labels.extend(made);
    labels
}

/// The images one Velox operation produced, with their names, as HyperSpy reads them.
fn operation_names(op: &str, v: &Value) -> Vec<(String, String)> {
    let image = |key: &str| v[key].as_str().and_then(|p| p.rsplit('/').next()).filter(|s| !s.is_empty()).map(str::to_string);
    let mut out = Vec::new();
    match op {
        "SurfaceReconstructionOperation" => {
            let kind = if v["integrationMode"].as_str() == Some("true") { "iDPC" } else { "dDPC" };
            if let Some(id) = image("unfilteredDataPath") {
                out.push((id, kind.to_string()));
            }
            if let Some(id) = image("dataPath") {
                let filtered = v["enableFilter"].as_str() == Some("true");
                out.push((id, if filtered { format!("Filtered {kind}") } else { kind.to_string() }));
            }
        }
        "MathematicsOperation" => {
            let name = match v["outputs"][0]["inputIndex"].as_str() {
                Some("0") => Some("A-C"),
                Some("1") => Some("B-D"),
                _ => None,
            };
            if let (Some(id), Some(name)) = (image("dataPath"), name) {
                out.push((id, name.to_string()));
            }
        }
        _ => {}
    }
    out
}

/// What the program takes from one image's Velox metadata. Values are as recorded: a caller that
/// wants only positive ones says so.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Velox {
    /// The image's axes in the unit the file uses (an axis it doesn't give is 1, with no unit).
    pub cal: Calibration,
    /// The file gives the pixel width: without it the image is not calibrated.
    pub sized: bool,
    /// The pixel unit as written.
    pub unit: String,
    /// The detector as written.
    pub detector: Option<String>,
    pub timing: ScanTiming,
    /// Beam energy in volts.
    pub voltage_v: Option<f64>,
    /// The magnification, when positive.
    pub magnification: Option<f64>,
}

impl Velox {
    /// From an EMD image's metadata.
    pub(crate) fn of_emd(v: &Value) -> Velox {
        let br = &v["BinaryResult"];
        let unit = br["PixelUnitX"].as_str().unwrap_or("").to_string();
        let axis = |size: &str, offset: &str| -> Cal {
            match num(&br["PixelSize"][size]) {
                Some(scale) => Cal { scale, offset: num(&br["Offset"][offset]).unwrap_or(0.0), unit: unit.clone() },
                None => Cal::default(),
            }
        };
        let cal = Calibration { y: axis("height", "y"), x: axis("width", "x"), frame: Cal::default() };
        let sc = &v["Scan"];
        let (dwell_s, line_s) = (num(&sc["DwellTime"]).filter(|d| *d > 0.0), num(&sc["LineTime"]).filter(|d| *d > 0.0));
        let flyback_s = match (dwell_s, line_s, num(&sc["ScanSize"]["width"])) {
            (Some(d), Some(l), Some(w)) => Some((l - w * d).max(0.0)),
            _ => None,
        };
        let line_sync = sc["MainsLockOn"].as_str().map(|s| s.eq_ignore_ascii_case("true")).or(sc["MainsLockOn"].as_bool());
        Velox {
            cal,
            sized: num(&br["PixelSize"]["width"]).is_some(),
            unit,
            detector: br["Detector"].as_str().map(str::to_string),
            timing: ScanTiming { dwell_s, flyback_s, line_s, line_sync },
            voltage_v: num(&v["Optics"]["AccelerationVoltage"]),
            magnification: magnification(&v["CustomProperties"], v),
        }
    }

    /// From a TIFF's Velox XML, as `tif.rs` reads it: the pixel size per axis with its own unit,
    /// the scan under `ScanSettings`, the custom properties one level further down.
    pub(crate) fn of_tiff(v: &Value) -> Velox {
        let r = &v["BinaryResult"];
        let axis = |k: &str| -> Option<Cal> {
            let scale = num(&r["PixelSize"][k]["value"]).filter(|s| *s > 0.0)?;
            let unit = r["PixelSize"][k]["unit"].as_str()?.trim().to_string();
            (!unit.is_empty()).then(|| Cal { scale, offset: num(&r["Offset"][k]).unwrap_or(0.0), unit })
        };
        let cal = axis("Y").zip(axis("X")).map(|(y, x)| Calibration { y, x, frame: Cal::default() });
        let sc = &v["ScanSettings"];
        let (dwell_s, line_s) = (num(&sc["DwellTime"]).filter(|d| *d > 0.0), num(&sc["LineTime"]).filter(|d| *d > 0.0));
        // The scan's width, not the image's: an exported image can be a crop.
        let flyback_s = match (dwell_s, line_s, num(&sc["ScanSize"]["Width"])) {
            (Some(d), Some(l), Some(w)) => Some((l - w * d).max(0.0)),
            _ => None,
        };
        let line_sync = sc["MainsLockOn"].as_str().map(|s| s.trim().eq_ignore_ascii_case("true"));
        Velox {
            sized: cal.is_some(),
            unit: cal.as_ref().map_or(String::new(), |c| c.x.unit.clone()),
            cal: cal.unwrap_or_default(),
            detector: r["Detector"].as_str().map(str::trim).filter(|d| !d.is_empty()).map(str::to_string),
            timing: ScanTiming { dwell_s, flyback_s, line_s, line_sync },
            voltage_v: num(&v["Optics"]["AccelerationVoltage"]),
            magnification: magnification(&v["CustomPropertyGroup"]["CustomProperties"], v),
        }
    }
}

/// The STEM magnification Velox records among its custom properties, or else the nominal one.
fn magnification(custom: &Value, v: &Value) -> Option<f64> {
    num(&custom["StemMagnification"]["value"]).or(num(&v["Optics"]["NominalMagnification"])).filter(|m| *m > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_stored_as_text() {
        assert_eq!(num(&serde_json::json!("300000")), Some(300000.0));
        assert_eq!(num(&serde_json::json!(" 2e-6 ")), Some(2e-6));
        assert_eq!(num(&serde_json::json!(2.5)), Some(2.5));
        assert_eq!(num(&serde_json::json!("")), None);
        assert_eq!(num(&serde_json::json!("nan")), None);
        assert_eq!(num(&serde_json::Value::Null), None);
    }

    #[test]
    fn json_with_stray_text_is_still_read() {
        assert_eq!(parse(b"{\"a\":1}\0\0junk"), Some(serde_json::json!({"a": 1})));
        assert_eq!(parse(b"  \n{\"a\":2}\n"), Some(serde_json::json!({"a": 2})));
        assert_eq!(parse(b"header\n{\"a\":3}\n"), Some(serde_json::json!({"a": 3})));
        assert_eq!(parse(b"not json"), None);
    }

    #[test]
    fn display_names_come_from_either_velox_layout() {
        let old = serde_json::json!({"dataPath": "/Data/Image/abc", "display": {"label": "iDPC"}});
        assert_eq!(display_entry(&old, |_| None), Some(("abc".into(), "iDPC".into())));
        let new = serde_json::json!({"title": "Ref DF-S", "data": "/SharedProperties/ImageSeriesDataReference/r1"});
        let follow = |p: &str| (p == "/SharedProperties/ImageSeriesDataReference/r1").then(|| serde_json::json!({"dataPath": "/Data/Image/def", "frameIndex": 0}));
        assert_eq!(display_entry(&new, follow), Some(("def".into(), "Ref DF-S".into())));
        // A colour mix shows no single image.
        assert_eq!(display_entry(&serde_json::json!({"title": "ColorMix", "settings": "/x"}), follow), None);
    }

    #[test]
    fn dpc_images_are_named_by_how_they_were_made() {
        let s = serde_json::json!({"integrationMode": "true", "enableFilter": "true", "dataPath": "/Data/Image/f", "unfilteredDataPath": "/Data/Image/u"});
        assert_eq!(operation_names("SurfaceReconstructionOperation", &s), [("u".to_string(), "iDPC".to_string()), ("f".to_string(), "Filtered iDPC".to_string())]);
        let s = serde_json::json!({"integrationMode": "false", "enableFilter": "false", "dataPath": "/Data/Image/d"});
        assert_eq!(operation_names("SurfaceReconstructionOperation", &s), [("d".to_string(), "dDPC".to_string())]);
        let m = |i: &str| serde_json::json!({"dataPath": "/Data/Image/m", "outputs": [{"inputIndex": i}]});
        assert_eq!(operation_names("MathematicsOperation", &m("0")), [("m".to_string(), "A-C".to_string())]);
        assert_eq!(operation_names("MathematicsOperation", &m("1")), [("m".to_string(), "B-D".to_string())]);
        assert!(operation_names("MathematicsOperation", &m("7")).is_empty());
    }
}
