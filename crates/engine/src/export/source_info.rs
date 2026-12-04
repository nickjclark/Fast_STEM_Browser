//! What the source file says about an image (calibration, title, metadata, the facts Info shows), for each format, with DM and EMD tags expanded.

use super::*;

/// The facts of channel `channel` of the file at `path`, and its voltage in kV.
fn facts_of(path: &Path, channel: usize) -> (Facts, Option<f64>) {
    let Ok(m) = crate::metadata::read(path) else { return (Facts::default(), None) };
    let im = m.images.get(channel);
    let a = m.acquired.as_ref();
    let facts = Facts {
        dwell_s: im.and_then(|i| i.dwell_s),
        detector: im.and_then(|i| i.detector.clone()),
        magnification: m.magnification,
        date: a.and_then(|a| a.date.clone()),
        time: a.and_then(|a| a.time.clone()),
    };
    (facts, m.voltage_v.map(|v| v / 1000.0))
}

/// Calibration, metadata and title of a channel of a file.
pub fn source_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
    let mut info = crate::formats::of(path).and_then(|f| f.source_info(path, channel)).unwrap_or_else(|| emd_info(path, channel))?;
    let (facts, kv) = facts_of(path, channel);
    info.facts = facts;
    info.beam_kv = info.beam_kv.or(kv);
    Ok(info)
}

/// A HyperSpy file's image: its axes, title and beam energy. Its original metadata goes on as
/// the original metadata of what is saved.
pub(crate) fn hspy_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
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
    Ok(SourceInfo { title, y: cal.y, x: cal.x, frame: cal.frame, original, beam_kv, facts: Facts::default() })
}

/// A TIFF file's image. The Velox metadata, the TIFF tags, ImageJ's description and the FEI text
/// block go on as the original metadata of what is saved.
pub(crate) fn tiff_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
    let t = reader::tif::scan(path)?;
    let names = t.channels();
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let title = if names.len() > 1 { names[channel.min(names.len() - 1)].clone() } else { t.detector().unwrap_or(stem) };
    let beam_kv = t.velox.as_ref().and_then(|v| reader::velox::Velox::of_tiff(v).voltage_v).map(|v| v / 1000.0);
    let mut original = match &t.velox {
        Some(Value::Object(m)) => m.clone(),
        _ => serde_json::Map::new(),
    };
    original.extend(t.other.clone());
    let cal = t.cal.clone().in_nm();
    Ok(SourceInfo { title, y: cal.y, x: cal.x, frame: cal.frame, original: Value::Object(original), beam_kv, facts: Facts::default() })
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

pub(crate) fn dm_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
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
    Ok(SourceInfo { title, y: cal.y, x: cal.x, frame: cal.frame, original: tags, beam_kv, facts: Facts::default() })
}

fn emd_text_json(f: &hdf5_pure::File, path: &str) -> Value {
    reader::velox::json_text(f, path).unwrap_or(Value::Null)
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

pub(crate) fn emd_info(path: &Path, channel: usize) -> Result<SourceInfo, String> {
    let f = hdf5_pure::File::open_streaming(path).map_err(|e| e.to_string())?;
    let g = f.group("Data/Image").map_err(|e| e.to_string())?;
    let ids = g.groups().map_err(|e| e.to_string())?;
    let id = ids.get(channel.min(ids.len().saturating_sub(1))).ok_or("no image in file")?;
    let mut md = reader::velox::image_json(&f, id).unwrap_or(Value::Null);
    if let Value::Object(m) = &mut md {
        m.extend(emd_file_meta(&f));
    }
    let vx = reader::velox::Velox::of_emd(&md);
    let cal = vx.cal.in_nm();
    let beam_kv = vx.voltage_v.map(|v| v / 1000.0);
    let title = vx.detector.unwrap_or_else(|| "image".to_string());
    Ok(SourceInfo { title, y: cal.y, x: cal.x, frame: cal.frame, original: md, beam_kv, facts: Facts::default() })
}
