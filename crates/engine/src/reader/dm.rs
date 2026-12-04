//! DM3 / DM4 files: the image's data, calibration and per-frame plane calibration.

use super::*;

pub(crate) fn open_dm(path: &Path, channel: usize) -> Result<Image, String> {
    use openreadout_em::dm::{DmDataset, DmHeader, ImageDataType as T};
    let file = open_pixels(path).map_err(err)?;
    let mut head = [0u8; 64];
    read_at(&file, 0, &mut head).map_err(err)?;
    let hd = DmHeader::parse(&head).ok_or("not a DM file")?;
    if !hd.little_endian {
        return Err("big-endian DM data (not handled yet)".into());
    }
    let ds = DmDataset::open(path).map_err(err)?;
    let ims: Vec<_> = ds.images().iter().filter(|i| !i.thumbnail && i.dimensions.len() >= 2).collect();
    if ims.is_empty() {
        return Err(if ds.images().iter().any(|i| !i.thumbnail && i.dimensions.len() == 1) { "spectrum only".into() } else { "no image in file".into() });
    }
    let channel = channel.min(ims.len() - 1);
    let channels: Vec<String> = ims.iter().enumerate().map(|(k, i)| i.name.clone().filter(|n| !n.is_empty()).unwrap_or_else(|| format!("Image {}", k + 1))).collect();
    let im = ims[channel];
    // A spectrum image opens as each spectrum's total (`crate::spectrum` reads the spectra).
    let spectra = crate::spectrum::dm_kinds(path);
    if crate::spectrum::dm_is_spectrum(im) {
        let (w, h, sums, nm) = crate::spectrum::dm_sum_image(path, im)?;
        return Ok(Image {
            w, h, frames: 1, px: Px::F32,
            scale: nm,
            unit: if nm.is_some() { "nm".into() } else { String::new() },
            channels, channel,
            timing: ScanTiming::default(),
            missing_tiles: 0,
            spectra,
            layout: Layout::Contiguous { offset: 0, frame_stride: 1 },
            stack: None,
            file,
            path: path.to_path_buf(),
            mem: Some(sums.iter().flat_map(|v| v.to_le_bytes()).collect()),
            lazy: None,
            facts: None,
        });
    }
    let px = match im.data_type {
        T::Uint8 => Px::U8, T::Int8 => Px::I8, T::Uint16 => Px::U16, T::Int16 => Px::I16,
        T::Uint32 => Px::U32, T::Int32 => Px::I32, T::Float32 => Px::F32, T::Float64 => Px::F64,
        T::Complex8 | T::Complex16 | T::PackedComplex | T::PackedComplex8 | T::PackedComplex16 => return Err("complex image".into()),
        t => return Err(format!("DM data type {t:?}")),
    };
    let side = |v: u64| usize::try_from(v).map_err(|_| format!("the file is damaged: it declares a shape of {:?}", im.dimensions));
    let (w, h) = (side(im.dimensions[0])?, side(im.dimensions[1])?);
    let declared = im.dimensions[2..].iter().try_fold(1u64, |a, b| a.checked_mul(*b)).ok_or_else(|| format!("the file is damaged: it declares a shape of {:?}", im.dimensions))?;
    let plane = image_bytes(w, h, 1, px)?;
    // DM stores frames one after another: only those that fit in the file are ever read.
    let offset = im.data_offset.ok_or("no pixel data")?;
    let held = file_size(path)?.saturating_sub(offset) / plane;
    if held == 0 {
        return Err("the file is shorter than its header says".into());
    }
    if declared == 0 {
        return Err(format!("the file declares an empty image ({w} x {h} px, 0 frames)"));
    }
    let frames = side(declared.min(held))?;
    // DigiScan records its times in microseconds.
    let tags = ds.tags().group("ImageList").and_then(|l| l.children().get(im.list_index).copied());
    let tag = |name: &str| tags.and_then(|g| g.value(&format!("ImageTags.DigiScan.{name}"))).and_then(|v| v.as_f64().or(v.as_bool().map(|b| b as u8 as f64)));
    let dwell_s = ["Sample Time", "Pixel Time", "Dwell Time"].iter().find_map(|n| tag(n)).filter(|v| *v > 0.0).map(|v| v * 1e-6);
    let flyback_s = tag("Flyback").map(|v| v * 1e-6);
    let line_s = dwell_s.zip(flyback_s).map(|(d, f)| w as f64 * d + f);
    let timing = ScanTiming { dwell_s, flyback_s, line_s, line_sync: tag("Synchronize Lines").map(|v| v != 0.0) };
    let cal = dm_calibration(&im.calibrations, tags);
    // A file with no unit and no scale stays "not calibrated".
    let scale = if cal.x.unit.is_empty() { im.calibrations.first().and_then(|c| c.scale) } else { Some(cal.x.scale) };
    let unit = cal.x.unit;
    Ok(Image {
        w, h, frames, px,
        scale,
        unit,
        channels, channel, timing,
        missing_tiles: 0,
        spectra,
        // DM stores frames one after another (planar), so frame_stride is 1.
        layout: Layout::Contiguous { offset, frame_stride: 1 },
        stack: None,
        file,
        path: path.to_path_buf(),
        mem: None,
        lazy: None,
        facts: None,
    })
}

/// DM stacks can keep their real calibration in `ImageTags.plane info`, one entry per frame,
/// while the image's own calibration says 1 with no unit. In the files seen, only the first
/// entry has one. Returns the (y, x) axes; nothing if the frames disagree, because a single
/// scale would then be wrong for some of them.
fn plane_axes(image: &TagGroup) -> Option<(Cal, Cal)> {
    let Tag::Group(planes) = image.path("ImageTags.plane info")? else { return None };
    let axis = |p: &TagGroup, a: &str| -> Option<Cal> {
        let scale = p.value(&format!("calibration.{a}.scale"))?.as_f64().filter(|s| *s > 0.0 && s.is_finite())?;
        let unit = p.value(&format!("calibration.{a}.unit"))?.as_str()?.trim().to_string();
        let origin = p.value(&format!("calibration.{a}.origin")).and_then(|v| v.as_f64()).unwrap_or(0.0);
        (!unit.is_empty()).then(|| Cal { scale, offset: -origin * scale + 0.0, unit })
    };
    let same = |a: &Cal, b: &Cal| (a.scale - b.scale).abs() <= 1e-6 * a.scale && a.unit == b.unit;
    let mut found: Option<(Cal, Cal)> = None;
    for p in planes.children() {
        let Some((y, x)) = axis(p, "Y").zip(axis(p, "X")) else { continue };
        match &found {
            Some((fy, fx)) if !same(fy, &y) || !same(fx, &x) => return None,
            Some(_) => {}
            None => found = Some((y, x)),
        }
    }
    found
}

/// The calibration of a DM image: the one reading used by both the viewer and saved files.
/// `image` is the image's entry of `ImageList`.
pub(crate) fn dm_calibration(own: &[openreadout_em::dm::Calibration], image: Option<&TagGroup>) -> Calibration {
    let axis = |i: usize| -> Cal {
        let Some(c) = own.get(i) else { return Cal::default() };
        let scale = c.scale.unwrap_or(1.0);
        Cal { scale, offset: -c.origin.unwrap_or(0.0) * scale + 0.0, unit: c.units.trim().to_string() }
    };
    let (mut y, mut x) = (axis(1), axis(0));
    if x.unit.is_empty() && (x.scale - 1.0).abs() < 1e-9 {
        if let Some((py, px)) = image.and_then(plane_axes) {
            (y, x) = (py, px);
        }
    }
    Calibration { y, x, frame: axis(2) }
}
