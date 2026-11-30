//! Gatan DigitalMicrograph spectrum images (DM3 and DM4): a three-dimensional image with one axis
//! in energy (eV or keV), or marked "Spectrum image" in its tags.
//!
//! Gatan writes the energy axis last (each energy a whole scan image, one after another), so a
//! spectrum lies spread through the file. The cube is read into memory once, turned round so that
//! each spectrum is in one piece, as the other spectrum images are read. Dual EELS is two files,
//! low-loss and high-loss, each opened as its own spectrum image.

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;

use super::store::{Backing, Store};
use super::velox::{Acquisition, EdsContent, EelsSignal, LossKind, Spatial, SpatialSource, SpectrumFile};
use super::{EnergyAxis, Result, SpectrumError as E};
use crate::reader::Px;

fn is_energy(units: &str) -> bool {
    matches!(units.trim(), "eV" | "keV")
}

/// Whether a DM image is a spectrum image: three dimensions, one of them energy, or so marked.
fn is_spectrum_image(im: &openreadout_em::dm::DmImage) -> bool {
    !im.thumbnail
        && im.dimensions.len() == 3
        && (im.meta_format.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("Spectrum image")) || im.calibrations.iter().any(|c| is_energy(&c.units)))
}

/// Which of a DM file's images are spectrum images, without reading their data: the file's
/// kinds ("EELS", "EDS") for the browser's mark, or nothing.
pub(crate) fn kinds(path: &Path) -> Vec<String> {
    let Ok(ds) = openreadout_em::dm::DmDataset::open(path) else { return Vec::new() };
    let mut out: Vec<String> = ds.images().iter().filter(|i| is_spectrum_image(i)).map(|i| kind_name(i).to_string()).collect();
    out.dedup();
    out
}

fn kind_name(im: &openreadout_em::dm::DmImage) -> &'static str {
    match im.meta_signal.as_deref() {
        Some(s) if s.eq_ignore_ascii_case("X-ray") || s.eq_ignore_ascii_case("EDS") => "EDS",
        _ => "EELS",
    }
}

fn px_of(t: openreadout_em::dm::ImageDataType) -> Option<Px> {
    use openreadout_em::dm::ImageDataType as T;
    Some(match t {
        T::Uint8 => Px::U8,
        T::Int8 => Px::I8,
        T::Uint16 => Px::U16,
        T::Int16 => Px::I16,
        T::Uint32 => Px::U32,
        T::Int32 => Px::I32,
        T::Float32 => Px::F32,
        T::Float64 => Px::F64,
        _ => return None,
    })
}

/// Open a DM spectrum image, reading its cube into memory (within the memory free).
pub(super) fn open(path: &Path, len: u64) -> Result<SpectrumFile> {
    let run = std::panic::AssertUnwindSafe(|| open_inner(path, len));
    std::panic::catch_unwind(run).unwrap_or_else(|_| Err(E::Damaged("its tags could not be read".into())))
}

fn open_inner(path: &Path, len: u64) -> Result<SpectrumFile> {
    let ds = openreadout_em::dm::DmDataset::open(path).map_err(|e| E::Damaged(e.to_string()))?;
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut signals = Vec::new();
    for im in ds.images().iter().filter(|i| is_spectrum_image(i)) {
        signals.push(read_one(path, len, im, &stem)?);
    }
    if signals.is_empty() {
        return Err(E::NoSpectrumImage);
    }
    signals.sort_by(|a: &EelsSignal, b| a.energy.offset.total_cmp(&b.energy.offset));
    Ok(SpectrumFile { path: path.to_path_buf(), file_size: len, signals, images: Vec::new(), eds: EdsContent::default(), eds_si: None })
}

fn read_one(path: &Path, len: u64, im: &openreadout_em::dm::DmImage, stem: &str) -> Result<EelsSignal> {
    let px = px_of(im.data_type).ok_or_else(|| E::Unsupported(format!("DM data type {:?}", im.data_type)))?;
    let dims: Vec<usize> = im.dimensions.iter().map(|&d| usize::try_from(d).map_err(|_| E::Damaged("impossible dimensions".into()))).collect::<Result<_>>()?;
    let cal = |i: usize| im.calibrations.get(i);
    // The energy axis: the one in eV or keV, else the last (Gatan's order).
    let e_axis = (0..3).find(|&i| cal(i).is_some_and(|c| is_energy(&c.units))).unwrap_or(2);
    let (ax, ay) = match e_axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let (nx, ny, ne) = (dims[ax], dims[ay], dims[e_axis]);
    if nx == 0 || ny == 0 || ne == 0 {
        return Err(E::Damaged("an empty spectrum image".into()));
    }
    let b = px.bytes();
    let total = nx.checked_mul(ny).and_then(|n| n.checked_mul(ne)).and_then(|n| n.checked_mul(b)).ok_or(E::Damaged("impossible dimensions".into()))?;
    let offset = im.data_offset.ok_or(E::Damaged("no pixel data".into()))?;
    if offset.saturating_add(total as u64) > len {
        return Err(E::Truncated { have: len, need: offset.saturating_add(total as u64) });
    }
    if let Some(room) = crate::memory_room(0) {
        if total as u64 > room / 2 {
            return Err(E::OverMemory { what: "This spectrum image".into(), need: total as u64, limit: room / 2 });
        }
    }
    let file = crate::reader::open_pixels(path).map_err(|e| E::Unreadable(e.to_string()))?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(total).map_err(|_| E::OverMemory { what: "This spectrum image".into(), need: total as u64, limit: 0 })?;
    raw.resize(total, 0);
    crate::reader::read_at(&file, offset, &mut raw).map_err(|e| E::Unreadable(e.to_string()))?;
    // Stored with the fastest axis first: turned round to scan row, scan column, energy.
    let data = if e_axis == 0 {
        raw
    } else {
        let mut out = vec![0u8; total];
        let stride = |a: usize| -> usize { dims[..a].iter().product::<usize>() };
        let (sx, sy, se) = (stride(ax), stride(ay), stride(e_axis));
        out.par_chunks_mut(nx * ne * b).enumerate().for_each(|(y, row)| {
            for (x, sp) in row.chunks_exact_mut(ne * b).enumerate() {
                for (e, v) in sp.chunks_exact_mut(b).enumerate() {
                    let at = (x * sx + y * sy + e * se) * b;
                    v.copy_from_slice(&raw[at..at + b]);
                }
            }
        });
        out
    };
    let ecal = cal(e_axis);
    let (scale, origin) = (ecal.and_then(|c| c.scale).unwrap_or(1.0), ecal.and_then(|c| c.origin).unwrap_or(0.0));
    let calibrated = ecal.is_some_and(|c| is_energy(&c.units)) && scale > 0.0;
    let energy = if calibrated {
        EnergyAxis { offset: -origin * scale + 0.0, dispersion: scale, unit: ecal.map_or("eV".into(), |c| c.units.trim().to_string()), channels: ne, calibrated }
    } else {
        EnergyAxis { offset: 0.0, dispersion: 1.0, unit: "channel".into(), channels: ne, calibrated }
    };
    let mut notes = Vec::new();
    if !calibrated {
        notes.push("The file gives no energy calibration, so the energy axis counts channels.".into());
    }
    let to_nm = |i: usize| -> Option<f64> {
        let c = cal(i)?;
        let um = openreadout_em::dm::length_to_um(c.units.trim())?;
        c.scale.filter(|s| *s > 0.0).map(|s| s * um * 1000.0)
    };
    let spatial = match (to_nm(ax), to_nm(ay)) {
        (Some(dx), Some(dy)) => Spatial { dx, dy, unit: "nm".into(), source: SpatialSource::ScanArea, field_over_size: None },
        _ => {
            notes.push("The file gives no pixel size, so the scan axes count pixels.".into());
            Spatial { dx: 1.0, dy: 1.0, unit: "px".into(), source: SpatialSource::None, field_over_size: None }
        }
    };
    let kind = if kind_name(im) == "EDS" {
        LossKind::Eds
    } else if energy.offset <= 0.0 && 0.0 <= energy.end() {
        LossKind::LowLoss
    } else {
        LossKind::CoreLoss
    };
    let title = match kind {
        LossKind::Eds => format!("{stem} EDS"),
        k => format!("{stem} EELS {} [{:.0},{:.0}]{}", k.name(), energy.offset, energy.end(), energy.unit),
    };
    let store = Store { px, nx, ne, data: Backing::Dense(data) };
    Ok(EelsSignal {
        id: format!("{}", im.list_index),
        title,
        kind,
        nx,
        ny,
        ne,
        px,
        energy,
        spatial,
        acquisition: Acquisition::default(),
        missing_rows: 0,
        notes,
        metadata: Arc::new(serde_json::Value::Null),
        store,
    })
}

/// Whether a DM image (an `ImageList` entry) is a spectrum image, for the image reader.
pub(crate) fn is_spectrum(im: &openreadout_em::dm::DmImage) -> bool {
    is_spectrum_image(im)
}

/// A DM spectrum image as an image: each spectrum's total. Width, height, the totals row after
/// row, and the pixel size in nm when the file gives one.
pub(crate) fn sum_image(path: &Path, im: &openreadout_em::dm::DmImage) -> std::result::Result<(usize, usize, Vec<f32>, Option<f64>), String> {
    let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    let s = read_one(path, len, im, "").map_err(|e| e.to_string())?;
    let mut out = vec![0.0f32; s.nx * s.ny];
    let Backing::Dense(d) = &s.store.data else { return Err("not read into memory".into()) };
    let sb = s.store.spectrum_bytes();
    out.par_iter_mut().zip(d.par_chunks_exact(sb)).for_each(|(o, sp)| {
        let mut v = vec![0.0f32; s.ne];
        super::access::to_f32(s.px, sp, &mut v);
        *o = v.iter().sum();
    });
    let nm = (s.spatial.unit == "nm").then_some(s.spatial.dx);
    Ok((s.nx, s.ny, out, nm))
}
