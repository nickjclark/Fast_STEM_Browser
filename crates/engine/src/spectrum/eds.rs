//! Velox EDS spectrum images, stored as one stream of X-ray events per detector
//! (`Data/SpectrumStream`).
//!
//! A stream is a list of 16-bit values: each is the energy channel of one X-ray, and 65535 moves
//! on to the next scan position. After the last position of the scan the next frame starts at
//! the first again. Every frame of every detector is added together, as RosettaSciIO does by
//! default (`sum_frames`, `sum_EDS_detectors`). The scan size is the images' recorded alongside;
//! the energy axis is the detectors' `Dispersion` and `OffsetEnergy` (eV), given here in keV as
//! HyperSpy gives it.
//!
//! The decoded cube keeps the events themselves, pixel after pixel (two bytes a count), rather
//! than every channel: a 771 x 732 scan of 4096 channels would take 4.6 GB as 16-bit numbers,
//! where its 30 million X-rays take 60 MB.

use std::sync::Arc;

use serde_json::Value;

use super::store::{Backing, Store};
use super::velox::{Acquisition, EelsSignal, ImageInfo, LossKind, Spatial, SpatialSource, SpectrumFile};
use super::{Control, EnergyAxis, Result, SpectrumError as E};
use crate::reader::Px;
use crate::reader::velox::{Velox, json_column, json_text, num};

const STREAM_GROUP: &str = "Data/SpectrumStream";
/// The value that ends a scan position's events.
const NEXT: u16 = 65535;

/// An EDS spectrum image a Velox file holds as detector streams. Described when the file is
/// opened; decoded by [`SpectrumFile::read_eds`].
#[derive(Clone, Debug, PartialEq)]
pub struct EdsStreams {
    /// One stream per detector.
    pub ids: Vec<String>,
    pub nx: usize,
    pub ny: usize,
    pub energy: EnergyAxis,
    pub spatial: Spatial,
    /// Values in all the streams: an upper bound on the X-rays.
    pub values: u64,
    /// Frames, as the file records them.
    pub frames: Option<usize>,
    pub acquisition: Acquisition,
    /// The first stream's metadata.
    pub metadata: Arc<Value>,
    pub title: String,
}

impl EdsStreams {
    /// One line for the Info section.
    pub fn summary(&self) -> String {
        let e = &self.energy;
        let det = if self.ids.len() == 1 { "1 detector".to_string() } else { format!("{} detectors", self.ids.len()) };
        format!("EDS: {} × {} px, {:.2} to {:.2} {}, {} channels, {det}", self.nx, self.ny, e.offset, e.end(), e.unit, e.channels)
    }
}

/// A JSON record stored as a string, or as bytes as Velox stores its metadata.
fn record(h: &hdf5_pure::File, path: &str) -> Option<Value> {
    json_text(h, path).or_else(|| json_column(h, path, 0))
}

/// Describe the file's EDS streams, if it has any it can read. `images` are the file's images,
/// whose size gives the scan's.
pub(super) fn describe(h: &hdf5_pure::File, stem: &str, images: &[ImageInfo]) -> Option<EdsStreams> {
    let ids = h.group(STREAM_GROUP).ok()?.groups().ok()?;
    let first = ids.first()?;
    let settings = record(h, &format!("{STREAM_GROUP}/{first}/AcquisitionSettings"))?;
    let channels = num(&settings["bincount"]).filter(|v| *v >= 1.0 && *v < NEXT as f64)? as usize;
    let meta = json_column(h, &format!("{STREAM_GROUP}/{first}/Metadata"), 0).unwrap_or(Value::Null);
    let frames = h
        .group("Data/SpectrumImage")
        .ok()
        .and_then(|g| g.groups().ok())
        .and_then(|g| g.first().cloned())
        .and_then(|id| record(h, &format!("Data/SpectrumImage/{id}/SpectrumImageSettings")))
        .and_then(|v| num(&v["endFramePosition"]))
        .map(|v| v as usize);
    // The scan is the size of the images recorded with it: the one with as many frames, else the
    // first. Without images, the raster the streams were recorded on.
    let im = images.iter().find(|i| Some(i.frames) == frames).or(images.first());
    let raster = &settings["RasterScanDefinition"];
    let (nx, ny) = match im {
        Some(i) => (i.width, i.height),
        None => (num(&raster["Width"])? as usize, num(&raster["Height"])? as usize),
    };
    if nx == 0 || ny == 0 {
        return None;
    }
    // The detector named in the result gives the energy axis; all four share one in the files seen.
    let br = &meta["BinaryResult"];
    let name = br["Detector"].as_str().unwrap_or("");
    let dets = meta["Detectors"].as_object();
    let det = dets.and_then(|d| d.values().find(|v| !name.is_empty() && v["DetectorName"].as_str().is_some_and(|n| n.contains(name))));
    let (disp, off) = match det {
        Some(d) => (num(&d["Dispersion"]), num(&d["OffsetEnergy"])),
        None => (None, None),
    };
    let calibrated = disp.is_some_and(|d| d > 0.0);
    let energy = if calibrated {
        EnergyAxis { offset: off.unwrap_or(0.0) / 1000.0, dispersion: disp.unwrap_or(1.0) / 1000.0, unit: "keV".into(), channels, calibrated }
    } else {
        EnergyAxis { offset: 0.0, dispersion: 1.0, unit: "channel".into(), channels, calibrated }
    };
    let ps = &br["PixelSize"];
    let unit_m = br["PixelUnitX"].as_str() == Some("m");
    let spatial = match (num(&ps["width"]), num(&ps["height"])) {
        (Some(w), Some(hh)) if unit_m && w > 0.0 && hh > 0.0 => Spatial { dx: w * 1e9, dy: hh * 1e9, unit: "nm".into(), source: SpatialSource::ScanArea, field_over_size: None },
        _ => Spatial { dx: 1.0, dy: 1.0, unit: "px".into(), source: SpatialSource::None, field_over_size: None },
    };
    let values = ids.iter().filter_map(|id| h.dataset(&format!("{STREAM_GROUP}/{id}/Data")).ok()?.shape().ok()?.first().copied()).sum();
    let vx = Velox::of_emd(&meta);
    let names: Vec<String> = dets
        .map(|d| d.values().filter(|v| v["Dispersion"].is_string() || v["Dispersion"].is_number()).filter_map(|v| v["DetectorName"].as_str().map(String::from)).collect())
        .unwrap_or_default();
    let acquisition = Acquisition {
        detector: (!names.is_empty()).then(|| names.join(", ")),
        beam_kv: vx.voltage_v.map(|v| v / 1000.0),
        dwell_s: num(&meta["Scan"]["DwellTime"]),
        ..Acquisition::default()
    };
    Some(EdsStreams { ids, nx, ny, energy, spatial, values, frames, acquisition, metadata: Arc::new(meta), title: format!("{stem} EDS") })
}

/// One stream's values, as read from the file.
fn read_stream(h: &hdf5_pure::File, id: &str, len: u64) -> Result<Vec<u16>> {
    let ds = h.dataset(&format!("{STREAM_GROUP}/{id}/Data")).map_err(|e| E::Damaged(e.to_string()))?;
    if !matches!(ds.dtype(), Ok(hdf5_pure::DType::U16)) {
        return Err(E::Unsupported("an EDS stream that isn't 16-bit".into()));
    }
    let n: u64 = ds.shape().map_err(|e| E::Damaged(e.to_string()))?.iter().product();
    if n.saturating_mul(2) > len.saturating_mul(1024) {
        return Err(E::Damaged("an EDS stream declares more data than the file can hold".into()));
    }
    let raw = crate::reader::read_raw_parallel(&ds).map_err(|e| E::Damaged(format!("an EDS stream could not be read ({e})")))?;
    Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

/// Walk a stream: `f(position, channel)` for every X-ray of a channel below `ne`. Returns the
/// positions reached (the last one need not be closed by 65535), and the values that weren't a
/// channel of the spectrum.
fn walk(values: &[u16], n: usize, ne: usize, mut f: impl FnMut(usize, u16)) -> (u64, u64) {
    let (mut at, mut moved, mut bad) = (0usize, 0u64, 0u64);
    for &v in values {
        // The next frame starts at the first position again.
        if at == n {
            at = 0;
        }
        if v == NEXT {
            at += 1;
            moved += 1;
        } else if (v as usize) < ne {
            f(at, v);
        } else {
            bad += 1;
        }
    }
    (moved + u64::from(values.last().is_some_and(|&v| v != NEXT)), bad)
}

impl SpectrumFile {
    /// Decode the EDS spectrum image: every frame of every detector added together, within
    /// `memory_limit` bytes (the events kept, two bytes each, and one stream at a time as read).
    pub fn read_eds(&self, memory_limit: usize, ctl: &Control) -> Result<EelsSignal> {
        let eds = self.eds_si.as_ref().ok_or(E::Invalid("this file has no EDS spectrum image".into()))?;
        let run = std::panic::AssertUnwindSafe(|| self.decode(eds, memory_limit, ctl));
        std::panic::catch_unwind(run).unwrap_or_else(|_| Err(E::Damaged("its EDS streams could not be read".into())))
    }

    fn decode(&self, eds: &EdsStreams, memory_limit: usize, ctl: &Control) -> Result<EelsSignal> {
        let h = crate::reader::open_hdf5(&self.path).map_err(|e| E::Damaged(e.to_string()))?;
        let (n, ne) = (eds.nx * eds.ny, eds.energy.channels);
        // Room for the counts per position and the largest stream, before the events.
        let biggest = eds.ids.iter().filter_map(|id| h.dataset(&format!("{STREAM_GROUP}/{id}/Data")).ok()?.shape().ok()?.first().copied()).max().unwrap_or(0) as usize;
        let base = n.saturating_mul(16).saturating_add(biggest.saturating_mul(4));
        if base > memory_limit {
            return Err(E::OverMemory { what: "Decoding the EDS streams".into(), need: base as u64, limit: memory_limit as u64 });
        }
        let steps = (2 * eds.ids.len()) as f64;
        // First pass: how many X-rays each position has.
        let mut counts = vec![0u64; n + 1];
        let (mut moved, mut bad) = (0u64, 0u64);
        for (k, id) in eds.ids.iter().enumerate() {
            ctl.check().map_err(E::from)?;
            ctl.report("reading EDS streams", k as f64 / steps);
            let v = read_stream(&h, id, self.file_size)?;
            let (m, b) = walk(&v, n, ne, |i, _| counts[i + 1] += 1);
            moved = moved.max(m);
            bad += b;
        }
        for i in 1..=n {
            counts[i] += counts[i - 1];
        }
        let total = counts[n] as usize;
        let need = base.saturating_add(total.saturating_mul(2));
        if need > memory_limit {
            return Err(E::OverMemory { what: "The EDS spectrum image".into(), need: need as u64, limit: memory_limit as u64 });
        }
        // Second pass: each X-ray's channel in its position's place.
        let mut ch = vec![0u16; total];
        let mut next = counts.clone();
        for (k, id) in eds.ids.iter().enumerate() {
            ctl.check().map_err(E::from)?;
            ctl.report("decoding EDS streams", (eds.ids.len() + k) as f64 / steps);
            let v = read_stream(&h, id, self.file_size)?;
            walk(&v, n, ne, |i, c| {
                ch[next[i] as usize] = c;
                next[i] += 1;
            });
        }
        let frames = moved.div_ceil(n as u64);
        let mut notes = vec![format!(
            "{} detector{} and {frames} frame{} added together: {total} X-rays.",
            eds.ids.len(),
            if eds.ids.len() == 1 { "" } else { "s" },
            if frames == 1 { "" } else { "s" }
        )];
        if moved % n as u64 != 0 {
            notes.push(format!("The last frame stops after {} of {n} positions.", moved % n as u64));
        }
        if bad > 0 {
            notes.push(format!("{bad} values beyond the {ne} channels were left out."));
        }
        ctl.report("EDS decoded", 1.0);
        let store = Store { px: Px::U32, nx: eds.nx, ne, data: Backing::Events { starts: counts, ch } };
        Ok(EelsSignal {
            id: eds.ids[0].clone(),
            title: eds.title.clone(),
            kind: LossKind::Eds,
            nx: eds.nx,
            ny: eds.ny,
            ne,
            px: Px::U32,
            energy: eds.energy.clone(),
            spatial: eds.spatial.clone(),
            acquisition: eds.acquisition.clone(),
            missing_rows: 0,
            notes,
            metadata: eds.metadata.clone(),
            store,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_walks_positions_and_frames() {
        // 2 positions, 3 channels: frame 1 gives position 0 channels 1, 1 and position 1 channel
        // 2; frame 2 gives position 0 channel 0 and a value past the channels.
        let v = [1, 1, NEXT, 2, NEXT, 0, 7, NEXT, NEXT];
        let mut got = Vec::new();
        let (moved, bad) = walk(&v, 2, 3, |i, c| got.push((i, c)));
        assert_eq!(got, [(0, 1), (0, 1), (1, 2), (0, 0)]);
        assert_eq!((moved, bad), (4, 1));
        // The last position needn't be closed.
        assert_eq!(walk(&[1, NEXT, 2], 2, 3, |_, _| {}), (2, 0));
    }
}
