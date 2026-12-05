//! Opening 4D HDF5 files, Blosc-compressed ones included.

use super::*;

/// Undo HDF5's shuffle filter: the first bytes of every element, then the second bytes, and so on.
pub(super) fn unshuffle(b: &[u8], size: usize) -> Vec<u8> {
    let n = b.len() / size;
    let mut out = vec![0u8; b.len()];
    for k in 0..size {
        for i in 0..n {
            out[i * size + k] = b[k * n + i];
        }
    }
    out
}

/// Little-endian pixels as numbers, into `out`.
pub(super) fn to_f32_into(b: &[u8], px: Px, out: &mut Vec<f32>) {
    out.clear();
    match px {
        Px::U8 => out.extend(b.iter().map(|v| *v as f32)),
        Px::I8 => out.extend(b.iter().map(|v| *v as i8 as f32)),
        Px::U16 => out.extend(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32)),
        Px::I16 => out.extend(b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)),
        Px::U32 => out.extend(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)),
        Px::I32 => out.extend(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)),
        Px::F32 => out.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
        Px::F64 => out.extend(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)),
    }
}

/// Whether a Blosc chunk, from its first 16 bytes, is one rust-hdf5 can decode: Blosc 1's format,
/// with BloscLZ, LZ4 or LZ4HC, Snappy, zlib or Zstd inside.
pub(super) fn blosc_codec_check(head: &[u8]) -> Result<(), String> {
    let [version, _, flags, ..] = *head else { return Err("4D data compressed with Blosc, its first frame too short".into()) };
    if version > 2 {
        return Err(format!("4D data compressed with Blosc 2 (format {version}), which can't be read"));
    }
    match flags >> 5 {
        0..=4 => Ok(()),
        k => Err(format!("4D data compressed with Blosc's codec number {k}, which can't be read")),
    }
}

pub(crate) fn open_hdf5(path: &Path) -> Result<Cube, String> {
    let f = hdf5_pure::File::open_streaming(path).map_err(err)?;
    let groups = f.group("Experiments").map_err(|_| "not a HyperSpy file".to_string())?.groups().map_err(err)?;
    for g in groups {
        let base = format!("Experiments/{g}");
        let Ok(ds) = f.dataset(&format!("{base}/data")) else { continue };
        let Ok(shape) = ds.shape() else { continue };
        if shape.len() != 4 {
            continue;
        }
        let axes: Vec<Option<hspy::Axis>> = (0..4).map(|i| hspy::axis(&f, &format!("{base}/axis-{i}"))).collect();
        // Two scan axes, then two pattern axes; a file without axes is taken to be in that order.
        if !axes.iter().enumerate().all(|(i, a)| a.as_ref().is_none_or(|a| a.navigate == (i < 2))) {
            continue;
        }
        use hdf5_pure::DType as D;
        let px = match ds.dtype().map_err(err)? {
            D::U8 => Px::U8, D::I8 => Px::I8, D::U16 => Px::U16, D::I16 => Px::I16,
            D::U32 => Px::U32, D::I32 => Px::I32, D::F32 => Px::F32, D::F64 => Px::F64,
            d => return Err(format!("4D data of type {d}")),
        };
        if !crate::reader::little_endian(&ds.datatype().map_err(err)?) {
            return Err("big-endian 4D data".into());
        }
        let side = |v: u64| usize::try_from(v).map_err(|_| "too large".to_string());
        let (scan, det) = ([side(shape[0])?, side(shape[1])?], [side(shape[2])?, side(shape[3])?]);
        if scan.contains(&0) || det.contains(&0) {
            return Err("4D data with no frames, or frames of no pixels (an acquisition stopped early, or still being written?)".into());
        }
        let n = scan[0].checked_mul(scan[1]).ok_or("too many 4D frames")?;
        det[0].checked_mul(det[1]).and_then(|p| p.checked_mul(px.bytes())).filter(|b| *b <= u32::MAX as usize).ok_or("4D frames too large")?;
        let chunk = ds.chunk_shape().map_err(err)?.ok_or("4D data that isn't stored a frame at a time")?;
        if chunk != [1, 1, shape[2], shape[3]] {
            return Err(format!("4D data stored in chunks of {chunk:?}, not one frame each"));
        }
        let filters = ds.filter_pipeline().map_err(err)?;
        let (mut deflate, mut shuffle, mut blosc) = (false, false, false);
        for flt in &filters {
            match flt.id() {
                hdf5_pure::FilterId::Deflate => deflate = true,
                hdf5_pure::FilterId::Shuffle => shuffle = true,
                hdf5_pure::FilterId::Custom(c) if c.get() == BLOSC_FILTER => blosc = true,
                other => return Err(format!("4D data compressed with {other:?}")),
            }
        }
        // Every frame is a chunk of its own: fewer stored than the header's frames means some were
        // never written, found before memory is asked for (a damaged header can declare any size).
        let chunks = ds.chunks().map_err(err)?;
        if chunks.len() < n {
            return Err(format!("{} of {n} frames were never written", n - chunks.len()));
        }
        let mut at = vec![(0u64, 0u64); n];
        let mut seen = vec![false; n];
        let mut skipped = vec![0u32; if blosc { n } else { 0 }];
        for c in chunks {
            if c.filters().bypasses_pipeline() && (deflate || shuffle) && !blosc {
                return Err("4D data with frames stored both compressed and not".into());
            }
            let (y, x) = (side(c.offset[0])?, side(c.offset[1])?);
            if y < scan[0] && x < scan[1] {
                at[y * scan[1] + x] = (c.address, c.storage_size);
                seen[y * scan[1] + x] = true;
                if blosc {
                    skipped[y * scan[1] + x] = if c.filters().bypasses_pipeline() { u32::MAX } else { c.filter_mask().raw_bits() };
                }
            }
        }
        if let Some(i) = seen.iter().position(|s| !s) {
            return Err(format!("frame {i} of {n} was never written"));
        }
        let data = Data::open(path)?;
        let blosc = if blosc {
            // The first frame's Blosc header names its codec: one this program can't undo is
            // named now, not met frame by frame.
            if filters.last().is_some_and(|f| matches!(f.id(), hdf5_pure::FilterId::Custom(c) if c.get() == BLOSC_FILTER)) && skipped[0] == 0 {
                let mut buf = Vec::new();
                let head = data.bytes(at[0].0, at[0].1.min(16), &mut buf)?;
                blosc_codec_check(head)?;
            }
            let pipeline = rust_hdf5::FilterPipeline { filters: filters.iter().map(|f| rust_hdf5::Filter { id: f.id().get(), flags: f.flags(), cd_values: f.client_data().to_vec() }).collect() };
            Some(Box::new(Blosc { pipeline, skipped }))
        } else {
            None
        };
        let step = |a: &Option<hspy::Axis>| a.as_ref().filter(|a| a.scale.is_finite() && a.scale > 0.0 && !a.units.is_empty()).map(|a| Step { size: a.scale, unit: a.units.clone() });
        // pyxem keeps its detector mask beside the data.
        let mask = f.dataset("data/mask").ok().filter(|m| m.shape().is_ok_and(|s| s == [shape[2], shape[3]])).and_then(|m| m.read_raw().ok()).filter(|b| b.len() == det[0] * det[1]).map(|b| b.iter().map(|v| *v != 0).collect());
        return Ok(Cube { scan, det, px, scan_step: step(&axes[1]), det_step: step(&axes[3]), mask, quad: false, data, frames: Frames::Chunks { at, deflate, shuffle, blosc } });
    }
    Err("no 4D-STEM data in file".into())
}
