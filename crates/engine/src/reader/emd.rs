//! EMD (Velox) files: pixel size, detector, channels, spectra and the pixel data of a chosen channel.

use super::*;

/// An image's pixel size and unit, detector, scan timing and beam energy (volts) from its first
/// frame's metadata.
fn emd_detector(f: &hdf5_pure::File, uuid: &str) -> (Option<f64>, String, Option<String>, ScanTiming, Option<f64>) {
    let Some(v) = velox::image_json(f, uuid) else { return (None, String::new(), None, ScanTiming::default(), None) };
    let v = velox::Velox::of_emd(&v);
    let scale = v.sized.then_some(v.cal.x.scale);
    (scale, v.unit, v.detector, v.timing, v.voltage_v.filter(|x| *x > 0.0))
}

/// One name per channel from its (display label, detector). A label shared by several images,
/// such as the same element from two detectors, gets its detector added. Anything still
/// repeated is numbered.
pub(super) fn channel_names(found: Vec<(Option<String>, Option<String>)>) -> Vec<String> {
    let count = |names: &[String], n: &str| names.iter().filter(|x| x.as_str() == n).count();
    let first: Vec<String> = found.iter().enumerate().map(|(k, (l, d))| l.clone().or_else(|| d.clone()).unwrap_or_else(|| format!("Image {}", k + 1))).collect();
    let second: Vec<String> = first
        .iter()
        .zip(&found)
        .map(|(n, (l, d))| match (l, d) {
            (Some(_), Some(d)) if d != n && count(&first, n) > 1 => format!("{n} ({d})"),
            _ => n.clone(),
        })
        .collect();
    let mut seen: std::collections::HashMap<&str, usize> = Default::default();
    second
        .iter()
        .map(|n| {
            if count(&second, n) < 2 {
                return n.clone();
            }
            let k = seen.entry(n).or_insert(0);
            *k += 1;
            format!("{n} {k}")
        })
        .collect()
}

/// Pixels are decoded as little-endian, so any other byte order would give wrong values.
pub(crate) fn little_endian(t: &hdf5_pure::Datatype) -> bool {
    use hdf5_pure::{Datatype as T, DatatypeByteOrder as O};
    match t {
        T::FixedPoint(f) => f.size().get() == 1 || f.byte_order() == O::LittleEndian,
        T::FloatingPoint(f) => f.byte_order() == O::LittleEndian,
        _ => true,
    }
}

/// The kinds of spectrum image a Velox file holds besides its images: "EELS" for
/// `Data/EelsSpectrumImage`, "EDS" for `Data/SpectrumImage`.
fn emd_spectra(f: &hdf5_pure::File) -> Vec<String> {
    let any = |p: &str| f.group(p).ok().and_then(|g| g.groups().ok()).is_some_and(|g| !g.is_empty());
    [("EELS", "Data/EelsSpectrumImage"), ("EDS", "Data/SpectrumImage")].iter().filter(|(_, p)| any(p)).map(|(k, _)| k.to_string()).collect()
}

/// A dataset's bytes in row-major order, as `read_raw` gives them, with its chunks read and
/// decompressed on every core at once, each copied straight to its place: `read_raw` does them
/// one after another (a 16k image saved by the viewer took 0.53 s that way, 0.1 s this way). A
/// dataset that isn't chunked, or is one chunk, goes through `read_raw`.
pub(crate) fn read_raw_parallel(ds: &hdf5_pure::Dataset) -> Result<Vec<u8>, hdf5_pure::Error> {
    read_raw_part(ds, None)
}

/// As [`read_raw_parallel`], of the part `range` along `axis` only (`part`), as if that part
/// were the dataset: only the tiles it touches are read and unpacked. A compressed series' first
/// frame for its thumbnail was every frame unpacked (a 100-frame 2048 px float series, 1.6 GB).
pub(crate) fn read_raw_part(ds: &hdf5_pure::Dataset, part: Option<(usize, std::ops::Range<u64>)>) -> Result<Vec<u8>, hdf5_pure::Error> {
    use rayon::prelude::*;
    let full = ds.shape()?;
    let rank = full.len();
    let bad = |m: &str| hdf5_pure::Error::Format(hdf5_pure::FormatError::ChunkedReadError(m.into()));
    let part = part.filter(|(a, r)| *a < rank && r.start < r.end && r.end <= full[*a] && !(r.start == 0 && r.end == full[*a]));
    // The part's start and size along each axis.
    let (lo, shape): (Vec<u64>, Vec<u64>) = (0..rank).map(|d| match &part { Some((a, r)) if *a == d => (r.start, r.end - r.start), _ => (0, full[d]) }).unzip();
    let chunk = ds.chunk_shape()?.filter(|c| c.len() == rank && rank > 0 && c.iter().all(|v| *v > 0));
    let Some(chunk) = chunk else {
        return if part.is_some() { ds.read_raw_region(&lo, &shape) } else { ds.read_raw() };
    };
    // The tiles the part touches, along each axis.
    let first: Vec<u64> = (0..rank).map(|d| lo[d] / chunk[d]).collect();
    let grid: Vec<u64> = (0..rank).map(|d| (lo[d] + shape[d]).div_ceil(chunk[d]) - first[d]).collect();
    let tiles: u64 = grid.iter().product();
    if tiles < 2 {
        return if part.is_some() { ds.read_raw_region(&lo, &shape) } else { ds.read_raw() };
    }
    let elem = ds.element_size()? as usize;
    let total = usize::try_from(shape.iter().product::<u64>()).map_err(|_| bad("too large"))?;
    let mut out = vec![0u8; total * elem];
    // Bytes from one place in the output to the next along each axis.
    let mut stride = vec![elem; rank];
    for d in (0..rank - 1).rev() {
        stride[d] = stride[d + 1] * shape[d + 1] as usize;
    }
    struct Out(*mut u8);
    // SAFETY: each tile writes only its own part of `out`, and tiles don't overlap.
    unsafe impl Sync for Out {}
    let base = Out(out.as_mut_ptr());
    let base = &base;
    (0..tiles).into_par_iter().try_for_each(|k| -> Result<(), hdf5_pure::Error> {
        let (mut idx, mut r) = (vec![0u64; rank], k);
        for d in (0..rank).rev() {
            idx[d] = r % grid[d];
            r /= grid[d];
        }
        // The tile, cut to the part: where it starts in the dataset, and its size.
        let start: Vec<u64> = (0..rank).map(|d| ((first[d] + idx[d]) * chunk[d]).max(lo[d])).collect();
        let count: Vec<u64> = (0..rank).map(|d| (((first[d] + idx[d]) + 1) * chunk[d]).min(lo[d] + shape[d]) - start[d]).collect();
        let b = ds.read_raw_region(&start, &count)?;
        // Where it lands in the output: the part's own start taken off.
        let start: Vec<u64> = (0..rank).map(|d| start[d] - lo[d]).collect();
        let run = count[rank - 1] as usize * elem;
        let rows = count[..rank - 1].iter().product::<u64>() as usize;
        if b.len() != rows * run {
            return Err(bad(&format!("a tile of {} bytes, not {}", b.len(), rows * run)));
        }
        // Each row of the tile along the last axis, to its place.
        let mut at = vec![0u64; rank - 1];
        for row in 0..rows {
            let off: usize = (0..rank - 1).map(|d| (start[d] + at[d]) as usize * stride[d]).sum::<usize>() + start[rank - 1] as usize * elem;
            // SAFETY: off + run is inside `out` (the tile is inside the dataset), and no other tile
            // writes there.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().add(row * run), base.0.add(off), run) };
            for d in (0..rank - 1).rev() {
                at[d] += 1;
                if at[d] < count[d] {
                    break;
                }
                at[d] = 0;
            }
        }
        Ok(())
    })?;
    Ok(out)
}

pub(crate) fn open_emd(path: &Path, channel: usize) -> Result<Image, String> {
    let f = open_hdf5(path).map_err(err)?;
    let Ok(g) = f.group("Data/Image") else {
        return Err(if f.group("Data/SpectrumImage").is_ok() || f.group("Data/Spectrum").is_ok() {
            "spectrum only".into()
        } else {
            "no image in file".into()
        });
    };
    let uuids = g.groups().map_err(err)?;
    if uuids.is_empty() {
        return Err("no image in file".into());
    }
    let channel = channel.min(uuids.len() - 1);
    // Names Velox shows (iDPC, A-C, HAADF ...): display labels, keyed by the image's UUID.
    // The detector name alone is often the same for many images (all "DF-S").
    let labels = if uuids.len() > 1 { velox::labels(&f) } else { Default::default() };
    let mut found = Vec::with_capacity(uuids.len());
    let (mut scale, mut unit, mut timing) = (None, String::new(), ScanTiming::default());
    let mut facts = Facts::default();
    for (k, u) in uuids.iter().enumerate() {
        let (s, un, det, tm, kv) = emd_detector(&f, u);
        if k == channel {
            scale = s;
            unit = un;
            timing = tm;
        }
        // As the metadata reader gives them: the first image's beam energy that records one.
        facts.voltage_v = facts.voltage_v.or(kv);
        facts.detectors.extend(det.as_deref().map(str::trim).filter(|d| !d.is_empty()).map(str::to_string));
        found.push((labels.get(u.as_str()).cloned(), det));
    }
    facts.detectors.sort();
    facts.detectors.dedup();
    let channels = channel_names(found);
    let data_path = format!("Data/Image/{}/Data", uuids[channel]);
    let ds = f.dataset(&data_path).map_err(err)?;
    let shape = ds.shape().map_err(err)?;
    let side = |v: u64| usize::try_from(v).map_err(|_| format!("the file is damaged: it declares a shape of {shape:?}"));
    let (h, w, frames) = match shape.len() {
        3 => (side(shape[0])?, side(shape[1])?, side(shape[2])?),
        2 => (side(shape[0])?, side(shape[1])?, 1),
        _ => return Err(format!("unexpected shape {shape:?}")),
    };
    use hdf5_pure::DType as D;
    let px = match ds.dtype().map_err(err)? {
        D::U8 => Px::U8, D::I8 => Px::I8, D::U16 => Px::U16, D::I16 => Px::I16,
        D::U32 => Px::U32, D::I32 => Px::I32, D::F32 => Px::F32, D::F64 => Px::F64,
        D::Compound(_) => return Err("complex image".into()),
        d => return Err(format!("data type {d}")),
    };
    if !little_endian(&ds.datatype().map_err(err)?) {
        return Err("big-endian EMD data (not handled yet)".into());
    }
    // Every size below comes from the file, so each is checked before memory is asked for.
    let bytes = image_bytes(w, h, frames, px)?;
    let file_len = file_size(path)?;
    if bytes > file_len.saturating_mul(MOST_PER_FILE_BYTE) {
        return Err(too_large(w, h, frames));
    }
    // Compressed (e.g. written by HyperSpy or cropped elsewhere): decompress the whole dataset
    // once and read from memory. Slower to open, but the rest works the same.
    let compressed = !ds.filters().map_err(err)?.is_empty();
    // A compressed series: its first frame now, the rest from the file when asked for.
    let lazy = (compressed && frames > 1 && shape.len() == 3).then(|| Lazy { dataset: data_path.clone(), axis: 2 });
    let mem = if !compressed {
        None
    } else if let Some(l) = &lazy {
        Some(l.read(path, 0, 1, w, h, px.bytes())?)
    } else {
        if let Some(room) = crate::memory_room(0).filter(|r| bytes > *r) {
            return Err(format!("it needs {} of memory and {} is available", gb(bytes), gb(room)));
        }
        let m = read_raw_parallel(&ds).map_err(err)?;
        if (m.len() as u64) < bytes {
            return Err("the file holds fewer pixels than it declares".into());
        }
        Some(m)
    };
    let mut stack = None;
    let mut missing_tiles = 0;
    let in_memory = Layout::Contiguous { offset: 0, frame_stride: if lazy.is_some() { 1 } else { frames } };
    let layout = if mem.is_some() { in_memory } else { match ds.layout().map_err(err)? {
        hdf5_pure::Layout::Contiguous { address, .. } => {
            let offset = address.ok_or("no data written")?;
            if offset.checked_add(bytes).is_none_or(|end| end > file_len) {
                return Err("the file is shorter than its header says".into());
            }
            Layout::Contiguous { offset, frame_stride: frames }
        }
        hdf5_pure::Layout::Chunked { chunk_shape, .. } => {
            let chunk_side = |i: usize| chunk_shape.get(i).ok_or("the file is damaged: bad tile shape".to_string()).and_then(|v| side(*v));
            let (ch, cw) = (chunk_side(0)?, chunk_side(1)?);
            let cf = if shape.len() == 3 { chunk_side(2)? } else { 1 };
            // Each tile is read whole, so it must fit in the file.
            if image_bytes(cw, ch, cf, px)? > file_len {
                return Err("the file is damaged: a tile is larger than the file".into());
            }
            let all = ds.chunks().map_err(err)?;
            let inside = |c: &hdf5_pure::Chunk| {
                c.offset.len() >= 2 && c.offset[0] < h as u64 && c.offset[1] < w as u64 && c.offset.get(2).is_none_or(|f| *f < frames as u64)
            };
            if !all.iter().all(inside) {
                return Err("the file is damaged: a tile lies outside the image".into());
            }
            missing_tiles = h.div_ceil(ch).saturating_mul(w.div_ceil(cw)).saturating_mul(frames.div_ceil(cf)).saturating_sub(all.len());
            let cs = all
                .iter()
                .filter(|c| c.offset.len() < 3 || c.offset[2] == 0)
                .map(|c| (c.offset[0] as usize, c.offset[1] as usize, ch, cw, cf, c.address))
                .collect();
            if frames > 1 {
                stack = Some((
                    all.iter().map(|c| (c.offset[0] as usize, c.offset[1] as usize, c.offset.get(2).copied().unwrap_or(0) as usize, c.address)).collect(),
                    [ch, cw, cf],
                ));
            }
            Layout::Chunks(cs)
        }
        l => return Err(format!("layout {l:?}")),
    } };
    let file = open_pixels(path).map_err(err)?;
    let spectra = emd_spectra(&f);
    Ok(Image { w, h, frames, px, scale, unit, channels, channel, timing, missing_tiles, spectra, layout, stack, file, path: path.to_path_buf(), mem, lazy, facts: Some(facts) })
}
