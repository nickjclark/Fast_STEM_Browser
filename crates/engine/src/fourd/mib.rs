//! Merlin `.mib` files: the frame header, the rows found from the frames' times, and opening one.

use super::*;

/// One Merlin frame header: its size, the frame's rows and columns, and its pixel type.
pub(super) fn mib_header(h: &[u8]) -> Result<(u64, [usize; 2], Px, bool), String> {
    let text = String::from_utf8_lossy(h);
    let parts: Vec<&str> = text.split(',').collect();
    if parts.first().map(|s| s.trim()) != Some("MQ1") || parts.len() < 7 {
        return Err("not a Merlin file".into());
    }
    let num = |i: usize| parts[i].trim().parse::<usize>().map_err(|_| format!("Merlin header field {i} reads {:?}", parts[i]));
    let (size, w, h) = (num(2)? as u64, num(4)?, num(5)?);
    let px = match parts[6].trim() {
        "U08" => Px::U8,
        "U16" => Px::U16,
        "U32" => Px::U32,
        other => return Err(format!("Merlin frames of type {other} (raw frames aren't read yet)")),
    };
    let quad = parts.get(7).is_some_and(|l| l.trim().trim_end_matches('G') == "2x2");
    Ok((size, [h, w], px, quad))
}

/// The rows found in the last few MIB files opened (frames before the first row, frames per row,
/// the scan), by path, length and time of change: finding them reads every frame's header (0.2 s
/// for the 65,000 of a 17 GB file, longer on a thumbnail's few threads), and the viewer opens a
/// file for its thumbnail, its first picture and its hold. Only these numbers are kept, not the
/// file: kept open, it couldn't be deleted or renamed.
pub(super) type MibRows = ((std::path::PathBuf, u64, Option<std::time::SystemTime>), (usize, usize, [usize; 2]));
pub(super) static MIB_ROWS: std::sync::Mutex<Vec<MibRows>> = std::sync::Mutex::new(Vec::new());
pub(super) const MIB_ROWS_KEPT: usize = 8;

pub(crate) fn open_mib(path: &Path) -> Result<Cube, String> {
    // The headers through handles: a small read each (through a map, each touched a page of its
    // own: 1.8 s for the 65000 frames of a 16 GB file here, against 0.2 s).
    let data = Data::open(path)?;
    let len = data.len;
    let mut head = Vec::new();
    let (hsize, det, px, quad) = mib_header(data.bytes(0, len.min(2048), &mut head)?)?;
    // Sizes from the header, checked before anything is read with them.
    let pixels = det[0].checked_mul(det[1]).filter(|p| *p > 0 && *p <= u32::MAX as usize).ok_or("Merlin frames of no pixels, or of too many")?;
    if hsize == 0 || hsize > len {
        return Err(format!("a Merlin frame header of {hsize} bytes"));
    }
    let stride = (pixels as u64).checked_mul(px.bytes() as u64).and_then(|b| b.checked_add(hsize)).ok_or("Merlin frames too large")?;
    let n = usize::try_from(len / stride).map_err(err)?;
    if n == 0 {
        return Err("no whole frame in the file".into());
    }
    // The file as it is now: one being written is read again once it has grown.
    let key = (path.to_path_buf(), len, std::fs::metadata(path).and_then(|m| m.modified()).ok());
    let known = MIB_ROWS.lock().unwrap().iter().find(|(k, _)| *k == key).map(|(_, r)| *r);
    let (skip, row, scan) = match known {
        Some(r) => r,
        None => {
            // Each frame's time, from its header, to find the rows.
            let times: Vec<Option<f64>> = (0..n).into_par_iter().map_init(Vec::new, |buf, i| data.bytes(i as u64 * stride, hsize.min(200), buf).ok().and_then(mib_time)).collect();
            let r = match mib_rows(&times) {
                Some((skip, row)) => (skip, row, [(n - skip) / row, row - 1]),
                None => {
                    let side = (n as f64).sqrt().round() as usize;
                    (0, if side * side == n { side } else { n }, if side * side == n { [side, side] } else { [1, n] })
                }
            };
            let mut kept = MIB_ROWS.lock().unwrap();
            kept.retain(|(k, _)| k.0 != key.0);
            kept.insert(0, (key, r));
            kept.truncate(MIB_ROWS_KEPT);
            r
        }
    };
    Ok(Cube { scan, det, px, scan_step: None, det_step: None, mask: None, quad, data, frames: Frames::Strided { first: hsize, stride, big: true, skip, row } })
}

/// A Merlin frame's time of day in seconds, from its header's tenth field
/// (`2024-01-26 09:49:54.409794`).
pub(super) fn mib_time(h: &[u8]) -> Option<f64> {
    let text = std::str::from_utf8(h).ok()?;
    let t = text.split(',').nth(9)?.trim();
    let clock = t.split(' ').nth(1)?;
    let mut parts = clock.split(':');
    let (hh, mm, ss) = (parts.next()?.parse::<f64>().ok()?, parts.next()?.parse::<f64>().ok()?, parts.next()?.parse::<f64>().ok()?);
    Some(hh * 3600.0 + mm * 60.0 + ss)
}

/// The scan's rows from the frames' times: (frames before the first row, frames per row,
/// including the flyback frame that ends each row). A row ends where the time to the next frame
/// is over three times the usual; the commonest length between such gaps is the row. `None`
/// without regular gaps.
pub(super) fn mib_rows(times: &[Option<f64>]) -> Option<(usize, usize)> {
    let t: Vec<f64> = times.iter().copied().collect::<Option<Vec<f64>>>()?;
    if t.len() < 8 {
        return None;
    }
    let d: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    let mut sorted = d.clone();
    sorted.sort_by(f64::total_cmp);
    let usual = sorted[sorted.len() / 2];
    if !(usual > 0.0) {
        return None;
    }
    let gaps: Vec<usize> = d.iter().enumerate().filter(|(_, v)| **v > 3.0 * usual).map(|(i, _)| i).collect();
    if gaps.len() < 3 {
        return None;
    }
    let mut lengths: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for w in gaps.windows(2) {
        *lengths.entry(w[1] - w[0]).or_default() += 1;
    }
    let (row, count) = lengths.into_iter().max_by_key(|(len, c)| (*c, *len))?;
    if row < 2 || count < 2 {
        return None;
    }
    // The first gap followed by a regular row: rows start just after it.
    let first = gaps.windows(2).find(|w| w[1] - w[0] == row)?[0] + 1;
    (first + row <= t.len()).then_some((first, row))
}
