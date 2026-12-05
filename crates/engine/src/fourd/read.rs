//! Reading a 4D file into memory: held binned to fit in half the free memory, with every pattern
//! packed at full size beside it when there is room ([`hold_file`]), what the bar says while it
//! goes ([`read_label`]).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::sync::atomic::AtomicBool;

use super::{Cube, Held, Microscope, reduce};
use crate::task::Stop;

/// What the bar says while a 4D file is read: binning to fit in memory said, and "Finishing" once
/// every pattern is in (it sat at 100 % saying nothing while the mean and the card started).
pub(crate) fn read_label(done: usize, total: usize, bin: usize) -> String {
    if total > 0 && done >= 2 * total {
        return "Finishing".into();
    }
    match bin {
        b if b > 1 => format!("Reading patterns, binned {b} × {b}"),
        _ => "Reading patterns".into(),
    }
}

/// Open and hold a 4D file, binned to fit in half the free main memory (on Windows not counting
/// the page file, which `memory_room` does: a 16 GB PC would otherwise hold a 17 GB scan binned
/// 2 x 2 and page). The opened file goes into `slot` as soon as it is open.
pub(crate) fn hold_file(path: &PathBuf, done: &AtomicUsize, stop: &Arc<AtomicBool>, slot: &Mutex<Option<(Arc<Cube>, Microscope)>>, live: &[AtomicU32], binned: &AtomicUsize) -> Result<(Held, Option<Held>), String> {
    let room = crate::memory_free(0).map_or(u64::MAX, |r| r / 2);
    hold_file_in(room, path, done, stop, slot, live, binned)
}

/// As [`hold_file`], holding the scan in `room` bytes.
pub(crate) fn hold_file_in(room: u64, path: &PathBuf, done: &AtomicUsize, stop: &Arc<AtomicBool>, slot: &Mutex<Option<(Arc<Cube>, Microscope)>>, live: &[AtomicU32], binned: &AtomicUsize) -> Result<(Held, Option<Held>), String> {
    // The graphics card started beside the read, so PCA and NMF don't wait for it: after the
    // read, it held up the held data by 0.5-1 s.
    std::thread::spawn(|| {
        let _ = reduce::card();
    });
    let cube = Arc::new(super::open(path)?);
    // The microscope's record beside the file is read here too, not on the window's thread, where
    // a slow share froze the window. A damaged one is no record.
    let mic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::microscope(path))).unwrap_or_default();
    *slot.lock().unwrap() = Some((cube.clone(), mic));
    // Too large to hold as it is, it is held binned for following detectors as they move, with
    // every frame packed at full size beside it for the full-size results: binned more, if need
    // be, to leave the packed frames room (from a sample packed now).
    let packed = if cube.held_size(1) > room { cube.packed_size(64) } else { None };
    let (bin, _) = cube.bin_with_full(room, packed).ok_or("Not enough memory")?;
    // Test switch: hold binned this much (a small file, to test the full-size copy beside it).
    let bin = std::env::var("STEM_4D_BIN").ok().and_then(|v| v.trim().parse().ok()).filter(|b: &usize| *b >= 1).map_or(bin, |b| b.max(bin));
    binned.store(bin, Ordering::Relaxed);
    let live = (live.len() == cube.frames()).then_some(live);
    // Binned, the same read packs every frame at full size into what is left of that room, for
    // the full-size results; if they don't fit there, those read the file again.
    let keep = room.saturating_sub(cube.held_size(bin));
    let (held, parts) = cube.hold_keeping(bin, &Stop::flag(stop.clone()), done, live, Some(keep))?;
    let full = parts.map(|p| Held::full(cube.clone(), p));
    Ok((held, full))
}
