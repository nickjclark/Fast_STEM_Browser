//! Thumbnails: a rough one read from a few rows (instant first draft) and a full-quality one
//! (block average of every pixel, or of every few rows of a very large image), plus the on-disk
//! cache.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};

use crate::reader::Image;

/// A grey thumbnail, auto-contrasted.
#[derive(Clone)]
pub struct Thumb {
    pub w: usize,
    pub h: usize,
    pub grey: Vec<u8>,
}

/// What the browser shows about a file besides the picture.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct ThumbMeta {
    pub w: usize,
    pub h: usize,
    pub frames: usize,
    pub dtype: String,
    pub scale: Option<f64>,
    pub unit: String,
    pub channels: Vec<String>,
    /// Kinds of spectrum data the file also holds ("EELS", "EDS"). Missing from thumbnails
    /// saved before it existed, which then show none.
    #[serde(default)]
    pub spectra: Vec<String>,
    /// Not stored in the thumbnail cache: read with the image.
    #[serde(skip)]
    pub timing: crate::reader::ScanTiming,
    /// Tiles the file never wrote, whose pixels read as 0. Read with the image, like the timing.
    #[serde(skip)]
    pub missing_tiles: usize,
    /// Beam energy in volts, from the file's metadata, for the browser's filter.
    #[serde(default)]
    pub voltage_v: Option<f64>,
    /// The detectors the file names, for the browser's filter.
    #[serde(default)]
    pub detectors: Vec<String>,
    /// The two above have been read. Thumbnails saved before they existed haven't.
    #[serde(default)]
    pub facts: bool,
}

impl ThumbMeta {
    pub fn of(im: &Image) -> Self {
        ThumbMeta {
            w: im.w,
            h: im.h,
            frames: im.frames,
            dtype: im.px.name().into(),
            scale: im.scale,
            unit: im.unit.clone(),
            channels: im.channels.clone(),
            spectra: im.spectra.clone(),
            timing: im.timing.clone(),
            missing_tiles: im.missing_tiles,
            voltage_v: None,
            detectors: Vec::new(),
            facts: false,
        }
    }

    /// With the beam energy and detectors: from `im` if opening it read them, otherwise from the
    /// file's metadata (a second read of it: as long as the thumbnail itself for a Velox file of
    /// several channels).
    pub fn with_facts_of(mut self, im: &Image, path: &Path) -> Self {
        match &im.facts {
            Some(f) => {
                self.voltage_v = f.voltage_v;
                self.detectors = f.detectors.clone();
                self.facts = true;
                self
            }
            None => self.with_facts(path),
        }
    }

    /// With the beam energy and detectors read from the file's metadata.
    pub fn with_facts(mut self, path: &Path) -> Self {
        if let Ok(m) = crate::metadata::read(path) {
            self.voltage_v = m.voltage_v.filter(|v| *v > 0.0);
            let mut d: Vec<String> = m.images.iter().filter_map(|i| i.detector.clone()).filter(|d| !d.is_empty()).collect();
            d.sort();
            d.dedup();
            self.detectors = d;
        }
        self.facts = true;
        self
    }
}

/// Grey levels from the 0.5 and 99.5 percentiles.
fn to_grey(v: &[f32], w: usize, h: usize) -> Thumb {
    let mut s: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    let (lo, hi) = if s.is_empty() {
        (0.0, 1.0)
    } else {
        let n = s.len();
        let a = (n as f64 * 0.005) as usize;
        let b = ((n as f64 * 0.995) as usize).min(n - 1);
        let lo = *s.select_nth_unstable_by(a, |p, q| p.total_cmp(q)).1;
        let hi = *s.select_nth_unstable_by(b, |p, q| p.total_cmp(q)).1;
        (lo, if hi > lo { hi } else { crate::layers::engine::flat_top(lo) })
    };
    let grey = v.iter().map(|&x| (((x - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
    Thumb { w, h, grey }
}

fn step_for(im: &Image, size: usize) -> usize {
    im.w.max(im.h).div_ceil(size).max(1)
}

/// First draft: two rows per block of `step` rows (at 1/4 and 3/4), each averaged over
/// `step`-wide blocks along the row. Reads about 2/step of the image; less moire than one
/// row per block, still not the real thing.
pub fn rough(im: &Image, size: usize) -> Result<Thumb, String> {
    let s = step_for(im, size);
    let (tw, th) = ((im.w / s).max(1), (im.h / s).max(1));
    let picks: Vec<usize> = if s >= 4 { vec![s / 4, (3 * s) / 4] } else { vec![s / 2] };
    let mut row = vec![0f32; im.w];
    let mut buf = Vec::new();
    let mut out = vec![0f32; tw * th];
    for ty in 0..th {
        for &dy in &picks {
            let y = (ty * s + dy).min(im.h - 1);
            im.row(y, &mut row, &mut buf)?;
            let o = &mut out[ty * tw..(ty + 1) * tw];
            for (tx, v) in o.iter_mut().enumerate() {
                let blk = &row[tx * s..(tx * s + s).min(im.w)];
                *v += blk.iter().sum::<f32>() / blk.len() as f32;
            }
        }
    }
    Ok(to_grey(&out, tw, th))
}

/// File data a final thumbnail reads at most, about: a larger image is read every few rows.
const FULL_READ: usize = 64 << 20;

/// Full quality: `step` x `step` block average of frame 0. Every pixel up to 64 MB of file data;
/// above that, every k-th row (all of its pixels), at least two rows in each block: a 16384 px
/// image of 16-bit values (512 MB) reads every 8th row, 8 rows in each 64-row block.
pub fn full(im: &Image, size: usize) -> Result<Thumb, String> {
    let bytes = im.w.saturating_mul(im.h).saturating_mul(im.px.bytes());
    let every = bytes.div_ceil(FULL_READ).clamp(1, (step_for(im, size) / 2).max(1));
    full_every(im, size, every)
}

/// As [`full`], from rows `every / 2`, `every / 2 + every`, ... only: each read on its own, the
/// thumbnail's rows on every core.
pub fn full_every(im: &Image, size: usize, every: usize) -> Result<Thumb, String> {
    use rayon::prelude::*;
    if every <= 1 {
        return full_all(im, size);
    }
    let s = step_for(im, size);
    let (tw, th) = ((im.w / s).max(1), (im.h / s).max(1));
    let (w, xmax) = (im.w, (tw * s).min(im.w));
    let mut out = vec![0f32; tw * th];
    out.par_chunks_mut(tw).enumerate().try_for_each_init(
        || (vec![0f32; w], Vec::new()),
        |(row, buf), (ty, o)| {
            let rows = (ty * s..((ty + 1) * s).min(im.h)).filter(|y| y % every == every / 2);
            let mut n = 0;
            for y in rows {
                im.row(y, row, buf)?;
                for (blk, v) in row[..xmax].chunks(s).zip(o.iter_mut()) {
                    *v += blk.iter().sum::<f32>();
                }
                n += 1;
            }
            // Blocks of a row of the thumbnail can hold one row more or less than the others.
            let k = 1.0 / n.max(1) as f32;
            o.iter_mut().for_each(|v| *v *= k);
            Ok::<(), String>(())
        },
    )?;
    Ok(to_grey(&out, tw, th))
}

/// Every pixel of frame 0, streamed.
fn full_all(im: &Image, size: usize) -> Result<Thumb, String> {
    let s = step_for(im, size);
    let (tw, th) = ((im.w / s).max(1), (im.h / s).max(1));
    let mut out = vec![0f32; tw * th];
    let (w, ymax, xmax) = (im.w, (th * s).min(im.h), (tw * s).min(im.w));
    // Streamed: no full-size copy of the image, so many threads can run at once.
    im.for_rows(|y0, rows| {
        for (r, row) in rows.chunks_exact(w).enumerate() {
            let y = y0 + r;
            if y >= ymax {
                break;
            }
            let o = &mut out[(y / s).min(th - 1) * tw..][..tw];
            for (blk, v) in row[..xmax].chunks(s).zip(o.iter_mut()) {
                *v += blk.iter().sum::<f32>();
            }
        }
    })?;
    Ok(to_grey(&out, tw, th))
}

// ---------------------------------------------------------------- cache

/// FNV-1a: stable across builds (unlike std's hasher), so cache file names stay valid.
pub fn fnv(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for p in parts {
        for b in *p {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Part of every saved thumbnail's name: a new one makes every thumbnail again. v2 (29 Nov): those
/// saved before stacks had their units showed "no unit".
const CACHE_VERSION: &[u8] = b"thumb-v2";

/// The most the saved thumbnails take on disk; past it the least recently used go first. They
/// were never trimmed.
const DISK_BYTES: u64 = 2 << 30;

/// Most memory for thumbnails kept for the session when they aren't being saved to disk.
const MEM_BYTES: usize = 256 << 20;

/// Remove saved thumbnails, least recently used first, until those left take at most `most`
/// bytes. A thumbnail read is used: its file's time is the last write (or read where the system
/// keeps it), which is close enough for this.
fn trim(dir: &Path, most: u64) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "thumb"))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((m.accessed().or_else(|_| m.modified()).ok()?, m.len(), e.path()))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    if total <= most {
        return;
    }
    files.sort_by_key(|f| f.0);
    for (_, len, path) in files {
        if total <= most {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

#[derive(Default)]
struct Mem {
    map: HashMap<(u64, usize), (Thumb, ThumbMeta)>,
    order: VecDeque<(u64, usize)>,
    bytes: usize,
}

/// Finished thumbnails: in a folder if one is set, otherwise in memory for this session.
pub struct Cache {
    dir: RwLock<Option<PathBuf>>,
    mem: Mutex<Mem>,
    pub size: usize,
}

impl Cache {
    /// Saves thumbnails in `dir`, creating it.
    pub fn new(dir: PathBuf, size: usize) -> Self {
        let _ = fs::create_dir_all(&dir);
        let d = dir.clone();
        std::thread::Builder::new()
            .name("thumb cache trim".into())
            .spawn(move || {
                crate::background_priority(2);
                trim(&d, DISK_BYTES);
            })
            .ok();
        Cache { dir: RwLock::new(Some(dir)), mem: Mutex::default(), size }
    }

    /// Writes nothing to disk.
    pub fn in_memory(size: usize) -> Self {
        Cache { dir: RwLock::new(None), mem: Mutex::default(), size }
    }

    /// Start or stop saving to a folder. Waits for a write in progress, so once this returns
    /// nothing more is written to the old folder.
    pub fn set_dir(&self, dir: Option<PathBuf>) {
        *self.dir.write().unwrap() = dir;
    }

    fn file(&self, dir: &Path, key: u64, channel: usize) -> PathBuf {
        let k = fnv(&[CACHE_VERSION, &key.to_le_bytes(), &(self.size as u64).to_le_bytes(), &(channel as u64).to_le_bytes()]);
        dir.join(format!("{k:016x}.thumb"))
    }

    pub fn read(&self, key: u64, channel: usize) -> Option<(Thumb, ThumbMeta)> {
        let on_disk = self.dir.read().unwrap().as_ref().and_then(|d| self.read_file(d, key, channel));
        on_disk.or_else(|| self.mem.lock().unwrap().map.get(&(key, channel)).cloned())
    }

    fn read_file(&self, dir: &Path, key: u64, channel: usize) -> Option<(Thumb, ThumbMeta)> {
        let b = fs::read(self.file(dir, key, channel)).ok()?;
        let u = |o: usize| -> Option<usize> { Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?) as usize) };
        let jl = u(0)?;
        let meta: ThumbMeta = serde_json::from_slice(b.get(4..4 + jl)?).ok()?;
        let (w, h) = (u(4 + jl)?, u(8 + jl)?);
        let grey = b.get(12 + jl..12 + jl + w * h)?.to_vec();
        Some((Thumb { w, h, grey }, meta))
    }

    pub fn write(&self, key: u64, channel: usize, t: &Thumb, meta: &ThumbMeta) {
        let dir = self.dir.read().unwrap();
        match dir.as_ref() {
            Some(d) => self.write_file(d, key, channel, t, meta),
            None => self.keep(key, channel, t, meta),
        }
    }

    fn keep(&self, key: u64, channel: usize, t: &Thumb, meta: &ThumbMeta) {
        let mut m = self.mem.lock().unwrap();
        let id = (key, channel);
        if let Some((old, _)) = m.map.insert(id, (t.clone(), meta.clone())) {
            m.bytes -= old.grey.len();
        } else {
            m.order.push_back(id);
        }
        m.bytes += t.grey.len();
        while m.bytes > MEM_BYTES {
            let Some(oldest) = m.order.pop_front() else { break };
            if let Some((old, _)) = m.map.remove(&oldest) {
                m.bytes -= old.grey.len();
            }
        }
    }

    fn write_file(&self, dir: &Path, key: u64, channel: usize, t: &Thumb, meta: &ThumbMeta) {
        let j = serde_json::to_vec(meta).unwrap_or_default();
        let mut b = Vec::with_capacity(12 + j.len() + t.grey.len());
        b.extend_from_slice(&(j.len() as u32).to_le_bytes());
        b.extend_from_slice(&j);
        b.extend_from_slice(&(t.w as u32).to_le_bytes());
        b.extend_from_slice(&(t.h as u32).to_le_bytes());
        b.extend_from_slice(&t.grey);
        // Write then rename, so a half-written file is never read as a thumbnail.
        let f = self.file(dir, key, channel);
        let tmp = f.with_extension("tmp");
        if fs::write(&tmp, b).is_ok() {
            let _ = fs::rename(tmp, f);
        }
    }

    /// Deletes this viewer's thumbnails from `dir`, and nothing else: not other files, not
    /// sub-folders, not the folder. Returns how many could not be deleted.
    pub fn clear(dir: &Path) -> usize {
        let Ok(rd) = fs::read_dir(dir) else { return 0 };
        rd.flatten().filter(|e| is_thumb_file(&e.path())).filter(|e| fs::remove_file(e.path()).is_err()).count()
    }
}

/// A file this viewer wrote to its cache: a plain file named with a 16-digit lower-case hex key,
/// ending `.thumb`, or `.tmp` while being written.
pub fn is_thumb_file(p: &Path) -> bool {
    let ext_ok = matches!(p.extension().and_then(|e| e.to_str()), Some("thumb" | "tmp"));
    let name_ok = p.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    ext_ok && name_ok && fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_file())
}

#[cfg(test)]
mod trim_tests {
    use super::trim;

    #[test]
    fn saved_thumbnails_are_trimmed_oldest_first_to_the_limit() {
        let d = std::env::temp_dir().join(format!("stem_thumb_trim_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for i in 0..4 {
            std::fs::write(d.join(format!("{i}.thumb")), vec![0u8; 1000]).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(30));
        }
        std::fs::write(d.join("other.txt"), b"kept").unwrap();
        trim(&d, 2500);
        let mut left: Vec<String> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, ["2.thumb", "3.thumb", "other.txt"]);
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_final_thumbnail_from_every_few_rows_is_close_to_one_from_every_pixel() {
        // A lattice, a slope and noise, 2048 px, in blocks as wide as a real use's: 64 px with
        // every 8th row (a 16384 px image of 16-bit values), 32 px with every 2nd or 4th (8192 px
        // of 16 or 32-bit values).
        let n = 2048;
        let mut seed = 1u32;
        let img: Vec<f32> = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as f32, (i / n) as f32);
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                1000.0 + 300.0 * ((x * 0.71).sin() * (y * 0.53).cos()) + 0.2 * x + 0.1 * y + 200.0 * noise
            })
            .collect();
        let d = std::env::temp_dir().join(format!("stem_thumb_rows_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("a.npy");
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        let mut head = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({n}, {n}), }}");
        while (10 + head.len() + 1) % 64 != 0 {
            head.push(' ');
        }
        head.push('\n');
        b.extend((head.len() as u16).to_le_bytes());
        b.extend(head.as_bytes());
        b.extend(img.iter().flat_map(|v| v.to_le_bytes()));
        std::fs::write(&p, b).unwrap();
        let im = crate::reader::open(&p, 0).unwrap();
        for (size, every) in [(32, 8), (64, 2), (64, 4)] {
            let all = full_every(&im, size, 1).unwrap();
            let some = full_every(&im, size, every).unwrap();
            assert_eq!((some.w, some.h), (all.w, all.h));
            let diff: Vec<i32> = all.grey.iter().zip(&some.grey).map(|(a, b)| (*a as i32 - *b as i32).abs()).collect();
            let mean = diff.iter().sum::<i32>() as f64 / diff.len() as f64;
            let max = *diff.iter().max().unwrap();
            // Of 255 grey levels: measured mean 1.1, 0.7 and 1.2, largest 5, 4 and 6.
            assert!(mean < 2.0 && max <= 10, "{size} px, every {every} rows: mean difference {mean:.2}, largest {max}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn clearing_deletes_only_the_viewers_own_thumbnails() {
        let d = std::env::temp_dir().join(format!("stem_clear_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(d.join("results")).unwrap();
        fs::create_dir_all(d.join("0123456789abcdef.thumb")).unwrap();
        let own = ["0123456789abcdef.thumb", "fedcba9876543210.tmp"];
        let others = ["notes.txt", "data.thumb", "report.tmp", "0123456789abcde.thumb", "results/0123456789abcdef.thumb"];
        fs::write(d.join(own[1]), b"x").unwrap();
        fs::write(d.join("1123456789abcdef.thumb"), b"x").unwrap();
        for f in others {
            fs::write(d.join(f), b"keep").unwrap();
        }
        let _ = Cache::clear(&d);
        assert!(d.is_dir(), "the folder itself stays");
        assert!(!is_thumb_file(&d.join("0123456789ABCDEF.thumb")), "the viewer writes lower-case names");
        for f in others {
            assert!(d.join(f).is_file(), "{f} was deleted");
        }
        assert!(d.join(own[0]).is_dir(), "a folder with a thumbnail's name is not a thumbnail");
        assert!(!d.join(own[1]).exists() && !d.join("1123456789abcdef.thumb").exists(), "own thumbnails should go");
        let _ = fs::remove_dir_all(&d);
    }
}
