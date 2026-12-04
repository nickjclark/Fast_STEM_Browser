//! Full images for the main view, read in the background, with read-ahead: while one image
//! is shown, the next and previous ones are read into memory, so flicking shows them at once.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use rayon::prelude::*;

use crate::reader;
use crate::thumb::ThumbMeta;

#[derive(Clone)]
pub struct Loaded {
    pub key: u64,
    pub channel: usize,
    pub path: PathBuf,
    pub meta: ThumbMeta,
    /// `nframes` frames, one after another.
    pub data: Arc<Vec<f32>>,
    pub nframes: usize,
    /// For images 6000 px or more across: every frame box-averaged 4 x 4 (more above 32k px,
    /// `small_factor`), used when zoomed
    /// far out so the GPU averages enough pixels to avoid false patterns.
    pub small: Vec<f32>,
    pub small_wh: (usize, usize),
    /// False when only the first frame of a series was read (read-ahead); the full series is
    /// read when the file is the one shown.
    pub complete: bool,
    /// Read because it is the image shown (not read-ahead): copy it to the GPU at full speed.
    pub shown_now: bool,
    /// Sorted sample of the pixel values (at most 2^18), for instant percentile contrast.
    pub sorted: Vec<f32>,
    /// 256-bin histogram between the 0.05 and 99.95 percentiles.
    pub hist: Vec<u32>,
    pub hist_range: (f32, f32),
    pub read_ms: f64,
    pub stats_ms: f64,
    /// 0 for a file's own pixels. A 4D-STEM file's image changes with its virtual detector:
    /// each new one has a new version, so nothing takes it for the one before.
    pub version: u64,
}

impl Loaded {
    /// The same image with a pixel size set by hand, in nm. Its version changes with it, so that
    /// nothing worked out with the file's own pixel size is taken for it.
    pub fn with_pixel_size(&self, nm: f64) -> Loaded {
        let mut l = self.clone();
        l.meta.scale = Some(nm);
        l.meta.unit = "nm".into();
        l.version = self.version ^ (1u64 << 41) ^ nm.to_bits().rotate_left(17);
        l
    }

    pub fn percentile(&self, p: f64) -> f32 {
        crate::contrast::percentile(&self.sorted, p)
    }
    pub fn bytes(&self) -> usize {
        self.data.len() * 4
    }
}

/// key, channel, path, and whether to read all frames of a series (only for the image shown).
pub type Req = (u64, usize, PathBuf, bool);

/// Most memory a series may take (as float32); longer series show their first frames only.
pub const MAX_SERIES_BYTES: usize = 2 << 30;

struct State {
    want: Vec<Req>,
    have: HashMap<(u64, usize), Result<Arc<Loaded>, String>>,
    inflight: HashSet<(u64, usize)>,
    /// Read, then dropped at once to keep within the budget: not read again until the list of
    /// images wanted changes. Read again, it would be dropped again, without end (a folder of
    /// 1 GB images at the budget's edge was read over and over).
    no_room: HashSet<(u64, usize)>,
    /// The series being read whole: (key, channel, frames read, frames to read).
    reading: Option<(u64, usize, usize, usize)>,
    stop: bool,
}

struct Shared {
    m: Mutex<State>,
    cv: Condvar,
    budget: usize,
    wake: Box<dyn Fn() + Send + Sync>,
    /// Called on the loading thread with each new image (e.g. to copy it to the GPU there).
    hook: Mutex<Option<Box<dyn Fn(&Arc<Loaded>) + Send + Sync>>>,
}

pub struct Loader {
    sh: Arc<Shared>,
}

impl Loader {
    /// `budget`: bytes of images to keep in memory.
    pub fn new(threads: usize, budget: usize, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let sh = Arc::new(Shared {
            m: Mutex::new(State { want: vec![], have: HashMap::new(), inflight: HashSet::new(), no_room: HashSet::new(), reading: None, stop: false }),
            cv: Condvar::new(),
            budget,
            wake,
            hook: Mutex::new(None),
        });
        for i in 0..threads.max(1) {
            let sh = sh.clone();
            std::thread::Builder::new().name(format!("load{i}")).spawn(move || worker(sh)).unwrap();
        }
        Loader { sh }
    }

    /// The image to show first, then the ones to read ahead, most likely first.
    pub fn want(&self, list: Vec<Req>) {
        let mut s = self.sh.m.lock().unwrap();
        s.want = list;
        s.no_room.clear();
        evict(&mut s, self.sh.budget);
        drop(s);
        self.sh.cv.notify_all();
    }

    pub fn get(&self, key: u64, channel: usize) -> Option<Result<Arc<Loaded>, String>> {
        self.sh.m.lock().unwrap().have.get(&(key, channel)).cloned()
    }

    pub fn set_hook(&self, f: Box<dyn Fn(&Arc<Loaded>) + Send + Sync>) {
        *self.sh.hook.lock().unwrap() = Some(f);
    }

    /// A series being read whole: (key, channel, frames read, frames to read).
    pub fn reading(&self) -> Option<(u64, usize, usize, usize)> {
        self.sh.m.lock().unwrap().reading
    }

    /// Drop every channel of this file from memory, so the next request reads it again (the
    /// dev build's timing of an image not read ahead).
    pub fn forget(&self, key: u64) {
        self.sh.m.lock().unwrap().have.retain(|k, _| k.0 != key);
    }

    /// Nothing being read and nothing left to read (the tests wait for this).
    #[cfg(test)]
    fn idle(&self) -> bool {
        let s = self.sh.m.lock().unwrap();
        s.inflight.is_empty() && next_wanted(&s).is_none()
    }

    /// Images currently held in memory.
    pub fn held(&self) -> Vec<(u64, usize)> {
        self.sh.m.lock().unwrap().have.keys().copied().collect()
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.sh.m.lock().unwrap().stop = true;
        self.sh.cv.notify_all();
    }
}

/// Drop images not wanted any more, furthest-down-the-list first, until under budget.
fn evict(s: &mut State, budget: usize) {
    let rank: HashMap<(u64, usize), usize> = s.want.iter().enumerate().map(|(i, r)| ((r.0, r.1), i)).collect();
    let total = |s: &State| s.have.values().map(|r| r.as_ref().map_or(0, |l| l.bytes())).sum::<usize>();
    while total(s) > budget {
        let Some(k) = s.have.keys().copied().max_by_key(|k| rank.get(k).copied().unwrap_or(usize::MAX)) else { break };
        if rank.get(&k) == Some(&0) {
            break; // never drop the one being shown
        }
        s.have.remove(&k);
    }
}

/// Said by a read given up because its image is no longer wanted.
const NOT_WANTED: &str = "no longer wanted";

/// One channel of a file, every frame that fits (as `load` reads the image shown), outside the
/// reader's cache: for Batch.
pub fn read_file(path: &Path, channel: usize) -> Result<Loaded, String> {
    load(0, channel, path.to_path_buf(), true, false, &|_, _| true)
}

/// The channel of a file called `name` (as the reader names its images), else its first: so
/// that work set up on one file's HAADF image runs on the HAADF image of the others.
pub fn channel_named(path: &Path, name: Option<&str>) -> usize {
    let Some(name) = name else { return 0 };
    reader::open(path, 0).ok().and_then(|im| im.channels.iter().position(|c| c == name)).unwrap_or(0)
}

/// Read `all` frames of a series (as many as fit in `MAX_SERIES_BYTES`) or only the first.
/// `progress` hears the frames read so far and of how many, and says whether to go on: a series
/// is read in pieces, and given up once it isn't wanted (a read couldn't be stopped).
fn load(key: u64, channel: usize, path: PathBuf, all: bool, shown: bool, progress: &dyn Fn(usize, usize) -> bool) -> Result<Loaded, String> {
    let t = Instant::now();
    let im = reader::open(&path, channel)?;
    let plane = (im.w * im.h * 4).max(1);
    let nframes = if all { im.frames.min((MAX_SERIES_BYTES / plane).max(1)) } else { 1 };
    let data = if nframes <= 1 {
        im.frames_up_to(nframes)?
    } else {
        // At most 16 pieces: Velox interleaves frames, so each piece reads across the whole file.
        let piece = nframes.div_ceil(16).max((64 << 20) / plane).max(1);
        // Each piece read straight into its place (it was read into one of its own, then copied).
        let px = im.w * im.h;
        let mut d = vec![0f32; nframes * px];
        let mut at = 0;
        while at < nframes {
            if !progress(at, nframes) {
                return Err(NOT_WANTED.into());
            }
            let n = piece.min(nframes - at);
            im.frames_into(at, n, &mut d[at * px..(at + n) * px])?;
            at += n;
        }
        progress(nframes, nframes);
        d
    };
    let complete = all || im.frames == 1;
    let read_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut l = loaded_from(key, channel, path, ThumbMeta::of(&im), data, nframes, 0);
    l.complete = complete;
    l.shown_now = shown;
    l.read_ms = read_ms;
    Ok(l)
}

/// An image from pixels already in memory, `nframes` frames of `meta.w` x `meta.h`, with its
/// statistics worked out.
pub fn loaded_from(key: u64, channel: usize, path: PathBuf, meta: ThumbMeta, data: Vec<f32>, nframes: usize, version: u64) -> Loaded {
    let (w, h) = (meta.w, meta.h);
    let t = Instant::now();
    let (sorted, hist, (lo, hi)) = crate::contrast::display_stats(&data, 1 << 18);
    let stats_ms = t.elapsed().as_secs_f64() * 1e3;
    let (small, small_wh) = shrink4(&data, w, h, nframes);
    Loaded { key, channel, path, meta, data: Arc::new(data), nframes, complete: true, shown_now: true, small, small_wh, sorted, hist, hist_range: (lo, hi), read_ms: 0.0, stats_ms, version }
}

/// The most pixels across a shrunk copy may have: every graphics card takes 8192.
const SMALL_SIDE: usize = 8192;

/// How many times a shrunk copy of a `w` x `h` image is smaller each way: 4, or more for an image
/// whose 4 x 4 copy would be over `SMALL_SIDE` (above 32,768 px), which had none and showed false
/// patterns zoomed out.
pub fn small_factor(w: usize, h: usize) -> usize {
    [4, 8, 16, 32].into_iter().find(|k| w.max(h).div_ceil(*k) <= SMALL_SIDE).unwrap_or(64)
}

/// A box average of every frame, `small_factor` pixels each way, for images 6000 px or more
/// across (else empty).
pub fn shrink4(data: &[f32], w: usize, h: usize, nframes: usize) -> (Vec<f32>, (usize, usize)) {
    if w.max(h) < 6000 {
        return (Vec::new(), (0, 0));
    }
    let k = small_factor(w, h);
    let (sw, sh) = (w.div_ceil(k), h.div_ceil(k));
    let mut out = vec![0f32; sw * sh * nframes];
    // One row of the shrunk copy at a time, on all cores: this also runs on the window's thread.
    out.par_chunks_mut(sw).enumerate().for_each(|(j, dst)| {
        let (f, row) = (j / sh, j % sh);
        let src = &data[f * w * h..(f + 1) * w * h];
        let mut cnt = vec![0u16; sw];
        for y in row * k..((row + 1) * k).min(h) {
            // `k` pixels at a time, added in the same order: a division for every pixel took
            // 43 ms at 16k, this 7.
            for ((d, c), run) in dst.iter_mut().zip(cnt.iter_mut()).zip(src[y * w..(y + 1) * w].chunks(k)) {
                for v in run {
                    *d += *v;
                }
                *c += run.len() as u16;
            }
        }
        for (d, c) in dst.iter_mut().zip(cnt) {
            *d /= c.max(1) as f32;
        }
    });
    (out, (sw, sh))
}

/// The first image wanted that is neither held, being read, nor given up for lack of room.
/// Not read yet, or only its first frame was read and the whole series is wanted now.
fn next_wanted(s: &State) -> Option<Req> {
    s.want
        .iter()
        .find(|r| {
            !s.inflight.contains(&(r.0, r.1))
                && !s.no_room.contains(&(r.0, r.1))
                && match s.have.get(&(r.0, r.1)) {
                    None => true,
                    Some(Ok(l)) => r.3 && !l.complete,
                    Some(Err(_)) => false,
                }
        })
        .cloned()
}

fn worker(sh: Arc<Shared>) {
    crate::background_priority(1);
    loop {
        let (key, ch, path, all, shown) = {
            let mut s = sh.m.lock().unwrap();
            loop {
                if s.stop {
                    return;
                }
                // Not read yet, or only its first frame was read and the whole series is wanted now.
                let next = next_wanted(&s);
                if let Some(r) = next {
                    s.inflight.insert((r.0, r.1));
                    // A series to show that isn't held at all: its first frame first, so that it
                    // is on screen at once, then the rest (it showed only "Reading…" until every
                    // frame was read).
                    let first = r.3 && !s.have.contains_key(&(r.0, r.1));
                    break (r.0, r.1, r.2, r.3 && !first, r.3);
                }
                s = sh.cv.wait(s).unwrap();
            }
        };
        let progress = |done: usize, of: usize| {
            let mut s = sh.m.lock().unwrap();
            s.reading = Some((key, ch, done, of));
            let wanted = !s.stop && s.want.iter().any(|w| w.0 == key && w.1 == ch);
            drop(s);
            (sh.wake)();
            wanted
        };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| load(key, ch, path, all, shown, &progress)))
            .unwrap_or_else(|_| Err("unreadable (reader crashed)".into()))
            .map(Arc::new);
        sh.m.lock().unwrap().reading = None;
        // Given up as no longer wanted: nothing to keep.
        if r.as_ref().is_err_and(|e| e == NOT_WANTED) {
            sh.m.lock().unwrap().inflight.remove(&(key, ch));
            continue;
        }
        let kept = {
            let mut s = sh.m.lock().unwrap();
            s.inflight.remove(&(key, ch));
            // Still wanted? Otherwise it was stale: drop it.
            if s.want.iter().any(|w| w.0 == key && w.1 == ch) {
                s.have.insert((key, ch), r.clone());
                evict(&mut s, sh.budget);
                if !s.have.contains_key(&(key, ch)) {
                    s.no_room.insert((key, ch));
                }
                true
            } else {
                false
            }
        };
        // Tell the hook (after it is in `have`, so anything checking what is held sees it).
        if let (true, Ok(l)) = (kept, &r) {
            if let Some(h) = sh.hook.lock().unwrap().as_ref() {
                h(l);
            }
        }
        (sh.wake)();
    }
}

#[cfg(test)]
mod read_ahead_tests {
    use super::Loader;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// An uncompressed 8-bit TIFF of `side` x `side` px.
    fn tiff(path: &Path, side: u32) {
        let entry = |tag: u16, kind: u16, value: u32| -> Vec<u8> { [tag.to_le_bytes().to_vec(), kind.to_le_bytes().to_vec(), 1u32.to_le_bytes().to_vec(), value.to_le_bytes().to_vec()].concat() };
        let (n, short, long) = (8u16, 3u16, 4u16);
        let data_at = 8 + 2 + 12 * n as u32 + 4;
        let mut b: Vec<u8> = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        b.extend(n.to_le_bytes());
        for e in [entry(256, long, side), entry(257, long, side), entry(258, short, 8), entry(259, short, 1), entry(262, short, 1), entry(273, long, data_at), entry(278, long, side), entry(279, long, side * side)] {
            b.extend(e);
        }
        b.extend(0u32.to_le_bytes());
        b.extend((0..side * side).map(|i| (i % 251) as u8));
        std::fs::write(path, b).unwrap();
    }

    /// An uncompressed 8-bit TIFF of `pages` pages of `side` x `side` px.
    fn tiff_pages(path: &Path, side: u32, pages: u32) {
        let entry = |tag: u16, kind: u16, value: u32| -> Vec<u8> { [tag.to_le_bytes().to_vec(), kind.to_le_bytes().to_vec(), 1u32.to_le_bytes().to_vec(), value.to_le_bytes().to_vec()].concat() };
        let (n, short, long) = (8u16, 3u16, 4u16);
        let ifd_len = 2 + 12 * n as u32 + 4;
        let page_len = ifd_len + side * side;
        let mut b: Vec<u8> = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        for k in 0..pages {
            let at = 8 + k * page_len;
            b.extend(n.to_le_bytes());
            for e in [entry(256, long, side), entry(257, long, side), entry(258, short, 8), entry(259, short, 1), entry(262, short, 1), entry(273, long, at + ifd_len), entry(278, long, side), entry(279, long, side * side)] {
                b.extend(e);
            }
            let next = if k + 1 < pages { at + page_len } else { 0 };
            b.extend(next.to_le_bytes());
            b.extend((0..side * side).map(|i| ((i + k * 7) % 251) as u8));
        }
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn a_series_shown_comes_first_frame_first_then_whole() {
        let dir = std::env::temp_dir().join(format!("stem_series_first_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("series.tif");
        tiff_pages(&p, 32, 6);
        let loader = Loader::new(1, 1 << 30, Box::new(|| {}));
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let s2 = seen.clone();
        loader.set_hook(Box::new(move |l| s2.lock().unwrap().push((l.nframes, l.complete, l.shown_now))));
        loader.want(vec![(1, 0, p.clone(), true)]);
        let t = Instant::now();
        while seen.lock().unwrap().len() < 2 && t.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(*seen.lock().unwrap(), [(1, false, true), (6, true, true)]);
        drop(loader);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_image_dropped_for_room_as_soon_as_it_is_read_is_not_read_again() {
        let dir = std::env::temp_dir().join(format!("stem_read_ahead_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let side = 64;
        let paths: Vec<_> = (0..5).map(|i| dir.join(format!("im{i}.tif"))).collect();
        paths.iter().for_each(|p| tiff(p, side));
        // Room for three of the five.
        let one = (side * side * 4) as usize;
        let loader = Loader::new(1, 3 * one, Box::new(|| {}));
        let reads = Arc::new(AtomicUsize::new(0));
        let r = reads.clone();
        loader.set_hook(Box::new(move |_| {
            r.fetch_add(1, Ordering::SeqCst);
        }));
        loader.want(paths.iter().enumerate().map(|(i, p)| (i as u64 + 1, 0, p.clone(), i == 0)).collect());
        // Wait until the loader has nothing left to read (a read again would keep it busy).
        let t = Instant::now();
        while !loader.idle() && t.elapsed() < Duration::from_secs(120) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(loader.idle());
        assert_eq!(reads.load(Ordering::SeqCst), 5, "each image read once");
        assert!(loader.reading().is_none());
        assert_eq!(loader.held().len(), 3);
        drop(loader);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod shrink_tests {
    use super::shrink4;

    /// The same sum, one pixel at a time.
    fn plain(data: &[f32], w: usize, h: usize, nframes: usize) -> Vec<f32> {
        let (sw, sh) = (w.div_ceil(4), h.div_ceil(4));
        let mut out = vec![0f32; sw * sh * nframes];
        for f in 0..nframes {
            let mut cnt = vec![0u8; sw * sh];
            for y in 0..h {
                for x in 0..w {
                    let i = f * sw * sh + (y / 4) * sw + x / 4;
                    out[i] += data[(f * h + y) * w + x];
                    cnt[(y / 4) * sw + x / 4] += 1;
                }
            }
            for (d, c) in out[f * sw * sh..(f + 1) * sw * sh].iter_mut().zip(cnt) {
                *d /= c.max(1) as f32;
            }
        }
        out
    }

    #[test]
    fn the_shrunk_copy_is_exact_for_any_size_and_frame_count() {
        for (w, h, n) in [(6000, 9, 1), (6001, 7, 2), (6003, 13, 3), (5, 6002, 2)] {
            let data: Vec<f32> = (0..w * h * n).map(|i| ((i * 2654435761) % 65536) as f32 / 7.0).collect();
            let (out, (sw, sh)) = shrink4(&data, w, h, n);
            assert_eq!((sw, sh), (w.div_ceil(4), h.div_ceil(4)));
            assert_eq!(out, plain(&data, w, h, n), "{w} x {h} x {n}");
        }
        assert_eq!(shrink4(&[1.0; 16], 4, 4, 1).1, (0, 0));
    }

    #[test]
    fn a_shrunk_copy_always_fits_the_graphics_card() {
        use super::small_factor;
        assert_eq!(small_factor(16384, 16384), 4);
        assert_eq!(small_factor(32768, 100), 4);
        assert_eq!(small_factor(40000, 100), 8);
        assert_eq!(small_factor(100, 70000), 16);
        for side in [6000usize, 32769, 65537, 131072] {
            assert!(side.div_ceil(small_factor(side, 1)) <= 8192, "{side}");
        }
    }
}
