//! Files read from disk by their paths. The caller can hand over what it already holds (frames of
//! a channel, an image made in the viewer that isn't on disk), say what a file's outputs are
//! (so a file on screen isn't opened to find out), and give a pixel size set by hand for a file.
//! The window's requests and Save both read through this.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::SystemTime;

use super::data::{DataKind, Scan, Shape, Values};
use super::def::OutputDef;
use super::graph::{FileId, Files, channel_keys};
use super::read::Read;
use crate::formats::{self, FourD};
use crate::fourd::mask::{MaskSettings, scan_marks};
use crate::fourd::read::hold_file;
use crate::fourd::{Cube, Held as Patterns, Microscope};
use crate::filters::{ImageInfo, Plane, PlaneData};
use crate::reader;
use crate::task::Stop;
use crate::spectrum::{item_name, kind_label, limit};
use crate::spectrum::{Control, EelsSignal, LossKind, Spatial, SpatialSource};

/// The keys of a file's channels from their names, at least `count` of them: a channel with no
/// name is known by its place ("Channel 1").
pub fn keys_for(names: &[String], count: usize) -> Vec<String> {
    let mut all = names.to_vec();
    if all.len() < count {
        all.resize(count, String::new());
    }
    channel_keys(&all)
}

/// The key and name of a 4D file's scan.
pub const SCAN_KEY: &str = "4D scan";

/// Whether a spectrum-image format is Gatan's.
fn is_dm(f: &dyn formats::Format) -> bool {
    f.extensions().contains(&"dm3")
}

/// A file's length and time of change: what says it is the file that was read.
type Stamp = (u64, Option<SystemTime>);

fn stamp_of(path: &Path) -> Stamp {
    let m = std::fs::metadata(path).ok();
    (m.as_ref().map_or(0, |m| m.len()), m.and_then(|m| m.modified().ok()))
}

/// A scan last read, held weakly: while anything still holds it, reading the file again gives
/// the same patterns. By file, not by the version of its `FileId`: a pixel size or convergence set
/// by hand is another version of the same file, and the file is not read again.
struct KeptScan {
    path: PathBuf,
    stamp: Stamp,
    held: Weak<Patterns>,
    full: Option<Weak<Patterns>>,
    cube: Weak<Cube>,
    said: Microscope,
}

static SCANS: Mutex<Vec<KeptScan>> = Mutex::new(Vec::new());
const SCANS_KEPT: usize = 8;

type Read4D = (Arc<Patterns>, Option<Arc<Patterns>>, Arc<Cube>, Microscope);

fn kept_scan(path: &Path, stamp: Stamp) -> Option<Read4D> {
    let mut kept = SCANS.lock().unwrap();
    kept.retain(|k| k.held.strong_count() > 0);
    let k = kept.iter().find(|k| k.path == path && k.stamp == stamp)?;
    let full = match &k.full {
        Some(w) => Some(w.upgrade()?),
        None => None,
    };
    Some((k.held.upgrade()?, full, k.cube.upgrade()?, k.said))
}

fn keep_scan(path: &Path, stamp: Stamp, held: &Arc<Patterns>, full: &Option<Arc<Patterns>>, cube: &Arc<Cube>, said: Microscope) {
    let mut kept = SCANS.lock().unwrap();
    kept.retain(|k| k.path != path && k.held.strong_count() > 0);
    kept.insert(0, KeptScan { path: path.to_path_buf(), stamp, held: Arc::downgrade(held), full: full.as_ref().map(Arc::downgrade), cube: Arc::downgrade(cube), said });
    kept.truncate(SCANS_KEPT);
}

/// Spectrum images last read, held weakly, by file and output.
static SIGNALS: Mutex<Vec<(PathBuf, String, Stamp, Weak<EelsSignal>)>> = Mutex::new(Vec::new());

fn kept_signal(path: &Path, output: &str, stamp: Stamp) -> Option<Arc<EelsSignal>> {
    let mut kept = SIGNALS.lock().unwrap();
    kept.retain(|k| k.3.strong_count() > 0);
    kept.iter().find(|k| k.0 == path && k.1 == output && k.2 == stamp).and_then(|k| k.3.upgrade())
}

fn keep_signal(path: &Path, output: &str, stamp: Stamp, signal: &Arc<EelsSignal>) {
    let mut kept = SIGNALS.lock().unwrap();
    kept.retain(|k| !(k.0 == path && k.1 == output) && k.3.strong_count() > 0);
    kept.insert(0, (path.to_path_buf(), output.to_string(), stamp, Arc::downgrade(signal)));
    kept.truncate(SCANS_KEPT);
}

/// Frames of one output of a file that the caller holds: `count` frames from `first`, one after
/// another in `buf` from `at`.
struct Held {
    file: FileId,
    output: String,
    first: usize,
    count: usize,
    w: usize,
    h: usize,
    buf: Arc<Vec<f32>>,
    at: usize,
}

/// Most memory for frames read ahead from a file, shared by the channels being read: each takes
/// an equal part of it for a batch.
const FEED_BYTES: usize = 512 << 20;

/// Reads a channel's frames from the file, a limited batch at a time.
struct FrameFeed {
    im: reader::Image,
    first: usize,
    count: usize,
    data: Vec<f32>,
}

impl FrameFeed {
    /// Frame `f`, reading a batch of at most `batch_bytes` if it isn't in the one held.
    fn frame(&mut self, f: usize, batch_bytes: usize) -> Result<&[f32], String> {
        let plane = self.im.w * self.im.h;
        if f < self.first || f >= self.first + self.count {
            let count = (batch_bytes / (plane * 4).max(1)).clamp(1, self.im.frames.max(1).saturating_sub(f).max(1));
            self.data = self.im.frames_range(f, count)?;
            (self.first, self.count) = (f, count);
        }
        let k = f - self.first;
        Ok(&self.data[k * plane..(k + 1) * plane])
    }
}

/// Files on disk, read by their paths. A channel's key is from [`keys_for`] of the file's channel
/// names, unless the caller has said what the file's outputs are.
#[derive(Default)]
pub struct OnDisk {
    told: Vec<(FileId, Vec<(OutputDef, Shape)>)>,
    held: Vec<Held>,
    /// Pixel sizes set by hand, in nm: a file's path, and the size of the channels it is for.
    hand: Vec<(PathBuf, f64, (usize, usize))>,
    /// Convergence semi-angles set by hand, in mrad, by file.
    convergence: Vec<(PathBuf, f64)>,
    /// The mask's settings for a file's scan, where they are not the defaults.
    masks: Vec<(PathBuf, MaskSettings)>,
    /// Read frames in batches, for work that goes through every frame (a save).
    ahead: bool,
    /// What files not told about were found to have.
    found: Mutex<HashMap<FileId, Vec<(OutputDef, Shape)>>>,
    feeds: Mutex<HashMap<(PathBuf, usize), FrameFeed>>,
    /// Bytes the frames read ahead take now, all channels together ([`Files::read_ahead_bytes`]).
    ahead_bytes: AtomicUsize,
}

impl OnDisk {
    pub fn new() -> OnDisk {
        OnDisk::default()
    }

    /// Reads frames from disk in batches, for work that goes through every frame of a series: all
    /// the channels' batches together take up to 512 MB, shared out equally. Otherwise one frame is
    /// read each time.
    pub fn reading_ahead(mut self) -> OnDisk {
        self.ahead = true;
        self
    }

    /// What a file's outputs are, used in place of reading the file to find out.
    pub fn tell(&mut self, file: &FileId, outputs: Vec<(OutputDef, Shape)>) {
        self.told.retain(|t| t.0 != *file);
        self.told.push((file.clone(), outputs));
    }

    /// A file as the window has it: each channel known by its key in `keys`, named as in
    /// `info.channels`, and taken to be like `info` with `frames` frames.
    pub fn tell_like(&mut self, file: &FileId, keys: &[String], info: &ImageInfo, frames: usize) {
        let name = |ch: usize, key: &String| info.channels.get(ch).unwrap_or(key).clone();
        let outs = keys.iter().enumerate().map(|(ch, key)| (OutputDef { key: key.clone(), name: name(ch, key), kind: DataKind::Image }, Shape::Image { info: info.clone(), frames, values: Values::counts() })).collect();
        self.tell(file, outs);
    }

    /// A file as the window has it, each channel told from what is known of it: its size, pixel
    /// size and frames in `known` (by place, `None` for a channel nothing is known of). A channel
    /// nothing is known of is taken to be like `like` with `frames` frames, as in [`tell_like`].
    pub fn tell_each(&mut self, file: &FileId, keys: &[String], known: &[Option<(ImageInfo, usize)>], like: &ImageInfo, frames: usize) {
        let outs = keys
            .iter()
            .enumerate()
            .map(|(ch, key)| {
                let (info, frames) = known.get(ch).and_then(|k| k.as_ref()).map_or((like, frames), |k| (&k.0, k.1));
                let name = like.channels.get(ch).unwrap_or(key).clone();
                (OutputDef { key: key.clone(), name, kind: DataKind::Image }, Shape::Image { info: info.clone(), frames, values: Values::counts() })
            })
            .collect();
        self.tell(file, outs);
    }

    /// More outputs of a file already told about, after those it has (a 4D file's scan and a
    /// file's spectrum images, which the window's channels do not include). One whose key an
    /// image of the file has is that channel: the window's channel is only a rough picture of the
    /// scan ([`reader::scan_channel`]), and the scan takes its place.
    pub fn tell_also(&mut self, file: &FileId, more: &[(OutputDef, Shape)]) {
        let Some(t) = self.told.iter_mut().find(|t| t.0 == *file) else { return self.tell(file, more.to_vec()) };
        for m in more {
            match t.1.iter_mut().find(|o| o.0.key == m.0.key) {
                Some(o) if o.0.kind == DataKind::Image && m.0.kind != DataKind::Image => *o = m.clone(),
                Some(_) => {}
                None => t.1.push(m.clone()),
            }
        }
    }

    /// An output of a file already told about is this and not an image: the file's 4D scan,
    /// before what the file holds has been read ([`OnDisk::tell_also`] does it once it has). It
    /// keeps its place among the file's outputs.
    pub fn tell_as(&mut self, file: &FileId, key: &str, out: (OutputDef, Shape)) {
        if let Some(o) = self.told.iter_mut().find(|t| t.0 == *file).and_then(|t| t.1.iter_mut().find(|o| o.0.key == key)) {
            *o = out;
        }
    }

    /// One frame of a file's output that the caller holds: handed over as it is, never read.
    pub fn hold(&mut self, file: &FileId, output: &str, frame: usize, plane: &Plane) {
        let (buf, at) = plane.data.buffer();
        self.held.push(Held { file: file.clone(), output: output.to_string(), first: frame, count: 1, w: plane.w, h: plane.h, buf: buf.clone(), at });
    }

    /// The first frames of a file's output that the caller holds, `w` x `h` each, one after
    /// another in `series`.
    pub fn hold_series(&mut self, file: &FileId, output: &str, w: usize, h: usize, series: Arc<Vec<f32>>) {
        let count = series.len() / (w * h).max(1);
        self.held.push(Held { file: file.clone(), output: output.to_string(), first: 0, count, w, h, buf: series, at: 0 });
    }

    /// A pixel size set by hand for a file, in nm: it goes on each of the file's channels of
    /// this size.
    pub fn set_pixel_size(&mut self, path: &Path, nm: f64, size: (usize, usize)) {
        self.hand.push((path.to_path_buf(), nm, size));
    }

    /// The convergence semi-angle of a file's scan set by hand, in mrad: its beam is taken to have
    /// that, whatever its record says.
    pub fn set_convergence(&mut self, path: &Path, mrad: f64) {
        self.convergence.push((path.to_path_buf(), mrad));
    }

    /// The mask's settings for a file's scan.
    pub fn set_mask(&mut self, path: &Path, m: MaskSettings) {
        self.masks.push((path.to_path_buf(), m));
    }

    /// One frame of channel `ch` of the file at `path`. A channel with a single image gives it
    /// for every frame.
    fn read(&self, path: &Path, ch: usize, frame: usize) -> Result<Plane, String> {
        if !self.ahead {
            let im = reader::open(path, ch)?;
            let data = im.frames_range(reader::channel_frame(im.frames, frame)?, 1)?;
            return Ok(Plane::new(im.w, im.h, data));
        }
        let mut feeds = self.feeds.lock().unwrap();
        let key = (path.to_path_buf(), ch);
        if !feeds.contains_key(&key) {
            feeds.insert(key.clone(), FrameFeed { im: reader::open(path, ch)?, first: 0, count: 0, data: Vec::new() });
        }
        let batch = FEED_BYTES / feeds.len();
        let feed = feeds.get_mut(&key).unwrap();
        let f = reader::channel_frame(feed.im.frames, frame)?;
        let (w, h) = (feed.im.w, feed.im.h);
        let plane = Plane::new(w, h, feed.frame(f, batch)?.to_vec());
        self.ahead_bytes.store(feeds.values().map(|f| f.data.len() * 4).sum(), Ordering::Relaxed);
        Ok(plane)
    }

    /// A file's outputs as the file says: each channel, with its size, pixel size and frames; for
    /// a 4D-STEM file, its scan; and for a file with spectrum images, one for each.
    fn find(&self, file: &FileId) -> Result<Vec<(OutputDef, Shape)>, String> {
        let format = formats::of(&file.path);
        let fourd = format.map_or(FourD::No, |f| f.fourd());
        if fourd == FourD::Yes {
            return self.find_4d(file);
        }
        let spectra = format.is_some_and(|f| f.spectra());
        let mut out = match self.find_images(file) {
            Ok(o) => o,
            Err(_) if spectra => Vec::new(),
            Err(e) => return Err(e),
        };
        // The channel that is the rough picture of the file's scan is the scan itself.
        let names: Vec<String> = out.iter().map(|o| o.0.name.clone()).collect();
        if let Some(at) = reader::scan_channel(&file.path, &names) {
            out[at] = self.find_4d(file)?.remove(0);
        }
        if spectra {
            let taken: Vec<String> = out.iter().map(|o| o.0.key.clone()).collect();
            out.extend(self.find_spectra(file, &taken));
        }
        if out.is_empty() {
            return Err("Nothing in the file".into());
        }
        Ok(out)
    }

    /// A file's image channels.
    fn find_images(&self, file: &FileId) -> Result<Vec<(OutputDef, Shape)>, String> {
        let first = reader::open(&file.path, 0)?;
        let names = first.channels.clone();
        let keys = keys_for(&names, 1);
        let mut out = Vec::with_capacity(keys.len());
        let mut first = Some(first);
        for (ch, key) in keys.iter().enumerate() {
            let im = match first.take() {
                Some(im) => im,
                None => reader::open(&file.path, ch)?,
            };
            let mut info = ImageInfo { w: im.w, h: im.h, scale: im.scale, unit: im.unit.clone(), channels: im.channels.clone(), channel: im.channel, timing: im.timing.clone() };
            if let Some(hand) = self.hand.iter().rev().find(|h| h.0 == file.path && h.2 == (im.w, im.h)) {
                (info.scale, info.unit) = (Some(hand.1), "nm".into());
            }
            let name = names.get(ch).cloned().unwrap_or_else(|| key.clone());
            out.push((OutputDef { key: key.clone(), name, kind: DataKind::Image }, Shape::Image { info, frames: im.frames.max(1), values: Values::counts() }));
        }
        Ok(out)
    }

    /// What a 4D file's record says of the microscope, with what was set by hand put over it: the
    /// convergence semi-angle and the scan's pixel size. The scan step is the one set by hand, else
    /// the file's own, else the record's (`fourd::settled`).
    fn microscope_of(&self, path: &Path, cube: &Cube, said: Microscope) -> Microscope {
        let mut mic = said;
        if let Some((_, mrad)) = self.convergence.iter().rev().find(|c| c.0 == path) {
            mic.semi_angle = Some(mrad / 1e3);
        }
        let hand = self.hand.iter().rev().find(|h| h.0 == path && h.2 == (cube.scan[1], cube.scan[0])).map(|h| h.1);
        crate::fourd::settled(mic, cube, hand)
    }

    /// A 4D file's one output: its scan, from the file's header.
    fn find_4d(&self, file: &FileId) -> Result<Vec<(OutputDef, Shape)>, String> {
        let cube = crate::fourd::open(&file.path)?;
        let mic = self.microscope_of(&file.path, &cube, crate::fourd::microscope_safe(&file.path));
        let scan_step = crate::fourd::scan_step(&cube, &mic);
        let shape = Shape::FourD { scan: cube.scan, det: cube.det, scan_step, det_step: cube.det_step.as_ref().map(|s| (s.size, s.unit.clone())), convergence: mic.semi_angle.map(|a| a * 1e3), kv: mic.volts.map(|v| v / 1e3), quad: cube.quad };
        Ok(vec![(OutputDef { key: SCAN_KEY.into(), name: SCAN_KEY.into(), kind: DataKind::FourD }, shape)])
    }

    /// A file's spectrum images, after the image channels `taken`: each by its kind, from the file's
    /// header with no cube read. A DM file's are known by kind only.
    fn find_spectra(&self, file: &FileId, taken: &[String]) -> Vec<(OutputDef, Shape)> {
        let path = &file.path;
        let Some(format) = formats::of(path).filter(|f| f.spectra()) else { return Vec::new() };
        let step = |sp: &Spatial| (sp.source != SpatialSource::None).then(|| (sp.dx, sp.unit.clone()));
        // Each one's kind, its name with the energy range, and what it will be.
        let mut found: Vec<(String, String, Shape)> = Vec::new();
        if is_dm(format) {
            for kind in crate::spectrum::dm_kinds(path) {
                found.push((kind.clone(), kind, Shape::Unknown(DataKind::SpectrumImage)));
            }
        } else if let Ok(f) = crate::spectrum::open(path) {
            for s in &f.signals {
                found.push((kind_label(s.kind).to_string(), item_name(s), Shape::SpectrumImage { nx: s.nx, ny: s.ny, energy: s.energy.clone(), step: step(&s.spatial) }));
            }
            if let Some(e) = &f.eds_si {
                found.push((kind_label(LossKind::Eds).to_string(), "EDS".to_string(), Shape::SpectrumImage { nx: e.nx, ny: e.ny, energy: e.energy.clone(), step: step(&e.spatial) }));
            }
        }
        let mut all = taken.to_vec();
        all.extend(found.iter().map(|f| f.0.clone()));
        let keys = channel_keys(&all);
        found.into_iter().zip(&keys[taken.len()..]).map(|((_, name, shape), key)| (OutputDef { key: key.clone(), name, kind: DataKind::SpectrumImage }, shape)).collect()
    }

    /// Where an output is among a file's channels.
    fn channel_of(&self, file: &FileId, output: &str) -> Result<usize, String> {
        self.outputs(file).iter().position(|o| o.0.key == output).ok_or_else(|| format!("no channel {output}"))
    }
}

impl Files for OnDisk {
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)> {
        if let Some(t) = self.told.iter().find(|t| t.0 == *file) {
            return t.1.clone();
        }
        if let Some(f) = self.found.lock().unwrap().get(file) {
            return f.clone();
        }
        // A file that can't be read has no outputs; what reads them is then absent.
        let found = self.find(file).unwrap_or_default();
        self.found.lock().unwrap().insert(file.clone(), found.clone());
        found
    }

    fn image(&self, file: &FileId, output: &str, frame: usize) -> Result<Plane, String> {
        if let Some(h) = self.held.iter().find(|h| h.file == *file && h.output == output && (h.first..h.first + h.count).contains(&frame)) {
            let n = h.w * h.h;
            return Ok(Plane { w: h.w, h: h.h, data: PlaneData::frame(h.buf.clone(), h.at + (frame - h.first) * n, n) });
        }
        let ch = self.channel_of(file, output)?;
        if self.outputs(file)[ch].0.kind != DataKind::Image {
            return Err(format!("{output} is not an image"));
        }
        self.read(&file.path, ch, frame)
    }

    fn scan(&self, file: &FileId, output: &str, read: &Read) -> Result<Scan, String> {
        let path = &file.path;
        if !self.outputs(file).iter().any(|o| o.0.key == output && o.0.kind == DataKind::FourD) {
            return Err(format!("{output} is not a 4D scan"));
        }
        let stamp = stamp_of(path);
        let (held, full, cube, said) = match kept_scan(path, stamp) {
            Some(k) => {
                // Still in memory from an earlier read of this file: nothing is read again.
                read.done.store(2 * read.total, Ordering::Relaxed);
                read.binned.store(k.0.bin, Ordering::Relaxed);
                k
            }
            None => {
                let slot = Mutex::new(None);
                let (held, full) = hold_file(path, &read.done, read.flag(), &slot, &read.live, &read.binned)?;
                let (cube, said) = slot.into_inner().unwrap().ok_or("The file could not be read")?;
                let (held, full) = (Arc::new(held), full.map(Arc::new));
                keep_scan(path, stamp, &held, &full, &cube, said);
                (held, full, cube, said)
            }
        };
        let mic = self.microscope_of(path, &cube, said);
        // The mask, on from the start: the file's, the cross, hot and blinking pixels.
        let settings = self.masks.iter().rev().find(|m| m.0 == *path).map_or_else(MaskSettings::default, |m| m.1);
        let finest = full.as_ref().unwrap_or(&held);
        let (cross, marks) = scan_marks(&cube, finest, &settings, &Stop::flag(read.flag().clone()));
        let left_out = marks.as_ref().and_then(|m| m.on(held.det, held.bin)).map(Arc::new);
        let left_out_full = full.as_ref().and_then(|f| marks.as_ref().and_then(|m| m.on(f.det, f.bin))).map(Arc::new);
        Ok(Scan { held, full, left_out, left_out_full, marks: marks.map(Arc::new), cross, cube, microscope: Arc::new(mic) })
    }

    fn spectrum_image(&self, file: &FileId, output: &str, read: &Read) -> Result<Arc<EelsSignal>, String> {
        let path = &file.path;
        let outs = self.outputs(file);
        let at = outs.iter().filter(|o| o.0.kind == DataKind::SpectrumImage).position(|o| o.0.key == output).ok_or_else(|| format!("{output} is not a spectrum image"))?;
        let stamp = stamp_of(path);
        if let Some(s) = kept_signal(path, output, stamp) {
            return Ok(s);
        }
        read.say(0.0, "Reading spectrum image");
        let mut f = crate::spectrum::open(path).map_err(|e| e.to_string())?;
        let signal = if formats::of(path).is_some_and(is_dm) {
            // Known by kind: the one of that kind, already in memory.
            let eds = output == kind_label(LossKind::Eds);
            let i = f.signals.iter().position(|s| (s.kind == LossKind::Eds) == eds).ok_or("No spectrum image")?;
            f.signals.remove(i)
        } else if at < f.signals.len() {
            f.signals.remove(at)
        } else if f.eds_si.is_some() {
            let stop = || read.flag().load(Ordering::Relaxed);
            let report = |_: &'static str, frac: f64| read.say(frac as f32, "Decoding EDS");
            f.read_eds(limit(), &Control::new(&stop, &report)).map_err(|e| e.to_string())?
        } else {
            return Err("No spectrum image".into());
        };
        let signal = Arc::new(signal);
        keep_signal(path, output, stamp, &signal);
        Ok(signal)
    }
    fn read_ahead_bytes(&self) -> usize {
        self.ahead_bytes.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An uncompressed 8-bit TIFF of `pages` pages of `side` x `side` px: one channel, a series.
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

    fn pixel(k: u32, i: u32) -> f32 {
        ((i + k * 7) % 251) as f32
    }

    #[test]
    fn a_file_is_read_by_its_path_with_what_is_held_handed_over() {
        let dir = std::env::temp_dir().join(format!("stem_on_disk_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("series.tif");
        tiff_pages(&path, 16, 4);
        let file = FileId { key: 7, path: path.clone(), version: 0 };
        let mut disk = OnDisk::new();
        // Read from the file: one channel, four frames, keyed by its name.
        let outs = disk.outputs(&file);
        assert_eq!(outs.len(), 1);
        let key = outs[0].0.key.clone();
        assert_eq!(key, keys_for(&reader::open(&path, 0).unwrap().channels, 1)[0]);
        let Shape::Image { info, frames, .. } = &outs[0].1 else { panic!("not an image") };
        assert_eq!((info.w, info.h, *frames), (16, 16, 4));
        assert_eq!(disk.image(&file, &key, 2).unwrap().data[5], pixel(2, 5));
        assert!(disk.image(&file, "nothing", 0).is_err());
        // A pixel size set by hand goes on channels of its size.
        disk.set_pixel_size(&path, 0.25, (16, 16));
        disk.found.lock().unwrap().clear();
        let Shape::Image { info, .. } = &disk.outputs(&file)[0].1 else { panic!("not an image") };
        assert_eq!((info.scale, info.unit.as_str()), (Some(0.25), "nm"));
        // Held frames are handed over as they are, the others read, a batch at a time.
        let mut disk = OnDisk::new().reading_ahead();
        let held = Arc::new(vec![-1.0f32; 16 * 16 * 2]);
        disk.hold_series(&file, &key, 16, 16, held.clone());
        let one = Plane::new(16, 16, vec![-3.0; 256]);
        disk.hold(&file, &key, 3, &one);
        assert!(disk.image(&file, &key, 1).unwrap().data.same(&PlaneData::frame(held.clone(), 256, 256)));
        assert!(disk.image(&file, &key, 3).unwrap().data.same(&one.data));
        assert_eq!(disk.image(&file, &key, 2).unwrap().data[9], pixel(2, 9));
        // Another file with the same path is another file: nothing held is given for it.
        let other = FileId { version: 1, ..file.clone() };
        assert_eq!(disk.image(&other, &key, 0).unwrap().data[9], pixel(0, 9));
        // A file told about is taken as told, and isn't opened.
        let mut told = OnDisk::new();
        let made = FileId { key: 8, path: dir.join("not there.emd"), version: 3 };
        let info = ImageInfo { w: 4, h: 2, channels: vec!["DF".into(), "DF".into()], ..Default::default() };
        told.tell_like(&made, &keys_for(&info.channels, 1), &info, 1);
        told.hold(&made, "DF 2", 0, &Plane::new(4, 2, vec![1.0; 8]));
        assert_eq!(told.outputs(&made).iter().map(|o| o.0.key.as_str()).collect::<Vec<_>>(), ["DF", "DF 2"]);
        assert_eq!(told.image(&made, "DF 2", 0).unwrap().data.to_vec(), vec![1.0; 8]);
        assert!(told.image(&made, "DF", 0).is_err(), "not held, and not on disk");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_mix_of_a_channel_of_each_of_two_files_names_the_file_box_that_is_gone() {
        use super::super::{Asked, Engine, Graph, InRef, Mix, Node, OutRef, Picture, Request, What};
        use crate::filters::Value;
        let dir = std::env::temp_dir().join(format!("stem_two_files_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("a.tif"), dir.join("b.tif"));
        tiff_pages(&a, 16, 1);
        tiff_pages(&b, 16, 1);
        let (fa, fb) = (FileId { key: 1, path: a.clone(), version: 0 }, FileId { key: 2, path: b.clone(), version: 0 });
        let (na, nb) = (Node::new(What::File(super::super::FileSpec::Fixed(fa.clone())), Vec::new()), Node::new(What::File(super::super::FileSpec::Fixed(fb.clone())), Vec::new()));
        let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(1)]);
        let (ida, idb, idm) = (na.id, nb.id, mix.id);
        let mut g = Graph::default();
        g.add(na);
        g.add(nb);
        g.add(mix);
        let (ka, kb) = (OnDisk::new().outputs(&fa)[0].0.key.clone(), OnDisk::new().outputs(&fb)[0].0.key.clone());
        for (id, k) in [(ida, &ka), (idb, &kb)] {
            g.connect(OutRef::new(id, k), DataKind::Image, InRef { node: idm, input: Mix::IN }).unwrap();
        }
        let g = Arc::new(g);
        let ask = |files: OnDisk| Request { graph: g.clone(), files: Arc::new(files), following: None, pictures: vec![Picture { asks: vec![Asked::Output(OutRef::new(idm, Mix::RESULT))], frame: 0, on_screen: None }], settled: true };
        let wait = |e: &Engine| {
            let t = std::time::Instant::now();
            loop {
                if let Some(r) = e.poll().filter(|r| r.shown.len() == 1 && r.shown[0].full) {
                    return r;
                }
                assert!(t.elapsed() < std::time::Duration::from_secs(60), "gave up waiting");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        let e = Engine::new(1 << 28, Box::new(|| {}));
        e.submit(ask(OnDisk::new()));
        assert!(wait(&e).shown[0].data.is_ok(), "both files are read");
        // The second file gone: it is told as having no outputs, and the Mix names its box.
        std::fs::remove_file(&b).unwrap();
        let mut told = OnDisk::new();
        told.tell(&fa, OnDisk::new().outputs(&fa));
        told.tell(&fb, Vec::new());
        assert!(told.outputs(&fb).is_empty());
        let e = Engine::new(1 << 28, Box::new(|| {}));
        e.submit(ask(told));
        let r = wait(&e);
        assert_eq!(r.shown[0].data.as_ref().err(), Some(&super::super::Absent::NoInput { because: idb }));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_scan_told_after_the_channels_takes_the_place_of_its_rough_picture() {
        let file = FileId { key: 3, path: "not there.mib".into(), version: 0 };
        let info = ImageInfo { w: 4, h: 2, ..Default::default() };
        let scan = (OutputDef { key: SCAN_KEY.into(), name: SCAN_KEY.into(), kind: DataKind::FourD }, Shape::Unknown(DataKind::FourD));
        let mut disk = OnDisk::new();
        disk.tell_like(&file, &[SCAN_KEY.to_string(), "HAADF".to_string()], &info, 1);
        disk.tell_also(&file, std::slice::from_ref(&scan));
        let kinds: Vec<(String, DataKind)> = disk.outputs(&file).into_iter().map(|o| (o.0.key, o.0.kind)).collect();
        assert_eq!(kinds, [(SCAN_KEY.to_string(), DataKind::FourD), ("HAADF".to_string(), DataKind::Image)]);
        // Told again, nothing is added.
        disk.tell_also(&file, &[scan]);
        assert_eq!(disk.outputs(&file).len(), 2);
    }
}
