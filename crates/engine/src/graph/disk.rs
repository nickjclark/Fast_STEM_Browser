//! Files read from disk by their paths. The caller can hand over what it already holds (frames of
//! a channel, an image made in the viewer that isn't on disk), say what a file's outputs are
//! (so a file on screen isn't opened to find out), and give a pixel size set by hand for a file.
//! The window's requests and Save both read through this.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::data::{DataKind, Shape, Values};
use super::def::OutputDef;
use super::graph::{FileId, Files, channel_keys};
use crate::layers::{ImageInfo, Plane, PlaneData};
use crate::reader;

/// The keys of a file's channels from their names, at least `count` of them: a channel with no
/// name is known by its place ("Channel 1").
pub fn keys_for(names: &[String], count: usize) -> Vec<String> {
    let mut all = names.to_vec();
    if all.len() < count {
        all.resize(count, String::new());
    }
    channel_keys(&all)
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

    /// A file's outputs as the file says: each channel, with its size, pixel size and frames.
    fn find(&self, file: &FileId) -> Result<Vec<(OutputDef, Shape)>, String> {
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
        self.read(&file.path, ch, frame)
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
}
