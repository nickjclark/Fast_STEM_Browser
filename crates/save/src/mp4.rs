//! MP4 videos: H.264 made by x264, in an MP4 written here. Made to play everywhere: 8-bit 4:2:0
//! (yuv420p) in BT.709, H.264 main profile at the level x264 picks for the size and speed, an even
//! width and height (an odd side gets its last row or column repeated), and the index (`moov`)
//! before the pictures, so a player can start before it has the whole file. x264 uses its "slow"
//! preset, with constant quality `crf` (lower keeps more detail; 18 shows noise as it is).
//!
//! x264 is reached through the few calls in `x264_shim.c` (see build.rs); pictures are converted
//! from RGB on any thread ([`Mp4File::convert`]), then encoded in order ([`Mp4File::add`]).

use std::ffi::{CString, c_char, c_int};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::SaveError;
use crate::render::RgbaImage;
use crate::safe::{IfExists, TempFile};

#[repr(C)]
struct X264 {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn fsb_x264_open(width: c_int, height: c_int, fps_num: c_int, fps_den: c_int, crf: f32, threads: c_int, preset: *const c_char, profile: *const c_char) -> *mut X264;
    fn fsb_x264_headers(s: *mut X264, sps: *mut *const u8, sps_len: *mut c_int, pps: *mut *const u8, pps_len: *mut c_int) -> c_int;
    fn fsb_x264_encode(s: *mut X264, yuv: *const u8, pts: i64, data: *mut *const u8, pts_out: *mut i64, dts_out: *mut i64, key: *mut c_int) -> c_int;
    fn fsb_x264_delayed(s: *mut X264) -> c_int;
    fn fsb_x264_close(s: *mut X264);
}

/// A frame as it came out of x264: its NAL units with lengths in front, its picture and decode
/// numbers (in frames) and whether it is a keyframe.
struct Coded {
    data: Vec<u8>,
    pts: i64,
    dts: i64,
    key: bool,
}

/// An open x264 encoder.
struct Encoder(*mut X264);

// The encoder is only used through `&mut self`, by one thread at a time.
unsafe impl Send for Encoder {}
unsafe impl Sync for Encoder {}

impl Encoder {
    fn open(width: usize, height: usize, fps: (u32, u32), crf: f32, threads: usize) -> Result<Encoder, SaveError> {
        let (preset, profile) = (CString::new("slow").unwrap(), CString::new("main").unwrap());
        let p = unsafe { fsb_x264_open(width as c_int, height as c_int, fps.0 as c_int, fps.1 as c_int, crf, threads.min(64) as c_int, preset.as_ptr(), profile.as_ptr()) };
        if p.is_null() {
            return Err(SaveError::Invalid(format!("The MP4 encoder refused a {width} × {height} picture")));
        }
        Ok(Encoder(p))
    }

    /// The SPS and PPS.
    fn headers(&mut self) -> Result<(Vec<u8>, Vec<u8>), SaveError> {
        let (mut sps, mut pps) = (std::ptr::null(), std::ptr::null());
        let (mut sl, mut pl) = (0, 0);
        if unsafe { fsb_x264_headers(self.0, &mut sps, &mut sl, &mut pps, &mut pl) } != 0 {
            return Err(SaveError::Invalid("The MP4 encoder gave no headers".into()));
        }
        unsafe { Ok((std::slice::from_raw_parts(sps, sl as usize).to_vec(), std::slice::from_raw_parts(pps, pl as usize).to_vec())) }
    }

    /// Encode a picture (or, with `None`, one still held): the frame that came out, if any.
    fn encode(&mut self, yuv: Option<&[u8]>, pts: i64) -> Result<Option<Coded>, SaveError> {
        let (mut data, mut po, mut dt, mut key) = (std::ptr::null(), 0i64, 0i64, 0);
        let r = unsafe { fsb_x264_encode(self.0, yuv.map_or(std::ptr::null(), |y| y.as_ptr()), pts, &mut data, &mut po, &mut dt, &mut key) };
        if r < 0 {
            return Err(SaveError::Invalid("The MP4 encoder failed".into()));
        }
        if r == 0 || data.is_null() {
            return Ok(None);
        }
        let data = unsafe { std::slice::from_raw_parts(data, r as usize) }.to_vec();
        Ok(Some(Coded { data, pts: po, dts: dt, key: key != 0 }))
    }

    fn delayed(&mut self) -> usize {
        unsafe { fsb_x264_delayed(self.0) }.max(0) as usize
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe { fsb_x264_close(self.0) }
    }
}

/// A picture converted for the encoder: Y, then U and V at half size each way.
pub struct Mp4Frame {
    width: usize,
    height: usize,
    yuv: Vec<u8>,
}

/// The size an MP4 of `width` by `height` pictures is: each side made even.
pub fn mp4_size(width: usize, height: usize) -> (usize, usize) {
    (width + (width & 1), height + (height & 1))
}

/// Frames a second as a fraction: thousandths, reduced (10 → 10/1, 29.97 → 2997/100).
fn fps_fraction(fps: f64) -> (u32, u32) {
    let num = if fps > 0.0 && fps.is_finite() { (fps * 1000.0).round().clamp(1.0, 1e6) as u32 } else { 10_000 };
    let (mut a, mut b) = (num, 1000u32);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    (num / a, 1000 / a)
}

/// The sample tables, one entry a frame in the order decoded.
#[derive(Default)]
struct Tables {
    sizes: Vec<u32>,
    offsets: Vec<u64>,
    /// Decode and picture numbers, in frames.
    dts: Vec<i64>,
    pts: Vec<i64>,
    keys: Vec<u32>,
}

/// An MP4 being written: to a temporary file beside the destination, moved into place by
/// [`Mp4File::finish`] and deleted if it is dropped before that. Room for the index is kept at
/// the start, before the pictures, for the number of frames given when it was made.
pub struct Mp4File {
    tmp: TempFile,
    out: BufWriter<File>,
    enc: Encoder,
    width: usize,
    height: usize,
    frames: usize,
    /// The MP4's clock: ticks a second, and ticks a frame.
    timescale: u32,
    tick: u32,
    sps: Vec<u8>,
    pps: Vec<u8>,
    /// Where the room for the index starts, its size, and where the pictures start.
    index_at: u64,
    room: u64,
    data_at: u64,
    written: u64,
    next: i64,
    t: Tables,
}

fn put_box(out: &mut Vec<u8>, kind: &[u8; 4], body: impl FnOnce(&mut Vec<u8>)) {
    let at = out.len();
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(kind);
    body(out);
    let size = (out.len() - at) as u32;
    out[at..at + 4].copy_from_slice(&size.to_be_bytes());
}

/// A box with a version and flags.
fn put_full(out: &mut Vec<u8>, kind: &[u8; 4], version: u8, flags: u32, body: impl FnOnce(&mut Vec<u8>)) {
    put_box(out, kind, |o| {
        o.extend_from_slice(&((version as u32) << 24 | flags).to_be_bytes());
        body(o);
    });
}

fn u16b(o: &mut Vec<u8>, v: u16) {
    o.extend_from_slice(&v.to_be_bytes());
}
fn u32b(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_be_bytes());
}

const MATRIX: [u32; 9] = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000];

fn ftyp() -> Vec<u8> {
    let mut o = Vec::new();
    put_box(&mut o, b"ftyp", |o| {
        o.extend_from_slice(b"isom");
        u32b(o, 0x200);
        for b in [b"isom", b"iso2", b"avc1", b"mp41"] {
            o.extend_from_slice(b);
        }
    });
    o
}

/// Runs of equal values: (count, value).
fn runs(v: impl Iterator<Item = u32>) -> Vec<(u32, u32)> {
    let mut r: Vec<(u32, u32)> = Vec::new();
    for x in v {
        match r.last_mut() {
            Some((n, y)) if *y == x => *n += 1,
            _ => r.push((1, x)),
        }
    }
    r
}

impl Mp4File {
    /// An MP4 of `frames` pictures `width` by `height` (made even, see [`mp4_size`]) at `fps`
    /// frames a second, x264's constant quality `crf`, with `threads` threads (0: as many as
    /// x264 likes).
    pub fn create(dest: &Path, if_exists: IfExists, width: usize, height: usize, frames: usize, fps: f64, crf: f32, threads: usize) -> Result<Mp4File, SaveError> {
        let (w, h) = mp4_size(width, height);
        if w > 16384 || h > 16384 {
            return Err(SaveError::Invalid(format!("An MP4 can be at most 16384 pixels wide and high; this is {width} × {height}")));
        }
        if frames == 0 {
            return Err(SaveError::Invalid("No frames".into()));
        }
        let fps = fps_fraction(fps);
        // A clock of at least 10000 ticks a second, a whole number of ticks a frame.
        let m = 10_000u32.div_ceil(fps.0).max(1);
        let (timescale, tick) = (fps.0 * m, fps.1 * m);
        if (frames as u64 + 4) * tick as u64 > u32::MAX as u64 {
            return Err(SaveError::Invalid("Too many frames for an MP4 at this speed".into()));
        }
        let mut enc = Encoder::open(w, h, fps, crf.clamp(0.0, 51.0), threads)?;
        let (sps, pps) = enc.headers()?;
        let tmp = TempFile::begin(dest, if_exists)?;
        let file = OpenOptions::new().write(true).truncate(true).open(tmp.path())?;
        let mut out = BufWriter::with_capacity(1 << 20, file);
        let head = ftyp();
        out.write_all(&head)?;
        let mut f = Mp4File {
            tmp, out, enc, width: w, height: h, frames, timescale, tick, sps, pps,
            index_at: head.len() as u64, room: 0, data_at: 0, written: 0, next: 0, t: Tables::default(),
        };
        // The most the index can need: every table at its largest, 64-bit offsets, and a `free`
        // box's header for what is left over.
        f.room = f.moov(&Tables::default(), true).len() as u64 + 32 * frames as u64 + 8;
        // The pictures' box header: `free` + `mdat`, or a 64-bit `mdat` for a file over 4 GB.
        f.data_at = f.index_at + f.room + 16;
        f.out.write_all(&vec![0u8; (f.room + 16) as usize])?;
        Ok(f)
    }

    /// The size of the pictures in the file.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Convert a picture for the encoder, as BT.709 with limited range. Any thread can do this,
    /// several at once. An odd side gets its last row or column repeated.
    pub fn convert(im: &RgbaImage) -> Mp4Frame {
        let (iw, ih) = (im.width, im.height);
        let (w, h) = mp4_size(iw, ih);
        let px = |x: usize, y: usize| {
            let i = (y.min(ih - 1) * iw + x.min(iw - 1)) * 4;
            [im.rgba[i] as f32, im.rgba[i + 1] as f32, im.rgba[i + 2] as f32]
        };
        let mut yuv = vec![0u8; w * h * 3 / 2];
        let (yp, uv) = yuv.split_at_mut(w * h);
        const K: f32 = 219.0 / 255.0;
        yp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let [r, g, b] = px(x, y);
                *o = (16.0 + K * (0.2126 * r + 0.7152 * g + 0.0722 * b) + 0.5) as u8;
            }
        });
        let (cw, ch) = (w / 2, h / 2);
        let (up, vp) = uv.split_at_mut(cw * ch);
        const C: f32 = 224.0 / 255.0;
        up.par_chunks_mut(cw).zip(vp.par_chunks_mut(cw)).enumerate().for_each(|(y, (ur, vr))| {
            for x in 0..cw {
                let mut s = [0f32; 3];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = px(2 * x + dx, 2 * y + dy);
                    for c in 0..3 {
                        s[c] += p[c] / 4.0;
                    }
                }
                let [r, g, b] = s;
                let cb = (-0.2126 * r - 0.7152 * g + 0.9278 * b) / 1.8556;
                let cr = (0.7874 * r - 0.7152 * g - 0.0722 * b) / 1.5748;
                ur[x] = (128.0 + C * cb + 0.5).clamp(0.0, 255.0) as u8;
                vr[x] = (128.0 + C * cr + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
        Mp4Frame { width: w, height: h, yuv }
    }

    /// Encode and add the next frame.
    pub fn add(&mut self, f: Mp4Frame) -> Result<(), SaveError> {
        if (f.width, f.height) != (self.width, self.height) {
            return Err(SaveError::Invalid("A frame of a different size".into()));
        }
        if self.next as usize >= self.frames {
            return Err(SaveError::Invalid("More frames than the MP4 was made for".into()));
        }
        let c = self.enc.encode(Some(&f.yuv), self.next)?;
        self.next += 1;
        if let Some(c) = c {
            self.store(c)?;
        }
        Ok(())
    }

    fn store(&mut self, c: Coded) -> Result<(), SaveError> {
        self.out.write_all(&c.data)?;
        let t = &mut self.t;
        if c.key {
            t.keys.push(t.sizes.len() as u32 + 1);
        }
        t.offsets.push(self.data_at + self.written);
        t.sizes.push(c.data.len() as u32);
        t.dts.push(c.dts);
        t.pts.push(c.pts);
        self.written += c.data.len() as u64;
        Ok(())
    }

    /// Encode the frames still held, write the index, and move the file into place.
    pub fn finish(mut self) -> Result<PathBuf, SaveError> {
        for _ in 0..1_000_000 {
            if self.enc.delayed() == 0 {
                break;
            }
            match self.enc.encode(None, 0)? {
                Some(c) => self.store(c)?,
                None => continue,
            }
        }
        if self.t.sizes.len() != self.next as usize || self.t.sizes.is_empty() {
            return Err(SaveError::Invalid(format!("The MP4 encoder gave {} frames for {}", self.t.sizes.len(), self.next)));
        }
        let moov = self.moov(&self.t, false);
        let left = self.room - moov.len() as u64;
        debug_assert!(left >= 8);
        let mut index = moov;
        index.extend_from_slice(&(left as u32).to_be_bytes());
        index.extend_from_slice(b"free");
        index.resize(index.len() + left as usize - 8, 0);
        // The pictures' box: after its 16 bytes of header room.
        let mut head = Vec::with_capacity(16);
        if self.written + 8 <= u32::MAX as u64 {
            head.extend_from_slice(&8u32.to_be_bytes());
            head.extend_from_slice(b"free");
            head.extend_from_slice(&(self.written as u32 + 8).to_be_bytes());
            head.extend_from_slice(b"mdat");
        } else {
            head.extend_from_slice(&1u32.to_be_bytes());
            head.extend_from_slice(b"mdat");
            head.extend_from_slice(&(self.written + 16).to_be_bytes());
        }
        index.extend_from_slice(&head);
        self.out.seek(SeekFrom::Start(self.index_at))?;
        self.out.write_all(&index)?;
        self.out.flush()?;
        let file = self.out.into_inner().map_err(|e| SaveError::Io(e.into_error()))?;
        file.sync_all()?;
        drop(file);
        self.tmp.commit()
    }

    /// The index. `room` gives the largest it can be for the frames planned, with no samples.
    fn moov(&self, t: &Tables, room: bool) -> Vec<u8> {
        let n = t.sizes.len() as u32;
        let duration = if room { 0 } else { n * self.tick };
        let (w, h) = (self.width as u32, self.height as u32);
        let tick = self.tick as i64;
        let dts0 = t.dts.first().copied().unwrap_or(0);
        let pts0 = t.pts.iter().copied().min().unwrap_or(0);
        let mut o = Vec::new();
        put_box(&mut o, b"moov", |o| {
            put_full(o, b"mvhd", 0, 0, |o| {
                u32b(o, 0);
                u32b(o, 0);
                u32b(o, self.timescale);
                u32b(o, duration);
                u32b(o, 0x10000);
                u16b(o, 0x100);
                o.extend_from_slice(&[0; 10]);
                MATRIX.iter().for_each(|m| u32b(o, *m));
                o.extend_from_slice(&[0; 24]);
                u32b(o, 2);
            });
            put_box(o, b"trak", |o| {
                put_full(o, b"tkhd", 0, 3, |o| {
                    u32b(o, 0);
                    u32b(o, 0);
                    u32b(o, 1);
                    u32b(o, 0);
                    u32b(o, duration);
                    o.extend_from_slice(&[0; 16]);
                    MATRIX.iter().for_each(|m| u32b(o, *m));
                    u32b(o, w << 16);
                    u32b(o, h << 16);
                });
                // Shows from the first picture: x264's reordering puts it after decode time 0.
                put_box(o, b"edts", |o| {
                    put_full(o, b"elst", 0, 0, |o| {
                        u32b(o, 1);
                        u32b(o, duration);
                        u32b(o, ((pts0 - dts0) * tick) as u32);
                        u32b(o, 0x10000);
                    });
                });
                put_box(o, b"mdia", |o| {
                    put_full(o, b"mdhd", 0, 0, |o| {
                        u32b(o, 0);
                        u32b(o, 0);
                        u32b(o, self.timescale);
                        u32b(o, duration);
                        u16b(o, 0x55C4); // "und"
                        u16b(o, 0);
                    });
                    put_full(o, b"hdlr", 0, 0, |o| {
                        u32b(o, 0);
                        o.extend_from_slice(b"vide");
                        o.extend_from_slice(&[0; 12]);
                        o.extend_from_slice(b"VideoHandler\0");
                    });
                    put_box(o, b"minf", |o| {
                        put_full(o, b"vmhd", 0, 1, |o| o.extend_from_slice(&[0; 8]));
                        put_box(o, b"dinf", |o| {
                            put_full(o, b"dref", 0, 0, |o| {
                                u32b(o, 1);
                                put_full(o, b"url ", 0, 1, |_| {});
                            });
                        });
                        put_box(o, b"stbl", |o| self.stbl(o, t, room));
                    });
                });
            });
        });
        o
    }

    fn stbl(&self, o: &mut Vec<u8>, t: &Tables, room: bool) {
        let n = t.sizes.len();
        let tick = self.tick as i64;
        put_full(o, b"stsd", 0, 0, |o| {
            u32b(o, 1);
            put_box(o, b"avc1", |o| {
                o.extend_from_slice(&[0; 6]);
                u16b(o, 1);
                o.extend_from_slice(&[0; 16]);
                u16b(o, self.width as u16);
                u16b(o, self.height as u16);
                u32b(o, 0x0048_0000);
                u32b(o, 0x0048_0000);
                u32b(o, 0);
                u16b(o, 1);
                let mut name = [0u8; 32];
                let s = b"x264";
                name[0] = s.len() as u8;
                name[1..=s.len()].copy_from_slice(s);
                o.extend_from_slice(&name);
                u16b(o, 0x18);
                u16b(o, 0xFFFF);
                put_box(o, b"avcC", |o| {
                    o.extend_from_slice(&[1, self.sps[1], self.sps[2], self.sps[3], 0xFF, 0xE1]);
                    u16b(o, self.sps.len() as u16);
                    o.extend_from_slice(&self.sps);
                    o.push(1);
                    u16b(o, self.pps.len() as u16);
                    o.extend_from_slice(&self.pps);
                });
                // BT.709, limited range, as the pictures are converted.
                put_box(o, b"colr", |o| {
                    o.extend_from_slice(b"nclx");
                    u16b(o, 1);
                    u16b(o, 1);
                    u16b(o, 1);
                    o.push(0);
                });
                put_box(o, b"pasp", |o| {
                    u32b(o, 1);
                    u32b(o, 1);
                });
            });
        });
        // Time from each frame to the next as decoded; the last lasts one frame.
        let deltas = (0..n).map(|i| if i + 1 < n { ((t.dts[i + 1] - t.dts[i]) * tick) as u32 } else { self.tick });
        put_full(o, b"stts", 0, 0, |o| {
            let r = runs(deltas);
            u32b(o, r.len() as u32);
            r.iter().for_each(|(c, v)| {
                u32b(o, *c);
                u32b(o, *v);
            });
        });
        let shifts = runs((0..n).map(|i| ((t.pts[i] - t.dts[i]) * tick) as u32));
        if room || shifts.iter().any(|(_, v)| *v != 0) {
            put_full(o, b"ctts", 0, 0, |o| {
                u32b(o, shifts.len() as u32);
                shifts.iter().for_each(|(c, v)| {
                    u32b(o, *c);
                    u32b(o, *v);
                });
            });
        }
        if room || t.keys.len() < n {
            put_full(o, b"stss", 0, 0, |o| {
                u32b(o, t.keys.len() as u32);
                t.keys.iter().for_each(|k| u32b(o, *k));
            });
        }
        // One frame a chunk.
        put_full(o, b"stsc", 0, 0, |o| {
            u32b(o, 1);
            u32b(o, 1);
            u32b(o, 1);
            u32b(o, 1);
        });
        put_full(o, b"stsz", 0, 0, |o| {
            u32b(o, 0);
            u32b(o, n as u32);
            t.sizes.iter().for_each(|s| u32b(o, *s));
        });
        let large = room || t.offsets.last().is_some_and(|&x| x > u32::MAX as u64);
        put_full(o, if large { b"co64" } else { b"stco" }, 0, 0, |o| {
            u32b(o, n as u32);
            for x in &t.offsets {
                if large {
                    o.extend_from_slice(&x.to_be_bytes());
                } else {
                    u32b(o, *x as u32);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speeds_become_fractions() {
        assert_eq!(fps_fraction(10.0), (10, 1));
        assert_eq!(fps_fraction(12.5), (25, 2));
        assert_eq!(fps_fraction(29.97), (2997, 100));
    }

    #[test]
    fn greys_stay_grey_and_odd_sides_are_made_even() {
        let im = RgbaImage { width: 3, height: 1, rgba: vec![0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255] };
        let f = Mp4File::convert(&im);
        assert_eq!((f.width, f.height), (4, 2));
        // Black 16, white 235; the repeated column and row copy the last.
        assert_eq!(&f.yuv[..8], &[16, 126, 235, 235, 16, 126, 235, 235]);
        assert!(f.yuv[8..].iter().all(|&c| c == 128), "{:?}", &f.yuv[8..]);
    }
}
