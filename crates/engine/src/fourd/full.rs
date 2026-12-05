//! The scan at full size when it is too large to hold as it is: its frames packed in memory
//! (`packed`), or, when they don't pack small enough, read from the file again on each pass.
//!
//! Held this way, the data reads like any held data (`HeldData::Full`), frame by frame: a
//! pattern is one frame unpacked; a detector image, a rectangle's sum, the centre of mass are each
//! one pass over every frame, spread over every core. Centring and binning aren't written out as
//! a new copy: each frame is moved and binned as it is read.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rayon::prelude::*;

use super::packed::Packer;
use super::{Cube, Held, HeldData, Scratch, bin_into, to_f32_into};
use crate::task::Stop;
use crate::reader::Px;

/// Every frame, packed (see `packed`).
pub struct Packed {
    frames: Vec<Box<[u8]>>,
    elem: usize,
    px: Px,
    /// Bytes the frames take packed.
    pub bytes: u64,
}

/// Where full-size frames come from.
pub(crate) enum Store {
    Packed(Packed),
    File(Arc<Cube>),
}

/// Full-size frames, each moved by its scan position's shift (whole pattern pixels, x then y:
/// the pixel at p shows what was at p + shift) and binned `bin` x `bin` as it is read.
#[derive(Clone)]
pub(crate) struct Full {
    store: Arc<Store>,
    /// The patterns' size in the file.
    full: [usize; 2],
    shift: Option<Arc<Vec<(i32, i32)>>>,
    bin: usize,
    /// Left-out pixels filled from their neighbours, before moving and binning (Heal).
    heal: Option<Arc<super::mask::Fill>>,
}

/// One core's buffers for reading full-size frames.
pub(crate) struct Reader {
    sc: Scratch,
    bytes: Vec<u8>,
    moved_bytes: Vec<u8>,
    f: Vec<f32>,
    moved: Vec<f32>,
    out: Vec<f32>,
    /// Kept by the thread when let go, as `Scratch` is.
    recycle: bool,
}

thread_local! {
    /// The last reader this thread let go: its frame buffers (1 MB a 512 x 512 frame as numbers)
    /// and its scratch, taken up again by the next one.
    static SPARE_READER: std::cell::RefCell<Option<Reader>> = const { std::cell::RefCell::new(None) };
}

impl Reader {
    pub(crate) fn new() -> Reader {
        SPARE_READER.with(|s| s.borrow_mut().take()).unwrap_or_else(|| Reader { sc: Scratch::new(), bytes: Vec::new(), moved_bytes: Vec::new(), f: Vec::new(), moved: Vec::new(), out: Vec::new(), recycle: true })
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        if !self.recycle {
            return;
        }
        let _ = SPARE_READER.try_with(|s| {
            if let Ok(mut s) = s.try_borrow_mut() {
                if s.is_none() {
                    *s = Some(Reader {
                        sc: std::mem::replace(&mut self.sc, Scratch::new()),
                        bytes: std::mem::take(&mut self.bytes),
                        moved_bytes: std::mem::take(&mut self.moved_bytes),
                        f: std::mem::take(&mut self.f),
                        moved: std::mem::take(&mut self.moved),
                        out: std::mem::take(&mut self.out),
                        recycle: true,
                    });
                }
            }
        });
    }
}

impl Full {
    /// The patterns' size as read: the file's, binned.
    pub(crate) fn det(&self) -> [usize; 2] {
        [self.full[0] / self.bin, self.full[1] / self.bin]
    }

    /// Whether the frames come from the file on every pass, not from memory.
    pub(crate) fn reads_the_file(&self) -> bool {
        matches!(*self.store, Store::File(_))
    }

    /// The same frames binned `b` x `b` further.
    pub(crate) fn binned(&self, b: usize) -> Full {
        Full { bin: self.bin * b.max(1), ..self.clone() }
    }

    /// The same frames moved by `shift` (in pixels of the patterns as read) as well.
    pub(crate) fn shifted(&self, shift: &[(f64, f64)], n: usize) -> Full {
        let b = self.bin as f64;
        let old = self.shift.clone();
        let s: Vec<(i32, i32)> = (0..n)
            .map(|i| {
                let (x, y) = shift.get(i).copied().unwrap_or((0.0, 0.0));
                let (ox, oy) = old.as_ref().map_or((0, 0), |o| o[i]);
                (ox + (x * b).round() as i32, oy + (y * b).round() as i32)
            })
            .collect();
        Full { shift: Some(Arc::new(s)), ..self.clone() }
    }

    /// The same frames with the pixels `fill` fills filled as each frame is read, before it is
    /// moved or binned.
    pub(crate) fn healed(&self, fill: Arc<super::mask::Fill>) -> Full {
        Full { heal: Some(fill), ..self.clone() }
    }

    /// Frame `i` as read (moved, binned), `det()` rows x columns. A frame that can't be read is 0s,
    /// as when the file was first read.
    pub(crate) fn frame<'a>(&self, i: usize, r: &'a mut Reader) -> &'a [f32] {
        let [h, w] = self.full;
        let px = match &*self.store {
            Store::Packed(p) => p.px,
            Store::File(c) => c.px,
        };
        let len = h * w * px.bytes();
        let ok = match &*self.store {
            Store::Packed(p) => {
                r.bytes.resize(len, 0);
                let packer = r.sc.packer.get_or_insert_with(|| Packer::new().expect("zstd starts"));
                p.frames.get(i).is_some_and(|f| packer.unpack(f, p.elem, true, &mut r.bytes).is_ok())
            }
            Store::File(c) => match c.raw(i, &mut r.sc.raw, &mut r.sc.stored, &mut r.sc.inflater) {
                Ok(b) if b.len() == len => {
                    r.bytes.clear();
                    r.bytes.extend_from_slice(b);
                    true
                }
                _ => false,
            },
        };
        if !ok {
            r.bytes.clear();
            r.bytes.resize(len, 0);
        }
        let shift = self.shift.as_ref().map(|s| s.get(i).copied().unwrap_or((0, 0)));
        let [dh, dw] = self.det();
        if matches!(px, Px::U8) && self.heal.is_none() {
            // 8-bit counts are moved and binned as bytes (binned with integer sums), and turned
            // into numbers only at the end: through floats, binning took longer than not.
            let src: &[u8] = match shift {
                Some((sx, sy)) => {
                    moved(&r.bytes, &mut r.moved_bytes, h, w, sx, sy);
                    &r.moved_bytes
                }
                None => &r.bytes,
            };
            let out = if self.bin == 1 { &mut r.f } else { &mut r.out };
            out.resize(dh * dw, 0.0);
            super::bin_bytes_into(src, w, self.bin, dh, dw, out);
            return if self.bin == 1 { &r.f } else { &r.out };
        }
        to_f32_into(&r.bytes, px, &mut r.f);
        if let Some(fill) = &self.heal {
            fill.fill_in(&mut r.f);
        }
        let src: &[f32] = match shift {
            Some((sx, sy)) => {
                moved(&r.f, &mut r.moved, h, w, sx, sy);
                &r.moved
            }
            None => &r.f,
        };
        if self.bin == 1 {
            return if shift.is_some() { &r.moved } else { &r.f };
        }
        r.out.resize(dh * dw, 0.0);
        bin_into(src, w, self.bin, dh, dw, &mut r.out);
        &r.out
    }

    /// `f` called on frames `idx(0)`, ..., `idx(count - 1)` as read, a stretch of them at a time
    /// on whichever core is free, with a state for each core made by `init` when it first
    /// needs one; `end` is called on a core's state after each stretch. The states, one for each
    /// core that took part. Stops with an error once `stop` says so.
    ///
    /// Stretches are small and taken as cores come free: an M4 Pro's four slower cores, given an
    /// equal share each, held every pass up.
    pub(crate) fn pass<S: Send>(&self, count: usize, idx: &(dyn Fn(usize) -> usize + Sync), stop: &Stop, init: &(dyn Fn() -> S + Sync), f: &(dyn Fn(&mut S, usize, &[f32]) + Sync), end: &(dyn Fn(&mut S) + Sync)) -> Result<Vec<S>, String> {
        self.pass_with(count, stop, init, &|s, k, r| f(s, k, self.frame(idx(k), r)), end)
    }

    /// As [`Full::pass`] over every frame, each frame's pixels `cols` written straight into the
    /// row `row` gives in the state (no copy of the whole frame between), then `done` called.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pass_rows<S: Send>(&self, count: usize, cols: &[u32], stop: &Stop, init: &(dyn Fn() -> S + Sync), row: &(dyn Fn(&mut S) -> &mut [f32] + Sync), done: &(dyn Fn(&mut S, usize) + Sync), end: &(dyn Fn(&mut S) + Sync)) -> Result<Vec<S>, String> {
        self.pass_with(
            count,
            stop,
            init,
            &|s, k, r| {
                self.gather(k, r, cols, row(s));
                done(s, k);
            },
            end,
        )
    }

    /// Frame `i`'s pixels `cols`, as read, into `out`. Unmoved, unbinned 8-bit frames go
    /// straight from their unpacked bytes.
    fn gather(&self, i: usize, r: &mut Reader, cols: &[u32], out: &mut [f32]) {
        if let (None, 1, None, Store::Packed(p)) = (&self.shift, self.bin, &self.heal, &*self.store)
            && matches!(p.px, Px::U8)
        {
            {
                let n = self.full[0] * self.full[1];
                r.bytes.resize(n, 0);
                let packer = r.sc.packer.get_or_insert_with(|| Packer::new().expect("zstd starts"));
                if p.frames.get(i).is_some_and(|f| packer.unpack(f, 1, true, &mut r.bytes).is_ok()) {
                    for (o, c) in out.iter_mut().zip(cols) {
                        *o = r.bytes[*c as usize] as f32;
                    }
                } else {
                    out.fill(0.0);
                }
                return;
            }
        }
        let fr = self.frame(i, r);
        for (o, c) in out.iter_mut().zip(cols) {
            *o = fr[*c as usize];
        }
    }

    /// Whether the frames are 8-bit counts.
    fn byte_counts(&self) -> bool {
        let px = match &*self.store {
            Store::Packed(p) => p.px,
            Store::File(c) => c.px,
        };
        self.heal.is_none() && matches!(px, Px::U8)
    }

    /// Bytes of the smallest whole numbers the frames as read fit in (moving keeps the counts,
    /// binning adds them up): 1 for 8-bit counts, 2 for 8-bit counts binned up to 16 x 16 or
    /// 16-bit counts not binned; `None` for anything else, read as floats.
    pub(crate) fn whole_bytes(&self) -> Option<usize> {
        let px = match &*self.store {
            Store::Packed(p) => p.px,
            Store::File(c) => c.px,
        };
        if self.heal.is_some() {
            return None;
        }
        match px {
            Px::U8 if self.bin == 1 => Some(1),
            Px::U8 if self.bin <= 16 => Some(2),
            Px::U16 if self.bin == 1 => Some(2),
            _ => None,
        }
    }

    /// Whether every frame's bytes can be used as they are ([`Full::bytes`]).
    pub(crate) fn byte_frames(&self) -> bool {
        let px = match &*self.store {
            Store::Packed(p) => p.px,
            Store::File(c) => c.px,
        };
        self.shift.is_none() && self.bin == 1 && self.heal.is_none() && matches!(px, Px::U8)
    }

    /// Frame `i`'s bytes, when they can be used as they are: 8-bit counts, not moved or binned.
    pub(crate) fn bytes<'a>(&self, i: usize, r: &'a mut Reader) -> Option<&'a [u8]> {
        if self.shift.is_some() || self.bin != 1 || self.heal.is_some() {
            return None;
        }
        self.stored_bytes(i, r)
    }

    /// Frame `i`'s 8-bit counts as stored, before any move or binning (0s if it can't be read).
    fn stored_bytes<'a>(&self, i: usize, r: &'a mut Reader) -> Option<&'a [u8]> {
        let len = self.full[0] * self.full[1];
        match &*self.store {
            Store::Packed(p) if matches!(p.px, Px::U8) => {
                r.bytes.resize(len, 0);
                let packer = r.sc.packer.get_or_insert_with(|| Packer::new().expect("zstd starts"));
                if !p.frames.get(i).is_some_and(|f| packer.unpack(f, 1, true, &mut r.bytes).is_ok()) {
                    r.bytes.fill(0);
                }
                Some(&r.bytes)
            }
            Store::File(c) if matches!(c.px, Px::U8) => {
                match c.raw(i, &mut r.sc.raw, &mut r.sc.stored, &mut r.sc.inflater) {
                    Ok(b) if b.len() == len => {
                        r.bytes.clear();
                        r.bytes.extend_from_slice(b);
                    }
                    _ => {
                        r.bytes.clear();
                        r.bytes.resize(len, 0);
                    }
                }
                Some(&r.bytes)
            }
            _ => None,
        }
    }

    /// The work of [`Full::pass`]: `f` given each frame's index and a reader to read it with.
    /// `f` and `end` must not run parallel work themselves: a core waiting on it could take up
    /// another stretch of this pass and wait on its own slot's lock.
    pub(crate) fn pass_with<S: Send>(&self, count: usize, stop: &Stop, init: &(dyn Fn() -> S + Sync), f: &(dyn Fn(&mut S, usize, &mut Reader) + Sync), end: &(dyn Fn(&mut S) + Sync)) -> Result<Vec<S>, String> {
        // Read from the file on every pass: mapped, where that helps (see `Data`).
        if let Store::File(c) = &*self.store {
            c.map_now();
        }
        let threads = rayon::current_num_threads().max(1);
        let slots: Vec<std::sync::Mutex<Option<(S, Reader)>>> = (0..threads).map(|_| std::sync::Mutex::new(None)).collect();
        let task = (count / (8 * threads)).clamp(1, 64);
        let stopped = AtomicBool::new(false);
        (0..count.div_ceil(task)).into_par_iter().for_each(|t| {
            if stopped.load(Ordering::Relaxed) || stop.check().is_err() {
                stopped.store(true, Ordering::Relaxed);
                return;
            }
            // Each core its own slot, so the lock is never waited for.
            let mut g = slots[rayon::current_thread_index().unwrap_or(0) % threads].lock().unwrap();
            let (s, r) = g.get_or_insert_with(|| (init(), Reader::new()));
            for k in t * task..((t + 1) * task).min(count) {
                f(s, k, r);
            }
            end(s);
        });
        if stopped.into_inner() || stop.check().is_err() {
            return Err("stopped".into());
        }
        Ok(slots.into_iter().filter_map(|m| m.into_inner().unwrap().map(|(s, _)| s)).collect())
    }
}

/// Frame `src` (`h` x `w`) moved by (`sx`, `sy`) into `dst`: the pixel at p shows what was at
/// p + shift, 0 where that is outside.
fn moved<T: Copy + Default>(src: &[T], dst: &mut Vec<T>, h: usize, w: usize, sx: i32, sy: i32) {
    dst.clear();
    dst.resize(h * w, T::default());
    let (x0, x1) = ((-(sx as i64)).clamp(0, w as i64) as usize, (w as i64 - sx as i64).clamp(0, w as i64) as usize);
    if x0 >= x1 {
        return;
    }
    for y in 0..h {
        let yy = y as i64 + sy as i64;
        if (0..h as i64).contains(&yy) {
            let from = yy as usize * w + (x0 as i64 + sx as i64) as usize;
            dst[y * w + x0..y * w + x1].copy_from_slice(&src[from..from + (x1 - x0)]);
        }
    }
}

/// How a held copy also keeps the full-size frames, packed, while the file is read: each
/// frame's bytes packed as it comes, and every frame added into a full-size sum (for the mean
/// pattern). Packing gives up, and the frames are read from the file instead, once they take
/// more than `room`.
pub(crate) struct Keep {
    slots: Vec<std::sync::OnceLock<Box<[u8]>>>,
    elem: usize,
    px: Px,
    room: u64,
    used: AtomicU64,
    gave_up: AtomicBool,
    /// Full-size sums, one for each core: integers for 8-bit counts, floats for anything else.
    sums: Vec<std::sync::Mutex<Sums>>,
    len: usize,
}

enum Sums {
    U32(Vec<u32>),
    F64(Vec<f64>),
}

impl Keep {
    pub(crate) fn new(cube: &Cube, room: u64) -> Keep {
        let len = cube.det[0] * cube.det[1];
        let small = matches!(cube.px, Px::U8) && (cube.frames() as u64) * 255 < u32::MAX as u64;
        let sums = (0..rayon::current_num_threads().max(1))
            .map(|_| std::sync::Mutex::new(if small { Sums::U32(Vec::new()) } else { Sums::F64(Vec::new()) }))
            .collect();
        Keep { slots: (0..cube.frames()).map(|_| std::sync::OnceLock::new()).collect(), elem: cube.px.bytes(), px: cube.px, room, used: AtomicU64::new(0), gave_up: AtomicBool::new(false), sums, len }
    }

    /// Frame `i`'s bytes as read (little-endian), packed and added to the sum; `f`, its values,
    /// when they have been worked out already.
    pub(crate) fn add(&self, i: usize, raw: &[u8], f: Option<&[f32]>, packer: &mut Option<Packer>) {
        let t = rayon::current_thread_index().unwrap_or(0) % self.sums.len();
        {
            let mut s = self.sums[t].lock().unwrap();
            match &mut *s {
                Sums::U32(v) => {
                    v.resize(self.len, 0);
                    for (a, b) in v.iter_mut().zip(raw) {
                        *a += *b as u32;
                    }
                }
                Sums::F64(v) => {
                    v.resize(self.len, 0.0);
                    let mut tmp = Vec::new();
                    let vals = match f {
                        Some(f) => f,
                        None => {
                            to_f32_into(raw, self.px, &mut tmp);
                            &tmp
                        }
                    };
                    for (a, b) in v.iter_mut().zip(vals) {
                        *a += *b as f64;
                    }
                }
            }
        }
        if self.gave_up.load(Ordering::Relaxed) {
            return;
        }
        let p = packer.get_or_insert_with(|| Packer::new().expect("zstd starts"));
        match p.pack(raw, self.elem, true) {
            Ok(b) => {
                let used = self.used.fetch_add(b.len() as u64, Ordering::Relaxed) + b.len() as u64;
                if used > self.room {
                    self.gave_up.store(true, Ordering::Relaxed);
                } else {
                    let _ = self.slots[i].set(b);
                }
            }
            Err(_) => self.gave_up.store(true, Ordering::Relaxed),
        }
    }

    /// A frame that couldn't be read, kept as 0s.
    pub(crate) fn add_unread(&self, i: usize, packer: &mut Option<Packer>) {
        let zeros = vec![0u8; self.len * self.elem];
        self.add(i, &zeros, None, packer);
    }

    /// The frames packed (`None` if packing gave up, or a frame is missing), and the mean pattern.
    pub(crate) fn finish(self, n: usize) -> (Option<Packed>, Vec<f32>) {
        let mut total = vec![0f64; self.len];
        for s in self.sums {
            match s.into_inner().unwrap() {
                Sums::U32(v) => total.iter_mut().zip(v).for_each(|(a, b)| *a += b as f64),
                Sums::F64(v) => total.iter_mut().zip(v).for_each(|(a, b)| *a += b),
            }
        }
        let mean = total.iter().map(|t| (t / n.max(1) as f64) as f32).collect();
        if self.gave_up.into_inner() {
            return (None, mean);
        }
        let bytes = self.used.into_inner();
        let frames: Option<Vec<Box<[u8]>>> = self.slots.into_iter().map(|s| s.into_inner()).collect();
        (frames.map(|frames| Packed { frames, elem: self.elem, px: self.px, bytes }), mean)
    }
}

impl Cube {
    /// About how many bytes every frame takes packed (see `packed`), from `sample` frames spread
    /// over the scan, plus a tenth to spare. `None` if none of them can be read.
    pub fn packed_size(&self, sample: usize) -> Option<u64> {
        let n = self.frames();
        let k = sample.clamp(1, n.max(1));
        let (raw, packed) = (0..k)
            .into_par_iter()
            .map_init(Scratch::new, |sc, j| {
                let i = j * n / k + n / (2 * k);
                let Scratch { raw, stored, inflater, packer, .. } = sc;
                let r = self.raw(i.min(n.saturating_sub(1)), raw, stored, inflater).ok()?;
                let p = packer.get_or_insert_with(|| Packer::new().expect("zstd starts")).pack(r, self.px.bytes(), true).ok()?;
                Some((r.len() as u64, p.len() as u64))
            })
            .flatten()
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        (raw > 0).then(|| {
            let whole = (n * self.det[0] * self.det[1] * self.px.bytes()) as f64;
            (whole * packed as f64 / raw as f64 * 1.1) as u64
        })
    }

    /// The binning to hold a file at, in `room` bytes: not at all if it fits; otherwise the
    /// least that leaves room beside it for every frame packed at full size (`packed`, from
    /// [`Cube::packed_size`]); otherwise the least that fits. Whether the frames should be
    /// packed beside it. `None` if even 16 x 16 doesn't fit.
    pub fn bin_with_full(&self, room: u64, packed: Option<u64>) -> Option<(usize, bool)> {
        let plain = self.bin_for(room)?;
        if plain == 1 {
            return Some((1, false));
        }
        let both = packed.and_then(|p| [2, 4, 8, 16].into_iter().find(|b| self.held_size(*b).saturating_add(p) <= room));
        Some(both.map_or((plain, true), |b| (b, true)))
    }
}

/// What holding a file binned gives besides the binned copy, for its full-size copy: the frames
/// packed if they fitted, and the full-size mean pattern.
pub struct FullParts {
    pub packed: Option<Packed>,
    pub mean: Vec<f32>,
    /// Each frame's total, noted as it was read (as [`totals`] gives it).
    pub(crate) totals: Vec<f32>,
}

impl Held {
    /// The scan at full size, read frame by frame: from `parts.packed` when the frames were packed,
    /// else from `cube`, the file, on each pass.
    pub fn full(cube: Arc<Cube>, parts: FullParts) -> Held {
        let (scan, det) = (cube.scan, cube.det);
        let store = match parts.packed {
            Some(p) => Store::Packed(p),
            None => Store::File(cube),
        };
        let full = Full { store: Arc::new(store), full: det, shift: None, bin: 1, heal: None };
        let totals = (parts.totals.len() == scan[0] * scan[1]).then_some(parts.totals);
        Held { id: crate::ResultId::fresh(), scan, det, bin: 1, mean: parts.mean, data: HeldData::Full(full), unread: (0, None), totals }
    }

    /// Whether this is the full-size scan read frame by frame, and if so whether from the file.
    pub fn full_from_file(&self) -> Option<bool> {
        match &self.data {
            HeldData::Full(f) => Some(f.reads_the_file()),
            _ => None,
        }
    }

    /// The memory the held data takes.
    pub fn bytes(&self) -> u64 {
        match &self.data {
            HeldData::U8(d) => d.len() as u64,
            HeldData::U16(d) => 2 * d.len() as u64,
            HeldData::F32(d) => 4 * d.len() as u64,
            HeldData::Rank(r) => 4 * (r.mean.len() + r.patterns.iter().chain(&r.maps).map(|v| v.len()).sum::<usize>()) as u64,
            HeldData::Full(f) => match &*f.store {
                Store::Packed(p) => p.bytes,
                Store::File(_) => 0,
            },
        }
    }
}

#[cfg(test)]
impl Held {
    /// A copy of full-size held data (the frames shared).
    fn clone_full(&self) -> Held {
        match &self.data {
            HeldData::Full(f) => Held { id: crate::ResultId::fresh(), scan: self.scan, det: self.det, bin: self.bin, mean: self.mean.clone(), data: HeldData::Full(f.clone()), unread: (0, None), totals: None },
            _ => panic!("not full-size frames"),
        }
    }

    /// A copy of held data.
    fn clone_held(&self) -> Held {
        let data = match &self.data {
            HeldData::U8(d) => HeldData::U8(d.clone()),
            HeldData::U16(d) => HeldData::U16(d.clone()),
            HeldData::F32(d) => HeldData::F32(d.clone()),
            _ => panic!("not held as it is"),
        };
        Held { id: crate::ResultId::fresh(), scan: self.scan, det: self.det, bin: self.bin, mean: self.mean.clone(), data, unread: (0, None), totals: None }
    }
}

/// Every frame's values at pattern pixel `p`, added to `out`.
pub(crate) fn add_run(f: &Full, n: usize, p: usize, out: &mut [f32]) {
    let out = super::SharedOut(out.as_mut_ptr());
    let _ = f.pass(n, &|k| k, &Stop::never(), &|| (), &|_, i, fr| {
        // SAFETY: each frame's own position, written by that frame alone.
        unsafe { *out.at(i) += fr.get(p).copied().unwrap_or(0.0) };
    }, &|_| {});
}

/// `image` plus each frame's sum of `pixels` (pixel, weight).
pub(crate) fn add_pixels(f: &Full, image: &mut [f32], pixels: &[(u32, f32)]) {
    let _ = images_into(f, &mut [image], &[pixels], &Stop::never());
}

/// A detector's sum over one frame: `pixels` (pixel, weight) of values `at` gives, in 8 lanes
/// (one chain of adds over a ring of 200,000 pixels was most of a full-size pass).
#[inline(always)]
fn weighted(pixels: &[(u32, f32)], at: impl Fn(usize) -> f32) -> f32 {
    let (c, rest) = pixels.as_chunks::<8>();
    let mut acc = [0f32; 8];
    for ch in c {
        for (a, (p, w)) in acc.iter_mut().zip(ch) {
            *a += at(*p as usize) * w;
        }
    }
    acc.iter().sum::<f32>() + rest.iter().map(|(p, w)| at(*p as usize) * w).sum::<f32>()
}

/// Each of `images` plus each frame's sum over its detector's `pixels`: one pass for them all.
/// 8-bit frames are read as their bytes, never made into numbers whole.
pub(crate) fn images_into(f: &Full, images: &mut [&mut [f32]], dets: &[&[(u32, f32)]], stop: &Stop) -> Result<(), String> {
    let n = images.first().map_or(0, |i| i.len());
    let outs: Vec<super::SharedOut<f32>> = images.iter_mut().map(|i| super::SharedOut(i.as_mut_ptr())).collect();
    let per = f.det()[0] * f.det()[1];
    let dets: Vec<Vec<(u32, f32)>> = dets.iter().map(|d| d.iter().copied().filter(|(p, _)| (*p as usize) < per).collect()).collect();
    f.pass_with(n, stop, &|| (), &|_, i, r| {
        let sums: Vec<f32> = match f.bytes(i, r) {
            Some(b) => dets.iter().map(|d| weighted(d, |p| b[p] as f32)).collect(),
            None => {
                let fr = f.frame(i, r);
                dets.iter().map(|d| weighted(d, |p| fr[p])).collect()
            }
        };
        for (o, s) in outs.iter().zip(sums) {
            // SAFETY: each frame's own position, written by that frame alone.
            unsafe { *o.at(i) += s };
        }
    }, &|_| {})?;
    Ok(())
}

/// Each frame's total.
pub(crate) fn totals(f: &Full, n: usize, stop: &Stop) -> Result<Vec<f32>, String> {
    let mut out = vec![0f32; n];
    let o = super::SharedOut(out.as_mut_ptr());
    f.pass_with(n, stop, &|| (), &|_, i, r| {
        let t = match f.bytes(i, r) {
            Some(b) => b.iter().map(|v| *v as u32).sum::<u32>() as f32,
            None => super::total(f.frame(i, r)) as f32,
        };
        // SAFETY: each frame's own position, written by that frame alone.
        unsafe { *o.at(i) = t };
    }, &|_| {})?;
    Ok(out)
}

/// `sum` plus `sign` times the frames at scan rows `r[0]..r[2]`, columns `r[1]..r[3]`.
pub(crate) fn add_patterns(f: &Full, sw: usize, sum: &mut [f64], r: [usize; 4], sign: f64, stop: &Stop) -> Result<(), String> {
    let [y0, x0, y1, x1] = r;
    let (rw, count) = (x1 - x0, (y1 - y0) * (x1 - x0));
    if f.byte_counts() {
        let s = sum_of_bytes(f, count, &|k| (y0 + k / rw) * sw + x0 + k % rw, stop)?;
        for (a, v) in sum.iter_mut().zip(&s) {
            *a += sign * v;
        }
        return Ok(());
    }
    let len = sum.len();
    let parts = f.pass(count, &|k| (y0 + k / rw) * sw + x0 + k % rw, stop, &|| vec![0f64; len], &|s, _, fr| {
        for (a, v) in s.iter_mut().zip(fr) {
            *a += *v as f64;
        }
    }, &|_| {})?;
    for p in parts {
        for (a, v) in sum.iter_mut().zip(p) {
            *a += sign * v;
        }
    }
    Ok(())
}

/// The mean of every frame as read.
pub(crate) fn mean(f: &Full, n: usize, stop: &Stop) -> Result<Vec<f32>, String> {
    let [dh, dw] = f.det();
    let mut sum = vec![0f64; dh * dw];
    add_patterns(f, n, &mut sum, [0, 0, 1, n], 1.0, stop)?;
    Ok(sum.iter().map(|s| (s / n.max(1) as f64) as f32).collect())
}

/// One core's part of [`sum_of_bytes`].
struct ByteMean {
    /// The frames since the shift last changed, added up as they are stored.
    run: Vec<u32>,
    /// Their shift; `None` before the first.
    at: Option<(i32, i32)>,
    moved: Vec<u32>,
    sum: Vec<f64>,
}

impl ByteMean {
    /// The run so far, moved and binned as each of its frames would be, into the sum.
    fn flush(&mut self, f: &Full) {
        let Some((sx, sy)) = self.at.take() else { return };
        let ([h, w], b, [dh, dw]) = (f.full, f.bin, f.det());
        let src = if (sx, sy) == (0, 0) {
            &self.run
        } else {
            moved(&self.run, &mut self.moved, h, w, sx, sy);
            &self.moved
        };
        for oy in 0..dh {
            for ox in 0..dw {
                let mut t = 0u64;
                for y in oy * b..(oy + 1) * b {
                    t += src[y * w + ox * b..y * w + (ox + 1) * b].iter().map(|v| *v as u64).sum::<u64>();
                }
                self.sum[oy * dw + ox] += t as f64;
            }
        }
        self.run.fill(0);
    }
}

/// The sum of 8-bit frames `idx(0)`, ..., `idx(count - 1)` as read (see [`add_patterns`]):
/// frames with the same shift, one after another (along a scan row a descan's shift changes now
/// and then), added up as they are stored, in whole numbers, and each such run moved and binned
/// once. Every frame was moved, turned into numbers and added into a sum of doubles: the mean of
/// the 17 GB scan centred took 1.7 s, now 0.4. The sums are whole numbers either way: the same to
/// the bit.
fn sum_of_bytes(f: &Full, count: usize, idx: &(dyn Fn(usize) -> usize + Sync), stop: &Stop) -> Result<Vec<f64>, String> {
    let ([h, w], [dh, dw]) = (f.full, f.det());
    let shift = |i: usize| f.shift.as_ref().map_or((0, 0), |s| s.get(i).copied().unwrap_or((0, 0)));
    let parts = f.pass_with(
        count,
        stop,
        &|| ByteMean { run: vec![0; h * w], at: None, moved: Vec::new(), sum: vec![0.0; dh * dw] },
        &|s, k, r| {
            let i = idx(k);
            let at = shift(i);
            if s.at.is_some_and(|a| a != at) {
                s.flush(f);
            }
            s.at = Some(at);
            if let Some(b) = f.stored_bytes(i, r) {
                for (a, v) in s.run.iter_mut().zip(b) {
                    *a += *v as u32;
                }
            }
        },
        &|s| s.flush(f),
    )?;
    let mut sum = vec![0f64; dh * dw];
    for p in parts {
        for (a, v) in sum.iter_mut().zip(&p.sum) {
            *a += v;
        }
    }
    Ok(sum)
}

/// Each group of pattern pixels' summed values over the scan, one run of `n` after another: one
/// pass over the frames, a tile of frames at a time so that each run is written in pieces.
pub(crate) fn runs_of(f: &Full, n: usize, groups: &[Vec<usize>], stop: &Stop) -> Result<Vec<f32>, String> {
    const T: usize = 64;
    let g = groups.len();
    let mut out = vec![0f32; g * n];
    let o = super::SharedOut(out.as_mut_ptr());
    let tiles = n.div_ceil(T);
    let stopped = AtomicBool::new(false);
    (0..tiles).into_par_iter().for_each_init(
        || (Reader::new(), vec![0f32; g * T]),
        |(r, buf), t| {
            if stopped.load(Ordering::Relaxed) || stop.check().is_err() {
                stopped.store(true, Ordering::Relaxed);
                return;
            }
            let (i0, i1) = (t * T, ((t + 1) * T).min(n));
            for i in i0..i1 {
                let fr = f.frame(i, r);
                for (k, grp) in groups.iter().enumerate() {
                    buf[k * T + i - i0] = grp.iter().map(|p| fr.get(*p).copied().unwrap_or(0.0)).sum();
                }
            }
            for k in 0..g {
                // SAFETY: tile t alone writes positions i0..i1 of each run.
                let run = unsafe { std::slice::from_raw_parts_mut(o.at(k * n + i0), i1 - i0) };
                run.copy_from_slice(&buf[k * T..k * T + i1 - i0]);
            }
        },
    );
    if stopped.into_inner() {
        return Err("stopped".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{Data, Detector, Frames, com, reduce};
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A Merlin-like file of 12 x 12 frames on a 5 x 6 scan, `elem` bytes a pixel big-endian
    /// behind 64-byte headers: mostly small counts, now and then a large one, and a bright disc
    /// that drifts across the scan.
    fn file(name: &str, elem: usize) -> (std::path::PathBuf, Arc<Cube>) {
        let dir = std::env::temp_dir().join(format!("stem_full_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scan.mib");
        let (sh, sw, side) = (5usize, 6usize, 12usize);
        let mut bytes = Vec::new();
        let mut s = 11u64;
        for f in 0..sh * sw {
            bytes.extend([b'H'; 64]);
            let (cx, cy) = (4 + f % sw / 2, 5 + f / sw / 2);
            for p in 0..side * side {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let (x, y) = (p % side, p / side);
                let disc = if x.abs_diff(cx) <= 1 && y.abs_diff(cy) <= 1 { 40 } else { 0 };
                let big = if elem > 1 && s >> 58 == 0 { 3000 } else { 0 };
                let v = ((s >> 33) % 3) as u32 + disc + big;
                if elem == 1 {
                    bytes.push(v.min(255) as u8);
                } else {
                    bytes.extend((v as u16).to_be_bytes());
                }
            }
        }
        std::fs::write(&path, bytes).unwrap();
        let px = if elem == 1 { Px::U8 } else { Px::U16 };
        let c = Cube { scan: [sh, sw], det: [side, side], px, scan_step: None, det_step: None, mask: None, quad: false, data: Data::open(&path).unwrap(), frames: Frames::Strided { first: 64, stride: 64 + (side * side * elem) as u64, big: true, skip: 0, row: sw } };
        (dir, Arc::new(c))
    }

    fn close(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= 1e-3 * (1.0 + x.abs().max(y.abs())), "{what} [{i}]: {x} against {y}");
        }
    }

    #[test]
    fn full_size_frames_read_like_the_scan_held_as_it_is() {
        for (name, elem, room) in [("u8", 1usize, u64::MAX), ("u16", 2, u64::MAX), ("file", 1, 0)] {
            let (dir, cube) = file(name, elem);
            let n = cube.frames();
            let (binned, parts) = cube.hold_keeping(2, &Stop::never(), &AtomicUsize::new(0), None, Some(room)).unwrap();
            assert_eq!(binned.det, [6, 6]);
            let parts = parts.expect("kept");
            assert_eq!(parts.packed.is_none(), room == 0, "{name}");
            let fullh = Held::full(cube.clone(), parts);
            assert_eq!(fullh.full_from_file(), Some(room == 0));
            let held = cube.hold(1, &Stop::never(), &AtomicUsize::new(0)).unwrap();
            close(&fullh.mean, &held.mean, "mean");
            for y in 0..5 {
                for x in 0..6 {
                    assert_eq!(fullh.pattern(y, x), held.pattern(y, x), "{name} pattern ({y}, {x})");
                }
            }
            let ring = Detector::ring([12, 12], 6.0, 6.0, 2.0, 5.0);
            let disc = Detector::ring([12, 12], 5.0, 6.0, 0.0, 3.0);
            let (a, b) = (fullh.images(&[ring.clone(), disc.clone()]), held.images_one_by_one(&[ring.clone(), disc.clone()]));
            close(&a[0], &b[0], "ring");
            close(&a[1], &b[1], "disc");
            close(&fullh.image_of(&ring, None, None), &b[0], "image_of");
            close(&fullh.totals(), &held.totals(), "totals");
            // Noted as the frames were read: as a pass over the full-size frames gives them.
            let HeldData::Full(f) = &fullh.data else { panic!("full-size") };
            assert!(fullh.totals.is_some(), "{name}: kept from the hold");
            assert_eq!(fullh.totals(), totals(f, n, &Stop::never()).unwrap(), "{name}");
            for r in [[1, 2, 4, 5], [0, 0, 5, 6], [2, 3, 3, 4]] {
                let (s1, s2) = (fullh.patterns_sum(r, None), held.patterns_sum(r, None));
                close(&s1.iter().map(|v| *v as f32).collect::<Vec<_>>(), &s2.iter().map(|v| *v as f32).collect::<Vec<_>>(), "rectangle");
            }
            let groups = vec![vec![0, 13, 14], vec![77], vec![]];
            close(&fullh.runs_of(&groups, &Stop::never()).unwrap(), &held.runs_of(&groups, &Stop::never()).unwrap(), "runs");
            let mut r1 = vec![0f32; n];
            let mut r2 = vec![0f32; n];
            fullh.add_run(50, &mut r1);
            held.add_run(50, &mut r2);
            close(&r1, &r2, "run");
            // Centred, then binned: as the copies made from the scan held as it is.
            let shift: Vec<(f64, f64)> = (0..n).map(|i| ((i % 6) as f64 / 2.0 - 1.2, (i / 6) as f64 / 2.0 - 1.0)).collect();
            let (fs, hs) = (fullh.shifted(&shift), held.shifted(&shift));
            close(&fs.mean, &hs.mean, "centred mean");
            // 8-bit runs added as whole numbers: the same to the bit as every frame added as read.
            let HeldData::Full(g) = &fs.data else { panic!("full-size") };
            for g in [g.clone(), g.binned(2)] {
                let mut sum = vec![0f64; g.det()[0] * g.det()[1]];
                let mut r = Reader::new();
                for i in 0..n {
                    for (a, v) in sum.iter_mut().zip(g.frame(i, &mut r)) {
                        *a += *v as f64;
                    }
                }
                assert_eq!(mean(&g, n, &Stop::never()).unwrap(), sum.iter().map(|s| (s / n as f64) as f32).collect::<Vec<_>>(), "{name} mean");
                let mut part = vec![0f64; sum.len()];
                add_patterns(&g, 6, &mut part, [1, 2, 4, 5], -1.0, &Stop::never()).unwrap();
                let mut want = vec![0f64; sum.len()];
                for y in 1..4 {
                    for x in 2..5 {
                        for (a, v) in want.iter_mut().zip(g.frame(y * 6 + x, &mut r)) {
                            *a -= *v as f64;
                        }
                    }
                }
                assert_eq!(part, want, "{name} rectangle");
            }
            for (y, x) in [(0, 0), (4, 5), (2, 3)] {
                assert_eq!(fs.pattern(y, x), hs.pattern(y, x), "{name} centred ({y}, {x})");
            }
            let (fb, hb) = (fs.binned(2), hs.binned(2));
            assert_eq!((fb.det, fb.bin), (hb.det, hb.bin));
            close(&fb.mean, &hb.mean, "binned mean");
            assert_eq!(fb.pattern(3, 1), hb.pattern(3, 1), "{name} binned");
            let (c1, c2) = (com::com(&fullh, &disc), com::com(&held, &disc));
            close(&c1.x, &c2.x, "CoM x");
            close(&c1.y, &c2.y, "CoM y");
            // PCA and NMF: the same components (up to sign) and shares.
            for method in [reduce::Method::Pca, reduce::Method::Nmf] {
                let (rf, rh) = (reduce::reduce(&Arc::new(fs.clone_full()), method, 3, None, &Stop::never()).unwrap(), reduce::reduce(&Arc::new(hs.clone_held()), method, 3, None, &Stop::never()).unwrap());
                assert_eq!(rf.det, rh.det);
                if method == reduce::Method::Nmf {
                    // NMF on this small random scan has many equally good answers, and full-size
                    // passes add their sums in an order that changes from run to run: how well
                    // it fits is what must agree.
                    let (a, b) = (rf.misfit.unwrap(), rh.misfit.unwrap());
                    assert!((a - b).abs() < 1e-3 * b.max(1e-6) + 1e-4, "{name} NMF misfit {a} against {b}");
                    continue;
                }
                for (a, b) in rf.weight.iter().zip(&rh.weight) {
                    assert!((a - b).abs() < 1e-3, "{name} {method:?} share {a} against {b}");
                }
                let m = rf.maps[0].iter().zip(&rh.maps[0]).map(|(a, b)| a * b).sum::<f32>().signum();
                close(&rf.maps[0].iter().map(|v| v * m).collect::<Vec<_>>(), &rh.maps[0], "first map");
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn full_size_pca_and_nmf_on_the_card_match_the_scan_held_as_it_is() {
        // Full-size frames go only on a card with memory of its own (not a Mac's, nor built-in
        // graphics, which share main memory).
        let Some(_) = reduce::card().filter(|g| !g.shared_memory) else {
            eprintln!("no graphics card with its own memory: skipped");
            return;
        };
        let (dir, cube) = file("card", 1);
        let n = cube.frames();
        let (_, parts) = cube.hold_keeping(2, &Stop::never(), &AtomicUsize::new(0), None, Some(u64::MAX)).unwrap();
        let fullh = Held::full(cube.clone(), parts.unwrap());
        let held = cube.hold(1, &Stop::never(), &AtomicUsize::new(0)).unwrap();
        let shift: Vec<(f64, f64)> = (0..n).map(|i| ((i % 6) as f64 / 2.0 - 1.2, (i / 6) as f64 / 2.0 - 1.0)).collect();
        let (fs, hs) = (fullh.shifted(&shift), held.shifted(&shift));
        let (fb, hb) = (fs.binned(2), hs.binned(2));
        // A few pixels left out, as hot pixels are.
        let mask = |len: usize| (0..len).map(|j| j % 17 == 3).collect::<Vec<bool>>();
        // Every pixel on the card; then 10 to a piece (128 bytes each), one piece on the card
        // and one in main memory, the processor doing the rest.
        let _turn = reduce::BUDGETS_SET.lock().unwrap_or_else(|e| e.into_inner());
        for part in [false, true] {
            if part {
                fsb_gpu::set_piece_bytes(10 * 128);
                *reduce::TEST_BUDGETS.lock().unwrap() = Some((10 * 128, 10 * 128));
            }
            // As read (bytes as they are, every pixel kept or a few left out), centred (moved),
            // centred and binned (16-bit).
            for (what, f, h, left_out) in [("as read", fullh.clone_full(), held.clone_held(), false), ("as read", fullh.clone_full(), held.clone_held(), true), ("centred", fs.clone_full(), hs.clone_held(), true), ("binned", fb.clone_full(), hb.clone_held(), true)] {
                let (f, h) = (Arc::new(f), Arc::new(h));
                let m = left_out.then(|| mask(f.det[0] * f.det[1]));
                let m = m.as_deref();
                let prep = reduce::prepare(&f, f.bin, m, &Stop::never()).unwrap();
                let (_, c, p) = prep.card().expect("on the card");
                assert_eq!(c < p, part, "{what}: {c} of {p} on the card");
                assert!(prep.made_from(&f, f.bin, m) && !prep.made_from(&f, f.bin * 2, m));
                for method in [reduce::Method::Pca, reduce::Method::Nmf] {
                    let rf = reduce::run(&prep, method, 3, &Stop::never()).unwrap();
                    let rh = reduce::reduce(&h, method, 3, m, &Stop::never()).unwrap();
                    assert!(rf.on != "processor", "{what}");
                    if method == reduce::Method::Nmf {
                        let (a, b) = (rf.misfit.unwrap(), rh.misfit.unwrap());
                        assert!((a - b).abs() < 1e-3 * b.max(1e-6) + 1e-4, "{what} {part} NMF misfit {a} against {b}");
                        continue;
                    }
                    for (a, b) in rf.weight.iter().zip(&rh.weight) {
                        assert!((a - b).abs() < 1e-3, "{what} {part} PCA share {a} against {b}");
                    }
                    let s = rf.maps[0].iter().zip(&rh.maps[0]).map(|(a, b)| a * b).sum::<f32>().signum();
                    close(&rf.maps[0].iter().map(|v| v * s).collect::<Vec<_>>(), &rh.maps[0], "first map");
                    let s = rf.patterns[1].iter().zip(&rh.patterns[1]).map(|(a, b)| a * b).sum::<f32>().signum();
                    close(&rf.patterns[1].iter().map(|v| v * s).collect::<Vec<_>>(), &rh.patterns[1], "second pattern");
                }
            }
        }
        fsb_gpu::set_piece_bytes(u64::MAX);
        *reduce::TEST_BUDGETS.lock().unwrap() = None;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_binning_is_chosen_that_leaves_room_for_the_packed_frames() {
        let (dir, cube) = file("choose", 1);
        // 30 frames of 144 bytes: held as it is 4320 bytes.
        let p = cube.packed_size(8).unwrap();
        assert!(p > 0 && p < 4320, "{p}");
        assert_eq!(cube.bin_with_full(10_000, Some(p)), Some((1, false)));
        // The least binning that leaves room for both.
        let (h2, h4) = (cube.held_size(2), cube.held_size(4));
        assert!(h4 < h2 && h2 < 4320);
        assert_eq!(cube.bin_with_full(h2 + 100, Some(100)), Some((2, true)));
        assert_eq!(cube.bin_with_full(h2 + 99, Some(100)), Some((4, true)));
        // No room for the packed frames at any binning: the least that fits, packed if it can.
        assert_eq!(cube.bin_with_full(h2 + 10, Some(5000)), Some((2, true)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn packing_gives_up_once_the_frames_take_more_than_their_room() {
        let (dir, cube) = file("room", 1);
        let (_, parts) = cube.hold_keeping(2, &Stop::never(), &AtomicUsize::new(0), None, Some(200)).unwrap();
        let parts = parts.unwrap();
        assert!(parts.packed.is_none());
        assert_eq!(parts.mean.len(), 144);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
