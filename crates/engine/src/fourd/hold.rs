//! Reading a cube into memory as the held data.

use super::*;

impl Rank {
    /// Pattern pixel `p` at scan position `i`.
    pub(super) fn at(&self, p: usize, i: usize) -> f32 {
        self.mean[p] + self.patterns.iter().zip(&self.maps).map(|(pat, map)| pat[p] * map[i]).sum::<f32>()
    }

    /// The mean pattern over the scan.
    pub(super) fn mean_pattern(&self, n: usize) -> Vec<f32> {
        let avg: Vec<f32> = self.maps.iter().map(|m| (m.iter().map(|v| *v as f64).sum::<f64>() / n.max(1) as f64) as f32).collect();
        (0..self.mean.len()).map(|p| self.mean[p] + self.patterns.iter().zip(&avg).map(|(pat, a)| pat[p] * a).sum::<f32>()).collect()
    }
}

/// Bytes per held pixel for data of type `px` binned `bin` x `bin`: the smallest type that holds
/// the sums.
pub(super) fn held_bytes(px: Px, bin: usize) -> usize {
    let most = match px {
        Px::U8 => 255,
        Px::U16 => 65535,
        _ => return 4,
    } * bin * bin;
    if most <= 255 { 1 } else if most <= 65535 { 2 } else { 4 }
}

impl Cube {
    /// Memory a held copy binned `bin` x `bin` takes.
    pub fn held_size(&self, bin: usize) -> u64 {
        let bin = bin.max(1);
        (self.frames() as u64).saturating_mul(((self.det[0] / bin) * (self.det[1] / bin) * held_bytes(self.px, bin)) as u64)
    }

    /// The least binning whose held copy fits in `room` bytes, or `None` if even 16 x 16 doesn't.
    pub fn bin_for(&self, room: u64) -> Option<usize> {
        [1, 2, 4, 8, 16].into_iter().find(|b| self.held_size(*b) <= room)
    }

    /// Read every frame into memory, binned `bin` x `bin`. `done` counts the frames read, for a
    /// progress bar; `stop` ends it early with an error.
    pub fn hold(&self, bin: usize, stop: &Stop, done: &std::sync::atomic::AtomicUsize) -> Result<Held, String> {
        self.hold_with(bin, stop, done, None)
    }

    /// As [`Cube::hold`], also writing each pattern's total counts into `sums` (f32 bits, one per
    /// scan position) as it goes, so the summed image can be shown while the file is read.
    pub fn hold_with(&self, bin: usize, stop: &Stop, done: &std::sync::atomic::AtomicUsize, sums: Option<&[std::sync::atomic::AtomicU32]>) -> Result<Held, String> {
        self.hold_keeping(bin, stop, done, sums, None).map(|(h, _)| h)
    }

    /// As [`Cube::hold_with`]; binned, the same read also packs every frame at full size into
    /// at most `keep` bytes of memory (see `packed`) and adds up the full-size mean pattern, for
    /// a full-size copy ([`Held::full`]). The packed frames are `None` if they didn't fit.
    pub fn hold_keeping(&self, bin: usize, stop: &Stop, done: &std::sync::atomic::AtomicUsize, sums: Option<&[std::sync::atomic::AtomicU32]>, keep: Option<u64>) -> Result<(Held, Option<FullParts>), String> {
        let k = keep.filter(|_| bin > 1).map(|room| full::Keep::new(self, room));
        let held = match held_bytes(self.px, bin.max(1)) {
            1 => self.hold_as::<u8>(bin, stop, done, sums, k.as_ref()).map(|(d, h, t)| (h.with(HeldData::U8(d)), t)),
            2 => self.hold_as::<u16>(bin, stop, done, sums, k.as_ref()).map(|(d, h, t)| (h.with(HeldData::U16(d)), t)),
            _ => self.hold_as::<f32>(bin, stop, done, sums, k.as_ref()).map(|(d, h, t)| (h.with(HeldData::F32(d)), t)),
        }?;
        let (held, totals) = held;
        let parts = k.map(|k| {
            let (packed, mean) = k.finish(self.frames());
            FullParts { packed, mean, totals }
        });
        Ok((held, parts))
    }

    /// Holding goes a group of frames at a time, in two stages that overlap from one group to the
    /// next. First every core unpacks frames into the group's buffer, frame after frame (8-bit
    /// counts stay 8-bit), noting each one's total. Then every core takes its own range of pixels
    /// and writes each pixel's run for the group in one piece. Writing the pixel-by-pixel layout straight from single frames scatters
    /// 64-byte pieces over the whole of memory, which is slow on the processor's address
    /// translation (and took twice as long).
    /// Also each full-size frame's total, as [`Held::totals`] gives it for the full-size copy.
    #[allow(clippy::type_complexity)]
    pub(super) fn hold_as<T: Cell>(&self, bin: usize, stop: &Stop, done: &std::sync::atomic::AtomicUsize, sums: Option<&[std::sync::atomic::AtomicU32]>, keep: Option<&full::Keep>) -> Result<(Vec<T>, Held, Vec<f32>), String> {
        use std::sync::atomic::Ordering;
        let bin = bin.max(1);
        let n = self.frames();
        let (dh, dw) = (self.det[0] / bin, self.det[1] / bin);
        let per = dh * dw;
        let mut data: Vec<T> = vec![T::default(); per * n];
        let out = SharedOut(data.as_mut_ptr());
        // Each frame's total and each pixel's sum, added up as the frames go by: they took a pass
        // over the held data each afterwards. In the same order as those passes, so the same to
        // the bit.
        let mut totals = vec![0f32; n];
        let tot_out = SharedOut(totals.as_mut_ptr());
        let mut pixel_sums = vec![0f64; per];
        let sum_out = SharedOut(pixel_sums.as_mut_ptr());
        let group = (GROUP_BYTES / (per * std::mem::size_of::<T>()).max(1)).clamp(64, 8192).min(n.max(1));
        let bytes = matches!(self.px, Px::U8);
        // Frame `i` into `dst`, binned; its total counts.
        // Kept at full size too (packed) when `keep` is given.
        let frame = |i: usize, sc: &mut Scratch, dst: &mut [T]| -> Result<f32, String> {
            let Scratch { raw, stored, f, inflater, packer, .. } = sc;
            let r = self.raw(i, raw, stored, inflater)?;
            Ok(if bytes {
                // 8-bit counts are copied or binned as integers, never through floats.
                if let Some(k) = keep {
                    k.add(i, r, None, packer);
                }
                bin_bytes_into(r, self.det[1], bin, dh, dw, dst);
                r.iter().map(|v| *v as u32).sum::<u32>() as f32
            } else {
                to_f32_into(r, self.px, f);
                if let Some(k) = keep {
                    k.add(i, r, Some(f), packer);
                }
                bin_into(f, self.det[1], bin, dh, dw, dst);
                total(f) as f32
            })
        };
        // A frame that can't be read is left at 0 and counted, so that one bad frame doesn't lose
        // the rest. More than one in a hundred (at least 16) stops the read with the first one's
        // error: the drive has gone, or the file is cut short.
        let unread = std::sync::atomic::AtomicUsize::new(0);
        let first_unread: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let most_unread = (n / 100).max(16);
        // Frame `i`'s total noted; counted as each frame is unpacked, and again as its group is
        // turned round: `done` goes to twice the frames, smoothly (it went in 1 GB steps).
        let mut frame_totals = vec![0f32; n];
        let ft_out = SharedOut(frame_totals.as_mut_ptr());
        let note = |i: usize, total: f32| {
            if let Some(s) = sums.and_then(|s| s.get(i)) {
                s.store(total.to_bits(), Ordering::Relaxed);
            }
            // SAFETY: frame i is noted once, by the task reading it.
            unsafe { *ft_out.at(i) = total };
            done.fetch_add(1, Ordering::Relaxed);
        };
        // One frame read by itself.
        let one = |i: usize, sc: &mut Scratch, dst: &mut [T]| -> Result<(), String> {
            let total = match frame(i, sc, dst) {
                Ok(t) => t,
                Err(e) => {
                    dst.fill(T::default());
                    if let Some(k) = keep {
                        k.add_unread(i, &mut sc.packer);
                    }
                    let k = unread.fetch_add(1, Ordering::Relaxed) + 1;
                    let mut first = first_unread.lock().unwrap();
                    let first = first.get_or_insert_with(|| format!("frame {i}: {e}"));
                    if k > most_unread {
                        return Err(format!("{k} frames can't be read; the first, {first}"));
                    }
                    0.0
                }
            };
            note(i, total);
            Ok(())
        };
        let raw_n = self.det[0] * self.det[1];
        // Stage one: frames g0.. of one group, unpacked into `buf` frame after frame, `RUN` frames
        // to a task. Frames side by side in the file (8-bit, along a scan row of a MIB) come in one
        // read: a read for each 256 KB frame reached 2.2 to 2.9 GB a second from an M4 Pro's disk,
        // 16 at a time 3.9 to 4.5.
        let unpack = |g0: usize, buf: &mut [T]| -> Result<usize, String> {
            let m = group.min(n - g0);
            buf[..m * per].par_chunks_mut(per * RUN).enumerate().try_for_each_init(Scratch::new, |sc, (c, dsts)| -> Result<(), String> {
                let (i0, k) = (g0 + c * RUN, dsts.len() / per);
                let mut j = 0;
                while j < k {
                    stop.check().map_err(|_| "stopped".to_string())?;
                    if bytes {
                        if let Some((block, run, stride)) = self.raw_run(i0 + j, k - j, &mut sc.stored) {
                            for t in 0..run {
                                let r = &block[t * stride..t * stride + raw_n];
                                if let Some(k) = keep {
                                    k.add(i0 + j + t, r, None, &mut sc.packer);
                                }
                                bin_bytes_into(r, self.det[1], bin, dh, dw, &mut dsts[(j + t) * per..(j + t + 1) * per]);
                                note(i0 + j + t, r.iter().map(|v| *v as u32).sum::<u32>() as f32);
                            }
                            j += run;
                            continue;
                        }
                    }
                    one(i0 + j, sc, &mut dsts[j * per..(j + 1) * per])?;
                    j += 1;
                }
                for (t, d) in dsts.chunks(per).enumerate() {
                    // SAFETY: frame i0 + t is this task's alone.
                    unsafe { *tot_out.at(i0 + t) = d.iter().fold(0f32, |a, v| a + v.f()) };
                }
                Ok(())
            })?;
            Ok(m)
        };
        // Stage two: a group's `m` frames turned round into the held data. Tiles of TILE pixels x
        // TILE frames each touch about 2 x TILE pages, which the processor's address translation
        // keeps, and write pieces TILE values long.
        let turn = |g0: usize, m: usize, buf: &[T]| {
            (0..per.div_ceil(TILE)).into_par_iter().for_each(|t| {
                let (p0, p1) = (t * TILE, ((t + 1) * TILE).min(per));
                for f0 in (0..m).step_by(TILE) {
                    let f1 = (f0 + TILE).min(m);
                    for p in p0..p1 {
                        // SAFETY: tile t alone writes pixels p0..p1, and only this group's stretch.
                        let run = unsafe { std::slice::from_raw_parts_mut(out.at(p * n + g0 + f0), f1 - f0) };
                        let sum = unsafe { &mut *sum_out.at(p) };
                        let mut s = *sum;
                        for (k, r) in run.iter_mut().enumerate() {
                            let v = buf[(f0 + k) * per + p];
                            *r = v;
                            s += v.f() as f64;
                        }
                        *sum = s;
                    }
                }
            });
            done.fetch_add(m, Ordering::Relaxed);
        };
        // The two stages overlap: one group turns round while the next unpacks.
        let (mut a, mut b) = (vec![T::default(); group * per], vec![T::default(); group * per]);
        let mut last: Option<(usize, usize)> = None;
        for g0 in (0..n).step_by(group) {
            let (ra, _) = rayon::join(|| unpack(g0, &mut a), || {
                if let Some((p0, pm)) = last {
                    turn(p0, pm, &b);
                }
            });
            last = Some((g0, ra?));
            std::mem::swap(&mut a, &mut b);
        }
        if let Some((p0, pm)) = last {
            turn(p0, pm, &b);
        }
        let mean: Vec<f32> = pixel_sums.iter().map(|s| (s / n.max(1) as f64) as f32).collect();
        let unread = (unread.into_inner(), first_unread.into_inner().unwrap_or(None));
        Ok((data, Held { id: crate::ResultId::fresh(), scan: self.scan, det: [dh, dw], bin, mean, data: HeldData::U8(Vec::new()), unread, totals: Some(totals) }, frame_totals))
    }
}

impl<T> SharedOut<T> {
    pub(super) fn at(self, i: usize) -> *mut T {
        // SAFETY: callers stay inside the allocation.
        unsafe { self.0.add(i) }
    }
}

/// The spacing of the patterns `coarse_sums` reads on an `sh` x `sw` scan: the smallest whose grid
/// has at most `most` of them. From the total alone, a scan of one row came out with a row of
/// samples far too long (16,250 reads instead of about 4,096 for 65,000 frames).
pub(super) fn coarse_step(sh: usize, sw: usize, most: usize) -> usize {
    let most = most.max(1);
    let mut step = ((sh * sw) as f64 / most as f64).sqrt().ceil().max(1.0) as usize;
    while sh.div_ceil(step) * sw.div_ceil(step) > most {
        step += 1;
    }
    step
}

/// A pattern's total in 8 lanes (one chain of adds was 40 % of opening a small 4D file): the same
/// for whole-number counts, which are exact either way.
pub(super) fn total(f: &[f32]) -> f64 {
    let (c, rest) = f.as_chunks::<8>();
    let mut acc = [0f64; 8];
    for a in c {
        for l in 0..8 {
            acc[l] += a[l] as f64;
        }
    }
    acc.iter().sum::<f64>() + rest.iter().map(|v| *v as f64).sum::<f64>()
}
