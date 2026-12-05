//! Reading a cube's patterns and detector sums straight from the file.

use super::*;

impl Detector {
    /// The same detector without the pixels `mask` leaves out (hot pixels, a Merlin Quad's cross).
    pub fn without(mut self, mask: Option<&[bool]>) -> Self {
        if let Some(m) = mask {
            self.pixels.retain(|(i, _)| !m.get(*i as usize).copied().unwrap_or(false));
        }
        self
    }

    /// Every pixel whose centre is at least `r0` and less than `r1` pixels from (`cx`, `cy`):
    /// a disc (bright field) when `r0` is 0, a ring (annular dark field) otherwise.
    pub fn ring(det: [usize; 2], cx: f64, cy: f64, r0: f64, r1: f64) -> Self {
        let (h, w) = (det[0], det[1]);
        let mut pixels = Vec::new();
        let (y0, y1) = (((cy - r1).floor().max(0.0)) as usize, ((cy + r1).ceil().max(0.0) as usize).min(h));
        let (x0, x1) = (((cx - r1).floor().max(0.0)) as usize, ((cx + r1).ceil().max(0.0) as usize).min(w));
        for y in y0..y1 {
            for x in x0..x1 {
                let d = (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy);
                if d >= r0 && d < r1 {
                    pixels.push(((y * w + x) as u32, 1.0));
                }
            }
        }
        Detector { pixels }
    }
}

impl Cube {
    /// A file of frames one after another from byte `first`, scan row after scan row, each
    /// pattern's pixels row after row, most significant byte first when `big` (a NumPy file).
    pub(crate) fn of_frames(path: &Path, scan: [usize; 2], det: [usize; 2], px: Px, first: u64, big: bool) -> Result<Cube, String> {
        let stride = (det[0] * det[1] * px.bytes()) as u64;
        let data = Data::open(path)?;
        if first + stride * (scan[0] * scan[1]) as u64 > data.len {
            return Err("the file is shorter than its header says".into());
        }
        Ok(Cube { scan, det, px, scan_step: None, det_step: None, mask: None, quad: false, data, frames: Frames::Strided { first, stride, big, skip: 0, row: scan[1] } })
    }

    /// Frames already read into memory: `values` holds each pattern after the last, scan row after
    /// scan row. The file stays open, as for every 4D file.
    pub(crate) fn of_values(path: &Path, scan: [usize; 2], det: [usize; 2], values: Vec<f32>) -> Result<Cube, String> {
        if values.len() != scan[0] * scan[1] * det[0] * det[1] {
            return Err("the frames don't fill the scan".into());
        }
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Cube { scan, det, px: Px::F32, scan_step: None, det_step: None, mask: None, quad: false, data: Data::open(path)?, frames: Frames::Memory(bytes) })
    }

    /// Read through a memory map (an internal disk on Windows, once [`Cube::map_now`]), not file
    /// handles.
    pub fn mapped(&self) -> bool {
        self.data.mapped().is_some()
    }

    /// Map the file, where that is safe and helps (Windows, an internal disk): it is about to be
    /// read over and over. See [`Data`].
    pub fn map_now(&self) {
        self.data.map_now();
    }

    pub fn frames(&self) -> usize {
        self.scan[0] * self.scan[1]
    }

    /// Read a file of frames one after another as a scan of `rows` x `cols` from frame `skip`,
    /// every row `cols` frames long. Files of chunks keep their own shape.
    pub fn set_scan(&mut self, rows: usize, cols: usize, skip: usize) {
        if let Frames::Strided { skip: s, row, .. } = &mut self.frames {
            (*s, *row) = (skip, cols);
            self.scan = [rows, cols];
        }
    }

    /// The mask on patterns binned `bin` x `bin`: the file's, and if `cross` is given, the rows
    /// and columns within `cross` pixels of the pattern's middle (the Merlin Quad's cross; 1
    /// takes the two middle rows and columns). A binned pixel is left out if any pixel in it is.
    pub fn mask_binned(&self, bin: usize, cross: Option<usize>) -> Option<Vec<bool>> {
        if self.mask.is_none() && cross.is_none_or(|c| c == 0) {
            return None;
        }
        let bin = bin.max(1);
        let (h, w) = (self.det[0], self.det[1]);
        let (dh, dw) = (h / bin, w / bin);
        let in_cross = |v: usize, side: usize| cross.is_some_and(|c| c > 0 && v + c >= side / 2 && v < side / 2 + c);
        let mut out = vec![false; dh * dw];
        for y in 0..dh * bin {
            for x in 0..dw * bin {
                if self.mask.as_ref().is_some_and(|m| m[y * w + x]) || in_cross(y, h) || in_cross(x, w) {
                    out[(y / bin) * dw + x / bin] = true;
                }
            }
        }
        Some(out)
    }

    /// Frames `i` to `i + k` (as many of them as are in `i`'s scan row) in one read, where they
    /// lie one after another in the file in their own byte order: the bytes, how many frames, and
    /// the distance between frames. `None` for anything else, or when the read fails (each frame
    /// is then read by itself, and any it can't read is counted).
    pub(super) fn raw_run<'a>(&'a self, i: usize, k: usize, buf: &'a mut Vec<u8>) -> Option<(&'a [u8], usize, usize)> {
        let Frames::Strided { first, stride, big, skip, row } = &self.frames else { return None };
        let sw = self.scan[1].max(1);
        let k = k.min(sw - i % sw).min(self.frames().saturating_sub(i));
        if k < 2 || *big && self.px.bytes() > 1 {
            return None;
        }
        let n = (self.det[0] * self.det[1] * self.px.bytes()) as u64;
        let f = skip + (i / sw) * row + i % sw;
        let len = (k as u64 - 1) * stride + n;
        let bytes = self.data.bytes(first + f as u64 * stride, len, buf).ok()?;
        Some((bytes, k, *stride as usize))
    }

    /// The pixel bytes of frame `i` (scan row-major), little-endian, filters undone: straight from
    /// the file's map when they can be, else in `raw` (with `stored` for the bytes as stored).
    /// Reusing the buffers matters: 32 cores each allocating a megabyte a frame wait for one
    /// another in the allocator.
    pub(super) fn raw<'a>(&'a self, i: usize, raw: &'a mut Vec<u8>, stored: &'a mut Vec<u8>, inflater: &mut flate2::Decompress) -> Result<&'a [u8], String> {
        let n = self.det[0] * self.det[1] * self.px.bytes();
        Ok(match &self.frames {
            Frames::Chunks { at, deflate, shuffle, blosc } => {
                let (addr, size) = *at.get(i).ok_or("no such frame")?;
                let stored = self.data.bytes(addr, size, stored)?;
                if let Some(b) = blosc {
                    raw.resize(n, 0);
                    let got = rust_hdf5::format::messages::filter::reverse_filters_masked_into(&b.pipeline, stored, b.skipped[i], raw).map_err(|e| format!("can't decompress frame {i}: {e}"))?;
                    if got != n {
                        return Err(format!("frame {i} holds {got} bytes, not {n}"));
                    }
                    return Ok(raw);
                }
                if *deflate {
                    raw.resize(n, 0);
                    inflater.reset(true);
                    let r = inflater.decompress(stored, raw, flate2::FlushDecompress::Finish).map_err(|e| format!("can't decompress frame {i}: {e}"))?;
                    if inflater.total_out() < n as u64 || r == flate2::Status::BufError {
                        return Err(format!("frame {i} holds {} bytes, not {n}", inflater.total_out()));
                    }
                } else {
                    if stored.len() < n {
                        return Err(format!("frame {i} holds {} bytes, not {n}", stored.len()));
                    }
                    raw.clear();
                    raw.extend_from_slice(&stored[..n]);
                }
                if *shuffle && self.px.bytes() > 1 {
                    *raw = unshuffle(raw, self.px.bytes());
                }
                raw
            }
            Frames::Memory(all) => all.get(i * n..(i + 1) * n).ok_or("no such frame")?,
            Frames::Strided { first, stride, big, skip, row } => {
                if i >= self.frames() {
                    return Err("no such frame".into());
                }
                let f = skip + (i / self.scan[1]) * row + i % self.scan[1];
                let pos = first + f as u64 * stride;
                if *big && self.px.bytes() > 1 {
                    let at = self.data.bytes(pos, n as u64, stored)?;
                    raw.clear();
                    raw.extend_from_slice(at);
                    for c in raw.chunks_exact_mut(self.px.bytes()) {
                        c.reverse();
                    }
                    raw
                } else {
                    self.data.bytes(pos, n as u64, raw)?
                }
            }
        })
    }

    /// Frame `i` (scan row-major) into `s.f` as numbers, detector rows x columns.
    pub(super) fn decode(&self, i: usize, s: &mut Scratch) -> Result<(), String> {
        let r = self.raw(i, &mut s.raw, &mut s.stored, &mut s.inflater)?;
        to_f32_into(r, self.px, &mut s.f);
        Ok(())
    }

    /// Frame `i` (scan row-major) as numbers, detector rows x columns.
    pub fn frame(&self, i: usize) -> Result<Vec<f32>, String> {
        let mut s = Scratch::new();
        self.decode(i, &mut s)?;
        Ok(s.f.clone())
    }

    /// The pattern at scan row `y`, column `x`.
    pub fn pattern(&self, y: usize, x: usize) -> Result<Vec<f32>, String> {
        if y >= self.scan[0] || x >= self.scan[1] {
            return Err("outside the scan".into());
        }
        self.frame(y * self.scan[1] + x)
    }

    /// Each pattern's total counts, as a scan image, from about `most` patterns spread over the
    /// scan: each one fills the square of scan positions around it. What a 4D file shows as soon
    /// as it opens, and its thumbnail; holding the file gives the exact totals.
    pub fn coarse_sums(&self, most: usize, stop: &Stop) -> Result<Vec<f32>, String> {
        let [sh, sw] = self.scan;
        let step = coarse_step(sh, sw, most);
        let (gh, gw) = (sh.div_ceil(step), sw.div_ceil(step));
        let got: Vec<Result<f32, String>> = (0..gh * gw)
            .into_par_iter()
            .map_init(Scratch::new, |sc, g| -> Result<f32, String> {
                stop.check().map_err(|_| "stopped".to_string())?;
                let (y, x) = ((g / gw) * step + step / 2, (g % gw) * step + step / 2);
                self.decode(y.min(sh - 1) * sw + x.min(sw - 1), sc)?;
                Ok(total(&sc.f) as f32)
            })
            .collect();
        // A frame that can't be read shows as 0, as when holding; only none at all, or Stop, fails.
        if stop.check().is_err() {
            return Err("stopped".into());
        }
        if let Some(Err(e)) = got.iter().find(|r| r.is_err()).filter(|_| got.iter().all(|r| r.is_err())) {
            return Err(e.clone());
        }
        let picked: Vec<f32> = got.into_iter().map(|r| r.unwrap_or(0.0)).collect();
        Ok((0..sh * sw).map(|i| picked[(i / sw / step) * gw + (i % sw) / step]).collect())
    }

    /// Each pattern's total counts, as a scan image, from every pattern.
    pub fn sums(&self, stop: &Stop) -> Result<Vec<f32>, String> {
        let n = self.frames();
        let mut out = vec![0f32; n];
        out.par_chunks_mut(BLOCK).enumerate().try_for_each_init(Scratch::new, |sc, (k, part)| -> Result<(), String> {
            stop.check().map_err(|_| "stopped".to_string())?;
            for (j, o) in part.iter_mut().enumerate() {
                self.decode(k * BLOCK + j, sc)?;
                *o = total(&sc.f) as f32;
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Every frame read once: each detector's scan image and the mean pattern. Scan rows are
    /// shared out over the cores; `stop` ends it early with an error.
    pub fn pass(&self, dets: &[Detector], stop: &Stop) -> Result<Pass, String> {
        // A pass over the whole file, without holding it: mapped, where that helps (see `Data`).
        self.map_now();
        let [sh, sw] = self.scan;
        let np = self.det[0] * self.det[1];
        let nd = dets.len();
        // Per row: its pixels of each image, and that row's sum of patterns.
        let rows: Vec<(Vec<f32>, Vec<f64>)> = (0..sh)
            .into_par_iter()
            .map(|y| -> Result<(Vec<f32>, Vec<f64>), String> {
                stop.check().map_err(|_| "stopped".to_string())?;
                let mut img = vec![0f32; nd * sw];
                let mut sum = vec![0f64; np];
                let mut sc = Scratch::new();
                for x in 0..sw {
                    self.decode(y * sw + x, &mut sc)?;
                    let f = &sc.f;
                    for (s, v) in sum.iter_mut().zip(f) {
                        *s += *v as f64;
                    }
                    for (k, d) in dets.iter().enumerate() {
                        img[k * sw + x] = d.pixels.iter().map(|(p, wt)| f.get(*p as usize).copied().unwrap_or(0.0) * wt).sum();
                    }
                }
                Ok((img, sum))
            })
            .collect::<Result<_, _>>()?;
        let mut images = vec![vec![0f32; sh * sw]; nd];
        let mut total = vec![0f64; np];
        for (y, (img, sum)) in rows.into_iter().enumerate() {
            for k in 0..nd {
                images[k][y * sw..(y + 1) * sw].copy_from_slice(&img[k * sw..(k + 1) * sw]);
            }
            for (t, s) in total.iter_mut().zip(&sum) {
                *t += s;
            }
        }
        let n = (sh * sw).max(1) as f64;
        Ok(Pass { images, mean: total.iter().map(|t| (t / n) as f32).collect() })
    }
}

impl Scratch {
    pub(super) fn new() -> Self {
        SPARE_SCRATCH.with(|s| s.borrow_mut().take()).unwrap_or_else(|| Scratch { raw: Vec::new(), stored: Vec::new(), f: Vec::new(), inflater: flate2::Decompress::new(true), packer: None, recycle: true })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if !self.recycle {
            return;
        }
        // Kept if the thread has none spare; otherwise let go. The thread's own going away
        // (`try_with` fails then) lets it go too.
        let _ = SPARE_SCRATCH.try_with(|s| {
            if let Ok(mut s) = s.try_borrow_mut() {
                if s.is_none() {
                    *s = Some(Scratch {
                        raw: std::mem::take(&mut self.raw),
                        stored: std::mem::take(&mut self.stored),
                        f: std::mem::take(&mut self.f),
                        inflater: std::mem::replace(&mut self.inflater, flate2::Decompress::new(true)),
                        packer: self.packer.take(),
                        recycle: true,
                    });
                }
            }
        });
    }
}
