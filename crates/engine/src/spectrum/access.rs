//! Reading a cube within a memory limit: single spectra, summed spectra and energy-window images.
//!
//! Scan rows are the unit of reading, because Velox stores one chunk per row. Work is split into
//! sections of rows, one read buffer each, so the number of buffers respects the memory limit.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use super::store::Backing;
use super::velox::EelsSignal;
use super::{Control, Rect, Result, SpectrumError as E};
use crate::reader::Px;

macro_rules! each_px {
    ($px:expr, $t:ident => $body:expr) => {
        match $px {
            Px::U8 => { type $t = u8; $body }
            Px::I8 => { type $t = i8; $body }
            Px::U16 => { type $t = u16; $body }
            Px::I16 => { type $t = i16; $body }
            Px::U32 => { type $t = u32; $body }
            Px::I32 => { type $t = i32; $body }
            Px::F32 => { type $t = f32; $body }
            Px::F64 => { type $t = f64; $body }
        }
    };
}

pub(super) fn to_f32(px: Px, b: &[u8], out: &mut [f32]) {
    each_px!(px, T => {
        for (o, c) in out.iter_mut().zip(b.chunks_exact(size_of::<T>())) {
            *o = T::from_le_bytes(c.try_into().unwrap()) as f32;
        }
    })
}

fn to_f64(px: Px, b: &[u8], out: &mut [f64]) {
    each_px!(px, T => {
        for (o, c) in out.iter_mut().zip(b.chunks_exact(size_of::<T>())) {
            *o = T::from_le_bytes(c.try_into().unwrap()) as f64;
        }
    })
}

/// Add a block of whole spectra to a per-channel sum.
fn add_spectra(px: Px, b: &[u8], ne: usize, sum: &mut [f64]) {
    each_px!(px, T => {
        for s in b.chunks_exact(ne * size_of::<T>()) {
            for (o, c) in sum.iter_mut().zip(s.chunks_exact(size_of::<T>())) {
                *o += T::from_le_bytes(c.try_into().unwrap()) as f64;
            }
        }
    })
}

fn sum_bytes(px: Px, b: &[u8]) -> f64 {
    each_px!(px, T => {
        let mut s = 0.0f64;
        for c in b.chunks_exact(size_of::<T>()) {
            s += T::from_le_bytes(c.try_into().unwrap()) as f64;
        }
        s
    })
}

fn stop(ctl: &Control) -> Result<()> {
    ctl.check().map_err(E::from)
}

/// Rows per section: as many sections as there are threads and buffers the limit allows.
fn rows_per_section(rows: usize, row_bytes: usize, limit: usize, what: &str) -> Result<usize> {
    if row_bytes > limit {
        return Err(E::OverMemory { what: what.to_string(), need: row_bytes as u64, limit: limit as u64 });
    }
    let sections = (limit / row_bytes.max(1)).clamp(1, rayon::current_num_threads().max(1));
    Ok(rows.div_ceil(sections).max(1))
}

impl EelsSignal {
    /// The spectrum at one scan position, in raw detector values.
    pub fn spectrum(&self, x: usize, y: usize) -> Result<Vec<f64>> {
        Rect { x, y, w: 1, h: 1 }.check(self.nx, self.ny)?;
        let mut b = vec![0u8; self.store.spectrum_bytes()];
        self.store.read(y, x, 1, &mut b)?;
        let mut out = vec![0.0; self.ne];
        to_f64(self.px, &b, &mut out);
        Ok(out)
    }

    /// The summed spectrum of a rectangle. Use `Rect::full` for the whole image.
    pub fn sum_spectrum(&self, rect: Rect, memory_limit: usize, ctl: &Control) -> Result<Vec<f64>> {
        rect.check(self.nx, self.ny)?;
        if let Some(s) = self.quick_sum(rect, ctl)? {
            return Ok(s);
        }
        let row_bytes = rect.w * self.store.spectrum_bytes();
        let per = rows_per_section(rect.h, row_bytes.saturating_add(self.ne.saturating_mul(8)), memory_limit, "Summing spectra")?;
        let done = AtomicUsize::new(0);
        let sections: Vec<Range<usize>> = (0..rect.h).step_by(per).map(|a| rect.y + a..rect.y + (a + per).min(rect.h)).collect();
        let parts: Vec<Vec<f64>> = sections
            .into_par_iter()
            .map(|ys| -> Result<Vec<f64>> {
                let mut buf = vec![0u8; row_bytes];
                let mut acc = vec![0.0f64; self.ne];
                for y in ys {
                    stop(ctl)?;
                    self.store.read(y, rect.x, rect.w, &mut buf)?;
                    add_spectra(self.px, &buf, self.ne, &mut acc);
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    ctl.report("summing spectra", d as f64 / rect.h as f64);
                }
                Ok(acc)
            })
            .collect::<Result<_>>()?;
        let mut out = vec![0.0f64; self.ne];
        for p in parts {
            out.iter_mut().zip(&p).for_each(|(o, v)| *o += v);
        }
        Ok(out)
    }

    /// An energy-window image read directly from the file: the sum of `channels` at each pixel of
    /// `rect`, row after row. For repeated windows, build an [`EnergyIndex`].
    pub fn window_image(&self, rect: Rect, channels: Range<usize>, memory_limit: usize, ctl: &Control) -> Result<Vec<f64>> {
        rect.check(self.nx, self.ny)?;
        self.check_channels(&channels)?;
        let bytes = rect.pixels().saturating_mul(8);
        if bytes > memory_limit {
            return Err(E::OverMemory { what: "This energy-window image".into(), need: bytes as u64, limit: memory_limit as u64 });
        }
        let mut out = vec![0.0f64; rect.pixels()];
        self.add_windows(rect, &[channels], &mut out, memory_limit - bytes, ctl)?;
        Ok(out)
    }

    pub(super) fn check_channels(&self, c: &Range<usize>) -> Result<()> {
        if c.start < c.end && c.end <= self.ne {
            Ok(())
        } else {
            Err(E::Invalid(format!("channels {}..{} are outside the {} energy channels", c.start, c.end, self.ne)))
        }
    }

    /// The summed spectrum of a rectangle of events or components, without reading whole
    /// spectra; `None` for a cube stored as numbers.
    fn quick_sum(&self, rect: Rect, ctl: &Control) -> Result<Option<Vec<f64>>> {
        match &self.store.data {
            Backing::Events { starts, ch } => {
                let parts = (rect.y..rect.y + rect.h)
                    .into_par_iter()
                    .map(|y| -> Result<Vec<f64>> {
                        stop(ctl)?;
                        let mut acc = vec![0.0f64; self.ne];
                        let (a, b) = (starts[y * self.nx + rect.x] as usize, starts[y * self.nx + rect.x + rect.w] as usize);
                        for &c in &ch[a..b] {
                            acc[c as usize] += 1.0;
                        }
                        Ok(acc)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut out = vec![0.0f64; self.ne];
                for p in parts {
                    out.iter_mut().zip(&p).for_each(|(o, v)| *o += v);
                }
                Ok(Some(out))
            }
            Backing::Rank { spectra, maps } => {
                stop(ctl)?;
                let mut out = vec![0.0f64; self.ne];
                for (sp, m) in spectra.iter().zip(maps) {
                    let w: f64 = (rect.y..rect.y + rect.h).map(|y| m[y * self.nx + rect.x..y * self.nx + rect.x + rect.w].iter().map(|&v| v as f64).sum::<f64>()).sum();
                    out.iter_mut().zip(sp).for_each(|(o, &p)| *o += w * p as f64);
                }
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }

    /// Whether energy windows and sums are quick without an [`EnergyIndex`]: events and
    /// components are added up where they are, without reading whole spectra.
    pub fn quick_windows(&self) -> bool {
        matches!(self.store.data, Backing::Events { .. } | Backing::Rank { .. })
    }

    /// This cube with each spectrum moved along the energy axis by `by[i]` channels (one value for
    /// each scan position): read through the original, as 32-bit floats, linearly between
    /// channels, zero where the move runs off the ends. Nothing is read until the cube is.
    pub fn shifted(self: &std::sync::Arc<Self>, by: Vec<f32>) -> EelsSignal {
        EelsSignal {
            id: self.id.clone(),
            title: self.title.clone(),
            kind: self.kind,
            nx: self.nx,
            ny: self.ny,
            ne: self.ne,
            px: Px::F32,
            energy: self.energy.clone(),
            spatial: self.spatial.clone(),
            acquisition: self.acquisition.clone(),
            missing_rows: self.missing_rows,
            notes: self.notes.clone(),
            metadata: self.metadata.clone(),
            store: super::store::Store { px: Px::F32, nx: self.nx, ne: self.ne, data: Backing::Shifted { inner: self.clone(), by: std::sync::Arc::new(by) } },
        }
    }

    /// This cube with a power-law background taken off each spectrum (see `Backing::Background`):
    /// read through the original, as 32-bit floats. Nothing is read until the cube is.
    pub fn background_removed(self: &std::sync::Arc<Self>, a: Vec<f32>, r: Vec<f32>, first: usize) -> EelsSignal {
        EelsSignal {
            id: self.id.clone(),
            title: self.title.clone(),
            kind: self.kind,
            nx: self.nx,
            ny: self.ny,
            ne: self.ne,
            px: Px::F32,
            energy: self.energy.clone(),
            spatial: self.spatial.clone(),
            acquisition: self.acquisition.clone(),
            missing_rows: self.missing_rows,
            notes: self.notes.clone(),
            metadata: self.metadata.clone(),
            store: super::store::Store { px: Px::F32, nx: self.nx, ne: self.ne, data: Backing::Background { inner: self.clone(), a: std::sync::Arc::new(a), r: std::sync::Arc::new(r), first } },
        }
    }

    /// This cube less components: each of `spectra` (one value per channel of this cube) times its
    /// map in `maps` (one value per scan position) taken off. Read through the original, as 32-bit
    /// floats. Nothing is read until the cube is.
    pub fn less(self: &std::sync::Arc<Self>, spectra: Vec<Vec<f32>>, maps: Vec<Vec<f32>>, what: &str) -> EelsSignal {
        EelsSignal {
            id: self.id.clone(),
            title: format!("{} {what}", self.title),
            kind: self.kind,
            nx: self.nx,
            ny: self.ny,
            ne: self.ne,
            px: Px::F32,
            energy: self.energy.clone(),
            spatial: self.spatial.clone(),
            acquisition: self.acquisition.clone(),
            missing_rows: self.missing_rows,
            notes: self.notes.clone(),
            metadata: self.metadata.clone(),
            store: super::store::Store { px: Px::F32, nx: self.nx, ne: self.ne, data: Backing::Less { inner: self.clone(), spectra: std::sync::Arc::new(spectra), maps: std::sync::Arc::new(maps) } },
        }
    }

    /// Memory this cube's numbers take in the program: none when they are read from the file.
    pub fn memory_bytes(&self) -> usize {
        self.store.memory_bytes()
    }

    /// Add the sum over each channel range to `out`, one value per pixel of `rect`.
    fn add_windows(&self, rect: Rect, ranges: &[Range<usize>], out: &mut [f64], memory_limit: usize, ctl: &Control) -> Result<()> {
        match &self.store.data {
            Backing::Events { starts, ch } => {
                return out.par_chunks_mut(rect.w).enumerate().try_for_each(|(r, line)| -> Result<()> {
                    stop(ctl)?;
                    for (k, o) in line.iter_mut().enumerate() {
                        let i = (rect.y + r) * self.nx + rect.x + k;
                        let n = ch[starts[i] as usize..starts[i + 1] as usize].iter().filter(|&&c| ranges.iter().any(|g| g.contains(&(c as usize)))).count();
                        *o += n as f64;
                    }
                    Ok(())
                });
            }
            Backing::Rank { spectra, maps } => {
                stop(ctl)?;
                let w: Vec<f64> = spectra.iter().map(|sp| ranges.iter().map(|g| sp[g.clone()].iter().map(|&v| v as f64).sum::<f64>()).sum()).collect();
                out.par_chunks_mut(rect.w).enumerate().for_each(|(r, line)| {
                    for (k, o) in line.iter_mut().enumerate() {
                        let i = (rect.y + r) * self.nx + rect.x + k;
                        *o += maps.iter().zip(&w).map(|(m, &w)| m[i] as f64 * w).sum::<f64>();
                    }
                });
                return Ok(());
            }
            _ => {}
        }
        let row_bytes = rect.w * self.store.spectrum_bytes();
        let per = rows_per_section(rect.h, row_bytes, memory_limit, "Reading this energy window")?;
        let b = self.px.bytes();
        let sb = self.store.spectrum_bytes();
        let done = AtomicUsize::new(0);
        out.par_chunks_mut(per * rect.w).enumerate().try_for_each(|(s, part)| -> Result<()> {
            let mut buf = vec![0u8; row_bytes];
            for (r, line) in part.chunks_mut(rect.w).enumerate() {
                stop(ctl)?;
                self.store.read(rect.y + s * per + r, rect.x, rect.w, &mut buf)?;
                for (o, sp) in line.iter_mut().zip(buf.chunks_exact(sb)) {
                    for c in ranges {
                        *o += sum_bytes(self.px, &sp[c.start * b..c.end * b]);
                    }
                }
                let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                ctl.report("reading energy window", d as f64 / rect.h as f64);
            }
            Ok(())
        })
    }
}

/// How an energy-window image was made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowInfo {
    /// The channels actually summed.
    pub channels: Range<usize>,
    /// True when these are exactly the channels asked for.
    pub exact: bool,
}

/// Running totals along energy: one plane per stop.
enum Planes {
    /// Whole numbers that always fit: 8-bit and 16-bit data.
    U32(Vec<u32>),
    F64(Vec<f64>),
}

trait Total: Copy + Default + Send + Sync {
    const BYTES: usize;
    fn sum_of(px: Px, b: &[u8]) -> Self;
    fn plus(self, o: Self) -> Self;
    fn gap(hi: Self, lo: Self) -> f64;
}

impl Total for u32 {
    const BYTES: usize = 4;
    fn sum_of(px: Px, b: &[u8]) -> u32 {
        match px {
            Px::U8 => b.iter().map(|&v| v as u32).sum(),
            _ => b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).sum(),
        }
    }
    fn plus(self, o: u32) -> u32 {
        self + o
    }
    fn gap(hi: u32, lo: u32) -> f64 {
        (hi - lo) as f64
    }
}

impl Total for f64 {
    const BYTES: usize = 8;
    fn sum_of(px: Px, b: &[u8]) -> f64 {
        sum_bytes(px, b)
    }
    fn plus(self, o: f64) -> f64 {
        self + o
    }
    fn gap(hi: f64, lo: f64) -> f64 {
        hi - lo
    }
}

/// A precomputed table of running totals along energy, so that a window image is the difference
/// of two stored planes.
///
/// With room for every channel (`step` 1) all windows are exact. With less memory only every
/// `step`-th channel is stored: [`window_into`](Self::window_into) then moves the window's edges
/// to the nearest stored channels and says so, which stays fast while dragging, and
/// [`exact_window`](Self::exact_window) reads the remaining channels from the file.
pub struct EnergyIndex {
    nx: usize,
    ny: usize,
    ne: usize,
    step: usize,
    /// Channels with a stored plane: 0, step, 2 step, ..., ne.
    stops: Vec<usize>,
    planes: Planes,
    total: Vec<f64>,
}

impl EnergyIndex {
    /// Build the table in one pass over the cube, using at most `memory_limit` bytes.
    pub fn build(signal: &EelsSignal, memory_limit: usize, ctl: &Control) -> Result<EnergyIndex> {
        let (nx, ny, ne) = (signal.nx, signal.ny, signal.ne);
        let row_bytes = nx * signal.store.spectrum_bytes();
        let compact = matches!(signal.px, Px::U8 | Px::U16) && (ne as u64) * 65535 <= u32::MAX as u64;
        let elem = if compact { u32::BYTES } else { f64::BYTES };
        // Each section holds one row buffer and one running sum spectrum.
        let section_bytes = row_bytes.saturating_add(ne.saturating_mul(8));
        let (step, stops) = choose_stops(nx * ny, ne, elem, section_bytes, memory_limit)?;
        let budget = memory_limit - (nx * ny).saturating_mul(stops.len()).saturating_mul(elem);
        let per = rows_per_section(ny, section_bytes, budget, "Building the energy table")?;
        let (planes, total) = if compact {
            let (d, t) = fill_planes::<u32>(signal, &stops, per, ctl)?;
            (Planes::U32(d), t)
        } else {
            let (d, t) = fill_planes::<f64>(signal, &stops, per, ctl)?;
            (Planes::F64(d), t)
        };
        ctl.report("energy table done", 1.0);
        Ok(EnergyIndex { nx, ny, ne, step, stops, planes, total })
    }

    /// Stored channel spacing. 1 means every window is exact.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Memory held by the table, in bytes.
    pub fn memory_bytes(&self) -> usize {
        let n = match &self.planes {
            Planes::U32(v) => v.len() * 4,
            Planes::F64(v) => v.len() * 8,
        };
        n + self.total.len() * 8 + self.stops.len() * size_of::<usize>()
    }

    /// The summed spectrum of the whole image, which building the table has already worked out.
    pub fn total_spectrum(&self) -> &[f64] {
        &self.total
    }

    /// The nearest stored channel.
    fn nearest_stop(&self, c: usize) -> usize {
        let i = self.stops.partition_point(|&s| s < c);
        if i == 0 {
            return 0;
        }
        if i == self.stops.len() {
            return self.stops.len() - 1;
        }
        if c - self.stops[i - 1] <= self.stops[i] - c { i - 1 } else { i }
    }

    /// Write an energy-window image into `out` (`ny` rows of `nx`). No file access. If the edges
    /// aren't stored they move to the nearest stored channels: the result says which were used.
    pub fn window_into(&self, channels: Range<usize>, out: &mut [f64]) -> Result<WindowInfo> {
        if channels.start >= channels.end || channels.end > self.ne {
            return Err(E::Invalid(format!("channels {}..{} are outside the {} energy channels", channels.start, channels.end, self.ne)));
        }
        if out.len() != self.nx * self.ny {
            return Err(E::Invalid("the output doesn't match the scan size".into()));
        }
        let mut a = self.nearest_stop(channels.start);
        let mut b = self.nearest_stop(channels.end);
        if a == b {
            // A window narrower than the spacing still shows one stored step.
            if b + 1 < self.stops.len() { b += 1 } else { a -= 1 }
        }
        match &self.planes {
            Planes::U32(d) => self.difference(d, a, b, out),
            Planes::F64(d) => self.difference(d, a, b, out),
        }
        let used = self.stops[a]..self.stops[b];
        Ok(WindowInfo { exact: used == channels, channels: used })
    }

    /// An energy-window image, as [`window_into`](Self::window_into).
    pub fn window(&self, channels: Range<usize>) -> Result<(Vec<f64>, WindowInfo)> {
        let mut out = vec![0.0; self.nx * self.ny];
        let info = self.window_into(channels, &mut out)?;
        Ok((out, info))
    }

    fn difference<T: Total>(&self, d: &[T], a: usize, b: usize, out: &mut [f64]) {
        let n = self.nx * self.ny;
        let (lo, hi) = (&d[a * n..(a + 1) * n], &d[b * n..(b + 1) * n]);
        const PAR_FROM: usize = 1 << 18;
        if n >= PAR_FROM {
            out.par_iter_mut().zip(hi.par_iter().zip(lo.par_iter())).for_each(|(o, (&h, &l))| *o = T::gap(h, l));
        } else {
            out.iter_mut().zip(hi.iter().zip(lo)).for_each(|(o, (&h, &l))| *o = T::gap(h, l));
        }
    }

    /// The exact window for any channels: stored planes for the middle, the file for the edges.
    pub fn exact_window(&self, signal: &EelsSignal, channels: Range<usize>, memory_limit: usize, ctl: &Control) -> Result<Vec<f64>> {
        signal.check_channels(&channels)?;
        if signal.nx != self.nx || signal.ny != self.ny || signal.ne != self.ne {
            return Err(E::Invalid("this table belongs to a different cube".into()));
        }
        let n = self.nx * self.ny;
        let (first, last) = (self.stops.partition_point(|&s| s < channels.start), self.stops.partition_point(|&s| s <= channels.end));
        // The stored planes inside the window, if there are two to subtract.
        let inner = (last > first + 1).then(|| (first, last - 1));
        let rect = Rect::full(self.nx, self.ny);
        let Some((a, b)) = inner else {
            return signal.window_image(rect, channels, memory_limit, ctl);
        };
        let bytes = n.saturating_mul(8);
        if bytes > memory_limit {
            return Err(E::OverMemory { what: "This energy-window image".into(), need: bytes as u64, limit: memory_limit as u64 });
        }
        let mut out = vec![0.0f64; n];
        match &self.planes {
            Planes::U32(d) => self.difference(d, a, b, &mut out),
            Planes::F64(d) => self.difference(d, a, b, &mut out),
        }
        let edges: Vec<Range<usize>> = [channels.start..self.stops[a], self.stops[b]..channels.end].into_iter().filter(|r| !r.is_empty()).collect();
        if !edges.is_empty() {
            signal.add_windows(rect, &edges, &mut out, memory_limit - bytes, ctl)?;
        }
        Ok(out)
    }
}

/// The finest spacing of stored channels that fits the limit, leaving room for one read buffer.
fn choose_stops(pixels: usize, ne: usize, elem: usize, section_bytes: usize, limit: usize) -> Result<(usize, Vec<usize>)> {
    let plane = pixels.saturating_mul(elem);
    let least = plane.saturating_mul(2).saturating_add(section_bytes);
    if least > limit {
        return Err(E::OverMemory { what: "The energy table".into(), need: least as u64, limit: limit as u64 });
    }
    let max_planes = (limit - section_bytes) / plane;
    let step = if ne < max_planes { 1 } else { ne.div_ceil(max_planes - 1) };
    let mut stops: Vec<usize> = (0..ne).step_by(step).collect();
    stops.push(ne);
    Ok((step, stops))
}

fn fill_planes<T: Total>(signal: &EelsSignal, stops: &[usize], per: usize, ctl: &Control) -> Result<(Vec<T>, Vec<f64>)> {
    let (nx, ny, ne) = (signal.nx, signal.ny, signal.ne);
    let n = nx * ny;
    let row_bytes = nx * signal.store.spectrum_bytes();
    let b = signal.px.bytes();
    let mut data = vec![T::default(); n * stops.len()];
    // Each section gets its own part of every plane, so sections can fill them side by side.
    let sections = ny.div_ceil(per);
    let mut parts: Vec<Vec<&mut [T]>> = (0..sections).map(|_| Vec::with_capacity(stops.len())).collect();
    for plane in data.chunks_mut(n) {
        for (s, part) in plane.chunks_mut(per * nx).enumerate() {
            parts[s].push(part);
        }
    }
    let done = AtomicUsize::new(0);
    let sums: Vec<Vec<f64>> = parts
        .into_par_iter()
        .enumerate()
        .map(|(s, mut planes)| -> Result<Vec<f64>> {
            let mut buf = vec![0u8; row_bytes];
            let mut acc = vec![0.0f64; ne];
            let rows = planes[0].len() / nx;
            for r in 0..rows {
                stop(ctl)?;
                signal.store.read(s * per + r, 0, nx, &mut buf)?;
                add_spectra(signal.px, &buf, ne, &mut acc);
                for (x, sp) in buf.chunks_exact(ne * b).enumerate() {
                    let mut running = T::default();
                    for j in 1..stops.len() {
                        running = running.plus(T::sum_of(signal.px, &sp[stops[j - 1] * b..stops[j] * b]));
                        planes[j][r * nx + x] = running;
                    }
                }
                let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                ctl.report("building energy table", d as f64 / ny as f64);
            }
            Ok(acc)
        })
        .collect::<Result<_>>()?;
    let mut total = vec![0.0f64; ne];
    for p in sums {
        total.iter_mut().zip(&p).for_each(|(o, v)| *o += v);
    }
    Ok((data, total))
}
