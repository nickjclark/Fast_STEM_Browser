//! Where a cube's numbers are: in the file (Velox EELS, one chunk per scan row), in memory
//! (DM spectrum images, turned round so each spectrum is in one piece), as X-ray events (Velox
//! EDS, decoded from its stream) or as components (a cube rebuilt from PCA or NMF).
//!
//! Every kind reads the same way, a run of whole spectra of one scan row at a time; events and
//! components also have quicker paths for sums and energy windows (`access.rs`).

use std::fs::File;

use std::sync::Arc;

use super::{EelsSignal, Result, SpectrumError as E};
use crate::reader::Px;

/// A cube's numbers. `nx` spectra make a scan row; each spectrum has `ne` values of `px`.
pub(super) struct Store {
    pub px: Px,
    pub nx: usize,
    pub ne: usize,
    pub data: Backing,
}

pub(super) enum Backing {
    /// In the file. `files`: handles to it, each reading thread using one (on Windows reads
    /// through one handle take turns). `rows`: the file offset of each scan row; `None` for a
    /// row that was never written, which reads as zero.
    File { files: Vec<File>, rows: Vec<Option<u64>> },
    /// In memory: scan row, scan column, energy, as `px` values.
    Dense(Vec<u8>),
    /// X-ray events: the channel of every count, pixel after pixel (pixel `i` has
    /// `ch[starts[i]..starts[i + 1]]`). Read as 32-bit counts.
    Events { starts: Vec<u64>, ch: Vec<u16> },
    /// The sum of components: each spectrum (`ne` values) times its map (one value per scan
    /// position). Read as 32-bit floats.
    Rank { spectra: Vec<Vec<f32>>, maps: Vec<Vec<f32>> },
    /// Another cube with each spectrum moved along the energy axis: `by` is how many channels,
    /// one value per scan position. Read as 32-bit floats, linearly between channels, zero where
    /// the move runs off the ends.
    Shifted { inner: Arc<EelsSignal>, by: Arc<Vec<f32>> },
    /// Another cube with a power-law background taken off each spectrum: `a` and `r` are the
    /// background `a * E^-r` at each scan position (E in the cube's energy unit, 0 where E is not
    /// above 0), `first` the first channel kept (those before it read as zero). Read as 32-bit
    /// floats.
    Background { inner: Arc<EelsSignal>, a: Arc<Vec<f32>>, r: Arc<Vec<f32>>, first: usize },
    /// Another cube less components: each spectrum (`ne` values) times its map (one value per scan
    /// position) taken off. Read as 32-bit floats.
    Less { inner: Arc<EelsSignal>, spectra: Arc<Vec<Vec<f32>>>, maps: Arc<Vec<Vec<f32>>> },
}

impl Store {
    pub fn spectrum_bytes(&self) -> usize {
        self.ne * self.px.bytes()
    }

    /// Read `w` spectra of scan row `y` from column `x`.
    pub fn read(&self, y: usize, x: usize, w: usize, out: &mut [u8]) -> Result<()> {
        debug_assert_eq!(out.len(), w * self.spectrum_bytes());
        let sb = self.spectrum_bytes();
        match &self.data {
            Backing::File { files, rows } => match rows[y] {
                None => out.fill(0),
                Some(a) => super::velox::read_exact_at(&files[rayon::current_thread_index().unwrap_or(0) % files.len()], a + (x * sb) as u64, out).map_err(|e| {
                    if e.kind() == std::io::ErrorKind::UnexpectedEof {
                        E::Damaged("the file ended early while reading it".into())
                    } else {
                        E::Unreadable(e.to_string())
                    }
                })?,
            },
            Backing::Dense(d) => {
                let a = (y * self.nx + x) * sb;
                out.copy_from_slice(&d[a..a + w * sb]);
            }
            Backing::Events { starts, ch } => {
                let mut counts = vec![0u32; self.ne];
                for (k, o) in out.chunks_exact_mut(sb).enumerate() {
                    counts.fill(0);
                    let i = y * self.nx + x + k;
                    for &c in &ch[starts[i] as usize..starts[i + 1] as usize] {
                        counts[c as usize] += 1;
                    }
                    for (b, v) in o.chunks_exact_mut(4).zip(&counts) {
                        b.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            Backing::Rank { spectra, maps } => {
                let mut s = vec![0.0f32; self.ne];
                for (k, o) in out.chunks_exact_mut(sb).enumerate() {
                    let i = y * self.nx + x + k;
                    s.fill(0.0);
                    for (sp, m) in spectra.iter().zip(maps) {
                        let a = m[i];
                        s.iter_mut().zip(sp).for_each(|(v, &p)| *v += a * p);
                    }
                    for (b, v) in o.chunks_exact_mut(4).zip(&s) {
                        b.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            Backing::Shifted { inner, by } => {
                let isb = inner.store.spectrum_bytes();
                let mut raw = vec![0u8; w * isb];
                inner.store.read(y, x, w, &mut raw)?;
                let (ne, mut s) = (self.ne, vec![0.0f32; self.ne]);
                for (k, (o, r)) in out.chunks_exact_mut(sb).zip(raw.chunks_exact(isb)).enumerate() {
                    super::access::to_f32(inner.px, r, &mut s);
                    let d = by[y * self.nx + x + k];
                    for (c, b) in o.chunks_exact_mut(4).enumerate() {
                        let at = c as f64 + d as f64;
                        let v = if at >= 0.0 && at <= (ne - 1) as f64 {
                            let i = (at.floor() as usize).min(ne - 1);
                            let f = (at - i as f64) as f32;
                            if i + 1 < ne { s[i] + (s[i + 1] - s[i]) * f } else { s[i] }
                        } else {
                            0.0
                        };
                        b.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            Backing::Background { inner, a, r, first } => {
                let isb = inner.store.spectrum_bytes();
                let mut raw = vec![0u8; w * isb];
                inner.store.read(y, x, w, &mut raw)?;
                let ne = self.ne;
                let (mut s, ln_e) = (vec![0.0f32; ne], (0..ne).map(|c| inner.energy.energy(c)).map(|e| if e > 0.0 { e.ln() } else { f64::NAN }).collect::<Vec<f64>>());
                for (k, (o, rw)) in out.chunks_exact_mut(sb).zip(raw.chunks_exact(isb)).enumerate() {
                    super::access::to_f32(inner.px, rw, &mut s);
                    let i = y * self.nx + x + k;
                    let (a, r) = (a[i] as f64, r[i] as f64);
                    for (c, b) in o.chunks_exact_mut(4).enumerate() {
                        let v = if c < *first {
                            0.0
                        } else {
                            let bg = if ln_e[c].is_nan() { 0.0 } else { a * (-r * ln_e[c]).exp() };
                            (s[c] as f64 - bg) as f32
                        };
                        b.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            Backing::Less { inner, spectra, maps } => {
                let isb = inner.store.spectrum_bytes();
                let mut raw = vec![0u8; w * isb];
                inner.store.read(y, x, w, &mut raw)?;
                let mut s = vec![0.0f32; self.ne];
                for (k, (o, r)) in out.chunks_exact_mut(sb).zip(raw.chunks_exact(isb)).enumerate() {
                    super::access::to_f32(inner.px, r, &mut s);
                    let i = y * self.nx + x + k;
                    for (sp, m) in spectra.iter().zip(maps.iter()) {
                        let a = m[i];
                        s.iter_mut().zip(sp).for_each(|(v, &p)| *v -= a * p);
                    }
                    for (b, v) in o.chunks_exact_mut(4).zip(&s) {
                        b.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        Ok(())
    }

    /// Memory the numbers take in this program (none for a cube read from its file).
    pub fn memory_bytes(&self) -> usize {
        match &self.data {
            Backing::File { .. } => 0,
            Backing::Dense(d) => d.len(),
            Backing::Events { starts, ch } => starts.len() * 8 + ch.len() * 2,
            Backing::Rank { spectra, maps } => spectra.iter().chain(maps).map(|v| v.len() * 4).sum(),
            Backing::Shifted { by, .. } => by.len() * 4,
            Backing::Background { a, r, .. } => (a.len() + r.len()) * 4,
            Backing::Less { spectra, maps, .. } => spectra.iter().chain(maps.iter()).map(|v| v.len() * 4).sum(),
        }
    }
}
