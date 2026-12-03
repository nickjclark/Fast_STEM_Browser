//! The zero-loss peak at every pixel of a low-loss spectrum image: where it sits and how wide it is.
//!
//! For each spectrum, as counts (`raw * scale + offset` when the file gives them, else the raw
//! values less the median of the lowest tenth of them): the highest channel within -50 to 50 eV;
//! the peak's place; its width as the distance between the two half-maximum crossings, each found
//! by a straight line between two channels.
//!
//! The place is the highest channel's energy ([`Place::Channel`]). Two ways to a fraction of a
//! channel were tried against HyperSpy's `align_zero_loss_peak` on a real low-loss file, whose
//! peak is 2.5 channels wide (0.61 eV a channel): the centre of mass of what stands above half
//! the maximum ([`Place::Mass`]) and a parabola through the top three channels
//! ([`Place::Parabola`]). Neither came within 0.1 channel of it at the 99th percentile (0.22 and
//! 0.24 channels), so they are set aside: they are kept here, and `PLACE` chooses.

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use super::access::to_f32;
use super::{Control, EelsSignal, Result, SpectrumError as E};

/// How far from 0 eV the peak is looked for, in eV.
pub const SEARCH: f64 = 50.0;

/// Where in a spectrum the peak is said to sit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// The highest channel.
    Channel,
    /// A parabola through the highest channel and its two neighbours.
    Parabola,
    /// The centre of mass of what stands above half the maximum around the highest channel.
    Mass,
}

/// What the maps' Shift is.
pub const PLACE: Place = Place::Channel;

/// The zero-loss peak at every pixel, scan row after scan row.
pub struct ZeroLoss {
    /// The peak's place in eV.
    pub shift: Vec<f32>,
    /// Its width at half the maximum in eV; NaN where the half-maximum is not crossed twice
    /// inside the range searched.
    pub width: Vec<f32>,
    /// The highest channel of each spectrum within the range searched.
    pub top: Vec<u32>,
}

/// One spectrum's peak, in channels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peak {
    /// The highest channel.
    pub top: usize,
    /// The centre of mass of what stands above half the maximum around it.
    pub mass: f64,
    /// The top of a parabola through it and its two neighbours.
    pub parabola: f64,
    /// The width at half the maximum; NaN when a crossing is outside the range searched.
    pub width: f64,
}

impl Peak {
    /// The peak's place in channels as `place` says.
    pub fn at(&self, place: Place) -> f64 {
        match place {
            Place::Channel => self.top as f64,
            Place::Parabola => self.parabola,
            Place::Mass => self.mass,
        }
    }
}

/// The peak of one spectrum of counts within the channels `from..to` (places in whole-spectrum
/// channels). None when the spectrum has
/// no positive maximum there.
pub fn peak_of(counts: &[f32], from: usize, to: usize) -> Option<Peak> {
    let range = counts.get(from..to)?;
    let (mut top, mut max) = (0, f32::NEG_INFINITY);
    for (i, &v) in range.iter().enumerate() {
        if v > max {
            (top, max) = (i, v);
        }
    }
    if !(max > 0.0) {
        return None;
    }
    let c = |i: usize| range[i] as f64;
    let half = max as f64 / 2.0;
    let (mut l, mut r) = (top, top);
    while l > 0 && c(l - 1) > half {
        l -= 1;
    }
    while r + 1 < range.len() && c(r + 1) > half {
        r += 1;
    }
    let (mut mass, mut moment) = (0.0, 0.0);
    for i in l..=r {
        mass += c(i) - half;
        moment += (c(i) - half) * i as f64;
    }
    let width = if l > 0 && r + 1 < range.len() {
        let left = (l - 1) as f64 + (half - c(l - 1)) / (c(l) - c(l - 1));
        let right = r as f64 + (c(r) - half) / (c(r) - c(r + 1));
        right - left
    } else {
        f64::NAN
    };
    let parabola = if top > 0 && top + 1 < range.len() {
        let (a, b, d) = (c(top - 1), c(top), c(top + 1));
        let under = a - 2.0 * b + d;
        if under < 0.0 { top as f64 + (0.5 * (a - d) / under).clamp(-0.5, 0.5) } else { top as f64 }
    } else {
        top as f64
    };
    Some(Peak { top: from + top, mass: from as f64 + moment / mass, parabola: from as f64 + parabola, width })
}

/// The channels within `SEARCH` of 0 eV.
pub fn search_channels(s: &EelsSignal) -> Option<std::ops::Range<usize>> {
    let a = &s.energy;
    let inside = (0..s.ne).filter(|&c| a.energy(c).abs() <= SEARCH);
    let (first, last) = (inside.clone().next()?, inside.last()?);
    Some(first..last + 1)
}

/// Turn one spectrum of raw values into counts, in place.
fn to_counts(s: &EelsSignal, v: &mut [f32], scratch: &mut Vec<f32>) {
    let a = &s.acquisition;
    match (a.intensity_scale, a.intensity_offset) {
        (None, None) => {
            scratch.clear();
            scratch.extend_from_slice(v);
            let k = (v.len() / 10).max(1);
            scratch.select_nth_unstable_by(k - 1, |x, y| x.total_cmp(y));
            let low = &mut scratch[..k];
            low.sort_unstable_by(|x, y| x.total_cmp(y));
            let base = low[k / 2];
            v.iter_mut().for_each(|x| *x -= base);
        }
        (scale, offset) => {
            let (scale, offset) = (scale.unwrap_or(1.0), offset.unwrap_or(0.0));
            v.iter_mut().for_each(|x| *x = (*x as f64 * scale + offset) as f32);
        }
    }
}

/// The zero-loss peak at every pixel of a low-loss spectrum image.
pub fn zero_loss_full(signal: &EelsSignal, ctl: &Control) -> Result<ZeroLoss> {
    let Some(range) = search_channels(signal) else { return Err(E::Invalid("The energy axis does not include 0 eV".into())) };
    let (nx, ny, ne) = (signal.nx, signal.ny, signal.ne);
    let (offset, dispersion) = (signal.energy.offset, signal.energy.dispersion);
    let sb = signal.store.spectrum_bytes();
    let done = AtomicUsize::new(0);
    let rows: Vec<(Vec<f32>, Vec<f32>, Vec<u32>)> = (0..ny)
        .into_par_iter()
        .map(|y| -> Result<_> {
            ctl.check().map_err(E::from)?;
            let mut raw = vec![0u8; nx * sb];
            signal.store.read(y, 0, nx, &mut raw)?;
            let (mut counts, mut scratch) = (vec![0.0f32; ne], Vec::new());
            let (mut shift, mut width, mut top) = (Vec::with_capacity(nx), Vec::with_capacity(nx), Vec::with_capacity(nx));
            for sp in raw.chunks_exact(sb) {
                to_f32(signal.px, sp, &mut counts);
                to_counts(signal, &mut counts, &mut scratch);
                match peak_of(&counts, range.start, range.end) {
                    Some(p) => {
                        shift.push((offset + p.at(PLACE) * dispersion) as f32);
                        width.push((p.width * dispersion.abs()) as f32);
                        top.push(p.top as u32);
                    }
                    None => {
                        shift.push(f32::NAN);
                        width.push(f32::NAN);
                        top.push(range.start as u32);
                    }
                }
            }
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            ctl.report("zero-loss peak", d as f64 / ny as f64);
            Ok((shift, width, top))
        })
        .collect::<Result<_>>()?;
    let mut out = ZeroLoss { shift: Vec::with_capacity(nx * ny), width: Vec::with_capacity(nx * ny), top: Vec::with_capacity(nx * ny) };
    for (s, w, t) in rows {
        out.shift.extend(s);
        out.width.extend(w);
        out.top.extend(t);
    }
    Ok(out)
}

/// The zero-loss peak's place and width in eV at every pixel, scan row after scan row.
pub fn zero_loss(signal: &EelsSignal, ctl: &Control) -> Result<(Vec<f32>, Vec<f32>)> {
    let z = zero_loss_full(signal, ctl)?;
    Ok((z.shift, z.width))
}
