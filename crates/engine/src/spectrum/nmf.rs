//! NMF of a spectrum image or a part of it, through the 4D view's NMF (`fourd::reduce`).
//!
//! A spectrum image is 4D data whose pattern is one row of energy channels: the spectra of the
//! region are read into memory as that (each channel a run over the scan), binned along energy if
//! the region doesn't fit the memory limit otherwise, and handed to `fourd::reduce`, which runs
//! on the graphics card when there is one. NMF needs counts that aren't negative: values below
//! zero are taken as zero, and the result says so.

use std::ops::Range;
use std::sync::Arc;

use fsb_pca::decomp::RowSource;
use rayon::prelude::*;

use super::decompose::{PcaRegion, RegionRows, binned_axis};
use super::velox::EelsSignal;
use super::{EnergyAxis, Rect, Result, SpectrumError as E};
use crate::fourd::reduce::{self, Method};
use crate::fourd::Held;
use crate::layers::Stop;

/// Components found by NMF. Maps cover `rect`; spectra lie on `energy`.
pub struct SpectrumNmf {
    pub rect: Rect,
    /// The channels of the cube used, before binning.
    pub channels: Range<usize>,
    /// Channels added into one (1: none).
    pub bin: usize,
    pub energy: EnergyAxis,
    /// Each component's spectrum, in data units, and its map (`rect.h` rows of `rect.w`).
    pub spectra: Vec<Vec<f32>>,
    pub maps: Vec<Vec<f32>>,
    /// Each component's share of the fitted counts.
    pub share: Vec<f64>,
    /// How far the fit is from the data, as a share of the data's size.
    pub misfit: Option<f64>,
    /// Where the large products ran, and how long it all took.
    pub on: String,
    pub secs: f64,
    pub notes: Vec<String>,
}

/// NMF with `k` components of `region`, with every `bin` channels added into one (more if the
/// region's spectra don't fit in `memory_limit` otherwise: twice their size is needed).
pub fn nmf(signal: &EelsSignal, region: &PcaRegion, bin: usize, k: usize, memory_limit: usize, stop: &Stop) -> Result<SpectrumNmf> {
    let t0 = std::time::Instant::now();
    region.rect.check(signal.nx, signal.ny)?;
    signal.check_channels(&region.channels)?;
    let n = region.rect.pixels();
    let asked = bin.max(1);
    let mut bin = asked;
    while n.saturating_mul(region.channels.len() / bin).saturating_mul(8) > memory_limit && region.channels.len() / bin > 16 {
        bin *= 2;
    }
    let mut channels = region.channels.clone();
    channels.end = channels.start + channels.len() / bin * bin;
    let nb = channels.len() / bin;
    if n < 2 || nb < 2 {
        return Err(E::Invalid("NMF needs at least 2 spectra of at least 2 channels".into()));
    }
    let need = n.saturating_mul(nb).saturating_mul(8);
    if need > memory_limit {
        return Err(E::OverMemory { what: "NMF of this region".into(), need: need as u64, limit: memory_limit as u64 });
    }
    let mut notes = Vec::new();
    if bin > asked {
        notes.push(format!("Every {bin} channels added into one, to fit the memory limit."));
    }
    // The spectra, one after another, then turned to one run over the region per channel.
    let src = RegionRows { signal, rect: region.rect, channels: channels.clone(), bin };
    let mut rows = vec![0f32; n * nb];
    let block = (1usize << 22) / nb.max(1);
    for start in (0..n).step_by(block.max(1)) {
        stop.check().map_err(|_| E::Cancelled)?;
        let m = block.max(1).min(n - start);
        src.read(start, &mut rows[start * nb..(start + m) * nb]).map_err(E::Unreadable)?;
    }
    let negative = rows.par_iter().filter(|v| **v < 0.0).count();
    let mut data = vec![0f32; n * nb];
    data.par_chunks_mut(n).enumerate().for_each(|(c, run)| {
        for (i, v) in run.iter_mut().enumerate() {
            *v = rows[i * nb + c].max(0.0);
        }
    });
    drop(rows);
    if negative > 0 {
        notes.push(format!("{negative} values below zero were taken as zero: NMF needs counts that aren't negative."));
    }
    let held = Arc::new(Held::from_f32([region.rect.h, region.rect.w], [1, nb], data));
    let r = reduce::reduce(&held, Method::Nmf, k.max(1), None, stop).map_err(|e| if e == "stopped" { E::Cancelled } else { E::Invalid(e) })?;
    if r.det != [1, nb] {
        return Err(E::Invalid("NMF binned the channels unexpectedly".into()));
    }
    Ok(SpectrumNmf {
        rect: region.rect,
        energy: binned_axis(&signal.energy, &channels, bin),
        channels,
        bin,
        spectra: r.patterns,
        maps: r.maps,
        share: r.weight,
        misfit: r.misfit,
        on: r.on,
        secs: t0.elapsed().as_secs_f64(),
        notes,
    })
}
