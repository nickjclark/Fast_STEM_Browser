//! Finding atom columns for Patch-PCA: the automatic peak distance from the image's FFT, and the
//! peak search itself. No window code.
//!
//! The peak distance is 0.6 of the finest spacing among the strong spots of the image's 2D FFT:
//! those at least a fifth as strong (against their local background) as the strongest. Plain
//! second orders (a spot at twice the frequency of a stronger one) are skipped; sums of two
//! different spots are not, because columns that show as separate dots give strong spots at
//! their own, finer spacing. Spots are looked for between 0.15 and 0.70 nm (never finer than 3
//! pixels), or 3 and 60 pixels when the image has no calibration.
//!
//! Tried on real images: on the Kasia 12 Mx HAADF image the
//! Python app's rule (the finest spacing that isn't a higher order of another, from rings of the
//! FFT) gives about 23 pixels and rings only about half the columns; this rule gives 13 and rings
//! nearly all of them.
//!
//! The search itself runs on the image with its slowly varying background taken off (a Gaussian
//! blur as wide as the lattice spacing, subtracted), so a thickness gradient or the broad bands
//! of an iDPC image can't hide the columns. Every peak that is the brightest point within the
//! distance is a candidate. The threshold is then a share of the way from the background (the
//! median of the flattened image) to the bright peaks (the 90th percentile of the candidates'
//! heights): 0 keeps every candidate, 1 about the brightest tenth. Measured against the
//! candidates, it always removes the weakest first. The Python app's threshold, a share of the
//! 99.9th percentile of the image itself, does nothing on an image with a large background
//! level: on the Kasia images every value from 0.1 to 0.4 gave exactly the same peaks. Measured
//! against all the pixels of the flattened image it did little better, because with a large
//! distance every candidate is far above most pixels.

use crate::lattice::{FftMap, FftOptions, Peak};
use crate::filters::ImageInfo;
use crate::task::Stop;
use crate::measure::Scale;

/// Spacings looked for, in nm, when the image is calibrated.
pub const BAND_NM: (f64, f64) = (0.15, 0.70);
/// The same in pixels, when it isn't.
pub const BAND_PX: (f64, f64) = (3.0, 60.0);
/// The peak distance is this share of the spacing.
pub const DISTANCE_SHARE: f64 = 0.6;
/// Used when no spacing can be measured.
pub const FALLBACK_DISTANCE: usize = 8;
/// Spots looked at.
const SPOTS: usize = 8;
/// Spots weaker than this share of the strongest one's ratio are not used.
const STRONG_SHARE: f64 = 0.2;
/// No spacing finer than this many pixels is looked for.
const FINEST_PX: f64 = 3.0;
/// Values sampled for the background level.
const SAMPLE: usize = 1 << 20;
/// How near (as a share of the spot's frequency) twice another spot must land to count as its
/// second order.
const SAME_SPOT: f64 = 0.06;

/// What the FFT says about the spacing of the columns.
#[derive(Clone, Debug, PartialEq)]
pub struct Spacing {
    /// The spacing chosen, in pixels of the image.
    pub px: f64,
    /// The spots found, strongest first, each marked true if it was used.
    pub spots: Vec<(Peak, bool)>,
    /// Pixel length in nm, if calibrated (the spots' frequencies are then per nm).
    pub nm_per_px: Option<f64>,
}

impl Spacing {
    /// The peak distance in pixels.
    pub fn distance(&self) -> usize {
        auto_distance(self.px)
    }
}

/// The peak distance for a spacing in pixels.
pub fn auto_distance(spacing_px: f64) -> usize {
    (DISTANCE_SHARE * spacing_px).max(2.0).round_ties_even() as usize
}

/// Is spot `g` at twice the frequency of one of `stronger`?
fn second_order(g: [f64; 2], stronger: &[[f64; 2]]) -> bool {
    let len = g[0].hypot(g[1]);
    stronger.iter().any(|a| (2.0 * a[0] - g[0]).hypot(2.0 * a[1] - g[1]).min((2.0 * a[0] + g[0]).hypot(2.0 * a[1] + g[1])) < SAME_SPOT * len)
}

/// The finest spacing among the strong spots, marking each spot used (`true`) or not. `None` if
/// there are no spots. `spots` must be strongest first.
pub fn choose(spots: &[Peak]) -> Option<(f64, Vec<(Peak, bool)>)> {
    let top = spots.iter().map(|p| p.ratio).fold(0.0, f64::max);
    let marked: Vec<(Peak, bool)> = spots
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let stronger: Vec<[f64; 2]> = spots[..i].iter().map(|q| q.freq).collect();
            (*p, p.ratio >= STRONG_SHARE * top && !second_order(p.freq, &stronger))
        })
        .collect();
    let d = marked.iter().filter(|(_, used)| *used).map(|(p, _)| p.d).fold(f64::INFINITY, f64::min);
    d.is_finite().then_some((d, marked))
}

/// The spacing from the image's FFT, or `None` if no spot stands out in the band.
pub fn fft_spacing(data: &[f32], info: &ImageInfo, stop: &Stop) -> Result<Option<Spacing>, String> {
    let nm = info.nm_per_px();
    let scale = match nm {
        Some(s) => Scale::square(s, "nm"),
        None => Scale::pixels(),
    };
    let map = FftMap::from_image(data, info.w, info.h, &scale, FftOptions::default(), stop)?;
    let (lo, hi) = match nm {
        Some(v) => (BAND_NM.0.max(FINEST_PX * v), BAND_NM.1),
        None => BAND_PX,
    };
    if lo >= hi {
        return Ok(None);
    }
    let spots = map.strongest(1.0 / hi, 1.0 / lo, SPOTS);
    if stop.stale() {
        return Err("stopped".into());
    }
    Ok(choose(&spots).map(|(d, spots)| Spacing { px: d / nm.unwrap_or(1.0), spots, nm_per_px: nm }))
}

/// The image with its slowly varying background taken off: `data` minus a Gaussian blur of
/// `spacing_px`. Fails only when stopped.
pub fn flatten(data: &[f32], w: usize, h: usize, spacing_px: f64, stop: &Stop) -> Result<Vec<f32>, String> {
    let bg = crate::filters::dsp::gaussian(data, w, h, spacing_px.max(2.0), stop).map_err(|_| "stopped".to_string())?;
    Ok(data.iter().zip(&bg).map(|(a, b)| a - b).collect())
}

/// Candidate peaks of an image flattened by [`flatten`]: every point that is the brightest within
/// `distance` pixels (in rows and columns), as (row, column), brightest first, with the
/// background level of the image.
pub struct Candidates {
    pub peaks: Vec<[u32; 2]>,
    pub heights: Vec<f32>,
    pub background: f32,
}

impl Candidates {
    pub fn find(flat: &[f32], w: usize, h: usize, distance: usize, stop: &Stop) -> Result<Self, String> {
        let halt = || stop.stale();
        let ctl = fsb_pca::Control::new(&halt, &|_, _| {});
        let peaks = fsb_pca::peaks::find_peaks(flat, w, h, distance.max(1), f32::NEG_INFINITY, &ctl).map_err(|e| e.to_string())?;
        let heights = peaks.iter().map(|p| flat[p[0] as usize * w + p[1] as usize]).collect();
        let step = flat.len().div_ceil(SAMPLE).max(1);
        let mut v: Vec<f32> = flat.iter().step_by(step).copied().filter(|x| x.is_finite()).collect();
        v.sort_unstable_by(f32::total_cmp);
        let background = v.get(v.len() / 2).copied().unwrap_or(0.0);
        Ok(Candidates { peaks, heights, background })
    }

    /// The height a peak must reach for this threshold.
    pub fn level(&self, threshold: f64) -> f32 {
        // Heights are brightest first.
        let n = self.heights.len();
        if n == 0 {
            return self.background;
        }
        let top = self.heights[(n - 1) / 10];
        (self.background as f64 + threshold * (top - self.background) as f64) as f32
    }

    /// The peaks that reach the level for this threshold.
    pub fn above(&self, threshold: f64) -> Vec<[u32; 2]> {
        let l = self.level(threshold);
        let n = self.heights.partition_point(|&v| v >= l);
        self.peaks[..n].to_vec()
    }
}

/// Peaks of an image flattened by [`flatten`], at least `distance` pixels apart (in rows and
/// columns) and above the threshold (see [`Candidates::level`]), as (row, column), brightest
/// first.
pub fn find(flat: &[f32], w: usize, h: usize, distance: usize, threshold: f64, stop: &Stop) -> Result<Vec<[u32; 2]>, String> {
    Ok(Candidates::find(flat, w, h, distance, stop)?.above(threshold))
}

#[cfg(test)]
#[path = "columns_tests.rs"]
mod tests;
