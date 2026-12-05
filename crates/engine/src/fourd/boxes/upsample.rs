//! A detector's image, or a centre of mass, upsampled by the parallax shifts the 4D boxes share
//! (see `optics`): each of the detector's pixels inside the bright disc has its scan image moved
//! back by the shift the defocus gives it, and the images are added on a grid finer than the scan
//! (`parallax::stack`, `Stack::upsampled`). This is tilt-corrected bright field kept to the
//! detector's pixels, as py4DSTEM's `Parallax.subpixel_alignment(virtual_detector_mask=...)`; with
//! the counts weighted by where each pixel is, the tilt-corrected centre of mass (the
//! tilt-corrected DPC of Ma, Li, Muller and Zeltmann 2025, "Information in 4D-STEM": the
//! antisymmetric sum of the moved images).
//!
//! Pixels outside the disc see a dark-field image, which has no shift, and are left out. Where the
//! shared shifts don't fit (a thick crystal, each part of the disc seeing another image) or are too
//! small to say anything (near focus), nothing is upsampled: the plain image is given, enlarged,
//! and the note says why.

use super::detector::data_of;
use super::optics::{self, Found};
use crate::filters::{Params, Value};
use crate::fourd::parallax::{self, Moments, Upsampled};
use crate::fourd::{Detector, bright_disc};
use crate::graph::{Pass, Scan};
use crate::task::Stop;

/// The Upsample setting's choices, and the factor each gives.
pub const CHOICES: &[&str] = &["1", "2", "4"];
const FACTORS: [usize; 3] = [1, 2, 4];

/// The factor the Upsample setting at place `i` gives (1 without the setting).
pub fn factor(v: &Params, i: usize) -> usize {
    FACTORS[v.get(i).map_or(0, Value::choice).min(FACTORS.len() - 1)]
}

/// What the shared shifts gave: the upsampled sums, with the detector's pixels left out as outside
/// the disc (of all of them); or why nothing was upsampled.
pub enum Up {
    Done(Upsampled, (f64, f64)),
    Not(String),
}

/// Why the shared shifts can't upsample, as the note says it; None when they can.
pub fn why_not(found: &Found) -> Option<String> {
    if found.fits {
        return None;
    }
    Some(match &found.failed {
        Some(e) => format!("not upsampled: no parallax shifts ({e})"),
        None if found.close() => "not upsampled: the parallax shifts are too small (near focus)".to_string(),
        None => format!("not upsampled: the parallax shifts don't fit ({:.0} px)", found.spread),
    })
}

/// `area` (on the patterns `full` picks, the binned ones or the full-size ones) upsampled `u` times
/// by the shared shifts, with the centre of mass's `moments` if given.
pub fn upsampled(scan: &Scan, full: bool, area: &Detector, moments: Option<Moments>, u: usize, stop: &Stop) -> Result<Up, String> {
    let (found, _) = optics::found(scan, full, false, stop)?;
    if let Some(why) = why_not(&found) {
        return Ok(Up::Not(why));
    }
    let (held, mask, _) = data_of(scan, if full { Pass::Full } else { Pass::Quick });
    let (c, r) = bright_disc(&crate::fourd::mask::mean_without(&held.mean, held.det, mask), held.det).ok_or("no bright disc")?;
    let mut inside = vec![false; held.det[0] * held.det[1]];
    for (p, _) in &area.pixels {
        if let Some(v) = inside.get_mut(*p as usize) {
            *v = true;
        }
    }
    let st = parallax::stack(held, c, r, mask, &inside, moments, stop)?;
    Ok(Up::Done(st.upsampled(found.m, u), st.outside))
}

/// What the note says of the detector's counts left out as outside the bright disc (of the mean
/// pattern's), if they are more than a few percent.
pub fn outside_note(outside: (f64, f64)) -> Option<String> {
    let share = if outside.1 > 0.0 { outside.0 / outside.1 } else { 0.0 };
    (share >= 0.02).then(|| format!("{:.0}% of the detector's counts are outside the bright disc: left out", 100.0 * share))
}

/// An image of `size` (rows, columns) made `u` times bigger each way, each pixel repeated.
pub fn enlarged(v: &[f32], size: [usize; 2], u: usize) -> Vec<f32> {
    if u <= 1 {
        return v.to_vec();
    }
    let [h, w] = size;
    let mut out = Vec::with_capacity(h * u * w * u);
    for y in 0..h * u {
        let row = &v[(y / u) * w..(y / u + 1) * w];
        out.extend(row.iter().flat_map(|x| std::iter::repeat_n(*x, u)));
    }
    out
}

/// Whether a scan has a full-size copy beside the binned one: then a box works on the binned one
/// first and hands that over, then on the full-size one.
pub fn two_passes(scan: &Scan) -> bool {
    scan.full.as_ref().is_some_and(|f| f.det != scan.held.det)
}
