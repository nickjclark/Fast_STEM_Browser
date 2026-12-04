//! The background under an EELS edge: a power law `A * E^-r` fitted to a window before the edge
//! at every pixel, by the two-area method HyperSpy's fast power-law estimate uses (the window split
//! in two halves, the counts in each summed, r found from their ratio and A from the second).

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use super::access::to_f32;
use super::edges::{EDGES, EDGE_NAMES};
use super::{Control, EelsSignal, EnergyAxis, Result, SpectrumError as E};

/// The power-law background of a spectrum image: `a * E^-r` at each pixel (scan row after scan
/// row), and the channels it was fitted to.
pub struct PowerLaw {
    pub a: Vec<f32>,
    pub r: Vec<f32>,
    pub channels: Range<usize>,
}

/// The onset in eV of an edge of an element. A pair such as "L2,3" or "M4,5" that the table has
/// as two edges is the onset of the lower one.
pub fn edge_onset(element: &str, edge: &str) -> Option<f64> {
    let find = |e: &str| EDGES.iter().find(|x| x.0 == element && x.1 == e).map(|x| x.2);
    find(edge).or_else(|| {
        let (head, tail) = edge.split_once(',')?;
        let last = tail.chars().last()?;
        find(&format!("{}{}", &head[..head.len() - 1], last)).filter(|_| EDGE_NAMES.contains(&edge))
    })
}

/// The channels a window From to To (eV) fits on an axis, found as HyperSpy finds them: the
/// nearest channel to each end, the ends of the axis for an end outside it, none for a window wholly outside; the second half of
/// the window starts halfway. `None` when the axis does not rise or the window has fewer than
/// two channels.
pub fn power_law_channels(axis: &EnergyAxis, from: f64, to: f64) -> Option<Range<usize>> {
    if !(axis.dispersion > 0.0) || axis.channels < 3 || !(from <= to) {
        return None;
    }
    let (low, high) = (axis.energy(0), axis.energy(axis.channels - 1));
    let nearest = |v: f64| ((v - axis.offset) / axis.dispersion).round().clamp(0.0, (axis.channels - 1) as f64) as usize;
    let i1 = if low < from && from <= high { nearest(from) } else { 0 };
    if to < low || from > high {
        return None;
    }
    let mut i2 = if high > to && to >= low { nearest(to) } else { axis.channels - 1 };
    if (i1 + i2) % 2 != 0 {
        i2 = i2.saturating_sub(1);
    }
    if i2 == i1 {
        i2 += 2;
    }
    (i2 < axis.channels).then_some(i1..i2)
}

/// A and r of the power law through one spectrum: `i1..i2` is the window, with its middle `i3`.
/// Zero for both where the counts are not positive in both halves.
fn two_areas(s: &[f32], i1: usize, i2: usize, energy: &impl Fn(usize) -> f64) -> (f64, f64) {
    let i3 = (i1 + i2) / 2;
    let step = energy(1) - energy(0);
    let sum = |r: Range<usize>| s[r].iter().map(|&v| v as f64).sum::<f64>() * step;
    let (c1, c2) = (sum(i1..i3), sum(i3..i2));
    let (x1, x2, x3) = (energy(i1), energy(i2), energy(i3));
    if !(c1 > 0.0 && c2 > 0.0 && x1 > 0.0) {
        return (0.0, 0.0);
    }
    let r = 2.0 * (c1.ln() - c2.ln()) / (x2.ln() - x1.ln());
    let k = 1.0 - r;
    let a = k * c2 / (x2.powf(k) - x3.powf(k));
    if r.is_finite() && a.is_finite() { (a, r) } else { (0.0, 0.0) }
}

/// The power law fitted at every pixel to the channels `window` (from [`power_law_channels`]).
pub fn fit_power_law(signal: &EelsSignal, window: Range<usize>, ctl: &Control) -> Result<PowerLaw> {
    if window.end >= signal.ne || window.len() < 2 {
        return Err(E::Invalid("The fit window is not on the energy axis".into()));
    }
    let (nx, ny, ne) = (signal.nx, signal.ny, signal.ne);
    let sb = signal.store.spectrum_bytes();
    let axis = &signal.energy;
    let energy = |c: usize| axis.energy(c);
    let done = AtomicUsize::new(0);
    let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..ny)
        .into_par_iter()
        .map(|y| -> Result<_> {
            ctl.check().map_err(E::from)?;
            let mut raw = vec![0u8; nx * sb];
            signal.store.read(y, 0, nx, &mut raw)?;
            let mut s = vec![0.0f32; ne];
            let (mut a, mut r) = (Vec::with_capacity(nx), Vec::with_capacity(nx));
            for sp in raw.chunks_exact(sb) {
                to_f32(signal.px, sp, &mut s);
                let (pa, pr) = two_areas(&s, window.start, window.end, &energy);
                a.push(pa as f32);
                r.push(pr as f32);
            }
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            ctl.report("background", d as f64 / ny as f64);
            Ok((a, r))
        })
        .collect::<Result<_>>()?;
    let mut out = PowerLaw { a: Vec::with_capacity(nx * ny), r: Vec::with_capacity(nx * ny), channels: window };
    for (a, r) in rows {
        out.a.extend(a);
        out.r.extend(r);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(offset: f64, dispersion: f64, channels: usize) -> EnergyAxis {
        EnergyAxis { offset, dispersion, unit: "eV".into(), channels, calibrated: true }
    }

    #[test]
    fn edges_are_found_by_element_and_name() {
        assert_eq!(edge_onset("C", "K"), Some(284.0));
        assert_eq!(edge_onset("W", "M5"), Some(1809.0));
        // "L2,3" is the lower of the pair when the table has them apart.
        assert_eq!(edge_onset("Fe", "L2,3"), Some(708.0));
        assert_eq!(edge_onset("W", "M4,5"), Some(1809.0));
        assert_eq!(edge_onset("C", "L3"), None);
        assert_eq!(edge_onset("Xx", "K"), None);
    }

    #[test]
    fn the_window_is_the_nearest_channels_with_an_even_span() {
        let a = axis(100.0, 0.5, 400);
        // 150 eV is channel 100, 180 eV is 160.
        assert_eq!(power_law_channels(&a, 150.0, 180.0), Some(100..160));
        // An odd span loses its last channel.
        assert_eq!(power_law_channels(&a, 150.0, 180.5), Some(100..160));
        // An end outside the axis is the axis's end.
        assert_eq!(power_law_channels(&a, 50.0, 120.0), Some(0..40));
        assert_eq!(power_law_channels(&a, 150.0, 400.0), Some(100..399 - 1));
        assert_eq!(power_law_channels(&a, 180.0, 150.0), None);
    }
}
