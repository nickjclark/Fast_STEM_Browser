//! The numbers an image's contrast is set from: a sorted sample of its values, their histogram
//! and percentiles. Used for a file's own image, for thumbnails and for every result.

use rayon::prelude::*;

/// Sorted sample and histogram of the values, for the contrast limits and the display.
pub fn display_stats(data: &[f32], max: usize) -> (Vec<f32>, Vec<u32>, (f32, f32)) {
    let step = (data.len() / max.max(1)).max(1);
    let mut sorted: Vec<f32> = data.iter().step_by(step).copied().filter(|v| v.is_finite()).collect();
    sorted.par_sort_unstable_by(f32::total_cmp);
    let pick = |p: f64| if sorted.is_empty() { 0.0 } else { sorted[((sorted.len() - 1) as f64 * p) as usize] };
    let (lo, hi) = (pick(0.0005), pick(0.9995));
    let hi = if hi > lo { hi } else { flat_top(lo) };
    let mut hist = vec![0u32; 256];
    for v in &sorted {
        let b = ((v - lo) / (hi - lo) * 256.0) as isize;
        if (0..256).contains(&b) {
            hist[b as usize] += 1;
        }
    }
    (sorted, hist, (lo, hi))
}

/// The value `p` per cent of the way through `sorted` (nearest sample); 0 when there are none.
pub fn percentile(sorted: &[f32], p: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * (p / 100.0).clamp(0.0, 1.0)).round() as usize]
}

/// The top of the range for an image of one value, `lo`: a step above it that f32 can hold
/// (`lo + 1` is `lo` again above 2^24, which left an empty range to divide by).
pub fn flat_top(lo: f32) -> f32 {
    lo + (lo.abs() * 1e-6).max(1.0)
}
