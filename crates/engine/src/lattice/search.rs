//! Looking for lattices from the strongest spots.

use super::*;

/// How well a fit explains the FFT: the spots it uses, less half of those it predicts but
/// doesn't find, so that a finer lattice that predicts everything isn't preferred.
pub(super) fn search_score(f: &LatticeFit) -> f64 {
    let q = &f.quality;
    q.used as f64 - 0.5 * q.predicted_to_highest.saturating_sub(q.used) as f64
}

/// Whether a fit found by the search is believable. Tried on real images:
/// the false lattices it found used few spots (often 4 of 40), and were
/// mostly oblique. A lattice must use at least 5 spots and 45 % of those it predicts up to the
/// highest order found; an oblique one at least 10 and 60 %.
pub(super) fn believable(f: &LatticeFit) -> bool {
    let q = &f.quality;
    let share = q.used as f64 / q.predicted_to_highest.max(1) as f64;
    let (least, part) = if f.kind == LatticeKind::Oblique { (10, 0.6) } else { (5, 0.45) };
    q.verdict != Verdict::Poor && q.used >= least && share >= part
}

/// Is `f` the same lattice as `g`: are both of its basis vectors near spots `g` predicts?
pub(super) fn same_lattice(f: &LatticeFit, g: &LatticeFit, near: f64) -> bool {
    let close = |v: [f64; 2]| g.reflections.iter().any(|r| (r.predicted[0] - v[0]).hypot(r.predicted[1] - v[1]).min((r.predicted[0] + v[0]).hypot(r.predicted[1] + v[1])) < near);
    close(f.g1) && close(f.g2)
}

/// Lattices found in the FFT without a starting spot: a trial. The
/// strongest spots, singly (as hexagons) and in pairs, are each tried as the start of a fit, and
/// the fit that explains the FFT best is kept. Its spots are then set aside and the search runs
/// again, for at most `count` lattices. Only fits that pass [`believable`] are kept.
pub fn find_lattices(map: &FftMap, count: usize) -> Vec<LatticeFit> {
    let ny = map.nyquist();
    let w = map.spot_width();
    let near = 1.5 * w[0].max(w[1]);
    let mut spots = map.strongest(0.0, 0.9 * ny[0].min(ny[1]), 3 * SEARCH_SPOTS);
    let opts = FitOptions { max_order: 4, ..FitOptions::default() };
    let mut found: Vec<LatticeFit> = Vec::new();
    for _ in 0..count {
        let c: Vec<[f64; 2]> = spots.iter().take(SEARCH_SPOTS).map(|p| p.freq).collect();
        let mut seeds: Vec<Seed> = c.iter().map(|p| Seed::new(LatticeKind::Hexagonal, vec![*p])).collect();
        for i in 0..c.len() {
            for j in i + 1..c.len() {
                seeds.push(Seed::new(kind_of_pair(c[i], c[j]), vec![c[i], c[j]]));
            }
        }
        let best = seeds
            .par_iter()
            .filter_map(|s| fit_lattice(map, s, &opts).ok())
            .filter(|f| believable(f) && !found.iter().any(|g| same_lattice(f, g, near)))
            .max_by(|a, b| search_score(a).total_cmp(&search_score(b)));
        let Some(best) = best else { break };
        spots.retain(|p| !best.reflections.iter().any(|r| (r.predicted[0] - p.freq[0]).hypot(r.predicted[1] - p.freq[1]).min((r.predicted[0] + p.freq[0]).hypot(r.predicted[1] + p.freq[1])) < near));
        found.push(best);
        if spots.is_empty() {
            break;
        }
    }
    found
}
