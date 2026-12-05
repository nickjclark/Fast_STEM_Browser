//! Fitting one lattice from a seed, or several at once, with each spot's verdict.

use super::*;

/// The reflections inside the FFT up to an order, one of each mirror pair, lowest first.
pub(super) fn predicted(map: &FftMap, kind: LatticeKind, g: &Basis, order: i32, max_freq: Option<f64>) -> Vec<(i32, i32)> {
    let mut out = Vec::new();
    for h in 0..=order {
        for k in -order..=order {
            if (h == 0 && k <= 0) || order_of(kind, h, k) > order {
                continue;
            }
            let q = point(g, h, k);
            let px = map.to_px(q);
            if !map.fits(px) || map.in_centre(px[0], px[1]) || max_freq.is_some_and(|m| len(q) > m) {
                continue;
            }
            out.push((h, k));
        }
    }
    out.sort_by(|a, b| len(point(g, a.0, a.1)).total_cmp(&len(point(g, b.0, b.1))).then(a.cmp(b)));
    out
}

/// Every predicted spot of a lattice, mirror images included, in FFT pixels.
pub(super) fn all_spots(map: &FftMap, kind: LatticeKind, g: &Basis, order: i32, max_freq: Option<f64>) -> Vec<(i32, i32, [f64; 2])> {
    let mut v = Vec::new();
    for (h, k) in predicted(map, kind, g, order, max_freq) {
        let p = map.to_px(point(g, h, k));
        v.push((h, k, p));
        v.push((h, k, [-p[0], -p[1]]));
    }
    v
}

/// Look for each predicted reflection of lattice `l`.
pub(super) fn observe(map: &FftMap, l: usize, spots: &[Vec<(i32, i32, [f64; 2])>], g: &Basis, list: &[(i32, i32)], rho: f64, min_ratio: f64) -> Vec<Measured> {
    let [lx, ly] = map.lobe;
    let others: Vec<[f64; 2]> = spots.iter().enumerate().filter(|(m, _)| *m != l).flat_map(|(_, v)| v.iter().map(|s| s.2)).collect();
    let limit = map.threshold(rho, min_ratio);
    list.par_iter()
        .map(|&(h, k)| {
            let at = map.to_px(point(g, h, k));
            // Predictions this close can't be measured separately.
            let close = |p: [f64; 2]| ((p[0] - at[0]) / lx).powi(2) + ((p[1] - at[1]) / ly).powi(2) < RESOLVE * RESOLVE;
            let shared_with: Vec<usize> = spots.iter().enumerate().filter(|(m, v)| *m != l && v.iter().any(|s| close(s.2))).map(|(m, _)| m).collect();
            let keep: Vec<[f64; 2]> = if shared_with.is_empty() { others.clone() } else { others.iter().filter(|p| !close(**p)).copied().collect() };
            let found = map.find(at, rho, &keep).filter(|f| f.ratio >= limit);
            Measured { h, k, found, shared_with }
        })
        .collect()
}

/// Weighted fit with outliers removed. Returns the fit and which measurements were dropped.
pub(super) fn fit_with_trim(map: &FftMap, model: Model, start: &Basis, measured: &[Measured]) -> Option<(Solved, Vec<(i32, i32)>)> {
    let floor = POSITION_FLOOR_PX * map.df[0].min(map.df[1]);
    let mut use_: Vec<Obs> = measured
        .iter()
        .filter(|m| m.shared_with.is_empty())
        .filter_map(|m| {
            let f = m.found.as_ref()?;
            Some(Obs { h: m.h, k: m.k, q: [f.px[0] * map.df[0], f.px[1] * map.df[1]], w: f.ratio.min(MAX_WEIGHT) })
        })
        .collect();
    let mut dropped = Vec::new();
    let mut s = solve(model, start, &use_, floor)?;
    for _ in 0..6 {
        if use_.len() <= MIN_SPOTS {
            break;
        }
        let res: Vec<f64> = use_
            .iter()
            .map(|o| {
                let p = point(&s.g, o.h, o.k);
                ((o.q[0] - p[0]) / map.df[0]).hypot((o.q[1] - p[1]) / map.df[1])
            })
            .collect();
        let mut sorted = res.clone();
        sorted.sort_by(f64::total_cmp);
        let med = sorted[sorted.len() / 2];
        let limit = (4.0 * 1.4826 * med).max(0.35 * map.lobe[0].min(map.lobe[1]));
        let worst = res.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, v)| (i, *v))?;
        if worst.1 <= limit {
            break;
        }
        let o = use_.remove(worst.0);
        dropped.push((o.h, o.k));
        s = solve(model, &s.g, &use_, floor)?;
    }
    Some((s, dropped))
}

pub(super) fn side(g: &Basis) -> f64 {
    let c = cross(g[0], g[1]);
    if c < 0.0 { -1.0 } else { 1.0 }
}

/// The model the working fit uses: symmetry-held while few spots are known.
pub(super) fn working_model(kind: LatticeKind, g: &Basis, spots: usize, constrain: bool) -> Model {
    match kind {
        LatticeKind::Hexagonal if constrain || spots < 4 => Model::Hex(side(g)),
        LatticeKind::Rectangular if constrain => Model::Rect(side(g)),
        _ => Model::Free,
    }
}

/// True if the indices include two reflections that aren't in line.
pub(super) fn spans(m: &[Measured]) -> bool {
    let u: Vec<(i32, i32)> = m.iter().filter(|x| x.found.is_some() && x.shared_with.is_empty()).map(|x| (x.h, x.k)).collect();
    u.iter().any(|a| u.iter().any(|b| a.0 * b.1 - a.1 * b.0 != 0))
}

/// Spots in between the lattice's own reflections, which mean it is really a finer one.
pub(super) fn finer_lattice_note(map: &FftMap, kind: LatticeKind, g: &Basis, others: &[[f64; 2]], opts: &FitOptions) -> Option<String> {
    let third = |a: f64, b: f64| [(a * g[0][0] + b * g[1][0]) / 3.0, (a * g[0][1] + b * g[1][1]) / 3.0];
    let mut candidates: Vec<([f64; 2], &str)> = vec![
        ([g[0][0] / 2.0, g[0][1] / 2.0], "half"),
        ([g[1][0] / 2.0, g[1][1] / 2.0], "half"),
        ([(g[0][0] + g[1][0]) / 2.0, (g[0][1] + g[1][1]) / 2.0], "half"),
    ];
    if kind == LatticeKind::Hexagonal {
        candidates.push((third(1.0, 1.0), "third"));
        candidates.push((third(2.0, -1.0), "third"));
        candidates.push((third(-1.0, 2.0), "third"));
    }
    let rho = 1.0;
    let limit = map.threshold(rho, opts.min_ratio.max(MIN_SPOT_RATIO));
    let mut hits = 0;
    let mut sample = None;
    for (q, what) in candidates {
        let px = map.to_px(q);
        if !map.fits(px) || map.in_centre(px[0], px[1]) {
            continue;
        }
        let taken = others.iter().any(|o| ((o[0] - px[0]) / map.lobe[0]).powi(2) + ((o[1] - px[1]) / map.lobe[1]).powi(2) < 2.25);
        if taken {
            continue;
        }
        if map.find(px, rho, &[]).is_some_and(|f| f.ratio >= limit) {
            hits += 1;
            sample = Some((1.0 / len(q), what));
        }
    }
    sample.filter(|_| hits >= 2).map(|(d, what)| {
        format!("there are also spots at {what}-order positions (for example at a spacing of {d:.4} {}), so the true lattice may be finer than this one and these labels too high", map.unit)
    })
}

pub(super) fn build(
    map: &FftMap,
    kind: LatticeKind,
    opts: &FitOptions,
    g_free: &Solved,
    final_s: &Solved,
    constrained: bool,
    rows: Vec<Reflection>,
    others: &[[f64; 2]],
) -> LatticeFit {
    let g = final_s.g;
    let [c_a, c_b, c_g] = cell_values(&g);
    let a = real_basis(&g).expect("a fitted basis has area");
    let cell = Cell {
        a: c_a,
        b: c_b,
        gamma_deg: c_g,
        a_err: propagate(&g, &final_s.cov, |x| cell_values(x)[0]),
        b_err: propagate(&g, &final_s.cov, |x| cell_values(x)[1]),
        gamma_err: propagate(&g, &final_s.cov, |x| cell_values(x)[2]),
    };
    let obs: Vec<Obs> = rows
        .iter()
        .filter(|r| r.status == SpotStatus::Used)
        .filter_map(|r| Some(Obs { h: r.h, k: r.k, q: r.measured?, w: r.strength.min(MAX_WEIGHT) }))
        .collect();
    let floor = POSITION_FLOOR_PX * map.df[0].min(map.df[1]);
    // Direction: for a hexagon, that of the best perfect hexagon, which a distortion doesn't bias
    // towards any one of its axes.
    let (orientation_deg, orientation_err, perfect) = if kind == LatticeKind::Hexagonal {
        match solve(Model::Hex(side(&g_free.g)), &g_free.g, &obs, floor) {
            Some(h) => {
                let e = propagate(&h.g, &h.cov, |x| screen_angle(x[0]));
                (screen_angle(h.g[0]).rem_euclid(60.0), e, Some(h))
            }
            None => (screen_angle(g[0]).rem_euclid(60.0), f64::NAN, None),
        }
    } else {
        (screen_angle(g[0]).rem_euclid(180.0), propagate(&g, &final_s.cov, |x| screen_angle(x[0])), None)
    };
    let departure = (kind == LatticeKind::Hexagonal).then(|| {
        let f = &g_free.g;
        let (anisotropy, axis) = hex_stretch(f);
        let rms_px_if_perfect = perfect.as_ref().map_or(f64::NAN, |h| {
            let t: f64 = obs
                .iter()
                .map(|o| {
                    let p = point(&h.g, o.h, o.k);
                    ((o.q[0] - p[0]) / map.df[0]).powi(2) + ((o.q[1] - p[1]) / map.df[1]).powi(2)
                })
                .sum();
            (t / obs.len().max(1) as f64).sqrt()
        });
        HexDeparture {
            anisotropy_percent: anisotropy,
            anisotropy_err: propagate(f, &g_free.cov, |x| hex_stretch(x).0),
            axis_deg: axis,
            length_ratio: len(f[1]) / len(f[0]),
            angle_deg: between(f[0], f[1]),
            rms_px_if_perfect,
            equal_area_a: equal_area_a(f),
            equal_area_a_err: propagate(f, &g_free.cov, equal_area_a),
        }
    });
    let quality = judge(map, kind, &g, final_s, &rows, others, opts);
    LatticeFit {
        kind,
        constrained,
        g1: g[0],
        g2: g[1],
        a1: a[0],
        a2: a[1],
        cell,
        unit: map.unit.clone(),
        orientation_deg,
        orientation_err,
        departure,
        reflections: rows,
        quality,
        free_basis: g_free.g,
        free_cov: g_free.cov,
    }
}

/// An honest summary of how far the fit can be trusted.
pub(super) fn judge(map: &FftMap, kind: LatticeKind, g: &Basis, s: &Solved, rows: &[Reflection], others: &[[f64; 2]], opts: &FitOptions) -> Quality {
    let used: Vec<&Reflection> = rows.iter().filter(|r| r.status == SpotStatus::Used).collect();
    let n = used.len();
    let highest = used.iter().map(|r| order_of(kind, r.h, r.k)).max().unwrap_or(0);
    let predicted_to_highest = rows.iter().filter(|r| order_of(kind, r.h, r.k) <= highest && r.status != SpotStatus::Shared).count();
    let rms_px = (used.iter().map(|r| r.residual_px.unwrap_or(0.0).powi(2)).sum::<f64>() / n.max(1) as f64).sqrt();
    let spot = (map.lobe[0] * map.lobe[1]).sqrt();
    let rms_of_spot = rms_px / spot;
    let mut notes = Vec::new();
    let mut verdict = Verdict::Good;
    let lower = |v: &mut Verdict, to: Verdict| {
        if to == Verdict::Poor || *v == Verdict::Good {
            *v = to;
        }
    };
    if n < 4 {
        lower(&mut verdict, Verdict::Poor);
        notes.push(format!("only {n} reflections were found, too few to check the fit"));
    } else if n < 6 {
        lower(&mut verdict, Verdict::Fair);
        notes.push(format!("only {n} reflections were found"));
    }
    if rms_of_spot > 0.35 {
        lower(&mut verdict, Verdict::Poor);
        notes.push(format!("the spots are far from the fitted lattice (typically {:.0}% of a spot's width)", rms_of_spot * 100.0));
    } else if rms_of_spot > 0.15 {
        lower(&mut verdict, Verdict::Fair);
        notes.push(format!("the spots are only moderately close to the fitted lattice (typically {:.0}% of a spot's width)", rms_of_spot * 100.0));
    }
    if predicted_to_highest > 0 && (n as f64) < 0.4 * predicted_to_highest as f64 {
        lower(&mut verdict, Verdict::Fair);
        notes.push(format!("only {n} of the {predicted_to_highest} reflections expected up to the highest order found are there"));
    }
    let shared = rows.iter().filter(|r| r.status == SpotStatus::Shared).count();
    if shared > 0 {
        notes.push(format!("{shared} reflections coincide with another lattice and were left out of the fit"));
    }
    let outliers = rows.iter().filter(|r| r.status == SpotStatus::Outlier).count();
    if outliers > 0 {
        notes.push(format!("{outliers} reflections were too far from the lattice and were left out"));
    }
    if let Some(note) = finer_lattice_note(map, kind, g, others, opts) {
        lower(&mut verdict, Verdict::Fair);
        notes.push(note);
    }
    Quality { verdict, notes, used: n, predicted: rows.len(), predicted_to_highest, rms: s.rms, rms_px, rms_of_spot }
}

/// Fit one lattice.
pub fn fit_lattice(map: &FftMap, seed: &Seed, opts: &FitOptions) -> Result<LatticeFit, FitFailure> {
    fit_lattices(map, std::slice::from_ref(seed), opts).fits.remove(0)
}

/// Fit several lattices together, and give the twist between each pair that fitted.
pub fn fit_lattices(map: &FftMap, seeds: &[Seed], opts: &FitOptions) -> MultiFit {
    let fail = |reason: String| FitFailure { reason, accepted: 0, needed: MIN_SPOTS, reflections: vec![] };
    let max_order = opts.max_order.clamp(1, 12);
    let starts: Vec<Result<Basis, String>> = seeds.iter().map(start_basis).collect();
    let mut bases: Vec<Option<Basis>> = starts.iter().map(|s| s.as_ref().ok().copied()).collect();
    let kinds: Vec<LatticeKind> = seeds.iter().map(|s| s.kind).collect();
    let spots_of = |bases: &[Option<Basis>], order: i32| -> Vec<Vec<(i32, i32, [f64; 2])>> {
        bases.iter().zip(&kinds).map(|(b, k)| b.as_ref().map_or(vec![], |g| all_spots(map, *k, g, order, opts.max_freq))).collect()
    };
    let spot_size = (map.lobe[0] * map.lobe[1]).sqrt();
    // How far to search: wide for the first spots, then close to what the fit predicts.
    let first_rho: Vec<f64> = bases
        .iter()
        .map(|b| {
            b.as_ref().map_or(1.5, |g| {
                let shortest = len(map.to_px(g[0])).min(len(map.to_px(g[1])));
                (opts.seed_tolerance * shortest / spot_size).max(1.5).min(0.3 * shortest / spot_size)
            })
        })
        .collect();
    let mut rho = first_rho.clone();
    for order in 1..=max_order {
        // Every lattice's spots are placed from the same state of the fit.
        let spots = spots_of(&bases, max_order);
        let mut next = bases.clone();
        for l in 0..bases.len() {
            let Some(g) = bases[l] else { continue };
            let list = predicted(map, kinds[l], &g, order, opts.max_freq);
            if list.is_empty() {
                continue;
            }
            let measured = observe(map, l, &spots, &g, &list, rho[l], opts.min_ratio);
            let count = measured.iter().filter(|m| m.found.is_some() && m.shared_with.is_empty()).count();
            if count < 2 || !spans(&measured) {
                continue;
            }
            let model = working_model(kinds[l], &g, count, opts.constrain);
            if let Some((s, _)) = fit_with_trim(map, model, &g, &measured) {
                next[l] = Some(s.g);
                rho[l] = (1.25 + 3.0 * s.rms / map.df[0].min(map.df[1]) / spot_size).min(first_rho[l]).max(1.25);
            }
        }
        bases = next;
    }
    // Final pass: every lattice at its best position, at all orders.
    let spots = spots_of(&bases, max_order);
    let others_for = |l: usize| -> Vec<[f64; 2]> { spots.iter().enumerate().filter(|(m, _)| *m != l).flat_map(|(_, v)| v.iter().map(|s| s.2)).collect() };
    let mut fits = Vec::with_capacity(seeds.len());
    for l in 0..seeds.len() {
        let g = match (&starts[l], bases[l]) {
            (Err(e), _) => {
                fits.push(Err(fail(e.clone())));
                continue;
            }
            (_, Some(g)) => g,
            _ => {
                fits.push(Err(fail("no starting lattice".into())));
                continue;
            }
        };
        let list = predicted(map, kinds[l], &g, max_order, opts.max_freq);
        let measured = observe(map, l, &spots, &g, &list, rho[l], opts.min_ratio);
        let count = measured.iter().filter(|m| m.found.is_some() && m.shared_with.is_empty()).count();
        let row = |m: &Measured, g: &Basis, status: SpotStatus| -> Reflection {
            let p = point(g, m.h, m.k);
            let measured_q = m.found.as_ref().map(|f| [f.px[0] * map.df[0], f.px[1] * map.df[1]]);
            let residual = measured_q.map(|q| (q[0] - p[0]).hypot(q[1] - p[1]));
            let residual_px = measured_q.map(|q| ((q[0] - p[0]) / map.df[0]).hypot((q[1] - p[1]) / map.df[1]));
            Reflection {
                h: m.h,
                k: m.k,
                predicted: p,
                measured: measured_q,
                d: 1.0 / len(p),
                strength: m.found.as_ref().map_or(0.0, |f| f.ratio),
                residual,
                residual_px,
                status,
                shared_with: m.shared_with.clone(),
            }
        };
        let status_of = |m: &Measured, dropped: &[(i32, i32)]| {
            if !m.shared_with.is_empty() {
                SpotStatus::Shared
            } else if m.found.is_none() {
                SpotStatus::NotFound
            } else if dropped.contains(&(m.h, m.k)) {
                SpotStatus::Outlier
            } else {
                SpotStatus::Used
            }
        };
        let give_up = |reason: String, accepted: usize| {
            let rows: Vec<Reflection> = measured.iter().map(|m| row(m, &g, status_of(m, &[]))).collect();
            FitFailure { reason, accepted, needed: MIN_SPOTS, reflections: rows }
        };
        if count < MIN_SPOTS {
            let overlapping = measured.iter().filter(|m| !m.shared_with.is_empty()).count();
            let why = if overlapping > 0 {
                format!("only {count} of the {} predicted reflections can be used: {overlapping} overlap another lattice's spots too closely to measure, and the rest don't stand above the background. At least {MIN_SPOTS} are needed. A narrower window may separate them", list.len())
            } else {
                format!("only {count} of the {} predicted reflections stand above the background; at least {MIN_SPOTS} are needed", list.len())
            };
            fits.push(Err(give_up(why, count)));
            continue;
        }
        if !spans(&measured) {
            fits.push(Err(give_up("the reflections found all lie along one line, so they don't define a lattice".into(), count)));
            continue;
        }
        // Free fit, always: it measures the departure from perfect symmetry.
        let Some((free, dropped)) = fit_with_trim(map, Model::Free, &g, &measured) else {
            fits.push(Err(give_up("the reflections found don't determine a lattice".into(), count)));
            continue;
        };
        let accepted = count - dropped.len();
        if accepted < MIN_SPOTS {
            fits.push(Err(give_up(format!("only {accepted} reflections agree with each other; at least {MIN_SPOTS} are needed"), accepted)));
            continue;
        }
        let constrained = opts.constrain && kinds[l] != LatticeKind::Oblique;
        let chosen = if constrained {
            let model = match kinds[l] {
                LatticeKind::Hexagonal => Model::Hex(side(&free.g)),
                _ => Model::Rect(side(&free.g)),
            };
            let kept: Vec<Obs> = measured
                .iter()
                .filter(|m| m.shared_with.is_empty() && !dropped.contains(&(m.h, m.k)))
                .filter_map(|m| {
                    let f = m.found.as_ref()?;
                    Some(Obs { h: m.h, k: m.k, q: [f.px[0] * map.df[0], f.px[1] * map.df[1]], w: f.ratio.min(MAX_WEIGHT) })
                })
                .collect();
            match solve(model, &free.g, &kept, POSITION_FLOOR_PX * map.df[0].min(map.df[1])) {
                Some(s) => s,
                None => {
                    fits.push(Err(give_up("the constrained fit could not be solved".into(), accepted)));
                    continue;
                }
            }
        } else {
            Solved { g: free.g, cov: free.cov, rms: free.rms }
        };
        let rows: Vec<Reflection> = measured.iter().map(|m| row(m, &chosen.g, status_of(m, &dropped))).collect();
        let others = others_for(l);
        fits.push(Ok(build(map, kinds[l], opts, &free, &chosen, constrained, rows, &others)));
    }
    let mut twists = Vec::new();
    for i in 0..fits.len() {
        for j in i + 1..fits.len() {
            if let (Ok(a), Ok(b)) = (&fits[i], &fits[j]) {
                twists.push((i, j, twist(a, b)));
            }
        }
    }
    MultiFit { fits, twists }
}

/// The same lattice described by each basis its symmetry allows, with the hand of `like`.
pub(super) fn equivalent_bases(kind: LatticeKind, g: &Basis, like: &Basis) -> Vec<Basis> {
    let neg = |v: [f64; 2]| [-v[0], -v[1]];
    let same_hand = if side(g) == side(like) {
        *g
    } else if kind == LatticeKind::Hexagonal {
        [g[1], g[0]]
    } else {
        [g[0], neg(g[1])]
    };
    if kind == LatticeKind::Hexagonal {
        let mut out = Vec::with_capacity(6);
        let mut c = same_hand;
        for _ in 0..6 {
            out.push(c);
            // Turning a 60-degree basis by 60 degrees.
            c = [c[1], [c[1][0] - c[0][0], c[1][1] - c[0][1]]];
        }
        out
    } else {
        vec![same_hand, [neg(same_hand[0]), neg(same_hand[1])]]
    }
}

/// The rotation, in degrees, that takes basis `a` to basis `b`. If both carry the same distortion
/// D, then b a^-1 = D R D^-1, which has the trace and determinant of R itself, so the angle found
/// doesn't depend on D. `None` if the two bases have opposite hands.
pub(super) fn rotation_between(a: &Basis, b: &Basis) -> Option<f64> {
    let det = cross(a[0], a[1]);
    if det == 0.0 {
        return None;
    }
    let inv = [[a[1][1] / det, -a[1][0] / det], [-a[0][1] / det, a[0][0] / det]];
    let m00 = b[0][0] * inv[0][0] + b[1][0] * inv[1][0];
    let m01 = b[0][0] * inv[0][1] + b[1][0] * inv[1][1];
    let m10 = b[0][1] * inv[0][0] + b[1][1] * inv[1][0];
    let m11 = b[0][1] * inv[0][1] + b[1][1] * inv[1][1];
    let d = m00 * m11 - m01 * m10;
    if d <= 0.0 {
        return None;
    }
    let f = d.sqrt();
    let (p, q, r, t) = (m00 / f, m01 / f, m10 / f, m11 / f);
    let cos = 0.5 * (p + t);
    let sin2 = -((p - t) * (p - t) + 4.0 * q * r) / 4.0;
    let sin = sin2.max(0.0).sqrt() * if r - q < 0.0 { -1.0 } else { 1.0 };
    Some(sin.atan2(cos).to_degrees())
}

/// The smallest rotation from lattice `a` to lattice `b` that their symmetry allows.
pub(super) fn smallest_rotation(kind: LatticeKind, a: &Basis, b: &Basis) -> Option<f64> {
    equivalent_bases(kind, b, a).iter().filter_map(|c| rotation_between(a, c)).min_by(|x, y| x.abs().total_cmp(&y.abs()))
}
