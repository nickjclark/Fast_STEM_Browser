//! Lattice geometry and the least-squares fit of a basis to measured spots.

use super::*;

#[inline]
pub(super) fn point(g: &Basis, h: i32, k: i32) -> [f64; 2] {
    [h as f64 * g[0][0] + k as f64 * g[1][0], h as f64 * g[0][1] + k as f64 * g[1][1]]
}

pub(super) fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

pub(super) fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

pub(super) fn len(a: [f64; 2]) -> f64 {
    a[0].hypot(a[1])
}

/// Angle between two vectors, 0 to 180 degrees.
pub(super) fn between(a: [f64; 2], b: [f64; 2]) -> f64 {
    cross(a, b).abs().atan2(dot(a, b)).to_degrees()
}

/// The real-space basis of a reciprocal basis: a_i . g_j = 1 when i = j, otherwise 0.
pub(super) fn real_basis(g: &Basis) -> Option<Basis> {
    let det = cross(g[0], g[1]);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    Some([[g[1][1] / det, -g[1][0] / det], [-g[0][1] / det, g[0][0] / det]])
}

pub(super) fn cell_values(g: &Basis) -> [f64; 3] {
    match real_basis(g) {
        Some(a) => [len(a[0]), len(a[1]), between(a[0], a[1])],
        None => [f64::NAN; 3],
    }
}

/// Stretch of a basis away from a perfect 60-degree hexagon: (largest / smallest stretch - 1) in
/// percent, and the on-screen direction of the largest.
pub(super) fn hex_stretch(g: &Basis) -> (f64, f64) {
    let (c, s) = (0.5, 3f64.sqrt() / 2.0 * cross(g[0], g[1]).signum());
    // T maps the ideal basis (1, 0), (c, s) on to g1, g2.
    let t = [[g[0][0], (g[1][0] - c * g[0][0]) / s], [g[0][1], (g[1][1] - c * g[0][1]) / s]];
    let (p, q, r) = (t[0][0] * t[0][0] + t[0][1] * t[0][1], t[0][0] * t[1][0] + t[0][1] * t[1][1], t[1][0] * t[1][0] + t[1][1] * t[1][1]);
    let mid = 0.5 * (p + r);
    let rad = (0.25 * (p - r) * (p - r) + q * q).sqrt();
    let (l1, l2) = (mid + rad, (mid - rad).max(1e-300));
    let axis = 0.5 * (2.0 * q).atan2(p - r);
    ((l1 / l2).sqrt() * 100.0 - 100.0, (-axis.to_degrees()).rem_euclid(180.0))
}

/// Side of the perfect hexagon with the same cell area as this basis.
pub(super) fn equal_area_a(g: &Basis) -> f64 {
    (2.0 / (3f64.sqrt() * cross(g[0], g[1]).abs())).sqrt()
}

impl Model {
    pub(super) fn params(self, g: &Basis) -> Vec<f64> {
        match self {
            Model::Free => vec![g[0][0], g[0][1], g[1][0], g[1][1]],
            Model::Hex(_) => vec![g[0][0], g[0][1]],
            Model::Rect(_) => vec![len(g[0]), len(g[1]), g[0][1].atan2(g[0][0])],
        }
    }

    pub(super) fn basis(self, p: &[f64]) -> Basis {
        match self {
            Model::Free => [[p[0], p[1]], [p[2], p[3]]],
            Model::Hex(side) => {
                let (c, s) = (0.5, side * 3f64.sqrt() / 2.0);
                [[p[0], p[1]], [c * p[0] - s * p[1], s * p[0] + c * p[1]]]
            }
            Model::Rect(side) => {
                let (co, si) = (p[2].cos(), p[2].sin());
                [[p[0] * co, p[0] * si], [-side * p[1] * si, side * p[1] * co]]
            }
        }
    }
}

/// Solve a symmetric positive-definite system and give the inverse. `None` if singular.
pub(super) fn invert(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    let top = (0..n).map(|i| a[i][i].abs()).fold(0.0, f64::max);
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|m| l[i][m] * l[j][m]).sum();
            if i == j {
                let d = a[i][i] - s;
                if d <= 1e-12 * top || !d.is_finite() {
                    return None;
                }
                l[i][i] = d.sqrt();
            } else {
                l[i][j] = (a[i][j] - s) / l[j][j];
            }
        }
    }
    let mut inv = vec![vec![0.0; n]; n];
    for c in 0..n {
        let mut y = vec![0.0; n];
        for i in 0..n {
            let e = f64::from(i == c);
            y[i] = (e - (0..i).map(|m| l[i][m] * y[m]).sum::<f64>()) / l[i][i];
        }
        for i in (0..n).rev() {
            inv[i][c] = (y[i] - (i + 1..n).map(|m| l[m][i] * inv[m][c]).sum::<f64>()) / l[i][i];
        }
    }
    Some(inv)
}

pub(super) fn flat(g: &Basis) -> [f64; 4] {
    [g[0][0], g[0][1], g[1][0], g[1][1]]
}

/// How each of (g1x, g1y, g2x, g2y) changes with each parameter.
pub(super) fn basis_jacobian(model: Model, p: &[f64]) -> Vec<[f64; 4]> {
    (0..p.len())
        .map(|j| {
            let e = 1e-6 * p[j].abs().max(1e-3);
            let (mut up, mut down) = (p.to_vec(), p.to_vec());
            up[j] += e;
            down[j] -= e;
            let (a, b) = (flat(&model.basis(&up)), flat(&model.basis(&down)));
            [(a[0] - b[0]) / (2.0 * e), (a[1] - b[1]) / (2.0 * e), (a[2] - b[2]) / (2.0 * e), (a[3] - b[3]) / (2.0 * e)]
        })
        .collect()
}

/// Weighted least squares of the basis to the spots, for any model.
pub(super) fn solve(model: Model, start: &Basis, obs: &[Obs], floor: f64) -> Option<Solved> {
    let mut p = model.params(start);
    let np = p.len();
    if obs.len() * 2 <= np {
        return None;
    }
    let mut inverse = None;
    for _ in 0..12 {
        let g = model.basis(&p);
        let jg = basis_jacobian(model, &p);
        let mut n = vec![vec![0.0; np]; np];
        let mut rhs = vec![0.0; np];
        for o in obs {
            let (hf, kf) = (o.h as f64, o.k as f64);
            let pr = point(&g, o.h, o.k);
            let r = [o.q[0] - pr[0], o.q[1] - pr[1]];
            let row: Vec<[f64; 2]> = jg.iter().map(|d| [hf * d[0] + kf * d[2], hf * d[1] + kf * d[3]]).collect();
            for a in 0..np {
                rhs[a] += o.w * (row[a][0] * r[0] + row[a][1] * r[1]);
                for b in 0..np {
                    n[a][b] += o.w * (row[a][0] * row[b][0] + row[a][1] * row[b][1]);
                }
            }
        }
        let inv = invert(&n)?;
        let step: Vec<f64> = (0..np).map(|a| (0..np).map(|b| inv[a][b] * rhs[b]).sum()).collect();
        for a in 0..np {
            p[a] += step[a];
        }
        inverse = Some(inv);
        let big = step.iter().zip(&p).all(|(s, v)| s.abs() <= 1e-11 * v.abs().max(1e-6));
        if big {
            break;
        }
    }
    let inv = inverse?;
    let g = model.basis(&p);
    let jg = basis_jacobian(model, &p);
    let mut plain = 0.0;
    // What the weighted fit does with position errors that are the same size on every spot.
    let mut meat = vec![vec![0.0; np]; np];
    for o in obs {
        let pr = point(&g, o.h, o.k);
        plain += (o.q[0] - pr[0]).powi(2) + (o.q[1] - pr[1]).powi(2);
        let (hf, kf) = (o.h as f64, o.k as f64);
        let row: Vec<[f64; 2]> = jg.iter().map(|d| [hf * d[0] + kf * d[2], hf * d[1] + kf * d[3]]).collect();
        for x in 0..np {
            for y in 0..np {
                meat[x][y] += o.w * o.w * (row[x][0] * row[y][0] + row[x][1] * row[y][1]);
            }
        }
    }
    let dof = (2 * obs.len() - np) as f64;
    // On real images the scatter of spot positions hardly depends on their strength, so one
    // noise level is taken for all of them. With strength-based errors, a few strong spots that
    // nearly determine the fit by themselves make its uncertainty look far too small.
    let s2 = (plain / dof).max(floor * floor);
    let mut params = vec![vec![0.0; np]; np];
    for x in 0..np {
        for y in 0..np {
            for u in 0..np {
                for v in 0..np {
                    params[x][y] += s2 * inv[x][u] * meat[u][v] * inv[v][y];
                }
            }
        }
    }
    let mut cov = [[0.0; 4]; 4];
    for (u, row) in cov.iter_mut().enumerate() {
        for (v, c) in row.iter_mut().enumerate() {
            for x in 0..np {
                for y in 0..np {
                    *c += jg[x][u] * params[x][y] * jg[y][v];
                }
            }
        }
    }
    Some(Solved { g, cov, rms: (plain / obs.len() as f64).sqrt() })
}

/// One standard error of a quantity worked out from the basis.
pub(super) fn propagate(g: &Basis, cov: &[[f64; 4]; 4], f: impl Fn(&Basis) -> f64) -> f64 {
    let v = flat(g);
    let mut grad = [0.0; 4];
    for (j, d) in grad.iter_mut().enumerate() {
        let e = 1e-6 * v[j].abs().max(1e-4);
        let (mut up, mut down) = (v, v);
        up[j] += e;
        down[j] -= e;
        let at = |t: [f64; 4]| f(&[[t[0], t[1]], [t[2], t[3]]]);
        *d = (at(up) - at(down)) / (2.0 * e);
    }
    let mut var = 0.0;
    for a in 0..4 {
        for b in 0..4 {
            var += grad[a] * cov[a][b] * grad[b];
        }
    }
    var.max(0.0).sqrt()
}

/// The shortest pair of vectors generating the same lattice.
pub(super) fn reduce(mut a: [f64; 2], mut b: [f64; 2]) -> Basis {
    for _ in 0..32 {
        if len(a) > len(b) {
            std::mem::swap(&mut a, &mut b);
        }
        let m = (dot(a, b) / dot(a, a)).round();
        if m == 0.0 {
            break;
        }
        b = [b[0] - m * a[0], b[1] - m * a[1]];
    }
    [a, b]
}

/// The starting basis for a seed.
pub(super) fn start_basis(seed: &Seed) -> Result<Basis, String> {
    let bad = |v: &[f64; 2]| !v[0].is_finite() || !v[1].is_finite() || (v[0] == 0.0 && v[1] == 0.0);
    if seed.spots.iter().any(bad) {
        return Err("a starting spot is at the centre of the FFT, or is not a number".into());
    }
    if let Some([(h1, k1), (h2, k2)]) = seed.indices {
        let [p, q] = seed.spots.as_slice() else { return Err("two labelled spots are needed".into()) };
        let det = (h1 * k2 - h2 * k1) as f64;
        if det == 0.0 {
            return Err("the two labelled reflections are in line, so they don't define a lattice".into());
        }
        let (a, b, c, d) = (h1 as f64, k1 as f64, h2 as f64, k2 as f64);
        return Ok([[(d * p[0] - b * q[0]) / det, (d * p[1] - b * q[1]) / det], [(a * q[0] - c * p[0]) / det, (a * q[1] - c * p[1]) / det]]);
    }
    match (seed.kind, seed.spots.as_slice()) {
        (LatticeKind::Hexagonal, [p]) => {
            let (c, s) = (0.5, 3f64.sqrt() / 2.0);
            Ok([*p, [c * p[0] - s * p[1], s * p[0] + c * p[1]]])
        }
        (LatticeKind::Hexagonal, [p, q]) => hex_from_two(*p, *q),
        (LatticeKind::Rectangular, [p, q]) => {
            let t = between(*p, *q);
            if (t - 90.0).abs() > 8.0 {
                return Err(format!("the two spots are {t:.1} degrees apart, too far from a right angle for a rectangular lattice"));
            }
            Ok([*p, *q])
        }
        (LatticeKind::Oblique, [p, q]) => {
            if cross(*p, *q).abs() < 1e-3 * len(*p) * len(*q) {
                return Err("the two spots are in line, so they don't define a lattice".into());
            }
            Ok(reduce(*p, *q))
        }
        (LatticeKind::Hexagonal, _) => Err("a hexagonal lattice needs one or two starting spots".into()),
        _ => Err("this lattice type needs two starting spots".into()),
    }
}

/// A 60-degree basis in which two chosen spots are low-order reflections. They may be from
/// different shells, such as (1 0) and (1 1).
pub(super) fn hex_from_two(p: [f64; 2], q: [f64; 2]) -> Result<Basis, String> {
    if cross(p, q).abs() < 1e-3 * len(p) * len(q) {
        return Err("the two spots are in line, so they don't define a lattice".into());
    }
    let shell = |h: i32, k: i32| h * h + h * k + k * k;
    let mut best: Option<(i32, f64, Basis)> = None;
    for h1 in -3..=3 {
        for k1 in -3..=3 {
            for h2 in -3..=3 {
                for k2 in -3..=3 {
                    let det = (h1 * k2 - h2 * k1) as f64;
                    if det == 0.0 {
                        continue;
                    }
                    let g1 = [(k2 as f64 * p[0] - k1 as f64 * q[0]) / det, (k2 as f64 * p[1] - k1 as f64 * q[1]) / det];
                    let g2 = [(h1 as f64 * q[0] - h2 as f64 * p[0]) / det, (h1 as f64 * q[1] - h2 as f64 * p[1]) / det];
                    let ratio = len(g2) / len(g1);
                    let angle = between(g1, g2);
                    if (ratio - 1.0).abs() > 0.08 || (angle - 60.0).abs() > 5.0 {
                        continue;
                    }
                    let cost = shell(h1, k1) + shell(h2, k2);
                    let err = (ratio - 1.0).abs() + (angle - 60.0).abs() / 60.0;
                    if best.as_ref().is_none_or(|b| cost < b.0 || (cost == b.0 && err < b.1 - 1e-9)) {
                        best = Some((cost, err, [g1, g2]));
                    }
                }
            }
        }
    }
    best.map(|b| b.2).ok_or_else(|| format!("these two spots ({:.1} degrees apart, lengths in the ratio {:.3}) don't fit a hexagonal lattice", between(p, q), len(q) / len(p)))
}
