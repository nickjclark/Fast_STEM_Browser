//! Fitting and taking off a smooth background.

use super::*;

/// Solve a linear system by Gaussian elimination with partial pivoting.
pub(super) fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        let p = (i..n).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs())).unwrap();
        a.swap(i, p);
        b.swap(i, p);
        let d = a[i][i];
        if d.abs() < 1e-300 {
            continue;
        }
        for r in i + 1..n {
            let f = a[r][i] / d;
            if f != 0.0 {
                for c in i..n {
                    a[r][c] -= f * a[i][c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    for i in (0..n).rev() {
        let mut v = b[i];
        for c in i + 1..n {
            v -= a[i][c] * b[c];
        }
        b[i] = if a[i][i].abs() < 1e-300 { 0.0 } else { v / a[i][i] };
    }
    b
}

/// Legendre polynomials P0..=Pn at t in [-1, 1]. They keep the fit well conditioned.
pub(super) fn legendre(t: f64, n: usize, out: &mut [f64]) {
    out[0] = 1.0;
    if n >= 1 {
        out[1] = t;
    }
    for k in 2..=n {
        out[k] = ((2 * k - 1) as f64 * t * out[k - 1] - (k - 1) as f64 * out[k - 2]) / k as f64;
    }
}

/// Subtract a least-squares polynomial of total degree `order` in x and y, fitted on every
/// s-th pixel with s = max(1, min(h, w) // 128), and add its mean back. Order 1 is the Python
/// app's "flatten".
pub fn flatten_poly(src: &[f32], w: usize, h: usize, order: usize, stop: &Stop) -> Res<Vec<f32>> {
    let s = (w.min(h) / 128).max(1);
    let terms: Vec<(usize, usize)> = (0..=order).flat_map(|i| (0..=order - i).map(move |j| (i, j))).collect();
    let nt = terms.len();
    let coord = |v: usize, n: usize| if n > 1 { 2.0 * v as f64 / (n - 1) as f64 - 1.0 } else { 0.0 };
    let table = |n: usize| -> Vec<f64> {
        let mut t = vec![0f64; n * (order + 1)];
        for (v, c) in t.chunks_mut(order + 1).enumerate() {
            legendre(coord(v, n), order, c);
        }
        t
    };
    let (px, py) = (table(w), table(h));
    let ys: Vec<usize> = (0..h).step_by(s).collect();
    let (ata, atb) = ys
        .par_iter()
        .fold(
            || (vec![0f64; nt * nt], vec![0f64; nt], vec![0f64; nt]),
            |(mut m, mut v, mut b), &y| {
                for x in (0..w).step_by(s) {
                    let val = src[y * w + x] as f64;
                    if !val.is_finite() {
                        continue;
                    }
                    for (t, &(i, j)) in terms.iter().enumerate() {
                        b[t] = px[x * (order + 1) + i] * py[y * (order + 1) + j];
                    }
                    for a in 0..nt {
                        v[a] += b[a] * val;
                        for c in a..nt {
                            m[a * nt + c] += b[a] * b[c];
                        }
                    }
                }
                (m, v, b)
            },
        )
        .map(|(m, v, _)| (m, v))
        .reduce(
            || (vec![0f64; nt * nt], vec![0f64; nt]),
            |(mut m, mut v), (n, u)| {
                m.iter_mut().zip(&n).for_each(|(p, q)| *p += q);
                v.iter_mut().zip(&u).for_each(|(p, q)| *p += q);
                (m, v)
            },
        );
    stop.check()?;
    let mut a = vec![vec![0f64; nt]; nt];
    for i in 0..nt {
        for j in i..nt {
            a[i][j] = ata[i * nt + j];
            a[j][i] = ata[i * nt + j];
        }
    }
    let coef = solve(a, atb);
    let (terms, coef, px, py) = (&terms, &coef, &px, &py);
    let mut out = vec![0f32; w * h];
    let total: f64 = out
        .par_chunks_mut(w)
        .enumerate()
        .map_init(
            || vec![0f64; order + 1],
            |by_x, (y, o)| {
                if stop.stale() {
                    return 0.0;
                }
                by_x.fill(0.0);
                for (t, &(i, j)) in terms.iter().enumerate() {
                    by_x[i] += coef[t] * py[y * (order + 1) + j];
                }
                let mut sum = 0.0;
                for (x, v) in o.iter_mut().enumerate() {
                    let p = &px[x * (order + 1)..(x + 1) * (order + 1)];
                    let fit: f64 = p.iter().zip(by_x.iter()).map(|(a, b)| a * b).sum();
                    let f = fit as f32;
                    sum += f as f64;
                    *v = src[y * w + x] - f;
                }
                sum
            },
        )
        .sum();
    stop.check()?;
    let mean = (total / (w * h) as f64) as f32;
    out.par_iter_mut().for_each(|v| *v += mean);
    Ok(out)
}

/// Subtract a background image and add its mean back.
pub fn subtract_keep_mean(src: &[f32], bg: &[f32]) -> Vec<f32> {
    let mean = (bg.par_iter().map(|v| *v as f64).sum::<f64>() / bg.len().max(1) as f64) as f32;
    src.par_iter().zip(bg.par_iter()).map(|(a, b)| a - b + mean).collect()
}
