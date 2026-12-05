//! The corrected and upsampled images from the shifts.

use super::*;

/// The bright field made phase-like, as py4DSTEM's `Parallax.aberration_correct`: each spatial
/// frequency's sign set by the sign of the bright field's transfer there (from the defocus and
/// two-fold astigmatism), so that the bands the defocus turned over are turned back; and the
/// frequencies past twice the convergence semi-angle, where the bright field holds nothing, left
/// out. `image` is `size` (rows, columns) on a grid `u` times finer than the scan; `o` gives the
/// turn and mirroring between the pattern's axes and the scan's, the aberrations, the wavelength,
/// semi-angle and scan step. The image is mirrored both ways first, so its edges join smoothly.
/// Returns its contrast (its value over its mean, less 1), corrected.
pub fn corrected(image: &[f32], size: [usize; 2], u: usize, o: &Optics) -> Vec<f32> {
    let [h, w] = size;
    let mean = image.iter().map(|v| *v as f64).sum::<f64>() / image.len().max(1) as f64;
    if !(mean.abs() > 0.0) || h * w == 0 {
        return vec![0.0; h * w];
    }
    let (h2, w2) = (2 * h, 2 * w);
    let mut d = vec![Complex::new(0f32, 0.0); h2 * w2];
    for r in 0..h2 {
        let rr = if r < h { r } else { h2 - 1 - r };
        for c in 0..w2 {
            let cc = if c < w { c } else { w2 - 1 - c };
            d[r * w2 + c] = Complex::new((image[rr * w + cc] as f64 / mean - 1.0) as f32, 0.0);
        }
    }
    let never = Stop::never();
    fft::fft2(&mut d, w2, h2, false, &never).expect("never stopped");
    // A frequency of the grid as an angle, on the pattern's axes: the turn undone, then the axes
    // swapped back if mirrored (as SSB's).
    let step = o.step / u.max(1) as f64;
    let (s, c) = ((-o.turn.0).to_radians().sin(), (-o.turn.0).to_radians().cos());
    let limit = 2.0 * o.semi_angle;
    d.par_chunks_mut(w2).enumerate().for_each(|(r, row)| {
        let ty = o.wavelength * freq(r, h2) / step;
        for (cx, v) in row.iter_mut().enumerate() {
            let tx = o.wavelength * freq(cx, w2) / step;
            let (ax, ay) = (c * tx - s * ty, s * tx + c * ty);
            let (ax, ay) = if o.turn.1 { (ay, ax) } else { (ax, ay) };
            let sign = if (r == 0 && cx == 0) || ax.hypot(ay) > limit { 0.0 } else { CTF_SIGN * o.chi(ax, ay).sin().signum() };
            *v *= sign as f32;
        }
    });
    fft::fft2(&mut d, w2, h2, true, &never).expect("never stopped");
    let scale = 1.0 / (h2 * w2) as f32;
    (0..h * w).map(|i| d[(i / w) * w2 + i % w].re * scale).collect()
}

pub(super) fn apply(m: [[f64; 2]; 2], k: [f64; 2]) -> [f64; 2] {
    [m[0][0] * k[0] + m[0][1] * k[1], m[1][0] * k[0] + m[1][1] * k[1]]
}

/// The sums of [`Stack::upsampled`] before they are smoothed and divided, on a grid `u` times
/// finer than the scan: the weights, the weighted counts (as each group's value over its mean)
/// and, with moments, the counts weighted by each moment and the weights by each moment. Each group's image moved back by its
/// shift (scan columns, rows), each value shared between the four nearest points of the grid.
/// Worked out a row of the grid at a time, the rows shared out between the cores.
pub(super) fn sums(st: &Stack, shifts: &[[f64; 2]], u: usize) -> Vec<Vec<f32>> {
    let [h, w] = st.scan;
    let n = h * w;
    let (hu, wu) = (h * u, w * u);
    let k = if st.moments.is_empty() { 2 } else { 9 };
    // Where each group's pixel (y, x) lands: (y - shift) u + (u - 1) / 2, the same fraction for
    // all its pixels.
    struct Place {
        j: usize,
        fy: i64,
        ty: f32,
        fx: i64,
        tx: f32,
        wt: f32,
        mx: f32,
        my: f32,
    }
    let places: Vec<Place> = (0..shifts.len())
        .filter(|j| st.weight[*j] > 0.0 && shifts[*j][0].is_finite() && shifts[*j][1].is_finite())
        .map(|j| {
            let oy = -shifts[j][1] * u as f64 + (u as f64 - 1.0) / 2.0;
            let ox = -shifts[j][0] * u as f64 + (u as f64 - 1.0) / 2.0;
            let mo = st.moments.get(j).copied().unwrap_or([0.0, 0.0]);
            Place { j, fy: oy.floor() as i64, ty: (oy - oy.floor()) as f32, fx: ox.floor() as i64, tx: (ox - ox.floor()) as f32, wt: st.weight[j] as f32, mx: mo[0] as f32, my: mo[1] as f32 }
        })
        .collect();
    let ui = u as i64;
    let mut buf = vec![0f32; hu * k * wu];
    buf.par_chunks_mut(k * wu).enumerate().for_each(|(r, row)| {
        let (den, rest) = row.split_at_mut(wu);
        let (num, rest) = rest.split_at_mut(wu);
        let (xs, rest) = rest.split_at_mut(rest.len().min(wu));
        let (ys, rest) = rest.split_at_mut(rest.len().min(wu));
        let (gx, rest) = rest.split_at_mut(rest.len().min(wu));
        let (gy, rest) = rest.split_at_mut(rest.len().min(wu));
        let (gxx, rest) = rest.split_at_mut(rest.len().min(wu));
        let (gxy, gyy) = rest.split_at_mut(rest.len().min(wu));
        for p in &places {
            for (dy, wy) in [(0i64, 1.0 - p.ty), (1, p.ty)] {
                let t = r as i64 - p.fy - dy;
                if wy == 0.0 || t < 0 || t % ui != 0 || t / ui >= h as i64 {
                    continue;
                }
                let y = (t / ui) as usize;
                let src = &st.images[p.j * n + y * w..p.j * n + (y + 1) * w];
                for (dx, wx) in [(0i64, 1.0 - p.tx), (1, p.tx)] {
                    let off = p.fx + dx;
                    // The pixels whose column x u + off is on the grid.
                    let x0 = if off >= 0 { 0 } else { (-off + ui - 1) / ui };
                    let x1 = if wu as i64 - 1 - off < 0 { 0 } else { ((wu as i64 - 1 - off) / ui + 1).min(w as i64) };
                    if wx == 0.0 || x0 >= x1 {
                        continue;
                    }
                    let f = p.wt * wy * wx;
                    let cols = (x0..x1).map(|x| (x as usize, (x * ui + off) as usize));
                    if k == 2 {
                        for (x, c) in cols {
                            den[c] += f;
                            num[c] += f * (1.0 + src[x]);
                        }
                    } else {
                        for (x, c) in cols {
                            let v = f * (1.0 + src[x]);
                            den[c] += f;
                            num[c] += v;
                            xs[c] += v * p.mx;
                            ys[c] += v * p.my;
                            gx[c] += f * p.mx;
                            gy[c] += f * p.my;
                            gxx[c] += f * p.mx * p.mx;
                            gxy[c] += f * p.mx * p.my;
                            gyy[c] += f * p.my * p.my;
                        }
                    }
                }
            }
        }
    });
    let mut out = vec![Vec::with_capacity(hu * wu); k];
    for row in buf.chunks(k * wu) {
        for (i, o) in out.iter_mut().enumerate() {
            o.extend_from_slice(&row[i * wu..(i + 1) * wu]);
        }
    }
    out
}

/// One image moved back by `shift` and added to the sums with weight `wt` (negative to take it
/// away again).
pub(super) fn splat_one(img: &[f32], scan: [usize; 2], shift: [f64; 2], wt: f32, u: usize, num: &mut [f32], den: &mut [f32]) {
    let [h, w] = scan;
    let (hu, wu) = (h * u, w * u);
    // Where pixel (y, x) lands: (y - shift) u + (u - 1) / 2, the same fraction for all.
    let oy = -shift[1] * u as f64 + (u as f64 - 1.0) / 2.0;
    let ox = -shift[0] * u as f64 + (u as f64 - 1.0) / 2.0;
    let (fy, fx) = (oy.floor(), ox.floor());
    let (ty, tx) = ((oy - fy) as f32, (ox - fx) as f32);
    let (fy, fx) = (fy as i64, fx as i64);
    for y in 0..h {
        for (dy, wy) in [(0i64, 1.0 - ty), (1, ty)] {
            let row = (y * u) as i64 + fy + dy;
            if wy == 0.0 || row < 0 || row >= hu as i64 {
                continue;
            }
            let (nr, dr) = (&mut num[row as usize * wu..(row as usize + 1) * wu], &mut den[row as usize * wu..(row as usize + 1) * wu]);
            let src = &img[y * w..(y + 1) * w];
            for (x, v) in src.iter().enumerate() {
                for (dx, wx) in [(0i64, 1.0 - tx), (1, tx)] {
                    let col = (x * u) as i64 + fx + dx;
                    if col >= 0 && col < wu as i64 {
                        let f = wt * wy * wx;
                        nr[col as usize] += f * v;
                        dr[col as usize] += f;
                    }
                }
            }
        }
    }
}

/// A Gaussian blur of `sigma` pixels, rows then columns.
pub(super) fn smooth(v: &[f32], h: usize, w: usize, sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as i64;
    let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32).collect();
    let mut rows = vec![0f32; h * w];
    rows.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for (x, a) in o.iter_mut().enumerate() {
            for (i, kv) in k.iter().enumerate() {
                let xx = x as i64 + i as i64 - r;
                if xx >= 0 && xx < w as i64 {
                    *a += kv * v[y * w + xx as usize];
                }
            }
        }
    });
    let mut out = vec![0f32; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for (i, kv) in k.iter().enumerate() {
            let yy = y as i64 + i as i64 - r;
            if yy >= 0 && yy < h as i64 {
                for (a, b) in o.iter_mut().zip(&rows[yy as usize * w..(yy as usize + 1) * w]) {
                    *a += kv * b;
                }
            }
        }
    });
    out
}
