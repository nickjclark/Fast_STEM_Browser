//! The shift of each group's image: the standard cross-correlation fit and the sharpest-image search.

use super::*;

/// The groups' images and fitted shifts. `centre` and `radius` are the bright disc's, in the held
/// pattern's pixels (pixel centres at +0.5); `mask` (on the held patterns) leaves pixels out.
/// `seed`, a shift matrix found already (on these patterns' pixels: the binned copy's divided by
/// the binning), starts the search from it: the standard method aligns at its finest level only,
/// the sharpest skips the trying of every turn and defocus.
pub fn align(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, method: Method, seed: Option<[[f64; 2]; 2]>, stop: &Stop) -> Result<Aligned, String> {
    align_with(held, centre, radius, mask, method, &Standard::default(), seed, stop)
}

/// [`align`] with the standard method's settings given.
#[allow(clippy::too_many_arguments)]
pub fn align_with(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, method: Method, settings: &Standard, seed: Option<[[f64; 2]; 2]>, stop: &Stop) -> Result<Aligned, String> {
    let [h, w] = held.scan;
    if h < 4 || w < 4 {
        return Err("the scan is too small".into());
    }
    let gr = groups(held, centre, radius, mask, stop)?;
    let (m, rounds) = match method {
        Method::Standard => standard(&gr, held.scan, radius, settings, seed, stop)?,
        Method::Sharpest => sharpest(&gr, held.scan, radius, seed, stop)?,
    };
    let group = gr.group;
    Ok(Aligned { scan: held.scan, stack: gr, radius, group, m, method, rounds })
}

/// The smallest length at least `n` with no prime factors but 2, 3 and 5, for quick transforms.
pub(super) fn quick_length(n: usize) -> usize {
    (n.max(1)..).find(|&k| {
        let mut k = k;
        for p in [2, 3, 5] {
            while k % p == 0 {
                k /= p;
            }
        }
        k == 1
    }).unwrap()
}

/// A complex `h` x `w` grid's 2-D transform in place, rows then columns.
pub(super) fn fft2(d: &mut [C], h: usize, w: usize, row: &dyn rustfft::Fft<f32>, col: &dyn rustfft::Fft<f32>) {
    row.process(d);
    let mut t = vec![Complex::new(0.0, 0.0); h * w];
    for r in 0..h {
        for c in 0..w {
            t[c * h + r] = d[r * w + c];
        }
    }
    col.process(&mut t);
    for c in 0..w {
        for r in 0..h {
            d[r * w + c] = t[c * h + r];
        }
    }
}

/// Frequency index `i` of a transform of `n`, signed, as cycles per pixel.
pub(super) fn freq(i: usize, n: usize) -> f64 {
    if i <= n / 2 { i as f64 / n as f64 } else { (i as f64 - n as f64) / n as f64 }
}

/// The factors exp(2 pi i f s) along one axis of `n`, for a shift `s`.
pub(super) fn ramp(n: usize, s: f64) -> Vec<C> {
    (0..n).map(|i| {
        let a = std::f64::consts::TAU * freq(i, n) * s;
        Complex::new(a.cos() as f32, a.sin() as f32)
    }).collect()
}

/// `to` += `f` `spec` moved by `s` (scan columns, rows): the image at r + s, as py4DSTEM's shift.
pub(super) fn add_moved(to: &mut [C], spec: &[C], s: [f64; 2], f: f32, ph: usize, pw: usize) {
    let (ey, ex) = (ramp(ph, s[1]), ramp(pw, s[0]));
    for (r, (o, v)) in to.chunks_mut(pw).zip(spec.chunks(pw)).enumerate() {
        let e = ey[r] * f;
        for ((a, b), x) in o.iter_mut().zip(v).zip(&ex) {
            *a += b * x * e;
        }
    }
}

/// The shift (scan columns, rows) that moves the image of spectrum `b` onto that of `reference`,
/// to 1 / `up` of a pixel: the peak of their cross-correlation, first to half a pixel by a
/// parabola through the highest point and its neighbours, then on a grid `up` times finer around
/// it by a Fourier transform worked out there only (py4DSTEM's `align_images_fourier`).
/// `smooth` (pixels): the peak is first found on the cross-correlation smoothed by a Gaussian that
/// wide, which keeps it off the lattice's own spacings and off noise, and then on the plain one
/// within that width of it: smoothing an uneven peak moves it (a defocus of 5 nm read as 6.2 on
/// simulations with the peak taken from the smoothed one).
pub(super) fn best_shift(reference: &[C], b: &[C], ph: usize, pw: usize, up: usize, smooth: f64, back: (&dyn rustfft::Fft<f32>, &dyn rustfft::Fft<f32>)) -> [f64; 2] {
    let spectrum: Vec<C> = reference.iter().zip(b).map(|(a, b)| a * b.conj()).collect();
    let mut cc = spectrum.clone();
    fft2(&mut cc, ph, pw, back.0, back.1);
    let top_of = |cc: &[C]| cc.iter().enumerate().fold((f32::NEG_INFINITY, 0usize), |t, (i, v)| if v.re > t.0 { (v.re, i) } else { t }).1;
    let (y0, x0) = if smooth > 0.0 {
        let g = |i: usize, n: usize| (-2.0 * (std::f64::consts::PI * smooth * freq(i, n)).powi(2)).exp() as f32;
        let (gy, gx): (Vec<f32>, Vec<f32>) = ((0..ph).map(|i| g(i, ph)).collect(), (0..pw).map(|i| g(i, pw)).collect());
        let mut s: Vec<C> = spectrum.iter().enumerate().map(|(i, v)| v * (gy[i / pw] * gx[i % pw])).collect();
        fft2(&mut s, ph, pw, back.0, back.1);
        let at = top_of(&s);
        // The plain cross-correlation's highest point within the smoothing's width.
        let reach = smooth.ceil().max(1.0) as i64;
        let (ys, xs) = ((at / pw) as i64, (at % pw) as i64);
        let mut best = (f32::NEG_INFINITY, ys, xs);
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                if ((dy * dy + dx * dx) as f64) > smooth.max(1.0).powi(2) + 0.5 {
                    continue;
                }
                let (y, x) = ((ys + dy).rem_euclid(ph as i64), (xs + dx).rem_euclid(pw as i64));
                let v = cc[y as usize * pw + x as usize].re;
                if v > best.0 {
                    best = (v, y, x);
                }
            }
        }
        (best.1 as usize, best.2 as usize)
    } else {
        let at = top_of(&cc);
        (at / pw, at % pw)
    };
    let v = |y: usize, x: usize| cc[(y % ph) * pw + x % pw].re as f64;
    let parabola = |a: f64, b: f64, c: f64| {
        let d = 4.0 * b - 2.0 * a - 2.0 * c;
        if d.abs() > 1e-30 { (c - a) / d } else { 0.0 }
    };
    let dy = parabola(v(y0 + ph - 1, x0), v(y0, x0), v(y0 + 1, x0));
    let dx = parabola(v(y0, x0 + pw - 1), v(y0, x0), v(y0, x0 + 1));
    let wrap = |p: f64, n: usize| if p > n as f64 / 2.0 { p - n as f64 } else { p };
    let (cy, cx) = (wrap(((y0 as f64 + dy) * 2.0).round() / 2.0, ph), wrap(((x0 as f64 + dx) * 2.0).round() / 2.0, pw));
    // The cross-correlation at cy + (i - half) / up, cx + (j - half) / up.
    let side = (1.5 * up as f64).ceil() as usize;
    let half = (side / 2) as f64;
    let ys: Vec<f64> = (0..side).map(|i| cy + (i as f64 - half) / up as f64).collect();
    let xs: Vec<f64> = (0..side).map(|j| cx + (j as f64 - half) / up as f64).collect();
    let rows: Vec<Vec<Complex<f64>>> = ys.par_iter().map(|y| {
        let mut a = vec![Complex::new(0.0f64, 0.0); pw];
        for qy in 0..ph {
            let e = Complex::from_polar(1.0, std::f64::consts::TAU * freq(qy, ph) * y);
            for (o, s) in a.iter_mut().zip(&spectrum[qy * pw..(qy + 1) * pw]) {
                *o += e * Complex::new(s.re as f64, s.im as f64);
            }
        }
        a
    }).collect();
    let ex: Vec<Vec<Complex<f64>>> = xs.iter().map(|x| (0..pw).map(|q| Complex::from_polar(1.0, std::f64::consts::TAU * freq(q, pw) * x)).collect()).collect();
    let mut best = (f64::NEG_INFINITY, cy, cx);
    for (i, a) in rows.iter().enumerate() {
        for (j, e) in ex.iter().enumerate() {
            let s: f64 = a.iter().zip(e).map(|(a, e)| (a * e).re).sum();
            if s > best.0 {
                best = (s, ys[i], xs[j]);
            }
        }
    }
    // The correlation peaks at minus the shift that moves `b` onto the reference.
    [-best.2, -best.1]
}

/// The standard method (see the module's notes): the shift matrix and each level's fit.
pub(super) fn standard(gr: &Stack, scan: [usize; 2], radius: f64, set: &Standard, seed: Option<[[f64; 2]; 2]>, stop: &Stop) -> Result<([[f64; 2]; 2], Vec<Round>), String> {
    let [h, w] = scan;
    let n = h * w;
    // The window at the edges: sin^2 over `edge` pixels, as py4DSTEM's, but at most an eighth of
    // the scan (wider pulls the shifts found towards none: a 48-pixel scan read 7% low with 12);
    // the images padded with zeros (the mean), at least 32 pixels, as py4DSTEM's.
    let edge = set.edge.min(h.min(w) as f64 / 8.0).max(1.0);
    let window = |i: usize, len: usize| {
        let d = (i as f64 + 0.5).min(len as f64 - i as f64 - 0.5);
        ((d / edge).clamp(0.0, 1.0) * std::f64::consts::FRAC_PI_2).sin().powi(2) as f32
    };
    let (wy, wx): (Vec<f32>, Vec<f32>) = ((0..h).map(|y| window(y, h)).collect(), (0..w).map(|x| window(x, w)).collect());
    let (ph, pw) = (quick_length(h + 32.max(h / 4)), quick_length(w + 32.max(w / 4)));
    let (oy, ox) = ((ph - h) / 2, (pw - w) / 2);
    let (row_f, col_f, row_b, col_b) = (fft::complex_plan(pw, false), fft::complex_plan(ph, false), fft::complex_plan(pw, true), fft::complex_plan(ph, true));
    let spectrum = |img: &[f32]| -> Vec<C> {
        let mut d = vec![Complex::new(0.0, 0.0); ph * pw];
        for y in 0..h {
            for x in 0..w {
                d[(y + oy) * pw + x + ox] = Complex::new(img[y * w + x] * wy[y] * wx[x], 0.0);
            }
        }
        fft2(&mut d, ph, pw, &*row_f, &*col_f);
        d
    };
    let used: Vec<usize> = (0..gr.at.len()).filter(|j| gr.weight[*j] > 0.0).collect();
    // The subsets at bin `b` (held pixels): groups whose places, over b and rounded, match;
    // from the disc's centre outwards.
    let subsets = |b: f64| -> Vec<Vec<usize>> {
        let mut by: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        for &j in &used {
            by.entry(((gr.at[j][0] / b).round() as i64, (gr.at[j][1] / b).round() as i64)).or_default().push(j);
        }
        let mut v: Vec<((i64, i64), Vec<usize>)> = by.into_iter().collect();
        v.sort_by_key(|(k, _)| k.0 * k.0 + k.1 * k.1);
        v.into_iter().map(|(_, js)| js).collect()
    };
    // The levels: powers of two from below the disc's diameter down to the finest with at most
    // `most_subsets` subsets, the finest twice (py4DSTEM's `num_iter_at_min_bin`).
    let mut finest = 1.0f64;
    while subsets(finest).len() > set.most_subsets.max(4) {
        finest *= 2.0;
    }
    let mut levels: Vec<f64> = Vec::new();
    if seed.is_none() {
        let mut b = 2f64.powi((2.0 * radius).log2().ceil() as i32 - 1);
        while b > finest {
            levels.push(b);
            b /= 2.0;
        }
    }
    levels.extend([finest, finest]);
    let mut m = seed.unwrap_or([[0.0; 2]; 2]);
    let mut rounds = Vec::new();
    for (li, &b) in levels.iter().enumerate() {
        stop.check().map_err(|_| "stopped".to_string())?;
        let sets = subsets(b);
        // Each subset's mean image, moved back by the shifts so far, as a spectrum.
        let specs: Vec<(Vec<C>, f64)> = sets.par_iter().map(|js| {
            let total: f64 = js.iter().map(|j| gr.weight[*j]).sum();
            let mut acc = vec![Complex::new(0.0, 0.0); ph * pw];
            for &j in js {
                let s = spectrum(&gr.images[j * n..(j + 1) * n]);
                add_moved(&mut acc, &s, apply(m, gr.at[j]), (gr.weight[j] / total) as f32, ph, pw);
            }
            (acc, total)
        }).collect();
        stop.check().map_err(|_| "stopped".to_string())?;
        // The reference: the mean of them all, then a running average of those aligned so far.
        let all: f64 = specs.iter().map(|s| s.1).sum();
        let mut reference = vec![Complex::new(0.0f32, 0.0); ph * pw];
        for (s, t) in &specs {
            let f = (t / all) as f32;
            reference.iter_mut().zip(s).for_each(|(a, b)| *a += b * f);
        }
        let mut found = vec![[0.0f64; 2]; sets.len()];
        for (a, (s, _)) in specs.iter().enumerate() {
            let d = best_shift(&reference, s, ph, pw, set.upsample.max(1), if li + 2 < levels.len() { set.smooth } else { set.smooth_finest }, (&*row_b, &*col_b));
            found[a] = d;
            let k = a as f32;
            reference.iter_mut().for_each(|v| *v *= k / (k + 1.0));
            add_moved(&mut reference, s, d, 1.0 / (k + 1.0), ph, pw);
        }
        let prior = m;
        // The shifts fitted to M k, every group counted once.
        let shifts: Vec<([f64; 2], [f64; 2])> = sets.iter().zip(&found).flat_map(|(js, d)| js.iter().map(move |&j| (gr.at[j], *d))).map(|(k, d)| {
            let now = apply(m, k);
            (k, [now[0] + d[0], now[1] + d[1]])
        }).collect();
        let (fitted, spread) = fit(&shifts, set.robust).ok_or("too few pixels in the bright disc")?;
        m = fitted;
        let found = sets.iter().zip(&found).map(|(js, d)| {
            let k = js.iter().fold([0.0, 0.0], |a, j| [a[0] + gr.at[*j][0], a[1] + gr.at[*j][1]]).map(|v| v / js.len() as f64);
            let before = apply(prior, k);
            (k, [before[0] + d[0], before[1] + d[1]])
        }).collect();
        rounds.push(Round { groups: sets.len(), m, score: spread, found });
        super::super::report((li + 1) as f32 / levels.len() as f32, "Parallax");
    }
    Ok((m, rounds))
}

/// The matrix M for which M k is nearest the shifts t, for the pairs (k, t), by least squares; and
/// how far the shifts are from it (root mean square, pixels). `robust`: then again with each pair
/// weighted down the further it is from the last fit (Tukey's biweight, at 4.685 times the
/// spread, the median distance over 0.6745), five times, so that a few shifts gone astray (to the
/// next lattice spacing, say) don't pull it; the spread is then that median's.
pub(super) fn fit(pairs: &[([f64; 2], [f64; 2])], robust: bool) -> Option<([[f64; 2]; 2], f64)> {
    let solve = |w: &dyn Fn(usize) -> f64| -> Option<[[f64; 2]; 2]> {
        let (mut kk, mut tk) = ([[0.0f64; 2]; 2], [[0.0f64; 2]; 2]);
        for (i, (k, t)) in pairs.iter().enumerate() {
            let w = w(i);
            for r in 0..2 {
                for c in 0..2 {
                    kk[r][c] += w * k[r] * k[c];
                    tk[r][c] += w * t[r] * k[c];
                }
            }
        }
        let det = kk[0][0] * kk[1][1] - kk[0][1] * kk[1][0];
        if !(det.abs() > 1e-12 * (kk[0][0] * kk[1][1]).abs().max(f64::MIN_POSITIVE)) {
            return None;
        }
        let inv = [[kk[1][1] / det, -kk[0][1] / det], [-kk[1][0] / det, kk[0][0] / det]];
        Some([
            [tk[0][0] * inv[0][0] + tk[0][1] * inv[1][0], tk[0][0] * inv[0][1] + tk[0][1] * inv[1][1]],
            [tk[1][0] * inv[0][0] + tk[1][1] * inv[1][0], tk[1][0] * inv[0][1] + tk[1][1] * inv[1][1]],
        ])
    };
    let far = |m: [[f64; 2]; 2]| -> Vec<f64> {
        pairs.iter().map(|(k, t)| {
            let f = apply(m, *k);
            (t[0] - f[0]).hypot(t[1] - f[1])
        }).collect()
    };
    let mut m = solve(&|_| 1.0)?;
    if !robust {
        let d = far(m);
        return Some((m, (d.iter().map(|v| v * v).sum::<f64>() / d.len().max(1) as f64).sqrt()));
    }
    let median = |d: &[f64]| {
        let mut s = d.to_vec();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    };
    for _ in 0..5 {
        let d = far(m);
        let c = 4.685 * (median(&d) / 0.6745).max(1e-3);
        let w: Vec<f64> = d.iter().map(|v| if *v < c { (1.0 - (v / c).powi(2)).powi(2) } else { 0.0 }).collect();
        match solve(&|i| w[i]) {
            Some(next) => m = next,
            None => break,
        }
    }
    let d = far(m);
    Some((m, median(&d)))
}

/// The sharpest-image method (see the module's notes): the shift matrix and each stage's.
pub(super) fn sharpest(gr: &Stack, scan: [usize; 2], radius: f64, seed: Option<[[f64; 2]; 2]>, stop: &Stop) -> Result<([[f64; 2]; 2], Vec<Round>), String> {
    let [h, w] = scan;
    let n = h * w;
    let Stack { images, keys, at, weight, group, .. } = gr;
    let g = *group;
    // The search, on groups put together into about 6 across the disc: each turn, mirrored and
    // not, and each shift at the disc's edge up to a sixth of the scan, without astigmatism.
    let across = 2.0 * radius / g as f64;
    let coarse = Level::of(images, n, &keys, &at, &weight, (across / 6.0).round().max(1.0) as i64);
    let most = (h.min(w) as f64 / 6.0).max(2.0);
    let step = (most / 40.0).max(0.5);
    let edges: Vec<f64> = (-(most / step).floor() as i64..=(most / step).floor() as i64).map(|i| i as f64 * step).collect();
    let mut tries: Vec<[[f64; 2]; 2]> = seed.into_iter().collect();
    for mirror in [false, true].into_iter().filter(|_| seed.is_none()) {
        for t in (0..30).map(|i| (i as f64 * 6.0).to_radians()) {
            for e in &edges {
                let k = e / radius;
                let r = [[k * t.cos(), -k * t.sin()], [k * t.sin(), k * t.cos()]];
                tries.push(if mirror { [[r[0][1], r[0][0]], [r[1][1], r[1][0]]] } else { r });
            }
        }
    }
    let scores = coarse.scores(images, n, scan, &tries, stop)?;
    let best = scores.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, s)| if *s > b.1 { (i, *s) } else { b });
    let mut m = tries[best.0];
    let mut rounds = vec![Round { groups: coarse.at.len(), m, score: best.1, found: Vec::new() }];
    super::super::report(0.5, "Parallax");
    // Then each of M's four numbers in turn, on groups about 16 across the disc (all of them if
    // fewer), a step either way, the step halved when neither is better, down to a fiftieth of a
    // pixel at the disc's edge. Astigmatism and mirroring come in here.
    let fine = Level::of(images, n, &keys, &at, &weight, (across / 16.0).round().max(1.0) as i64);
    let mut now = fine.scores(images, n, scan, &[m], stop)?[0];
    let (first, last) = (if seed.is_some() { 0.5 } else { 0.5 * step } / radius, 0.02 / radius);
    let mut d = first;
    while d > last {
        let near: Vec<[[f64; 2]; 2]> = (0..8).map(|i| {
            let mut c = m;
            c[i / 4][(i / 2) % 2] += if i % 2 == 0 { d } else { -d };
            c
        }).collect();
        let s = fine.scores(images, n, scan, &near, stop)?;
        let (i, top) = s.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, s)| if *s > b.1 { (i, *s) } else { b });
        if top > now {
            (m, now) = (near[i], top);
        } else {
            d *= 0.5;
        }
        super::super::report(0.5 + 0.5 * ((first / d).log2() / (first / last).log2()).min(1.0) as f32, "Parallax");
    }
    rounds.push(Round { groups: fine.at.len(), m, score: now, found: Vec::new() });
    Ok((m, rounds))
}

impl Level {
    pub(super) fn of(images: &[f32], n: usize, keys: &[(i64, i64)], at: &[[f64; 2]], weight: &[f64], l: i64) -> Level {
        if l <= 1 {
            return Level { images: None, at: at.to_vec(), weight: weight.to_vec() };
        }
        let mut joined: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        for (j, k) in keys.iter().enumerate() {
            joined.entry((k.0.div_euclid(l), k.1.div_euclid(l))).or_default().push(j);
        }
        let parts: Vec<Vec<usize>> = joined.into_values().filter(|v| v.iter().any(|j| weight[*j] > 0.0)).collect();
        let mut out = vec![0f32; parts.len() * n];
        out.par_chunks_mut(n).zip(&parts).for_each(|(o, js)| {
            let total: f64 = js.iter().map(|j| weight[*j]).sum();
            for j in js {
                let f = (weight[*j] / total) as f32;
                for (a, v) in o.iter_mut().zip(&images[j * n..(j + 1) * n]) {
                    *a += f * v;
                }
            }
        });
        let at = parts.iter().map(|js| {
            let total: f64 = js.iter().map(|j| weight[*j]).sum();
            [js.iter().map(|j| weight[*j] * at[*j][0]).sum::<f64>() / total, js.iter().map(|j| weight[*j] * at[*j][1]).sum::<f64>() / total]
        }).collect();
        let weight = parts.iter().map(|js| js.iter().map(|j| weight[*j]).sum()).collect();
        Level { images: Some(out), at, weight }
    }

    pub(super) fn images<'a>(&'a self, own: &'a [f32]) -> &'a [f32] {
        self.images.as_deref().unwrap_or(own)
    }

    /// The contrast of the image each shift matrix in `tries` makes (see [`contrast`]), the tries
    /// shared out between the cores.
    pub(super) fn scores(&self, own: &[f32], n: usize, scan: [usize; 2], tries: &[[[f64; 2]; 2]], stop: &Stop) -> Result<Vec<f64>, String> {
        let images = self.images(own);
        tries
            .par_iter()
            .map_init(
                || (vec![0f32; n], vec![0f32; n]),
                |(num, den), m| {
                    stop.check().map_err(|_| "stopped".to_string())?;
                    num.fill(0.0);
                    den.fill(0.0);
                    for (j, k) in self.at.iter().enumerate() {
                        if self.weight[j] > 0.0 {
                            splat_one(&images[j * n..(j + 1) * n], scan, apply(*m, *k), self.weight[j] as f32, 1, num, den);
                        }
                    }
                    Ok(contrast(num, den, scan))
                },
            )
            .collect()
    }
}

/// How much the image varies: the standard deviation of the weighted mean (`num` over `den`),
/// smoothed by a pixel so that a shift of a fraction of a pixel, which shares values between
/// neighbours, isn't marked down for it, inside an eighth of the scan from its edges.
pub(super) fn contrast(num: &[f32], den: &[f32], scan: [usize; 2]) -> f64 {
    let [h, w] = scan;
    let most = den.iter().fold(0f32, |m, v| m.max(*v));
    let v: Vec<f32> = num.iter().zip(den).map(|(a, d)| if *d > most * 1e-6 { a / d } else { 0.0 }).collect();
    // A Gaussian of one pixel, rows then columns, inside the margin and its reach only.
    let k = [0.054f32, 0.242, 0.399, 0.242, 0.054];
    let (my, mx) = ((h / 8).max(2), (w / 8).max(2));
    let mut rows = vec![0f32; h * w];
    for y in my - 2..h - my + 2 {
        for x in mx..w - mx {
            rows[y * w + x] = (0..5).map(|i| k[i] * v[y * w + x + i - 2]).sum();
        }
    }
    let (mut s, mut s2, mut c) = (0f64, 0f64, 0f64);
    for y in my..h - my {
        for x in mx..w - mx {
            let a = (0..5).map(|i| k[i] * rows[(y + i - 2) * w + x]).sum::<f32>() as f64;
            s += a;
            s2 += a * a;
            c += 1.0;
        }
    }
    if c < 1.0 {
        return 0.0;
    }
    let mean = s / c;
    (s2 / c - mean * mean).max(0.0).sqrt()
}
