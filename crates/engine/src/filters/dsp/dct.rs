//! The DCT, and band-pass filtering by it.

use super::*;

impl Dct {
    pub(super) fn get(n: usize) -> Arc<Dct> {
        static KEPT: OnceLock<Mutex<HashMap<usize, Arc<Dct>>>> = OnceLock::new();
        let mut g = KEPT.get_or_init(Default::default).lock().unwrap();
        if let Some(d) = g.get(&n) {
            return d.clone();
        }
        let plans = crate::fft::real_plan(n);
        let (r2c, c2r) = (plans.r2c.clone(), plans.c2r.clone());
        let tw = (0..=n / 2)
            .map(|k| {
                let a = -std::f64::consts::PI * k as f64 / (2.0 * n as f64);
                Complex::new(a.cos() as f32, a.sin() as f32)
            })
            .collect();
        let d = Arc::new(Dct { n, r2c, c2r, tw });
        g.insert(n, d.clone());
        d
    }

    pub(super) fn prepare(&self, b: &mut DctBuf) {
        b.v.resize(self.n, 0.0);
        b.spec.resize(self.n / 2 + 1, Complex::new(0.0, 0.0));
        b.s1.resize(self.r2c.get_scratch_len(), Complex::new(0.0, 0.0));
        b.s2.resize(self.c2r.get_scratch_len(), Complex::new(0.0, 0.0));
    }

    /// DCT-II with scipy's scaling (X[k] = 2 sum x[n] cos(pi k (2n+1) / 2N)), in place.
    pub(super) fn forward(&self, x: &mut [f32], b: &mut DctBuf) {
        let n = self.n;
        if n == 1 {
            x[0] *= 2.0;
            return;
        }
        for i in 0..n.div_ceil(2) {
            b.v[i] = x[2 * i];
        }
        for i in 0..n / 2 {
            b.v[n - 1 - i] = x[2 * i + 1];
        }
        self.r2c.process_with_scratch(&mut b.v, &mut b.spec, &mut b.s1).expect("fft sizes");
        x[0] = 2.0 * b.spec[0].re;
        for k in 1..=n / 2 {
            let z = self.tw[k] * b.spec[k];
            x[k] = 2.0 * z.re;
            if k != n - k {
                x[n - k] = -2.0 * z.im;
            }
        }
    }

    /// The exact inverse of [`Dct::forward`], in place.
    pub(super) fn inverse(&self, x: &mut [f32], b: &mut DctBuf) {
        let n = self.n;
        if n == 1 {
            x[0] *= 0.5;
            return;
        }
        b.spec[0] = Complex::new(x[0] * 0.5, 0.0);
        for k in 1..=n / 2 {
            let other = if k == n - k { x[k] } else { x[n - k] };
            let z = Complex::new(x[k] * 0.5, -other * 0.5);
            b.spec[k] = self.tw[k].conj() * z;
        }
        if n % 2 == 0 {
            b.spec[n / 2].im = 0.0;
        }
        self.c2r.process_with_scratch(&mut b.spec, &mut b.v, &mut b.s2).expect("fft sizes");
        let g = 1.0 / n as f32;
        for i in 0..n.div_ceil(2) {
            x[2 * i] = b.v[i] * g;
        }
        for i in 0..n / 2 {
            x[2 * i + 1] = b.v[n - 1 - i] * g;
        }
    }
}

pub(super) fn each_row(a: &mut [f32], n: usize, inverse: bool, stop: &Stop) -> Res<()> {
    let d = Dct::get(n);
    a.par_chunks_mut(n).try_for_each_init(
        || {
            let mut b = DctBuf::default();
            d.prepare(&mut b);
            b
        },
        |b, row| {
            stop.check()?;
            if inverse { d.inverse(row, b) } else { d.forward(row, b) }
            Ok::<(), Cancelled>(())
        },
    )
}

/// 2-D DCT-II (same values as `scipy.fft.dctn(img, type=2)`). The result is stored with rows
/// along y: element `kx * h + ky`. A DCT treats the edges as mirrored, so there are no streaks
/// from opposite edges of the image not matching.
pub fn dct2(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    let mut a = src.to_vec();
    each_row(&mut a, w, false, stop)?;
    let mut b = transpose(&a, w, h);
    drop(a);
    each_row(&mut b, h, false, stop)?;
    Ok(b)
}

/// Inverse of [`dct2`].
pub fn idct2(mut c: Vec<f32>, w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    each_row(&mut c, h, true, stop)?;
    let mut a = transpose(&c, h, w);
    drop(c);
    each_row(&mut a, w, true, stop)?;
    Ok(a)
}

/// Gain of the band-pass at a spatial frequency, in cycles per pixel, for cut-off periods in
/// pixels. Used for the plot; `bandpass` computes the same thing faster for a whole image.
pub fn band_gain(f: f64, fine: Option<f64>, coarse: Option<f64>, shape: BandShape) -> f64 {
    let f2 = f * f;
    match shape {
        BandShape::Butterworth(n) => {
            let low = fine.map_or(1.0, |d| 1.0 / (1.0 + (f2 * d * d).powi(n as i32)).sqrt());
            let high = coarse.map_or(1.0, |d| if f2 > 0.0 { 1.0 / (1.0 + (1.0 / (f2 * d * d)).powi(n as i32)).sqrt() } else { 0.0 });
            low * high
        }
        BandShape::Gaussian => {
            let l2 = std::f64::consts::LN_2;
            (fine.map_or(1.0, |d| (-l2 * f2 * d * d).exp()) - coarse.map_or(0.0, |d| (-l2 * f2 * d * d).exp())).max(0.0)
        }
    }
}

/// Squared frequency (cycles per pixel) of each DCT index along an axis of length `n`.
pub(super) fn freq2(n: usize) -> Vec<f64> {
    (0..n).map(|k| (k as f64 / (2.0 * n as f64)).powi(2)).collect()
}

/// Filter by spatial frequency. `fine`: detail finer than this period (pixels) is removed;
/// `coarse`: features coarser than this are removed. Either may be absent (low-pass or
/// high-pass). The response is 1/sqrt(2) (Butterworth) or 1/2 (Gaussian) at a cut-off, and the
/// image mean is always kept. The gain is never negative: if a Gaussian band's cut-offs are
/// crossed, only the mean is left.
pub fn bandpass(src: &[f32], w: usize, h: usize, fine: Option<f64>, coarse: Option<f64>, shape: BandShape, stop: &Stop) -> Res<Vec<f32>> {
    bandpass_from(&dct2(src, w, h, stop)?, w, h, fine, coarse, shape, stop)
}

/// [`bandpass`] from the image's cosine transform (`dct2`), which is left as it is.
pub fn bandpass_from(coef: &[f32], w: usize, h: usize, fine: Option<f64>, coarse: Option<f64>, shape: BandShape, stop: &Stop) -> Res<Vec<f32>> {
    let mut c = vec![0f32; coef.len()];
    let (fx, fy) = (freq2(w), freq2(h));
    let lp = fine.map_or(0.0, |d| d * d);
    let hp = coarse.map_or(0.0, |d| d * d);
    let fyr = &fy;
    c.par_chunks_mut(h).zip(coef.par_chunks(h)).zip(fx.par_iter()).try_for_each(|((row, from), f)| {
        stop.check()?;
        row.copy_from_slice(from);
        match shape {
            BandShape::Butterworth(n) => butter_row(row, fyr, *f, lp, hp, n as i32),
            BandShape::Gaussian => {
                let l2 = std::f64::consts::LN_2;
                for (v, q) in row.iter_mut().zip(fyr) {
                    let f2 = *f + *q;
                    let keep = if lp > 0.0 { (-l2 * f2 * lp).exp() } else { 1.0 };
                    let drop = if hp > 0.0 { (-l2 * f2 * hp).exp() } else { 0.0 };
                    *v = (*v as f64 * (keep - drop).max(0.0)) as f32;
                }
            }
        }
        Ok::<(), Cancelled>(())
    })?;
    c[0] = coef[0];
    idct2(c, w, h, stop)
}
