//! The polar view of the FFT.

use super::*;

impl Polar {
    /// log(r_max / r_min).
    pub fn span(&self) -> f64 {
        (self.r_max / self.r_min).ln()
    }

    /// The row holding this frequency (cycles per pixel).
    pub(super) fn row_of(&self, r: f64) -> f64 {
        (self.r_max / r).ln() / self.span() * POLAR_RADII as f64
    }

    /// The mean magnitude at each angle, over the FFT pixels with |g| in this band (cycles per
    /// pixel; `None` is the whole range). An angle with no pixels in the band gives `None`.
    pub fn angle_profile(&self, band: Option<(f64, f64)>) -> Vec<Option<f64>> {
        let (r0, r1) = band.unwrap_or((self.r_min, self.r_max));
        let rows = self.row_of(r1.min(self.r_max)).floor().max(0.0) as usize..(self.row_of(r0.max(self.r_min)).ceil() as usize).clamp(1, POLAR_RADII);
        // Row by row, as the sums are stored (column by column took 3 times as long): the same
        // sums, in the same order for each angle.
        let (mut s, mut n) = (vec![0f64; POLAR_ANGLES], vec![0u64; POLAR_ANGLES]);
        for j in rows {
            let row = j * POLAR_ANGLES..(j + 1) * POLAR_ANGLES;
            for ((s, n), (v, c)) in s.iter_mut().zip(n.iter_mut()).zip(self.sum[row.clone()].iter().zip(&self.count[row])) {
                *s += v;
                *n += *c as u64;
            }
        }
        s.into_iter().zip(n).map(|(s, n)| (n > 0).then(|| s / n as f64)).collect()
    }

    /// The mean magnitude in each row, over the FFT pixels with an angle in this band (degrees;
    /// `None` is the whole range). A row with no pixels gives `None`. Row 0 is the highest |g|.
    pub fn radial_profile(&self, band: Option<(f64, f64)>) -> Vec<Option<f64>> {
        let (a0, a1) = band.unwrap_or((0.0, 180.0));
        let k = POLAR_ANGLES as f64 / 180.0;
        let cols = (a0 * k).floor().max(0.0) as usize..((a1 * k).ceil() as usize).clamp(1, POLAR_ANGLES);
        (0..POLAR_RADII)
            .map(|j| {
                let (mut s, mut n) = (0f64, 0u64);
                for a in cols.clone() {
                    s += self.sum[j * POLAR_ANGLES + a];
                    n += self.count[j * POLAR_ANGLES + a] as u64;
                }
                (n > 0).then(|| s / n as f64)
            })
            .collect()
    }

    /// The frequency at the middle of a row, in cycles per pixel.
    pub fn r_of_row(&self, j: f64) -> f64 {
        self.r_max * (-(j + 0.5) / POLAR_RADII as f64 * self.span()).exp()
    }

    /// The angle at the middle of a column, in degrees.
    pub fn angle_of_column(a: usize) -> f64 {
        (a as f64 + 0.5) * 180.0 / POLAR_ANGLES as f64
    }
}

/// Make the log-polar form of an FFT, from its picture.
pub(super) fn make_polar(im: &FftImage) -> Option<Polar> {
    let t = Instant::now();
    let m = im.picture.meta.w;
    let d: &[f32] = &im.picture.data;
    let df = im.df;
    let at = |j: usize| ((j as f64 + 0.5) * im.reduce as f64 - 0.5 - (im.n / 2) as f64) * df;
    let freq: Vec<f64> = (0..m).map(at).collect();
    let r_min = (im.dc_radius * df).max(df);
    let r_max = im.nyquist() * std::f64::consts::SQRT_2;
    if r_max <= r_min * 1.01 {
        return None;
    }
    let log_min = r_min.ln();
    let scale = POLAR_RADII as f64 / (r_max.ln() - log_min);
    let to_a = POLAR_ANGLES as f64 / std::f64::consts::PI;
    let cells = POLAR_ANGLES * POLAR_RADII;
    let signed = im.signed;
    // Which cell each pixel falls in, worked out in parallel, then added up in one pass.
    const NOWHERE: u32 = u32::MAX;
    let mut cell = vec![NOWHERE; m * m];
    cell.par_chunks_mut(m).enumerate().for_each(|(y, row)| {
        let fy = freq[y];
        // The half-plane from 0 up to 180 degrees: each spot once, never its mirror too.
        if fy > 0.0 {
            return;
        }
        for (x, o) in row.iter_mut().enumerate() {
            let fx = freq[x];
            if fy == 0.0 && fx <= 0.0 {
                continue;
            }
            let r2 = fx * fx + fy * fy;
            if r2 < r_min * r_min {
                continue;
            }
            let rb = ((0.5 * r2.ln() - log_min) * scale) as usize;
            if rb >= POLAR_RADII {
                continue;
            }
            let a = (((-fy).atan2(fx) * to_a) as usize).min(POLAR_ANGLES - 1);
            *o = ((POLAR_RADII - 1 - rb) * POLAR_ANGLES + a) as u32;
        }
    });
    let (mut sum, mut sq, mut count) = (vec![0f64; cells], vec![0f64; cells], vec![0u32; cells]);
    for (c, v) in cell.iter().zip(d) {
        if *c != NOWHERE {
            let (i, v) = (*c as usize, *v as f64);
            sum[i] += v;
            sq[i] += v * v;
            count[i] += 1;
        }
    }
    drop(cell);
    // The picture: RMS in a cell keeps a small spot visible, and a signed picture takes the mean.
    // Near the centre a cell can be smaller than an FFT pixel, so it reads the FFT directly.
    let sample = |fx: f64, fy: f64| -> Option<f32> {
        let u = ((fx / df + 0.5 + (im.n / 2) as f64) / im.reduce as f64 - 0.5, (fy / df + 0.5 + (im.n / 2) as f64) / im.reduce as f64 - 0.5);
        if u.0 < 0.0 || u.1 < 0.0 || u.0 >= (m - 1) as f64 || u.1 >= (m - 1) as f64 {
            return None;
        }
        let (x, y) = (u.0 as usize, u.1 as usize);
        let (tx, ty) = ((u.0 - x as f64) as f32, (u.1 - y as f64) as f32);
        let row = |j: usize| d[j * m + x] * (1.0 - tx) + d[j * m + x + 1] * tx;
        Some(row(y) * (1.0 - ty) + row(y + 1) * ty)
    };
    let span = r_max.ln() - log_min;
    let mut pic = vec![f32::NAN; cells];
    pic.par_chunks_mut(POLAR_ANGLES).enumerate().for_each(|(j, row)| {
        let r = r_max * (-(j as f64 + 0.5) / POLAR_RADII as f64 * span).exp();
        for (a, o) in row.iter_mut().enumerate() {
            let i = j * POLAR_ANGLES + a;
            *o = if count[i] > 0 {
                let n = count[i] as f64;
                (if signed { sum[i] / n } else { (sq[i] / n).sqrt() }) as f32
            } else {
                let th = Polar::angle_of_column(a).to_radians();
                sample(r * th.cos(), -r * th.sin()).unwrap_or(f32::NAN)
            };
        }
    });
    let floor = pic.iter().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min);
    let floor = if floor.is_finite() { floor } else { 0.0 };
    let fill = if signed { 0.0 } else { floor };
    pic.iter_mut().filter(|v| !v.is_finite()).for_each(|v| *v = fill);
    let levels = polar_levels(&pic, signed);
    let picture = polar_loaded(pic);
    Some(Polar { r_min, r_max, sum, count, picture, levels, signed, ms: t.elapsed().as_secs_f64() * 1e3 })
}

pub(super) fn polar_levels(d: &[f32], signed: bool) -> Levels {
    if signed {
        let limit = d.par_iter().fold(|| 0f32, |a, v| a.max(v.abs())).reduce(|| 0.0, f32::max);
        let limit = if limit > 0.0 { limit } else { 1.0 };
        return Levels { min: -limit, max: limit, log_min: -limit, log_max: limit, limit };
    }
    let (min, max) = d.par_iter().fold(|| (f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v))).reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    let (min, max) = if max > min { (min, max) } else { (0.0, 1.0) };
    let mut s: Vec<f32> = d.iter().step_by(7).copied().filter(|v| *v > 0.0).collect();
    let log_max = max.max(1e-30).log10();
    let log_min = if s.is_empty() {
        log_max - 1.0
    } else {
        let mid = s.len() / 2;
        s.select_nth_unstable_by(mid, f32::total_cmp).1.log10()
    };
    let log_min = if log_min < log_max { log_min } else { log_max - 1.0 };
    Levels { min, max, log_min, log_max, limit: max.abs().max(min.abs()).max(1e-30) }
}

pub(super) fn polar_loaded(data: Vec<f32>) -> Arc<Loaded> {
    let key = 3u64 << 62 | NEXT_PICTURE.fetch_add(1, Ordering::Relaxed);
    Arc::new(Loaded {
        key,
        channel: 0,
        path: PathBuf::new(),
        meta: ThumbMeta { w: POLAR_ANGLES, h: POLAR_RADII, frames: 1, dtype: "FFT log-polar".into(), ..Default::default() },
        data: Arc::new(data),
        nframes: 1,
        small: Vec::new(),
        small_wh: (0, 0),
        complete: true,
        shown_now: false,
        sorted: Vec::new(),
        hist: Vec::new(),
        hist_range: (0.0, 1.0),
        read_ms: 0.0,
        stats_ms: 0.0,
        version: 0,
    })
}
