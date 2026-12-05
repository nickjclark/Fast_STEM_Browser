//! The FFT map the lattice fit works on, and finding a spot's centre on it.

use super::*;

/// A little above each window's first side lobe (-31 dB Hann, -58 dB Blackman, -13 dB none).
pub(super) fn window_side_lobe(window: Window) -> f32 {
    match window {
        Window::Hann => 0.005,
        Window::Blackman => 0.002,
        Window::Off => 0.1,
    }
}

impl FftMap {
    /// The FFT of an image, on the same grid as the viewer's FFT: large images are binned, the
    /// image is windowed and padded into a square. NaN pixels count as the image's mean.
    pub fn from_image(data: &[f32], w: usize, h: usize, scale: &Scale, opts: FftOptions, stop: &Stop) -> Result<Self, String> {
        if w < 16 || h < 16 || data.len() != w * h {
            return Err("the image is too small, or its size does not match its data".into());
        }
        if !(scale.x.is_finite() && scale.y.is_finite() && scale.x > 0.0 && scale.y > 0.0) {
            return Err("the pixel size is not usable".into());
        }
        let nm = (scale.unit == "nm").then_some(scale.x.max(scale.y));
        let grid = Grid::new(w, h, nm, opts.padding);
        let bin = grid.bin.max(1);
        let (bw, bh) = (w / bin, h / bin);
        let n = grid.n.max(bw).max(bh);
        let (sum, count) = data
            .par_chunks(w)
            .map(|r| r.iter().filter(|v| v.is_finite()).fold((0f64, 0u64), |a, v| (a.0 + *v as f64, a.1 + 1)))
            .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if count == 0 {
            return Err("the image has no valid pixels".into());
        }
        let mean = sum / count as f64;
        let (wx, wy) = (opts.window.weights(bw), opts.window.weights(bh));
        let mut src = vec![0f32; bw * bh];
        src.par_chunks_mut(bw).enumerate().for_each(|(y, out)| {
            for (x, o) in out.iter_mut().enumerate() {
                let mut t = 0f64;
                for j in 0..bin {
                    let row = &data[(y * bin + j) * w..(y * bin + j + 1) * w];
                    for v in &row[x * bin..(x + 1) * bin] {
                        if v.is_finite() {
                            t += *v as f64 - mean;
                        }
                    }
                }
                *o = (t / (bin * bin) as f64) as f32 * wx[x] * wy[y];
            }
        });
        let sp = fft::rfft2_padded(&src, bw, bh, n, stop).map_err(|_| "stopped".to_string())?;
        drop(src);
        let half = (n / 2) as isize;
        let norm = 1.0 / (bw * bh) as f32;
        let mut power = vec![0f32; n * n];
        power.par_chunks_mut(n).enumerate().for_each(|(py, row)| {
            let fy = py as isize - half;
            for (px, o) in row.iter_mut().enumerate() {
                let fx = px as isize - half;
                let (kx, ky) = if fx < 0 { (-fx, -fy) } else { (fx, fy) };
                *o = (sp.data[kx as usize * n + ky.rem_euclid(n as isize) as usize] * norm).norm_sqr();
            }
        });
        let l = opts.window.lobe();
        Ok(FftMap {
            nx: n,
            ny: n,
            power,
            df: [1.0 / (n * bin) as f64 / scale.x, 1.0 / (n * bin) as f64 / scale.y],
            lobe: [l * n as f64 / bw as f64, l * n as f64 / bh as f64],
            lobe_bins: l,
            centre: (l + 2.5) / l,
            side_lobe: window_side_lobe(opts.window),
            unit: scale.unit.clone(),
        })
    }

    /// From a centred FFT magnitude picture, `nx` x `ny`, with zero frequency at pixel
    /// (`nx / 2`, `ny / 2`). `df` is the frequency per FFT pixel, and `lobe` the half-width of a
    /// spot in FFT pixels (for a Hann window: 2 x padded size / image size). The picture is taken
    /// to have been made with a Hann window.
    pub fn from_magnitude(mag: &[f32], nx: usize, ny: usize, df: [f64; 2], lobe: [f64; 2], unit: &str) -> Result<Self, String> {
        if nx < 16 || ny < 16 || mag.len() != nx * ny {
            return Err("the FFT is too small, or its size does not match its data".into());
        }
        if !df.iter().chain(&lobe).all(|v| v.is_finite() && *v > 0.0) {
            return Err("the FFT's scale is not usable".into());
        }
        let power = mag.par_iter().map(|v| if v.is_finite() { v * v } else { 0.0 }).collect();
        Ok(FftMap { nx, ny, power, df, lobe, lobe_bins: 2.0, centre: 2.25, side_lobe: window_side_lobe(Window::Hann), unit: unit.to_string() })
    }

    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Frequency per FFT pixel, in x and y.
    pub fn df(&self) -> [f64; 2] {
        self.df
    }

    /// The highest frequency in the FFT along each axis.
    pub fn nyquist(&self) -> [f64; 2] {
        [self.df[0] * (self.nx / 2) as f64, self.df[1] * (self.ny / 2) as f64]
    }

    /// Half-width of a spot, as a frequency, in each direction.
    pub fn spot_width(&self) -> [f64; 2] {
        [self.lobe[0] * self.df[0], self.lobe[1] * self.df[1]]
    }

    /// The spot a click at frequency `at` means: the tallest peak within `rho` spot half-widths,
    /// at its centre between pixels, if it stands at least `min_ratio` times above its local
    /// background. Never the central peak.
    pub fn snap(&self, at: [f64; 2], rho: f64, min_ratio: f64) -> Option<Peak> {
        let f = self.find(self.to_px(at), rho.max(0.5), &[])?;
        if f.ratio < min_ratio {
            return None;
        }
        let freq = [f.px[0] * self.df[0], f.px[1] * self.df[1]];
        let d = 1.0 / freq[0].hypot(freq[1]);
        Some(Peak { freq, d, ratio: f.ratio, angle_deg: screen_angle(freq).rem_euclid(180.0) })
    }

    #[inline]
    pub(super) fn at(&self, x: isize, y: isize) -> Option<f32> {
        let (px, py) = (x + (self.nx / 2) as isize, y + (self.ny / 2) as isize);
        (px >= 0 && py >= 0 && (px as usize) < self.nx && (py as usize) < self.ny).then(|| self.power[py as usize * self.nx + px as usize])
    }

    pub(super) fn to_px(&self, q: [f64; 2]) -> [f64; 2] {
        [q[0] / self.df[0], q[1] / self.df[1]]
    }

    pub(super) fn in_centre(&self, x: f64, y: f64) -> bool {
        (x / self.lobe[0]).powi(2) + (y / self.lobe[1]).powi(2) < self.centre * self.centre
    }

    pub(super) fn fits(&self, p: [f64; 2]) -> bool {
        let m = 2.0;
        p[0].abs() < (self.nx / 2) as f64 - m && p[1].abs() < (self.ny / 2) as f64 - m
    }

    pub(super) fn is_peak(&self, x: isize, y: isize, v: f32) -> bool {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if (dx != 0 || dy != 0) && self.at(x + dx, y + dy).is_some_and(|o| o > v) {
                    return false;
                }
            }
        }
        true
    }

    /// True if a peak is only a side lobe of a much stronger spot next to it. The window sets how
    /// strong a side lobe can be.
    pub(super) fn is_side_lobe(&self, x: isize, y: isize, v: f32) -> bool {
        let [lx, ly] = self.lobe;
        let (rx, ry) = ((4.0 * lx).ceil() as isize, (4.0 * ly).ceil() as isize);
        let limit = v / self.side_lobe;
        for j in -ry..=ry {
            for i in -rx..=rx {
                if (i as f64 / lx).powi(2) + (j as f64 / ly).powi(2) > 16.0 || self.in_centre((x + i) as f64, (y + j) as f64) {
                    continue;
                }
                if self.at(x + i, y + j).is_some_and(|o| o > limit) {
                    return true;
                }
            }
        }
        false
    }

    /// Mean background power around a pixel, from the median of a ring 2.5 to 5 spot half-widths
    /// out, so that other spots in the ring don't raise it. For random noise the median of the
    /// power is ln 2 of the mean.
    pub(super) fn background(&self, x: isize, y: isize) -> Option<f64> {
        let [lx, ly] = self.lobe;
        let (rx, ry) = ((5.0 * lx).ceil() as isize, (5.0 * ly).ceil() as isize);
        // Padded pixels are not independent, so there is no need to read them all.
        let (sx, sy) = (((lx / 2.0) as isize).max(1), ((ly / 2.0) as isize).max(1));
        let mut ring = Vec::with_capacity(256);
        let mut j = -ry;
        while j <= ry {
            let mut i = -rx;
            while i <= rx {
                let t = (i as f64 / lx).powi(2) + (j as f64 / ly).powi(2);
                if (6.25..=25.0).contains(&t) && !self.in_centre((x + i) as f64, (y + j) as f64) {
                    if let Some(v) = self.at(x + i, y + j) {
                        ring.push(v);
                    }
                }
                i += sx;
            }
            j += sy;
        }
        if ring.len() < 8 {
            return None;
        }
        let m = ring.len() / 2;
        let (_, med, _) = ring.select_nth_unstable_by(m, f32::total_cmp);
        Some(*med as f64 / std::f64::consts::LN_2)
    }

    /// The peak's centre between pixels: a surface fitted to the log of the power above the
    /// background, over the top of the peak.
    pub(super) fn centre_of(&self, x: isize, y: isize, bg: f64) -> [f64; 2] {
        let kx = ((0.5 * self.lobe[0]).round() as isize).clamp(1, 3);
        let ky = ((0.5 * self.lobe[1]).round() as isize).clamp(1, 3);
        let top = self.at(x, y).unwrap_or(0.0) as f64;
        let floor = ((top - bg) * 1e-3).max(1e-300);
        let mx: f64 = (-kx..=kx).map(|i| (i * i) as f64).sum::<f64>() / (2 * kx + 1) as f64;
        let my: f64 = (-ky..=ky).map(|j| (j * j) as f64).sum::<f64>() / (2 * ky + 1) as f64;
        let (mut sx, mut sy, mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut nx, mut ny, mut nxy, mut nxx, mut nyy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for j in -ky..=ky {
            for i in -kx..=kx {
                let Some(v) = self.at(x + i, y + j) else { return [x as f64, y as f64] };
                let f = (v as f64 - bg).max(floor).ln();
                let (a, b) = (i as f64, j as f64);
                let (ca, cb) = (a * a - mx, b * b - my);
                sx += a * f;
                nx += a * a;
                sy += b * f;
                ny += b * b;
                sxy += a * b * f;
                nxy += a * a * b * b;
                sxx += ca * f;
                nxx += ca * ca;
                syy += cb * f;
                nyy += cb * cb;
            }
        }
        let (a, b, g, d, e) = (sx / nx, sy / ny, sxy / nxy, sxx / nxx, syy / nyy);
        let det = 4.0 * d * e - g * g;
        if d >= 0.0 || e >= 0.0 || det <= 0.0 {
            return [x as f64, y as f64];
        }
        let dx = (-2.0 * e * a + g * b) / det;
        let dy = (g * a - 2.0 * d * b) / det;
        if dx.abs() > 1.5 || dy.abs() > 1.5 {
            return [x as f64, y as f64];
        }
        [x as f64 + dx, y as f64 + dy]
    }

    /// The tallest peak within `rho` spot half-widths of `at`, in pixels nearer to `at` than to
    /// any of `others`.
    pub(super) fn find(&self, at: [f64; 2], rho: f64, others: &[[f64; 2]]) -> Option<Found> {
        let [lx, ly] = self.lobe;
        let (rx, ry) = (rho * lx, rho * ly);
        let reach = (2.0 * rho + 1.0).powi(2);
        let near: Vec<[f64; 2]> = others.iter().filter(|o| ((o[0] - at[0]) / lx).powi(2) + ((o[1] - at[1]) / ly).powi(2) <= reach).copied().collect();
        let mut best: Option<(f32, isize, isize)> = None;
        for y in (at[1] - ry).ceil() as isize..=(at[1] + ry).floor() as isize {
            for x in (at[0] - rx).ceil() as isize..=(at[0] + rx).floor() as isize {
                let (fx, fy) = (x as f64, y as f64);
                let d0 = ((fx - at[0]) / lx).powi(2) + ((fy - at[1]) / ly).powi(2);
                if d0 > rho * rho || self.in_centre(fx, fy) {
                    continue;
                }
                let Some(v) = self.at(x, y) else { continue };
                if best.is_some_and(|b| v <= b.0) || !self.is_peak(x, y, v) {
                    continue;
                }
                if near.iter().any(|o| ((fx - o[0]) / lx).powi(2) + ((fy - o[1]) / ly).powi(2) < d0) {
                    continue;
                }
                best = Some((v, x, y));
            }
        }
        let (v, x, y) = best?;
        if self.is_side_lobe(x, y, v) {
            return None;
        }
        let bg = self.background(x, y)?;
        let ratio = if bg > 0.0 { (v as f64 / bg).min(1e12) } else { 1e12 };
        Some(Found { px: self.centre_of(x, y, bg), ratio })
    }

    /// How high a spot must stand above the background, for a search this wide.
    pub(super) fn threshold(&self, rho: f64, min_ratio: f64) -> f64 {
        let cells = (std::f64::consts::PI * (rho * self.lobe_bins).powi(2)).max(1.0);
        min_ratio.max((cells / FALSE_SPOT_CHANCE).ln())
    }

    /// The strongest spots with a frequency between `min_freq` and `max_freq`, strongest first,
    /// one of each mirror pair. For offering starting spots.
    pub fn strongest(&self, min_freq: f64, max_freq: f64, count: usize) -> Vec<Peak> {
        let (hx, hy) = ((self.nx / 2) as isize, (self.ny / 2) as isize);
        let mut found: Vec<(f32, isize, isize)> = (0..=hy - 2)
            .into_par_iter()
            .flat_map_iter(|y| {
                let mut row = Vec::new();
                for x in (-hx + 2)..(hx - 1) {
                    if y == 0 && x <= 0 {
                        continue;
                    }
                    let f = (x as f64 * self.df[0]).hypot(y as f64 * self.df[1]);
                    if f < min_freq || f > max_freq || self.in_centre(x as f64, y as f64) {
                        continue;
                    }
                    if let Some(v) = self.at(x, y) {
                        if self.is_peak(x, y, v) {
                            row.push((v, x, y));
                        }
                    }
                }
                row
            })
            .collect();
        found.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        found.truncate(count.saturating_mul(20).max(64));
        let mut peaks: Vec<Peak> = found
            .par_iter()
            .filter_map(|&(v, x, y)| {
                let bg = self.background(x, y)?;
                let ratio = if bg > 0.0 { (v as f64 / bg).min(1e12) } else { 1e12 };
                if ratio < MIN_SPOT_RATIO || self.is_side_lobe(x, y, v) {
                    return None;
                }
                let c = self.centre_of(x, y, bg);
                let freq = [c[0] * self.df[0], c[1] * self.df[1]];
                let f = freq[0].hypot(freq[1]);
                Some(Peak { freq, d: 1.0 / f, ratio, angle_deg: screen_angle(freq).rem_euclid(180.0) })
            })
            .collect();
        peaks.sort_by(|a, b| b.ratio.total_cmp(&a.ratio));
        let mut kept: Vec<Peak> = Vec::with_capacity(count);
        for p in peaks {
            let clash = kept.iter().any(|k| {
                let u = ((p.freq[0] - k.freq[0]) / self.df[0] / self.lobe[0], (p.freq[1] - k.freq[1]) / self.df[1] / self.lobe[1]);
                u.0 * u.0 + u.1 * u.1 < 2.25
            });
            if !clash {
                kept.push(p);
                if kept.len() == count {
                    break;
                }
            }
        }
        kept
    }
}

/// Direction of a vector on screen, anticlockwise from horizontal (y runs down the image).
pub(super) fn screen_angle(v: [f64; 2]) -> f64 {
    (-v[1]).atan2(v[0]).to_degrees()
}
