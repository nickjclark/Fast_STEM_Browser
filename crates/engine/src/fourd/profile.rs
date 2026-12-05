//! Radial and angle profiles of a diffraction pattern about a centre (the bright disc's), as the
//! FFT's are made: each pattern pixel is counted once, in one ring and one degree, so a profile
//! is the plain mean over the pixels in its band. Pixels left out (the file's mask, the cross,
//! hot pixels) are not counted.

/// Degrees in the angle profile: the whole turn, one a degree, anticlockwise from the pattern's
/// right as the screen shows it (a pattern needn't be symmetric).
pub const ANGLES: usize = 360;

/// A pattern's sums by ring and by degree.
pub struct PatternPolar {
    /// Width of a ring in full pattern pixels: one pixel of the pattern given.
    pub ring: f64,
    pub rings: usize,
    sum: Vec<f64>,
    count: Vec<u32>,
}

/// Sum `pat` (`det` rows x columns, each pixel `scale` full pattern pixels wide) about `centre`
/// (full pattern pixels, x then y), leaving out `mask`'s pixels and any that aren't numbers.
pub fn polar(pat: &[f32], det: [usize; 2], scale: f64, centre: [f64; 2], mask: Option<&[bool]>) -> PatternPolar {
    let (h, w) = (det[0], det[1]);
    let scale = if scale > 0.0 { scale } else { 1.0 };
    // The farthest corner from the centre bounds the rings.
    let far = [[0.0, 0.0], [w as f64, 0.0], [0.0, h as f64], [w as f64, h as f64]]
        .iter()
        .map(|p| (p[0] * scale - centre[0]).hypot(p[1] * scale - centre[1]))
        .fold(0.0, f64::max);
    let rings = (far / scale).ceil() as usize + 1;
    let (mut sum, mut count) = (vec![0f64; rings * ANGLES], vec![0u32; rings * ANGLES]);
    let to_deg = 180.0 / std::f64::consts::PI;
    for y in 0..h {
        let dy = (y as f64 + 0.5) * scale - centre[1];
        for x in 0..w {
            let i = y * w + x;
            let Some(v) = pat.get(i).filter(|v| v.is_finite()) else { continue };
            if mask.is_some_and(|m| m.get(i).copied().unwrap_or(false)) {
                continue;
            }
            let dx = (x as f64 + 0.5) * scale - centre[0];
            let ring = ((dx.hypot(dy) / scale) as usize).min(rings - 1);
            // Up the screen is minus y: anticlockwise as seen.
            let a = ((-dy).atan2(dx) * to_deg).rem_euclid(360.0);
            let col = (a as usize).min(ANGLES - 1);
            sum[ring * ANGLES + col] += *v as f64;
            count[ring * ANGLES + col] += 1;
        }
    }
    PatternPolar { ring: scale, rings, sum, count }
}

impl PatternPolar {
    /// The mean at each degree over the pixels whose distance from the centre (full pattern
    /// pixels) is in `band` (`None`: all). A degree with no pixels gives `None`.
    pub fn angle_profile(&self, band: Option<(f64, f64)>) -> Vec<Option<f64>> {
        let rings = match band {
            Some((a, b)) => ((a / self.ring).floor().max(0.0) as usize)..((b / self.ring).ceil().max(0.0) as usize).min(self.rings),
            None => 0..self.rings,
        };
        let (mut s, mut n) = (vec![0f64; ANGLES], vec![0u64; ANGLES]);
        for j in rings {
            for a in 0..ANGLES {
                s[a] += self.sum[j * ANGLES + a];
                n[a] += self.count[j * ANGLES + a] as u64;
            }
        }
        s.into_iter().zip(n).map(|(s, n)| (n > 0).then(|| s / n as f64)).collect()
    }

    /// The mean in each ring over the pixels whose angle (degrees) is in `band` (`None`: all). A
    /// ring with no pixels gives `None`. Ring 0 is the centre.
    pub fn radial_profile(&self, band: Option<(f64, f64)>) -> Vec<Option<f64>> {
        let (a0, a1) = band.unwrap_or((0.0, 360.0));
        let cols = (a0.floor().max(0.0) as usize)..(a1.ceil() as usize).clamp(1, ANGLES);
        (0..self.rings)
            .map(|j| {
                let (mut s, mut n) = (0f64, 0u64);
                for a in cols.clone() {
                    s += self.sum[j * ANGLES + a];
                    n += self.count[j * ANGLES + a] as u64;
                }
                (n > 0).then(|| s / n as f64)
            })
            .collect()
    }

    /// The distance from the centre at the middle of ring `j`, in full pattern pixels.
    pub fn radius_of(&self, j: usize) -> f64 {
        (j as f64 + 0.5) * self.ring
    }

    /// The angle at the middle of column `a`, in degrees.
    pub fn angle_of(a: usize) -> f64 {
        a as f64 + 0.5
    }
}

#[cfg(test)]
#[path = "profile_tests.rs"]
mod tests;
