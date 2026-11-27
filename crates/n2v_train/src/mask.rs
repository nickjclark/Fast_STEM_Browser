//! Blind-pixel masking (Noise2Void, structN2V) and the training crops, on the CPU, as n2v_stem's masking.py
//! and _Run.sample. Rows are the fast-scan direction.

use rand::Rng;
use rand_chacha::ChaCha8Rng;

#[derive(Clone, Copy, Debug)]
pub struct Masking {
    pub spacing: usize,
    pub jitter: usize,
    pub void: usize,
    /// Pixels masked along the row, centred on the blind pixel (odd; 1 is plain Noise2Void).
    pub struct_length: usize,
}

impl Masking {
    /// The smallest crop side that holds one blind pixel with its margin.
    pub fn minimum(&self) -> usize {
        2 * (self.spacing + self.jitter) + 1
    }
}

/// Unjittered grid coordinates along one axis: multiples of spacing + jitter, with that margin at the edges.
pub fn grid_points(size: usize, m: &Masking) -> Vec<usize> {
    let period = m.spacing + m.jitter;
    if size < 2 * period { return Vec::new(); }
    (period..=size - period).step_by(period).collect()
}

/// The jittered blind pixels (row, column) of one ch x cw crop: the grid, each moved by -jitter..jitter-1.
pub fn blind_pixels(ch: usize, cw: usize, m: &Masking, rng: &mut ChaCha8Rng) -> Vec<(usize, usize)> {
    let j = m.jitter as i64;
    let (gy, gx) = (grid_points(ch, m), grid_points(cw, m));
    let mut pts = Vec::with_capacity(gy.len() * gx.len());
    for &y in &gy {
        for &x in &gx {
            let (dy, dx) = if j > 0 { (rng.random_range(-j..j), rng.random_range(-j..j)) } else { (0, 0) };
            pts.push(((y as i64 + dy) as usize, (x as i64 + dx) as usize));
        }
    }
    pts
}

/// The masked copy of one ch x cw crop: each blind pixel and the struct_length - 1 pixels around it along the
/// row get the mean of the void x void box around the blind pixel (rows and columns from -void/2 to
/// void/2 - 1) with those line pixels left out. Outside the crop counts as 0, as n2v_stem's zero padding.
pub fn mask_points(crop: &[f32], ch: usize, cw: usize, pts: &[(usize, usize)], m: &Masking) -> Vec<f32> {
    let h = (m.void / 2) as i64;
    let l = m.struct_length as i64;
    let half = l / 2;
    let (ch, cw) = (ch as i64, cw as i64);
    let at = |r: i64, c: i64| if r >= 0 && r < ch && c >= 0 && c < cw { crop[(r * cw + c) as usize] as f64 } else { 0.0 };
    let mut out = crop.to_vec();
    for &(r, c) in pts {
        let (r, c) = (r as i64, c as i64);
        let mut boxsum = 0f64;
        for rr in r - h..r + h {
            for cc in c - h..c + h { boxsum += at(rr, cc); }
        }
        let line: f64 = (c - half..=c + half).map(|cc| at(r, cc)).sum();
        let value = ((boxsum - line) / ((m.void * m.void) as f64 - l as f64)) as f32;
        for cc in c - half..=c + half {
            if cc >= 0 && cc < cw { out[(r * cw + cc) as usize] = value; }
        }
    }
    out
}

/// One frame of training data in normalised units: the first `ntrain` rows are for training, the rest held out.
pub struct Frame {
    pub h: usize,
    pub w: usize,
    pub v: Vec<f32>,
    pub ntrain: usize,
    /// Pixel size in nm (1 when not known and not needed).
    pub p: f32,
}

/// A batch: masked crops (b x crop x crop), the blind pixels' flat indices into it, their true values, and
/// each crop's pixel size.
pub struct Batch {
    pub xm: Vec<f32>,
    pub idx: Vec<i64>,
    pub tgt: Vec<f32>,
    pub p: Vec<f32>,
}

pub struct Sampler {
    pub frames: std::sync::Arc<Vec<Frame>>,
    pub crop: usize,
    pub flips: bool,
    pub m: Masking,
    cum: Vec<f64>,
}

impl Sampler {
    /// Frames are chosen in proportion to their number of crop positions in the training rows.
    pub fn new(frames: std::sync::Arc<Vec<Frame>>, crop: usize, flips: bool, m: Masking) -> Self {
        let mut cum = Vec::with_capacity(frames.len());
        let mut s = 0f64;
        for f in frames.iter() {
            s += ((f.ntrain + 1).saturating_sub(crop) * (f.w + 1).saturating_sub(crop)) as f64;
            cum.push(s);
        }
        Self { frames, crop, flips, m, cum }
    }

    pub fn batch(&self, b: usize, rng: &mut ChaCha8Rng) -> Batch {
        let c = self.crop;
        let n = c * c;
        let mut out = Batch { xm: Vec::with_capacity(b * n), idx: Vec::new(), tgt: Vec::new(), p: Vec::with_capacity(b) };
        let mut crop = vec![0f32; n];
        let total = *self.cum.last().unwrap();
        for bi in 0..b {
            let u = rng.random::<f64>() * total;
            let fi = self.cum.iter().position(|&s| u < s).unwrap_or(self.cum.len() - 1);
            let f = &self.frames[fi];
            let y0 = rng.random_range(0..=f.ntrain - c);
            let x0 = rng.random_range(0..=f.w - c);
            let (fy, fx) = if self.flips { (rng.random_bool(0.5), rng.random_bool(0.5)) } else { (false, false) };
            for r in 0..c {
                let sr = y0 + if fy { c - 1 - r } else { r };
                let row = &f.v[sr * f.w + x0..sr * f.w + x0 + c];
                let dst = &mut crop[r * c..(r + 1) * c];
                if fx {
                    for (d, s) in dst.iter_mut().zip(row.iter().rev()) { *d = *s; }
                } else {
                    dst.copy_from_slice(row);
                }
            }
            let pts = blind_pixels(c, c, &self.m, rng);
            out.xm.extend(mask_points(&crop, c, c, &pts, &self.m));
            for &(r, cc) in &pts {
                out.idx.push((bi * n + r * c + cc) as i64);
                out.tgt.push(crop[r * c + cc]);
            }
            out.p.push(f.p);
        }
        out
    }
}
