//! How a value becomes a colour, for every picture coloured on the processor: saved PNGs, the
//! clipboard, and the pictures the window makes itself.
//!
//! These are the image shader's sums, in the same order and in f32 as there: `fs` in
//! `app/src/picture/view/shader.rs`. Change one and the other must change with it.

use crate::Colormap;

/// What is done to a value before it meets the map. The numbers are the shader's `mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Mode {
    /// From `lo`, the map's first colour, to `hi`, its last.
    #[default]
    Plain = 0,
    /// About zero, with `hi` the limit either side: zero is the middle entry of a diverging map.
    Diverging = 1,
    /// As plain, on log10 of the value: `lo` and `hi` are log10 of the black and white points.
    Log = 2,
}

/// One picture's colouring: the map, the limits, gamma and the mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub map: Colormap,
    /// The value shown in the map's first colour. Above `hi`, the map is inverted.
    pub lo: f32,
    pub hi: f32,
    /// Brightness curve: 1 is linear.
    pub gamma: f32,
    pub mode: Mode,
}

impl Look {
    /// A linear look: `lo` to `hi` straight through the map.
    pub fn plain(map: Colormap, lo: f32, hi: f32) -> Look {
        Look { map, lo, hi, gamma: 1.0, mode: Mode::Plain }
    }

    /// Which entry of the map a value gets, as the shader works it out. Not a number (NaN) gets
    /// the map's first entry, or the middle one of a diverging look; on a log scale it counts as
    /// zero, which is the first entry too unless black is above white.
    pub fn index(&self, v: f32) -> usize {
        if self.mode == Mode::Diverging {
            let s = (v / self.hi.max(1e-30)).clamp(-1.0, 1.0);
            let s = if s.is_nan() { 0.0 } else { s };
            let m = s.signum() * s.abs().powf(self.gamma);
            let m = if s == 0.0 { 0.0 } else { m };
            return ((m + 1.0) * 255.0).round() as usize;
        }
        let v = if self.mode == Mode::Log { v.max(1e-30).log10() } else { v };
        // `hi` below `lo` inverts the map.
        let span = self.hi - self.lo;
        let span = if span >= 0.0 { span.max(1e-30) } else { span.min(-1e-30) };
        let t = ((v - self.lo) / span).clamp(0.0, 1.0);
        // A power of one changes nothing, so it is left out: most pictures have gamma 1.
        let t = if t.is_nan() { 0.0 } else if self.gamma == 1.0 { t } else { t.powf(self.gamma) };
        (t * 255.0 + 0.5) as usize
    }

    /// The colour a value gets.
    pub fn rgb(&self, v: f32) -> [u8; 3] {
        let lut = self.map.lut();
        lut[self.index(v).min(lut.len() - 1)]
    }

    /// A whole picture: four bytes for each value, opaque.
    pub fn rgba_into(&self, values: &[f32], out: &mut [u8]) {
        let lut = self.map.lut();
        let last = lut.len() - 1;
        for (p, &v) in out.chunks_exact_mut(4).zip(values) {
            let c = lut[self.index(v).min(last)];
            p.copy_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }

    /// What the shader needs besides the limits and gamma: the map's row in the colour-map
    /// texture, and its `mode`.
    pub fn gpu(&self) -> (u32, u32) {
        (self.map.gpu_row(), self.mode as u32)
    }

    /// Black and white points as a log look takes them: log10 of each, with anything at or below
    /// a ten-thousandth of the brighter end black.
    pub fn log_limits(lo: f32, hi: f32) -> (f32, f32) {
        let floor = lo.abs().max(hi.abs()) * 1e-4;
        let lg = |v: f32| v.max(floor).max(f32::MIN_POSITIVE).log10();
        (lg(lo), lg(hi))
    }
}

#[cfg(test)]
#[path = "look_tests.rs"]
mod tests;
