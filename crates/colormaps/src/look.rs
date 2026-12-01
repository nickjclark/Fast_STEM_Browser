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
mod tests {
    use super::*;

    fn grey(lo: f32, hi: f32) -> Look {
        Look::plain(Colormap::GREY, lo, hi)
    }

    #[test]
    fn colours_are_worked_out_as_in_the_shader() {
        let c = grey(2.0, 4.0);
        assert_eq!((c.index(1.0), c.index(2.0), c.index(3.0), c.index(4.0), c.index(9.0)), (0, 0, 128, 255, 255));
        let g = Look { gamma: 0.5, ..c };
        assert_eq!(g.index(2.5), (0.25f32.powf(0.5) * 255.0 + 0.5) as usize);
        // Log: decades between the limits.
        let l = Look { lo: 0.0, hi: 2.0, gamma: 1.0, map: Colormap::GREY, mode: Mode::Log };
        assert_eq!((l.index(1.0), l.index(10.0), l.index(100.0)), (0, 128, 255));
        // Black above white: inverted, as on screen.
        let inv = grey(4.0, 2.0);
        assert_eq!((inv.index(1.0), inv.index(2.0), inv.index(3.0), inv.index(4.0), inv.index(9.0)), (255, 255, 128, 0, 0));
    }

    #[test]
    fn a_residual_has_zero_on_the_middle_of_its_map_whatever_the_gamma() {
        for gamma in [0.3, 0.5, 1.0, 2.0] {
            let c = Look { lo: -3.0, hi: 3.0, gamma, map: Colormap::ICEBURN, mode: Mode::Diverging };
            assert_eq!(c.index(0.0), 255);
            assert_eq!(c.index(3.0), 510);
            assert_eq!(c.index(-3.0), 0);
            assert_eq!(c.index(f32::NAN), 255);
            assert_eq!(255 - c.index(-1.2) as i32, c.index(1.2) as i32 - 255);
        }
    }

    #[test]
    fn zero_is_the_exact_middle_of_the_diverging_map() {
        assert_eq!(Colormap::ICEBURN.len(), 511);
        for gamma in [0.3, 0.5, 1.0, 2.0] {
            let c = Look { lo: -3.0, hi: 3.0, gamma, map: Colormap::ICEBURN, mode: Mode::Diverging };
            assert_eq!(c.index(0.0), 255);
            // Equal and opposite values land equally far either side.
            for v in [0.01, 0.4, 1.7, 3.0, 9.0] {
                assert_eq!(255 - c.index(-v) as i32, c.index(v) as i32 - 255);
            }
            assert_eq!(c.index(3.0), 510);
            assert_eq!(c.index(-3.0), 0);
            assert_eq!(c.rgb(0.0), Colormap::ICEBURN.rgb(255));
        }
    }

    #[test]
    fn what_is_not_a_number_takes_the_lowest_colour_or_the_middle() {
        for m in Colormap::all() {
            for gamma in [0.3, 1.0, 2.0] {
                for (lo, hi) in [(2.0, 4.0), (4.0, 2.0), (0.0, 0.0)] {
                    assert_eq!(Look { map: m, lo, hi, gamma, mode: Mode::Plain }.index(f32::NAN), 0);
                    assert_eq!(Look { map: m, lo, hi, gamma, mode: Mode::Diverging }.index(f32::NAN), 255);
                    // On a log scale it is coloured as zero is: the first entry, or the last with
                    // black above white.
                    let log = Look { map: m, lo, hi, gamma, mode: Mode::Log };
                    assert_eq!(log.index(f32::NAN), log.index(0.0));
                    assert_eq!(log.index(f32::NAN), if hi < lo { 255 } else { 0 });
                }
            }
        }
        // Nothing at or below zero has a logarithm: black.
        let l = Look { lo: 0.0, hi: 2.0, gamma: 1.0, map: Colormap::GREY, mode: Mode::Log };
        assert_eq!((l.index(0.0), l.index(-5.0), l.index(f32::NEG_INFINITY), l.index(f32::INFINITY)), (0, 0, 0, 255));
    }

    #[test]
    fn a_whole_picture_is_each_value_s_colour() {
        let values = [-1.0, 0.0, 0.3, 0.5, 1.0, 7.0, f32::NAN];
        for m in [Colormap::GREY, Colormap::TORCH.with_reversed(true), Colormap::ICEBURN] {
            for mode in [Mode::Plain, Mode::Diverging, Mode::Log] {
                let look = Look { map: m, lo: 0.1, hi: 1.0, gamma: 0.7, mode };
                let mut out = vec![0u8; values.len() * 4];
                look.rgba_into(&values, &mut out);
                for (p, v) in out.chunks_exact(4).zip(values) {
                    let c = look.rgb(v);
                    assert_eq!(p, [c[0], c[1], c[2], 255]);
                }
            }
        }
    }

    #[test]
    fn a_power_of_one_changes_nothing() {
        // `index` leaves the power out at gamma 1: the same entry as with it, for every value.
        for i in 0..=200_000 {
            let t = i as f32 / 200_000.0;
            assert_eq!(t.powf(1.0).to_bits(), t.to_bits(), "{t}");
        }
        for t in [f32::MIN_POSITIVE, 1e-30, 0.1, 1.0 / 3.0, 0.999_999_94] {
            assert_eq!(t.powf(1.0).to_bits(), t.to_bits(), "{t}");
        }
    }

    #[test]
    fn the_shader_s_numbers() {
        let look = Look { map: Colormap::TORCH.with_reversed(true), lo: 0.0, hi: 1.0, gamma: 1.0, mode: Mode::Log };
        assert_eq!(look.gpu(), (Colormap::TORCH.with_reversed(true).gpu_row(), 2));
        assert_eq!((Mode::Plain as u32, Mode::Diverging as u32, Mode::Log as u32), (0, 1, 2));
    }

    #[test]
    fn log_limits_stop_four_decades_below_the_brighter_end() {
        let (lo, hi) = Look::log_limits(10.0, 1000.0);
        assert!((lo - 1.0).abs() < 1e-6 && (hi - 3.0).abs() < 1e-6, "{lo} {hi}");
        // Zero and below have no logarithm: the floor takes their place.
        let (lo, hi) = Look::log_limits(0.0, 1000.0);
        assert!((lo + 1.0).abs() < 1e-6 && (hi - 3.0).abs() < 1e-6, "{lo} {hi}");
        let (lo, hi) = Look::log_limits(-5.0, 0.0);
        assert!(lo.is_finite() && hi.is_finite());
    }
}
