//! Display images: colour map, contrast and an optional burned-in scale bar, for PNG files
//! and the clipboard.

use std::path::{Path, PathBuf};

use crate::model::{Signal, to_f32};
use crate::safe::{IfExists, write_atomic};
use crate::{Job, SaveError, Stage};

pub use fsb_colormaps::{Colormap, Look, Mode};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Contrast {
    /// The limits as the screen has them: these values map to black and white; on a log scale
    /// they are log10 of those; about zero, `max` is the limit either side.
    Range { min: f32, max: f32 },
    /// Percentiles of the frame, such as 0.1 and 99.9: its black and white. About zero, the
    /// larger of the two sizes is the limit either side.
    Percentile { low: f64, high: f64 },
}

impl Default for Contrast {
    fn default() -> Self {
        Contrast::Percentile { low: 0.1, high: 99.9 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Corner {
    #[default]
    BottomLeft,
    BottomRight,
    TopLeft,
    TopRight,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BarColour {
    /// White with a thin black edge.
    White,
    /// Black with a thin white edge, as on screen.
    #[default]
    Black,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScaleBar {
    pub corner: Corner,
    pub colour: BarColour,
    /// Length in the image's units; chosen automatically when `None`.
    pub length: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderOptions {
    pub colormap: Colormap,
    pub contrast: Contrast,
    /// Brightness curve: 1 is linear.
    pub gamma: f32,
    /// Plain, on a log scale, or about zero in a diverging map, as on screen.
    pub mode: Mode,
    pub scale_bar: Option<ScaleBar>,
    /// Which frame of a series.
    pub frame: usize,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions { colormap: Colormap::GREY, contrast: Contrast::default(), gamma: 1.0, mode: Mode::Plain, scale_bar: None, frame: 0 }
    }
}

impl RenderOptions {
    /// How a frame with these values is coloured: its limits found, if they are percentiles, as
    /// the screen finds them. The colours are then the screen's (`fsb_colormaps::Look`).
    pub fn look(&self, values: &[f32]) -> Result<Look, SaveError> {
        if !(self.gamma > 0.0) {
            return Err(SaveError::Invalid("Gamma must be above zero".into()));
        }
        let (lo, hi) = match self.contrast {
            Contrast::Range { min, max } => (min, max),
            Contrast::Percentile { low, high } => {
                let (a, b) = percentiles(values, low, high)?;
                match self.mode {
                    Mode::Plain => (a, b),
                    Mode::Log => Look::log_limits(a, b),
                    Mode::Diverging => {
                        let m = a.abs().max(b.abs());
                        let m = if m > 0.0 { m } else { 1.0 };
                        (-m, m)
                    }
                }
            }
        };
        Ok(Look { map: self.colormap, lo, hi, gamma: self.gamma, mode: self.mode })
    }
}

/// An 8-bit image with alpha, top row first.
#[derive(Clone, Debug, PartialEq)]
pub struct RgbaImage {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

impl RgbaImage {
    /// The image as a Windows device-independent bitmap (the clipboard's CF_DIB format):
    /// 32-bit BGRA, bottom row first.
    pub fn to_dib(&self) -> Vec<u8> {
        let (w, h) = (self.width, self.height);
        let mut out = Vec::with_capacity(40 + w * h * 4);
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(w as i32).to_le_bytes());
        out.extend_from_slice(&(h as i32).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
        out.extend_from_slice(&((w * h * 4) as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 16]); // resolution and palette fields
        for row in self.rgba.chunks_exact(w * 4).rev() {
            for p in row.chunks_exact(4) {
                out.extend_from_slice(&[p[2], p[1], p[0], p[3]]);
            }
        }
        out
    }

    /// The image as PNG bytes.
    pub fn to_png(&self) -> Result<Vec<u8>, SaveError> {
        let mut out = Vec::new();
        encode_png(&mut out, self, None)?;
        Ok(out)
    }
}

/// Pixels per metre from a length unit, for the PNG's physical size.
fn pixels_per_metre(scale: f64, unit: &str) -> Option<u32> {
    let metres = crate::units::metres_per(unit)?;
    let v = 1.0 / (scale * metres);
    (v.is_finite() && v >= 1.0 && v < u32::MAX as f64).then(|| v.round() as u32)
}

fn encode_png<W: std::io::Write>(w: W, im: &RgbaImage, ppm: Option<u32>) -> Result<(), SaveError> {
    let err = |e: png::EncodingError| SaveError::Invalid(format!("Could not encode the PNG: {e}"));
    let mut enc = png::Encoder::new(w, im.width as u32, im.height as u32);
    let grey = im.rgba.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]);
    enc.set_color(if grey { png::ColorType::Grayscale } else { png::ColorType::Rgb });
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    if let Some(v) = ppm {
        enc.set_pixel_dims(Some(png::PixelDimensions { xppu: v, yppu: v, unit: png::Unit::Meter }));
    }
    enc.add_text_chunk("Software".into(), crate::software().into()).map_err(err)?;
    let mut writer = enc.write_header().map_err(err)?;
    let body: Vec<u8> = if grey {
        im.rgba.chunks_exact(4).map(|p| p[0]).collect()
    } else {
        im.rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect()
    };
    writer.write_image_data(&body).map_err(err)?;
    writer.finish().map_err(err)?;
    Ok(())
}

/// Render a frame to RGBA with the chosen colour map, contrast and scale bar.
pub fn render(s: &Signal, opt: &RenderOptions) -> Result<RgbaImage, SaveError> {
    s.validate()?;
    let (_, h, w) = s.frame_shape()?;
    let mut raw = Vec::new();
    s.read_frame(opt.frame, &mut raw)?;
    let mut values = Vec::new();
    to_f32(s.pixel_type, &raw, &mut values);
    drop(raw);

    let look = opt.look(&values)?;
    let mut rgba = vec![255u8; w * h * 4];
    look.rgba_into(&values, &mut rgba);
    let mut im = RgbaImage { width: w, height: h, rgba };
    if let Some(bar) = opt.scale_bar {
        let x = &s.axes[s.axes.len() - 1];
        draw_scale_bar(&mut im, x.scale, &x.units, &bar)?;
    }
    Ok(im)
}

/// Export a frame as PNG.
pub fn export_png(path: &Path, s: &Signal, opt: &RenderOptions, if_exists: IfExists, job: &Job) -> Result<PathBuf, SaveError> {
    job.report(0, 2, Stage::Writing);
    job.check()?;
    let im = render(s, opt)?;
    job.report(1, 2, Stage::Writing);
    job.check()?;
    let x = &s.axes[s.axes.len() - 1];
    let ppm = pixels_per_metre(x.scale, &x.units);
    let done = write_atomic(path, if_exists, |f| encode_png(f, &im, ppm))?;
    job.report(2, 2, Stage::Done);
    Ok(done)
}

/// Write a picture as PNG, with its pixel size when `unit` is a length.
pub fn write_png(path: &Path, im: &RgbaImage, scale: f64, unit: &str, if_exists: IfExists) -> Result<PathBuf, SaveError> {
    let ppm = pixels_per_metre(scale, unit);
    write_atomic(path, if_exists, |f| encode_png(f, im, ppm))
}

/// An image for the clipboard. Use `.rgba` with a clipboard library, or `.to_dib()` for the
/// Windows clipboard directly.
pub fn clipboard_image(s: &Signal, opt: &RenderOptions) -> Result<RgbaImage, SaveError> {
    render(s, opt)
}

/// The values at two percentiles of an image (0 to 100), from a sample of it.
pub fn percentiles(values: &[f32], low: f64, high: f64) -> Result<(f32, f32), SaveError> {
    // A regular sample of at most 2^20 values is enough for contrast.
    let step = (values.len() >> 20).max(1);
    let mut v: Vec<f32> = values.iter().step_by(step).copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return Err(SaveError::Invalid("The image has no finite values".into()));
    }
    v.sort_unstable_by(f32::total_cmp);
    let at = |p: f64| v[((v.len() - 1) as f64 * (p / 100.0).clamp(0.0, 1.0)).round() as usize];
    Ok((at(low), at(high)))
}

/// A round length for a scale bar over a field this wide: 1, 2 or 5 times a power of ten, at most
/// a fifth of the field. 0 for an empty or endless field. The screen and every picture use it.
pub fn round_length(field: f64) -> f64 {
    let target = field / 5.0;
    if !(target > 0.0) || !target.is_finite() {
        return 0.0;
    }
    let mag = 10f64.powf(target.log10().floor());
    [1.0, 2.0, 5.0, 10.0].into_iter().map(|m| m * mag).filter(|v| *v <= target * (1.0 + 1e-9)).last().unwrap_or(mag)
}

/// A readable label for a length, moving to a smaller or larger unit where that helps.
pub fn length_label(v: f64, unit: &str) -> String {
    let ladder: [(&str, f64); 5] = [("pm", 1e-12), ("nm", 1e-9), ("µm", 1e-6), ("mm", 1e-3), ("m", 1.0)];
    let canon = crate::units::canonical(unit);
    let metres = if canon == "Å" || ladder.iter().any(|(n, _)| *n == canon) { crate::units::metres_per(canon).unwrap_or(0.0) } else { 0.0 };
    let tidy = |x: f64| {
        let r = (x * 1000.0).round() / 1000.0;
        if r.fract() == 0.0 { format!("{}", r as i64) } else { format!("{r}") }
    };
    if metres == 0.0 || canon == "Å" {
        return if canon.is_empty() { tidy(v) } else { format!("{} {canon}", tidy(v)) };
    }
    let m = v * metres;
    let (name, f) = ladder.iter().rev().find(|(_, f)| m >= *f * 0.9999).copied().unwrap_or(ladder[0]);
    format!("{} {name}", tidy(m / f))
}

fn draw_scale_bar(im: &mut RgbaImage, scale: f64, unit: &str, bar: &ScaleBar) -> Result<(), SaveError> {
    if unit.is_empty() || !(scale > 0.0) {
        return Err(SaveError::Invalid("This image has no calibration, so it can't have a scale bar".into()));
    }
    let (w, h) = (im.width, im.height);
    let length = bar.length.unwrap_or_else(|| round_length(scale * w as f64));
    let bar_px = (length / scale).round() as usize;
    if bar_px == 0 || bar_px >= w {
        return Err(SaveError::Invalid(format!("A scale bar of {length} {unit} doesn't fit this image")));
    }
    let label = length_label(length, unit);
    let px = text_px(w, h);
    let thick = (w.min(h) / 100).max(3);
    let margin = (w.min(h) / 32).max(4);
    let edge = edge_px(px);
    let (fg, bg) = match bar.colour {
        BarColour::White => ([255u8, 255, 255], [0u8, 0, 0]),
        BarColour::Black => ([0, 0, 0], [255, 255, 255]),
    };
    let (tw, th) = crate::text::measure(&label, px);
    let (text_w, text_h) = (tw.ceil() as usize, th.ceil() as usize);
    let gap = (px / 6.0).round() as usize;
    let block_w = bar_px.max(text_w);
    let block_h = text_h + gap + thick;
    if block_w + 2 * margin > w || block_h + 2 * margin > h {
        return Err(SaveError::Invalid("The image is too small for a scale bar".into()));
    }
    let left = match bar.corner {
        Corner::BottomLeft | Corner::TopLeft => margin,
        _ => w - margin - block_w,
    };
    let top = match bar.corner {
        Corner::TopLeft | Corner::TopRight => margin,
        _ => h - margin - block_h,
    };
    // The bar and its label line up at the block's outer end.
    let at_left = matches!(bar.corner, Corner::BottomLeft | Corner::TopLeft);
    let bar_x = if at_left { left } else { left + block_w - bar_px };
    let bar_y = top + text_h + gap;
    let text_x = if at_left { left } else { left + block_w - text_w };
    // The label is white on a dark picture and black on a light one, with an edge of the other.
    let light = light_box(im, text_x, top, text_w, text_h);
    let (text_fg, text_bg) = if light { ([0u8, 0, 0], [255u8, 255, 255]) } else { ([255, 255, 255], [0, 0, 0]) };

    // The bar over its edge, then the label over its own.
    let grow = edge.round().max(1.0) as isize;
    fill(im, bar_x as isize - grow, bar_y as isize - grow, bar_px as isize + 2 * grow, thick as isize + 2 * grow, bg);
    fill(im, bar_x as isize, bar_y as isize, bar_px as isize, thick as isize, fg);
    draw_text(im, &label, text_x, top, px, text_fg, text_bg, edge);
    Ok(())
}

/// The height of a picture's labels (a scale bar's, a frame's time): in proportion to the
/// picture.
fn text_px(w: usize, h: usize) -> f32 {
    (w.min(h) as f32 / 21.0).max(11.0)
}

/// How wide the edge round a label `px` tall is.
fn edge_px(px: f32) -> f32 {
    (px / 14.0).max(1.0)
}

/// `label` in a line `px` tall with its top left at (`x`, `y`), in `colour` with an edge of
/// `edge` pixels in `edge_colour`.
#[allow(clippy::too_many_arguments)]
fn draw_text(im: &mut RgbaImage, label: &str, x: usize, y: usize, px: f32, colour: [u8; 3], edge_colour: [u8; 3], edge: f32) {
    let (w, h) = (im.width, im.height);
    crate::text::draw(&mut im.rgba, w, h, x as f64, y as f64, px, label, colour, Some((edge_colour, edge)));
}

/// A short label, such as a frame's time, in a corner: the scale bar's text size and margin,
/// white with a black edge on a dark picture and black with a white edge on a light one.
pub fn draw_label(im: &mut RgbaImage, label: &str, corner: Corner) -> Result<(), SaveError> {
    let (w, h) = (im.width, im.height);
    let px = text_px(w, h);
    let margin = (w.min(h) / 32).max(4);
    let (tw, th) = crate::text::measure(label, px);
    let (text_w, text_h) = (tw.ceil() as usize, th.ceil() as usize);
    if text_w + 2 * margin > w || text_h + 2 * margin > h {
        return Err(SaveError::Invalid("The image is too small for a label".into()));
    }
    let x = match corner {
        Corner::BottomLeft | Corner::TopLeft => margin,
        _ => w - margin - text_w,
    };
    let y = match corner {
        Corner::TopLeft | Corner::TopRight => margin,
        _ => h - margin - text_h,
    };
    let (fg, bg) = if light_box(im, x, y, text_w, text_h) { ([0u8, 0, 0], [255u8, 255, 255]) } else { ([255, 255, 255], [0, 0, 0]) };
    draw_text(im, label, x, y, px, fg, bg, edge_px(px));
    Ok(())
}

/// Mean luminance over half in a box of the picture.
fn light_box(im: &RgbaImage, x: usize, y: usize, w: usize, h: usize) -> bool {
    let (x1, y1) = ((x + w).min(im.width), (y + h).min(im.height));
    let (mut sum, mut n) = (0.0f64, 0usize);
    for row in y..y1 {
        for col in x..x1 {
            let o = (row * im.width + col) * 4;
            let p = &im.rgba[o..o + 3];
            sum += (0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64) / 255.0;
            n += 1;
        }
    }
    n > 0 && sum / n as f64 > 0.5
}

fn fill(im: &mut RgbaImage, x: isize, y: isize, w: isize, h: isize, c: [u8; 3]) {
    let (iw, ih) = (im.width as isize, im.height as isize);
    let (x0, x1) = (x.max(0), (x + w).min(iw));
    let (y0, y1) = (y.max(0), (y + h).min(ih));
    for row in y0..y1 {
        for col in x0..x1 {
            let o = (row * iw + col) as usize * 4;
            im.rgba[o..o + 3].copy_from_slice(&c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_lengths_are_one_two_or_five() {
        assert_eq!(round_length(10.0), 2.0);
        assert_eq!(round_length(5.0), 1.0);
        assert_eq!(round_length(29.0), 5.0);
        assert_eq!(round_length(0.0), 0.0);
        assert_eq!(round_length(f64::INFINITY), 0.0);
        assert!((round_length(0.34) - 0.05).abs() < 1e-12);
        // A field a hair under a round number's five times still gets that number.
        assert_eq!(round_length(10.0 * (1.0 - 1e-12)), 2.0);
    }

    #[test]
    fn bar_labels_move_to_a_unit_that_suits_them() {
        assert_eq!(length_label(0.5, "nm"), "500 pm");
        assert_eq!(length_label(2000.0, "nm"), "2 µm");
        assert_eq!(length_label(20.0, "nm"), "20 nm");
        assert_eq!(length_label(5e-9, "m"), "5 nm");
        assert_eq!(length_label(0.5, "µm"), "500 nm");
        assert_eq!(length_label(5.0, "Å"), "5 Å");
        assert_eq!(length_label(0.2, "1/nm"), "0.2 1/nm");
    }

    #[test]
    fn percentiles_become_limits_as_on_screen() {
        // -200 to 800.
        let values: Vec<f32> = (0..=1000).map(|i| i as f32 - 200.0).collect();
        let o = RenderOptions { contrast: Contrast::Percentile { low: 0.0, high: 100.0 }, ..Default::default() };
        let l = o.look(&values).unwrap();
        assert_eq!((l.lo, l.hi, l.mode), (-200.0, 800.0, Mode::Plain));
        // A log scale: log10 of them, as the screen takes it.
        let l = RenderOptions { mode: Mode::Log, ..o }.look(&values).unwrap();
        assert_eq!((l.lo, l.hi), Look::log_limits(-200.0, 800.0));
        // About zero: the larger size either side.
        let l = RenderOptions { mode: Mode::Diverging, ..o }.look(&values).unwrap();
        assert_eq!((l.lo, l.hi), (-800.0, 800.0));
        // Limits given are used as they are.
        let l = RenderOptions { contrast: Contrast::Range { min: 2.0, max: 3.0 }, mode: Mode::Log, gamma: 0.5, ..o }.look(&values).unwrap();
        assert_eq!((l.lo, l.hi, l.gamma), (2.0, 3.0, 0.5));
        assert!(RenderOptions { gamma: 0.0, ..o }.look(&values).is_err());
    }

    #[test]
    fn a_picture_has_the_screen_s_colours() {
        let values: Vec<f32> = (0..64).map(|i| i as f32 * 0.37 - 3.0).chain([f32::NAN]).collect();
        let s = Signal::image("t", 5, 13, &values);
        for (colormap, mode) in [(Colormap::INFERNO, Mode::Plain), (Colormap::INFERNO, Mode::Log), (Colormap::ICEBURN, Mode::Diverging)] {
            let o = RenderOptions { colormap, mode, gamma: 0.7, contrast: Contrast::Range { min: 0.5, max: 12.0 }, ..Default::default() };
            let im = render(&s, &o).unwrap();
            let look = Look { map: colormap, lo: 0.5, hi: 12.0, gamma: 0.7, mode };
            for (p, v) in im.rgba.chunks_exact(4).zip(&values) {
                let c = look.rgb(*v);
                assert_eq!(p, [c[0], c[1], c[2], 255], "{mode:?} at {v}");
            }
        }
    }

    /// Count the black and white pixels in a box.
    fn black_white(im: &RgbaImage, x0: usize, y0: usize, x1: usize, y1: usize) -> (usize, usize) {
        let (mut b, mut w) = (0, 0);
        for y in y0..y1 {
            for x in x0..x1 {
                match &im.rgba[(y * im.width + x) * 4..][..3] {
                    [0, 0, 0] => b += 1,
                    [255, 255, 255] => w += 1,
                    _ => {}
                }
            }
        }
        (b, w)
    }

    #[test]
    fn the_scale_bar_is_black_and_its_label_stands_out() {
        let bar = ScaleBar::default();
        for (grey, label_black) in [(40u8, false), (220u8, true)] {
            let mut im = RgbaImage { width: 800, height: 600, rgba: vec![grey; 800 * 600 * 4] };
            draw_scale_bar(&mut im, 0.01, "nm", &bar).unwrap();
            let (margin, thick) = (600 / 32, 600 / 100);
            // The bar sits at the bottom left, black with a white edge.
            let bar_y = 600 - margin - thick;
            let (b, _) = black_white(&im, margin, bar_y, margin + 20, bar_y + thick);
            assert_eq!(b, 20 * thick, "grey {grey}: the bar is black");
            // The label, above the bar from its left end: text and its edge, in black and white.
            let px = text_px(800, 600);
            let top = bar_y - (px / 6.0).round() as usize - px.ceil() as usize;
            let (b, w) = black_white(&im, margin, top, margin + 60, top + px.ceil() as usize);
            assert!(b > 0 && w > 0, "grey {grey}: text and its edge");
            // Its colour is the one that stands out: black on a light picture.
            let plain = RgbaImage { width: 800, height: 600, rgba: vec![grey; 800 * 600 * 4] };
            assert_eq!(light_box(&plain, margin, top, 60, px as usize), label_black, "grey {grey}");
        }
    }
}
