//! Pictures of what the panes show, for Copy FFT, Export FFT PNG and Copy all panels. The window
//! copies what is needed into a [`Panel`]; the drawing then runs on a background thread.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fsb_engine::layers::fft_view::{Area, FftImage, POLAR_ANGLES, POLAR_RADII, Polar, angle_between, angle_deg, fringes_at, line_offsets};
use fsb_engine::{Look, Mode, fmt_len, nice_scalebar};
use eframe::egui::{Color32, Pos2, Rect, vec2};
use fsb_save::IfExists;
use fsb_save::font::{GLYPH_H, GLYPH_W, glyph};
use fsb_save::render::{RgbaImage, round_length};

use crate::App;
use crate::picture::compare::{self, Part, Which};
use crate::picture::display::Slot;
use crate::picture::fft_pane::{FftView, unit_of};
use crate::tools::marks::{CLEAR, LINE_HALF, LINES, MIN_GAP, MarkShot};
use crate::tools::measure_ui::{MeasureShot, Tool};
use crate::tools::overlays::scene::{Mark, Pen, Place, Radius};
use crate::tools::overlays::shapes::outline_colour;
use crate::picture::polar_view::{PolarView, nice_ticks, picture_size, tick_text};

/// Longer side of a picture of the FFT alone, as in the Python app.
const LONG_SIDE: usize = 1400;
/// Height of each panel in Copy all panels: the image's own pixels, within these limits.
const LEAST_HEIGHT: usize = 1000;
const MOST_HEIGHT: usize = 2048;
/// Widest Copy all panels picture.
const MOST_WIDTH: usize = 8192;
/// White gap between panels, in pixels.
const GAP: usize = 8;
/// Most samples across one output pixel when a picture is reduced.
const MOST_SAMPLES: usize = 8;
/// Threads drawing one picture.
const THREADS: usize = 4;

/// What was asked for in a right-click menu. It is carried out once the frame has been drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wanted {
    CopyFft(Which),
    ExportFft(Which),
    CopyAll,
    /// The image in the main area as on screen, with its scale bar, alone: for a slide.
    CopyImage,
}

/// Where the output's pixels fall in a picture: pixel `i` is centred on `x0 + (i + 0.5) * dx`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placing {
    pub x0: f64,
    pub y0: f64,
    pub dx: f64,
    pub dy: f64,
}

/// The value for output pixel (i, j), as the shader works it out: smooth or nearest when
/// magnified, the mean of the pixels under it when reduced. `None` is off the picture.
fn sample(d: &[f32], w: usize, h: usize, p: &Placing, i: usize, j: usize, smooth: bool) -> Option<f32> {
    let (wf, hf) = (w as f64, h as f64);
    if p.dx <= 1.0 && p.dy <= 1.0 {
        let (x, y) = (p.x0 + (i as f64 + 0.5) * p.dx, p.y0 + (j as f64 + 0.5) * p.dy);
        if x < 0.0 || y < 0.0 || x >= wf || y >= hf {
            return None;
        }
        if !smooth {
            return Some(d[y as usize * w + x as usize]);
        }
        let (cx, cy) = ((x - 0.5).clamp(0.0, wf - 1.0), (y - 0.5).clamp(0.0, hf - 1.0));
        let (ax, ay) = (cx as usize, cy as usize);
        let (bx, by) = ((ax + 1).min(w - 1), (ay + 1).min(h - 1));
        let (fx, fy) = ((cx - ax as f64) as f32, (cy - ay as f64) as f32);
        let top = d[ay * w + ax] * (1.0 - fx) + d[ay * w + bx] * fx;
        let bottom = d[by * w + ax] * (1.0 - fx) + d[by * w + bx] * fx;
        return Some(top * (1.0 - fy) + bottom * fy);
    }
    let kx = (p.dx.ceil() as usize).clamp(1, MOST_SAMPLES);
    let ky = (p.dy.ceil() as usize).clamp(1, MOST_SAMPLES);
    let (mut sum, mut n) = (0f32, 0u32);
    for b in 0..ky {
        let y = p.y0 + (j as f64 + (b as f64 + 0.5) / ky as f64) * p.dy;
        if y < 0.0 || y >= hf {
            continue;
        }
        for a in 0..kx {
            let x = p.x0 + (i as f64 + (a as f64 + 0.5) / kx as f64) * p.dx;
            if x >= 0.0 && x < wf {
                sum += d[y as usize * w + x as usize];
                n += 1;
            }
        }
    }
    (n > 0).then(|| sum / n as f32)
}

/// A picture coloured and placed, on black where it doesn't reach.
fn paint(d: &[f32], w: usize, h: usize, p: &Placing, smooth: bool, c: &Look, out_w: usize, out_h: usize) -> RgbaImage {
    let mut rgba = vec![255u8; out_w * out_h * 4];
    let rows = out_h.div_ceil(THREADS).max(1);
    std::thread::scope(|s| {
        for (k, part) in rgba.chunks_mut(rows * out_w * 4).enumerate() {
            s.spawn(move || {
                for (r, row) in part.chunks_exact_mut(out_w * 4).enumerate() {
                    for (i, o) in row.chunks_exact_mut(4).enumerate() {
                        let colour = sample(d, w, h, p, i, k * rows + r, smooth).map_or([0, 0, 0], |v| c.rgb(v));
                        o[..3].copy_from_slice(&colour);
                    }
                }
            });
        }
    });
    RgbaImage { width: out_w, height: out_h, rgba }
}

/// Drawing marks, rulers and text over a finished picture.
struct Canvas<'a> {
    im: &'a mut RgbaImage,
}

impl Canvas<'_> {
    fn blend(&mut self, x: isize, y: isize, c: [u8; 3], a: f64) {
        if x < 0 || y < 0 || x >= self.im.width as isize || y >= self.im.height as isize || a <= 0.0 {
            return;
        }
        let o = (y as usize * self.im.width + x as usize) * 4;
        for k in 0..3 {
            let v = self.im.rgba[o + k] as f64;
            self.im.rgba[o + k] = (v + (c[k] as f64 - v) * a.min(1.0)).round() as u8;
        }
    }

    fn rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, c: [u8; 3], a: f64) {
        let (ax, ay) = (x0.round().max(0.0) as isize, y0.round().max(0.0) as isize);
        let (bx, by) = (x1.round().min(self.im.width as f64) as isize, y1.round().min(self.im.height as f64) as isize);
        for y in ay..by {
            for x in ax..bx {
                self.blend(x, y, c, a);
            }
        }
    }

    /// A line with soft edges. Each pixel is touched once, so a long line costs only its length.
    fn line(&mut self, a: [f64; 2], b: [f64; 2], width: f64, c: [u8; 3], alpha: f64) {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = dx.hypot(dy);
        if len <= 0.0 {
            return;
        }
        let steep = dy.abs() > dx.abs();
        let (m0, n0, dm, dn, limit) = if steep { (a[1], a[0], dy, dx, self.im.height) } else { (a[0], a[1], dx, dy, self.im.width) };
        let (lo, hi) = (m0.min(m0 + dm).floor().max(0.0), (m0.max(m0 + dm).ceil()).min(limit as f64));
        let across = dm.abs() / len;
        let reach = ((width / 2.0 + 1.0) / across.max(0.1)).ceil() as isize;
        let mut m = lo as isize;
        while (m as f64) < hi {
            let t = ((m as f64 + 0.5 - m0) / dm).clamp(0.0, 1.0);
            let centre = n0 + t * dn;
            let first = centre.floor() as isize;
            for q in first - reach..=first + reach {
                let distance = (q as f64 + 0.5 - centre).abs() * across;
                let cover = (width / 2.0 + 0.5 - distance).clamp(0.0, 1.0) * alpha;
                if steep { self.blend(q, m, c, cover) } else { self.blend(m, q, c, cover) }
            }
            m += 1;
        }
    }

    fn circle(&mut self, centre: [f64; 2], r: f64, width: f64, c: [u8; 3]) {
        self.ring(centre, r, width, c, 1.0);
    }

    fn ring(&mut self, centre: [f64; 2], r: f64, width: f64, c: [u8; 3], alpha: f64) {
        let reach = r + width / 2.0 + 1.0;
        let (x0, x1) = ((centre[0] - reach).floor() as isize, (centre[0] + reach).ceil() as isize);
        let (y0, y1) = ((centre[1] - reach).floor() as isize, (centre[1] + reach).ceil() as isize);
        for y in y0.max(0)..y1.min(self.im.height as isize) {
            for x in x0.max(0)..x1.min(self.im.width as isize) {
                let distance = (x as f64 + 0.5 - centre[0]).hypot(y as f64 + 0.5 - centre[1]);
                self.blend(x, y, c, (width / 2.0 + 0.5 - (distance - r).abs()).clamp(0.0, 1.0) * alpha);
            }
        }
    }

    fn text(&mut self, x: f64, y: f64, size: usize, text: &str, c: [u8; 3]) {
        for (i, ch) in text.chars().enumerate() {
            let gx = x + (i * (GLYPH_W + 1) * size) as f64;
            for (col, bits) in glyph(ch).iter().enumerate() {
                for row in 0..GLYPH_H {
                    if bits >> row & 1 == 1 {
                        let (px, py) = (gx + (col * size) as f64, y + (row * size) as f64);
                        self.rect(px, py, px + size as f64, py + size as f64, c, 1.0);
                    }
                }
            }
        }
    }

    /// Text on a dark box with its top-left corner here.
    fn label(&mut self, x: f64, y: f64, size: usize, text: &str, c: [u8; 3]) {
        let (w, h) = text_size(text, size);
        let pad = LABEL_PAD * size as f64;
        self.rect(x, y, x + w + 2.0 * pad, y + h + 2.0 * pad, [0, 0, 0], 0.67);
        self.text(x + pad, y + pad, size, text, c);
    }

    /// A small picture (RGBA, not premultiplied) stretched smoothly over the rectangle from
    /// `min` to `max`, as the screen draws a texture.
    fn picture(&mut self, min: [f64; 2], max: [f64; 2], size: [usize; 2], rgba: &[u8]) {
        let [sw, sh] = size;
        if sw == 0 || sh == 0 || rgba.len() < sw * sh * 4 || max[0] <= min[0] || max[1] <= min[1] {
            return;
        }
        // The two texels either side of a place along one axis, and how far towards the second.
        let pair = |t: f64, n: usize| {
            let u = (t * n as f64 - 0.5).clamp(0.0, (n - 1) as f64);
            (u as usize, (u as usize + 1).min(n - 1), u.fract())
        };
        let (x0, x1) = (min[0].floor().max(0.0) as isize, max[0].ceil().min(self.im.width as f64) as isize);
        let (y0, y1) = (min[1].floor().max(0.0) as isize, max[1].ceil().min(self.im.height as f64) as isize);
        for y in y0..y1 {
            let ty = (y as f64 + 0.5 - min[1]) / (max[1] - min[1]);
            if !(0.0..=1.0).contains(&ty) {
                continue;
            }
            let (ja, jb, fy) = pair(ty, sh);
            for x in x0..x1 {
                let tx = (x as f64 + 0.5 - min[0]) / (max[0] - min[0]);
                if !(0.0..=1.0).contains(&tx) {
                    continue;
                }
                let (ia, ib, fx) = pair(tx, sw);
                // Colours are weighted by how solid each texel is.
                let (mut cover, mut sum) = (0.0, [0.0; 3]);
                for (i, j, weight) in [(ia, ja, (1.0 - fx) * (1.0 - fy)), (ib, ja, fx * (1.0 - fy)), (ia, jb, (1.0 - fx) * fy), (ib, jb, fx * fy)] {
                    let p = &rgba[(j * sw + i) * 4..][..4];
                    let a = weight * p[3] as f64 / 255.0;
                    cover += a;
                    for k in 0..3 {
                        sum[k] += a * p[k] as f64;
                    }
                }
                if cover > 0.0 {
                    self.blend(x, y, sum.map(|v| (v / cover).round() as u8), cover);
                }
            }
        }
    }
}

/// How far a label's box reaches past its text, in units of the text's size.
const LABEL_PAD: f64 = 3.0;
/// How solid the black or white line under an outlined line is.
const OUTLINE: f64 = 0.6;

/// A colour and how solid it is.
fn solid(c: Color32) -> ([u8; 3], f64) {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    ([r, g, b], a as f64 / 255.0)
}

/// Lines through the points with a pen, over its outline: black or white as on screen, and as
/// many pixels wider than the line as it is points wider on screen.
fn pen_lines(c: &mut Canvas, pen: &Pen, scale: f64, pts: &[[f64; 2]], closed: bool) {
    let n = pts.len();
    let count = if closed { n } else { n.saturating_sub(1) };
    let width = (pen.width as f64 * scale).max(1.0);
    if let Some(o) = pen.outline {
        for i in 0..count {
            c.line(pts[i], pts[(i + 1) % n], width + (o - pen.width) as f64, solid(outline_colour(pen.colour)).0, OUTLINE);
        }
    }
    let (colour, alpha) = solid(pen.colour);
    for i in 0..count {
        c.line(pts[i], pts[(i + 1) % n], width, colour, alpha);
    }
}

/// What the tools draw over a picture (`tools/overlays/scene.rs`), as `paint_on_screen` draws it
/// on screen. `to_out` is where a point of the picture's own coordinates falls in the output;
/// widths, text and lengths in points are multiplied by `scale`.
fn paint_on_canvas(c: &mut Canvas, to_out: &dyn Fn([f64; 2]) -> [f64; 2], scale: f64, marks: &[Mark]) {
    let apart = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]).hypot(b[1] - a[1]);
    // Output pixels per unit of the picture.
    let per_unit = apart(to_out([0.0, 0.0]), to_out([1.0, 0.0]));
    for m in marks {
        match m {
            Mark::Line { a, b, pen } => pen_lines(c, pen, scale, &[to_out(*a), to_out(*b)], false),
            Mark::Circle { centre, radius, pen } => {
                let at = to_out(*centre);
                let r = match radius {
                    Radius::Units(u) => u * per_unit,
                    Radius::Points(p) => *p as f64 * scale,
                    Radius::To(rim) => apart(at, to_out(*rim)),
                };
                let width = (pen.width as f64 * scale).max(1.0);
                if let Some(o) = pen.outline {
                    c.ring(at, r, width + (o - pen.width) as f64, solid(outline_colour(pen.colour)).0, OUTLINE);
                }
                let (colour, alpha) = solid(pen.colour);
                c.ring(at, r, width, colour, alpha);
            }
            Mark::Rect { a, b, pen } => {
                let (p, q) = (to_out(*a), to_out(*b));
                pen_lines(c, pen, scale, &[p, [q[0], p[1]], q, [p[0], q[1]]], true);
            }
            Mark::Poly { pts, closed, pen } => {
                let q: Vec<[f64; 2]> = pts.iter().map(|p| to_out(*p)).collect();
                pen_lines(c, pen, scale, &q, *closed);
            }
            Mark::Cross { at, arm, diagonal, pen } => {
                let (p, k) = (to_out(*at), *arm as f64 * scale);
                let arms = if *diagonal { [[-k, -k, k, k], [-k, k, k, -k]] } else { [[-k, 0.0, k, 0.0], [0.0, -k, 0.0, k]] };
                for d in arms {
                    pen_lines(c, pen, scale, &[[p[0] + d[0], p[1] + d[1]], [p[0] + d[2], p[1] + d[3]]], false);
                }
            }
            Mark::Text { at, anchor, text, size, colour } => {
                let p = to_out(*at);
                let size = font_size(*size as f64, scale);
                let (tw, th) = text_size(text, size);
                c.text(p[0] - tw * anchor.x().to_factor() as f64, p[1] - th * anchor.y().to_factor() as f64, size, text, solid(*colour).0);
            }
            Mark::Label { at, text, size, colour, place, frame } => {
                let p = to_out(*at);
                let size = font_size(*size as f64, scale);
                let (_, th) = text_size(text, size);
                let pad = LABEL_PAD * size as f64;
                let (x, y) = match *place {
                    Place::Above { gap, margin } => {
                        // The box's foot is as far above the point as on screen.
                        let (clear, edge) = ((gap - frame.grow[1]) as f64 * scale, margin as f64 * scale);
                        (p[0].max(edge), (p[1] - clear - th - 2.0 * pad).max(edge))
                    }
                    Place::UpRight { by } => (p[0] + by as f64 * scale - pad, p[1] - by as f64 * scale - th - pad),
                };
                c.label(x, y, size, text, solid(*colour).0);
            }
            Mark::Picture { a, b, image } => {
                let (p, q) = (to_out(*a), to_out(*b));
                c.picture([p[0].min(q[0]), p[1].min(q[1])], [p[0].max(q[0]), p[1].max(q[1])], image.size, &image.rgba);
            }
        }
    }
}

fn text_size(text: &str, size: usize) -> (f64, f64) {
    ((text.chars().count() * (GLYPH_W + 1) * size) as f64, (GLYPH_H * size) as f64)
}

/// How large marks, lines and text are drawn: one unit is a screen point on a pane 700 points
/// across, so that they stay in proportion to the picture and don't crowd a small pane's export.
fn overlay_scale(w: usize, h: usize) -> f64 {
    (w.min(h) as f64 / 700.0).max(1.0)
}

/// The size of text about as tall as 12-point text, at this overlay scale.
fn text_scale(scale: f64) -> usize {
    font_size(12.0, scale)
}

/// The size of text about as tall as text of this many points, at this overlay scale.
fn font_size(points: f64, scale: f64) -> usize {
    ((points * scale / GLYPH_H as f64).round() as usize).max(1)
}

/// A number with no trailing zeros, for a label.
fn tidy(v: f64) -> String {
    let t = format!("{v:.4}");
    t.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// The FFT's scale bar for `per_pixel` reciprocal units per output pixel across `width` pixels:
/// its length in those units, its length in pixels, and its label.
pub fn reciprocal_bar(per_pixel: f64, width: usize, calibrated: bool) -> (f64, f64, String) {
    let len = round_length(per_pixel * width as f64);
    (len, if per_pixel > 0.0 { len / per_pixel } else { 0.0 }, format!("{} {}", tidy(len), if calibrated { "1/nm" } else { "1/px" }))
}

/// A black bar with a white edge and its label above it, lined up with the bar's outer end: the
/// left end in the bottom-left corner, or the right end when `right` puts it bottom right. The
/// label is white with a black edge on a dark picture and black with a white edge on a light one,
/// judged from the pixels it covers.
fn scale_bar(c: &mut Canvas, px: f64, label: &str, scale: f64, right: bool) {
    let size = (text_scale(scale) * 3).div_ceil(2);
    let (tw, th) = text_size(label, size);
    let (w, h) = (c.im.width as f64, c.im.height as f64);
    let (margin, gap, thick, edge) = (20.0 * scale, 5.0 * scale, (6.0 * scale).max(3.0), (1.5 * scale).max(1.0));
    let left = if right { (w - margin - px).max(edge) } else { margin };
    let base = h - margin;
    c.rect(left - edge, base - thick - edge, left + px + edge, base + edge, [255, 255, 255], 1.0);
    c.rect(left, base - thick, left + px, base, [0, 0, 0], 1.0);
    let tx = if right { (left + px - tw).max(0.0) } else { left };
    let ty = base - thick - edge - gap - th;
    let (fill, outline) = if light_area(c, tx, ty, tw, th) { ([0, 0, 0], [255, 255, 255]) } else { ([255, 255, 255], [0, 0, 0]) };
    let o = size as f64;
    for (dx, dy) in [(-o, 0.0), (o, 0.0), (0.0, -o), (0.0, o), (-o, -o), (o, o), (-o, o), (o, -o)] {
        c.text(tx + dx, ty + dy, size, label, outline);
    }
    c.text(tx, ty, size, label, fill);
}

/// Whether the picture is light (mean luminance over half) in the given box.
fn light_area(c: &Canvas, x: f64, y: f64, w: f64, h: f64) -> bool {
    let (iw, ih) = (c.im.width, c.im.height);
    let (x0, y0) = (x.max(0.0) as usize, y.max(0.0) as usize);
    let (x1, y1) = (((x + w) as usize).min(iw), ((y + h) as usize).min(ih));
    let (mut sum, mut n) = (0.0f64, 0usize);
    for yy in (y0..y1).step_by(2) {
        for xx in (x0..x1).step_by(2) {
            let o = (yy * iw + xx) * 4;
            let p = &c.im.rgba[o..o + 3];
            sum += (0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64) / 255.0;
            n += 1;
        }
    }
    n > 0 && sum / n as f64 > 0.5
}

/// An image pane: part of an image, with its marks.
pub struct ImagePanel {
    pub data: Arc<Vec<f32>>,
    pub offset: usize,
    pub w: usize,
    pub h: usize,
    /// Image pixels per pixel of `data`.
    pub step: usize,
    /// The part on show, in image pixels: left, top, right, bottom.
    pub crop: [f64; 4],
    /// Screen points per image pixel.
    pub zoom: f64,
    pub colours: Look,
    pub scale: Option<(f64, String)>,
    pub nm_per_px: Option<f64>,
    pub marks: Vec<MarkShot>,
    pub across: bool,
    /// The FFT region, and whether it is the disc inside the square.
    pub region: Option<(Area, bool)>,
    pub measures: Vec<MeasureShot>,
    /// What else the tools draw over it (Strain's reference area), in image pixels.
    pub overlay: Vec<Mark>,
}

pub struct FftPanel {
    pub m: Arc<FftImage>,
    pub view: FftView,
    /// The pane's size on screen, in points.
    pub pane: [f32; 2],
    pub colours: Look,
    pub marks: Vec<MarkShot>,
    /// What the selected layer draws over it (the FFT filter's mask, Bragg's apertures), in cycles
    /// per image pixel.
    pub overlay: Vec<Mark>,
}

pub struct PolarPanel {
    pub m: Arc<FftImage>,
    pub polar: Arc<Polar>,
    pub view: PolarView,
    pub pane: [f32; 2],
    pub colours: Look,
    pub marks: Vec<MarkShot>,
}

pub enum Picture {
    Image(ImagePanel),
    Fft(FftPanel),
    Polar(PolarPanel),
}

/// One pane, ready to draw.
pub struct Panel {
    pub picture: Picture,
    /// Before, After or Residual, in a comparison.
    pub label: Option<&'static str>,
}

impl Panel {
    /// Width over height.
    fn aspect(&self) -> f64 {
        match &self.picture {
            Picture::Image(p) => ((p.crop[2] - p.crop[0]) / (p.crop[3] - p.crop[1]).max(1e-6)).max(1e-3),
            Picture::Fft(p) => (p.pane[0] / p.pane[1].max(1.0)) as f64,
            Picture::Polar(p) => (p.pane[0] / p.pane[1].max(1.0)) as f64,
        }
    }

    /// Image pixels shown down the pane, for an image.
    fn native_height(&self) -> Option<usize> {
        match &self.picture {
            Picture::Image(p) => Some((p.crop[3] - p.crop[1]).round() as usize),
            _ => None,
        }
    }

    /// Draw the pane at this size.
    pub fn draw(&self, w: usize, h: usize) -> RgbaImage {
        let mut im = match &self.picture {
            Picture::Image(p) => draw_image(p, w, h),
            Picture::Fft(p) => draw_fft(p, w, h),
            Picture::Polar(p) => draw_polar(p, w, h),
        };
        if let Some(t) = self.label {
            let scale = overlay_scale(w, h);
            Canvas { im: &mut im }.label(6.0 * scale, 6.0 * scale, text_scale(scale), t, [255, 255, 255]);
        }
        im
    }
}

/// The size of a picture with this width over height, its longer side `long` pixels.
pub fn sized(aspect: f64, long: usize) -> (usize, usize) {
    if aspect >= 1.0 {
        (long, ((long as f64 / aspect).round() as usize).max(1))
    } else {
        (((long as f64 * aspect).round() as usize).max(1), long)
    }
}

/// The picture of one FFT pane alone.
pub fn draw_one(p: &Panel) -> RgbaImage {
    let (w, h) = sized(p.aspect(), LONG_SIDE);
    p.draw(w, h)
}

/// The height of every panel in Copy all panels, and each one's width.
fn all_sizes(panels: &[Panel]) -> (usize, Vec<usize>) {
    let mut h = panels.iter().filter_map(Panel::native_height).max().map_or(LONG_SIDE, |v| v.clamp(LEAST_HEIGHT, MOST_HEIGHT));
    let total: f64 = panels.iter().map(Panel::aspect).sum();
    let room = MOST_WIDTH.saturating_sub(GAP * panels.len().saturating_sub(1)) as f64;
    if h as f64 * total > room {
        h = ((room / total).floor() as usize).max(1);
    }
    (h, panels.iter().map(|p| ((h as f64 * p.aspect()).round() as usize).max(1)).collect())
}

/// All the panels side by side, at one height, with a thin white gap.
pub fn draw_all(panels: &[Panel]) -> RgbaImage {
    let (h, widths) = all_sizes(panels);
    let w = widths.iter().sum::<usize>() + GAP * panels.len().saturating_sub(1);
    let mut rgba = vec![255u8; w * h * 4];
    let mut left = 0;
    for (p, pw) in panels.iter().zip(&widths) {
        let im = p.draw(*pw, h);
        for (y, row) in im.rgba.chunks_exact(pw * 4).enumerate() {
            let at = (y * w + left) * 4;
            rgba[at..at + row.len()].copy_from_slice(row);
        }
        left += pw + GAP;
    }
    RgbaImage { width: w, height: h, rgba }
}

/// Write a PNG through the safe route: a temporary file moved into place when complete.
pub fn write_png(path: &Path, if_exists: IfExists, im: &RgbaImage) -> Result<(PathBuf, u64), String> {
    let bytes = im.to_png().map_err(|e| e.to_string())?;
    let done = fsb_save::safe::write_atomic(path, if_exists, |f| f.write_all(&bytes).map_err(Into::into)).map_err(|e| e.to_string())?;
    let size = std::fs::metadata(&done).map_or(0, |m| m.len());
    Ok((done, size))
}

// ---------------------------------------------------------------- image

/// How a figure is finished (File › Export figure): its scale bar and the corner it is in, the
/// size of its text, a colour bar and a panel letter. The default is what copies and exports draw.
#[derive(Clone, Debug, PartialEq)]
pub struct FigureLook {
    pub bar: BarChoice,
    pub bar_right: bool,
    /// Text and marks, as a multiple of the usual size.
    pub text: f64,
    pub colour_bar: bool,
    /// "a", "b"...: drawn large at the top left. Empty for none.
    pub letter: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BarChoice {
    /// A round length about a fifth of the width.
    Auto,
    /// This length, in the image's unit.
    Length(f64),
    Off,
}

impl Default for FigureLook {
    fn default() -> Self {
        FigureLook { bar: BarChoice::Auto, bar_right: false, text: 1.0, colour_bar: false, letter: String::new() }
    }
}

fn draw_image(p: &ImagePanel, w: usize, h: usize) -> RgbaImage {
    draw_image_with(p, w, h, &FigureLook::default())
}

/// The image of a panel as a figure, `w` pixels wide.
pub fn draw_figure(p: &Panel, w: usize, look: &FigureLook) -> Result<RgbaImage, String> {
    let Picture::Image(ip) = &p.picture else { return Err("Only an image can be a figure".into()) };
    let h = ((w as f64 / p.aspect()).round() as usize).max(1);
    Ok(draw_image_with(ip, w, h, look))
}

fn draw_image_with(p: &ImagePanel, w: usize, h: usize, look: &FigureLook) -> RgbaImage {
    let step = p.step.max(1) as f64;
    let per_out = (p.crop[2] - p.crop[0]) / w as f64;
    let per_out_y = (p.crop[3] - p.crop[1]) / h as f64;
    let at = Placing { x0: p.crop[0] / step, y0: p.crop[1] / step, dx: per_out / step, dy: per_out_y / step };
    let Some(frame) = p.data.get(p.offset..p.offset + p.w * p.h) else { return RgbaImage { width: w, height: h, rgba: vec![0; w * h * 4] } };
    // A reduced copy is drawn smoothly when magnified, as on screen.
    let mut im = paint(frame, p.w, p.h, &at, p.step > 1, &p.colours, w, h);
    let out_per_px = 1.0 / per_out;
    let scale = overlay_scale(w, h);
    let mut c = Canvas { im: &mut im };
    if let Some((a, round)) = p.region {
        draw_region(&mut c, p, a, round, out_per_px, scale);
    }
    paint_on_canvas(&mut c, &|q| [(q[0] - p.crop[0]) * out_per_px, (q[1] - p.crop[1]) * out_per_px], scale, &p.overlay);
    draw_rulers(&mut c, p, frame, out_per_px, scale);
    draw_measures(&mut c, p, out_per_px, scale);
    let tscale = scale * look.text;
    if let Some((sc, unit)) = &p.scale {
        let bar = match look.bar {
            BarChoice::Auto => Some(nice_scalebar((p.crop[2] - p.crop[0]) * sc, unit)),
            BarChoice::Length(l) => Some((l, fsb_engine::fmt_len(l, unit))),
            BarChoice::Off => None,
        };
        if let Some((len, label)) = bar.filter(|b| b.0 > 0.0) {
            scale_bar(&mut c, len / sc * out_per_px, &label, tscale, look.bar_right);
        }
    }
    if look.colour_bar {
        colour_bar(&mut c, &p.colours, tscale);
    }
    if !look.letter.is_empty() {
        let size = text_scale(tscale) * 2;
        outlined(&mut c, 20.0 * tscale, 20.0 * tscale, size, &look.letter);
    }
    im
}

/// Text in white with a black edge on a dark picture, black with a white edge on a light one.
fn outlined(c: &mut Canvas, x: f64, y: f64, size: usize, text: &str) {
    let (tw, th) = text_size(text, size);
    let (fill, edge) = if light_area(c, x, y, tw, th) { ([0, 0, 0], [255, 255, 255]) } else { ([255, 255, 255], [0, 0, 0]) };
    let o = size as f64;
    for (dx, dy) in [(-o, 0.0), (o, 0.0), (0.0, -o), (0.0, o), (-o, -o), (o, o), (-o, o), (o, -o)] {
        c.text(x + dx, y + dy, size, text, edge);
    }
    c.text(x, y, size, text, fill);
}

/// A number for a colour bar's end: three significant figures, or powers of ten for very large or
/// small values.
fn short_number(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return "0".into();
    }
    if v.abs() >= 1e4 || v.abs() < 1e-2 {
        return format!("{v:.2e}");
    }
    let digits = (2 - v.abs().log10().floor() as i32).max(0) as usize;
    tidy(format!("{v:.digits$}").parse().unwrap_or(v))
}

/// The colours from black point to white point as a strip at the right edge, its two ends
/// labelled with their values.
fn colour_bar(c: &mut Canvas, col: &Look, scale: f64) {
    let (w, h) = (c.im.width as f64, c.im.height as f64);
    let (bw, bh, margin, edge) = ((14.0 * scale).max(6.0), (h * 0.4).round(), 20.0 * scale, (1.5 * scale).max(1.0));
    let (x0, y0) = (w - margin - bw, ((h - bh) / 2.0).round());
    // The value at a fraction `t` up the bar, as the picture's colouring takes it.
    let value = |t: f64| -> f64 {
        let (lo, hi) = (col.lo as f64, col.hi as f64);
        if col.mode == Mode::Diverging {
            hi * (2.0 * t - 1.0)
        } else if col.mode == Mode::Log {
            10f64.powf(lo + t * (hi - lo))
        } else {
            lo + t * (hi - lo)
        }
    };
    c.rect(x0 - edge, y0 - edge, x0 + bw + edge, y0 + bh + edge, [255, 255, 255], 1.0);
    for r in 0..bh as usize {
        let t = 1.0 - (r as f64 + 0.5) / bh;
        let k = col.rgb(value(t) as f32);
        c.rect(x0, y0 + r as f64, x0 + bw, y0 + r as f64 + 1.0, k, 1.0);
    }
    let size = text_scale(scale);
    for (t, y) in [(1.0, y0), (0.0, y0 + bh)] {
        let label = short_number(value(t));
        let (tw, th) = text_size(&label, size);
        outlined(c, x0 - 6.0 * scale - tw, y - th / 2.0, size, &label);
    }
}

/// An 8-bit RGB TIFF of a picture, written as safely as a save.
pub fn write_rgb_tiff(path: &Path, if_exists: IfExists, im: &RgbaImage) -> Result<(PathBuf, u64), String> {
    let (w, h) = (im.width as u32, im.height as u32);
    let mut rgb = Vec::with_capacity(im.rgba.len() / 4 * 3);
    for px in im.rgba.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
    }
    // Header, one directory of 10 entries, the three bit depths, then the pixels.
    const N: u32 = 10;
    let bits_at = 8 + 2 + N * 12 + 4;
    let data_at = bits_at + 6 + 2;
    let mut head = Vec::new();
    head.extend_from_slice(b"II\x2A\x00");
    head.extend_from_slice(&8u32.to_le_bytes());
    head.extend_from_slice(&(N as u16).to_le_bytes());
    let mut tag = |t: u16, ty: u16, count: u32, value: u32| {
        head.extend_from_slice(&t.to_le_bytes());
        head.extend_from_slice(&ty.to_le_bytes());
        head.extend_from_slice(&count.to_le_bytes());
        head.extend_from_slice(&value.to_le_bytes());
    };
    // SHORT values sit in the low two bytes, which is the value itself on a little-endian file.
    tag(256, 4, 1, w);
    tag(257, 4, 1, h);
    tag(258, 3, 3, bits_at);
    tag(259, 3, 1, 1);
    tag(262, 3, 1, 2);
    tag(273, 4, 1, data_at);
    tag(277, 3, 1, 3);
    tag(278, 4, 1, h);
    tag(279, 4, 1, rgb.len() as u32);
    tag(284, 3, 1, 1);
    head.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..3 {
        head.extend_from_slice(&8u16.to_le_bytes());
    }
    head.extend_from_slice(&[0, 0]);
    debug_assert_eq!(head.len() as u32, data_at);
    let done = fsb_save::safe::write_atomic(path, if_exists, |f| {
        f.write_all(&head)?;
        f.write_all(&rgb).map_err(Into::into)
    })
    .map_err(|e| e.to_string())?;
    let size = std::fs::metadata(&done).map_or(0, |m| m.len());
    Ok((done, size))
}

/// The measurements, as `measure_draw` in `tools/measure_ui.rs` draws them on screen.
fn draw_measures(c: &mut Canvas, p: &ImagePanel, out_per_px: f64, scale: f64) {
    let at = |q: [f64; 2]| [(q[0] - p.crop[0]) * out_per_px, (q[1] - p.crop[1]) * out_per_px];
    let width = (1.6 * scale).max(1.0);
    let size = text_scale(scale);
    for m in &p.measures {
        let q: Vec<[f64; 2]> = m.pts.iter().map(|v| at(*v)).collect();
        let seg = |c: &mut Canvas, a: [f64; 2], b: [f64; 2]| {
            c.line(a, b, width + 2.0, [0, 0, 0], 0.6);
            c.line(a, b, width, m.colour, 1.0);
        };
        let label_at = match m.tool {
            Tool::Distance | Tool::Profile => {
                seg(c, q[0], q[1]);
                let (dx, dy) = (q[1][0] - q[0][0], q[1][1] - q[0][1]);
                let len = dx.hypot(dy);
                if m.tool == Tool::Profile && m.width > 1 && len > 0.0 {
                    // The band averaged across.
                    let half = m.width as f64 * out_per_px / 2.0;
                    let n = [-dy / len * half, dx / len * half];
                    for s in [1.0, -1.0] {
                        c.line([q[0][0] + s * n[0], q[0][1] + s * n[1]], [q[1][0] + s * n[0], q[1][1] + s * n[1]], (0.8 * scale).max(1.0), m.colour, 0.6);
                    }
                }
                [(q[0][0] + q[1][0]) / 2.0, (q[0][1] + q[1][1]) / 2.0]
            }
            Tool::Angle => {
                seg(c, q[0], q[1]);
                seg(c, q[0], q[2]);
                let (a1, a2) = ((q[1][1] - q[0][1]).atan2(q[1][0] - q[0][0]), (q[2][1] - q[0][1]).atan2(q[2][0] - q[0][0]));
                let mut d = a2 - a1;
                while d > std::f64::consts::PI {
                    d -= std::f64::consts::TAU;
                }
                while d < -std::f64::consts::PI {
                    d += std::f64::consts::TAU;
                }
                let len = |v: [f64; 2]| (v[0] - q[0][0]).hypot(v[1] - q[0][1]);
                let r = (22.0 * scale).min(len(q[1]) * 0.5).min(len(q[2]) * 0.5).max(6.0);
                let arc: Vec<[f64; 2]> = (0..=16).map(|k| {
                    let t = a1 + d * k as f64 / 16.0;
                    [q[0][0] + r * t.cos(), q[0][1] + r * t.sin()]
                }).collect();
                for w in arc.windows(2) {
                    c.line(w[0], w[1], width, m.colour, 1.0);
                }
                let mid = a1 + d / 2.0;
                [q[0][0] + (r + 14.0 * scale) * mid.cos(), q[0][1] + (r + 14.0 * scale) * mid.sin()]
            }
            Tool::Region(k) => {
                let ring: Vec<[f64; 2]> = crate::tools::overlays::shapes::outline(k, &m.pts).iter().map(|v| at(*v)).collect();
                for i in 0..ring.len() {
                    seg(c, ring[i], ring[(i + 1) % ring.len()]);
                }
                let b = crate::tools::overlays::shapes::bounds(k, &m.pts);
                let top = at([b[0], b[1]]);
                [top[0], top[1] - 10.0 * scale]
            }
        };
        let (_, th) = text_size(&m.label, size);
        c.label(label_at[0] + 6.0 * scale, label_at[1] - th / 2.0, size, &m.label, m.colour);
    }
}

/// The FFT region, in the colour picked against the colour map, as on screen.
fn draw_region(c: &mut Canvas, p: &ImagePanel, a: Area, round: bool, out_per_px: f64, scale: f64) {
    let k = crate::filters::layer_views::contrast_colour(p.colours.map);
    let colour = [k.r(), k.g(), k.b()];
    let x0 = (a.x0 as f64 - p.crop[0]) * out_per_px;
    let y0 = (a.y0 as f64 - p.crop[1]) * out_per_px;
    let (x1, y1) = (x0 + a.w as f64 * out_per_px, y0 + a.h as f64 * out_per_px);
    let width = (1.2 * scale).max(1.0);
    let half = 3.5 * scale;
    if round {
        let (centre, r) = ([(x0 + x1) / 2.0, (y0 + y1) / 2.0], (x1 - x0) / 2.0);
        c.circle(centre, r, width + 2.0, [0, 0, 0]);
        c.circle(centre, r, width, colour);
        for q in [[centre[0], y0], [centre[0], y1], [x0, centre[1]], [x1, centre[1]]] {
            c.rect(q[0] - half, q[1] - half, q[0] + half, q[1] + half, colour, 1.0);
        }
    } else {
        for (u, v) in [([x0, y0], [x1, y0]), ([x1, y0], [x1, y1]), ([x1, y1], [x0, y1]), ([x0, y1], [x0, y0])] {
            c.line(u, v, width + 2.0, [0, 0, 0], 0.6);
            c.line(u, v, width, colour, 1.0);
        }
        for q in [[x0, y0], [x1, y0], [x0, y1], [x1, y1]] {
            c.rect(q[0] - half, q[1] - half, q[0] + half, q[1] + half, colour, 1.0);
        }
    }
    let mut text = if round { format!("{} px", a.w) } else { format!("{} x {} px", a.w, a.h) };
    if let Some(nm) = p.nm_per_px {
        text += &format!(", {}", fmt_len(a.w as f64 * nm, "nm"));
    }
    let size = text_scale(scale);
    let (_, th) = text_size(&text, size);
    c.label(x0.max(2.0), (y0 - th - 11.0 * scale).max(2.0), size, &text, [255, 255, 255]);
}

/// A point along and across a ruler, in image pixels.
fn along(c: [f64; 2], u: [f64; 2], t: f64, s: f64) -> [f64; 2] {
    [c[0] + u[0] * t - u[1] * s, c[1] + u[1] * t + u[0] * s]
}

/// Each mark's ruler, as `draw_rulers` in `tools/marks.rs` draws it on screen.
fn draw_rulers(c: &mut Canvas, p: &ImagePanel, frame: &[f32], out_per_px: f64, scale: f64) {
    let step = p.step.max(1) as f64;
    let to_out = |q: [f64; 2]| [(q[0] - p.crop[0]) * out_per_px, (q[1] - p.crop[1]) * out_per_px];
    let middle = [(p.crop[0] + p.crop[2]) / 2.0, (p.crop[1] + p.crop[3]) / 2.0];
    for k in &p.marks {
        let centre = k.at.unwrap_or(middle);
        let size = k.f[0].hypot(k.f[1]);
        if size <= 0.0 {
            continue;
        }
        let (d, u) = (1.0 / size, [k.f[0] / size, k.f[1] / size]);
        let fr = fringes_at(frame, p.w, p.h, [centre[0] / step, centre[1] / step], [k.f[0] * step, k.f[1] * step]);
        // The same test as on screen, so that the same lines are left out.
        let show_lines = d * p.zoom >= MIN_GAP as f64;
        if let (true, Some(fr)) = (show_lines, fr) {
            let tone = if fr.clarity >= CLEAR { 1.0 } else { 0.45 };
            if p.across {
                let corners = [[p.crop[0], p.crop[1]], [p.crop[2], p.crop[1]], [p.crop[0], p.crop[3]], [p.crop[2], p.crop[3]]];
                let on_u = |v: [f64; 2]| (v[0] - centre[0]) * u[0] + (v[1] - centre[1]) * u[1];
                let (lo, hi) = corners.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(on_u(*v)), b.max(on_u(*v))));
                let reach = (p.crop[2] - p.crop[0]) + (p.crop[3] - p.crop[1]);
                let first = line_offsets(fr.phase, d, 1)[0];
                let (m0, m1) = (((lo - first) / d).ceil() as i64, ((hi - first) / d).floor() as i64);
                for j in m0..=m1 {
                    let t = first + j as f64 * d;
                    c.line(to_out(along(centre, u, t, -reach)), to_out(along(centre, u, t, reach)), (0.8 * scale).max(1.0), k.colour, tone * 0.7);
                }
            }
            for t in line_offsets(fr.phase, d, LINES) {
                c.line(to_out(along(centre, u, t, -LINE_HALF * d)), to_out(along(centre, u, t, LINE_HALF * d)), (1.4 * scale).max(1.0), k.colour, tone);
            }
        }
        // The arrow along the wave's direction, always long enough to see.
        let half = (4.5 * d).max(18.0 / p.zoom);
        let (a, b) = (to_out(along(centre, u, -half, 0.0)), to_out(along(centre, u, half, 0.0)));
        let width = (1.5 * scale).max(1.0);
        c.line(a, b, width, k.colour, 1.0);
        let len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-6);
        let dir = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        let side = [-dir[1], dir[0]];
        let (back, wing) = (8.0 * scale, 4.0 * scale);
        c.line(b, [b[0] - dir[0] * back + side[0] * wing, b[1] - dir[1] * back + side[1] * wing], width, k.colour, 1.0);
        c.line(b, [b[0] - dir[0] * back - side[0] * wing, b[1] - dir[1] * back - side[1] * wing], width, k.colour, 1.0);
        let text = spacing_text(k.f, p.nm_per_px);
        let text = if fr.is_none() { format!("{text}, off the image") } else { text };
        let size_t = text_scale(scale);
        let (tw, th) = text_size(&text, size_t);
        let x = b[0] + dir[0] * 6.0 * scale - if dir[0] < 0.0 { tw + 10.0 * scale } else { 0.0 };
        let y = b[1] + dir[1] * 6.0 * scale - if dir[1] < 0.0 { th + 8.0 * scale } else { 0.0 };
        c.label(x, y, size_t, &text, k.colour);
    }
}

/// A mark's spacing and direction, in the characters the picture font has.
fn spacing_text(f: [f64; 2], nm_per_px: Option<f64>) -> String {
    let d = 1.0 / f[0].hypot(f[1]);
    match nm_per_px {
        Some(nm) => format!("{:.3} nm, {:.0} deg", d * nm, angle_deg(f)),
        None => format!("{d:.2} px, {:.0} deg", angle_deg(f)),
    }
}

// ---------------------------------------------------------------- FFT

/// Where an FFT picture falls in an output `out_w` wide, the reciprocal units per output pixel,
/// and the frequency at the output's top-left corner.
pub fn fft_placing(m: &FftImage, v: &FftView, pane: [f32; 2], out_w: usize) -> (Placing, f64, [f64; 2]) {
    let rect = Rect::from_min_size(Pos2::ZERO, vec2(pane[0], pane[1]));
    let per_out = v.per_point(rect) * pane[0] as f64 / out_w.max(1) as f64;
    let corner = v.to_g(rect, rect.min);
    let unit = unit_of(m);
    let q = m.pos_of([corner[0] / unit, corner[1] / unit]);
    let d = per_out / (m.df * m.reduce as f64 * unit);
    (Placing { x0: q[0], y0: q[1], dx: d, dy: d }, per_out, corner)
}

/// Where a spot is in the output, from the frequency at its corner and the units per pixel.
pub fn spot_on_output(g: [f64; 2], corner: [f64; 2], per_out: f64) -> [f64; 2] {
    [(g[0] - corner[0]) / per_out, (g[1] - corner[1]) / per_out]
}

fn draw_fft(p: &FftPanel, w: usize, h: usize) -> RgbaImage {
    let (at, per_out, corner) = fft_placing(&p.m, &p.view, p.pane, w);
    let picture = &p.m.picture;
    let mut im = paint(&picture.data, picture.meta.w, picture.meta.h, &at, true, &p.colours, w, h);
    let scale = overlay_scale(w, h);
    let unit = unit_of(&p.m);
    let mut c = Canvas { im: &mut im };
    paint_on_canvas(&mut c, &|f| spot_on_output([f[0] * unit, f[1] * unit], corner, per_out), scale, &p.overlay);
    for k in &p.marks {
        for sign in [1.0, -1.0] {
            c.circle(spot_on_output([sign * k.f[0] * unit, sign * k.f[1] * unit], corner, per_out), 6.0 * scale, (1.5 * scale).max(1.0), k.colour);
        }
    }
    marks_list(&mut c, &p.marks, p.m.nm_per_px, scale, false);
    let (_, px, label) = reciprocal_bar(per_out, w, p.m.nm_per_px.is_some());
    if px > 0.0 {
        scale_bar(&mut c, px, &label, scale, true);
    }
    im
}

/// The list of marked spots, at the bottom left, or the top right where the axes take the left.
fn marks_list(c: &mut Canvas, marks: &[MarkShot], nm_per_px: Option<f64>, scale: f64, top_right: bool) {
    if marks.is_empty() {
        return;
    }
    let size = text_scale(scale);
    let mut lines: Vec<(String, [u8; 3])> = marks
        .iter()
        .map(|k| {
            let g = k.f[0].hypot(k.f[1]);
            let text = match nm_per_px {
                Some(nm) => format!("{:.3} nm, {:.2} /nm, {:.1} deg", nm / g, g / nm, angle_deg(k.f)),
                None => format!("{:.2} px, {g:.4} /px, {:.1} deg", 1.0 / g, angle_deg(k.f)),
            };
            (text, k.colour)
        })
        .collect();
    if let [a, b] = marks {
        lines.push((format!("Between them: {:.1} deg", angle_between(a.f, b.f)), [255, 255, 255]));
    }
    let line_h = ((GLYPH_H + 3) * size) as f64;
    let width = lines.iter().map(|l| text_size(&l.0, size).0).fold(0.0, f64::max);
    let height = line_h * lines.len() as f64;
    let (x, y) = if top_right { ((c.im.width as f64 - width - 16.0 * scale).max(0.0), 6.0 * scale) } else { (6.0 * scale, c.im.height as f64 - height - 12.0 * scale) };
    c.rect(x, y, x + width + 10.0 * scale, y + height + 6.0 * scale, [0, 0, 0], 0.67);
    for (i, (t, col)) in lines.iter().enumerate() {
        c.text(x + 5.0 * scale, y + 3.0 * scale + i as f64 * line_h, size, t, *col);
    }
}

// ---------------------------------------------------------------- log-polar

/// Where a log-polar picture falls in an output of this size.
pub fn polar_placing(polar: &Polar, v: &PolarView, unit: f64, w: usize, h: usize) -> Placing {
    let per_degree = POLAR_ANGLES as f64 / 180.0;
    let rows = POLAR_RADII as f64 / polar.span();
    let top = (polar.r_max * unit).ln();
    Placing { x0: v.a[0] * per_degree, y0: (top - v.y[1]) * rows, dx: (v.a[1] - v.a[0]) * per_degree / w as f64, dy: (v.y[1] - v.y[0]) * rows / h as f64 }
}

fn draw_polar(p: &PolarPanel, w: usize, h: usize) -> RgbaImage {
    let unit = unit_of(&p.m);
    let at = polar_placing(&p.polar, &p.view, unit, w, h);
    let picture = &p.polar.picture;
    let mut im = paint(&picture.data, picture.meta.w, picture.meta.h, &at, true, &p.colours, w, h);
    let scale = overlay_scale(w, h);
    let v = &p.view;
    let x_of = |a: f64| (a - v.a[0]) / (v.a[1] - v.a[0]) * w as f64;
    let y_of = |y: f64| (v.y[1] - y) / (v.y[1] - v.y[0]) * h as f64;
    let mut c = Canvas { im: &mut im };
    for k in &p.marks {
        let q = [x_of(angle_deg(k.f)), y_of((k.f[0].hypot(k.f[1]) * unit).ln())];
        c.circle(q, 6.0 * scale, (1.5 * scale).max(1.0), k.colour);
    }
    marks_list(&mut c, &p.marks, p.m.nm_per_px, scale, true);
    // Its axes: a log-polar picture has no single scale, so it carries ticks instead of a bar.
    let size = text_scale(scale);
    let pad = 3.0 * size as f64;
    let tick = 6.0 * scale;
    let colour = [255, 255, 255];
    let (_, th) = text_size("0", size);
    let strip = h as f64 - tick - th - 2.0 * pad;
    let mut clear_from = 0.0;
    let mut a = (v.a[0] / 30.0).ceil() * 30.0;
    while a <= v.a[1] + 1e-6 {
        let x = x_of(a);
        c.line([x, h as f64 - tick], [x, h as f64], scale, colour, 1.0);
        let text = format!("{a:.0} deg");
        let (tw, _) = text_size(&text, size);
        let left = (x - tw / 2.0 - pad).clamp(0.0, (w as f64 - tw - 2.0 * pad).max(0.0));
        // Where the view is zoomed out or the picture is narrow, labels that would touch are left out.
        if left >= clear_from {
            c.label(left, strip, size, &text, colour);
            clear_from = left + tw + 3.0 * pad;
        }
        a += 30.0;
    }
    let per = if p.m.nm_per_px.is_some() { "/nm" } else { "/px" };
    let mut clear_to = strip - pad;
    for g in nice_ticks(v.y[0].exp(), v.y[1].exp()) {
        let y = y_of(g.ln());
        c.line([0.0, y], [tick, y], scale, colour, 1.0);
        let top = (y - th / 2.0 - pad).max(0.0);
        if top + th + 2.0 * pad <= clear_to {
            c.label(tick + 2.0, top, size, &format!("{} {per}", tick_text(g)), colour);
            clear_to = top - pad;
        }
    }
    im
}

// ---------------------------------------------------------------- from the window

/// How an image or an FFT is coloured, but for the colour map itself: one working out for the
/// screen and for export, so the two can't differ. The screen takes the map being previewed
/// for `slot`, export the one chosen.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub lo: f32,
    pub hi: f32,
    pub gamma: f32,
    pub mode: Mode,
    pub slot: Slot,
    /// A map of its own that takes the place of the slot's (Strain's outputs), leaving the
    /// slot's map as the user chose it.
    pub map: Option<fsb_engine::Colormap>,
}

impl App {
    /// The FFT's limits, for the FFT pane, the log-polar view and export.
    pub(crate) fn fft_limits(&self, levels: fsb_engine::layers::fft_view::Levels, signed: bool) -> Limits {
        let look = self.disp.fft;
        let l = look.limits();
        if signed {
            let limit = levels.limit * look.residual.limit;
            Limits { lo: -limit, hi: limit, gamma: look.residual.gamma, mode: Mode::Diverging, slot: Slot::FftResidual, map: None }
        } else if look.log {
            let s = levels.log_max - levels.log_min;
            Limits { lo: levels.log_min + l.lo * s, hi: levels.log_min + l.hi * s, gamma: l.gamma, mode: Mode::Log, slot: Slot::Fft, map: None }
        } else {
            let s = levels.max - levels.min;
            Limits { lo: levels.min + l.lo * s, hi: levels.min + l.hi * s, gamma: l.gamma, mode: Mode::Plain, slot: Slot::Fft, map: None }
        }
    }

    /// The image's limits from its statistics, for the main area and export.
    pub(crate) fn image_limits(&self, d: &crate::filters::Stats, which: Which) -> Limits {
        let look = self.disp.image;
        if which == Which::Residual {
            let limit = compare::residual_limit(&d.sorted) * look.residual.limit;
            Limits { lo: -limit, hi: limit, gamma: look.residual.gamma, mode: Mode::Diverging, slot: Slot::ImageResidual, map: None }
        } else if let fsb_engine::layers::Shading::Signed(map) = self.layers.shading_for(which) {
            // A signed result (Strain's strains and rotation): centred on zero in its own map, with
            // the residual's limit and gamma.
            let limit = compare::residual_limit(&d.sorted) * look.residual.limit;
            Limits { lo: -limit, hi: limit, gamma: look.residual.gamma, mode: Mode::Diverging, slot: Slot::ImageResidual, map: Some(map) }
        } else {
            let (lo, hi) = (d.percentile(look.lo_pct as f64), d.percentile(look.hi_pct as f64));
            if look.log {
                // log10 of the values; anything at or below a ten-thousandth of the brighter end
                // is black.
                let (lo, hi) = Look::log_limits(lo, hi);
                Limits { lo, hi, gamma: look.gamma, mode: Mode::Log, slot: Slot::Image, map: None }
            } else {
                Limits { lo, hi, gamma: look.gamma, mode: Mode::Plain, slot: Slot::Image, map: None }
            }
        }
    }

    /// The colouring export draws with.
    pub(crate) fn colours(&self, l: Limits) -> Look {
        Look { lo: l.lo, hi: l.hi, gamma: l.gamma, map: l.map.unwrap_or_else(|| self.disp.map(l.slot)), mode: l.mode }
    }

    /// The FFT's colouring, as `draw_fft` and `draw_polar` work it out.
    fn fft_colours(&self, levels: fsb_engine::layers::fft_view::Levels, signed: bool) -> Look {
        self.colours(self.fft_limits(levels, signed))
    }

    fn fft_panel(&mut self, which: Which, rect: Rect, in_main: bool) -> Result<Panel, String> {
        let waiting = which != Which::Final && !self.fft.has_target(which);
        let m = self.fft.shown_of(which).filter(|_| !waiting && self.fft.is_current(which)).ok_or(STILL_WORKING)?;
        let marks = self.marks_image().map_or_else(Vec::new, |i| self.marks.shots(i));
        let shared = which == Which::After && self.layers.cmp.shared;
        let label = panel_label(which);
        if self.fft.polar.on {
            let (m, polar) = self.fft.polar_shown(which).ok_or(STILL_WORKING)?;
            let before = if shared { self.fft.current_before().and_then(|b| b.polar()) } else { None };
            let levels = before.map_or(polar.levels, |b| b.levels);
            let colours = self.fft_colours(levels, polar.signed);
            let view = self.fft.polar.view_of(&polar, unit_of(&m));
            return Ok(Panel { picture: Picture::Polar(PolarPanel { m, polar, view, pane: picture_size(rect, in_main), colours, marks }), label });
        }
        let levels = if shared { self.fft.current_before().map_or(m.levels, |b| b.levels) } else { m.levels };
        let colours = self.fft_colours(levels, m.signed);
        let view = self.fft.view_of(&m);
        // The selected layer's mask and Bragg's apertures, which every FFT on screen has.
        let mut overlay = self.fft_mask_marks().map_or_else(Vec::new, |k| k.kept());
        overlay.extend(self.bragg_marks(rect, &m, &view, None).map_or_else(Vec::new, |k| k.kept()));
        Ok(Panel { picture: Picture::Fft(FftPanel { m, view, pane: [rect.width(), rect.height()], colours, marks, overlay }), label })
    }

    fn image_panel(&mut self, which: Which, rect: Rect, in_main: bool) -> Result<Panel, String> {
        let e = self.sel_entry().cloned().ok_or(STILL_WORKING)?;
        let raw = self.shown.clone().filter(|s| s.key == e.key && s.channel == self.channel).ok_or(STILL_WORKING)?;
        if !self.layers.settled() {
            return Err(STILL_WORKING.to_string());
        }
        let frame = self.frame.min(raw.nframes.saturating_sub(1));
        let nm = crate::filters::nm_of(&raw);
        let (image, pixels) = match self.layers.cmp.side(which) {
            Some(_) if self.layers.cmp.is_source(which) => (raw.clone(), compare::raw_pixels(&raw, frame, nm).1),
            Some(q) => {
                let image = q.full.clone().ok_or(STILL_WORKING)?;
                (image, self.layers.cmp.pixels_of(which, &raw, frame, nm).ok_or(STILL_WORKING)?.1)
            }
            None => (self.layers.base_image(&raw), self.layers.final_pixels(&raw, frame).1),
        };
        let d = self.layers.stats_for(which, &image);
        let colours = self.colours(self.image_limits(&d, which));
        // This version's own size and pixel size, which a crop, bin or rotate changes.
        let at = self.layers.frame_info(which, &raw);
        let (iw, ih) = (at.w, at.h);
        // The second half of a split across a size change follows the first, as on screen.
        let second = in_main && which == Which::After && self.parts().0.contains(&Part::Image(Which::Before));
        let view = match self.layers.split_view(self.im, &raw).filter(|_| second) {
            Some(mut v) => {
                v.apply_fit(rect, iw as f32, ih as f32);
                v
            }
            None if in_main => self.im,
            None => self.im_small,
        };
        let (a, b) = (view.to_image(rect, rect.min), view.to_image(rect, rect.max));
        let crop = [(a.x as f64).max(0.0), (a.y as f64).max(0.0), (b.x as f64).min(iw as f64), (b.y as f64).min(ih as f64)];
        if crop[2] <= crop[0] || crop[3] <= crop[1] {
            return Err("Image out of view".to_string());
        }
        // Measuring and rulers are in the result's pixels: not on a version of another size.
        let tools = crate::picture::main_view::same_frame(&at, &self.layers.frame_info(Which::Final, &raw));
        let marks = if self.marks.rulers && tools { self.marks_image().map_or_else(Vec::new, |i| self.marks.shots(i)) } else { Vec::new() };
        let region = self.region.on.then(|| (self.region.area(iw, ih, nm), self.region.round));
        let scale = at.scale.map(|s| (s, at.unit.clone()));
        let measures = if tools { self.measure_shots(&pixels, pixels.nm_per_px) } else { Default::default() };
        // Strain's reference area, which is drawn in the main area only.
        let overlay = self.gpa_reference_marks(iw, ih).filter(|_| in_main).map_or_else(Vec::new, |k| k.kept());
        let picture = ImagePanel { data: pixels.data, offset: pixels.offset, w: pixels.w, h: pixels.h, step: pixels.step, crop, zoom: view.zoom as f64, colours, scale, nm_per_px: pixels.nm_per_px, marks, across: self.marks.across, region, measures, overlay };
        Ok(Panel { picture: Picture::Image(picture), label: panel_label(which) })
    }

    pub(crate) fn panel_of(&mut self, part: Part) -> Result<Panel, String> {
        let &(_, rect, in_main) = self.drawn.iter().find(|d| d.0 == part).ok_or(STILL_WORKING)?;
        match part {
            Part::Image(w) => self.image_panel(w, rect, in_main),
            Part::Fft(w) => self.fft_panel(w, rect, in_main),
        }
    }

    /// The panes on screen in reading order: the two halves of a split, otherwise the image and
    /// then the FFT. Only those drawn this frame: with the right column or its FFT section folded
    /// (as it always is for a 4D file) the small pane isn't there, and asking for it made every
    /// copy fail with "Still working".
    fn panels_on_screen(&mut self) -> Result<Vec<Panel>, String> {
        let (parts, small) = self.parts();
        let list: Vec<Part> = order_panels(&parts, small).into_iter().filter(|p| self.drawn.iter().any(|d| d.0 == *p)).collect();
        if list.is_empty() {
            return Err("Nothing on screen to copy".to_string());
        }
        list.into_iter().map(|p| self.panel_of(p)).collect()
    }

    /// Carry out what was chosen in a right-click menu, now that the frame has been drawn.
    pub(crate) fn carry_out(&mut self, wanted: Wanted) {
        if self.save.busy() {
            return;
        }
        if !self.fft.settled() {
            self.save.say(STILL_WORKING.to_string());
            return;
        }
        let source = self.shown.as_ref().map(|s| s.path.clone()).unwrap_or_default();
        let result = match wanted {
            Wanted::CopyFft(w) | Wanted::ExportFft(w) => self.panel_of(Part::Fft(w)).map(|mut p| {
                p.label = None;
                vec![p]
            }),
            Wanted::CopyAll => self.panels_on_screen(),
            Wanted::CopyImage => match self.drawn.iter().find(|d| matches!(d.0, Part::Image(_)) && d.2).map(|d| d.0) {
                None => Err("Nothing on screen to copy".to_string()),
                Some(part) => self.panel_of(part).map(|mut p| {
                    p.label = None;
                    vec![p]
                }),
            },
        };
        match result {
            Err(text) => self.save.say(text),
            Ok(panels) => match wanted {
                Wanted::CopyFft(_) => self.start_panels(panels, None, "Copying the FFT".into(), "FFT copied"),
                Wanted::CopyAll => self.start_panels(panels, None, "Copying the panels".into(), "Panels copied"),
                Wanted::CopyImage => self.start_panels(panels, None, "Copying the image".into(), "Image copied"),
                Wanted::ExportFft(_) => self.pick_panel_path(panels, source),
            },
        }
    }
}

const STILL_WORKING: &str = "Still working";

/// What a panel is labelled with in a comparison.
fn panel_label(which: Which) -> Option<&'static str> {
    match which {
        Which::Final => None,
        Which::Before => Some("Before"),
        Which::After => Some("After"),
        Which::Residual => Some("Residual"),
    }
}

/// Which panes Copy all panels shows, left to right.
pub fn order_panels(main: &[Part], small: Part) -> Vec<Part> {
    match main {
        [left, right] => vec![*left, *right],
        [one] if matches!(one, Part::Fft(_)) && matches!(small, Part::Image(_)) => vec![small, *one],
        [one] => vec![*one, small],
        [] => vec![small],
        many => many.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsb_engine::Colormap;
    use fsb_engine::layers::Stop;
    use fsb_engine::layers::fft_view::{Padding, Pixels, Request, Window, compute};
    use crate::tools::overlays::scene::{self, LabelBox, Pic};
    use crate::tools::overlays::shapes::ShapeKind;

    fn wave_fft(nm: Option<f64>, f: [f64; 2]) -> Arc<FftImage> {
        let n = 256;
        let tau = std::f64::consts::TAU;
        let data: Vec<f32> = (0..n * n).map(|i| {
            let (x, y) = ((i % n) as f64, (i / n) as f64);
            (10.0 + (tau * (f[0] * x + f[1] * y)).cos()) as f32
        }).collect();
        let pixels = Pixels { data: Arc::new(data), offset: 0, w: n, h: n, step: 1, nm_per_px: nm };
        Arc::new(compute(&Request { pixels, area: None, window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap())
    }

    fn grey(lo: f32, hi: f32) -> Look {
        Look::plain(Colormap::GREY, lo, hi)
    }

    #[test]
    fn a_spot_is_drawn_where_its_frequency_says() {
        let nm = 0.02;
        let f = [0.125, -0.0625];
        let m = wave_fft(Some(nm), f);
        let unit = unit_of(&m);
        let view = FftView { span: 0.3 * unit, centre: [0.01 * unit, -0.02 * unit] };
        let pane = [500.0, 400.0];
        let (w, h) = sized(pane[0] as f64 / pane[1] as f64, 1000);
        assert_eq!((w, h), (1000, 800));
        let (at, per_out, corner) = fft_placing(&m, &view, pane, w);
        // Picture and marks agree: the brightest pixel away from the centre is the spot.
        let c = Look::plain(Colormap::GREY, m.levels.min, m.levels.max);
        let im = paint(&m.picture.data, m.picture.meta.w, m.picture.meta.h, &at, true, &c, w, h);
        let want = spot_on_output([f[0] * unit, f[1] * unit], corner, per_out);
        let mirror = spot_on_output([-f[0] * unit, -f[1] * unit], corner, per_out);
        let centre = spot_on_output([0.0, 0.0], corner, per_out);
        let (mut best, mut at_best) = (0u8, [0.0, 0.0]);
        for y in 0..h {
            for x in 0..w {
                let q = [x as f64 + 0.5, y as f64 + 0.5];
                if (q[0] - centre[0]).hypot(q[1] - centre[1]) < 40.0 || (q[0] - mirror[0]).hypot(q[1] - mirror[1]) < 40.0 {
                    continue;
                }
                let v = im.rgba[(y * w + x) * 4];
                if v > best {
                    (best, at_best) = (v, q);
                }
            }
        }
        assert!(best > 100, "{best}");
        let miss = (at_best[0] - want[0]).hypot(at_best[1] - want[1]);
        assert!(miss < 3.0, "the spot is {miss} output pixels from where its frequency says");
    }

    #[test]
    fn the_fft_scale_bar_is_calibrated() {
        let m = wave_fft(Some(0.05), [0.1, 0.0]);
        let unit = unit_of(&m);
        let view = FftView { span: 0.2 * unit, centre: [0.0, 0.0] };
        let pane = [600.0, 300.0];
        let (w, _) = sized(2.0, 1200);
        let (_, per_out, corner) = fft_placing(&m, &view, pane, w);
        // The pane's shorter side is 300 points, so its half reaches the span.
        assert!((per_out * 150.0 * (w as f64 / 600.0) - view.span).abs() < 1e-9);
        assert!((corner[0] + per_out * 600.0).abs() < 1e-3 && (corner[1] + per_out * 300.0).abs() < 1e-3);
        let (len, px, label) = reciprocal_bar(per_out, w, true);
        assert!((px * per_out - len).abs() < 1e-9, "the bar is the length it says");
        assert!(px <= w as f64 / 5.0 + 1e-6);
        assert_eq!(label, format!("{} 1/nm", tidy(len)));
        let (_, _, plain) = reciprocal_bar(0.001, 1000, false);
        assert_eq!(plain, "0.2 1/px");
    }

    #[test]
    fn the_log_polar_picture_is_placed_by_angle_and_log_g() {
        let m = wave_fft(Some(0.05), [0.1, -0.05]);
        let worker = fsb_engine::layers::fft_view::FftWorker::new(Some(1), Box::new(|| {}));
        worker.want_polar(vec![m.clone()]);
        let t = std::time::Instant::now();
        while m.polar().is_none() && t.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let polar = m.polar().expect("log-polar form");
        let unit = unit_of(&m);
        let top = (polar.r_max * unit).ln();
        let bottom = (polar.r_min * unit).ln();
        let whole = PolarView { a: [0.0, 180.0], y: [bottom, top] };
        let p = polar_placing(&polar, &whole, unit, 720, 512);
        assert!(p.x0.abs() < 1e-9 && p.y0.abs() < 1e-9);
        assert!((p.dx - 1.0).abs() < 1e-9 && (p.dy - 1.0).abs() < 1e-9);
        // A part of it: 30 to 60 degrees over the upper half of the rows.
        let middle = (top + bottom) / 2.0;
        let part = polar_placing(&polar, &PolarView { a: [30.0, 60.0], y: [middle, top] }, unit, 360, 256);
        assert!((part.x0 - 120.0).abs() < 1e-9 && part.y0.abs() < 1e-9);
        assert!((part.dx - 120.0 / 360.0).abs() < 1e-9 && (part.dy - 1.0).abs() < 1e-9);
    }

    fn image_panel_of(w: usize, h: usize, crop: [f64; 4]) -> Panel {
        let data: Vec<f32> = (0..w * h).map(|i| (i % w) as f32).collect();
        Panel {
            picture: Picture::Image(ImagePanel {
                data: Arc::new(data),
                offset: 0,
                w,
                h,
                step: 1,
                crop,
                zoom: 1.0,
                colours: grey(0.0, (w - 1) as f32),
                scale: None,
                nm_per_px: None,
                marks: Vec::new(),
                across: false,
                region: None,
                measures: Vec::new(),
                overlay: Vec::new(),
            }),
            label: None,
        }
    }

    #[test]
    fn a_figure_is_the_width_asked_with_its_letter_colour_bar_and_bar() {
        let mut p = image_panel_of(400, 200, [0.0, 0.0, 400.0, 200.0]);
        if let Picture::Image(ip) = &mut p.picture {
            ip.scale = Some((0.1, "nm".into()));
        }
        let plain = draw_figure(&p, 1000, &FigureLook { bar: BarChoice::Off, ..Default::default() }).unwrap();
        assert_eq!((plain.width, plain.height), (1000, 500));
        let full = draw_figure(&p, 1000, &FigureLook { bar: BarChoice::Length(10.0), colour_bar: true, letter: "a".into(), ..Default::default() }).unwrap();
        let differs = |x0: usize, x1: usize, y0: usize, y1: usize| (y0..y1).any(|y| (x0..x1).any(|x| plain.rgba[(y * 1000 + x) * 4..][..3] != full.rgba[(y * 1000 + x) * 4..][..3]));
        assert!(differs(0, 120, 0, 120), "the letter, top left");
        assert!(differs(900, 1000, 150, 350), "the colour bar, right");
        assert!(differs(0, 500, 400, 500), "the scale bar, bottom left");
        // 10 nm at 0.1 nm a pixel is 100 image pixels, 250 output pixels.
        let row = 500 - 25;
        let black: Vec<usize> = (0..1000).filter(|&x| full.rgba[(row * 1000 + x) * 4..][..3] == [0, 0, 0]).collect();
        assert!((black.len() as i64 - 250).abs() <= 4, "{} px", black.len());
    }

    #[test]
    fn an_rgb_tiff_of_a_figure_reads_back() {
        let p = image_panel_of(64, 32, [0.0, 0.0, 64.0, 32.0]);
        let im = draw_figure(&p, 300, &FigureLook::default()).unwrap();
        let path = std::env::temp_dir().join(format!("fsb_figure_{}.tif", std::process::id()));
        let (done, bytes) = write_rgb_tiff(&path, IfExists::Replace, &im).unwrap();
        assert_eq!(bytes as usize, 8 + 2 + 10 * 12 + 4 + 8 + 300 * 150 * 3);
        let back = fsb_engine::reader::open(&done, 0);
        let _ = std::fs::remove_file(&done);
        let back = back.unwrap();
        assert_eq!((back.w, back.h), (300, 150));
    }

    #[test]
    fn panels_sit_side_by_side_at_one_height() {
        let (a, b) = (image_panel_of(1200, 800, [0.0, 0.0, 1200.0, 800.0]), image_panel_of(600, 600, [0.0, 0.0, 600.0, 600.0]));
        let im = draw_all(&[a, b]);
        assert_eq!(im.height, 1000, "a shorter image is drawn at the smallest panel height");
        assert_eq!(im.width, 1500 + GAP + 1000);
        // The gap is white, and the panels don't overlap it.
        let at = |x: usize, y: usize| im.rgba[(y * im.width + x) * 4];
        assert_eq!((at(1500, 5), at(1500 + GAP - 1, 5)), (255, 255));
    }

    #[test]
    fn measurements_are_drawn_where_they_are_on_the_image() {
        // A grey ramp, 200 px wide shown at 200 output pixels, with a red line along row 100.
        let mut p = image_panel_of(200, 200, [0.0, 0.0, 200.0, 200.0]);
        if let Picture::Image(ip) = &mut p.picture {
            ip.measures = vec![MeasureShot { tool: Tool::Distance, pts: vec![[20.0, 100.0], [180.0, 100.0]], colour: [255, 0, 0], label: "1  2.000 nm · 0.0°".into(), width: 1 }];
        }
        let im = p.draw(200, 200);
        let px = |x: usize, y: usize| im.rgba[(y * 200 + x) * 4..(y * 200 + x) * 4 + 3].to_vec();
        // On the line it is red; well above it the ramp is grey.
        let on = px(60, 100);
        assert!(on[0] > 200 && on[1] < 60 && on[2] < 60, "{on:?}");
        let off = px(60, 40);
        assert_eq!(off[0], off[1]);
    }

    /// An FFT pane 400 points square shown at 800 pixels, 0.001 cycles per image pixel to the
    /// pixel with zero frequency in the middle, with these marks over it.
    fn fft_panel_of(overlay: Vec<Mark>) -> Panel {
        let m = wave_fft(Some(0.02), [0.1, 0.0]);
        let view = FftView { span: 0.4 * unit_of(&m), centre: [0.0, 0.0] };
        let colours = Look::plain(Colormap::GREY, m.levels.min, m.levels.max);
        Panel { picture: Picture::Fft(FftPanel { m, view, pane: [400.0, 400.0], colours, marks: Vec::new(), overlay }), label: None }
    }

    fn pixel(im: &RgbaImage, x: usize, y: usize) -> [i32; 3] {
        let p = &im.rgba[(y * im.width + x) * 4..][..3];
        [p[0] as i32, p[1] as i32, p[2] as i32]
    }

    const RED: Color32 = Color32::from_rgb(255, 0, 0);

    #[test]
    fn a_bragg_aperture_is_drawn_where_its_frequency_says() {
        // An aperture of radius 0.05 at (0.2, -0.1) cycles per pixel, with its soft edge at 0.075.
        let (f, r) = ([0.2, -0.1], 0.05);
        let mut marks = scene::shape(ShapeKind::Circle, &[f, [f[0] + r, f[1]]], RED, 1.4, false);
        marks.push(Mark::Circle { centre: f, radius: Radius::Units(r * 1.5), pen: Pen::plain(1.0, RED.gamma_multiply(0.45)) });
        let (im, bare) = (fft_panel_of(marks).draw(800, 800), fft_panel_of(Vec::new()).draw(800, 800));
        let red = |x: usize, y: usize| {
            let p = pixel(&im, x, y);
            p[0] > p[1] + 60 && p[0] > p[2] + 60
        };
        // Its centre is 200 pixels right of the middle and 100 above; its rim 50 pixels out.
        assert!(red(600, 300), "the centre's cross: {:?}", pixel(&im, 600, 300));
        for (x, y) in [(650, 300), (550, 300), (600, 250), (600, 350)] {
            assert!(red(x, y), "the rim at {x}, {y}: {:?}", pixel(&im, x, y));
        }
        // The soft edge is fainter, 75 pixels out.
        let (soft, rim) = (pixel(&im, 675, 300)[0], pixel(&im, 650, 300)[0]);
        assert!(soft > pixel(&bare, 675, 300)[0] + 30 && soft < rim - 60, "{soft} and {rim}");
        // Nothing between them, nor at the mirror spot, which is an aperture of its own.
        for (x, y) in [(625, 310), (660, 300), (200, 500)] {
            assert_eq!(pixel(&im, x, y), pixel(&bare, x, y), "{x}, {y}");
        }
    }

    #[test]
    fn the_fft_mask_and_its_rings_are_drawn_over_the_fft() {
        // A mask two pixels wide over half a cycle per pixel either side of zero: blue on the
        // left, clear on the right. A ring at 0.2 cycles per pixel.
        let orange = Color32::from_rgb(255, 170, 40);
        let image = Pic { texture: eframe::egui::TextureId::Managed(0), size: [2, 1], rgba: Arc::new(vec![0, 0, 255, 255, 0, 0, 0, 0]) };
        let marks = vec![Mark::Picture { a: [-0.5, -0.5], b: [0.5, 0.5], image }, Mark::Circle { centre: [0.0, 0.0], radius: Radius::Units(0.2), pen: Pen::plain(1.2, orange) }];
        let (im, bare) = (fft_panel_of(marks).draw(800, 800), fft_panel_of(Vec::new()).draw(800, 800));
        // 0.3 cycles per pixel left of the middle it is the mask's blue; as far right, the FFT.
        assert_eq!(pixel(&im, 100, 300), [0, 0, 255]);
        assert_eq!(pixel(&im, 100, 790), [0, 0, 255], "it reaches the edge of the picture");
        assert_eq!(pixel(&im, 700, 300), pixel(&bare, 700, 300));
        // The ring is over the mask, 200 pixels from the middle.
        for (x, y) in [(600, 400), (200, 400), (400, 200), (400, 600)] {
            let p = pixel(&im, x, y);
            assert!(p[0] > 150 && p[1] > 100, "the ring at {x}, {y}: {p:?}");
        }
    }

    #[test]
    fn the_reference_area_is_drawn_where_it_is_on_the_image() {
        // 200 px shown at 400 output pixels: the area from (40, 60) to (160, 140), named above
        // its top-left corner.
        let mut p = image_panel_of(200, 200, [0.0, 0.0, 200.0, 200.0]);
        if let Picture::Image(ip) = &mut p.picture {
            ip.overlay = scene::shape(ShapeKind::Rect, &[[160.0, 140.0], [40.0, 60.0]], RED, 1.4, false);
            let frame = LabelBox { inset: [3.0, 1.0], grow: [6.0, 3.0], rounding: 2.0, shade: 170 };
            ip.overlay.push(Mark::Label { at: [40.0, 60.0], text: "Reference".into(), size: 11.5, colour: Color32::WHITE, place: Place::Above { gap: 5.0, margin: 2.0 }, frame });
        }
        let (im, bare) = (p.draw(400, 400), image_panel_of(200, 200, [0.0, 0.0, 200.0, 200.0]).draw(400, 400));
        // The middle of each edge is red; inside and outside the area the image is untouched.
        for (x, y) in [(200, 120), (200, 280), (80, 200), (320, 200)] {
            let q = pixel(&im, x, y);
            assert!(q[0] > q[1] + 100, "the edge at {x}, {y}: {q:?}");
        }
        for (x, y) in [(200, 200), (90, 130), (360, 200), (200, 40)] {
            assert_eq!(pixel(&im, x, y), pixel(&bare, x, y), "{x}, {y}");
        }
        // The name's dark box starts at the area's left edge and ends just above it, with white
        // text in it.
        assert!(pixel(&im, 82, 110)[0] < pixel(&bare, 82, 110)[0] / 2, "{:?}", pixel(&im, 82, 110));
        assert_eq!(pixel(&im, 78, 110), pixel(&bare, 78, 110));
        assert!((80..140).any(|x| (104..118).any(|y| pixel(&im, x, y) == [255, 255, 255])));
        // An area against the top-left corner keeps its name inside the picture.
        let mut p = image_panel_of(200, 200, [0.0, 0.0, 200.0, 200.0]);
        if let Picture::Image(ip) = &mut p.picture {
            let frame = LabelBox { inset: [3.0, 1.0], grow: [6.0, 3.0], rounding: 2.0, shade: 170 };
            ip.overlay = vec![Mark::Label { at: [0.0, 0.0], text: "Reference".into(), size: 11.5, colour: Color32::WHITE, place: Place::Above { gap: 5.0, margin: 2.0 }, frame }];
        }
        let im = p.draw(400, 400);
        assert!((2..62).any(|x| (2..16).any(|y| pixel(&im, x, y) == [255, 255, 255])));
    }

    #[test]
    fn every_kind_of_mark_shows_in_a_picture() {
        let bare = image_panel_of(100, 100, [0.0, 0.0, 100.0, 100.0]).draw(200, 200);
        let (a, b) = ([20.0, 30.0], [70.0, 60.0]);
        let frame = LabelBox { inset: [3.0, 1.0], grow: [6.0, 2.0], rounding: 3.0, shade: 160 };
        let marks = [
            Mark::Line { a, b, pen: Pen::outlined(1.6, RED) },
            Mark::Rect { a, b, pen: Pen::plain(1.0, RED.gamma_multiply(0.45)) },
            Mark::Poly { pts: vec![a, b, [20.0, 60.0]], closed: false, pen: Pen::outlined(1.4, RED) },
            Mark::Circle { centre: a, radius: Radius::Points(6.0), pen: Pen::plain(1.4, RED) },
            Mark::Cross { at: b, arm: 6.0, diagonal: true, pen: Pen { width: 1.2, colour: RED, outline: Some(2.4) } },
            Mark::Text { at: b, anchor: eframe::egui::Align2::RIGHT_BOTTOM, text: "12 px".into(), size: 12.0, colour: RED },
            Mark::Label { at: a, text: "0.21 nm".into(), size: 11.5, colour: Color32::WHITE, place: Place::UpRight { by: 12.0 }, frame },
        ];
        for m in marks {
            let mut p = image_panel_of(100, 100, [0.0, 0.0, 100.0, 100.0]);
            if let Picture::Image(ip) = &mut p.picture {
                ip.overlay = vec![m.clone()];
            }
            let im = p.draw(200, 200);
            assert!(im.rgba != bare.rgba, "{m:?}");
            // Nothing is drawn far from it: the bottom-left corner is the image's own.
            assert_eq!(pixel(&im, 10, 190), pixel(&bare, 10, 190), "{m:?}");
        }
        // Text ends at its point when anchored by its bottom-right corner.
        let mut p = image_panel_of(100, 100, [0.0, 0.0, 100.0, 100.0]);
        if let Picture::Image(ip) = &mut p.picture {
            ip.overlay = vec![Mark::Text { at: b, anchor: eframe::egui::Align2::RIGHT_BOTTOM, text: "12 px".into(), size: 12.0, colour: RED }];
        }
        let im = p.draw(200, 200);
        let changed = |x0: usize, x1: usize, y0: usize, y1: usize| (y0..y1).any(|y| (x0..x1).any(|x| pixel(&im, x, y) != pixel(&bare, x, y)));
        assert!(changed(100, 140, 100, 120) && !changed(141, 200, 0, 200) && !changed(0, 200, 121, 200));
    }

    #[test]
    fn a_crop_shows_only_that_part() {
        let p = image_panel_of(100, 50, [50.0, 0.0, 100.0, 50.0]);
        let im = p.draw(50, 50);
        // Nearest pixel: the left edge of the output is column 50 of the image.
        let c = 50.0 / 99.0 * 255.0;
        assert!((im.rgba[0] as f32 - c).abs() <= 1.5, "{}", im.rgba[0]);
        assert_eq!(im.rgba[49 * 4], 255);
    }

    #[test]
    fn copy_all_shows_the_image_then_the_fft_or_the_two_halves() {
        use Part::{Fft, Image};
        let f = Which::Final;
        assert_eq!(order_panels(&[Image(f)], Fft(f)), vec![Image(f), Fft(f)]);
        assert_eq!(order_panels(&[Fft(f)], Image(f)), vec![Image(f), Fft(f)], "the same order when swapped");
        let (b, a) = (Which::Before, Which::After);
        assert_eq!(order_panels(&[Image(b), Image(a)], Fft(a)), vec![Image(b), Image(a)]);
        assert_eq!(order_panels(&[Fft(b), Fft(a)], Image(a)), vec![Fft(b), Fft(a)]);
    }

    #[test]
    fn a_png_never_replaces_a_file_unless_told_to() {
        let dir = std::env::temp_dir().join(format!("stem_panel_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fft.png");
        let one = RgbaImage { width: 2, height: 1, rgba: vec![10, 10, 10, 255, 20, 20, 20, 255] };
        let two = RgbaImage { width: 1, height: 1, rgba: vec![200, 0, 0, 255] };
        let (done, bytes) = write_png(&path, IfExists::Refuse, &one).unwrap();
        assert_eq!(done, path);
        assert_eq!(bytes, std::fs::metadata(&path).unwrap().len());
        let before = std::fs::read(&path).unwrap();
        assert!(write_png(&path, IfExists::Refuse, &two).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before, "a refused save leaves the file as it was");
        write_png(&path, IfExists::Replace, &two).unwrap();
        assert_ne!(std::fs::read(&path).unwrap(), before);
        // Nothing temporary is left beside it.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
