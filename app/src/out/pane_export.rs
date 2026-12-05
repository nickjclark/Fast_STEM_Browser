//! Pictures of what the panes show, for Copy FFT, Export FFT PNG and Copy all panels. The window
//! copies what is needed into a [`Panel`]; the drawing then runs on a background thread.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fsb_engine::filters::fft_view::{FftImage, POLAR_ANGLES, POLAR_RADII, Polar, angle_deg};
use fsb_engine::{Look, Mode, nice_scalebar};
use eframe::egui::{Color32, Pos2, Rect, vec2};
use fsb_save::IfExists;
use fsb_save::render::{RgbaImage, round_length};

use crate::picture::compare::{Part, Which};
use crate::picture::display::Slot;
use crate::picture::fft_pane::{FftView, unit_of};
use crate::tools::measure_ui::{MeasureShot, shot_marks};
use crate::tools::overlays::scene::{Corner, Mark, Pen, Place, Radius};
use crate::tools::overlays::shapes::outline_colour;
use crate::picture::polar_view::{PolarView, nice_ticks, tick_text};

/// The height of a line of text in a picture of a pane, in pixels at size 1: text sizes come in
/// steps of it.
const GLYPH_H: usize = 8;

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

/// A colour picture placed: each pixel as it is when magnified, the mean of those under it when
/// reduced, on black where it doesn't reach.
fn paint_colour(c: &fsb_engine::graph::Rgba, p: &Placing, out_w: usize, out_h: usize) -> RgbaImage {
    let mut rgba = vec![255u8; out_w * out_h * 4];
    let (kx, ky) = ((p.dx.ceil() as usize).clamp(1, MOST_SAMPLES), (p.dy.ceil() as usize).clamp(1, MOST_SAMPLES));
    for j in 0..out_h {
        for i in 0..out_w {
            let (mut sum, mut n) = ([0u32; 3], 0u32);
            for b in 0..ky {
                let y = p.y0 + (j as f64 + (b as f64 + 0.5) / ky as f64) * p.dy;
                for a in 0..kx {
                    let x = p.x0 + (i as f64 + (a as f64 + 0.5) / kx as f64) * p.dx;
                    if x >= 0.0 && y >= 0.0 {
                        if let Some(q) = c.rgb_at(x as usize, y as usize) {
                            (0..3).for_each(|m| sum[m] += q[m] as u32);
                            n += 1;
                        }
                    }
                }
            }
            let o = &mut rgba[(j * out_w + i) * 4..][..3];
            for m in 0..3 {
                o[m] = if n > 0 { ((sum[m] + n / 2) / n) as u8 } else { 0 };
            }
        }
    }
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

    fn disc(&mut self, centre: [f64; 2], r: f64, c: [u8; 3], alpha: f64) {
        let (x0, x1) = ((centre[0] - r - 1.0).floor() as isize, (centre[0] + r + 1.0).ceil() as isize);
        let (y0, y1) = ((centre[1] - r - 1.0).floor() as isize, (centre[1] + r + 1.0).ceil() as isize);
        for y in y0.max(0)..y1.min(self.im.height as isize) {
            for x in x0.max(0)..x1.min(self.im.width as isize) {
                let distance = (x as f64 + 0.5 - centre[0]).hypot(y as f64 + 0.5 - centre[1]);
                self.blend(x, y, c, (r + 0.5 - distance).clamp(0.0, 1.0) * alpha);
            }
        }
    }

    /// Text of size `size` (`text_px`) with its top left here, from the window's font.
    fn text(&mut self, x: f64, y: f64, size: usize, text: &str, c: [u8; 3]) {
        let (w, h) = (self.im.width, self.im.height);
        fsb_save::text::draw(&mut self.im.rgba, w, h, x, y, text_px(size), text, c, None);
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

/// Lines through the points with a pen, over its outline: in its colour on screen, and as many
/// pixels wider than the line as it is points wider on screen.
fn pen_lines(c: &mut Canvas, pen: &Pen, scale: f64, pts: &[[f64; 2]], closed: bool) {
    let n = pts.len();
    let count = if closed { n } else { n.saturating_sub(1) };
    let width = (pen.width as f64 * scale).max(1.0);
    if let Some((o, under)) = pen.outline {
        for i in 0..count {
            c.line(pts[i], pts[(i + 1) % n], width + (o - pen.width) as f64, solid(under).0, OUTLINE);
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
                if let Some((o, under)) = pen.outline {
                    c.ring(at, r, width + (o - pen.width) as f64, solid(under).0, OUTLINE);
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
                let (tw, th) = text_size(text, size);
                let pad = LABEL_PAD * size as f64;
                let (x, y) = match *place {
                    Place::Above { gap, margin } => {
                        // The box's foot is as far above the point as on screen.
                        let (clear, edge) = ((gap - frame.grow[1]) as f64 * scale, margin as f64 * scale);
                        (p[0].max(edge), (p[1] - clear - th - 2.0 * pad).max(edge))
                    }
                    Place::UpRight { by } => (p[0] + by as f64 * scale - pad, p[1] - by as f64 * scale - th - pad),
                    Place::Right { by } => (p[0] + by as f64 * scale, p[1] - th / 2.0),
                    Place::Ahead { from, by, back } => {
                        let o = to_out(from);
                        let len = apart(o, p).max(1e-6);
                        let dir = [(p[0] - o[0]) / len, (p[1] - o[1]) / len];
                        // On the other side, the box passes that place by as much as on screen.
                        let past = |k: usize, long: f64| if dir[k] < 0.0 { long + 2.0 * pad - (frame.grow[k] - back[k]) as f64 * scale } else { 0.0 };
                        (p[0] + dir[0] * by as f64 * scale - past(0, tw), p[1] + dir[1] * by as f64 * scale - past(1, th))
                    }
                };
                c.label(x, y, size, text, solid(*colour).0);
            }
            Mark::Picture { a, b, image } => {
                let (p, q) = (to_out(*a), to_out(*b));
                c.picture([p[0].min(q[0]), p[1].min(q[1])], [p[0].max(q[0]), p[1].max(q[1])], image.size, &image.rgba);
            }
            Mark::Arrow { a, b, head, pen } => {
                let (a, b) = (to_out(*a), to_out(*b));
                pen_lines(c, pen, scale, &[a, b], false);
                let len = apart(a, b).max(1e-6);
                let dir = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
                let (back, wing) = (head[0] as f64 * scale, head[1] as f64 * scale);
                for side in [1.0, -1.0] {
                    pen_lines(c, pen, scale, &[b, [b[0] - dir[0] * back - side * dir[1] * wing, b[1] - dir[1] * back + side * dir[0] * wing]], false);
                }
            }
            Mark::List { lines, size, corner } => {
                let size = font_size(*size as f64, scale);
                let line_h = ((GLYPH_H + 3) * size) as f64;
                let width = lines.iter().map(|l| text_size(&l.0, size).0).fold(0.0, f64::max);
                let height = line_h * lines.len() as f64;
                let (x, y) = match corner {
                    Corner::BottomLeft => (6.0 * scale, c.im.height as f64 - height - 12.0 * scale),
                    Corner::TopRight => ((c.im.width as f64 - width - 16.0 * scale).max(0.0), 6.0 * scale),
                };
                c.rect(x, y, x + width + 10.0 * scale, y + height + 6.0 * scale, [0, 0, 0], 0.67);
                for (i, (t, colour)) in lines.iter().enumerate() {
                    c.text(x + 5.0 * scale, y + 3.0 * scale + i as f64 * line_h, size, t, solid(*colour).0);
                }
            }
            Mark::Dot { at, radius, colour } => {
                let (p, r) = (to_out(*at), *radius as f64 * scale);
                let (rgb, alpha) = solid(*colour);
                c.disc(p, r, rgb, alpha);
                c.ring(p, r, scale.max(1.0), [0, 0, 0], 1.0);
            }
            Mark::Handle { between, colour } => {
                let (p, q) = (to_out(between[0]), to_out(between[1]));
                let (x, y) = ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0);
                for (half, (colour, alpha)) in [(4.0 * scale, (solid(outline_colour(*colour)).0, OUTLINE)), (3.0 * scale, solid(*colour))] {
                    c.rect(x - half, y - half, x + half, y + half, colour, alpha);
                }
            }
        }
    }
}

fn text_size(text: &str, size: usize) -> (f64, f64) {
    let (w, h) = fsb_save::text::measure(text, text_px(size));
    (w.ceil() as f64, h.ceil() as f64)
}

/// The height of a line of text of size `size`: sizes come in the old bitmap font's steps of
/// `GLYPH_H` pixels, a quarter larger so the smooth letters are as large as its blocks were.
fn text_px(size: usize) -> f32 {
    (GLYPH_H * size) as f32 * 1.25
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
    pub colours: Look,
    /// A colour result (an Overlay's): drawn from its own bytes, not through `colours`.
    pub colour: Option<Arc<fsb_engine::graph::Rgba>>,
    pub scale: Option<(f64, String)>,
    pub measures: Vec<MeasureShot>,
    /// What else the tools draw over it (the FFT region, Strain's reference area, the rulers),
    /// in image pixels.
    pub overlay: Vec<Mark>,
}

pub struct FftPanel {
    pub m: Arc<FftImage>,
    pub view: FftView,
    /// The pane's size on screen, in points.
    pub pane: [f32; 2],
    pub colours: Look,
    /// What is drawn over it (the FFT filter's mask, Bragg's apertures, the marked spots), in
    /// cycles per image pixel.
    pub overlay: Vec<Mark>,
}

pub struct PolarPanel {
    pub m: Arc<FftImage>,
    pub polar: Arc<Polar>,
    pub view: PolarView,
    pub pane: [f32; 2],
    pub colours: Look,
    /// The marked spots, in cycles per image pixel.
    pub overlay: Vec<Mark>,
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

/// The scale bar's length and label: a length set by hand is labelled as the automatic one is.
fn bar_of(choice: BarChoice, field: f64, unit: &str) -> Option<(f64, String)> {
    match choice {
        BarChoice::Auto => Some(nice_scalebar(field, unit)),
        BarChoice::Length(l) => Some((l, fsb_save::render::length_label(l, unit))),
        BarChoice::Off => None,
    }
}

fn draw_image_with(p: &ImagePanel, w: usize, h: usize, look: &FigureLook) -> RgbaImage {
    let step = p.step.max(1) as f64;
    let per_out = (p.crop[2] - p.crop[0]) / w as f64;
    let per_out_y = (p.crop[3] - p.crop[1]) / h as f64;
    let at = Placing { x0: p.crop[0] / step, y0: p.crop[1] / step, dx: per_out / step, dy: per_out_y / step };
    let mut im = if let Some(c) = &p.colour {
        paint_colour(c, &Placing { x0: p.crop[0], y0: p.crop[1], dx: per_out, dy: per_out_y }, w, h)
    } else {
        let Some(frame) = p.data.get(p.offset..p.offset + p.w * p.h) else { return RgbaImage { width: w, height: h, rgba: vec![0; w * h * 4] } };
        // A reduced copy is drawn smoothly when magnified, as on screen.
        paint(frame, p.w, p.h, &at, p.step > 1, &p.colours, w, h)
    };
    let out_per_px = 1.0 / per_out;
    let scale = overlay_scale(w, h);
    let mut c = Canvas { im: &mut im };
    paint_on_canvas(&mut c, &|q| [(q[0] - p.crop[0]) * out_per_px, (q[1] - p.crop[1]) * out_per_px], scale, &p.overlay);
    // Measuring gives its marks in screen points: the picture is a pane of its own size, `scale`
    // output pixels to the point.
    let per_point = out_per_px / scale;
    let measures = shot_marks(&p.measures, per_point as f32, &|q| Pos2::new(((q[0] - p.crop[0]) * per_point) as f32, ((q[1] - p.crop[1]) * per_point) as f32));
    paint_on_canvas(&mut c, &|q| [q[0] * scale, q[1] * scale], scale, &measures.kept());
    let tscale = scale * look.text;
    if let Some((sc, unit)) = &p.scale {
        let bar = bar_of(look.bar, (p.crop[2] - p.crop[0]) * sc, unit);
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
    let (_, px, label) = reciprocal_bar(per_out, w, p.m.nm_per_px.is_some());
    if px > 0.0 {
        scale_bar(&mut c, px, &label, scale, true);
    }
    im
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
    paint_on_canvas(&mut c, &|f| [x_of(angle_deg(f)), y_of((f[0].hypot(f[1]) * unit).ln())], scale, &p.overlay);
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

pub(crate) const STILL_WORKING: &str = "Still working";

/// What a panel is labelled with in a comparison.
pub(crate) fn panel_label(which: Which) -> Option<&'static str> {
    match which {
        Which::Final => None,
        Which::Before => Some("Before"),
        Which::After => Some("After"),
        Which::Residual => Some("Residual"),
        Which::Third => Some("Third"),
        Which::Fourth => Some("Fourth"),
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
#[path = "pane_export_tests.rs"]
mod tests;
