//! Text for pictures (scale bars, labels, measurements): drawn from the font the window uses, with
//! smooth edges, each pixel as much of the colour as the letter covers it. Set aside: the 5 x 8
//! bitmap font in `font.rs`, scaled up in blocks, which looked blocky on a large picture.

use std::sync::OnceLock;

use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::{FontRef, MetadataProvider};

/// The font's bytes: the window's own (Segoe UI on Windows, San Francisco on a Mac, Noto Sans or
/// DejaVu Sans on Linux) where there is one, so pictures match the screen; egui's Ubuntu Light,
/// which the window falls back to as well, otherwise.
fn font_bytes() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| {
        for p in [
            r"C:\Windows\Fonts\segoeui.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ] {
            if let Ok(b) = std::fs::read(p) {
                if FontRef::new(&b).is_ok() {
                    return b;
                }
            }
        }
        epaint_default_fonts::UBUNTU_LIGHT.to_vec()
    })
}

fn font() -> Option<FontRef<'static>> {
    FontRef::new(font_bytes()).ok().or_else(|| FontRef::new(epaint_default_fonts::UBUNTU_LIGHT).ok())
}

/// Pixels per em for a line `px` pixels tall (ascent to descent), and the ascent in pixels.
fn scale(f: &FontRef, px: f32) -> (f32, f32) {
    let m = f.metrics(Size::unscaled(), LocationRef::default());
    let tall = (m.ascent - m.descent).max(1.0);
    let ppem = px * m.units_per_em as f32 / tall;
    (ppem, m.ascent * ppem / m.units_per_em as f32)
}

/// The width of `text` in a line `px` pixels tall, and the line's height.
pub fn measure(text: &str, px: f32) -> (f32, f32) {
    let Some(f) = font() else { return (0.0, px) };
    let (ppem, _) = scale(&f, px);
    let gm = f.glyph_metrics(Size::new(ppem), LocationRef::default());
    let map = f.charmap();
    let w = text.chars().filter_map(|c| map.map(c).or_else(|| map.map('?'))).map(|g| gm.advance_width(g).unwrap_or(0.0)).sum::<f32>();
    (w, px)
}

/// Straight pieces of a glyph's outline, in the coverage buffer's pixels (y down).
struct Lines {
    at: (f32, f32),
    start: (f32, f32),
    /// Where the glyph's origin goes in the buffer: x, and the baseline's y.
    origin: (f32, f32),
    out: Vec<[(f32, f32); 2]>,
}

impl Lines {
    fn place(&self, x: f32, y: f32) -> (f32, f32) {
        (self.origin.0 + x, self.origin.1 - y)
    }
    fn to(&mut self, p: (f32, f32)) {
        self.out.push([self.at, p]);
        self.at = p;
    }
}

impl OutlinePen for Lines {
    fn move_to(&mut self, x: f32, y: f32) {
        self.at = self.place(x, y);
        self.start = self.at;
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.place(x, y);
        self.to(p);
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        let (a, b, c) = (self.at, self.place(cx0, cy0), self.place(x, y));
        let n = pieces(&[a, b, c]);
        for i in 1..=n {
            let t = i as f32 / n as f32;
            let u = 1.0 - t;
            self.to((u * u * a.0 + 2.0 * u * t * b.0 + t * t * c.0, u * u * a.1 + 2.0 * u * t * b.1 + t * t * c.1));
        }
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        let (a, b, c, d) = (self.at, self.place(cx0, cy0), self.place(cx1, cy1), self.place(x, y));
        let n = pieces(&[a, b, c, d]);
        for i in 1..=n {
            let t = i as f32 / n as f32;
            let u = 1.0 - t;
            let (k0, k1, k2, k3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            self.to((k0 * a.0 + k1 * b.0 + k2 * c.0 + k3 * d.0, k0 * a.1 + k1 * b.1 + k2 * c.1 + k3 * d.1));
        }
    }
    fn close(&mut self) {
        if self.at != self.start {
            let s = self.start;
            self.to(s);
        }
    }
}

/// How many straight pieces a curve through these control points is drawn with: enough that
/// none is more than about a third of a pixel off.
fn pieces(p: &[(f32, f32)]) -> usize {
    let len: f32 = p.windows(2).map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1)).sum();
    ((len / 3.0).sqrt().ceil() as usize).clamp(1, 32)
}

/// Each pixel's coverage by the closed outline made of `lines`, on a `w` x `h` grid: the signed
/// area each edge sweeps, added up along the rows (the method of font-rs).
fn coverage(lines: &[[(f32, f32); 2]], w: usize, h: usize) -> Vec<f32> {
    let mut acc = vec![0.0f32; w * h + 2];
    for &[p0, p1] in lines {
        if (p0.1 - p1.1).abs() <= 1e-6 {
            continue;
        }
        let (dir, p0, p1) = if p0.1 < p1.1 { (1.0, p0, p1) } else { (-1.0, p1, p0) };
        let dxdy = (p1.0 - p0.0) / (p1.1 - p0.1);
        let mut x = p0.0;
        if p0.1 < 0.0 {
            x -= p0.1 * dxdy;
        }
        let y0 = p0.1.max(0.0) as usize;
        let y1 = (p1.1.ceil().max(0.0) as usize).min(h);
        for y in y0..y1 {
            let row = y * w;
            let dy = ((y + 1) as f32).min(p1.1) - (y as f32).max(p0.1);
            let xnext = x + dxdy * dy;
            let d = dy * dir;
            let (x0, x1) = if x < xnext { (x, xnext) } else { (xnext, x) };
            let (x0floor, x1ceil) = (x0.floor(), x1.ceil());
            let (x0i, x1i) = (x0floor as isize, x1ceil as isize);
            let at = |i: isize| -> Option<usize> { (i >= 0 && (i as usize) < w).then(|| row + i as usize) };
            if x1i <= x0i + 1 {
                let xmf = 0.5 * (x + xnext) - x0floor;
                if let Some(o) = at(x0i) {
                    acc[o] += d - d * xmf;
                }
                if let Some(o) = at(x0i + 1).or_else(|| (x0i + 1 == w as isize).then_some(row + w)) {
                    acc[o] += d * xmf;
                }
            } else {
                let s = (x1 - x0).recip();
                let x0f = x0 - x0floor;
                let a0 = 0.5 * s * (1.0 - x0f) * (1.0 - x0f);
                let x1f = x1 - x1ceil + 1.0;
                let am = 0.5 * s * x1f * x1f;
                let mut add = |i: isize, v: f32| {
                    if let Some(o) = at(i).or_else(|| (i == w as isize).then_some(row + w)) {
                        acc[o] += v;
                    }
                };
                add(x0i, d * a0);
                if x1i == x0i + 2 {
                    add(x0i + 1, d * (1.0 - a0 - am));
                } else {
                    let a1 = s * (1.5 - x0f);
                    add(x0i + 1, d * (a1 - a0));
                    for xi in x0i + 2..x1i - 1 {
                        add(xi, d * s);
                    }
                    let a2 = a1 + (x1i - x0i - 3) as f32 * s;
                    add(x1i - 1, d * (1.0 - a2 - am));
                }
                add(x1i, d * am);
            }
            x = xnext;
        }
    }
    let mut sum = 0.0f32;
    let mut out = vec![0.0f32; w * h];
    for (i, o) in out.iter_mut().enumerate() {
        sum += acc[i];
        *o = sum.abs().min(1.0);
    }
    out
}

/// `text` in a line `px` pixels tall as a coverage grid with a margin of `pad` pixels all round:
/// (coverage, width, height). The line's top-left corner is at (`pad`, `pad`).
fn raster(text: &str, px: f32, pad: usize) -> (Vec<f32>, usize, usize) {
    let (tw, th) = measure(text, px);
    let (w, h) = (tw.ceil() as usize + 2 * pad + 1, th.ceil() as usize + 2 * pad + 1);
    let Some(f) = font() else { return (vec![0.0; w * h], w, h) };
    let (ppem, ascent) = scale(&f, px);
    let size = Size::new(ppem);
    let gm = f.glyph_metrics(size, LocationRef::default());
    let map = f.charmap();
    let outlines = f.outline_glyphs();
    let mut lines = Lines { at: (0.0, 0.0), start: (0.0, 0.0), origin: (pad as f32, pad as f32 + ascent), out: Vec::new() };
    for c in text.chars() {
        let Some(g) = map.map(c).or_else(|| map.map('?')) else { continue };
        if let Some(o) = outlines.get(g) {
            let _ = o.draw(DrawSettings::unhinted(size, LocationRef::default()), &mut lines);
            lines.close();
        }
        lines.origin.0 += gm.advance_width(g).unwrap_or(0.0);
    }
    (coverage(&lines.out, w, h), w, h)
}

/// Coverage grown by `r` pixels all round: each pixel the most of any pixel within `r` of it.
fn grown(cover: &[f32], w: usize, h: usize, r: f32) -> Vec<f32> {
    let k = r.ceil() as isize;
    let offsets: Vec<(isize, isize, f32)> = (-k..=k)
        .flat_map(|dy| (-k..=k).map(move |dx| (dx, dy)))
        .filter_map(|(dx, dy)| {
            // Part of a pixel at the rim counts in part, so the edge stays smooth.
            let weight = (r + 0.5 - ((dx * dx + dy * dy) as f32).sqrt()).clamp(0.0, 1.0);
            (weight > 0.0).then_some((dx, dy, weight))
        })
        .collect();
    let mut out = vec![0.0f32; w * h];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let mut m = 0.0f32;
            for &(dx, dy, wgt) in &offsets {
                let (sx, sy) = (x + dx, y + dy);
                if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                    m = m.max(cover[sy as usize * w + sx as usize] * wgt);
                }
            }
            out[y as usize * w + x as usize] = m;
        }
    }
    out
}

/// Draw `text` on an RGBA picture (`width` x `height`, 4 bytes a pixel) in a line `px` pixels tall
/// whose top-left corner is at (`x`, `y`), in `fill`, over an edge `edge.1` pixels wide in
/// `edge.0` when given.
#[allow(clippy::too_many_arguments)]
pub fn draw(rgba: &mut [u8], width: usize, height: usize, x: f64, y: f64, px: f32, text: &str, fill: [u8; 3], edge: Option<([u8; 3], f32)>) {
    let pad = edge.map_or(0.0, |e| e.1).ceil() as usize + 2;
    let (cover, w, h) = raster(text, px, pad);
    let (ox, oy) = (x.floor() as isize - pad as isize, y.floor() as isize - pad as isize);
    let mut put = |cov: &[f32], c: [u8; 3]| {
        for j in 0..h {
            let ty = oy + j as isize;
            if ty < 0 || ty >= height as isize {
                continue;
            }
            for i in 0..w {
                let a = cov[j * w + i];
                let tx = ox + i as isize;
                if a <= 0.0 || tx < 0 || tx >= width as isize {
                    continue;
                }
                let o = (ty as usize * width + tx as usize) * 4;
                for k in 0..3 {
                    let v = rgba[o + k] as f32;
                    rgba[o + k] = (v + (c[k] as f32 - v) * a).round() as u8;
                }
            }
        }
    };
    if let Some((c, r)) = edge {
        put(&grown(&cover, w, h, r), c);
    }
    put(&cover, fill);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_square_is_covered_inside_and_part_covered_at_its_edges() {
        // A square from (1.5, 1.5) to (4.5, 4.5), drawn round once.
        let p = [(1.5, 1.5), (4.5, 1.5), (4.5, 4.5), (1.5, 4.5), (1.5, 1.5)];
        let lines: Vec<_> = p.windows(2).map(|w| [w[0], w[1]]).collect();
        let c = coverage(&lines, 6, 6);
        assert!((c[2 * 6 + 2] - 1.0).abs() < 1e-5 && (c[3 * 6 + 3] - 1.0).abs() < 1e-5, "inside");
        assert!((c[2 * 6 + 1] - 0.5).abs() < 1e-5, "half a pixel at the left edge: {}", c[2 * 6 + 1]);
        assert!((c[1 * 6 + 1] - 0.25).abs() < 1e-5, "a quarter at the corner: {}", c[6 + 1]);
        assert_eq!(c[0], 0.0, "outside");
    }

    #[test]
    fn text_is_drawn_and_measured() {
        let (w, h) = measure("5 nm", 40.0);
        assert!(w > 40.0 && w < 160.0 && h == 40.0, "{w} {h}");
        let (cw, ch) = (200, 80);
        let mut rgba = vec![0u8; cw * ch * 4];
        draw(&mut rgba, cw, ch, 10.0, 10.0, 40.0, "5 nm", [255, 255, 255], Some(([0, 0, 0], 2.0)));
        let lit = rgba.chunks(4).filter(|p| p[0] > 0).count();
        let part = rgba.chunks(4).filter(|p| p[0] > 0 && p[0] < 255).count();
        assert!(lit > 100, "some text: {lit}");
        assert!(part > 10, "smooth edges, not blocks: {part}");
        // Nothing drawn left of the margin of the edge.
        assert!(rgba.chunks(4).enumerate().all(|(i, p)| i % cw >= 5 || p[0] == 0));
    }
}
