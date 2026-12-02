//! Rectangles, circles and polygons, for every tool that works on a region: their geometry (the
//! pixels inside, handles, moving), how they are hit by the pointer, and how they are drawn. The
//! points are in whatever units the pane uses, image pixels or spatial frequencies on the FFT;
//! `to_scr` puts them on screen.
//!
//! - Rectangle: two opposite corners. Its handles are its four corners.
//! - Circle: the centre, then a point on the rim. Its handle is the rim point.
//! - Polygon: its corners, in order. Each corner is a handle.
//!
//! Moving the whole shape is a drag from inside it.

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShapeKind {
    Rect,
    Circle,
    Polygon,
}

impl ShapeKind {
    pub fn name(self) -> &'static str {
        match self {
            ShapeKind::Rect => "Rectangle",
            ShapeKind::Circle => "Circle",
            ShapeKind::Polygon => "Polygon",
        }
    }
}

/// Points on the circle's rim, or the polygon's corners, or the rectangle's four corners: the
/// outline to draw, in the shape's units, as a closed loop (the first point is not repeated).
pub fn outline(kind: ShapeKind, pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    match kind {
        ShapeKind::Rect => corners(pts).to_vec(),
        ShapeKind::Circle => {
            let (c, r) = circle(pts);
            (0..72).map(|k| {
                let t = std::f64::consts::TAU * k as f64 / 72.0;
                [c[0] + r * t.cos(), c[1] + r * t.sin()]
            }).collect()
        }
        ShapeKind::Polygon => pts.to_vec(),
    }
}

fn corners(pts: &[[f64; 2]]) -> [[f64; 2]; 4] {
    let (a, b) = (pts[0], pts[1]);
    [a, [b[0], a[1]], b, [a[0], b[1]]]
}

/// Centre and radius.
fn circle(pts: &[[f64; 2]]) -> ([f64; 2], f64) {
    (pts[0], (pts[1][0] - pts[0][0]).hypot(pts[1][1] - pts[0][1]))
}

/// The handles that can be dragged.
pub fn handles(kind: ShapeKind, pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    match kind {
        ShapeKind::Rect => corners(pts).to_vec(),
        ShapeKind::Circle => vec![pts[1]],
        ShapeKind::Polygon => pts.to_vec(),
    }
}

/// Handle `i` dragged to `p`. A rectangle's corner moves with the opposite one fixed; the circle's
/// rim point sets its radius.
pub fn move_handle(kind: ShapeKind, pts: &mut [[f64; 2]], i: usize, p: [f64; 2]) {
    match kind {
        ShapeKind::Rect => match i {
            0 => pts[0] = p,
            1 => {
                pts[1][0] = p[0];
                pts[0][1] = p[1];
            }
            2 => pts[1] = p,
            _ => {
                pts[0][0] = p[0];
                pts[1][1] = p[1];
            }
        },
        ShapeKind::Circle => pts[1] = p,
        ShapeKind::Polygon => {
            if let Some(q) = pts.get_mut(i) {
                *q = p;
            }
        }
    }
}

/// The whole shape moved by `d`.
pub fn translate(pts: &mut [[f64; 2]], d: [f64; 2]) {
    for p in pts {
        p[0] += d[0];
        p[1] += d[1];
    }
}

/// Smallest box holding it: [x0, y0, x1, y1].
pub fn bounds(kind: ShapeKind, pts: &[[f64; 2]]) -> [f64; 4] {
    if kind == ShapeKind::Circle {
        let (c, r) = circle(pts);
        return [c[0] - r, c[1] - r, c[0] + r, c[1] + r];
    }
    pts.iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])])
}

/// The point is inside (or on the edge of) the shape.
pub fn contains(kind: ShapeKind, pts: &[[f64; 2]], p: [f64; 2]) -> bool {
    match kind {
        ShapeKind::Rect => {
            let b = bounds(kind, pts);
            p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3]
        }
        ShapeKind::Circle => {
            let (c, r) = circle(pts);
            (p[0] - c[0]).hypot(p[1] - c[1]) <= r
        }
        ShapeKind::Polygon => {
            // Crossings of a ray to the right: odd means inside.
            let n = pts.len();
            if n < 3 {
                return false;
            }
            let mut inside = false;
            let mut j = n - 1;
            for i in 0..n {
                let (a, b) = (pts[i], pts[j]);
                if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
                    inside = !inside;
                }
                j = i;
            }
            inside
        }
    }
}

/// Distance on screen from `q` to the shape's outline, in points.
pub fn edge_distance(kind: ShapeKind, pts: &[[f64; 2]], q: Pos2, to_scr: &dyn Fn([f64; 2]) -> Pos2) -> f32 {
    let loop_pts: Vec<Pos2> = outline(kind, pts).iter().map(|p| to_scr(*p)).collect();
    let n = loop_pts.len();
    if n == 0 {
        return f32::INFINITY;
    }
    let near_seg = |a: Pos2, b: Pos2| {
        let d = b - a;
        let t = if d.length_sq() > 0.0 { ((q - a).dot(d) / d.length_sq()).clamp(0.0, 1.0) } else { 0.0 };
        (a + d * t).distance(q)
    };
    (0..n).map(|k| near_seg(loop_pts[k], loop_pts[(k + 1) % n])).fold(f32::INFINITY, f32::min)
}

/// Black or white, whichever stands out more against `c`: the thin outline every shape gets.
pub fn outline_colour(c: Color32) -> Color32 {
    let lum = 0.2126 * c.r() as f32 + 0.7152 * c.g() as f32 + 0.0722 * c.b() as f32;
    if lum > 140.0 { Color32::from_black_alpha(200) } else { Color32::from_white_alpha(200) }
}

/// The shape on screen, with its handles. `open` leaves a polygon being drawn unclosed.
#[allow(clippy::too_many_arguments)]
pub fn draw(painter: &egui::Painter, kind: ShapeKind, pts: &[[f64; 2]], to_scr: &dyn Fn([f64; 2]) -> Pos2, colour: Color32, width: f32, open: bool, with_handles: bool) {
    let edge = outline_colour(colour);
    let line = Stroke::new(width, colour);
    let halo = Stroke::new(width + 2.0, edge);
    match kind {
        ShapeKind::Circle => {
            let (c, _) = circle(pts);
            let (sc, rim) = (to_scr(c), to_scr(pts[1]));
            let r = sc.distance(rim);
            painter.circle_stroke(sc, r, halo);
            painter.circle_stroke(sc, r, line);
            // The centre, small.
            for (a, b) in [(egui::vec2(-4.0, 0.0), egui::vec2(4.0, 0.0)), (egui::vec2(0.0, -4.0), egui::vec2(0.0, 4.0))] {
                painter.line_segment([sc + a, sc + b], Stroke::new(1.0, colour));
            }
        }
        _ => {
            let q: Vec<Pos2> = outline(kind, pts).iter().map(|p| to_scr(*p)).collect();
            let shape = |s: Stroke| if open { egui::Shape::line(q.clone(), s) } else { egui::Shape::closed_line(q.clone(), s) };
            painter.add(shape(halo));
            painter.add(shape(line));
        }
    }
    if with_handles {
        for h in handles(kind, pts) {
            let r = Rect::from_center_size(to_scr(h), egui::vec2(6.0, 6.0));
            painter.rect_filled(r.expand(1.0), 1.0, edge);
            painter.rect_filled(r, 1.0, colour);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pixels whose centres are inside, on a grid of whole pixels.
    fn count(kind: ShapeKind, pts: &[[f64; 2]], n: usize) -> usize {
        (0..n * n).filter(|i| contains(kind, pts, [(i % n) as f64 + 0.5, (i / n) as f64 + 0.5])).count()
    }

    #[test]
    fn the_pixels_inside_match_the_area() {
        assert_eq!(count(ShapeKind::Rect, &[[10.0, 10.0], [30.0, 20.0]], 64), 200);
        // Corners given the other way round are the same rectangle.
        assert_eq!(count(ShapeKind::Rect, &[[30.0, 20.0], [10.0, 10.0]], 64), 200);
        let disc = count(ShapeKind::Circle, &[[32.0, 32.0], [52.0, 32.0]], 64) as f64;
        assert!((disc / (std::f64::consts::PI * 400.0) - 1.0).abs() < 0.02, "{disc}");
        // A right triangle of legs 40: area 800.
        let tri = count(ShapeKind::Polygon, &[[0.0, 0.0], [40.0, 0.0], [0.0, 40.0]], 64) as f64;
        assert!((tri / 800.0 - 1.0).abs() < 0.05, "{tri}");
        // An L shape: not convex.
        let l = [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [10.0, 10.0], [10.0, 20.0], [0.0, 20.0]];
        assert_eq!(count(ShapeKind::Polygon, &l, 64), 300);
    }

    #[test]
    fn handles_resize_and_dragging_moves() {
        let mut r = vec![[10.0, 10.0], [30.0, 20.0]];
        // The top right corner to (40, 5): the bottom left stays.
        move_handle(ShapeKind::Rect, &mut r, 1, [40.0, 5.0]);
        assert_eq!(bounds(ShapeKind::Rect, &r), [10.0, 5.0, 40.0, 20.0]);
        let mut c = vec![[0.0, 0.0], [5.0, 0.0]];
        move_handle(ShapeKind::Circle, &mut c, 0, [0.0, 8.0]);
        assert_eq!(bounds(ShapeKind::Circle, &c), [-8.0, -8.0, 8.0, 8.0]);
        translate(&mut c, [2.0, 3.0]);
        assert!(contains(ShapeKind::Circle, &c, [9.0, 3.0]) && !contains(ShapeKind::Circle, &c, [-7.0, 3.0]));
    }

    #[test]
    fn the_edge_is_found_on_screen() {
        let id = |p: [f64; 2]| Pos2::new(p[0] as f32, p[1] as f32);
        let r = [[10.0, 10.0], [30.0, 20.0]];
        assert!(edge_distance(ShapeKind::Rect, &r, Pos2::new(20.0, 11.0), &id) < 1.5);
        assert!(edge_distance(ShapeKind::Rect, &r, Pos2::new(20.0, 15.0), &id) > 4.0);
        let c = [[0.0, 0.0], [10.0, 0.0]];
        assert!(edge_distance(ShapeKind::Circle, &c, Pos2::new(0.0, 10.5), &id) < 1.0);
    }
}
