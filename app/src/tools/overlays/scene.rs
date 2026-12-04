//! What a tool draws over an image or an FFT, as a list of shapes. `paint_on_screen` puts a list
//! on screen; `paint_on_canvas` in `out/pane_export.rs` puts it into copied and exported pictures.
//!
//! Points are in the picture's own coordinates: image pixels, or cycles per image pixel on an
//! FFT. Widths, text sizes and lengths given in points are screen points, which a picture
//! multiplies by its own scale.
//!
//! Measuring works its shapes out on screen from one another (an arc at a corner, a band beside
//! a line, a label halfway along), so it gives its marks in screen points instead (`point`,
//! `OnScreen::points`). A picture asks it for them as a pane of the picture's size, at as many
//! output pixels to the point as its scale.

use std::sync::Arc;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind};

use super::shapes::{self, ShapeKind, outline_colour};

/// How a line is drawn. `outline` is the width and colour of the line under it, for a line that
/// must show on any picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pen {
    pub width: f32,
    pub colour: Color32,
    pub outline: Option<(f32, Color32)>,
}

impl Pen {
    pub fn plain(width: f32, colour: Color32) -> Self {
        Pen { width, colour, outline: None }
    }

    /// With the thin outline every region's shape has: a point either side.
    pub fn outlined(width: f32, colour: Color32) -> Self {
        Pen::over(width, colour, width + 2.0)
    }

    /// Over a black or white line this wide, whichever stands out against the colour
    /// (`outline_colour`).
    pub fn over(width: f32, colour: Color32, outline: f32) -> Self {
        Pen { width, colour, outline: Some((outline, outline_colour(colour))) }
    }

    fn stroke(&self) -> Stroke {
        Stroke::new(self.width, self.colour)
    }

    fn under(&self) -> Option<Stroke> {
        self.outline.map(|(w, c)| Stroke::new(w, c))
    }
}

/// A circle's radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Radius {
    /// In the picture's own units.
    Units(f64),
    /// In screen points, whatever the zoom.
    Points(f32),
    /// Out to this point on the rim.
    To([f64; 2]),
}

/// Where a label sits from its point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place {
    /// Above the point, starting at it: the box's top is the text's height and `gap` points up.
    /// Never nearer than `margin` to the pane's left and top edges.
    Above { gap: f32, margin: f32 },
    /// Up and to the right: the text starts `by` points right of the point and ends `by` above.
    UpRight { by: f32 },
    /// To the right: the box starts `by` points right of the point, its top half the text's
    /// height above it.
    Right { by: f32 },
    /// Past the point, `by` points further along the line that comes to it from `from`: beyond an
    /// arrow's head. Where that line runs leftwards or upwards the box is on the other side of
    /// that place, its text's far edge `back` points beyond it.
    Ahead { from: [f64; 2], by: f32, back: [f32; 2] },
}

/// A corner of the pane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Corner {
    BottomLeft,
    TopRight,
}

/// A label's dark box on screen: how far the text is in from its corner, how much larger than
/// the text it is, its corners' rounding and how dark it is (0 to 255). Pictures have their own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabelBox {
    pub inset: [f32; 2],
    pub grow: [f32; 2],
    pub rounding: f32,
    pub shade: u8,
}

/// A small picture: the texture the screen draws, and its pixels (RGBA, not premultiplied) for a
/// copied or exported picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Pic {
    pub texture: egui::TextureId,
    pub size: [usize; 2],
    pub rgba: Arc<Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Mark {
    Line { a: [f64; 2], b: [f64; 2], pen: Pen },
    Circle { centre: [f64; 2], radius: Radius, pen: Pen },
    /// An upright rectangle's edge, between two opposite corners.
    Rect { a: [f64; 2], b: [f64; 2], pen: Pen },
    Poly { pts: Vec<[f64; 2]>, closed: bool, pen: Pen },
    /// A cross on a point, each arm `arm` points long: upright, or diagonal.
    Cross { at: [f64; 2], arm: f32, diagonal: bool, pen: Pen },
    Text { at: [f64; 2], anchor: Align2, text: String, size: f32, colour: Color32 },
    /// Text on a dark rounded box.
    Label { at: [f64; 2], text: String, size: f32, colour: Color32, place: Place, frame: LabelBox },
    /// A picture filling the upright rectangle between two opposite corners.
    Picture { a: [f64; 2], b: [f64; 2], image: Pic },
    /// A small square to drag by, halfway between two points (the same point twice puts it
    /// there): 6 points across, with a thin edge.
    Handle { between: [[f64; 2]; 2], colour: Color32 },
    /// A line with an arrowhead at `b`: two barbs, each reaching `head[0]` points back along the
    /// line and `head[1]` to its side.
    Arrow { a: [f64; 2], b: [f64; 2], head: [f32; 2], pen: Pen },
    /// Lines of text, each in its colour, on one dark box in a corner of the pane.
    List { lines: Vec<(String, Color32)>, size: f32, corner: Corner },
    /// A round handle: a filled dot `radius` points across its half, with a thin black rim.
    Dot { at: [f64; 2], radius: f32, colour: Color32 },
}

/// What a tool draws, in the order it draws it. Each mark is either kept, so it goes into
/// pictures too, or live: on screen only (a handle, a shape being drawn, what is under the
/// pointer).
#[derive(Clone, Debug, Default)]
pub struct Marks {
    all: Vec<Mark>,
    kept: Vec<bool>,
}

impl Marks {
    pub fn keep(&mut self, m: Mark) {
        self.add(true, [m]);
    }

    pub fn live(&mut self, m: Mark) {
        self.add(false, [m]);
    }

    pub fn add(&mut self, kept: bool, marks: impl IntoIterator<Item = Mark>) {
        for m in marks {
            self.all.push(m);
            self.kept.push(kept);
        }
    }

    /// Another tool's marks, after these.
    pub fn append(&mut self, more: Marks) {
        self.all.extend(more.all);
        self.kept.extend(more.kept);
    }

    /// Everything, for the screen.
    pub fn all(&self) -> &[Mark] {
        &self.all
    }

    /// What goes into a picture.
    pub fn kept(&self) -> Vec<Mark> {
        self.all.iter().zip(&self.kept).filter(|(_, k)| **k).map(|(m, _)| m.clone()).collect()
    }
}

/// A rectangle, circle or polygon as `shapes::draw` draws it without handles: outlined, a circle
/// with its centre marked. `open` leaves a polygon unclosed.
pub fn shape(kind: ShapeKind, pts: &[[f64; 2]], colour: Color32, width: f32, open: bool) -> Vec<Mark> {
    match kind {
        ShapeKind::Circle => vec![
            Mark::Circle { centre: pts[0], radius: Radius::To(pts[1]), pen: Pen::outlined(width, colour) },
            Mark::Cross { at: pts[0], arm: 4.0, diagonal: false, pen: Pen::plain(1.0, colour) },
        ],
        _ => vec![Mark::Poly { pts: shapes::outline(kind, pts), closed: !open, pen: Pen::outlined(width, colour) }],
    }
}

/// The shape's handles, as `shapes::draw` draws them.
pub fn handles(kind: ShapeKind, pts: &[[f64; 2]], colour: Color32) -> Vec<Mark> {
    shapes::handles(kind, pts).into_iter().map(|h| Mark::Handle { between: [h, h], colour }).collect()
}

/// A place on screen, for a mark given in screen points.
pub fn point(q: Pos2) -> [f64; 2] {
    [q.x as f64, q.y as f64]
}

fn as_it_is(p: [f64; 2]) -> Pos2 {
    Pos2::new(p[0] as f32, p[1] as f32)
}

fn length_as_it_is(u: f64) -> f32 {
    u as f32
}

impl OnScreen<'static> {
    /// For marks given in screen points.
    pub fn points(pane: Rect) -> Self {
        OnScreen { point: &as_it_is, length: &length_as_it_is, pane }
    }
}

/// How a pane puts its picture on screen.
pub struct OnScreen<'a> {
    /// Where a point of the picture is.
    pub point: &'a dyn Fn([f64; 2]) -> Pos2,
    /// A length in the picture's units, in points.
    pub length: &'a dyn Fn(f64) -> f32,
    /// The pane, which labels stay inside.
    pub pane: Rect,
}

/// Draw the marks on screen, in order.
pub fn paint_on_screen(painter: &egui::Painter, to: &OnScreen, marks: &[Mark]) {
    let pt = to.point;
    for m in marks {
        match m {
            Mark::Line { a, b, pen } => {
                let q = [pt(*a), pt(*b)];
                if let Some(s) = pen.under() {
                    painter.line_segment(q, s);
                }
                painter.line_segment(q, pen.stroke());
            }
            Mark::Circle { centre, radius, pen } => {
                let c = pt(*centre);
                let r = match radius {
                    Radius::Units(u) => (to.length)(*u),
                    Radius::Points(p) => *p,
                    Radius::To(rim) => c.distance(pt(*rim)),
                };
                if let Some(s) = pen.under() {
                    painter.circle_stroke(c, r, s);
                }
                painter.circle_stroke(c, r, pen.stroke());
            }
            Mark::Rect { a, b, pen } => {
                let r = Rect::from_two_pos(pt(*a), pt(*b));
                if let Some(s) = pen.under() {
                    painter.rect_stroke(r, 0.0, s, StrokeKind::Middle);
                }
                painter.rect_stroke(r, 0.0, pen.stroke(), StrokeKind::Middle);
            }
            Mark::Poly { pts, closed, pen } => {
                let q: Vec<Pos2> = pts.iter().map(|p| pt(*p)).collect();
                let line = |s: Stroke| if *closed { egui::Shape::closed_line(q.clone(), s) } else { egui::Shape::line(q.clone(), s) };
                if let Some(s) = pen.under() {
                    painter.add(line(s));
                }
                painter.add(line(pen.stroke()));
            }
            Mark::Cross { at, arm, diagonal, pen } => {
                let (p, k) = (pt(*at), *arm);
                let arms = if *diagonal { [(egui::vec2(-k, -k), egui::vec2(k, k)), (egui::vec2(-k, k), egui::vec2(k, -k))] } else { [(egui::vec2(-k, 0.0), egui::vec2(k, 0.0)), (egui::vec2(0.0, -k), egui::vec2(0.0, k))] };
                for (a, b) in arms {
                    if let Some(s) = pen.under() {
                        painter.line_segment([p + a, p + b], s);
                    }
                    painter.line_segment([p + a, p + b], pen.stroke());
                }
            }
            Mark::Text { at, anchor, text, size, colour } => {
                painter.text(pt(*at), *anchor, text, FontId::proportional(*size), *colour);
            }
            Mark::Label { at, text, size, colour, place, frame } => {
                let p = pt(*at);
                let g = painter.layout_no_wrap(text.clone(), FontId::proportional(*size), *colour);
                let inset = egui::vec2(frame.inset[0], frame.inset[1]);
                let (corner, text_at) = match *place {
                    Place::Above { gap, margin } => {
                        let corner = Pos2::new(p.x.max(to.pane.left() + margin), (p.y - g.size().y - gap).max(to.pane.top() + margin));
                        (corner, corner + inset)
                    }
                    Place::UpRight { by } => {
                        let text_at = p + egui::vec2(by, -by - g.size().y);
                        (text_at - inset, text_at)
                    }
                    Place::Right { by } => {
                        let corner = p + egui::vec2(by, -g.size().y / 2.0);
                        (corner, corner + inset)
                    }
                    Place::Ahead { from, by, back } => {
                        let dir = (p - pt(from)).normalized();
                        let corner = p + dir * by + egui::vec2(if dir.x < 0.0 { -g.size().x - back[0] } else { 0.0 }, if dir.y < 0.0 { -g.size().y - back[1] } else { 0.0 });
                        (corner, corner + inset)
                    }
                };
                painter.rect_filled(Rect::from_min_size(corner, g.size() + egui::vec2(frame.grow[0], frame.grow[1])), frame.rounding, Color32::from_black_alpha(frame.shade));
                painter.galley(text_at, g, *colour);
            }
            Mark::Picture { a, b, image } => {
                painter.image(image.texture, Rect::from_min_max(pt(*a), pt(*b)), Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
            Mark::Handle { between, colour } => {
                let r = Rect::from_center_size(Rect::from_min_max(pt(between[0]), pt(between[1])).center(), egui::vec2(6.0, 6.0));
                painter.rect_filled(r.expand(1.0), 1.0, outline_colour(*colour));
                painter.rect_filled(r, 1.0, *colour);
            }
            Mark::Arrow { a, b, head, pen } => {
                let (a, b) = (pt(*a), pt(*b));
                let dir = (b - a).normalized();
                let side = egui::vec2(-dir.y, dir.x);
                for q in [[a, b], [b, b - dir * head[0] + side * head[1]], [b, b - dir * head[0] - side * head[1]]] {
                    if let Some(s) = pen.under() {
                        painter.line_segment(q, s);
                    }
                    painter.line_segment(q, pen.stroke());
                }
            }
            Mark::Dot { at, radius, colour } => {
                painter.circle_filled(pt(*at), *radius, *colour);
                painter.circle_stroke(pt(*at), *radius, Stroke::new(1.0, Color32::BLACK));
            }
            Mark::List { lines, size, corner } => {
                let font = FontId::proportional(*size);
                let galleys: Vec<_> = lines.iter().map(|(t, c)| painter.layout_no_wrap(t.clone(), font.clone(), *c)).collect();
                let width = galleys.iter().fold(0f32, |a, g| a.max(g.size().x));
                let height: f32 = galleys.iter().map(|g| g.size().y).sum();
                let min = match corner {
                    Corner::BottomLeft => Pos2::new(to.pane.left() + 6.0, to.pane.bottom() - height - 12.0),
                    Corner::TopRight => Pos2::new(to.pane.right() - width - 16.0, to.pane.top() + 6.0),
                };
                let r = Rect::from_min_size(min, egui::vec2(width + 10.0, height + 6.0));
                painter.rect_filled(r, 3.0, Color32::from_black_alpha(170));
                let mut y = r.top() + 3.0;
                for g in galleys {
                    let h = g.size().y;
                    painter.galley(Pos2::new(r.left() + 5.0, y), g, Color32::WHITE);
                    y += h;
                }
            }
        }
    }
}

