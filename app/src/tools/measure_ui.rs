//! Measuring on the image: distances, angles, line profiles and the statistics of a region. In
//! Split image, profiles and statistics are worked out on both halves, and the panel plots Before
//! and After together. The
//! numbers come from `fsb_engine::measure`. Measurements are for looking only: they belong to
//! one image (file and channel), last for the session in memory, and are never saved.
//!
//! Pick a tool from Measure on the tools bar, then drag on the image: a line for Distance and
//! Line profile, a rectangle or circle (from its centre) for a region, the first arm for Angle
//! (then click where the second arm goes). A polygon region is clicked out corner by corner and
//! closed by clicking its first corner or double-clicking; Esc drops it. Dragging inside a region
//! moves it. The shapes are `overlays/shapes.rs`. The ends of every measurement can be dragged afterwards, with or without a tool. Esc,
//! the tool's button again, or a right-click away from any measurement puts the tool away and the
//! image pans as usual. A right-click on a measurement picks it and offers Delete. The
//! measurements panel under the image lists them with their values, plots the chosen profile,
//! and copies the values as text.
//!
//! With the FFT in the main area, Distance and Angle measure on it instead, in spatial frequency:
//! a distance reads as |g| and the spacing 1/|g|. The FFT's measurements are kept apart from the
//! image's. Measuring works in the main area only; the small pane shows the image's measurements.

use std::collections::HashMap;
use std::sync::Arc;

use fsb_engine::layers::fft_view::Pixels;
use fsb_engine::loader::Loaded;
use fsb_engine::measure::{self, ProfileRequest, Scale};
use eframe::egui::{self, Align2, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use fsb_engine::Colormap;

use crate::App;
use crate::colours::{self, Pick, contrast_colours, on_dark, rgb};
use crate::picture::display::Slot;
use crate::axis::{Spacing, tick_text, ticks};
use crate::picture::compare::Part;
use crate::picture::fft_pane::FftView;
use crate::tools::overlays::scene::{self, LabelBox, Mark, Marks, OnScreen, Pen, Place, Radius, point};
use crate::tools::overlays::shapes::{self, ShapeKind};
use crate::tools::overlays::{ImagePane, Shown};

// `--measure-demo` and what the scripted check of the layers reads (dev build).
#[cfg(feature = "dev")]
mod scripts;

/// How close to a handle the pointer must be to pick it up, in screen points.
const GRAB: f32 = 9.0;
/// A drag shorter than this (screen points) makes no measurement.
const MIN_DRAG: f32 = 4.0;

/// A measurement as an exported picture needs it: points in image pixels, its colour and label.
#[derive(Clone, Debug)]
pub struct MeasureShot {
    pub tool: Tool,
    pub pts: Vec<[f64; 2]>,
    pub colour: [u8; 3],
    pub label: String,
    /// Profile: the width averaged across, in image pixels.
    pub width: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Distance,
    Angle,
    Profile,
    /// Statistics of the pixels inside a shape.
    Region(ShapeKind),
}

impl Tool {
    pub const ALL: [Tool; 6] = [Tool::Distance, Tool::Angle, Tool::Profile, Tool::Region(ShapeKind::Rect), Tool::Region(ShapeKind::Circle), Tool::Region(ShapeKind::Polygon)];
    pub fn name(self) -> &'static str {
        match self {
            Tool::Distance => "Distance",
            Tool::Angle => "Angle",
            Tool::Profile => "Line profile",
            Tool::Region(ShapeKind::Rect) => "Rectangle region",
            Tool::Region(ShapeKind::Circle) => "Circle region",
            Tool::Region(ShapeKind::Polygon) => "Polygon region",
        }
    }
}

/// One measurement, in image pixels (x along a row, y down; a pixel's centre at its index + 0.5).
#[derive(Clone, Debug)]
pub struct Item {
    pub tool: Tool,
    /// Distance and profile: the two ends. Angle: the corner, then the end of each arm. Region:
    /// the shape's points (see `shapes`).
    pub pts: Vec<[f64; 2]>,
    /// The colour chosen for it, or `None` for Auto: its place in the list, in the colours that
    /// stand out from the colour map in use (`item_colours`).
    colour: Option<[u8; 3]>,
    /// Profile: lines averaged across its width, one pixel apart.
    pub width: usize,
    /// What was worked out for it, and from which pixels and shape: on the first pane, and on the
    /// right half of a split.
    result: Option<Done>,
    other: Option<Done>,
    /// On the FFT: points are spatial frequencies in cycles per pixel, read in 1/nm with the pixel
    /// size as it is now. They were kept in the units shown, and went stale when it changed.
    fft: bool,
    /// Profile: spans measured on its plot, each from one place to another along the line, 0 to 1.
    pub spans: Vec<[f64; 2]>,
}

/// Where a line of boxes starts: the file's own channel, or a box (a Mix) that the line starts at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Start {
    Channel(usize),
    Box(u64),
}

/// A picture's size: width, height and pixel size (as bits), which a crop, bin or rotate changes.
pub(crate) type Size = (usize, usize, Option<u64>);

/// What measurements belong to: the line they were made on, and the picture size they were made at.
/// They are drawn on any box of the line whose picture has that size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Where {
    pub start: Start,
    pub size: Size,
}

/// A line of a file: file key, and where it is.
pub(crate) type Image = (u64, Where);

/// A file's measurement lists, for the undo history: each with where it is and whether it is on the image or its FFT.
pub(crate) type Lists<T> = Vec<(Where, u8, T)>;

/// Whose measurements: a line of a file at a size, and whether on its FFT.
type SetKey = (Image, u8);

/// Where a set of measurements is: the image, its FFT, or a 4D file's patterns.
const ON_IMAGE: u8 = 0;
const ON_FFT: u8 = 1;
const ON_PATTERN: u8 = 2;

/// A worked-out profile or statistics, with the pixels, points and width it is for.
type Done = (u64, Vec<[f64; 2]>, usize, Result<Worked, String>);

#[derive(Clone, Debug)]
enum Worked {
    /// A profile, and its strongest repeat (period, times), worked out once with it.
    Profile(measure::Profile, Option<(f64, f64)>),
    Stats(measure::Stats),
}

#[derive(Default)]
pub struct Measure {
    pub tool: Option<Tool>,
    sets: HashMap<SetKey, Vec<Item>>,
    /// The measurement chosen in the panel.
    pub chosen: Option<usize>,
    /// The profile plotted: the chosen one if it is a profile, else the last one plotted.
    plotted: Option<usize>,
    /// Being drawn or moved: which measurement and which of its points.
    drag: Option<(usize, usize)>,
    /// An angle waiting for its second arm.
    open_angle: Option<usize>,
    /// The first arm of a new angle is being dragged out.
    drawing_angle: bool,
    /// The measurement being dragged was made by this drag.
    creating: bool,
    /// The set `chosen`, `drag` and `open_angle` refer to.
    for_image: Option<SetKey>,
    /// Where along the plotted profile the pointer is, 0 to 1, to mark on the image.
    hover: Option<f64>,
    /// Pixel size of the image last measured, for the panel's numbers.
    scale: Option<Scale>,
    /// A right-click on the image was used here this frame, so the image's own menu stays shut.
    pub took_right: bool,
    /// The small menu of a right-clicked measurement: which one, and where.
    menu: Option<(usize, Pos2)>,
    /// A polygon being clicked out. Its last point follows the pointer.
    open_poly: Option<usize>,
    /// A region being dragged whole: which one, and where the pointer was.
    moving: Option<(usize, [f64; 2])>,
    /// Set scale is open in the panel, how (0 an FFT spot, 1 a line, 2 a pixel size), the number
    /// typed, and whether it is for every image like this one in its folder.
    pub set_scale: bool,
    scale_how: usize,
    scale_text: String,
    scale_alike: bool,
    /// Profiles and statistics on their way (`ask`): by set, measurement and side.
    asked: HashMap<(SetKey, usize, usize), Asked>,
}

/// Pixel sizes set by hand (Measure, Set scale), in nm, for as long as the viewer is open.
#[derive(Default)]
pub struct HandScales {
    files: HashMap<u64, f64>,
    alike: Vec<Alike>,
    /// The image a size was last set on or cleared from by hand: a step in its history. On any
    /// other image a change comes from a rule set elsewhere (`history_step`).
    pub(crate) set_on: Option<u64>,
}

/// Images like one: in this folder, of this size, recorded with this pixel size (None: none).
struct Alike {
    folder: std::path::PathBuf,
    size: (usize, usize),
    recorded: Option<(f64, String)>,
    nm: f64,
}

/// Recorded pixel sizes within 0.5 % of each other, in the same unit, are the same magnification.
fn same_recorded(a: &Option<(f64, String)>, scale: Option<f64>, unit: &str) -> bool {
    match (a, scale) {
        (None, None) => true,
        (Some((s, u)), Some(t)) => u == unit && (s - t).abs() <= 0.005 * s.abs(),
        _ => false,
    }
}

impl HandScales {
    /// The pixel size set by hand for this image (as read, with its own calibration), if any.
    pub fn of(&self, l: &Loaded) -> Option<f64> {
        self.source(l).map(|s| s.0)
    }

    /// As `of`, and whether it comes from a rule for images alike.
    pub fn source(&self, l: &Loaded) -> Option<(f64, bool)> {
        if let Some(nm) = self.files.get(&l.key) {
            return Some((*nm, false));
        }
        let folder = l.path.parent()?;
        self.alike.iter().rev().find(|a| a.folder == folder && a.size == (l.meta.w, l.meta.h) && same_recorded(&a.recorded, l.meta.scale, &l.meta.unit)).map(|a| (a.nm, true))
    }

    fn set(&mut self, l: &Loaded, nm: f64, alike: bool) {
        if alike {
            let folder = l.path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
            let recorded = l.meta.scale.map(|s| (s, l.meta.unit.clone()));
            self.alike.retain(|a| !(a.folder == folder && a.size == (l.meta.w, l.meta.h) && same_recorded(&a.recorded, l.meta.scale, &l.meta.unit)));
            self.alike.push(Alike { folder, size: (l.meta.w, l.meta.h), recorded, nm });
            self.files.remove(&l.key);
        } else {
            self.files.insert(l.key, nm);
        }
    }

    /// As undo puts it back: this image's own or a rule for images alike (Redo put back only
    /// this image's own, and the rule was lost), or none.
    pub(crate) fn put(&mut self, l: &Loaded, nm: Option<(f64, bool)>) {
        match nm {
            Some((v, alike)) => self.set(l, v, alike),
            None => self.clear(l),
        }
    }

    /// Back to the file's own: this image, and any rule it falls under.
    fn clear(&mut self, l: &Loaded) {
        self.files.remove(&l.key);
        let folder = l.path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        self.alike.retain(|a| !(a.folder == folder && a.size == (l.meta.w, l.meta.h) && same_recorded(&a.recorded, l.meta.scale, &l.meta.unit)));
    }
}

/// A measurement's fingerprint, for the undo history: what it is and where.
pub(crate) fn item_print(it: &Item, h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    // Done every frame (`history_step`): the tool's kind hashed, not written out as text.
    std::mem::discriminant(&it.tool).hash(h);
    if let Tool::Region(k) = it.tool {
        std::mem::discriminant(&k).hash(h);
    }
    for q in &it.pts {
        (q[0].to_bits(), q[1].to_bits()).hash(h);
    }
    it.width.hash(h);
    it.colour.hash(h);
    for s in &it.spans {
        (s[0].to_bits(), s[1].to_bits()).hash(h);
    }
}

/// The pixel size, in nm, that makes a known length come out right: from an FFT spot (cycles per
/// pixel) and its spacing, or a line (pixels) and its length.
fn pixel_size_from(how: usize, measured: Option<f64>, typed: f64) -> Option<f64> {
    let nm = match how {
        // A spot, or a lattice's finest spot: cycles per pixel.
        0 | 3 => typed * measured?,
        1 => typed / measured?,
        _ => typed,
    };
    (nm.is_finite() && nm > 0.0).then_some(nm)
}

fn scale_of(nm: Option<f64>) -> Scale {
    match nm {
        Some(v) => Scale::square(v, "nm"),
        None => Scale::pixels(),
    }
}

/// A length in nm or pixels, in a readable unit.
fn length_text(v: f64, s: &Scale) -> String {
    if s.unit == "mrad" {
        return format!("{v:.2} mrad");
    }
    if s.unit != "nm" {
        return format!("{v:.1} px");
    }
    if v < 1.0 {
        format!("{:.1} pm", v * 1000.0)
    } else if v < 1000.0 {
        format!("{v:.3} nm")
    } else {
        format!("{:.3} µm", v / 1000.0)
    }
}

pub(crate) fn number(v: f64) -> String {
    if v.abs() >= 1e5 || (v != 0.0 && v.abs() < 1e-2) { format!("{v:.4e}") } else { format!("{v:.2}") }
}

impl Item {
    /// The box round a region, in whole pixels.
    fn rect(&self) -> measure::Rect {
        let kind = if let Tool::Region(k) = self.tool { k } else { ShapeKind::Rect };
        let b = shapes::bounds(kind, &self.pts);
        measure::Rect { x0: b[0].floor() as isize, y0: b[1].floor() as isize, x1: b[2].ceil() as isize, y1: b[3].ceil() as isize }
    }

    /// The measurement's value in a few words, on the right half of a split (`side` 1) or
    /// elsewhere.
    fn value_on(&self, s: &Scale, side: usize) -> String {
        if let (1, Tool::Region(_), Some(Worked::Stats(st))) = (side, self.tool, self.other_now()) {
            if let (Some(m), Some(sd)) = (st.mean, st.std) {
                return format!("mean {}  ·  sd {}", number(m), number(sd));
            }
        }
        self.value(s)
    }

    /// The measurement's value in a few words.
    fn value(&self, s: &Scale) -> String {
        let p = &self.pts;
        if self.fft {
            return recip_value(self.tool, p, s);
        }
        match self.tool {
            Tool::Distance => {
                let d = measure::distance(p[0], p[1], s);
                let dir = measure::direction_deg(p[0], p[1], s).map_or(String::new(), |a| format!("  ·  {:.1}°", a.rem_euclid(180.0)));
                format!("{}{dir}", length_text(d, s))
            }
            Tool::Angle if p.len() == 3 => measure::angle_at(p[0], p[1], p[2], s).map_or("–".into(), |a| format!("{a:.1}°")),
            Tool::Angle => "click where the second arm goes".into(),
            Tool::Profile => format!("{} long", length_text(measure::distance(p[0], p[1], s), s)),
            Tool::Region(k) => match &self.result {
                Some((_, _, _, Ok(Worked::Stats(st)))) => match (st.mean, st.std) {
                    (Some(m), Some(sd)) => format!("mean {}  ·  sd {}", number(m), number(sd)),
                    _ => "no pixels".into(),
                },
                _ => match k {
                    ShapeKind::Rect => format!("{} × {}", length_text(((p[1][0] - p[0][0]) * s.x).abs(), s), length_text(((p[1][1] - p[0][1]) * s.y).abs(), s)),
                    ShapeKind::Circle => format!("r {}", length_text((p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) * s.x, s)),
                    ShapeKind::Polygon => format!("{} corners", p.len()),
                },
            },
        }
    }

    /// The measurement as numbers for a table: each quantity's name, value and unit, unrounded.
    fn quantities(&self, s: &Scale) -> Vec<(&'static str, f64, String)> {
        let p = &self.pts;
        let deg = || "degrees".to_string();
        let unit = s.unit.clone();
        let mut q = Vec::new();
        if self.fft {
            let (calibrated, per_cycle) = recip_unit(s);
            let per = if calibrated { "1/nm" } else { "1/px" };
            match self.tool {
                Tool::Angle if p.len() == 3 => q.extend(measure::angle_at(p[0], p[1], p[2], &Scale::pixels()).map(|a| ("angle", a, deg()))),
                Tool::Angle => {}
                _ => {
                    let g = (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) * per_cycle;
                    q.push(("|g|", g, per.to_string()));
                    if g > 0.0 {
                        q.push(("spacing", 1.0 / g, if calibrated { "nm" } else { "px" }.to_string()));
                    }
                    q.extend(measure::direction_deg(p[0], p[1], &Scale::pixels()).map(|a| ("direction", a.rem_euclid(180.0), deg())));
                }
            }
            return q;
        }
        match self.tool {
            Tool::Distance | Tool::Profile => {
                q.push(("length", measure::distance(p[0], p[1], s), unit));
                q.extend(measure::direction_deg(p[0], p[1], s).map(|a| ("direction", a.rem_euclid(180.0), deg())));
            }
            Tool::Angle if p.len() == 3 => q.extend(measure::angle_at(p[0], p[1], p[2], s).map(|a| ("angle", a, deg()))),
            Tool::Angle => {}
            Tool::Region(k) => match &self.result {
                Some((_, _, _, Ok(Worked::Stats(st)))) => {
                    q.extend(st.mean.map(|m| ("mean", m, String::new())));
                    q.extend(st.std.map(|sd| ("sd", sd, String::new())));
                }
                _ => match k {
                    ShapeKind::Rect => {
                        q.push(("width", ((p[1][0] - p[0][0]) * s.x).abs(), unit.clone()));
                        q.push(("height", ((p[1][1] - p[0][1]) * s.y).abs(), unit));
                    }
                    ShapeKind::Circle => q.push(("radius", (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) * s.x, unit)),
                    ShapeKind::Polygon => q.push(("corners", p.len() as f64, String::new())),
                },
            },
        }
        q
    }

    /// The second half's result, if it is for the measurement's present shape.
    fn other_now(&self) -> Option<&Worked> {
        self.other.as_ref().filter(|r| r.1 == self.pts && r.2 == self.width).and_then(|r| r.3.as_ref().ok())
    }

    /// Work out the profile or statistics on one half (`side`) if the pixels or the shape changed.
    /// The measurement without what was worked out from the pixels (a profile can be a few
    /// hundred kB), which is worked out again when it is next drawn: for the undo history.
    fn bare(&self) -> Item {
        Item { tool: self.tool, pts: self.pts.clone(), colour: self.colour, width: self.width, result: None, other: None, fft: self.fft, spans: self.spans.clone() }
    }

    /// Whether what side `side` shows of it is out of date for the pixels `plane`.
    fn stale(&self, side: usize, plane: u64) -> bool {
        let slot = if side == 0 { &self.result } else { &self.other };
        matches!(self.tool, Tool::Profile | Tool::Region(_)) && !slot.as_ref().is_some_and(|r| r.0 == plane && r.1 == self.pts && r.2 == self.width)
    }

    fn put(&mut self, side: usize, made: Done) {
        if side == 0 {
            self.result = Some(made);
        } else {
            self.other = Some(made);
        }
    }

    /// Work out the profile or statistics now, on this thread.
    fn update(&mut self, side: usize, plane: u64, pixels: &Pixels, s: &Scale) {
        if self.stale(side, plane) {
            let done = self.work(pixels, s);
            self.put(side, (plane, self.pts.clone(), self.width, done));
        }
    }

    fn work(&self, pixels: &Pixels, s: &Scale) -> Result<Worked, String> {
        let k = pixels.step.max(1) as f64;
        let Some(frame) = pixels.frame() else { return Err("no pixels".into()) };
        match self.tool {
            Tool::Profile => {
                let mut req = ProfileRequest::new([self.pts[0][0] / k, self.pts[0][1] / k], [self.pts[1][0] / k, self.pts[1][1] / k]);
                req.width = self.width.max(1);
                let coarse = Scale { x: s.x * k, y: s.y * k, unit: s.unit.clone() };
                measure::line_profile(frame, pixels.w, pixels.h, &coarse, &req).map(|p| {
                    let repeat = measure::strongest_repeat(&p);
                    Worked::Profile(p, repeat)
                })
            }
            _ => {
                let r = self.rect();
                let sr = measure::Rect { x0: (r.x0 as f64 / k).floor() as isize, y0: (r.y0 as f64 / k).floor() as isize, x1: (r.x1 as f64 / k).ceil() as isize, y1: (r.y1 as f64 / k).ceil() as isize };
                match self.tool {
                    // A circle or polygon counts the pixels whose centres are inside it.
                    Tool::Region(kind @ (ShapeKind::Circle | ShapeKind::Polygon)) => {
                        let pts = &self.pts;
                        let inside = |x: usize, y: usize| shapes::contains(kind, pts, [(x as f64 + 0.5) * k, (y as f64 + 0.5) * k]);
                        measure::stats_where(frame, pixels.w, pixels.h, sr, &inside).map(Worked::Stats)
                    }
                    _ => measure::stats(frame, pixels.w, pixels.h, Some(sr)).map(Worked::Stats),
                }
            }
        }
    }
}

/// A profile or statistics being worked out off the window's thread, for one measurement's side:
/// its pixels and shape, and the answer once there. Worked out on the window's thread they took
/// 15-150 ms a frame on large images while a region was dragged or a video played.
struct Asked {
    plane: u64,
    pts: Vec<[f64; 2]>,
    width: usize,
    answer: Arc<std::sync::Mutex<Option<Result<Worked, String>>>>,
}

/// Bring `it`'s side `side` up to date with the pixels `plane`: take in an answer that has come,
/// and ask again, off the window's thread, if it is still out of date and nothing is on its way.
/// What was worked out last stays on show meanwhile.
fn ask(asked: &mut HashMap<(SetKey, usize, usize), Asked>, at: (SetKey, usize, usize), it: &mut Item, plane: u64, pixels: &Pixels, s: &Scale, ctx: &egui::Context) {
    let side = at.2;
    if let Some(a) = asked.get(&at) {
        let answer = a.answer.lock().unwrap().take();
        match answer {
            Some(done) => {
                let a = asked.remove(&at).unwrap();
                it.put(side, (a.plane, a.pts, a.width, done));
            }
            None => return,
        }
    }
    if !it.stale(side, plane) {
        return;
    }
    let answer = Arc::new(std::sync::Mutex::new(None));
    let (job, px, sc, out, c) = (it.bare(), pixels.clone(), s.clone(), answer.clone(), ctx.clone());
    rayon::spawn(move || {
        *out.lock().unwrap() = Some(job.work(&px, &sc));
        c.request_repaint();
    });
    asked.insert(at, Asked { plane, pts: it.pts.clone(), width: it.width, answer });
}

/// A measurement on the FFT in a few words: a distance as |g|, the spacing 1/|g| and its
/// direction; an angle in degrees.
/// Whether the image `s` is of has a pixel size, and the reciprocal units (1/nm, or 1/px) in a
/// cycle per pixel.
fn recip_unit(s: &Scale) -> (bool, f64) {
    match s.unit == "nm" && s.x > 0.0 {
        true => (true, 1.0 / s.x),
        false => (false, 1.0),
    }
}

/// A measurement on the FFT (points in cycles per pixel) in words, for an image of scale `s`.
fn recip_value(tool: Tool, p: &[[f64; 2]], s: &Scale) -> String {
    let (calibrated, per_cycle) = recip_unit(s);
    let unit = if calibrated { "nm" } else { "px" };
    match tool {
        Tool::Angle if p.len() == 3 => measure::angle_at(p[0], p[1], p[2], &Scale::pixels()).map_or("–".into(), |a| format!("{a:.1}°")),
        Tool::Angle => "–".into(),
        _ => {
            let g = (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) * per_cycle;
            if g <= 0.0 {
                return format!("|g| 0 /{unit}");
            }
            let dir = measure::direction_deg(p[0], p[1], &Scale::pixels()).map_or(String::new(), |a| format!("  ·  {:.1}°", a.rem_euclid(180.0)));
            let d = if calibrated { length_text(1.0 / g, &Scale::square(1.0, "nm")) } else { format!("{:.2} px", 1.0 / g) };
            format!("|g| {g:.3} /{unit}  ·  d {d}{dir}")
        }
    }
}

/// One measurement as it is drawn.
struct Drawn<'a> {
    tool: Tool,
    pts: &'a [[f64; 2]],
    colour: Color32,
    /// Profile: the width averaged across, in the units of `pts`.
    width: usize,
    /// Profile: the spans measured on its plot.
    spans: &'a [[f64; 2]],
    /// Its number and value.
    label: &'a str,
    /// Picked in the panel: drawn heavier.
    chosen: bool,
    /// A polygon still being clicked out.
    open: bool,
}

/// What a measurement draws, in screen points: measuring works its shapes out on screen from
/// one another. `to_scr` puts its points on screen and `zoom` is screen points per unit of them
/// (for a profile's band). Its handles are for the screen only, and so are a profile's spans,
/// which belong with the plot in the panel; the rest is kept for pictures.
fn marks_of(out: &mut Marks, m: &Drawn, zoom: f32, to_scr: &dyn Fn([f64; 2]) -> Pos2) {
    let c = m.colour;
    let width = if m.chosen { 2.2 } else { 1.6 };
    let pen = Pen::outlined(width, c);
    let q: Vec<Pos2> = m.pts.iter().map(|p| to_scr(*p)).collect();
    let label_at;
    match m.tool {
        Tool::Distance | Tool::Profile => {
            out.keep(Mark::Line { a: point(q[0]), b: point(q[1]), pen });
            if m.tool == Tool::Profile && m.width > 1 {
                // The band averaged across.
                let d = q[1] - q[0];
                let len = d.length().max(1e-3);
                let n = Vec2::new(-d.y, d.x) / len * (m.width as f32 * zoom / 2.0);
                for e in [n, -n] {
                    out.keep(Mark::Line { a: point(q[0] + e), b: point(q[1] + e), pen: Pen::outlined(1.0, c.gamma_multiply(0.6)) });
                }
            }
            if m.tool == Tool::Profile {
                spans_on_line(out, q[0], q[1], m.spans, c);
            }
            label_at = q[0].lerp(q[1], 0.5);
        }
        Tool::Angle => {
            for k in [1, 2] {
                out.keep(Mark::Line { a: point(q[0]), b: point(q[k]), pen });
            }
            // An arc at the corner.
            let (a1, a2) = ((q[1] - q[0]).angle(), (q[2] - q[0]).angle());
            let mut d = a2 - a1;
            while d > std::f32::consts::PI {
                d -= std::f32::consts::TAU;
            }
            while d < -std::f32::consts::PI {
                d += std::f32::consts::TAU;
            }
            let r = 22.0f32.min((q[1] - q[0]).length() * 0.5).min((q[2] - q[0]).length() * 0.5).max(6.0);
            let arc = (0..=16).map(|k| point(q[0] + Vec2::angled(a1 + d * k as f32 / 16.0) * r)).collect();
            out.keep(Mark::Poly { pts: arc, closed: false, pen: Pen::outlined(width, c) });
            label_at = q[0] + Vec2::angled(a1 + d / 2.0) * (r + 14.0);
        }
        Tool::Region(k) => {
            // As `shapes::draw` draws it with its handles, from where its points are on screen.
            let on = |p: &[f64; 2]| point(to_scr(*p));
            match k {
                ShapeKind::Circle => out.add(true, scene::shape(k, &[on(&m.pts[0]), on(&m.pts[1])], c, width, m.open)),
                _ => out.add(true, scene::shape(ShapeKind::Polygon, &shapes::outline(k, m.pts).iter().map(on).collect::<Vec<_>>(), c, width, m.open)),
            }
            out.add(false, shapes::handles(k, m.pts).iter().map(|h| Mark::Handle { between: [on(h), on(h)], colour: c }));
            let b = shapes::bounds(k, m.pts);
            label_at = to_scr([b[0], b[1]]) + Vec2::new(4.0, -10.0);
        }
    }
    // A region has its own handles.
    for h in q.iter().filter(|_| !matches!(m.tool, Tool::Region(_))) {
        out.live(Mark::Dot { at: point(*h), radius: if m.chosen { 4.0 } else { 3.0 }, colour: c });
    }
    let frame = LabelBox { inset: [4.0, 1.5], grow: [8.0, 3.0], rounding: 3.0, shade: 170 };
    out.keep(Mark::Label { at: point(label_at), text: m.label.to_string(), size: 12.0, colour: on_dark(c), place: Place::Right { by: 6.0 }, frame });
}

/// The measurements over a pane, in screen points: `to_scr` puts their points on screen, `zoom`
/// is screen points per unit of their points, `side` the half of a split, `open` a polygon
/// still being drawn. `map` is the colour map the pictures are in, which Auto colours stand out
/// from.
fn items_marks(list: &[Item], map: Colormap, chosen: Option<usize>, open: Option<usize>, zoom: f32, s: &Scale, side: usize, to_scr: &dyn Fn([f64; 2]) -> Pos2) -> Marks {
    let mut out = Marks::default();
    let colours = item_colours(list, map);
    for (n, it) in list.iter().enumerate() {
        let label = format!("{}  {}", n + 1, it.value_on(s, side));
        marks_of(&mut out, &Drawn { tool: it.tool, pts: &it.pts, colour: colours[n], width: it.width, spans: &it.spans, label: &label, chosen: chosen == Some(n), open: open == Some(n) }, zoom, to_scr);
    }
    out
}

/// The colour each measurement is drawn in: the one chosen for it, else, for Auto, the k-th of
/// the colours that stand out from the colour map `map` and from each other.
fn item_colours(list: &[Item], map: Colormap) -> Vec<Color32> {
    let auto = contrast_colours(map, list.len());
    list.iter().zip(auto).map(|(it, a)| it.colour.map_or(a, rgb)).collect()
}

/// The measurements of a picture, as `items_marks` gives them for the screen, with none chosen:
/// `to_pane` puts their points on a pane the picture's size, `zoom` is its points per image pixel.
pub(crate) fn shot_marks(shots: &[MeasureShot], zoom: f32, to_pane: &dyn Fn([f64; 2]) -> Pos2) -> Marks {
    let mut out = Marks::default();
    for m in shots {
        let colour = Color32::from_rgb(m.colour[0], m.colour[1], m.colour[2]);
        marks_of(&mut out, &Drawn { tool: m.tool, pts: &m.pts, colour, width: m.width, spans: &[], label: &m.label, chosen: false, open: false }, zoom, to_pane);
    }
    out
}

/// A ring on the line in the image where the pointer is on the plotted profile, at `q` on screen.
fn pointer_ring(q: Pos2) -> Mark {
    Mark::Circle { centre: point(q), radius: Radius::Points(6.0), pen: Pen { width: 1.6, colour: Color32::WHITE, outline: Some((3.0, Color32::from_black_alpha(170))) } }
}

impl App {
    /// The colour map the image's measurements stand out from: the main area's, which is the
    /// residual's when that is first.
    pub(crate) fn image_map(&self) -> Colormap {
        let residual = matches!(self.parts().0.first(), Some(Part::Image(crate::picture::compare::Which::Residual)));
        self.pic.disp.shown(if residual { Slot::ImageResidual } else { Slot::Image })
    }

    /// The same for the FFT's measurements, its spot marks and their rulers.
    pub(crate) fn fft_map(&self) -> Colormap {
        let signed = self.fft.current().is_some_and(|m| m.signed);
        self.pic.disp.shown(if signed { Slot::FftResidual } else { Slot::Fft })
    }

    /// The colour map a set of measurements stands out from.
    fn set_map(&self, on: u8) -> Colormap {
        match on {
            ON_FFT => self.fft_map(),
            ON_PATTERN => self.pic.disp.shown(Slot::Pattern),
            _ => self.image_map(),
        }
    }

    fn measure_image(&self) -> Option<Image> {
        let e = self.sel_entry()?;
        let k = (e.key, self.channel);
        let (w, h, scale) = self.layers.picture_size(k)?;
        let start = self.layers.line_start(k).map_or(Start::Channel(self.channel), Start::Box);
        Some((e.key, Where { start, size: (w, h, scale.map(f64::to_bits)) }))
    }

    /// An angle or polygon is being placed: one point follows the pointer.
    pub(crate) fn measure_placing(&self) -> bool {
        self.measure.open_angle.is_some() || self.measure.open_poly.is_some()
    }

    /// The FFT is in the main area (not log-polar), so measuring there is on the FFT.
    pub(crate) fn measure_on_fft(&self) -> bool {
        !self.fft.polar.on && matches!(self.parts().0.first(), Some(Part::Fft(_)))
    }

    /// The set measured in the main area now: on the FFT when it is there, on a 4D file's
    /// patterns when the pattern pane was the last one pressed, else on the image.
    fn measure_key(&self) -> Option<SetKey> {
        let on = if self.measure_on_fft() {
            ON_FFT
        } else if self.fourd_on() && self.fourd.on_pattern {
            ON_PATTERN
        } else {
            ON_IMAGE
        };
        Some((self.measure_image()?, on))
    }

    /// A press or drag on a 4D file's pattern pane, measuring there: points in pattern pixels.
    /// True if it was used, so that the pane doesn't take it.
    pub(crate) fn measure_input_pattern(&mut self, ui: &egui::Ui, resp: &egui::Response, to_pt: &dyn Fn(Pos2) -> [f64; 2], to_scr: &dyn Fn([f64; 2]) -> Pos2) -> bool {
        if self.measure_key().is_none_or(|k| k.1 != ON_PATTERN) {
            return false;
        }
        self.measure_input_on(ui, resp, false, to_pt, to_scr)
    }

    /// A 4D file's measurements on its patterns, over the pattern pane.
    pub(crate) fn measure_draw_pattern(&self, ui: &egui::Ui, rect: Rect, zoom: f32, to_scr: &dyn Fn([f64; 2]) -> Pos2) {
        let Some(image) = self.measure_image() else { return };
        let Some(list) = self.measure.sets.get(&(image, ON_PATTERN)) else { return };
        let chosen = self.measure.chosen.filter(|_| self.measure_key() == Some((image, ON_PATTERN)));
        let s = self.fourd_pattern_scale();
        scene::paint_on_screen(&ui.painter_at(rect), &OnScreen::points(rect), items_marks(list, self.pic.disp.shown(Slot::Pattern), chosen, None, zoom, &s, 0, to_scr).all());
    }

    /// The measurements in the main area.
    fn measurements(&self) -> &[Item] {
        self.measure_key().and_then(|k| self.measure.sets.get(&k)).map_or(&[], |v| v.as_slice())
    }

    /// Forget which measurement is chosen, dragged or waiting for its second arm when another
    /// image, or its FFT, comes into the main area: those are places in the old list.
    fn measure_follow_image(&mut self, image: SetKey) {
        let m = &mut self.measure;
        if m.for_image != Some(image) {
            m.for_image = Some(image);
            m.chosen = None;
            m.drag = None;
            m.open_angle = None;
            m.drawing_angle = false;
            m.creating = false;
            m.open_poly = None;
            m.moving = None;
        }
    }

    /// The measurements of the image on screen, for a picture of one pane. `side` 1 is the right
    /// half of a split, whose regions give their own statistics.
    /// Region statistics are worked out again on `pixels`, the picture being exported, so that a
    /// label never shows another version's numbers.
    pub(crate) fn measure_shots(&self, pixels: &Pixels, nm_per_px: Option<f64>) -> Vec<MeasureShot> {
        let s = scale_of(nm_per_px);
        let list = self.measure_image().and_then(|k| self.measure.sets.get(&(k, ON_IMAGE))).map_or(&[][..], |v| v.as_slice());
        let colours = item_colours(list, self.image_map());
        list.iter()
            .enumerate()
            .filter(|(n, it)| (it.tool != Tool::Angle || it.pts.len() == 3) && (it.tool != Tool::Region(ShapeKind::Polygon) || (it.pts.len() >= 3 && self.measure.open_poly != Some(*n))))
            .map(|(n, it)| {
                let c = colours[n];
                let mut own = it.clone();
                own.result = None;
                own.update(0, 0, pixels, &s);
                MeasureShot { tool: it.tool, pts: it.pts.clone(), colour: [c.r(), c.g(), c.b()], label: format!("{}  {}", n + 1, own.value(&s)), width: it.width }
            })
            .collect()
    }

    /// There are measurements on this image, or a tool is out: the panel shows.
    pub(crate) fn measure_panel_wanted(&self) -> bool {
        self.measure.tool.is_some() || !self.measurements().is_empty() || self.measure.set_scale
    }

    /// The lattices of the layers on this image (FFT peak masks, Bragg), switched on, in stack
    /// order, each as its reciprocal basis.
    pub(crate) fn lattices(&self, key: u64) -> Vec<[[f64; 2]; 2]> {
        self.layers.rows((key, self.channel)).iter().filter(|l| l.on).flat_map(|l| l.filter.lattices(&l.params)).collect()
    }

    /// The first lattice's two spacings and the angle between its spots, for the Measure panel.
    fn lattice_line(&self, key: u64, s: &Scale) -> Option<String> {
        let lat = self.lattices(key).into_iter().next()?;
        let d = |g: [f64; 2]| 1.0 / g[0].hypot(g[1]);
        let angle = |g: [f64; 2]| g[1].atan2(g[0]).to_degrees();
        let between = (angle(lat[0]) - angle(lat[1])).abs() % 180.0;
        Some(format!("Lattice  {}  ·  {}  ·  {:.1}°", length_text(d(lat[0]), s), length_text(d(lat[1]), s), between.min(180.0 - between)))
    }

    /// This image's measurements on itself and on its FFT, for the undo history.
    pub(crate) fn measure_snapshot(&self, image: (u64, usize)) -> Lists<Vec<Item>> {
        let mut out: Lists<Vec<Item>> = self.measure.sets.iter().filter(|(k, l)| k.0.0 == image.0 && k.0.1.start == Start::Channel(image.1) && k.1 != ON_PATTERN && !l.is_empty()).map(|(k, l)| (k.0.1, k.1, l.iter().map(Item::bare).collect())).collect();
        out.sort_by_key(|(w, on, _)| (*w, *on));
        out
    }

    /// The same, without copying them, for its fingerprint.
    pub(crate) fn measure_refs(&self, image: (u64, usize)) -> Lists<&[Item]> {
        let mut out: Lists<&[Item]> = self.measure.sets.iter().filter(|(k, l)| k.0.0 == image.0 && k.0.1.start == Start::Channel(image.1) && k.1 != ON_PATTERN && !l.is_empty()).map(|(k, l)| (k.0.1, k.1, l.as_slice())).collect();
        out.sort_by_key(|(w, on, _)| (*w, *on));
        out
    }

    /// Every measurement list of a file, by line, size and image or FFT, for the undo history.
    pub(crate) fn measure_snapshot_file(&self, file: u64) -> Lists<Vec<Item>> {
        let mut out: Lists<Vec<Item>> = self.measure.sets.iter().filter(|(k, l)| k.0.0 == file && !l.is_empty()).map(|(k, l)| (k.0.1, k.1, l.iter().map(Item::bare).collect())).collect();
        out.sort_by_key(|(w, on, _)| (*w, *on));
        out
    }

    /// The same, without copying them, for its fingerprint.
    pub(crate) fn measure_refs_file(&self, file: u64) -> Lists<&[Item]> {
        let mut out: Lists<&[Item]> = self.measure.sets.iter().filter(|(k, l)| k.0.0 == file && !l.is_empty()).map(|(k, l)| (k.0.1, k.1, l.as_slice())).collect();
        out.sort_by_key(|(w, on, _)| (*w, *on));
        out
    }

    /// Put back a file's measurements from the undo history.
    pub(crate) fn measure_restore_file(&mut self, file: u64, sets: Lists<Vec<Item>>) {
        self.measure.sets.retain(|k, _| k.0.0 != file);
        for (w, on, l) in sets {
            self.measure.sets.insert(((file, w), on), l);
        }
        self.measure_idle();
    }

    /// Put back a channel's measurements from the undo history.
    pub(crate) fn measure_restore(&mut self, image: (u64, usize), sets: Lists<Vec<Item>>) {
        self.measure.sets.retain(|k, _| !(k.0.0 == image.0 && k.0.1.start == Start::Channel(image.1) && k.1 != ON_PATTERN));
        for (w, on, l) in sets {
            self.measure.sets.insert(((image.0, w), on), l);
        }
        self.measure_idle();
    }

    /// What was chosen, dragged or being drawn may be gone.
    fn measure_idle(&mut self) {
        self.measure.chosen = None;
        self.measure.plotted = None;
        self.measure.drag = None;
        self.measure.open_angle = None;
        self.measure.open_poly = None;
        self.measure.moving = None;
        self.measure.menu = None;
        self.measure.drawing_angle = false;
        self.measure.creating = false;
    }

    /// The image shown, its pixel size set by hand if there is one.
    pub(crate) fn with_hand_scale(&self, l: Arc<Loaded>) -> Arc<Loaded> {
        match self.hand_scales.of(&l) {
            Some(nm) => Arc::new(l.with_pixel_size(nm)),
            None => l,
        }
    }

    /// Set scale, at the top of the Measure panel.
    fn set_scale_section(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let Some(sel) = self.sel_entry().map(|e| e.key) else { return };
        // The image as read, with its own calibration: what a rule for images like it is matched on.
        let Some(Ok(own)) = self.loader.get(sel, self.channel) else { return };
        let by_hand = self.hand_scales.of(&own);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Set scale").size(12.5).strong().color(p.text));
            for (i, name) in ["Spot", "Line", "Pixel size", "Lattice"].iter().enumerate() {
                if ui.selectable_label(self.measure.scale_how == i, *name).clicked() {
                    self.measure.scale_how = i;
                }
            }
            if ui.small_button("×").on_hover_text("Close").clicked() {
                self.measure.set_scale = false;
            }
        });
        let now = match (by_hand, own.meta.scale) {
            (Some(nm), _) => format!("{} nm a pixel, set by hand", number(nm)),
            (None, Some(s)) => format!("{} {} a pixel, from the file", number(s), own.meta.unit),
            (None, None) => "No pixel size".to_string(),
        };
        ui.label(RichText::new(now).size(11.0).color(p.text2));
        // What the known length is set against.
        let (measured, what, label) = match self.measure.scale_how {
            0 => {
                let g = self.marks_image().and_then(|im| self.marks.of(im).last().map(|m| m.f[0].hypot(m.f[1])));
                (g, g.map_or("Click an FFT spot".to_string(), |g| format!("Spot: {} px", number(1.0 / g))), "Spacing")
            }
            1 => {
                let lines: Vec<&Item> = self.measure_image().and_then(|im| self.measure.sets.get(&(im, ON_IMAGE))).map_or(vec![], |l| l.iter().filter(|i| i.tool == Tool::Distance && i.pts.len() == 2).collect());
                let pick = self.measure.chosen.and_then(|c| self.measure_image().and_then(|im| self.measure.sets.get(&(im, ON_IMAGE)))?.get(c)).filter(|i| i.tool == Tool::Distance && i.pts.len() == 2).or(lines.last().copied());
                let len = pick.map(|i| (i.pts[1][0] - i.pts[0][0]).hypot(i.pts[1][1] - i.pts[0][1]));
                (len, len.map_or("Draw a Distance".to_string(), |l| format!("Line: {} px", number(l))), "Length")
            }
            3 => {
                let d = self.lattices(sel).first().and_then(fsb_engine::layers::spacing_of);
                (d.map(|d| 1.0 / d), d.map_or("Fit a lattice in the FFT peak mask".to_string(), |d| format!("Lattice: {} px", number(d))), "Spacing")
            }
            _ => (None, String::new(), "Pixel size"),
        };
        let mut set = None;
        ui.horizontal(|ui| {
            if !what.is_empty() {
                ui.label(RichText::new(what).size(11.5).color(p.text));
            }
            ui.label(RichText::new(label).size(11.5).color(p.text2));
            let r = ui.add(egui::TextEdit::singleline(&mut self.measure.scale_text).desired_width(64.0));
            ui.label(RichText::new("nm").size(11.5).color(p.text2));
            let typed = self.measure.scale_text.trim().replace(',', ".").parse::<f64>().ok();
            let nm = typed.and_then(|t| pixel_size_from(self.measure.scale_how, measured, t));
            // A spot or a line measured on a binned result: its pixels are larger than the file's.
            let nm = if self.measure.scale_how < 2 { nm.map(|n| n / self.pic.result_growth(&own)) } else { nm };
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if (ui.add_enabled(nm.is_some(), egui::Button::new("Set")).clicked() || enter) && nm.is_some() {
                set = nm;
            }
        });
        let mut clear = false;
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.measure.scale_alike, "All like it in this folder");
            clear = ui.add_enabled(by_hand.is_some(), egui::Button::new("From file").small()).clicked();
        });
        if let Some(nm) = set {
            self.hand_scales.set(&own, nm, self.measure.scale_alike);
        }
        if clear {
            self.hand_scales.clear(&own);
        }
        if set.is_some() || clear {
            self.hand_scales.set_on = Some(own.key);
            self.rescaled(own);
        }
        ui.separator();
    }

    /// The Measure button on the tools bar, and its menu.
    pub(crate) fn measure_button(&mut self, ui: &mut egui::Ui) {
        let label = match self.measure.tool {
            Some(t) => format!("Measure: {}", t.name()),
            None => "Measure".to_string(),
        };
        let text = if self.measure.tool.is_some() { RichText::new(label).color(self.pal.accent) } else { RichText::new(label) };
        ui.menu_button(text, |ui| {
            ui.set_min_width(200.0);
            for t in Tool::ALL {
                if ui.selectable_label(self.measure.tool == Some(t), t.name()).clicked() {
                    self.measure.tool = if self.measure.tool == Some(t) { None } else { Some(t) };
                    ui.close();
                }
            }
            ui.separator();
            if ui.selectable_label(self.measure.set_scale, "Set scale").clicked() {
                self.measure.set_scale = !self.measure.set_scale;
                ui.close();
            }
        });
    }

    /// Remove every measurement on this image.
    fn measure_clear(&mut self) {
        if let Some(k) = self.measure_key() {
            self.measure.sets.remove(&k);
        }
        self.measure.chosen = None;
        self.measure.drag = None;
        self.measure.open_angle = None;
        self.measure.menu = None;
        self.measure.drawing_angle = false;
        self.measure.creating = false;
        self.measure.open_poly = None;
        self.measure.moving = None;
    }

    /// A press or drag on the image. True if it was used, so that the image doesn't pan.
    pub(crate) fn measure_input(&mut self, ui: &egui::Ui, resp: &egui::Response, pane: &ImagePane) -> bool {
        if !pane.main || self.measure_on_fft() {
            return false;
        }
        let to_img = |q: Pos2| {
            let v = pane.view.to_image(pane.rect, q);
            [v.x.clamp(0.0, pane.w as f32) as f64, v.y.clamp(0.0, pane.h as f32) as f64]
        };
        let to_scr = |p: [f64; 2]| pane.view.to_screen(pane.rect, Vec2::new(p[0] as f32, p[1] as f32));
        self.measure_input_on(ui, resp, false, &to_img, &to_scr)
    }

    /// A press or drag on the FFT in the main area. True if it was used, so that it doesn't pan.
    /// `unit`: the FFT's reciprocal units (1/nm, or 1/px) in a cycle per pixel.
    pub(crate) fn measure_input_fft(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, v: &FftView, unit: f64) -> bool {
        if !self.measure_on_fft() {
            return false;
        }
        let to_c = |q: Pos2| {
            let g = v.to_g(rect, q);
            [g[0] / unit, g[1] / unit]
        };
        let to_scr = |c: [f64; 2]| v.to_screen(rect, [c[0] * unit, c[1] * unit]);
        self.measure_input_on(ui, resp, true, &to_c, &to_scr)
    }

    /// Measuring with the pointer, in points that `to_pt` and `to_scr` convert: image pixels, or
    /// spatial frequencies on the FFT (`recip`).
    fn measure_input_on(&mut self, ui: &egui::Ui, resp: &egui::Response, fft: bool, to_img: &dyn Fn(Pos2) -> [f64; 2], to_scr: &dyn Fn([f64; 2]) -> Pos2) -> bool {
        if (self.measure.tool.is_some() || self.measure.open_poly.is_some()) && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            // Esc drops a polygon being drawn; with none, it puts the tool away.
            if !self.drop_open_poly() {
                self.measure.tool = None;
            }
            self.drop_open_angle();
        }
        let Some(key) = self.measure_key() else { return false };
        self.measure_follow_image(key);
        // Profiles and regions read pixels, so only Distance and Angle work on the FFT and on a
        // 4D file's patterns.
        let tool = self.measure.tool.filter(|t| (!fft && key.1 != ON_PATTERN) || matches!(t, Tool::Distance | Tool::Angle));
        let list = self.measure.sets.entry(key).or_default();
        // Right-click: on a measurement, pick it and open its menu; elsewhere, put the tool away.
        if resp.secondary_clicked() {
            if let Some(q) = resp.interact_pointer_pos() {
                if let Some(i) = hit(list, q, to_scr) {
                    self.measure.chosen = Some(i);
                    self.measure.menu = Some((i, q));
                    self.measure.took_right = true;
                } else if self.measure.tool.is_some() || self.measure.open_angle.is_some() || self.measure.open_poly.is_some() {
                    self.measure.tool = None;
                    self.measure.took_right = true;
                    self.drop_open_angle();
                    self.drop_open_poly();
                    return true;
                }
            }
        }
        // An angle waiting for its second arm follows the pointer until a click places it.
        if let Some(i) = self.measure.open_angle {
            if let (Some(item), Some(q)) = (list.get_mut(i), resp.hover_pos()) {
                if item.pts.len() == 3 {
                    item.pts[2] = to_img(q);
                }
            }
            if resp.clicked() {
                self.measure.open_angle = None;
                return true;
            }
        }
        let list = self.measure.sets.entry(key).or_default();
        // A polygon being clicked out: its last corner follows the pointer; a click adds a corner,
        // and a click on the first corner or a double-click closes it.
        if let Some(i) = self.measure.open_poly {
            let Some(item) = list.get_mut(i) else {
                self.measure.open_poly = None;
                return true;
            };
            if let Some(q) = resp.hover_pos() {
                if let Some(last) = item.pts.last_mut() {
                    *last = to_img(q);
                }
            }
            if resp.clicked() {
                let q = resp.interact_pointer_pos().unwrap_or_default();
                let on_first = item.pts.len() >= 4 && to_scr(item.pts[0]).distance(q) <= GRAB;
                if resp.double_clicked() || on_first {
                    item.pts.pop();
                    // The double-click's first click left a corner on the same spot.
                    if resp.double_clicked() && item.pts.len() >= 2 && to_scr(item.pts[item.pts.len() - 1]).distance(to_scr(item.pts[item.pts.len() - 2])) < MIN_DRAG {
                        item.pts.pop();
                    }
                    self.measure.open_poly = None;
                    if item.pts.len() < 3 {
                        list.remove(i);
                        self.measure.chosen = None;
                    }
                } else {
                    item.pts.push(to_img(q));
                }
            }
            return true;
        }
        if tool == Some(Tool::Region(ShapeKind::Polygon)) && resp.clicked() {
            if let Some(q) = resp.interact_pointer_pos() {
                if let Some(i) = hit(list, q, to_scr) {
                    self.measure.chosen = Some(i);
                } else {
                    let a = to_img(q);
                    list.push(Item { tool: Tool::Region(ShapeKind::Polygon), pts: vec![a, a], colour: None, width: 1, result: None, other: None, fft, spans: Vec::new() });
                    self.measure.open_poly = Some(list.len() - 1);
                    self.measure.chosen = Some(list.len() - 1);
                }
            }
            return true;
        }
        if resp.drag_started_by(egui::PointerButton::Primary) {
            let start = ui.input(|i| i.pointer.press_origin()).unwrap_or_default();
            // A handle of an existing measurement is picked up first.
            let mut best: Option<(f32, usize, usize)> = None;
            for (i, it) in list.iter().enumerate() {
                let grips = match it.tool {
                    Tool::Region(k) => shapes::handles(k, &it.pts),
                    _ => it.pts.clone(),
                };
                for (j, p) in grips.iter().enumerate() {
                    let d = to_scr(*p).distance(start);
                    if d <= GRAB && best.is_none_or(|b| d < b.0) {
                        best = Some((d, i, j));
                    }
                }
            }
            // Then a region the drag starts inside, which moves whole.
            let inside = || list.iter().rposition(|it| matches!(it.tool, Tool::Region(k) if shapes::contains(k, &it.pts, to_img(start))));
            if let Some((_, i, j)) = best {
                self.measure.drag = Some((i, j));
                self.measure.chosen = Some(i);
            } else if let Some(i) = inside() {
                self.measure.moving = Some((i, to_img(start)));
                self.measure.chosen = Some(i);
            } else if let Some(t) = tool.filter(|t| *t != Tool::Region(ShapeKind::Polygon)) {
                let a = to_img(start);
                let pts = if t == Tool::Angle { vec![a, a, a] } else { vec![a, a] };
                list.push(Item { tool: t, pts, colour: None, width: 1, result: None, other: None, fft, spans: Vec::new() });
                self.measure.drawing_angle = t == Tool::Angle;
                self.measure.creating = true;
                // The handle the drag pulls: a rectangle's far corner, a circle's rim, a line's end.
                let j = match t {
                    Tool::Region(ShapeKind::Rect) => 2,
                    Tool::Region(_) => 0,
                    _ => 1,
                };
                self.measure.drag = Some((list.len() - 1, j));
                self.measure.chosen = Some(list.len() - 1);
            }
        }
        if let Some((i, from)) = self.measure.moving {
            if let (Some(item), Some(q)) = (list.get_mut(i), resp.interact_pointer_pos()) {
                if resp.dragged_by(egui::PointerButton::Primary) {
                    let p = to_img(q);
                    shapes::translate(&mut item.pts, [p[0] - from[0], p[1] - from[1]]);
                    self.measure.moving = Some((i, p));
                }
            }
            if resp.drag_stopped() {
                self.measure.moving = None;
            }
            return true;
        }
        let Some((i, j)) = self.measure.drag else { return tool.is_some() || self.measure.open_angle.is_some() };
        if let (Some(item), Some(q)) = (list.get_mut(i).filter(|it| matches!(it.tool, Tool::Region(_)) || j < it.pts.len()), resp.interact_pointer_pos()) {
            if resp.dragged_by(egui::PointerButton::Primary) {
                match item.tool {
                    Tool::Region(k) => shapes::move_handle(k, &mut item.pts, j, to_img(q)),
                    _ => item.pts[j] = to_img(q),
                }
                if self.measure.drawing_angle {
                    // Still drawing the first arm: the second lies along it until released.
                    item.pts[2] = item.pts[1];
                }
            }
        }
        if resp.drag_stopped() {
            self.measure.drag = None;
            if let Some(item) = list.get(i) {
                let size = to_scr(item.pts[0]).distance(to_scr(item.pts[1]));
                if size < MIN_DRAG && self.measure.creating {
                    // A click, not a drag: no measurement.
                    list.remove(i);
                    self.measure.chosen = None;
                } else if self.measure.drawing_angle {
                    self.measure.open_angle = Some(i);
                }
            }
            self.measure.drawing_angle = false;
            self.measure.creating = false;
        }
        true
    }

    /// Drop a polygon being drawn. Returns whether there was one.
    fn drop_open_poly(&mut self) -> bool {
        let (Some(i), Some(k)) = (self.measure.open_poly.take(), self.measure_key()) else { return false };
        if let Some(list) = self.measure.sets.get_mut(&k) {
            if i < list.len() {
                list.remove(i);
            }
        }
        self.measure.chosen = None;
        true
    }

    fn drop_open_angle(&mut self) {
        if let (Some(i), Some(k)) = (self.measure.open_angle.take(), self.measure_key()) {
            if let Some(list) = self.measure.sets.get_mut(&k) {
                if i < list.len() {
                    list.remove(i);
                }
            }
            self.measure.chosen = None;
        }
    }

    /// What the measurements draw over the image, in screen points. The first main pane works
    /// out profiles and statistics from its own pixels.
    pub(crate) fn measure_marks(&mut self, ctx: &egui::Context, pane: &ImagePane, shown: Option<&Shown>) -> Marks {
        let Some(image) = self.measure_image() else { return Marks::default() };
        let s = scale_of(pane.nm_per_px);
        // The chosen one is picked out only where measuring happens.
        let here = self.measure_key() == Some((image, ON_IMAGE));
        let map = self.image_map();
        let Some(list) = self.measure.sets.get_mut(&(image, ON_IMAGE)) else { return Marks::default() };
        let side = shown.map_or(0, |sh| sh.side);
        if let Some(sh) = shown.filter(|sh| sh.side < 2) {
            for (i, it) in list.iter_mut().enumerate() {
                ask(&mut self.measure.asked, ((image, ON_IMAGE), i, sh.side), it, sh.plane, sh.pixels, &s, ctx);
            }
            self.measure.scale = Some(s.clone());
        }
        let to_scr = |p: [f64; 2]| pane.view.to_screen(pane.rect, Vec2::new(p[0] as f32, p[1] as f32));
        let chosen = self.measure.chosen.filter(|_| here);
        let mut out = items_marks(list, map, chosen, self.measure.open_poly.filter(|_| here), pane.view.zoom, &s, side, &to_scr);
        // Where the pointer is on the plotted profile.
        if let (Some(t), Some(it)) = (self.measure.hover, self.measure.plotted.filter(|_| here).and_then(|i| list.get(i)).filter(|it| it.tool == Tool::Profile)) {
            let p = [it.pts[0][0] + (it.pts[1][0] - it.pts[0][0]) * t, it.pts[0][1] + (it.pts[1][1] - it.pts[0][1]) * t];
            out.live(pointer_ring(to_scr(p)));
        }
        out
    }

    /// The FFT's measurements, over the FFT in the main area.
    /// `unit` as for `measure_input_fft`.
    pub(crate) fn measure_draw_fft(&self, ui: &egui::Ui, rect: Rect, v: &FftView, unit: f64) {
        let Some(image) = self.measure_image() else { return };
        let Some(list) = self.measure.sets.get(&(image, ON_FFT)) else { return };
        let to_scr = |c: [f64; 2]| v.to_screen(rect, [c[0] * unit, c[1] * unit]);
        let chosen = self.measure.chosen.filter(|_| self.measure_key() == Some((image, ON_FFT)));
        let s = if unit != 1.0 { Scale::square(1.0 / unit, "nm") } else { Scale::pixels() };
        scene::paint_on_screen(&ui.painter_at(rect), &OnScreen::points(rect), items_marks(list, self.fft_map(), chosen, None, 1.0, &s, 0, &to_scr).all());
    }

    /// The measurements panel under the image: a row per measurement, and the chosen profile.
    pub(crate) fn measure_panel(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        if self.measure.set_scale {
            self.set_scale_section(ui);
        }
        let Some(image) = self.measure_key() else { return };
        self.measure_follow_image(image);
        let s = if image.1 == ON_PATTERN { self.fourd_pattern_scale() } else { self.measure.scale.clone().unwrap_or_else(Scale::pixels) };
        self.measure.hover = None;
        let mut remove = None;
        let mut recolour: Option<(usize, Option<[u8; 3]>)> = None;
        let map = self.set_map(image.1);
        let mut chosen = self.measure.chosen;
        let mut copy: Option<String> = None;
        let tool = self.measure.tool;
        // In Split image both halves are measured: Before on the left, After on the right.
        let split = self.pic.cmp.probe.is_some() && self.pic.cmp.mode == crate::picture::compare::ViewMode::SplitImage;
        let mut clear = false;
        let mut table: Option<(&'static str, String)> = None;
        if let Some(t) = (image.1 == ON_IMAGE).then(|| self.lattice_line(image.0 .0, &s)).flatten() {
            ui.label(RichText::new(t).size(11.5).color(p.text2));
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("Measurements").size(12.5).strong().color(p.text));
            if let Some(t) = tool {
                ui.label(RichText::new(t.name()).size(11.0).color(p.text2));
            }
            let any = self.measure.sets.get(&image).is_some_and(|l| !l.is_empty());
            clear = ui.add_enabled(any, egui::Button::new("Clear all").small()).clicked();
            if ui.add_enabled(any, egui::Button::new("Save CSV…").small()).clicked() {
                // One row per quantity, as numbers: a measurement can have several (a line's length
                // and direction).
                let rows: Vec<Vec<String>> = self.measure.sets.get(&image).map_or(vec![], |l| {
                    l.iter().enumerate().flat_map(|(n, it)| it.quantities(&s).into_iter().map(move |(what, v, unit)| vec![(n + 1).to_string(), it.tool.name().to_string(), what.to_string(), v.to_string(), unit])).collect()
                });
                table = Some(("measurements", crate::out::csv_out::csv(&["number", "tool", "quantity", "value", "unit"], &rows)));
            }
        });
        if let Some((what, text)) = table.take() {
            self.save_csv(what, text);
        }
        if clear {
            self.measure_clear();
            return;
        }
        // The menu of a right-clicked measurement, or of the number in the list.
        if let Some((i, at)) = self.measure.menu {
            let (current, auto) = {
                let list = self.measure.sets.get(&image).map_or(&[][..], |l| l.as_slice());
                (list.get(i).and_then(|it| it.colour), contrast_colours(map, i + 1).pop().unwrap_or(Color32::WHITE))
            };
            let area = egui::Area::new(egui::Id::unique("measure menu")).order(egui::Order::Foreground).fixed_pos(at).show(ui.ctx(), |ui| {
                egui::Frame::menu(ui.style()).show(ui, |ui| colours::colour_menu(ui, current, auto)).inner
            });
            let (pick, delete) = area.inner;
            self.layers.note_rect("measure_delete", delete);
            let outside = ui.input(|q| q.pointer.any_pressed() && q.pointer.interact_pos().is_some_and(|x| !area.response.rect.contains(x)));
            match pick {
                Some(Pick::Delete) => remove = Some(i),
                Some(Pick::Colour(c)) => recolour = Some((i, c)),
                None => {}
            }
            if pick.is_some() {
                self.measure.menu = None;
            } else if outside || ui.input(|q| q.key_pressed(egui::Key::Escape)) {
                self.measure.menu = None;
            }
        }
        let Some(list) = self.measure.sets.get_mut(&image) else { return };
        if let Some((i, c)) = recolour {
            if let Some(it) = list.get_mut(i) {
                it.colour = c;
            }
        }
        let colours = item_colours(list, map);
        // Delete removes the chosen measurement, unless a text box has the keys.
        if !ui.ctx().text_edit_focused() && ui.input(|i| i.key_pressed(egui::Key::Delete)) {
            remove = chosen.filter(|c| *c < list.len());
        }
        // Which profile is plotted: the chosen one if it is a profile, else the one plotted last,
        // else the newest.
        let profiles: Vec<usize> = list.iter().enumerate().filter(|(_, it)| it.tool == Tool::Profile).map(|(i, _)| i).collect();
        let mut plotted = chosen.filter(|c| profiles.contains(c)).or(self.measure.plotted.filter(|c| profiles.contains(c))).or(profiles.last().copied());
        let full = ui.available_rect_before_wrap();
        let list_w = if plotted.is_some() { (full.width() * 0.36).clamp(200.0, 460.0).min(full.width()) } else { full.width() };
        let list_rect = Rect::from_min_size(full.min, Vec2::new(list_w, full.height()));
        let plot_rect = Rect::from_min_max(Pos2::new(full.left() + list_w + 12.0, full.top()), full.max);
        ui.scope_builder(egui::UiBuilder::new().max_rect(list_rect), |ui| {
            egui::ScrollArea::vertical().id_salt("measure list").auto_shrink([false, false]).show(ui, |ui| {
                for (n, it) in list.iter_mut().enumerate() {
                    // Wrapped, so that a long row keeps its × on screen.
                    ui.horizontal_wrapped(|ui| {
                        let c = colours[n];
                        // The number is the measurement's colour: it opens the colours.
                        let digit = ui.add(egui::Button::new(RichText::new(format!("{}", n + 1)).size(12.0).strong().color(c)).frame(false)).on_hover_cursor(egui::CursorIcon::PointingHand);
                        if digit.clicked() {
                            self.measure.menu = Some((n, digit.rect.left_bottom()));
                            chosen = Some(n);
                        }
                        let pick = ui.selectable_label(chosen == Some(n), RichText::new(it.tool.name()).size(12.0).color(c));
                        if pick.clicked() {
                            chosen = Some(n);
                        }
                        ui.label(RichText::new(it.value(&s)).size(12.0).color(p.text));
                        if let Some((_, _, _, Ok(Worked::Stats(st)))) = &it.result {
                            if let (Some(lo), Some(hi)) = (st.min, st.max) {
                                ui.label(RichText::new(format!("min {}  max {}  ·  {} px", number(lo), number(hi), st.count)).size(11.0).color(p.text2));
                            }
                        }
                        if let (true, Some(Worked::Stats(st))) = (split, it.other_now()) {
                            if let (Some(m), Some(sd)) = (st.mean, st.std) {
                                ui.label(RichText::new(format!("After: mean {}  ·  sd {}", number(m), number(sd))).size(11.0).color(p.accent));
                            }
                        }
                        if it.tool == Tool::Profile {
                            let mut w = it.width.max(1);
                            if ui.add(egui::DragValue::new(&mut w).range(1..=200).suffix(" px wide")).changed() {
                                it.width = w;
                            }
                        }
                        if ui.small_button("×").on_hover_text("Delete").clicked() {
                            remove = Some(n);
                        }
                    });
                }
            });
        });
        if let Some(i) = plotted.filter(|_| plot_rect.width() > 60.0) {
            ui.scope_builder(egui::UiBuilder::new().max_rect(plot_rect), |ui| {
                // With several profiles, one button each, in its colour, says which is plotted.
                ui.horizontal(|ui| {
                    if profiles.len() > 1 {
                        for &k in &profiles {
                            let c = colours[k];
                            if ui.selectable_label(k == i, RichText::new(format!("{}", k + 1)).size(12.0).strong().color(c)).clicked() {
                                plotted = Some(k);
                                chosen = Some(k);
                            }
                        }
                        ui.separator();
                    }
                    if let Some((_, _, _, Ok(Worked::Profile(prof, repeat)))) = &list[i].result {
                        if let Some((period, cycles)) = *repeat {
                            let unit_s = if prof.unit == "nm" { Scale::square(1.0, "nm") } else { Scale::pixels() };
                            ui.label(RichText::new(format!("Strongest repeat {}  ({cycles:.1}×)", length_text(period, &unit_s))).size(11.5).color(p.text));
                        }
                        if ui.small_button("Copy values").clicked() {
                            let mut text = format!("distance ({})\tvalue\n", prof.unit);
                            for (x, v) in prof.position.iter().zip(&prof.value) {
                                text += &format!("{x}\t{v}\n");
                            }
                            copy = Some(text);
                        }
                        if ui.small_button("Save CSV…").clicked() {
                            let rows: Vec<Vec<String>> = prof.position.iter().zip(&prof.value).map(|(x, v)| vec![x.to_string(), v.to_string()]).collect();
                            table = Some(("profile", crate::out::csv_out::csv(&[&format!("distance ({})", prof.unit), "value"], &rows)));
                        }
                    }
                    if !list[i].spans.is_empty() && ui.small_button("Clear spans").clicked() {
                        list[i].spans.clear();
                    }
                });
                let Some(it) = list.get_mut(i) else { return };
                let colour = colours[i];
                let after = match it.other_now() {
                    Some(Worked::Profile(a, _)) if split => Some(a.clone()),
                    _ => None,
                };
                match &it.result {
                    Some((_, _, _, Ok(Worked::Profile(prof, _)))) => {
                        // The plot takes exactly the height left, so the panel never grows to fit it.
                        if let Some(t) = profile_plot(ui, &p, prof, after.as_ref(), colour, &mut it.spans) {
                            self.measure.hover = Some(t);
                        }
                    }
                    Some((_, _, _, Err(e))) => {
                        ui.label(RichText::new(e).size(11.5).color(p.warn));
                    }
                    _ => {}
                }
            });
        }
        ui.advance_cursor_after_rect(full);
        if let Some(n) = remove.filter(|n| *n < list.len()) {
            list.remove(n);
            self.measure.menu = None;
            self.measure.open_poly = None;
            self.measure.moving = None;
            // Whatever was being dragged or drawn may have been this one, or moved down.
            self.measure.drag = None;
            self.measure.drawing_angle = false;
            self.measure.creating = false;
            let shift = |x: Option<usize>| match x {
                Some(c) if c == n => None,
                Some(c) if c > n => Some(c - 1),
                c => c,
            };
            chosen = shift(chosen);
            plotted = shift(plotted);
            self.measure.open_angle = None;
        }
        self.measure.chosen = chosen;
        self.measure.plotted = plotted;
        if let Some(t) = copy {
            ui.ctx().copy_text(t);
        }
        if let Some((what, text)) = table {
            self.save_csv(what, text);
        }
    }
}

/// The measurement under the screen point `q`: a handle, or a line or edge, within `GRAB`.
fn hit(list: &[Item], q: Pos2, to_scr: &dyn Fn([f64; 2]) -> Pos2) -> Option<usize> {
    let near_seg = |a: Pos2, b: Pos2| {
        let d = b - a;
        let t = if d.length_sq() > 0.0 { ((q - a).dot(d) / d.length_sq()).clamp(0.0, 1.0) } else { 0.0 };
        (a + d * t).distance(q)
    };
    let mut best: Option<(f32, usize)> = None;
    for (i, it) in list.iter().enumerate() {
        let s: Vec<Pos2> = it.pts.iter().map(|p| to_scr(*p)).collect();
        let d = match it.tool {
            Tool::Distance | Tool::Profile => near_seg(s[0], s[1]),
            Tool::Angle => near_seg(s[0], s[1]).min(near_seg(s[0], s[2])),
            Tool::Region(k) => {
                // Anywhere inside counts, as well as near the edge.
                let on_screen: Vec<[f64; 2]> = s.iter().map(|p| [p.x as f64, p.y as f64]).collect();
                if shapes::contains(k, &on_screen, [q.x as f64, q.y as f64]) { 0.0 } else { shapes::edge_distance(k, &it.pts, q, to_scr) }
            }
        };
        if d <= GRAB && best.is_none_or(|b| d < b.0) {
            best = Some((d, i));
        }
    }
    best.map(|b| b.1)
}

/// Which part of a span on the plot is held: an end (0 or 1), or the middle, with where along the
/// line the pointer was past its start.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SpanPart {
    End(usize),
    Middle(f64),
}

/// How near an end of a span, in points, grabs that end.
const SPAN_END_GRAB: f32 = 5.0;

/// The span under screen x `x` on the plot, and which part: an end first, then the inside.
fn span_at(spans: &[[f64; 2]], x: f32, sx: &dyn Fn(f64) -> f32) -> Option<(usize, SpanPart)> {
    let mut best: Option<(f32, usize, usize)> = None;
    for (i, sp) in spans.iter().enumerate() {
        for e in 0..2 {
            let d = (sx(sp[e]) - x).abs();
            if d <= SPAN_END_GRAB && best.is_none_or(|b| d < b.0) {
                best = Some((d, i, e));
            }
        }
    }
    if let Some((_, i, e)) = best {
        return Some((i, SpanPart::End(e)));
    }
    spans.iter().position(|sp| (sx(sp[0].min(sp[1]))..=sx(sp[0].max(sp[1]))).contains(&x)).map(|i| (i, SpanPart::Middle(0.0)))
}

/// A span moved by the part held to `t` along the line, kept between 0 and 1.
fn move_span(sp: &mut [f64; 2], part: SpanPart, t: f64) {
    match part {
        SpanPart::End(e) => sp[e.min(1)] = t.clamp(0.0, 1.0),
        SpanPart::Middle(off) => {
            let (lo, w) = (sp[0].min(sp[1]), (sp[1] - sp[0]).abs());
            let shift = (t - off).clamp(0.0, 1.0 - w) - lo;
            sp[0] += shift;
            sp[1] += shift;
        }
    }
}

/// A span's letter, on the plot and on the line in the image.
fn span_letter(k: usize) -> char {
    (b'a' + (k % 26) as u8) as char
}

/// A profile's spans on its line in the image, from `a` to `b` on screen: the stretch drawn wide,
/// a tick across the line at each end, and the span's letter. For the screen only.
fn spans_on_line(out: &mut Marks, a: Pos2, b: Pos2, spans: &[[f64; 2]], c: Color32) {
    let d = b - a;
    let len = d.length();
    if len < 1.0 {
        return;
    }
    let n = Vec2::new(-d.y, d.x) / len * 6.0;
    for (k, sp) in spans.iter().enumerate() {
        let (p0, p1) = (a + d * sp[0] as f32, a + d * sp[1] as f32);
        out.live(Mark::Line { a: point(p0), b: point(p1), pen: Pen::plain(6.0, c.gamma_multiply(0.45)) });
        for q in [p0, p1] {
            out.live(Mark::Line { a: point(q - n), b: point(q + n), pen: Pen::over(1.6, c, 3.2) });
        }
        let at = p0.lerp(p1, 0.5) + n * 2.0;
        out.live(Mark::Text { at: point(at), anchor: Align2::CENTER_CENTER, text: span_letter(k).to_string(), size: 12.0, colour: c });
    }
}

/// The value at distance `x` along a profile: the nearest sample at or after it.
fn value_at(prof: &measure::Profile, x: f64) -> f64 {
    let i = prof.position.partition_point(|v| *v < x).min(prof.position.len().saturating_sub(1));
    prof.value.get(i).copied().unwrap_or(f64::NAN)
}

/// What a span from `a` to `b` along a profile reads: its length and the change in value.
fn span_text(prof: &measure::Profile, a: f64, b: f64, len: &dyn Fn(f64) -> String) -> String {
    let (a, b) = (a.min(b), a.max(b));
    let dv = value_at(prof, b) - value_at(prof, a);
    if dv.is_finite() { format!("{}  ·  Δ {}", len(b - a), number(dv)) } else { len(b - a) }
}

/// A profile as a line plot with axes, filling the space left, in `colour`; `after` (the right
/// half of a split) goes over it in the text colour. Returns where along it the pointer is, 0 to 1.
fn profile_plot(ui: &mut egui::Ui, p: &crate::style::Pal, prof: &measure::Profile, after: Option<&measure::Profile>, colour: Color32, spans: &mut Vec<[f64; 2]>) -> Option<f64> {
    let size = egui::vec2(ui.available_width(), ui.available_height().max(0.0));
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    if rect.height() < 40.0 {
        return None;
    }
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, p.bgv);
    let small = egui::FontId::proportional(10.5);
    let good: Vec<(f64, f64)> = prof.position.iter().zip(&prof.value).filter(|(_, v)| v.is_finite()).map(|(x, v)| (*x, *v)).collect();
    if good.len() < 2 || prof.length <= 0.0 {
        return None;
    }
    let second: Vec<(f64, f64)> = after.map_or_else(Vec::new, |a| a.position.iter().zip(&a.value).filter(|(_, v)| v.is_finite()).map(|(x, v)| (*x, *v)).collect());
    let (lo, hi) = good.iter().chain(&second).fold((f64::INFINITY, f64::NEG_INFINITY), |a, b| (a.0.min(b.1), a.1.max(b.1)));
    let (lo, hi) = if hi > lo { (lo, hi) } else { (lo - 0.5, lo + 0.5) };
    let (yt, ys) = ticks(lo, hi, ((rect.height() / 28.0) as usize).clamp(2, 6), Spacing::Nearest);
    let ylab: Vec<String> = yt.iter().map(|v| tick_text(*v, ys)).collect();
    let left = ylab.iter().map(|t| painter.layout_no_wrap(t.clone(), small.clone(), p.text3).size().x).fold(0.0f32, f32::max) + 10.0;
    let area = Rect::from_min_max(rect.min + Vec2::new(left, 8.0), rect.max - Vec2::new(10.0, 18.0));
    let at = |x: f64, v: f64| Pos2::new(area.left() + (x / prof.length) as f32 * area.width(), area.bottom() - ((v - lo) / (hi - lo)) as f32 * area.height());
    let axis = Stroke::new(1.0, p.text3);
    painter.line_segment([area.left_bottom(), area.right_bottom()], axis);
    painter.line_segment([area.left_bottom(), area.left_top()], axis);
    for (v, t) in yt.iter().zip(&ylab) {
        let y = at(0.0, *v).y;
        painter.line_segment([Pos2::new(area.left() - 3.0, y), Pos2::new(area.left(), y)], axis);
        painter.text(Pos2::new(area.left() - 5.0, y), egui::Align2::RIGHT_CENTER, t, small.clone(), p.text3);
    }
    let (xt, xs) = ticks(0.0, prof.length, ((area.width() / 70.0) as usize).clamp(2, 10), Spacing::Nearest);
    for v in &xt {
        let x = at(*v, lo).x;
        painter.line_segment([Pos2::new(x, area.bottom()), Pos2::new(x, area.bottom() + 3.0)], axis);
        painter.text(Pos2::new(x, area.bottom() + 4.0), egui::Align2::CENTER_TOP, tick_text(*v, xs), small.clone(), p.text3);
    }
    painter.text(rect.right_bottom() + Vec2::new(-2.0, -1.0), egui::Align2::RIGHT_BOTTOM, &prof.unit, small.clone(), p.text3);
    let line: Vec<Pos2> = good.iter().map(|(x, v)| at(*x, *v)).collect();
    painter.add(egui::Shape::line(line, Stroke::new(1.4, colour)));
    if second.len() >= 2 {
        let line2: Vec<Pos2> = second.iter().map(|(x, v)| at(*x, *v)).collect();
        painter.add(egui::Shape::line(line2, Stroke::new(1.4, p.text)));
        painter.text(area.right_top() + Vec2::new(-2.0, 0.0), egui::Align2::RIGHT_TOP, "After", small.clone(), p.text);
        painter.text(area.right_top() + Vec2::new(-40.0, 0.0), egui::Align2::RIGHT_TOP, "Before", small.clone(), colour);
    }
    let unit_len = |v: f64| if prof.unit == "nm" { length_text(v, &Scale::square(1.0, "nm")) } else { format!("{v:.1} {}", prof.unit) };
    // Spans: drag across the plot for a new one; drag an end or the middle of one to move it;
    // right-click one to delete it.
    let along = |sx: f32| ((sx - area.left()) / area.width()).clamp(0.0, 1.0) as f64;
    let sx = |t: f64| area.left() + t as f32 * area.width();
    let gid = resp.id.with("span grab");
    let mut grab: Option<(usize, SpanPart)> = ui.data(|d| d.get_temp(gid));
    if resp.drag_started() {
        grab = resp.interact_pointer_pos().map(|q| match span_at(spans, q.x, &sx) {
            Some((i, SpanPart::Middle(_))) => (i, SpanPart::Middle(along(q.x) - spans[i][0].min(spans[i][1]))),
            Some(g) => g,
            None => {
                spans.push([along(q.x); 2]);
                (spans.len() - 1, SpanPart::End(1))
            }
        });
    } else if resp.dragged() {
        if let (Some(q), Some((i, part))) = (resp.interact_pointer_pos(), grab) {
            if let Some(sp) = spans.get_mut(i) {
                move_span(sp, part, along(q.x));
            }
        }
    }
    if resp.drag_stopped() {
        grab = None;
        spans.retain(|sp| (sp[1] - sp[0]).abs() > 1e-4);
    }
    if resp.secondary_clicked() {
        if let Some((i, _)) = resp.interact_pointer_pos().and_then(|q| span_at(spans, q.x, &sx)) {
            spans.remove(i);
        }
    }
    ui.data_mut(|d| match grab {
        Some(g) => {
            d.insert_temp(gid, g);
        }
        None => d.remove::<(usize, SpanPart)>(gid),
    });
    if let Some(q) = resp.hover_pos() {
        match span_at(spans, q.x, &sx) {
            Some((_, SpanPart::End(_))) => ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal),
            Some(_) => ui.ctx().set_cursor_icon(egui::CursorIcon::Grab),
            None => {}
        }
    }
    for (k, sp) in spans.iter().enumerate() {
        let (xa, xb) = (sx(sp[0]), sx(sp[1]));
        let band = Rect::from_x_y_ranges(xa.min(xb)..=xa.max(xb), area.y_range());
        painter.rect_filled(band, 0.0, colour.gamma_multiply(0.15));
        for x in [xa, xb] {
            painter.line_segment([Pos2::new(x, area.top()), Pos2::new(x, area.bottom())], Stroke::new(1.0, colour));
        }
        let text = format!("{}  {}", span_letter(k), span_text(prof, sp[0] * prof.length, sp[1] * prof.length, &unit_len));
        let y = area.bottom() - 2.0 - 13.0 * (k % 3) as f32;
        painter.text(Pos2::new(band.center().x, y), egui::Align2::CENTER_BOTTOM, text, small.clone(), p.text);
    }
    let q = resp.hover_pos().filter(|q| area.x_range().contains(q.x))?;
    let t = ((q.x - area.left()) / area.width()).clamp(0.0, 1.0) as f64;
    let x = t * prof.length;
    let i = prof.position.partition_point(|v| *v < x).min(prof.position.len() - 1);
    let v = prof.value[i];
    painter.line_segment([Pos2::new(q.x, area.top()), Pos2::new(q.x, area.bottom())], Stroke::new(1.0, p.text3));
    let text = format!("{}  ·  {}", unit_len(prof.position[i]), if v.is_finite() { number(v) } else { "off the image".into() });
    painter.text(Pos2::new(q.x + 6.0, area.top()), egui::Align2::LEFT_TOP, text, small, p.text);
    Some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_measurement_table_holds_numbers_with_their_units() {
        let item = |tool: Tool, pts: Vec<[f64; 2]>, fft: bool| Item { tool, pts, colour: None, width: 1, result: None, other: None, fft, spans: Vec::new() };
        let s = Scale::square(0.5, "nm");
        // A line 30 px across, 40 px up: 25 nm long at 0.5 nm a pixel, 53.13 degrees.
        let q = item(Tool::Distance, vec![[0.0, 40.0], [30.0, 0.0]], false).quantities(&s);
        assert_eq!((q[0].0, q[0].1, q[0].2.as_str()), ("length", 25.0, "nm"));
        assert_eq!((q[1].0, q[1].2.as_str()), ("direction", "degrees"));
        assert!((q[1].1 - 53.130102).abs() < 1e-5);
        // On the FFT: 0.125 cycles a pixel at 0.5 nm a pixel is 0.25 cycles a nm, a 4 nm spacing.
        let q = item(Tool::Distance, vec![[0.0, 0.0], [0.125, 0.0]], true).quantities(&s);
        assert_eq!(q.iter().map(|x| (x.0, x.1, x.2.as_str())).collect::<Vec<_>>()[..2], [("|g|", 0.25, "1/nm"), ("spacing", 4.0, "nm")]);
        // A rectangle not yet measured: its size.
        let q = item(Tool::Region(ShapeKind::Rect), vec![[0.0, 0.0], [10.0, 4.0]], false).quantities(&s);
        assert_eq!(q.iter().map(|x| (x.0, x.1)).collect::<Vec<_>>(), [("width", 5.0), ("height", 2.0)]);
    }

    #[test]
    fn a_known_length_gives_the_pixel_size() {
        // A spot of 0.1 cycles a pixel (10 px period) known to be 0.3135 nm apart: 0.03135 nm a pixel.
        assert!((pixel_size_from(0, Some(0.1), 0.3135).unwrap() - 0.03135).abs() < 1e-12);
        // A line of 200 px known to be 5 nm: 0.025.
        assert_eq!(pixel_size_from(1, Some(200.0), 5.0), Some(0.025));
        assert_eq!(pixel_size_from(2, None, 0.012), Some(0.012));
        // Nothing measured, or nonsense typed: nothing.
        assert_eq!(pixel_size_from(0, None, 0.3), None);
        assert_eq!(pixel_size_from(2, None, -1.0), None);
        assert_eq!(pixel_size_from(1, Some(0.0), 5.0), None);
    }

    #[test]
    fn a_rule_for_images_alike_matches_their_folder_size_and_recorded_pixel_size() {
        let recorded = Some((0.0149, "nm".to_string()));
        assert!(same_recorded(&recorded, Some(0.01491), "nm"));
        assert!(!same_recorded(&recorded, Some(0.0152), "nm"));
        assert!(!same_recorded(&recorded, Some(0.0149), "µm"));
        assert!(same_recorded(&None, None, ""));
        assert!(!same_recorded(&None, Some(0.0149), "nm"));
    }

    #[test]
    fn lengths_read_in_a_sensible_unit() {
        let nm = Scale::square(0.01, "nm");
        assert_eq!(length_text(0.284, &nm), "284.0 pm");
        assert_eq!(length_text(2.5, &nm), "2.500 nm");
        assert_eq!(length_text(1500.0, &nm), "1.500 µm");
        assert_eq!(length_text(12.34, &Scale::pixels()), "12.3 px");
    }

    #[test]
    fn the_strongest_repeat_of_a_wave_is_its_period() {
        // 12.5 repeats of a wave over a 400-sample line of 4 nm, with a slope: period 0.32 nm.
        let n = 400;
        let position: Vec<f64> = (0..n).map(|i| 4.0 * i as f64 / (n - 1) as f64).collect();
        let value: Vec<f64> = position.iter().map(|x| 100.0 + 5.0 * x + 10.0 * (std::f64::consts::TAU * x / 0.32).cos()).collect();
        let prof = measure::Profile { position, value, lines_used: vec![1; n], length: 4.0, unit: "nm".into(), angle_deg: Some(0.0) };
        let (period, cycles) = measure::strongest_repeat(&prof).unwrap();
        assert!((period - 0.32).abs() < 0.004, "{period}");
        assert!((cycles - 12.5).abs() < 0.2, "{cycles}");
        // A flat line has none.
        let flat = measure::Profile { value: vec![3.0; n], ..prof.clone() };
        assert!(measure::strongest_repeat(&flat).is_none());
    }

    #[test]
    fn spans_on_the_plot_are_grabbed_by_an_end_or_the_middle_and_stay_on_the_line() {
        // A plot 100 points wide from x = 0.
        let sx = |t: f64| (t * 100.0) as f32;
        let spans = vec![[0.2, 0.4], [0.7, 0.6]];
        assert_eq!(span_at(&spans, 21.0, &sx), Some((0, SpanPart::End(0))));
        assert_eq!(span_at(&spans, 59.0, &sx), Some((1, SpanPart::End(1))));
        assert_eq!(span_at(&spans, 30.0, &sx), Some((0, SpanPart::Middle(0.0))));
        assert_eq!(span_at(&spans, 50.0, &sx), None);
        // Moved by the middle, held 0.05 past its start: it keeps its width and stops at the end.
        let mut sp = [0.2, 0.4];
        move_span(&mut sp, SpanPart::Middle(0.05), 0.55);
        assert!((sp[0] - 0.5).abs() < 1e-12 && (sp[1] - 0.7).abs() < 1e-12, "{sp:?}");
        move_span(&mut sp, SpanPart::Middle(0.05), 2.0);
        assert!((sp[1] - 1.0).abs() < 1e-12, "{sp:?}");
        move_span(&mut sp, SpanPart::End(0), -1.0);
        assert_eq!(sp[0], 0.0);
        assert_eq!(span_letter(1), 'b');
    }

    #[test]
    fn a_span_on_the_plot_reads_its_length_and_change() {
        // A ramp of 10 per nm over 4 nm, sampled every 0.01 nm.
        let position: Vec<f64> = (0..=400).map(|i| i as f64 * 0.01).collect();
        let value: Vec<f64> = position.iter().map(|x| 10.0 * x).collect();
        let prof = measure::Profile { position, value, lines_used: vec![1; 401], length: 4.0, unit: "nm".into(), angle_deg: Some(0.0) };
        let len = |v: f64| length_text(v, &Scale::square(1.0, "nm"));
        // Either way round, 1 to 3 nm is 2 nm long and climbs by 20.
        assert_eq!(span_text(&prof, 3.0, 1.0, &len), "2.000 nm  ·  Δ 20.00");
        assert_eq!(span_text(&prof, 1.0, 3.0, &len), "2.000 nm  ·  Δ 20.00");
    }

    #[test]
    fn values_follow_the_shape() {
        let s = Scale::square(0.1, "nm");
        let line = Item { tool: Tool::Distance, pts: vec![[0.0, 0.0], [30.0, 40.0]], colour: None, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
        // 50 px at 0.1 nm, going down the screen: 126.9 degrees from the horizontal, so 126.9 within 0 to 180.
        assert_eq!(line.value(&s), "5.000 nm  ·  126.9°");
        let angle = Item { tool: Tool::Angle, pts: vec![[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], colour: None, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
        assert_eq!(angle.value(&s), "90.0°");
        let mut region = Item { tool: Tool::Region(ShapeKind::Rect), pts: vec![[1.0, 1.0], [3.0, 3.0]], colour: None, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
        let data: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let px = Pixels { data: std::sync::Arc::new(data), offset: 0, w: 4, h: 4, step: 1, nm_per_px: Some(0.1) };
        region.update(0, 7, &px, &s);
        // Pixels (1,1), (2,1), (1,2), (2,2): 5, 6, 9, 10.
        assert_eq!(region.value(&s), "mean 7.50  ·  sd 2.06");
        // Asked for off the window's thread, it comes the same, and isn't asked for again.
        let mut fresh = region.bare();
        let (mut asked, ctx) = (HashMap::new(), egui::Context::default());
        let at = (((1, Where { start: Start::Channel(0), size: (4, 4, None) }), ON_IMAGE), 0, 0);
        ask(&mut asked, at, &mut fresh, 7, &px, &s, &ctx);
        let t = std::time::Instant::now();
        while fresh.stale(0, 7) && t.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(2));
            ask(&mut asked, at, &mut fresh, 7, &px, &s, &ctx);
        }
        assert_eq!(fresh.value(&s), "mean 7.50  ·  sd 2.06");
        assert!(asked.is_empty());
    }

    #[test]
    fn circle_and_polygon_regions_count_the_pixels_inside() {
        let s = Scale::pixels();
        // A 64 x 64 picture whose value is its column number.
        let data: Vec<f32> = (0..64 * 64).map(|i| (i % 64) as f32).collect();
        let px = Pixels { data: std::sync::Arc::new(data.clone()), offset: 0, w: 64, h: 64, step: 1, nm_per_px: None };
        let count = |it: &Item| match &it.result {
            Some((_, _, _, Ok(Worked::Stats(st)))) => (st.count, st.mean.unwrap()),
            _ => panic!("no statistics"),
        };
        let item = |tool, pts| Item { tool, pts, colour: None, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
        let mut disc = item(Tool::Region(ShapeKind::Circle), vec![[32.0, 32.0], [52.0, 32.0]]);
        disc.update(0, 1, &px, &s);
        let (n, mean) = count(&disc);
        assert!((n as f64 / (std::f64::consts::PI * 400.0) - 1.0).abs() < 0.02, "{n}");
        // Symmetric about column 31.5 (pixel centres at 32), so the mean is the middle column.
        assert!((mean - 31.5).abs() < 0.6, "{mean}");
        // A triangle with legs of 40 px: about 800 pixels.
        let mut tri = item(Tool::Region(ShapeKind::Polygon), vec![[0.0, 0.0], [40.0, 0.0], [0.0, 40.0]]);
        tri.update(0, 1, &px, &s);
        assert!((count(&tri).0 as f64 / 800.0 - 1.0).abs() < 0.05);
        // On a picture at half size (step 2), a circle counts a quarter of the pixels.
        let half: Vec<f32> = (0..32 * 32).map(|i| (i % 32) as f32).collect();
        let px2 = Pixels { data: std::sync::Arc::new(half), offset: 0, w: 32, h: 32, step: 2, nm_per_px: None };
        let mut small = item(Tool::Region(ShapeKind::Circle), vec![[32.0, 32.0], [52.0, 32.0]]);
        small.update(0, 2, &px2, &s);
        assert!((count(&small).0 as f64 * 4.0 / (std::f64::consts::PI * 400.0) - 1.0).abs() < 0.05);
        // Moving it changes what it counts, and the result follows.
        shapes::translate(&mut disc.pts, [-10.0, 0.0]);
        disc.update(0, 1, &px, &s);
        assert!((count(&disc).1 - 21.5).abs() < 0.6);
    }

    #[test]
    fn regions_are_hit_inside_and_on_their_edge() {
        let to_scr = |p: [f64; 2]| Pos2::new(p[0] as f32, p[1] as f32);
        let item = |tool, pts| Item { tool, pts, colour: None, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
        let list = vec![item(Tool::Distance, vec![[0.0, 100.0], [50.0, 100.0]]), item(Tool::Region(ShapeKind::Circle), vec![[100.0, 100.0], [120.0, 100.0]]), item(Tool::Region(ShapeKind::Polygon), vec![[200.0, 0.0], [260.0, 0.0], [200.0, 60.0]])];
        assert_eq!(hit(&list, Pos2::new(105.0, 95.0), &to_scr), Some(1), "inside the circle");
        assert_eq!(hit(&list, Pos2::new(126.0, 100.0), &to_scr), Some(1), "just outside its rim");
        assert_eq!(hit(&list, Pos2::new(210.0, 10.0), &to_scr), Some(2), "inside the triangle");
        assert_eq!(hit(&list, Pos2::new(250.0, 50.0), &to_scr), None, "beyond its long side");
        assert_eq!(hit(&list, Pos2::new(25.0, 102.0), &to_scr), Some(0));
    }

    #[test]
    fn on_the_fft_a_distance_reads_as_frequency_and_spacing() {
        // From 0 to (0.3, 0.4) cycles a pixel at 0.1 nm a pixel: |g| 5 /nm, a spacing of 0.2 nm.
        let line = Item { tool: Tool::Distance, pts: vec![[0.0, 0.0], [0.3, 0.4]], colour: None, width: 1, result: None, other: None, fft: true, spans: Vec::new() };
        assert_eq!(line.value(&Scale::square(0.1, "nm")), "|g| 5.000 /nm  ·  d 200.0 pm  ·  126.9°");
        // The pixel size set again: the same spot, read with it.
        assert_eq!(line.value(&Scale::square(0.2, "nm")), "|g| 2.500 /nm  ·  d 400.0 pm  ·  126.9°");
        let px = Item { pts: vec![[0.0, 0.0], [0.1, 0.0]], ..line.clone() };
        assert_eq!(px.value(&Scale::pixels()), "|g| 0.100 /px  ·  d 10.00 px  ·  0.0°");
    }

    /// The measurements as they were drawn by hand, before they were a list of marks.
    #[allow(clippy::too_many_arguments)]
    fn items_by_hand(painter: &egui::Painter, list: &[Item], map: Colormap, chosen: Option<usize>, open: Option<usize>, zoom: f32, s: &Scale, side: usize, to_scr: &dyn Fn([f64; 2]) -> Pos2) {
        let font = egui::FontId::proportional(12.0);
        let colours = item_colours(list, map);
        for (n, it) in list.iter().enumerate() {
            let c = colours[n];
            let chosen = chosen == Some(n);

            let stroke = Stroke::new(if chosen { 2.2 } else { 1.6 }, c);
            let halo = Stroke::new(stroke.width + 2.0, shapes::outline_colour(c));
            let q: Vec<Pos2> = it.pts.iter().map(|p| to_scr(*p)).collect();
            let label_at;
            match it.tool {
                Tool::Distance | Tool::Profile => {
                    painter.line_segment([q[0], q[1]], halo);
                    painter.line_segment([q[0], q[1]], stroke);
                    if it.tool == Tool::Profile && it.width > 1 {
                        let d = q[1] - q[0];
                        let len = d.length().max(1e-3);
                        let n = Vec2::new(-d.y, d.x) / len * (it.width as f32 * zoom / 2.0);
                        for e in [n, -n] {
                            let band = c.gamma_multiply(0.6);
                            painter.line_segment([q[0] + e, q[1] + e], Stroke::new(3.0, shapes::outline_colour(band)));
                            painter.line_segment([q[0] + e, q[1] + e], Stroke::new(1.0, band));
                        }
                    }
                    if it.tool == Tool::Profile {
                        spans_by_hand(painter, q[0], q[1], &it.spans, c);
                    }
                    label_at = q[0].lerp(q[1], 0.5);
                }
                Tool::Angle => {
                    for k in [1, 2] {
                        painter.line_segment([q[0], q[k]], halo);
                        painter.line_segment([q[0], q[k]], stroke);
                    }
                    let (a1, a2) = ((q[1] - q[0]).angle(), (q[2] - q[0]).angle());
                    let mut d = a2 - a1;
                    while d > std::f32::consts::PI {
                        d -= std::f32::consts::TAU;
                    }
                    while d < -std::f32::consts::PI {
                        d += std::f32::consts::TAU;
                    }
                    let r = 22.0f32.min((q[1] - q[0]).length() * 0.5).min((q[2] - q[0]).length() * 0.5).max(6.0);
                    let arc: Vec<Pos2> = (0..=16).map(|k| q[0] + Vec2::angled(a1 + d * k as f32 / 16.0) * r).collect();
                    painter.add(egui::Shape::line(arc.clone(), halo));
                    painter.add(egui::Shape::line(arc, stroke));
                    label_at = q[0] + Vec2::angled(a1 + d / 2.0) * (r + 14.0);
                }
                Tool::Region(k) => {
                    shapes::draw(painter, k, &it.pts, to_scr, c, stroke.width, open == Some(n), true);
                    let b = shapes::bounds(k, &it.pts);
                    label_at = to_scr([b[0], b[1]]) + Vec2::new(4.0, -10.0);
                }
            }
            for h in q.iter().filter(|_| !matches!(it.tool, Tool::Region(_))) {
                painter.circle_filled(*h, if chosen { 4.0 } else { 3.0 }, c);
                painter.circle_stroke(*h, if chosen { 4.0 } else { 3.0 }, Stroke::new(1.0, Color32::BLACK));
            }
            let text = format!("{}  {}", n + 1, it.value_on(s, side));
            let g = painter.layout_no_wrap(text, font.clone(), on_dark(c));
            let br = Rect::from_min_size(label_at + Vec2::new(6.0, -g.size().y / 2.0), g.size() + Vec2::new(8.0, 3.0));
            painter.rect_filled(br, 3.0, Color32::from_black_alpha(170));
            painter.galley(br.min + Vec2::new(4.0, 1.5), g, c);
        }
    }

    fn spans_by_hand(painter: &egui::Painter, a: Pos2, b: Pos2, spans: &[[f64; 2]], c: Color32) {
        let d = b - a;
        let len = d.length();
        if len < 1.0 {
            return;
        }
        let n = Vec2::new(-d.y, d.x) / len * 6.0;
        for (k, sp) in spans.iter().enumerate() {
            let (p0, p1) = (a + d * sp[0] as f32, a + d * sp[1] as f32);
            painter.line_segment([p0, p1], Stroke::new(6.0, c.gamma_multiply(0.45)));
            for q in [p0, p1] {
                painter.line_segment([q - n, q + n], Stroke::new(3.2, shapes::outline_colour(c)));
                painter.line_segment([q - n, q + n], Stroke::new(1.6, c));
            }
            let at = p0.lerp(p1, 0.5) + n * 2.0;
            painter.text(at, egui::Align2::CENTER_CENTER, span_letter(k).to_string(), egui::FontId::proportional(12.0), c);
        }
    }

    /// A label's text is laid out in white, so the colour its galley would fall back on is never
    /// used: by hand that was the measurement's colour, and the painter gives the text's.
    fn fallback_aside(mut shapes: Vec<egui::Shape>) -> Vec<egui::Shape> {
        for s in &mut shapes {
            if let egui::Shape::Text(t) = s {
                t.fallback_color = Color32::PLACEHOLDER;
            }
        }
        shapes
    }

    #[test]
    fn the_marks_are_painted_as_measurements_were_drawn_by_hand() {
        use crate::tools::overlays::scene::tests::handed;
        let item = |tool: Tool, pts: Vec<[f64; 2]>, colour: Option<[u8; 3]>| Item { tool, pts, colour, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
        let mut list = vec![
            item(Tool::Distance, vec![[20.3, 31.7], [140.9, 77.2]], None),
            item(Tool::Profile, vec![[150.1, 20.4], [60.6, 120.8]], None),
            item(Tool::Profile, vec![[30.0, 90.5], [31.0, 15.25]], Some([255, 255, 255])),
            item(Tool::Angle, vec![[80.2, 60.1], [120.7, 40.3], [70.9, 110.6]], None),
            item(Tool::Angle, vec![[40.2, 40.1], [44.7, 41.3], [10.9, 20.6]], Some([0, 0, 0])),
            item(Tool::Region(ShapeKind::Rect), vec![[25.5, 30.25], [90.75, 71.0]], None),
            item(Tool::Region(ShapeKind::Circle), vec![[100.3, 80.9], [121.6, 91.2]], None),
            item(Tool::Region(ShapeKind::Polygon), vec![[15.1, 12.2], [95.3, 22.4], [45.5, 83.6], [20.7, 60.8]], Some([90, 210, 255])),
            item(Tool::Region(ShapeKind::Polygon), vec![[110.1, 12.2], [135.3, 22.4], [125.5, 43.6]], None),
        ];
        // A band, and spans on the plot of each profile.
        list[1].width = 7;
        list[1].spans = vec![[0.1, 0.35], [0.5, 0.92]];
        list[2].spans = vec![[0.25, 0.75]];
        let views = [(2.37f32, [3.3f32, 4.1f32]), (0.81, [-20.7, 11.9])];
        for (map, (zoom, from)) in [(Colormap::GREY, views[0]), (Colormap::INFERNO, views[1])] {
            for (chosen, open, side) in [(None, None, 0), (Some(1), Some(8), 0), (Some(3), None, 1), (Some(6), None, 0)] {
                for s in [Scale::pixels(), Scale::square(0.0123, "nm")] {
                    let to_scr = |pane: Rect, p: [f64; 2]| pane.min + Vec2::new((p[0] as f32 - from[0]) * zoom, (p[1] as f32 - from[1]) * zoom);
                    let old = handed(|painter, pane| items_by_hand(painter, &list, map, chosen, open, zoom, &s, side, &|p| to_scr(pane, p)));
                    let new = handed(|painter, pane| scene::paint_on_screen(painter, &OnScreen::points(pane), items_marks(&list, map, chosen, open, zoom, &s, side, &|p| to_scr(pane, p)).all()));
                    // The distance, the two profiles, the two angles, then the four regions.
                    assert_eq!(old.len(), 8 + 22 + 14 + 2 * 13 + 12 + 8 + 12 + 10 + 4);
                    assert_eq!(fallback_aside(new), fallback_aside(old), "zoom {zoom}, chosen {chosen:?}, open {open:?}");
                }
            }
        }
        // Where the pointer is on the plotted profile.
        let q = Pos2::new(120.3, 77.7);
        let old = handed(|painter, _| {
            painter.circle_stroke(q, 6.0, Stroke::new(3.0, Color32::from_black_alpha(170)));
            painter.circle_stroke(q, 6.0, Stroke::new(1.6, Color32::WHITE));
        });
        assert_eq!(handed(|painter, pane| scene::paint_on_screen(painter, &OnScreen::points(pane), &[pointer_ring(q)])), old);
    }

    #[test]
    fn a_picture_has_measurements_without_their_handles_or_spans() {
        let mut line = Item { tool: Tool::Profile, pts: vec![[0.0, 0.0], [30.0, 40.0]], colour: None, width: 1, result: None, other: None, fft: false, spans: vec![[0.2, 0.6]] };
        let to_scr = |p: [f64; 2]| Pos2::new(p[0] as f32, p[1] as f32);
        let marks = items_marks(std::slice::from_ref(&line), Colormap::GREY, None, None, 1.0, &Scale::pixels(), 0, &to_scr);
        // The line and its label are kept; the span's stretch, two ticks and letter and the two
        // handles are not.
        assert_eq!((marks.all().len(), marks.kept().len()), (1 + 4 + 2 + 1, 2));
        line.tool = Tool::Region(ShapeKind::Rect);
        let marks = items_marks(&[line], Colormap::GREY, None, None, 1.0, &Scale::pixels(), 0, &to_scr);
        assert_eq!((marks.all().len(), marks.kept().len()), (1 + 4 + 1, 2));
        // A picture's own list gives the same marks as the screen's, none chosen.
        let shot = MeasureShot { tool: Tool::Distance, pts: vec![[20.0, 100.0], [180.0, 100.0]], colour: [255, 210, 60], label: "1  160.0 px · 0.0°".into(), width: 1 };
        let item = Item { tool: Tool::Distance, pts: shot.pts.clone(), colour: Some(shot.colour), width: 1, result: None, other: None, fft: false, spans: Vec::new() };
        let screen = items_marks(&[item], Colormap::GREY, None, None, 2.0, &Scale::pixels(), 0, &to_scr);
        assert_eq!(shot_marks(&[shot], 2.0, &to_scr).kept()[0], screen.kept()[0]);
    }

    fn plain(tool: Tool, colour: Option<[u8; 3]>) -> Item {
        Item { tool, pts: vec![[0.0, 0.0], [10.0, 10.0]], colour, width: 1, result: None, other: None, fft: false, spans: Vec::new() }
    }

    #[test]
    fn auto_colours_stand_out_from_the_map_and_from_each_other() {
        let list: Vec<Item> = (0..6).map(|_| plain(Tool::Distance, None)).collect();
        for map in [Colormap::GREY, Colormap::INFERNO, Colormap::VIRIDIS] {
            let cs = item_colours(&list, map);
            let q: Vec<[f32; 3]> = cs.iter().map(|c| colours::oklab([c.r(), c.g(), c.b()])).collect();
            let dist = |a: &[f32; 3], b: &[f32; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            for (i, a) in q.iter().enumerate() {
                let nearest = map.lut().iter().map(|k| dist(a, &colours::oklab(*k))).fold(f32::INFINITY, f32::min);
                assert!(nearest > 0.05, "{} colour {i} is close to the map ({nearest})", map.name());
                for b in &q[..i] {
                    assert!(dist(a, b) > 0.05, "{} colours are close ({})", map.name(), dist(a, b));
                }
            }
        }
    }

    #[test]
    fn a_chosen_colour_stays_when_the_map_changes_and_auto_follows() {
        let list = vec![plain(Tool::Distance, None), plain(Tool::Distance, Some([255, 120, 190])), plain(Tool::Angle, None)];
        let (grey, inferno) = (item_colours(&list, Colormap::GREY), item_colours(&list, Colormap::INFERNO));
        assert_eq!((grey[1], inferno[1]), (Color32::from_rgb(255, 120, 190), Color32::from_rgb(255, 120, 190)));
        assert_ne!((grey[0], grey[2]), (inferno[0], inferno[2]), "Auto follows the map");
        // The third is the third of the colours, whatever is chosen before it.
        assert_eq!(grey[2], contrast_colours(Colormap::GREY, 3)[2]);
    }

    #[test]
    fn the_colour_is_in_the_undo_fingerprint() {
        use std::hash::{DefaultHasher, Hasher};
        let print = |it: &Item| {
            let mut h = DefaultHasher::new();
            item_print(it, &mut h);
            h.finish()
        };
        let auto = plain(Tool::Distance, None);
        let white = plain(Tool::Distance, Some([255, 255, 255]));
        assert_ne!(print(&auto), print(&white));
        assert_ne!(print(&white), print(&plain(Tool::Distance, Some([0, 0, 0]))));
        assert_eq!(print(&white), print(&plain(Tool::Distance, Some([255, 255, 255]))));
    }
}
