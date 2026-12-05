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

use fsb_engine::filters::fft_view::Pixels;
use fsb_engine::loader::Loaded;
use fsb_engine::measure::{self, ProfileRequest, Scale};
use eframe::egui::{self, Align2, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use fsb_engine::Colormap;

use crate::colours::{self, Pick, contrast_colours, on_dark, rgb};
use crate::axis::{Spacing, tick_text, ticks};
use crate::picture::fft_pane::FftView;
use crate::tools::overlays::scene::{self, LabelBox, Mark, Marks, OnScreen, Pen, Place, Radius, point};
use crate::tools::overlays::shapes::{self, ShapeKind};
use crate::tools::overlays::{ImagePane, Shown};
use crate::tools::around::{Around, Event, PanelIn};
use crate::style::Pal;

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
    /// The image, with its pixel size set by hand if there is one.
    pub(crate) fn apply(&self, l: Arc<Loaded>) -> Arc<Loaded> {
        match self.of(&l) {
            Some(nm) => Arc::new(l.with_pixel_size(nm)),
            None => l,
        }
    }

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

pub(crate) fn number(v: f64) -> String {
    if v.abs() >= 1e5 || (v != 0.0 && v.abs() < 1e-2) { format!("{v:.4e}") } else { format!("{v:.2}") }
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

impl Measure {
    /// The colour map a set of measurements stands out from.
    fn set_map(a: &Around, on: u8) -> Colormap {
        match on {
            ON_FFT => a.fft_map,
            ON_PATTERN => a.pattern_map,
            _ => a.image_map,
        }
    }

    /// An angle or polygon is being placed: one point follows the pointer.
    pub(crate) fn placing(&self) -> bool {
        self.open_angle.is_some() || self.open_poly.is_some()
    }

    /// The set measured in the main area now: on the FFT when it is there, on a 4D file's
    /// patterns when the pattern pane was the last one pressed, else on the image.
    fn key(&self, a: &Around) -> Option<SetKey> {
        let on = if a.on_fft {
            ON_FFT
        } else if a.on_pattern {
            ON_PATTERN
        } else {
            ON_IMAGE
        };
        Some((a.line?, on))
    }

    /// The measurements in the main area.
    fn measurements(&self, a: &Around) -> &[Item] {
        self.key(a).and_then(|k| self.sets.get(&k)).map_or(&[], |v| v.as_slice())
    }

    /// Forget which measurement is chosen, dragged or waiting for its second arm when another
    /// image, or its FFT, comes into the main area: those are places in the old list.
    fn follow_image(&mut self, image: SetKey) {
        let m = self;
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
    pub(crate) fn shots(&self, a: &Around, pixels: &Pixels, nm_per_px: Option<f64>) -> Vec<MeasureShot> {
        let s = scale_of(nm_per_px);
        let list = a.line.and_then(|k| self.sets.get(&(k, ON_IMAGE))).map_or(&[][..], |v| v.as_slice());
        let colours = item_colours(list, a.image_map);
        list.iter()
            .enumerate()
            .filter(|(n, it)| (it.tool != Tool::Angle || it.pts.len() == 3) && (it.tool != Tool::Region(ShapeKind::Polygon) || (it.pts.len() >= 3 && self.open_poly != Some(*n))))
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
    pub(crate) fn panel_wanted(&self, a: &Around) -> bool {
        self.tool.is_some() || !self.measurements(a).is_empty() || self.set_scale
    }

    /// The first lattice's two spacings and the angle between its spots, for the Measure panel.
    fn lattice_line(lattices: &[[[f64; 2]; 2]], s: &Scale) -> Option<String> {
        let lat = *lattices.first()?;
        let d = |g: [f64; 2]| 1.0 / g[0].hypot(g[1]);
        let angle = |g: [f64; 2]| g[1].atan2(g[0]).to_degrees();
        let between = (angle(lat[0]) - angle(lat[1])).abs() % 180.0;
        Some(format!("Lattice  {}  ·  {}  ·  {:.1}°", length_text(d(lat[0]), s), length_text(d(lat[1]), s), between.min(180.0 - between)))
    }

    /// Every measurement list of a file, by line, size and image or FFT, for the undo history.
    pub(crate) fn snapshot_file(&self, file: u64) -> Lists<Vec<Item>> {
        let mut out: Lists<Vec<Item>> = self.sets.iter().filter(|(k, l)| k.0.0 == file && !l.is_empty()).map(|(k, l)| (k.0.1, k.1, l.iter().map(Item::bare).collect())).collect();
        out.sort_by_key(|(w, on, _)| (*w, *on));
        out
    }

    /// The same, without copying them, for its fingerprint.
    pub(crate) fn refs_file(&self, file: u64) -> Lists<&[Item]> {
        let mut out: Lists<&[Item]> = self.sets.iter().filter(|(k, l)| k.0.0 == file && !l.is_empty()).map(|(k, l)| (k.0.1, k.1, l.as_slice())).collect();
        out.sort_by_key(|(w, on, _)| (*w, *on));
        out
    }

    /// Put back a file's measurements from the undo history.
    pub(crate) fn restore_file(&mut self, file: u64, sets: Lists<Vec<Item>>) {
        self.sets.retain(|k, _| k.0.0 != file);
        for (w, on, l) in sets {
            self.sets.insert(((file, w), on), l);
        }
        self.idle();
    }

    /// What was chosen, dragged or being drawn may be gone.
    fn idle(&mut self) {
        self.chosen = None;
        self.plotted = None;
        self.drag = None;
        self.open_angle = None;
        self.open_poly = None;
        self.moving = None;
        self.menu = None;
        self.drawing_angle = false;
        self.creating = false;
    }

    /// Remove every measurement on this image.
    pub(crate) fn clear(&mut self, a: &Around) {
        if let Some(k) = self.key(a) {
            self.sets.remove(&k);
        }
        self.chosen = None;
        self.drag = None;
        self.open_angle = None;
        self.menu = None;
        self.drawing_angle = false;
        self.creating = false;
        self.open_poly = None;
        self.moving = None;
    }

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

mod values;
mod draw;
mod input;
mod panel;
mod profile;
pub(crate) use draw::*;
use {values::*, profile::*};

#[cfg(test)]
#[path = "measure_ui_tests.rs"]
mod tests;
