//! Display settings. There is one set for images, one for FFTs and one for 4D-STEM diffraction
//! patterns, and every view of a kind uses the set of that kind. The right column's Display
//! section edits the set of the active view.

use fsb_engine::{Colormap, Family};
use eframe::egui::{self, Pos2, Rect, RichText, Sense, Stroke};

use fsb_engine::filters::fft_view::FftImage;
use fsb_engine::{Look, Mode};

use crate::graph::Stats;
use crate::out::pane_export::Limits;
use crate::picture::fft_pane::FftPane;
use crate::picture::panel::Picture;
use crate::picture::cmap_picker;
use crate::picture::compare::{self, ViewMode, Which};
use crate::style::Pal;

/// Which kind of view was last pressed in.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Active {
    #[default]
    Image,
    Fft,
}

/// The colour-map choices: one each for images and FFTs, one for the residual of each, and one
/// for 4D-STEM diffraction patterns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Slot {
    Image,
    Fft,
    ImageResidual,
    FftResidual,
    Pattern,
}

impl Slot {
    /// A residual always uses a diverging map, and anything else a sequential one.
    pub fn family(self) -> Family {
        match self {
            Slot::Image | Slot::Fft | Slot::Pattern => Family::Sequential,
            Slot::ImageResidual | Slot::FftResidual => Family::Diverging,
        }
    }
}

/// A residual's look: one limit either side of zero, as a multiple of the automatic one, and a
/// gamma applied to both signs.
#[derive(Clone, Copy, Debug)]
pub struct ResidualLook {
    /// Always a diverging map.
    pub cmap: Colormap,
    pub limit: f32,
    pub gamma: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ImageLook {
    pub cmap: Colormap,
    pub lo_pct: f32,
    pub hi_pct: f32,
    pub gamma: f32,
    /// Values shown on a log scale (the black and white points stay percentiles).
    pub log: bool,
    pub residual: ResidualLook,
}

impl ImageLook {
    /// The Auto button: black and white at `AUTO_PCT` from each end. Linear or Log is a switch of
    /// its own. Set aside: Auto pressed again switching to Log, which was the only way to Log.
    pub fn auto(&mut self) {
        (self.lo_pct, self.hi_pct) = (AUTO_PCT, 100.0 - AUTO_PCT);
    }
}

/// FFT limits, as fractions of the way from the automatic black to the automatic white.
#[derive(Clone, Copy, Debug)]
pub struct FftLimits {
    pub lo: f32,
    pub hi: f32,
    pub gamma: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct FftLook {
    pub cmap: Colormap,
    pub log: bool,
    pub normal: FftLimits,
    pub logged: FftLimits,
    pub residual: ResidualLook,
}

impl FftLook {
    pub fn limits(&self) -> FftLimits {
        if self.log { self.logged } else { self.normal }
    }
    pub fn limits_mut(&mut self) -> &mut FftLimits {
        if self.log { &mut self.logged } else { &mut self.normal }
    }
}

/// 4D-STEM diffraction patterns' look: black and white as fractions of the automatic range (0 to
/// the 99.9th percentile of the counts, or of their log), and gamma, kept for each scale.
#[derive(Clone, Copy, Debug)]
pub struct PatternLook {
    pub cmap: Colormap,
    pub log: bool,
    pub normal: FftLimits,
    pub logged: FftLimits,
}

impl PatternLook {
    pub fn limits(&self) -> FftLimits {
        if self.log { self.logged } else { self.normal }
    }
    pub fn limits_mut(&mut self) -> &mut FftLimits {
        if self.log { &mut self.logged } else { &mut self.normal }
    }
}

/// Gamma on the FFT's magnitude, as in the Python app: it lifts the smooth background.
pub const FFT_GAMMA: f32 = 0.3;
/// An image's black and white points when opened, and after a double-click on the histogram, as
/// percentiles of its pixels.
pub const IMAGE_LO_PCT: f32 = 0.5;
pub const IMAGE_HI_PCT: f32 = 99.5;
/// What the Auto button leaves saturated at each end, in per cent (Nick, 25 Nov).
pub const AUTO_PCT: f32 = 0.1;
/// A residual's limit when opened, as a multiple of the automatic one.
pub const RESIDUAL_LIMIT: f32 = 1.0;

#[derive(Clone, Copy, Debug)]
pub struct Display {
    pub active: Active,
    pub image: ImageLook,
    pub fft: FftLook,
    pub pattern: PatternLook,
    /// A map being tried in the picker. It is only drawn: saving and settings use the chosen map.
    pub preview: Option<(Slot, Colormap)>,
}

impl Display {
    /// The chosen map.
    pub fn map(&self, s: Slot) -> Colormap {
        match s {
            Slot::Image => self.image.cmap,
            Slot::Fft => self.fft.cmap,
            Slot::ImageResidual => self.image.residual.cmap,
            Slot::FftResidual => self.fft.residual.cmap,
            Slot::Pattern => self.pattern.cmap,
        }
    }

    pub fn map_mut(&mut self, s: Slot) -> &mut Colormap {
        match s {
            Slot::Image => &mut self.image.cmap,
            Slot::Fft => &mut self.fft.cmap,
            Slot::ImageResidual => &mut self.image.residual.cmap,
            Slot::FftResidual => &mut self.fft.residual.cmap,
            Slot::Pattern => &mut self.pattern.cmap,
        }
    }

    /// Black dragged past white on the slot's histogram (a residual has one limit, never crossed).
    fn crossed(&self, s: Slot) -> bool {
        match s {
            Slot::Image => self.image.hi_pct < self.image.lo_pct,
            Slot::Fft => self.fft.limits().hi < self.fft.limits().lo,
            Slot::Pattern => self.pattern.limits().hi < self.pattern.limits().lo,
            Slot::ImageResidual | Slot::FftResidual => false,
        }
    }

    /// Shown the other way round: the map reversed or the handles crossed, not both. What the
    /// Reverse tick shows.
    pub fn inverted(&self, s: Slot) -> bool {
        self.map(s).is_reversed() != self.crossed(s)
    }

    /// Reverse ticked or unticked: crossed handles are put back the right way round, otherwise the
    /// map is reversed, so the two never cancel out.
    pub fn toggle_reverse(&mut self, s: Slot) {
        let swap = |t: &mut FftLimits| std::mem::swap(&mut t.lo, &mut t.hi);
        match s {
            Slot::Image if self.crossed(s) => std::mem::swap(&mut self.image.lo_pct, &mut self.image.hi_pct),
            Slot::Fft if self.crossed(s) => swap(self.fft.limits_mut()),
            Slot::Pattern if self.crossed(s) => swap(self.pattern.limits_mut()),
            _ => {
                let m = self.map_mut(s);
                *m = m.with_reversed(!m.is_reversed());
            }
        }
    }

    /// The map to draw with: the one being tried, if any, otherwise the chosen one.
    pub fn shown(&self, s: Slot) -> Colormap {
        match self.preview {
            Some((slot, m)) if slot == s => m,
            _ => self.map(s),
        }
    }

    pub fn new(cmap: Colormap) -> Self {
        Display {
            active: Active::Image,
            image: ImageLook { cmap, lo_pct: IMAGE_LO_PCT, hi_pct: IMAGE_HI_PCT, gamma: 1.0, log: false, residual: ResidualLook { cmap: Colormap::ICEBURN, limit: RESIDUAL_LIMIT, gamma: 1.0 } },
            fft: FftLook {
                cmap: Colormap::TORCH,
                log: false,
                normal: FftLimits { lo: 0.0, hi: 1.0, gamma: FFT_GAMMA },
                logged: FftLimits { lo: 0.0, hi: 1.0, gamma: 1.0 },
                residual: ResidualLook { cmap: Colormap::ICEBURN, limit: RESIDUAL_LIMIT, gamma: 0.5 },
            },
            pattern: PatternLook { cmap: Colormap::GREY, log: false, normal: FftLimits { lo: 0.0, hi: 1.0, gamma: 1.0 }, logged: FftLimits { lo: 0.0, hi: 1.0, gamma: 1.0 } },
            preview: None,
        }
    }

    /// The FFT's limits, for the FFT pane, the log-polar view and export.
    pub(crate) fn fft_limits(&self, levels: fsb_engine::filters::fft_view::Levels, signed: bool) -> Limits {
        let look = self.fft;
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

    /// The image's limits from its statistics, for the main area and export. `shading` says how
    /// the output `which` is best coloured, asked only when the limits depend on it.
    pub(crate) fn image_limits(&self, d: &Stats, which: Which, shading: impl FnOnce() -> fsb_engine::filters::Shading) -> Limits {
        let look = self.image;
        if which == Which::Residual {
            let limit = compare::residual_limit(&d.sorted) * look.residual.limit;
            Limits { lo: -limit, hi: limit, gamma: look.residual.gamma, mode: Mode::Diverging, slot: Slot::ImageResidual, map: None }
        } else if let fsb_engine::filters::Shading::Signed(map) = shading() {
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
        Look { lo: l.lo, hi: l.hi, gamma: l.gamma, map: l.map.unwrap_or_else(|| self.map(l.slot)), mode: l.mode }
    }

    /// The FFT's display settings, in the Display section and the right-click menu. Short, only the
    /// histogram with its handles; full, also Normal or Log and gamma.
    pub(crate) fn fft_display(&mut self, ui: &mut egui::Ui, p: &Pal, m: Option<&FftImage>, full: bool) {
        if full {
            ui.horizontal(|ui| {
                if ui.selectable_label(!self.fft.log, "Normal").clicked() {
                    self.fft.log = false;
                }
                if ui.selectable_label(self.fft.log, "Log").clicked() {
                    self.fft.log = true;
                }
            });
        }
        if let Some(m) = m {
            use fsb_engine::filters::fft_view::HIST_POWER;
            let log = self.fft.log;
            let l = self.fft.limits();
            let to_mark = |f: f32| if log { f } else { f.clamp(0.0, 1.0).powf(HIST_POWER) };
            let from_mark = |x: f32| if log { x } else { x.powf(1.0 / HIST_POWER) };
            let id = if log { "fft log" } else { "fft" };
            // The normal histogram is spaced by a power of the value; the log one evenly.
            let value: fn(f32) -> f32 = if log { even } else { |x| x.max(0.0).powf(1.0 / HIST_POWER) };
            let strip = Strip { map: self.shown(Slot::Fft), gamma: l.gamma, value };
            let e = histogram(ui, p, id, &m.hist[log as usize], [to_mark(l.lo), to_mark(l.hi)], Some(strip));
            let t = self.fft.limits_mut();
            if e.reset {
                (t.lo, t.hi) = (0.0, 1.0);
            } else if let Some(q) = e.moved {
                (t.lo, t.hi) = (from_mark(q[0]), from_mark(q[1]));
            }
        }
        if !full {
            return;
        }
        let t = self.fft.limits_mut();
        let inverted = if t.hi < t.lo { "  ·  inverted" } else { "" };
        ui.label(RichText::new(format!("Black {:.3}  ·  white {:.3}{inverted}", t.lo, t.hi)).size(11.0).color(p.text3));
        gamma_row(ui, p, &mut t.gamma, 0.1..=3.0);
    }
}

/// What a histogram's handles did this frame.
#[derive(Default)]
pub struct HistEvent {
    /// The marks after a drag: min, then max.
    pub moved: Option<[f32; 2]>,
    /// Double-clicked: back to the defaults.
    pub reset: bool,
}

const BARS_H: f32 = 64.0;
const STRIP_H: f32 = 7.0;
const HANDLE_H: f32 = 11.0;

/// The colour strip under a histogram: the map, its gamma, and how a place across the histogram
/// turns into the value the map is spread over (the FFT's histogram is not evenly spaced).
#[derive(Clone, Copy)]
pub struct Strip {
    pub map: Colormap,
    pub gamma: f32,
    pub value: fn(f32) -> f32,
}

/// Evenly spaced: the place is the value.
pub fn even(f: f32) -> f32 {
    f
}

/// Where a place `f` across the histogram falls on the colour map, from 0 to 1. `marks` are min
/// and max; max left of min inverts the map.
pub fn map_position(f: f32, marks: [f32; 2], gamma: f32, value: fn(f32) -> f32) -> f32 {
    let (lo, hi) = (value(marks[0]), value(marks[1]));
    let span = hi - lo;
    let span = if span >= 0.0 { span.max(1e-6) } else { span.min(-1e-6) };
    ((value(f) - lo) / span).clamp(0.0, 1.0).powf(gamma)
}

/// The mark nearest a point, as fractions of the width: 0 is min, 1 is max. On a tie the one the
/// point is beyond wins, so two handles on top of each other can still be pulled apart.
pub fn nearest_mark(f: f32, marks: [f32; 2]) -> usize {
    let (d0, d1) = ((f - marks[0]).abs(), (f - marks[1]).abs());
    if (d0 - d1).abs() < 1e-4 { if (f > marks[0]) == (marks[1] >= marks[0]) { 1 } else { 0 } } else if d0 < d1 { 0 } else { 1 }
}

/// A histogram (log counts) with a black-point handle (min) and a white-point handle (max) under
/// it, at `marks`, as fractions of its width. Drag a handle, or anywhere nearer it than the other,
/// to move it. Dragging one past the other inverts the map. With `map`, a strip under the bars
/// shows the colour each value gets. Double-click to go back to the defaults.
/// How the histograms are drawn: counts (on a log scale) or the cumulative share of pixels, and
/// whether the response curve is drawn over them.
#[derive(Clone, Copy, Debug)]
struct HistView {
    cumulative: bool,
    curve: bool,
}

impl Default for HistView {
    fn default() -> Self {
        HistView { cumulative: false, curve: true }
    }
}

/// Each bar's height, 0 to 1: the count on a log scale, or the share of pixels at or below it.
fn bar_heights(hist: &[u32], cumulative: bool) -> Vec<f32> {
    if cumulative {
        let total = hist.iter().map(|&c| c as f64).sum::<f64>().max(1.0);
        let mut run = 0.0;
        return hist.iter().map(|&c| {
            run += c as f64;
            (run / total) as f32
        }).collect();
    }
    let mx = hist.iter().copied().max().unwrap_or(1).max(1) as f32;
    hist.iter().map(|&c| (c as f32).ln_1p() / mx.ln_1p()).collect()
}

pub fn histogram(ui: &mut egui::Ui, p: &Pal, id: &str, hist: &[u32], marks: [f32; 2], strip_of: Option<Strip>) -> HistEvent {
    let w = ui.available_width().max(120.0);
    let (all, resp) = ui.allocate_exact_size(egui::vec2(w, BARS_H + 3.0 + STRIP_H + HANDLE_H + 2.0), Sense::click_and_drag());
    let resp = resp.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
    let r = Rect::from_min_size(all.min, egui::vec2(w, BARS_H));
    let strip = Rect::from_min_size(Pos2::new(r.left(), r.bottom() + 3.0), egui::vec2(w, STRIP_H));
    let painter = ui.painter_at(all);
    painter.rect_filled(r, 3.0, p.bgv);
    // How every histogram is drawn, chosen from its right-click menu; the same for all of them.
    let view_id = egui::Id::unique("histogram view");
    let mut view = ui.data(|d| d.get_temp::<HistView>(view_id)).unwrap_or_default();
    let bw = r.width() / hist.len().max(1) as f32;
    let heights = bar_heights(hist, view.cumulative);
    for (k, &f) in heights.iter().enumerate() {
        if f <= 0.0 {
            continue;
        }
        let hgt = f * (r.height() - 4.0);
        let x = r.left() + k as f32 * bw;
        painter.rect_filled(Rect::from_min_max(Pos2::new(x, r.bottom() - hgt), Pos2::new(x + bw + 0.3, r.bottom())), 0.0, p.text3);
    }
    // The response: how bright each value is drawn, from black at the left handle to white at the
    // right, bent by gamma.
    if let (Some(s), true) = (&strip_of, view.curve) {
        let n = (r.width() / 2.0).max(8.0) as usize;
        let pts: Vec<Pos2> = (0..=n)
            .map(|i| {
                let f = i as f32 / n as f32;
                let t = map_position(f, marks, s.gamma, s.value);
                Pos2::new(r.left() + f * r.width(), r.bottom() - 2.0 - t * (r.height() - 4.0))
            })
            .collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.5, p.text)));
    }
    resp.context_menu(|ui| {
        if ui.radio(!view.cumulative, "Counts").clicked() {
            view.cumulative = false;
        }
        if ui.radio(view.cumulative, "Cumulative").clicked() {
            view.cumulative = true;
        }
        ui.separator();
        ui.checkbox(&mut view.curve, "Response curve");
    });
    ui.data_mut(|d| d.insert_temp(view_id, view));
    let x_of = |f: f32| r.left() + f.clamp(0.0, 1.0) * r.width();
    let at = |q: Pos2| ((q.x - r.left()) / r.width()).clamp(0.0, 1.0);

    // The colours each value gets.
    if let Some(s) = strip_of {
        let step = 2.0;
        let mut x = strip.left();
        while x < strip.right() {
            let t = map_position((x + step / 2.0 - r.left()) / r.width(), marks, s.gamma, s.value);
            let c = s.map.rgb((t * (s.map.len() - 1) as f32).round() as usize);
            painter.rect_filled(Rect::from_min_max(Pos2::new(x, strip.top()), Pos2::new((x + step).min(strip.right()), strip.bottom())), 0.0, egui::Color32::from_rgb(c[0], c[1], c[2]));
            x += step;
        }
    }

    // Which handle is being dragged, or would be.
    let store = ui.make_persistent_id(("histogram handle", id));
    if resp.drag_started() {
        if let Some(q) = resp.interact_pointer_pos() {
            let which = nearest_mark(at(q), marks);
            ui.data_mut(|d| d.insert_temp(store, which));
        }
    }
    let lit = if resp.dragged() { ui.data(|d| d.get_temp::<usize>(store)) } else { resp.hover_pos().map(|q| nearest_mark(at(q), marks)) };

    for (i, &f) in marks.iter().enumerate() {
        let x = x_of(f);
        let on = lit == Some(i);
        painter.line_segment([Pos2::new(x, r.top()), Pos2::new(x, r.bottom())], Stroke::new(if on { 2.0 } else { 1.2 }, p.accent));
        // Dark for black, light for white, as in a levels control.
        let (fill, edge) = if i == 0 { (egui::Color32::from_gray(25), egui::Color32::from_gray(200)) } else { (egui::Color32::from_gray(235), egui::Color32::from_gray(60)) };
        let top = strip.bottom() + 1.0;
        let s = if on { 6.0 } else { 5.0 };
        let tri = vec![Pos2::new(x, top), Pos2::new(x - s, top + HANDLE_H), Pos2::new(x + s, top + HANDLE_H)];
        painter.add(egui::Shape::convex_polygon(tri, fill, Stroke::new(if on { 1.5 } else { 1.0 }, if on { p.accent } else { edge })));
    }

    let mut out = HistEvent { reset: resp.double_clicked(), ..Default::default() };
    if resp.dragged() && !out.reset {
        if let (Some(which), Some(q)) = (ui.data(|d| d.get_temp::<usize>(store)), resp.interact_pointer_pos()) {
            let mut m = marks;
            m[which.min(1)] = at(q);
            out.moved = Some(m);
        }
    }
    out
}

/// Where minus and plus the limit fall on a histogram covering `range`, as fractions of its width.
/// `limit` is a multiple of the automatic limit `auto`.
fn residual_marks(limit: f32, auto: f32, range: (f32, f32)) -> [f32; 2] {
    let span = (range.1 - range.0).max(f32::MIN_POSITIVE);
    let x = |v: f32| (v - range.0) / span;
    [x(-limit * auto), x(limit * auto)]
}

/// The limit, as a multiple of `auto`, that a mark dragged to this fraction of the width stands for.
fn limit_from_mark(at: f32, auto: f32, range: (f32, f32)) -> f32 {
    let v = range.0 + at * (range.1 - range.0);
    (v.abs() / auto.max(f32::MIN_POSITIVE)).clamp(0.01, 2.0)
}

/// What the Display section reads of the rest of the window.
pub(crate) struct DisplayIn<'a> {
    pub pal: Pal,
    /// The FFT pane: the FFT whose settings are shown.
    pub fft: &'a FftPane,
    /// The picture on screen is in colour, so its grey settings are greyed.
    pub colour: bool,
    /// The statistics of the image on screen, when it is the selected file's.
    pub stats: Option<Stats>,
}

impl Picture {
    /// The Display section: the settings of the active view. Short, only the histogram; full, also
    /// the colour map and the sliders. (A 4D file's pattern has its own.)
    pub(crate) fn display_section(&mut self, ui: &mut egui::Ui, full: bool, d: &DisplayIn) {
        let residual = self.cmp.probe.is_some() && self.cmp.mode == ViewMode::Residual;
        match (self.disp.active, residual) {
            (Active::Image, false) => self.image_display(ui, full, d),
            (Active::Image, true) => self.residual_display(ui, false, full, d),
            (Active::Fft, true) => self.residual_display(ui, true, full, d),
            (Active::Fft, false) => {
                if full {
                    cmap_picker::show(ui, &d.pal, &mut self.picker, &mut self.disp, Slot::Fft);
                }
                let shown = d.fft.current();
                self.disp.fft_display(ui, &d.pal, shown.as_deref(), full);
            }
        }
    }

    /// A residual: its own diverging colour map, one limit either side of zero, and gamma. Either
    /// handle sets the limit.
    fn residual_display(&mut self, ui: &mut egui::Ui, fft: bool, full: bool, d: &DisplayIn) {
        let p = d.pal;
        if full {
            cmap_picker::show(ui, &p, &mut self.picker, &mut self.disp, if fft { Slot::FftResidual } else { Slot::ImageResidual });
        }
        // The histogram, the automatic limit, and the range the histogram really covers: an FFT
        // residual's is plus and minus its limit, an image residual's is its own, often lopsided.
        let hist = if fft {
            d.fft.shown_of(Which::Residual).map(|m| (m.hist[0].clone(), m.levels.limit, (-m.levels.limit, m.levels.limit)))
        } else {
            self.cmp.stats_of(Which::Residual).map(|q| ((*q.hist).clone(), crate::picture::compare::residual_limit(&q.sorted), q.hist_range))
        };
        let look = if fft { &mut self.disp.fft.residual } else { &mut self.disp.image.residual };
        if let Some((h, auto, range)) = hist {
            let marks = residual_marks(look.limit, auto, range);
            let e = histogram(ui, &p, "residual", &h, marks, None);
            if e.reset {
                look.limit = RESIDUAL_LIMIT;
            } else if let Some(q) = e.moved {
                let moved = if (q[0] - marks[0]).abs() > (q[1] - marks[1]).abs() { q[0] } else { q[1] };
                look.limit = limit_from_mark(moved, auto, range);
            }
        }
        if full {
            ui.label(RichText::new(format!("Limit ×{:.2}", look.limit)).size(11.0).color(p.text3));
            gamma_row(ui, &p, &mut look.gamma, 0.1..=3.0);
        }
    }

    /// Black, white, gamma, the colour map and Log are greyed while the picture is in colour.
    fn image_display(&mut self, ui: &mut egui::Ui, full: bool, d: &DisplayIn) {
        ui.add_enabled_ui(!d.colour, |ui| self.image_display_grey(ui, full, d));
    }

    fn image_display_grey(&mut self, ui: &mut egui::Ui, full: bool, d: &DisplayIn) {
        let p = d.pal;
        if full {
            cmap_picker::show(ui, &p, &mut self.picker, &mut self.disp, Slot::Image);
            ui.add_space(4.0);
        }
        // Only the selected file's image: the last file's stays on screen while the next is read.
        if let Some(d) = &d.stats {
            let (h0, h1) = d.hist_range;
            let frac = |v: f32| (v - h0) / (h1 - h0);
            let look = &mut self.disp.image;
            let marks = [frac(d.percentile(look.lo_pct as f64)), frac(d.percentile(look.hi_pct as f64))];
            let e = histogram(ui, &p, "image", &d.hist, marks, Some(Strip { map: self.disp.shown(Slot::Image), gamma: self.disp.image.gamma, value: even }));
            let look = &mut self.disp.image;
            if e.reset {
                (look.lo_pct, look.hi_pct) = (IMAGE_LO_PCT, IMAGE_HI_PCT);
            } else if let Some(m) = e.moved {
                look.lo_pct = d.percent_of(h0 + m[0] * (h1 - h0));
                look.hi_pct = d.percent_of(h0 + m[1] * (h1 - h0));
            }
        } else {
            ui.label(RichText::new("No image").size(11.5).color(p.text3));
        }
        if full {
            let look = &mut self.disp.image;
            let inverted = if look.hi_pct < look.lo_pct { "  ·  inverted" } else { "" };
            ui.horizontal(|ui| {
                if ui.small_button("Auto").on_hover_text("0.1 % saturated each end").clicked() {
                    look.auto();
                }
                ui.add_space(6.0);
                if ui.selectable_label(!look.log, "Linear").clicked() {
                    look.log = false;
                }
                if ui.selectable_label(look.log, "Log").clicked() {
                    look.log = true;
                }
                ui.add_space(6.0);
                ui.label(RichText::new(format!("Black {:.2} %  ·  white {:.2} %{inverted}", look.lo_pct, look.hi_pct)).size(11.0).color(p.text3));
            });
            gamma_row(ui, &p, &mut look.gamma, 0.2..=3.0);
        }
    }
}

/// The gamma slider, the one slider left under a histogram.
pub(crate) fn gamma_row(ui: &mut egui::Ui, p: &Pal, gamma: &mut f32, range: std::ops::RangeInclusive<f32>) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Gamma").color(p.text2));
        ui.spacing_mut().slider_width = (ui.available_width() - 60.0).max(60.0);
        ui.add(egui::Slider::new(gamma, range).max_decimals(2));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_bars_rise_to_one_and_counts_peak_at_one() {
        let h = [0, 2, 6, 2];
        let c = bar_heights(&h, true);
        assert_eq!(c, vec![0.0, 0.2, 0.8, 1.0]);
        let n = bar_heights(&h, false);
        assert_eq!(n[2], 1.0);
        assert!(n[0] == 0.0 && n[1] > 0.0 && n[1] < 1.0);
    }

    #[test]
    fn auto_sets_black_and_white_and_leaves_log_alone() {
        let mut look = Display::new(Colormap::TORCH).image;
        look.lo_pct = 3.0;
        look.auto();
        assert_eq!((look.lo_pct, look.hi_pct, look.log), (AUTO_PCT, 100.0 - AUTO_PCT, false));
        look.auto();
        assert!(!look.log, "pressed again it stays linear");
        look.log = true;
        look.hi_pct = 90.0;
        look.auto();
        assert!(look.log && look.hi_pct == 100.0 - AUTO_PCT, "and stays log");
    }

    #[test]
    fn reverse_and_crossed_handles_are_one_setting() {
        let mut d = Display::new(Colormap::TORCH);
        assert!(!d.inverted(Slot::Image));
        // Ticking Reverse with the handles the right way round reverses the map.
        d.toggle_reverse(Slot::Image);
        assert!(d.inverted(Slot::Image) && d.image.cmap.is_reversed());
        d.toggle_reverse(Slot::Image);
        assert!(!d.inverted(Slot::Image) && !d.image.cmap.is_reversed());
        // Handles dragged past each other tick Reverse; unticking puts them back, map unchanged.
        (d.image.lo_pct, d.image.hi_pct) = (99.5, 0.5);
        assert!(d.inverted(Slot::Image));
        d.toggle_reverse(Slot::Image);
        assert!(!d.inverted(Slot::Image) && !d.image.cmap.is_reversed());
        assert_eq!((d.image.lo_pct, d.image.hi_pct), (0.5, 99.5));
        // The same for the FFT, on the scale in use.
        d.fft.log = true;
        (d.fft.logged.lo, d.fft.logged.hi) = (1.0, 0.0);
        assert!(d.inverted(Slot::Fft));
        d.toggle_reverse(Slot::Fft);
        assert!(!d.inverted(Slot::Fft) && (d.fft.logged.lo, d.fft.logged.hi) == (0.0, 1.0));
        // A residual has no handles to cross: only its map turns.
        d.toggle_reverse(Slot::ImageResidual);
        assert!(d.inverted(Slot::ImageResidual));
    }

    #[test]
    fn dragging_black_past_white_inverts_the_map() {
        // Normal: black at the left handle, white at the right.
        assert_eq!(map_position(0.2, [0.2, 0.8], 1.0, even), 0.0);
        assert_eq!(map_position(0.8, [0.2, 0.8], 1.0, even), 1.0);
        assert!((map_position(0.5, [0.2, 0.8], 1.0, even) - 0.5).abs() < 1e-6);
        // Inverted: the black handle is now on the right.
        assert_eq!(map_position(0.8, [0.8, 0.2], 1.0, even), 0.0);
        assert_eq!(map_position(0.2, [0.8, 0.2], 1.0, even), 1.0);
        assert_eq!(map_position(0.0, [0.8, 0.2], 1.0, even), 1.0);
        // Handles on top of each other: no division by zero.
        assert!(map_position(0.5, [0.5, 0.5], 1.0, even).is_finite());
    }

    #[test]
    fn the_nearest_handle_is_the_one_dragged() {
        assert_eq!(nearest_mark(0.1, [0.2, 0.8]), 0);
        assert_eq!(nearest_mark(0.7, [0.2, 0.8]), 1);
        // On top of each other: pulling right takes the white handle, left the black.
        assert_eq!(nearest_mark(0.55, [0.5, 0.5]), 1);
        assert_eq!(nearest_mark(0.45, [0.5, 0.5]), 0);
    }

    #[test]
    fn residual_markers_sit_where_their_values_are() {
        // An FFT residual's histogram spans exactly its limit: the default is at the two edges.
        assert_eq!(residual_marks(1.0, 5.0, (-5.0, 5.0)), [0.0, 1.0]);
        assert_eq!(residual_marks(0.5, 5.0, (-5.0, 5.0)), [0.25, 0.75]);
        // An image residual's is lopsided: zero is not in the middle.
        let [lo, hi] = residual_marks(1.0, 2.0, (-2.0, 6.0));
        assert_eq!((lo, hi), (0.0, 0.5));
    }

    #[test]
    fn dragging_a_residual_marker_gives_the_limit_it_shows() {
        for (limit, auto, range) in [(0.5, 5.0, (-5.0, 5.0)), (0.8, 2.0, (-2.0, 6.0)), (1.5, 1.0, (-2.0, 2.0))] {
            let [lo, hi] = residual_marks(limit, auto, range);
            assert!((limit_from_mark(lo, auto, range) - limit).abs() < 1e-5);
            assert!((limit_from_mark(hi, auto, range) - limit).abs() < 1e-5);
        }
        // Dragged onto zero: the smallest limit, never zero.
        assert_eq!(limit_from_mark(0.5, 5.0, (-5.0, 5.0)), 0.01);
    }
}
