//! Comparing a layer's input with its output. What is compared follows the selection in the
//! layers panel. This only changes what is on screen: copying always uses the final
//! image.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use fsb_engine::graph::{Data, Graph, OutRef, OutputDef, Shape, Shown};
use fsb_engine::filters::{ImageInfo, Plane, ViewKind};
use fsb_engine::filters::fft_view::Pixels;
use fsb_engine::loader::Loaded;

use crate::filters::{ReducedFrame, Stats};
use crate::picture::{pane, view};

/// The views on the bar, in order.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ViewMode {
    #[default]
    After,
    Before,
    Residual,
    SplitImage,
    SplitFft,
    /// One picture, the first left of a line that is dragged and the second right of it.
    Divider,
    /// One picture that swaps between the first and the second.
    Blink,
    /// A view of the selected layer's own (see `Filter::views`).
    Layer(ViewKind),
}

impl ViewMode {
    pub const ALL: [ViewMode; 7] = [ViewMode::After, ViewMode::Before, ViewMode::Residual, ViewMode::SplitImage, ViewMode::SplitFft, ViewMode::Divider, ViewMode::Blink];

    pub fn name(self) -> &'static str {
        match self {
            ViewMode::After => "After",
            ViewMode::Before => "Before",
            ViewMode::Residual => "Residual",
            ViewMode::SplitImage => "Split image",
            ViewMode::SplitFft => "Split FFT",
            ViewMode::Divider => "Divider",
            ViewMode::Blink => "Blink",
            ViewMode::Layer(_) => "",
        }
    }

    /// One step along a bar holding `modes`, stopping at the ends.
    pub fn step_among(self, forward: bool, modes: &[ViewMode]) -> ViewMode {
        let i = modes.iter().position(|m| *m == self).unwrap_or(0);
        let j = if forward { (i + 1).min(modes.len().saturating_sub(1)) } else { i.saturating_sub(1) };
        modes.get(j).copied().unwrap_or(self)
    }

    /// The views on the bar for a layer that offers views of its own: the usual ones, then its own.
    pub fn with_layer_views(kinds: &[ViewKind]) -> Vec<ViewMode> {
        ViewMode::ALL.iter().copied().chain(kinds.iter().map(|k| ViewMode::Layer(*k))).collect()
    }
}

/// A version of the image.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Which {
    /// The end of the stack.
    Final,
    Before,
    After,
    Residual,
    /// The third and fourth of three or four boxes shown side by side.
    Third,
    Fourth,
}

impl Which {
    pub fn index(self) -> usize {
        self as usize
    }
    pub const COUNT: usize = 6;

    /// The pane of a box beyond the second: its place among the extras.
    pub fn extra(self) -> Option<usize> {
        match self {
            Which::Third => Some(0),
            Which::Fourth => Some(1),
            _ => None,
        }
    }

    /// The version of a comparison that takes its contrast, and its FFT's, from Before when they are shared.
    pub fn follows_before(self) -> bool {
        matches!(self, Which::After | Which::Third | Which::Fourth)
    }
}

/// What a pane shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    Image(Which),
    Fft(Which),
}

/// What the main area and the small pane show.
#[cfg(test)]
pub fn layout(comparing: bool, mode: ViewMode, swapped: bool) -> (Vec<Part>, Part) {
    layout_beside(comparing, mode, swapped, false, false)
}

/// As [`layout`]. `beside`: the selected layer is worked on the FFT of its input (Bragg), so
/// that FFT sits on the left of the main area, with the image the view bar chooses on the right:
/// for Split image, both halves. Split FFT stays as it is. `blink_after`: Blink is showing After.
pub fn layout_beside(comparing: bool, mode: ViewMode, swapped: bool, beside: bool, blink_after: bool) -> (Vec<Part>, Part) {
    let plain = |w: Which| if swapped { (vec![Part::Fft(w)], Part::Image(w)) } else { (vec![Part::Image(w)], Part::Fft(w)) };
    if beside && comparing {
        match mode {
            ViewMode::After => return (vec![Part::Fft(Which::Before), Part::Image(Which::After)], Part::Fft(Which::After)),
            ViewMode::Before => return (vec![Part::Fft(Which::Before), Part::Image(Which::Before)], Part::Image(Which::After)),
            ViewMode::Residual => return (vec![Part::Fft(Which::Before), Part::Image(Which::Residual)], Part::Fft(Which::Residual)),
            ViewMode::SplitImage => return (vec![Part::Fft(Which::Before), Part::Image(Which::Before), Part::Image(Which::After)], Part::Fft(Which::After)),
            _ => {}
        }
    }
    if !comparing {
        // Selecting the top layer on After is the final image.
        return plain(Which::Final);
    }
    match mode {
        ViewMode::After => plain(Which::After),
        ViewMode::Before => plain(Which::Before),
        ViewMode::Residual => plain(Which::Residual),
        ViewMode::SplitImage | ViewMode::Divider => (vec![Part::Image(Which::Before), Part::Image(Which::After)], Part::Fft(Which::After)),
        ViewMode::SplitFft => (vec![Part::Fft(Which::Before), Part::Fft(Which::After)], Part::Image(Which::After)),
        ViewMode::Blink => plain(if blink_after { Which::After } else { Which::Before }),
        // The peaks go on the layer's input, and the maps on what the patches are cut from: both
        // are Before, with the level chosen in `probe_for_level`.
        // Always the image in the main area, even with the FFT swapped into it.
        ViewMode::Layer(ViewKind::Marks | ViewKind::Maps) => (vec![Part::Image(Which::Before)], Part::Fft(Which::Before)),
        // The main area draws the tiles instead of this, and the small pane shows the result.
        ViewMode::Layer(ViewKind::Tiles) => (vec![Part::Image(Which::After)], Part::Image(Which::After)),
    }
}

/// Which two points of the stack to compare, as levels (after this many switched-on layers, 0 the
/// file's own image), or `None` when the final image is all that's needed. `on` says which
/// layers are switched on, bottom first, and `selected` which are selected.
#[cfg(test)]
pub fn probe_for(on: &[bool], selected: &[bool], mode: ViewMode) -> Option<(usize, usize)> {
    probe_for_level(on, selected, mode, None)
}

/// As [`probe_for`], with `before_level` the level of the stack the selected layer's Before shows
/// when that isn't its input (see `Filter::before_level`). The Peaks view always shows the input.
pub fn probe_for_level(on: &[bool], selected: &[bool], mode: ViewMode, before_level: Option<usize>) -> Option<(usize, usize)> {
    let lo = selected.iter().position(|s| *s)?;
    let hi = selected.iter().rposition(|s| *s)?;
    let active = on.iter().filter(|x| **x).count();
    if active == 0 {
        return None;
    }
    let mut before = on[..lo].iter().filter(|x| **x).count();
    if mode != ViewMode::Layer(ViewKind::Marks) {
        if let Some(l) = before_level {
            before = before.min(l);
        }
    }
    let after = on[..=hi].iter().filter(|x| **x).count();
    // After, for a selection reaching the top of the stack, is the final image.
    if mode == ViewMode::After && after == active {
        return None;
    }
    Some((before, after))
}

/// The limit either side of zero for a residual: from the near-largest size, so that a few
/// extreme pixels don't set it.
pub fn residual_limit(sorted: &[f32]) -> f32 {
    if sorted.is_empty() {
        return 1.0;
    }
    let at = |p: f64| sorted[((sorted.len() - 1) as f64 * p).round() as usize].abs();
    let m = at(0.002).max(at(0.998));
    if m > 0.0 { m } else { 1.0 }
}

/// The identity of one frame of a file's own pixels: always its file, channel and frame.
pub fn raw_id(image: &Loaded, frame: usize) -> u64 {
    let mut h = DefaultHasher::new();
    (image.key, image.channel, frame, image.version).hash(&mut h);
    h.finish()
}

/// The image description of a result: `template`'s (the file's), with the result's own size and
/// pixel size, one frame.
pub fn result_meta(template: &Loaded, info: &ImageInfo) -> fsb_engine::thumb::ThumbMeta {
    let mut meta = template.meta.clone();
    meta.frames = 1;
    (meta.w, meta.h, meta.scale) = (info.w, info.h, info.scale);
    if info.scale.is_some() {
        meta.unit = info.unit.clone();
    }
    meta
}

/// The pixels of one frame of the file's own image, and their identity.
pub fn raw_pixels(raw: &Arc<Loaded>, frame: usize, nm_per_px: Option<f64>) -> (u64, Pixels) {
    let (w, h) = (raw.meta.w, raw.meta.h);
    let frame = frame.min((raw.data.len() / (w * h).max(1)).saturating_sub(1));
    (raw_id(raw, frame), Pixels { data: raw.data.clone(), offset: frame * w * h, w, h, step: 1, nm_per_px })
}

/// How far a version on screen is from being the finished result for this frame and selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SideState {
    /// Nothing to show yet.
    Nothing,
    /// A picture from an earlier frame or selection.
    Previous,
    /// A quick result.
    Preview,
    Finished,
}

/// What a version's label should add, if anything. `working` says a result is still on its way,
/// and `slow` is what a slow layer in this version has to say.
pub fn side_note(state: SideState, working: bool, slow: Option<String>) -> Option<String> {
    match (state, working) {
        (SideState::Nothing, true) => Some("working…".to_string()),
        (SideState::Nothing, false) => Some("stopped".to_string()),
        (SideState::Previous, true) => Some("working  ·  previous result".to_string()),
        (SideState::Previous, false) => Some("stopped  ·  previous result".to_string()),
        (SideState::Preview, _) if slow.is_some() => slow,
        (SideState::Preview, true) => Some("preview, working".to_string()),
        (SideState::Preview, false) => Some("preview only".to_string()),
        (SideState::Finished, _) => slow,
    }
}

/// A quick result over part of the image.
pub struct SidePreview {
    pub plane: Plane,
    pub rect: [usize; 4],
    pub step: usize,
    pub version: u64,
    pub stats: Stats,
}

/// One version of the image: its full-resolution result, any quick one over it, and its statistics.
#[derive(Default)]
pub struct Side {
    pub full: Option<Arc<Loaded>>,
    /// The frame of `full` to draw: a series when it is the file's own image.
    pub frame: usize,
    pending: Option<Arc<Loaded>>,
    offered: bool,
    pub preview: Option<SidePreview>,
    /// The quick result is older than the full one on its way, and goes when that arrives.
    preview_replaced: bool,
    pub stats: Option<Stats>,
    /// The statistics of `pending`, used from when it is on screen.
    pending_stats: Option<Stats>,
    /// The whole image of this version at full size, from its latest result: its size and pixel
    /// size, which a crop, bin or rotate below it changes.
    pub info: Option<ImageInfo>,
}

impl Side {
    /// The pixels of this version, and an identity for them, if it has any yet. A quick result
    /// counts if it covers the whole image.
    pub fn pixels(&self, raw: &Arc<Loaded>, nm_per_px: Option<f64>) -> Option<(u64, Pixels)> {
        // Its own size and pixel size, which a crop, bin or rotate below it changes.
        let (w, h, nm_per_px) = match &self.info {
            Some(i) => (i.w, i.h, i.nm_per_px()),
            None => (raw.meta.w, raw.meta.h, nm_per_px),
        };
        if let Some(q) = self.preview.as_ref().filter(|q| q.step > 1 && q.rect == [0, 0, w, h]) {
            return Some((q.version | 1 << 60, Pixels { data: q.plane.data.buffer().0.clone(), offset: q.plane.data.buffer().1, w: q.plane.w, h: q.plane.h, step: q.step, nm_per_px }));
        }
        if let Some(f) = &self.full {
            let own = Arc::ptr_eq(f, raw);
            let (w, h) = (f.meta.w, f.meta.h);
            // Never past the image's own frames, whatever frame was asked for.
            let offset = if own { self.frame.min((f.data.len() / (w * h).max(1)).saturating_sub(1)) * w * h } else { 0 };
            let id = if own { raw_id(f, self.frame) } else { f.key };
            return Some((id, Pixels { data: f.data.clone(), offset, w, h, step: 1, nm_per_px }));
        }
        None
    }

    /// A full result has reached the GPU: show it, with its own contrast.
    fn land(&mut self, l: Arc<Loaded>) {
        self.full = Some(l);
        self.frame = 0;
        self.pending = None;
        if let Some(st) = self.pending_stats.take() {
            self.stats = Some(st);
        }
        if std::mem::take(&mut self.preview_replaced) {
            self.preview = None;
        }
    }

    /// The value at an image pixel, from what is on screen.
    pub fn value_at(&self, x: usize, y: usize) -> Option<f32> {
        if let Some(q) = &self.preview {
            if x >= q.rect[0] && x < q.rect[2] && y >= q.rect[1] && y < q.rect[3] {
                let (px, py) = ((x - q.rect[0]) / q.step, (y - q.rect[1]) / q.step);
                return q.plane.data.get(py * q.plane.w + px).copied();
            }
        }
        let f = self.full.as_ref().filter(|f| x < f.meta.w && y < f.meta.h)?;
        f.data.get((self.frame * f.meta.h + y) * f.meta.w + x).copied()
    }

    /// The quick result placed over the picture, by adjusting the picture's drawing numbers.
    pub fn overlay(&self, u: &view::Uniforms, px_per_image_px: f32) -> Option<view::Overlay> {
        let p = self.preview.as_ref()?;
        let (w, h) = (p.plane.w as u32, p.plane.h as u32);
        let mut o = *u;
        o.origin = [u.origin[0] + p.rect[0] as f32 * px_per_image_px, u.origin[1] + p.rect[1] as f32 * px_per_image_px];
        o.pps = u.pps / p.step as f32;
        o.ppsy = u.ppsy / p.step as f32;
        o.w = w;
        o.h = h;
        o.ts = w.max(h).max(1);
        o.ntx = 1;
        o.frame = 0;
        o.ntiles = 1;
        o.sf = 0;
        o.sw = 0;
        o.sh = 0;
        o.smooth = (p.step > 1) as u32;
        Some(view::Overlay { w: p.plane.w, h: p.plane.h, data: p.plane.data.clone(), version: p.version | 1 << 59, u: o })
    }
}

/// A whole frame drawn over the picture, by adjusting the picture's drawing numbers: `data` is
/// `w` x `h`, each pixel `step` of the image's.
pub fn whole_overlay(u: &view::Uniforms, data: Arc<Vec<f32>>, w: usize, h: usize, step: usize, version: u64) -> view::Overlay {
    let mut o = *u;
    o.pps = u.pps / step as f32;
    o.ppsy = u.ppsy / step as f32;
    o.w = w as u32;
    o.h = h as u32;
    o.ts = o.w.max(o.h).max(1);
    o.ntx = 1;
    o.frame = 0;
    o.ntiles = 1;
    o.sf = 0;
    o.sw = 0;
    o.sh = 0;
    o.smooth = (step > 1) as u32;
    view::Overlay { w, h, data: data.into(), version, u: o }
}

/// One version of a comparison on one frame of a video, kept by the background run.
pub struct PairPlane {
    pub data: Arc<Vec<f32>>,
    pub w: usize,
    pub h: usize,
    /// A smaller copy to draw, if the frame is over the graphics card's texture limit.
    pub reduced: Option<ReducedFrame>,
}

/// What a comparison shows of one frame of a video, from the background run. All of it is
/// taken at once, so that the picture moves to a frame only when every part of it is there.
pub struct FramePair {
    pub frame: usize,
    /// What it was made for: the run, the two outputs compared and whether a residual is kept.
    pub tag: u64,
    /// Before, After and Residual. Before is None when it is the file's own image.
    pub planes: [Option<PairPlane>; 3],
    /// Their contrast statistics, the same on every frame of the run.
    pub stats: [Option<Stats>; 3],
}

impl FramePair {
    /// The identity of one of its versions' pixels.
    fn id(&self, i: usize) -> u64 {
        let mut h = DefaultHasher::new();
        (self.tag, self.frame, i, "pair").hash(&mut h);
        h.finish()
    }
}

/// Which of Before, After and Residual a version is.
fn side_index(w: Which) -> Option<usize> {
    match w {
        Which::Final | Which::Third | Which::Fourth => None,
        Which::Before => Some(0),
        Which::After => Some(1),
        Which::Residual => Some(2),
    }
}

/// Two outputs of a file's graph to compare, and their difference.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Probe {
    pub before: OutRef,
    pub after: OutRef,
    /// Before is the file's own image, which is always there for any frame.
    pub from_file: bool,
    /// A third and a fourth output shown beside the two.
    pub more: Vec<OutRef>,
}

impl Probe {
    /// The output a version of the comparison shows. None for the final image.
    pub fn out_of(&self, w: Which) -> Option<&OutRef> {
        match w {
            Which::Final => None,
            Which::Before => Some(&self.before),
            Which::After | Which::Residual => Some(&self.after),
            Which::Third => self.more.first(),
            Which::Fourth => self.more.get(1),
        }
    }

    /// How many outputs are shown side by side: two, or with a third and fourth, three or four.
    pub fn count(&self) -> usize {
        2 + self.more.len()
    }
}

/// What the picture shows, as the Filters panel tells it: outputs of the graph of a file's
/// channel, with what each will be.
#[derive(Clone)]
pub struct Shows {
    /// The file's key and channel.
    pub file: (u64, usize),
    /// The file's own image: where the channel's list starts.
    pub own: OutRef,
    /// The list's result when that is what the picture shows; None for the file's own image.
    pub end: Option<OutRef>,
    graph: Arc<Graph>,
    /// What every output of the graph will be ([`Graph::shapes`]).
    shapes: Arc<Vec<(OutRef, OutputDef, Shape)>>,
}

impl Shows {
    pub fn new(file: (u64, usize), own: OutRef, end: Option<OutRef>, graph: Arc<Graph>, shapes: Arc<Vec<(OutRef, OutputDef, Shape)>>) -> Shows {
        Shows { file, own, end, graph, shapes }
    }

    /// This output is the file's own image.
    pub fn is_own(&self, o: &OutRef) -> bool {
        *o == self.own
    }

    /// These are outputs of `raw`'s channel.
    pub fn is_of(&self, raw: &Loaded) -> bool {
        (raw.key, raw.channel) == self.file
    }

    /// The whole image an output will be, at full size: its size and pixel size, which a crop,
    /// bin or rotate before it changes.
    pub fn info_of(&self, o: &OutRef) -> Option<ImageInfo> {
        match &self.shapes.iter().find(|s| s.0 == *o)?.2 {
            Shape::Image { info, .. } => Some(info.clone()),
            _ => None,
        }
    }

    /// A point of one output at the same place of another, through the crops, bins and
    /// rotations between.
    pub fn map(&self, from: &OutRef, to: &OutRef, p: [f64; 2]) -> Option<[f64; 2]> {
        self.graph.map_point(&self.shapes, from, to, p)
    }

    /// How many times larger the pixels of `to` are than those of `from` (a bin between them).
    pub fn growth(&self, from: &OutRef, to: &OutRef) -> f64 {
        let (Some(a), Some(b)) = (self.map(from, to, [0.0, 0.0]), self.map(from, to, [1.0, 0.0])) else { return 1.0 };
        let step = (b[0] - a[0]).hypot(b[1] - a[1]);
        if step > 0.0 && step.is_finite() { 1.0 / step } else { 1.0 }
    }

    /// The output a pane of version `w` shows, with `probe` compared: None for the file's own
    /// image.
    pub fn output_of<'a>(&'a self, w: Which, probe: Option<&'a Probe>) -> Option<&'a OutRef> {
        let o = match (w, probe) {
            (Which::Final, _) => self.end.as_ref(),
            (_, Some(p)) => p.out_of(w),
            _ => None,
        };
        o.filter(|o| !self.is_own(o))
    }

    /// The whole image a pane of version `w` of `raw` shows, at full size: its size and pixel
    /// size. The file's own image is as `raw` is.
    pub fn frame_info(&self, w: Which, probe: Option<&Probe>, raw: &Loaded) -> ImageInfo {
        let own = ImageInfo::of(raw);
        if !self.is_of(raw) {
            return own;
        }
        self.output_of(w, probe).and_then(|o| self.info_of(o)).unwrap_or(own)
    }

    /// The view of the second half of a split, when Before and After are of different sizes or
    /// pixel sizes: `first`, the first half's, moved to the same place through what is between
    /// them and zoomed to the same scale on screen. `None` when both are in the same pixels.
    pub fn split_view(&self, first: pane::PanZoom, probe: &Probe, raw: &Loaded) -> Option<pane::PanZoom> {
        self.follow_view(first, probe, raw, Which::After)
    }

    /// The view of version `w` beside Before, as [`Shows::split_view`] gives it for After.
    pub fn follow_view(&self, first: pane::PanZoom, probe: &Probe, raw: &Loaded, w: Which) -> Option<pane::PanZoom> {
        let to = probe.out_of(w)?;
        let (a, b) = (self.frame_info(Which::Before, Some(probe), raw), self.frame_info(w, Some(probe), raw));
        if !self.is_of(raw) || crate::picture::main_view::same_frame(&a, &b) {
            return None;
        }
        let c = self.map(&probe.before, to, [first.center.x as f64, first.center.y as f64])?;
        // Pixels a bin made larger are shown larger, so that both halves show the same area.
        let grow = self.growth(&probe.before, to) as f32;
        Some(pane::PanZoom { zoom: first.zoom * grow, center: eframe::egui::Vec2::new(c[0] as f32, c[1] as f32), fit: first.fit })
    }
}

/// One version of a comparison as the engine showed it.
pub struct Came {
    pub shown: Shown,
    /// The whole image at this point of the list, at full size: its size and pixel size.
    pub info: ImageInfo,
}

/// The comparison on screen.
#[derive(Default)]
pub struct Compare {
    pub mode: ViewMode,
    /// Blink shows the second, not the first.
    pub blink_at: usize,
    pub probe: Option<Probe>,
    /// Before, After and Residual, then the third and fourth side by side.
    pub sides: [Side; 5],
    /// Before and After share one contrast.
    pub shared: bool,
    /// Before and After are of different sizes or pixel sizes (a crop, bin or rotate between
    /// them): there is no residual.
    pub no_residual: bool,
    version: u64,
    /// The frame and selection the latest result was for.
    answered: Option<((u64, usize, usize), Probe)>,
    /// The frame of a video the comparison is being shown on, from the background run. While it
    /// is there, the versions are its own.
    pub pair: Option<FramePair>,
    /// The frame the results on screen are of, and the frame of those on their way to the GPU.
    on_screen: Option<usize>,
    landing: Option<usize>,
}

impl Compare {
    pub fn side(&self, w: Which) -> Option<&Side> {
        match w {
            Which::Final => None,
            Which::Before => Some(&self.sides[0]),
            Which::After => Some(&self.sides[1]),
            Which::Residual => Some(&self.sides[2]),
            Which::Third => Some(&self.sides[3]),
            Which::Fourth => Some(&self.sides[4]),
        }
    }

    /// Which of the outputs side by side Blink shows: 0 is the first.
    pub fn blink_which(&self) -> usize {
        self.blink_at % self.probe.as_ref().map_or(2, |p| p.count())
    }

    /// Blink shows the second of two.
    pub fn blink_after(&self) -> bool {
        self.blink_which() == 1
    }

    /// Blink goes on to the next output, and from the last back to the first.
    pub fn step_blink(&mut self) {
        self.blink_at = (self.blink_which() + 1) % self.probe.as_ref().map_or(2, |p| p.count());
    }

    pub fn set_probe(&mut self, probe: Option<Probe>) {
        let none = probe.is_none();
        // Panes no longer side by side give up their pictures.
        let kept = probe.as_ref().map_or(0, |p| p.more.len());
        for s in self.sides.iter_mut().skip(3 + kept) {
            *s = Side::default();
        }
        self.probe = probe;
        // The video's versions were of the two outputs compared before.
        self.pair = None;
        if none {
            self.sides = Default::default();
            self.answered = None;
            self.no_residual = false;
            self.on_screen = None;
            self.landing = None;
        }
    }

    pub fn clear(&mut self) {
        self.probe = None;
        self.sides = Default::default();
        self.answered = None;
        self.no_residual = false;
        self.pair = None;
        self.on_screen = None;
        self.landing = None;
    }

    /// This version is the file's own image, which is always there for any frame.
    pub fn is_source(&self, w: Which) -> bool {
        w == Which::Before && self.probe.as_ref().is_some_and(|p| p.from_file)
    }

    /// The frame the comparison on screen is of: the background run's, or that of the latest
    /// results shown. None before any came. The file's own image is shown on that frame too, so
    /// that every version moves to a frame together.
    pub fn shown_frame(&self) -> Option<usize> {
        self.pair.as_ref().map(|p| p.frame).or(self.on_screen)
    }

    /// The background run's pixels of this version on the frame shown.
    fn pair_plane(&self, w: Which) -> Option<(&FramePair, usize, &PairPlane)> {
        let i = side_index(w)?;
        let p = self.pair.as_ref()?;
        Some((p, i, p.planes[i].as_ref()?))
    }

    /// This version is the background run's.
    pub fn from_pair(&self, w: Which) -> bool {
        self.pair_plane(w).is_some()
    }

    /// The background run's pixels of this version, and their identity.
    pub fn pair_pixels(&self, w: Which, nm_per_px: Option<f64>) -> Option<(u64, Pixels)> {
        let (p, i, q) = self.pair_plane(w)?;
        Some((p.id(i), Pixels { data: q.data.clone(), offset: 0, w: q.w, h: q.h, step: 1, nm_per_px }))
    }

    /// The background run's pixels of this version, to draw over the picture.
    pub fn pair_overlay(&self, w: Which, u: &view::Uniforms) -> Option<view::Overlay> {
        let (p, i, q) = self.pair_plane(w)?;
        let (data, pw, ph, step) = match &q.reduced {
            Some(r) => (r.data.clone(), r.w, r.h, r.step),
            None => (q.data.clone(), q.w, q.h, 1),
        };
        Some(whole_overlay(u, data, pw, ph, step, p.id(i) | 1 << 57))
    }

    /// The value at an image pixel of a version, from what is on screen.
    pub fn value_at(&self, w: Which, x: usize, y: usize) -> Option<f32> {
        if let Some((_, _, q)) = self.pair_plane(w) {
            return q.data.get(y * q.w + x).copied().filter(|_| x < q.w);
        }
        self.side(w)?.value_at(x, y)
    }

    /// The statistics a version's contrast is taken from, if it has its own yet.
    pub fn stats_of(&self, w: Which) -> Option<Stats> {
        if let Some(st) = self.pair.as_ref().zip(side_index(w)).and_then(|(p, i)| p.stats[i].clone()) {
            return Some(st);
        }
        let s = self.side(w)?;
        s.preview.as_ref().map(|q| q.stats.clone()).or_else(|| s.stats.clone())
    }

    /// The pixels of a version on this frame, if it has any yet. The original never stands in for
    /// a result that hasn't arrived.
    pub fn pixels_of(&self, w: Which, raw: &Arc<Loaded>, frame: usize, nm_per_px: Option<f64>) -> Option<(u64, Pixels)> {
        if self.is_source(w) {
            return Some(raw_pixels(raw, self.shown_frame().unwrap_or(frame), nm_per_px));
        }
        if let Some(p) = self.pair_pixels(w, nm_per_px) {
            return Some(p);
        }
        self.side(w)?.pixels(raw, nm_per_px)
    }

    /// How far this version is from the finished result for `source`.
    pub fn state_of(&self, w: Which, source: (u64, usize, usize)) -> SideState {
        if self.is_source(w) || self.from_pair(w) {
            return SideState::Finished;
        }
        let Some(s) = self.side(w) else { return SideState::Finished };
        if s.full.is_none() && s.preview.is_none() {
            SideState::Nothing
        } else if self.probe.as_ref().is_none_or(|p| self.answered.as_ref().is_none_or(|(at, q)| (*at, q) != (source, p))) {
            SideState::Previous
        } else if s.preview.is_some() {
            SideState::Preview
        } else {
            SideState::Finished
        }
    }

    /// Everything asked for is on screen at full resolution.
    pub fn settled(&self) -> bool {
        let asked = self.probe.as_ref().map_or(0, |p| p.more.len());
        self.probe.is_none() || self.sides.iter().enumerate().all(|(i, s)| (i == 2 && self.no_residual) || (i >= 3 && i - 3 >= asked) || (s.full.is_some() && s.pending.is_none() && s.preview.is_none()))
    }

    pub fn gpu_ids(&self) -> Vec<(u64, usize)> {
        self.sides.iter().flat_map(|s| s.full.iter().chain(s.pending.iter())).map(|l| (l.key, l.channel)).collect()
    }

    /// Take in a comparison from the engine: Before, After and their difference, each an image
    /// with its statistics and the part of itself it covers.
    #[cfg(test)]
    pub fn take(&mut self, probe: Probe, sides: [Option<Came>; 3], full: bool, template: &Arc<Loaded>, frame: usize, result_bit: u64) {
        self.take_with(probe, sides, Vec::new(), full, template, frame, result_bit);
    }

    /// As [`Compare::take`], with the third and fourth side by side as `more`.
    #[allow(clippy::too_many_arguments)]
    pub fn take_with(&mut self, probe: Probe, sides: [Option<Came>; 3], more: Vec<Option<Came>>, full: bool, template: &Arc<Loaded>, frame: usize, result_bit: u64) {
        if self.probe.as_ref() != Some(&probe) {
            return;
        }
        let sides: Vec<Option<Came>> = sides.into_iter().chain(more).collect();
        let from_source = probe.from_file;
        self.answered = Some(((template.key, template.channel, frame), probe));
        // A quick result is on screen at once; a full one when all of it is on the GPU.
        if !full {
            self.on_screen = Some(frame);
            self.landing = None;
        }
        self.no_residual = sides.get(2).is_none_or(|s| s.is_none());
        for (i, side) in sides.into_iter().enumerate() {
            self.version += 1;
            let Some(Came { shown: Shown { key, data: Ok(Data::Image(image)), stats: Some(st), .. }, info }) = side else {
                // Across a size change: no residual.
                self.sides[i] = Side::default();
                continue;
            };
            let plane = image.frame(0);
            let stats = Stats { sorted: Arc::new(st.sorted), hist: Arc::new(st.hist), hist_range: st.hist_range };
            let (rect, step) = (image.part.rect, image.part.step);
            let s = &mut self.sides[i];
            s.info = Some(info.clone());
            if !full {
                s.preview = Some(SidePreview { plane, rect, step, version: self.version, stats });
                s.preview_replaced = false;
                continue;
            }
            if i == 0 && from_source {
                // The file's own image is already on the GPU.
                s.full = Some(template.clone());
                s.frame = frame;
                s.pending = None;
                s.pending_stats = None;
                s.preview = None;
                s.stats = Some(stats);
                continue;
            }
            let key = key | result_bit;
            if s.full.as_ref().is_some_and(|f| f.key == key) {
                s.pending = None;
                s.pending_stats = None;
                s.preview = None;
                s.stats = Some(stats);
                continue;
            }
            let (small, small_wh) = st.small;
            let meta = result_meta(template, &info);
            s.pending = Some(Arc::new(Loaded {
                key,
                channel: 0,
                path: template.path.clone(),
                meta,
                data: plane.data.to_arc(),
                nframes: 1,
                small,
                small_wh,
                complete: true,
                shown_now: false,
                sorted: stats.sorted.to_vec(),
                hist: stats.hist.to_vec(),
                hist_range: stats.hist_range,
                read_ms: 0.0,
                stats_ms: 0.0,
                version: 0,
            }));
            s.offered = false;
            // Whatever is on screen stays, with its contrast, until this reaches the GPU.
            s.pending_stats = Some(stats);
            s.preview_replaced = true;
        }
        if full {
            if self.sides.iter().any(|s| s.pending.is_some()) {
                self.landing = Some(frame);
            } else {
                self.on_screen = Some(frame);
            }
        }
    }

    /// Send new results to the GPU, and show them once all their copies are there.
    pub fn step(&mut self, gpu: &view::Gpu) {
        for l in self.land_ready(&|id| gpu.on_gpu(id)) {
            gpu.offer_first(&l);
        }
    }

    /// Show the new results once every one of them is on the GPU (`on_gpu`), so that the
    /// versions move to a frame together. Gives those still to be sent there.
    fn land_ready(&mut self, on_gpu: &dyn Fn((u64, usize)) -> bool) -> Vec<Arc<Loaded>> {
        let mut send = Vec::new();
        let mut all = true;
        for s in &mut self.sides {
            let Some(l) = &s.pending else { continue };
            if !on_gpu((l.key, l.channel)) {
                all = false;
                if !s.offered {
                    s.offered = true;
                    send.push(l.clone());
                }
            }
        }
        if all {
            for s in &mut self.sides {
                if let Some(l) = s.pending.clone() {
                    s.land(l);
                }
            }
            if let Some(f) = self.landing.take() {
                self.on_screen = Some(f);
            }
        }
        send
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsb_engine::graph::{self, BoxId, Values};

    /// A two-frame image of 2 x 2 pixels.
    pub(crate) fn loaded(key: u64, channel: usize) -> Arc<Loaded> {
        let meta = fsb_engine::thumb::ThumbMeta { w: 2, h: 2, frames: 2, ..Default::default() };
        Arc::new(Loaded { key, channel, path: Default::default(), meta, data: Arc::new(vec![0.0; 8]), nframes: 2, small: Vec::new(), small_wh: (0, 0), complete: true, shown_now: false, sorted: Vec::new(), hist: Vec::new(), hist_range: (0.0, 1.0), read_ms: 0.0, stats_ms: 0.0, version: 0 })
    }

    #[test]
    fn the_file_s_own_pixels_are_identified_by_file_channel_and_frame() {
        let (first, other) = (loaded(5, 0), loaded(5, 2));
        // Another channel, held as a comparison's Before, against the first channel.
        let before = Side { full: Some(other.clone()), frame: 0, ..Default::default() };
        let (id, _) = before.pixels(&other, None).unwrap();
        assert_ne!(id, raw_id(&first, 0), "two channels must not share an FFT");
        // The same pixels reached either way are one identity, so their FFT is reused.
        assert_eq!(id, raw_pixels(&other, 0, None).0);
        // Frames differ too.
        let later = Side { full: Some(other.clone()), frame: 1, ..Default::default() };
        assert_ne!(later.pixels(&other, None).unwrap().0, id);
    }

    /// A version as the engine shows it: an image of one value, with its statistics.
    fn came(key: u64, value: f32, info: ImageInfo) -> Option<Came> {
        let image = graph::Image { data: vec![value; info.w * info.h].into(), w: info.w, h: info.h, frames: 1, part: graph::Part::whole(info.w, info.h, 1), info: Arc::new(info.clone()), values: Values::counts() };
        let stats = graph::Stats { sorted: vec![value], hist: vec![1], hist_range: (0.0, 1.0), small: (Vec::new(), (0, 0)) };
        Some(Came { shown: Shown { picture: 0, ask: 0, key, full: true, data: Ok(Data::Image(image)), stats: Some(stats), cached: false, work_ms: 0.0 }, info })
    }

    fn side(key: u64) -> Option<Came> {
        came(key, key as f32, ImageInfo { w: 2, h: 2, ..Default::default() })
    }

    fn compared() -> [Option<Came>; 3] {
        [side(1), side(2), side(3)]
    }

    /// After one row and after another.
    fn at(before: u64, after: u64) -> Probe {
        Probe { before: OutRef::new(BoxId(before), "result"), after: OutRef::new(BoxId(after), "result"), from_file: false, more: Vec::new() }
    }
    const P: (u64, u64) = (1, 2);
    const HERE: (u64, usize, usize) = (5, 0, 0);

    #[test]
    fn each_version_is_labelled_with_its_own_size_and_a_size_change_has_no_residual() {
        let raw = loaded(5, 0);
        let mut c = Compare::default();
        c.set_probe(Some(at(P.0, P.1)));
        // Before a bin, 2 x 2 at 0.1 nm; after it, 1 x 1 at 0.2 nm.
        let small = |key: u64| came(key, 7.0, ImageInfo { w: 1, h: 1, scale: Some(0.2), unit: "nm".into(), ..Default::default() });
        let both = || [side(1), small(2), None];
        c.take(at(P.0, P.1), both(), false, &raw, 0, 1 << 63);
        assert_eq!(c.sides[1].preview.as_ref().unwrap().rect, [0, 0, 1, 1], "a whole preview in its own pixels");
        c.take(at(P.0, P.1), both(), true, &raw, 0, 1 << 63);
        assert!(c.no_residual);
        for s in &mut c.sides[..2] {
            let l = s.pending.clone().unwrap();
            s.land(l);
        }
        assert!(c.settled(), "no residual is coming");
        let after = c.sides[1].full.clone().unwrap();
        assert_eq!((after.meta.w, after.meta.h, after.meta.scale, after.meta.unit.as_str()), (1, 1, Some(0.2), "nm"));
        let (_, px) = c.pixels_of(Which::After, &raw, 0, Some(0.1)).unwrap();
        assert_eq!((px.w, px.h, px.nm_per_px, px.frame().map(|f| f.len())), (1, 1, Some(0.2), Some(1)));
        assert_eq!(c.sides[1].value_at(0, 0), Some(7.0));
        assert_eq!(c.sides[1].value_at(1, 1), None);
        assert!(c.pixels_of(Which::Residual, &raw, 0, None).is_none());
    }

    #[test]
    fn a_third_and_fourth_land_with_the_others_and_each_has_its_own_pixels() {
        let raw = loaded(5, 0);
        let mut c = Compare::default();
        let three = Probe { more: vec![OutRef::new(BoxId(3), "result")], ..at(P.0, P.1) };
        c.set_probe(Some(three.clone()));
        assert!(!c.settled());
        c.take_with(three.clone(), compared(), vec![side(4)], true, &raw, 0, 1 << 63);
        // Everything waits for the last one to be on the GPU.
        let sent = c.land_ready(&|_| false);
        assert_eq!(sent.len(), 4);
        assert!(c.side(Which::Third).unwrap().full.is_none());
        assert!(c.land_ready(&|_| true).is_empty());
        assert_eq!(c.shown_frame(), Some(0));
        assert_eq!(c.side(Which::Third).unwrap().full.as_ref().unwrap().key, 4 | 1 << 63);
        assert!(c.side(Which::Fourth).unwrap().full.is_none());
        assert!(c.settled(), "no fourth was asked for");
        assert!(c.pixels_of(Which::Third, &raw, 0, None).is_some() && c.pixels_of(Which::Fourth, &raw, 0, None).is_none());
        assert_eq!(c.gpu_ids().len(), 4);
        // Back to two: the third's picture is let go.
        c.set_probe(Some(at(P.0, P.1)));
        assert!(c.side(Which::Third).unwrap().full.is_none());
        assert_eq!(c.gpu_ids().len(), 3);
    }

    #[test]
    fn blink_steps_through_every_output_side_by_side() {
        let mut c = Compare::default();
        c.set_probe(Some(at(P.0, P.1)));
        c.step_blink();
        assert!(c.blink_after());
        c.step_blink();
        assert!(!c.blink_after() && c.blink_which() == 0);
        let four = Probe { more: vec![OutRef::new(BoxId(3), "result"), OutRef::new(BoxId(4), "result")], ..at(P.0, P.1) };
        c.set_probe(Some(four));
        let seen: Vec<usize> = (0..5).map(|_| { c.step_blink(); c.blink_which() }).collect();
        assert_eq!(seen, vec![1, 2, 3, 0, 1]);
    }

    #[test]
    fn the_original_never_stands_in_for_a_result() {
        let raw = loaded(5, 0);
        let mut c = Compare::default();
        c.set_probe(Some(at(P.0, P.1)));
        for w in [Which::Before, Which::After, Which::Residual] {
            assert!(c.pixels_of(w, &raw, 0, None).is_none(), "{w:?}");
            assert_eq!(c.state_of(w, HERE), SideState::Nothing);
        }
        // The lowest layer's input is the file's own image, on any frame, straight away.
        c.set_probe(Some(Probe { from_file: true, ..at(0, 1) }));
        assert_eq!(c.pixels_of(Which::Before, &raw, 1, None).unwrap().0, raw_id(&raw, 1));
        assert_eq!(c.state_of(Which::Before, HERE), SideState::Finished);
        assert!(c.pixels_of(Which::After, &raw, 1, None).is_none());
    }

    #[test]
    fn a_preview_stays_until_the_full_result_is_on_the_gpu() {
        let raw = loaded(5, 0);
        let mut c = Compare::default();
        c.set_probe(Some(at(P.0, P.1)));
        c.take(at(P.0, P.1), compared(), false, &raw, 0, 1 << 63);
        assert_eq!(c.state_of(Which::After, HERE), SideState::Preview);
        c.take(at(P.0, P.1), compared(), true, &raw, 0, 1 << 63);
        let s = &mut c.sides[1];
        assert!(s.preview.is_some(), "dropped before the result reached the GPU");
        assert!(s.full.is_none());
        let l = s.pending.clone().unwrap();
        s.land(l);
        assert!(s.preview.is_none() && s.full.is_some() && s.stats.is_some());
        assert_eq!(c.state_of(Which::After, HERE), SideState::Finished);
        assert_eq!(c.state_of(Which::Residual, HERE), SideState::Preview, "its own result is still on its way");
    }

    #[test]
    fn a_newer_preview_survives_an_older_full_result_landing() {
        let raw = loaded(5, 0);
        let mut c = Compare::default();
        c.set_probe(Some(at(P.0, P.1)));
        c.take(at(P.0, P.1), compared(), true, &raw, 0, 1 << 63);
        c.take(at(P.0, P.1), compared(), false, &raw, 0, 1 << 63);
        let s = &mut c.sides[1];
        let l = s.pending.clone().unwrap();
        s.land(l);
        assert!(s.preview.is_some());
    }

    #[test]
    fn every_version_moves_to_a_new_frame_together() {
        let raw = loaded(5, 0);
        let mut c = Compare::default();
        c.set_probe(Some(at(P.0, P.1)));
        c.take(at(P.0, P.1), compared(), true, &raw, 0, 1 << 63);
        assert_eq!(c.land_ready(&|_| true).len(), 0);
        assert_eq!(c.shown_frame(), Some(0));
        // Frame 1's results: none shown until all of them are on the GPU.
        let next = [side(11), side(12), side(13)];
        c.take(at(P.0, P.1), next, true, &raw, 1, 1 << 63);
        let before = c.sides[0].pending.as_ref().unwrap().key;
        assert_eq!(c.land_ready(&|id| id.0 == before).len(), 2, "the two still to go are sent");
        assert!(c.sides[0].pending.is_some(), "Before waits for After");
        assert_eq!(c.sides[0].full.as_ref().unwrap().key, 1 | 1 << 63);
        assert_eq!(c.shown_frame(), Some(0));
        assert!(c.land_ready(&|id| id.0 == before).is_empty(), "each is sent once");
        c.land_ready(&|_| true);
        assert_eq!((c.sides[0].full.as_ref().unwrap().key, c.sides[1].full.as_ref().unwrap().key), (11 | 1 << 63, 12 | 1 << 63));
        assert_eq!(c.shown_frame(), Some(1));
        // The file's own image as Before is shown on the frame of the results on screen.
        let mut c = Compare::default();
        let own = Probe { from_file: true, ..at(0, 1) };
        c.set_probe(Some(own.clone()));
        c.take(own.clone(), compared(), true, &raw, 0, 1 << 63);
        c.land_ready(&|_| true);
        c.take(own.clone(), [side(11), side(12), side(13)], true, &raw, 1, 1 << 63);
        assert_eq!(c.pixels_of(Which::Before, &raw, 1, None).unwrap().0, raw_id(&raw, 0), "not before After's result for frame 1 is shown");
        c.land_ready(&|_| true);
        assert_eq!(c.pixels_of(Which::Before, &raw, 1, None).unwrap().0, raw_id(&raw, 1));
        // A quick result is on screen at once, and moves it at once.
        c.take(own, compared(), false, &raw, 0, 1 << 63);
        assert_eq!(c.shown_frame(), Some(0));
    }

    #[test]
    fn a_picture_from_another_frame_or_selection_counts_as_previous() {
        let raw = loaded(5, 0);
        let mut c = Compare::default();
        c.set_probe(Some(at(P.0, P.1)));
        c.take(at(P.0, P.1), compared(), false, &raw, 0, 1 << 63);
        assert_eq!(c.state_of(Which::After, (5, 0, 1)), SideState::Previous);
        c.set_probe(Some(at(2, 3)));
        assert_eq!(c.state_of(Which::After, HERE), SideState::Previous);
    }

    #[test]
    fn the_label_says_what_a_comparison_is_waiting_for() {
        assert_eq!(side_note(SideState::Finished, false, None), None);
        assert!(side_note(SideState::Nothing, true, None).unwrap().contains("working"));
        assert!(side_note(SideState::Nothing, false, None).unwrap().contains("stopped"));
        assert!(side_note(SideState::Previous, true, None).unwrap().contains("previous"));
        assert!(side_note(SideState::Preview, false, None).unwrap().contains("preview only"));
        // A slow layer's own message is the more exact one.
        let slow = || Some("PCA: not run".to_string());
        assert_eq!(side_note(SideState::Finished, false, slow()), slow());
        assert_eq!(side_note(SideState::Preview, true, slow()), slow());
    }

    #[test]
    fn each_view_puts_the_right_things_on_screen() {
        use Part::{Fft, Image};
        assert_eq!(layout(false, ViewMode::After, false), (vec![Image(Which::Final)], Fft(Which::Final)));
        assert_eq!(layout(false, ViewMode::After, true), (vec![Fft(Which::Final)], Image(Which::Final)));
        assert_eq!(layout(true, ViewMode::Before, false), (vec![Image(Which::Before)], Fft(Which::Before)));
        assert_eq!(layout(true, ViewMode::Residual, false), (vec![Image(Which::Residual)], Fft(Which::Residual)));
        assert_eq!(layout(true, ViewMode::SplitImage, false), (vec![Image(Which::Before), Image(Which::After)], Fft(Which::After)));
        assert_eq!(layout(true, ViewMode::SplitFft, false), (vec![Fft(Which::Before), Fft(Which::After)], Image(Which::After)));
    }

    #[test]
    fn the_divider_has_both_pictures_and_blink_has_one_at_a_time() {
        use Part::{Fft, Image};
        // The divider draws both, as a split does; the line is the window's.
        assert_eq!(layout(true, ViewMode::Divider, false), layout(true, ViewMode::SplitImage, false));
        // Blink: the first, or the second, in the main area, and the small pane follows it.
        assert_eq!(layout_beside(true, ViewMode::Blink, false, false, false), (vec![Image(Which::Before)], Fft(Which::Before)));
        assert_eq!(layout_beside(true, ViewMode::Blink, false, false, true), (vec![Image(Which::After)], Fft(Which::After)));
        assert_eq!(layout_beside(true, ViewMode::Blink, true, false, true), (vec![Fft(Which::After)], Image(Which::After)));
        // Not comparing, both are the picture itself.
        assert_eq!(layout(false, ViewMode::Blink, false), (vec![Image(Which::Final)], Fft(Which::Final)));
        assert_eq!(layout(false, ViewMode::Divider, false), (vec![Image(Which::Final)], Fft(Which::Final)));
        // They are on the bar after the splits, in order, and have names.
        let all = ViewMode::ALL;
        assert_eq!((all[5], all[6]), (ViewMode::Divider, ViewMode::Blink));
        assert_eq!((ViewMode::Divider.name(), ViewMode::Blink.name()), ("Divider", "Blink"));
    }

    #[test]
    fn one_layer_compares_its_input_and_output() {
        let on = [true, true, true];
        assert_eq!(probe_for(&on, &[false, true, false], ViewMode::Before), Some((1, 2)));
        // On After, the top layer is simply the final image.
        assert_eq!(probe_for(&on, &[false, false, true], ViewMode::After), None);
        assert_eq!(probe_for(&on, &[false, true, false], ViewMode::After), Some((1, 2)));
        assert_eq!(probe_for(&on, &[false, false, false], ViewMode::Before), None);
    }

    #[test]
    fn several_layers_compare_below_the_lowest_with_above_the_highest() {
        let on = [true, true, true, true];
        assert_eq!(probe_for(&on, &[false, true, false, true], ViewMode::Residual), Some((1, 4)));
        assert_eq!(probe_for(&on, &[true, false, true, false], ViewMode::After), Some((0, 3)));
    }

    #[test]
    fn layers_switched_off_do_not_count() {
        let on = [true, false, true];
        assert_eq!(probe_for(&on, &[false, false, true], ViewMode::Before), Some((1, 2)));
        // A selected layer that is off: its input and output are the same point.
        assert_eq!(probe_for(&on, &[false, true, false], ViewMode::Before), Some((1, 1)));
        assert_eq!(probe_for(&[false, false], &[true, false], ViewMode::Before), None);
    }

    #[test]
    fn a_layer_can_show_a_lower_level_as_before() {
        // Blur, then Patch-PCA cutting its patches from the original (level 0).
        let on = [true, true];
        let sel = [false, true];
        assert_eq!(probe_for_level(&on, &sel, ViewMode::Before, Some(0)), Some((0, 2)));
        assert_eq!(probe_for_level(&on, &sel, ViewMode::Residual, Some(0)), Some((0, 2)));
        // The peaks are on its input, after the blur.
        assert_eq!(probe_for_level(&on, &sel, ViewMode::Layer(ViewKind::Marks), Some(0)), Some((1, 2)));
        assert_eq!(probe_for_level(&on, &sel, ViewMode::Layer(ViewKind::Maps), Some(0)), Some((0, 2)));
        // Peaks and maps go on the image in the main area even with the FFT swapped in.
        assert_eq!(layout(true, ViewMode::Layer(ViewKind::Marks), true).0, vec![Part::Image(Which::Before)]);
        // Bragg: the FFT of its input on the left, swapped or not, beside Split image too.
        for swapped in [false, true] {
            assert_eq!(layout_beside(true, ViewMode::After, swapped, true, false).0, vec![Part::Fft(Which::Before), Part::Image(Which::After)]);
            assert_eq!(layout_beside(true, ViewMode::Residual, swapped, true, false).0, vec![Part::Fft(Which::Before), Part::Image(Which::Residual)]);
        }
        assert_eq!(layout_beside(true, ViewMode::SplitImage, false, true, false).0, vec![Part::Fft(Which::Before), Part::Image(Which::Before), Part::Image(Which::After)]);
        assert_eq!(layout_beside(true, ViewMode::SplitFft, false, true, false), layout(true, ViewMode::SplitFft, false));
        // A level at or above the layer means its input.
        assert_eq!(probe_for_level(&on, &sel, ViewMode::Before, Some(5)), Some((1, 2)));
        // Its own views step after the usual ones.
        let modes = ViewMode::with_layer_views(&[ViewKind::Marks, ViewKind::Tiles]);
        assert_eq!(ViewMode::Blink.step_among(true, &modes), ViewMode::Layer(ViewKind::Marks));
        assert_eq!(ViewMode::Layer(ViewKind::Tiles).step_among(true, &modes), ViewMode::Layer(ViewKind::Tiles));
    }

    #[test]
    fn the_residual_limit_is_symmetric_and_ignores_a_few_extremes() {
        let mut v: Vec<f32> = (-1000..=1000).map(|i| i as f32 / 100.0).collect();
        v[0] = -500.0;
        v.sort_by(f32::total_cmp);
        let l = residual_limit(&v);
        assert!(l > 9.9 && l < 10.0, "{l}");
        // One-sided data still gives a limit, used either side of zero.
        let w: Vec<f32> = (1..=1000).map(|i| i as f32).collect();
        assert!(residual_limit(&w) > 990.0);
        assert_eq!(residual_limit(&[0.0, 0.0]), 1.0);
    }
}
