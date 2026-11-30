//! Non-destructive filter layers on an image.
//!
//! A stack is an ordered list of layers. Each layer works on the result of the layer below it;
//! the original data is never changed. To add a filter, implement [`Filter`] and add one line
//! to [`Registry::builtin`].

pub mod bragg;
pub mod dsp;
pub mod engine;

/// A filter's result, if it is one value per pixel of a `w` x `h` image. Otherwise its own
/// error: taken as it is, it would fail the whole stack and be blamed on the first layer.
pub(crate) fn whole(d: Vec<f32>, w: usize, h: usize) -> Result<Vec<f32>, FilterError> {
    if d.len() == w * h {
        Ok(d)
    } else {
        Err(FilterError::Msg(format!("it gave {} values for a {w} x {h} image", d.len())))
    }
}

/// The image each switched-on layer works on, as at full size, then the image after the last:
/// one more than the layers switched on. Crop, bin and rotate change the size and pixel size for
/// every layer after them ([`Filter::output_info`]).
pub fn infos(layers: &[Layer], src: &ImageInfo) -> Vec<ImageInfo> {
    let mut out = vec![src.clone()];
    for l in layers.iter().filter(|l| l.on) {
        let cur = out.last().unwrap();
        let next = l.filter.output_info(&l.params, cur).unwrap_or_else(|| cur.clone());
        out.push(next);
    }
    out
}

/// A size-changing layer's result, if it is the size it said. `check` only for those layers, and
/// at full size: a reduced preview's size depends on rounding.
pub(crate) fn sized(p: Plane, want: &ImageInfo, check: bool) -> Result<Plane, FilterError> {
    if check && (p.w, p.h) != (want.w, want.h) {
        return Err(FilterError::Msg(format!("it gave a {} x {} image, not {} x {}", p.w, p.h, want.w, want.h)));
    }
    Ok(p)
}
pub mod fft_view;
pub mod filters;
pub mod geometry;
pub mod gpa;
pub mod mains;
pub mod pca_layer;
pub mod restore;
pub mod scanline;
pub mod spectral;
pub mod tool_data;
pub mod video;

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub use tool_data::ToolData;

/// How a filter's result is best coloured (`Filter::shading`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shading {
    /// With the image's own colour map and contrast.
    Image,
    /// Centred on zero, the same distance either side, in this diverging map.
    Signed(fsb_colormaps::Colormap),
}

/// A single-channel float image, shared without copying.
#[derive(Clone)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub data: Arc<Vec<f32>>,
}

impl Plane {
    pub fn new(w: usize, h: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), w * h);
        Plane { w, h, data: Arc::new(data) }
    }
    pub fn bytes(&self) -> usize {
        self.data.len() * 4
    }
}

/// What a filter may need to know about the image.
#[derive(Clone, Debug, Default)]
pub struct ImageInfo {
    pub w: usize,
    pub h: usize,
    /// Length of one pixel in `unit`.
    pub scale: Option<f64>,
    pub unit: String,
    pub channels: Vec<String>,
    pub channel: usize,
    /// Scan timing recorded in the file.
    pub timing: crate::reader::ScanTiming,
}

impl ImageInfo {
    /// Length of one pixel, or 1 when the image has no calibration (lengths are then pixels).
    pub fn px_len(&self) -> f64 {
        self.scale.filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(1.0)
    }
    pub fn calibrated(&self) -> bool {
        self.scale.is_some_and(|s| s > 0.0 && s.is_finite())
    }
    /// Nanometres per pixel, if the image is calibrated in a length unit.
    pub fn nm_per_px(&self) -> Option<f64> {
        let f = crate::nm_per_unit(&self.unit)?;
        self.scale.filter(|s| *s > 0.0 && s.is_finite()).map(|s| s * f)
    }
}

/// The work was overtaken by a newer request, or stopped by the user.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cancelled;

#[derive(Debug, Clone, PartialEq)]
pub enum FilterError {
    Cancelled,
    Msg(String),
}

/// Run a layer's work so that a crash in it becomes that layer's error. Without this the crash
/// would end the background thread, and its view would stay on "working" until a restart.
pub(crate) fn guarded<T>(work: impl FnOnce() -> Result<T, FilterError>) -> Result<T, FilterError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| Err(FilterError::Msg("Filter crashed".into())))
}

impl From<Cancelled> for FilterError {
    fn from(_: Cancelled) -> Self {
        FilterError::Cancelled
    }
}

/// Checked by filters between rows: true once their result is no longer wanted.
#[derive(Clone)]
pub struct Stop {
    gen_now: Option<Arc<AtomicU64>>,
    mine: u64,
    flag: Option<Arc<AtomicBool>>,
}

impl Stop {
    pub fn never() -> Self {
        Stop { gen_now: None, mine: 0, flag: None }
    }
    pub(crate) fn generation(g: Arc<AtomicU64>, mine: u64) -> Self {
        Stop { gen_now: Some(g), mine, flag: None }
    }
    pub fn flag(f: Arc<AtomicBool>) -> Self {
        Stop { gen_now: None, mine: 0, flag: Some(f) }
    }
    #[inline]
    pub fn stale(&self) -> bool {
        self.gen_now.as_ref().is_some_and(|g| g.load(Ordering::Relaxed) != self.mine) || self.flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
    }
    #[inline]
    pub fn check(&self) -> Result<(), Cancelled> {
        if self.stale() { Err(Cancelled) } else { Ok(()) }
    }
}

/// A setting's value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Num(f64),
    Choice(usize),
    /// One weight per channel of the file.
    Weights(Vec<f64>),
}

impl Value {
    pub fn num(&self) -> f64 {
        if let Value::Num(v) = self { *v } else { 0.0 }
    }
    pub fn choice(&self) -> usize {
        if let Value::Choice(v) = self { *v } else { 0 }
    }
    fn hash_into<H: Hasher>(&self, s: &mut H) {
        match self {
            Value::Num(v) => (0u8, v.to_bits()).hash(s),
            Value::Choice(v) => (1u8, *v).hash(s),
            Value::Weights(w) => {
                2u8.hash(s);
                for v in w {
                    v.to_bits().hash(s);
                }
            }
        }
    }
}

pub type Params = Vec<Value>;

/// How a number is shown and what it means.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unit {
    None,
    Px,
    /// A length in the image's calibrated unit (in pixels if it has none).
    Length,
    /// A length shown as a period and a spatial frequency.
    Period,
}

#[derive(Clone, Debug)]
pub enum Kind {
    Num { min: f64, max: f64, log: bool, int: bool, unit: Unit },
    Choice(&'static [&'static str]),
    /// A number or Auto, stored as NaN. The value Auto chose comes back in the slow report.
    Auto { min: f64, max: f64, log: bool, int: bool, unit: Unit },
    /// Options that can be on together, stored as bits in a `Value::Choice`.
    Flags(&'static [&'static str]),
    /// A number to type, such as a time missing from the file.
    Typed { min: f64, max: f64, suffix: &'static str },
    Weights,
    /// Picked on the image or a view instead of with a control: points on the FFT, stored as
    /// `[x, y, x, y, ...]`, or the components Patch-PCA leaves out. Stored in a `Value::Weights`.
    /// They have no control in the side panel, and stay with the image they were picked on.
    Points,
    /// A level of the stack below this layer, in a `Value::Choice`: 0 is the image before any
    /// layer, k the result after the k-th layer that is switched on, counting from the bottom.
    /// A level at or above this layer means its own input.
    Level,
}

/// One setting of a filter; the inspector builds its controls from these.
#[derive(Clone, Debug)]
pub struct ParamDef {
    pub label: &'static str,
    pub kind: Kind,
    pub default: Value,
    /// Show this setting only while setting `.0` (a choice) is one of `.1`.
    pub show_if: Option<(usize, &'static [usize])>,
}

impl ParamDef {
    /// The name this setting is stored under in saved files: its label in lower case, with
    /// anything but letters and digits as single underscores. Moving a setting doesn't change
    /// it. Renaming one does, and old files then report the setting as unknown.
    pub fn key(&self) -> String {
        let mut k = String::new();
        for c in self.label.chars() {
            if c.is_alphanumeric() {
                k.extend(c.to_lowercase());
            } else if !k.is_empty() && !k.ends_with('_') {
                k.push('_');
            }
        }
        k.trim_end_matches('_').to_string()
    }
}

/// Other channels of the same file, at the same resolution and region as the layer's input.
pub trait Channels: Sync {
    fn get(&self, channel: usize) -> Result<Plane, String>;
}

/// No other channels available.
pub struct NoChannels;
impl Channels for NoChannels {
    fn get(&self, _: usize) -> Result<Plane, String> {
        Err("no other channels".into())
    }
}

/// What a filter is given besides its input.
pub struct Cx<'a> {
    pub info: &'a ImageInfo,
    /// Original pixels per pixel of the input: 1 at full resolution, 4 for a quarter-size preview.
    pub step: f64,
    pub stop: &'a Stop,
    pub channels: &'a dyn Channels,
    /// Progress of this filter, 0 to 1000.
    pub progress: &'a AtomicU32,
    /// A message for the user about this result.
    pub note: &'a Mutex<Option<String>>,
    /// Where a slow layer reports what it found.
    pub slow: Option<&'a Mutex<SlowReport>>,
    /// The image at the level of the stack named by [`Filter::second_input`], when that is
    /// below this layer's input.
    pub second: Option<&'a Plane>,
}

/// What a slow layer found: the values Auto chose, and what its plots need.
#[derive(Clone, Default)]
pub struct SlowReport {
    /// (setting index, value used).
    pub values: Vec<(usize, f64)>,
    /// Share of the variance in each component.
    pub scree: Vec<f64>,
    /// Components used, and the automatic suggestion.
    pub used: usize,
    pub suggested: usize,
    /// Peaks used, as (row, column).
    pub peaks: Arc<Vec<[u32; 2]>>,
    pub text: String,
    /// After a new fit, the components left out, numbered in it (Patch-PCA): those of the settings'
    /// list a new component matched, under its number. The window puts it in the settings.
    pub left_out: Option<Vec<usize>>,
}

impl Cx<'_> {
    pub fn report(&self, fraction: f64) {
        self.progress.store((fraction.clamp(0.0, 1.0) * 1000.0) as u32, Ordering::Relaxed);
    }
    /// Report what a slow layer found.
    pub fn set_slow_report(&self, r: SlowReport) {
        if let Some(m) = self.slow {
            *m.lock().unwrap() = r;
        }
    }
    /// Show a message under the layer's settings.
    pub fn say(&self, text: String) {
        *self.note.lock().unwrap() = Some(text);
    }
}

/// What a result from a slow layer is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    /// A quick or partial result, to show while the work goes on. Never saved or kept as final.
    Interim,
    /// The layer's result for these settings.
    Complete,
}

/// What a view of a layer's own shows. Each is drawn by the window code made for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewKind {
    /// The layer's input, with the points of [`ToolData::marks`] on it.
    Marks,
    /// The small images of [`ToolData::tiles`], large.
    Tiles,
    /// The image the patches are cut from, with each patch coloured by one component's weight
    /// ([`ToolData::maps`]).
    Maps,
}

/// A view of a layer's own, on the view bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerView {
    pub name: &'static str,
    pub kind: ViewKind,
    /// Settings that put this view on screen when their slider is dragged, so the change is
    /// seen as it is made (Patch-PCA's peak settings open Peaks).
    pub follows: &'static [usize],
}

/// A plot of what a filter does at each spatial frequency.
#[derive(Clone)]
pub struct Plot {
    /// Settings that are cut-off periods, drawn as draggable lines.
    pub cutoffs: Vec<usize>,
    /// Gain at a spatial frequency in cycles per pixel.
    pub response: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
}

/// A filter. Everything else (caching, previews, stale work, the inspector's controls) is
/// handled by the engine and the UI.
pub trait Filter: Send + Sync {
    /// Stable identifier.
    fn id(&self) -> &'static str;
    /// How its result is best coloured: as an image, or as a signed quantity around zero in a
    /// diverging map of its own (strain, rotation), which leaves the image's own map alone.
    fn shading(&self, _v: &Params) -> Shading {
        Shading::Image
    }
    /// Name in the Add menu.
    fn name(&self) -> &'static str;
    /// The settings, with defaults suited to this image.
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef>;
    /// Short description of the current settings, shown in the layer list.
    fn summary(&self, v: &Params, info: &ImageInfo) -> String;
    /// How many pixels around a pixel affect its result, or `None` if the whole image does.
    fn reach(&self, v: &Params, info: &ImageInfo) -> Option<usize>;
    /// Compute the output. Check `cx.stop` regularly.
    fn apply(&self, input: &Plane, v: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError>;
    /// The image after it, at full size, when it isn't the same size and pixel size as `input`
    /// (crop, bin, rotate). Every layer after it gets this as its `Cx::info`.
    fn output_info(&self, _v: &Params, _input: &ImageInfo) -> Option<ImageInfo> {
        None
    }
    /// Its result with its size. A filter that changes the size implements this, and works on a
    /// reduced preview by `Cx::step` as on the full image; the others only `apply`, and their
    /// result is the input's size.
    fn apply_plane(&self, input: &Plane, v: &Params, cx: &Cx) -> Result<Plane, FilterError> {
        let d = whole(self.apply(input, v, cx)?, input.w, input.h)?;
        Ok(Plane::new(input.w, input.h, d))
    }
    /// Heading it is listed under in the menus.
    /// How many pixels setting `i` at `value` comes to, shown under its slider, where that isn't
    /// plain from the value (a length the filter rounds to whole pixels).
    fn in_pixels(&self, _i: usize, _value: f64, _info: &ImageInfo) -> Option<usize> {
        None
    }
    fn group(&self) -> &'static str {
        "Other"
    }
    /// With these settings it can't work from a reduced image: its first result is always at
    /// full resolution.
    fn full_only(&self, _v: &Params) -> bool {
        false
    }
    /// Which settings (by index in [`Filter::params`]) are its main ones, shown as soon as its row
    /// is opened. The rest are under More.
    fn main_settings(&self) -> &'static [usize] {
        &[]
    }
    /// With these settings its output is a different quantity from its input (edges, entropy, or
    /// what was removed), so a comparison gives before and after their own contrast.
    fn output_is_other_quantity(&self, _v: &Params) -> bool {
        false
    }
    /// A plot of the filter's response, if it has one.
    fn plot(&self, _v: &Params, _info: &ImageInfo) -> Option<Plot> {
        None
    }
    /// A level of the stack it also reads, besides its input (see [`Kind::Level`]). It arrives
    /// as [`Cx::second`].
    fn second_input(&self, _v: &Params) -> Option<usize> {
        None
    }
    /// The level of the stack its Before shows, when that isn't its input (in the units of
    /// [`Kind::Level`]): Patch-PCA's is the level its patches are cut from.
    fn before_level(&self, _v: &Params) -> Option<usize> {
        None
    }
    /// A button in its settings bar that adds another layer of the same filter just above it, by
    /// its label: Patch-PCA's second pass, which finds its peaks on this one's result.
    fn repeat(&self) -> Option<&'static str> {
        None
    }
    /// Views of its own, offered beside Before and After while it is selected.
    fn views(&self) -> &'static [LayerView] {
        &[]
    }
    /// Its [`Filter::tool_data`] is asked for as soon as its settings or input change, without
    /// waiting for its result, because it guides the settings (Patch-PCA's peaks). It must then
    /// be quick, or cached.
    fn live_tool_data(&self) -> bool {
        false
    }
    /// Pairs of settings, (smaller, larger), shown as one slider with two handles while both are
    /// shown: the FFT filter's band.
    fn range_pairs(&self) -> &'static [(usize, usize)] {
        &[]
    }
    /// Its plot sits in its row with all its settings, so it needs no settings bar.
    fn plot_in_row(&self) -> bool {
        false
    }
    /// It is worked on the FFT of its input: while it is selected, that FFT sits in the main area
    /// beside the image.
    fn fft_beside(&self) -> bool {
        false
    }
    /// The heading over [`Filter::tool_data`] in the settings bar, if it has any.
    fn details_tab(&self) -> Option<&'static str> {
        None
    }
    /// Its [`Filter::tool_data`] is a mask drawn over the FFT, which takes no measuring, so it is
    /// asked for without waiting for the layer's result.
    fn fft_overlay(&self) -> bool {
        false
    }
    /// What it measured, for the settings bar. Called on a plain thread of its own once the
    /// layer's result exists, so a filter should hand over what it has already measured.
    /// Never call this from a thread of the pool the filter's own work runs on.
    fn tool_data(&self, _input: &Plane, _v: &Params, _info: &ImageInfo, _stop: &Stop) -> Result<ToolData, FilterError> {
        Ok(ToolData::default())
    }
    /// Whether the Add menu offers it for this image.
    fn available(&self, _info: &ImageInfo) -> bool {
        true
    }
    /// A slow layer: it runs in the background only when asked to, through [`Filter::iterate`].
    fn slow(&self) -> bool {
        false
    }
    /// What the layer works with that isn't one of its settings, for a saved file's record of the
    /// filters: Noise2Void's model.
    fn about(&self) -> Option<String> {
        None
    }
    /// Noise2Void's model, to keep with the settings remembered between sessions.
    fn model(&self) -> Option<Arc<crate::n2v::filter::Model>> {
        None
    }
    /// Slow layers: call `emit` with the current result after each iteration and return when
    /// done or when `cx.stop` is set. The latest emitted result is kept.
    fn iterate(&self, _input: &Plane, _v: &Params, _cx: &Cx, _emit: &mut dyn FnMut(Vec<f32>)) -> Result<(), FilterError> {
        Err(FilterError::Msg("not a slow filter".into()))
    }
    /// As [`Filter::iterate`], saying of each result whether it is only a quick one. The engine
    /// and saving call this. Without an override, every result counts as complete.
    fn iterate_marked(&self, input: &Plane, v: &Params, cx: &Cx, emit: &mut dyn FnMut(Vec<f32>, Quality)) -> Result<(), FilterError> {
        self.iterate(input, v, cx, &mut |d| emit(d, Quality::Complete))
    }
}

/// The filters on offer.
#[derive(Clone, Default)]
pub struct Registry {
    pub filters: Vec<Arc<dyn Filter>>,
}

/// Filters that had another name: the old name, the filter now, and its Method then.
const OLD_NAMES: &[(&str, &str, usize)] = &[("wiener", "fourier_noise", 0), ("absf", "fourier_noise", 1)];

impl Registry {
    /// Every built-in filter, in Add-menu order. A new filter is one more line here.
    pub fn builtin() -> Self {
        let mut r = Registry::default();
        r.add(filters::Gaussian);
        r.add(filters::Median);
        r.add(filters::LocalWiener::default());
        r.add(filters::NonLocalMeans);
        r.add(pca_layer::PatchPca::default());
        r.add(crate::n2v::filter::Noise2Void::default());
        r.add(filters::FftFilter::default());
        r.add(filters::FourierNoise::default());
        r.add(bragg::Bragg::default());
        r.add(gpa::Gpa::default());
        r.add(filters::Flatten);
        r.add(filters::ScanLines::default());
        r.add(filters::Mains::default());
        r.add(filters::Despike::default());
        r.add(filters::Clahe);
        r.add(filters::Sobel);
        r.add(filters::Entropy);
        r.add(filters::ChannelMix);
        r.add(filters::Mask);
        r.add(filters::Blend);
        r
    }
    pub fn add(&mut self, f: impl Filter + 'static) {
        self.filters.push(Arc::new(f));
    }
    pub fn get(&self, id: &str) -> Option<Arc<dyn Filter>> {
        self.filters.iter().find(|f| f.id() == id).cloned()
    }
    /// A filter by its id or an older name (`--layers wiener`), with the settings the old name
    /// stood for.
    pub fn by_name(&self, name: &str) -> Option<(Arc<dyn Filter>, Vec<(usize, Value)>)> {
        if let Some(f) = self.get(name) {
            return Some((f, Vec::new()));
        }
        let &(_, id, choice) = OLD_NAMES.iter().find(|o| o.0 == name)?;
        Some((self.get(id)?, vec![(filters::FOURIER_METHOD, Value::Choice(choice))]))
    }
    /// The id a filter has now, for an id or an older name.
    pub fn id_now(name: &str) -> &str {
        OLD_NAMES.iter().find(|o| o.0 == name).map_or(name, |o| o.1)
    }
    /// The filters under their menu headings, in the order the headings first appear.
    pub fn grouped(&self) -> Vec<(&'static str, Vec<Arc<dyn Filter>>)> {
        let mut out: Vec<(&'static str, Vec<Arc<dyn Filter>>)> = Vec::new();
        for f in &self.filters {
            match out.iter_mut().find(|g| g.0 == f.group()) {
                Some(g) => g.1.push(f.clone()),
                None => out.push((f.group(), vec![f.clone()])),
            }
        }
        out
    }
}

static NEXT_LAYER: AtomicU64 = AtomicU64::new(1);

/// One filter in a stack, with its settings.
#[derive(Clone)]
pub struct Layer {
    pub id: u64,
    pub filter: Arc<dyn Filter>,
    pub params: Params,
    pub on: bool,
}

impl Layer {
    pub fn new(filter: Arc<dyn Filter>, info: &ImageInfo) -> Self {
        let params = filter.params(info).into_iter().map(|d| d.default).collect();
        Layer { id: NEXT_LAYER.fetch_add(1, Ordering::Relaxed), filter, params, on: true }
    }
    pub(crate) fn hash_settings<H: Hasher>(&self, s: &mut H) {
        self.filter.id().hash(s);
        for v in &self.params {
            v.hash_into(s);
        }
    }
}

/// An ordered list of layers. Index 0 is applied first.
#[derive(Clone, Default)]
pub struct Stack {
    pub layers: Vec<Layer>,
}

impl Stack {
    pub fn add(&mut self, l: Layer) -> u64 {
        let id = l.id;
        self.layers.push(l);
        id
    }
    pub fn index(&self, id: u64) -> Option<usize> {
        self.layers.iter().position(|l| l.id == id)
    }
    pub fn remove(&mut self, id: u64) {
        self.layers.retain(|l| l.id != id);
    }
    pub fn set_on(&mut self, id: u64, on: bool) {
        if let Some(i) = self.index(id) {
            self.layers[i].on = on;
        }
    }
    /// Move a layer so that it ends up at index `to`.
    pub fn move_to(&mut self, id: u64, to: usize) {
        if let Some(i) = self.index(id) {
            let l = self.layers.remove(i);
            let to = to.min(self.layers.len());
            self.layers.insert(to, l);
        }
    }
    pub fn active(&self) -> usize {
        self.layers.iter().filter(|l| l.on).count()
    }
}
