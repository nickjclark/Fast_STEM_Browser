//! Non-destructive filter layers on an image.
//!
//! A stack is an ordered list of layers. Each layer works on the result of the layer below it;
//! the original data is never changed. To add a filter, implement [`Filter`] and add one line
//! to [`Registry::builtin`].

pub mod bragg;
pub mod dsp;

/// A filter's result, if it is one value per pixel of a `w` x `h` image. Otherwise its own
/// error: taken as it is, it would fail the whole stack and be blamed on the first layer.
pub(crate) fn whole(d: Vec<f32>, w: usize, h: usize) -> Result<Vec<f32>, FilterError> {
    if d.len() == w * h {
        Ok(d)
    } else {
        Err(FilterError::Msg(format!("it gave {} values for a {w} x {h} image", d.len())))
    }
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
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// How work is stopped, kept in `task` with the rest of background work; named here too, as every
/// filter checks it.
pub use crate::task::{Cancelled, Stop};

pub use tool_data::ToolData;

/// How a filter's result is best coloured (`Filter::shading`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shading {
    /// With the image's own colour map and contrast.
    Image,
    /// Centred on zero, the same distance either side, in this diverging map.
    Signed(fsb_colormaps::Colormap),
}

/// The view a filter's layer opens on when it is selected: where its main setting is judged
/// (`Filter::opens_on`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpensOn {
    /// The result alone: a layout of its own, or an output that is another quantity.
    After,
    /// Before and after side by side at full size: smoothing and cleaning.
    Beside,
    /// The FFTs before and after side by side: a change to frequencies.
    BesideFft,
    /// What was taken off: a background.
    Removed,
}

/// What one layer offers the others in its stack, from the lattices in its settings
/// (`Filter::lattices`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Offer {
    /// The first lattice in any layer, switched on or off, as its reciprocal basis
    /// (`[g1x, g1y, g2x, g2y]`, cycles per pixel), or an empty list when there is none. No
    /// filter takes it now: Strain (GPA) did, and a list stored then is read back with it
    /// ([`gpa::spots_from_old_lattice`]).
    Lattice,
    /// The finest spacing, in pixels, of the first lattice in a layer that is switched on, or NaN
    /// when there is none.
    Spacing,
}

/// A setting a filter takes from the other layers in its stack, which the window keeps up to
/// date (`Filter::links`): Patch-PCA takes its peak distance from a Bragg lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    pub setting: usize,
    pub takes: Offer,
}

/// A filter's results saved one file each (`Filter::outputs`).
#[derive(Clone, Debug, PartialEq)]
pub struct Outputs {
    /// The choice setting that picks which output the layer gives.
    pub setting: usize,
    /// Each output: its choice, what is added to the file name for it (nothing for the first,
    /// which keeps the name chosen), its name, and its key on a box (empty: the ending without
    /// its underscore, and `result` for no ending).
    pub each: Vec<(usize, String, String, String)>,
    /// Save's "Each output" saves a file for each of them.
    pub save_each: bool,
}

/// The finest spacing of a lattice given by its reciprocal basis, in pixels, if it has one.
pub fn spacing_of(g: &[[f64; 2]; 2]) -> Option<f64> {
    let g = g.iter().map(|q| q[0].hypot(q[1])).fold(0.0f64, f64::max);
    (g > 0.0 && g.is_finite()).then(|| 1.0 / g)
}

/// How a point moves from one level of a list to another (the image after that many switched-on
/// layers, 0 the list's input), through the layers between: forward or back. The window works
/// it out from the graph the list is a line of.
pub type MapLevels<'a> = &'a dyn Fn(usize, usize, [f64; 2]) -> [f64; 2];

/// The value of `offer` in a stack of layers (see [`Offer`]), for a layer working at stack level
/// `at`: a lattice found below or above a bin or rotate is scaled and turned to that level's
/// pixels.
pub fn offered(layers: &[Layer], offer: Offer, map: MapLevels, at: usize) -> Value {
    // The level a layer works at: the layers switched on below it.
    let level = |i: usize| layers[..i].iter().filter(|l| l.on).count();
    match offer {
        Offer::Lattice => {
            let g = layers.iter().enumerate().find_map(|(i, l)| l.filter.lattices(&l.params).into_iter().next().map(|g| lattice_between(map, level(i), at, g)));
            Value::Weights(g.map_or(vec![], |g| vec![g[0][0], g[0][1], g[1][0], g[1][1]]))
        }
        Offer::Spacing => {
            let d = layers.iter().enumerate().filter(|(_, l)| l.on).find_map(|(i, l)| l.filter.lattices(&l.params).first().and_then(|g| spacing_of(&lattice_between(map, level(i), at, *g))));
            Value::Num(d.unwrap_or(f64::NAN))
        }
    }
}

/// A lattice's reciprocal basis (cycles per pixel) at stack level `from`, in the pixels of level
/// `to`: through the layers between, which a bin scales and a rotate turns. From how a pixel step
/// maps: the basis goes by the inverse transpose of that map.
pub fn lattice_between(map: MapLevels, from: usize, to: usize, g: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    if from == to {
        return g;
    }
    // Crop, bin and rotate are each the same map everywhere, so any point will do.
    let m = |p: [f64; 2]| map(from, to, p);
    let (p0, px, py) = (m([0.0, 0.0]), m([1.0, 0.0]), m([0.0, 1.0]));
    // The map of a pixel step: [[a, b], [c, d]], columns the steps along x and y.
    let (a, b, cc, d) = (px[0] - p0[0], py[0] - p0[0], px[1] - p0[1], py[1] - p0[1]);
    let det = a * d - b * cc;
    if det.abs() < 1e-12 || !det.is_finite() {
        return g;
    }
    g.map(|q| [(d * q[0] - cc * q[1]) / det, (-b * q[0] + a * q[1]) / det])
}

/// The settings the layers of a stack take from each other ([`Filter::links`]) that differ from
/// what they hold now, as (layer's place, setting, value). A NaN counts as the same as a NaN.
pub fn links_due(layers: &[Layer], map: MapLevels) -> Vec<(usize, usize, Value)> {
    let mut out = Vec::new();
    for (i, l) in layers.iter().enumerate() {
        for link in l.filter.links() {
            let Some(now) = l.params.get(link.setting) else { continue };
            let at = layers[..i].iter().filter(|l| l.on).count();
            let want = offered(layers, link.takes, map, at);
            let same = match (now, &want) {
                (Value::Num(a), Value::Num(b)) => a.to_bits() == b.to_bits(),
                (a, b) => a == b,
            };
            if !same {
                out.push((i, link.setting, want));
            }
        }
    }
    out
}

/// The last layer switched on whose results are saved one file each ([`Filter::outputs`] with
/// `save_each`): its place in `layers`, and its outputs.
pub fn outputs_of(layers: &[Layer]) -> Option<(usize, Outputs)> {
    layers.iter().enumerate().rev().filter(|(_, l)| l.on).find_map(|(i, l)| l.filter.outputs(&l.params).filter(|o| o.save_each).map(|o| (i, o)))
}

/// A single-channel float image, shared without copying.
#[derive(Clone)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub data: PlaneData,
}

impl Plane {
    pub fn new(w: usize, h: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), w * h);
        Plane { w, h, data: data.into() }
    }
    /// Frame `frame` of a series of `w` x `h` frames held one after another in `series`, without
    /// copying it.
    pub fn frame_of(series: Arc<Vec<f32>>, w: usize, h: usize, frame: usize) -> Self {
        Plane { w, h, data: PlaneData::frame(series, frame * w * h, w * h) }
    }
    /// The plane with pixels of its own: itself when they are, or its frame copied out of its
    /// series, so that what is kept or handed on doesn't hold the whole series.
    pub fn owned(self) -> Plane {
        if self.data.is_whole() { self } else { Plane::new(self.w, self.h, self.data.to_vec()) }
    }
    pub fn bytes(&self) -> usize {
        self.data.len() * 4
    }
}

/// The pixels of a [`Plane`]: a buffer of their own, or one frame inside a series' buffer
/// ([`Plane::frame_of`]), shared without copying either way. They read as a slice.
#[derive(Clone)]
pub struct PlaneData {
    buf: Arc<Vec<f32>>,
    at: usize,
    len: usize,
}

impl PlaneData {
    /// `len` values from `at` in `buf`.
    pub fn frame(buf: Arc<Vec<f32>>, at: usize, len: usize) -> Self {
        assert!(at.checked_add(len).is_some_and(|end| end <= buf.len()), "a frame past the end of its series");
        PlaneData { buf, at, len }
    }
    /// The buffer they are in, and where in it they start.
    pub fn buffer(&self) -> (&Arc<Vec<f32>>, usize) {
        (&self.buf, self.at)
    }
    /// They are the whole of their buffer, not one frame of a series.
    pub fn is_whole(&self) -> bool {
        self.at == 0 && self.len == self.buf.len()
    }
    /// The same pixels: the same place in the same buffer.
    pub fn same(&self, other: &PlaneData) -> bool {
        Arc::ptr_eq(&self.buf, &other.buf) && self.at == other.at && self.len == other.len
    }
    /// A link to these pixels that doesn't keep them alive, for a cache's key. It keeps their
    /// buffer's address from being reused, so a new image can't be taken for a freed one.
    pub fn downgrade(&self) -> WeakData {
        WeakData { buf: Arc::downgrade(&self.buf), at: self.at, len: self.len }
    }
    /// The pixels as a buffer of their own: shared when they are one, copied out of their series
    /// otherwise.
    pub fn to_arc(&self) -> Arc<Vec<f32>> {
        if self.is_whole() { self.buf.clone() } else { Arc::new(self.to_vec()) }
    }
}

impl std::ops::Deref for PlaneData {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.buf[self.at..self.at + self.len]
    }
}

impl From<Arc<Vec<f32>>> for PlaneData {
    fn from(buf: Arc<Vec<f32>>) -> Self {
        let len = buf.len();
        PlaneData { buf, at: 0, len }
    }
}

impl From<Vec<f32>> for PlaneData {
    fn from(v: Vec<f32>) -> Self {
        Arc::new(v).into()
    }
}

/// A link to a plane's pixels that doesn't keep them alive ([`PlaneData::downgrade`]).
#[derive(Clone, Debug)]
pub struct WeakData {
    buf: std::sync::Weak<Vec<f32>>,
    at: usize,
    len: usize,
}

impl WeakData {
    /// Whether these are the pixels of `d`.
    pub fn is(&self, d: &PlaneData) -> bool {
        std::ptr::eq(self.buf.as_ptr(), Arc::as_ptr(&d.buf)) && self.at == d.at && self.len == d.len
    }
    /// Whether the pixels still exist.
    pub fn alive(&self) -> bool {
        self.buf.strong_count() > 0
    }
}

impl PartialEq for WeakData {
    fn eq(&self, other: &Self) -> bool {
        self.buf.ptr_eq(&other.buf) && self.at == other.at && self.len == other.len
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
    /// What a read image is: its size, calibration, channels and scan timing.
    pub fn of(l: &crate::loader::Loaded) -> ImageInfo {
        let m = &l.meta;
        ImageInfo { w: m.w, h: m.h, scale: m.scale, unit: m.unit.clone(), channels: m.channels.clone(), channel: l.channel, timing: m.timing.clone() }
    }

    /// Length of one pixel, or 1 when the image has no calibration (lengths are then pixels).
    pub fn px_len(&self) -> f64 {
        self.scale.filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(1.0)
    }
    pub fn calibrated(&self) -> bool {
        self.scale.is_some_and(|s| s > 0.0 && s.is_finite())
    }
    /// What a frequency in cycles per pixel of this image is on `to`, for the same physical
    /// frequency: the ratio of the pixel sizes if both are calibrated in a unit of length,
    /// otherwise 1 (the same cycles per pixel).
    pub fn freq_ratio_to(&self, to: &ImageInfo) -> f64 {
        match (self.nm_per_px(), to.nm_per_px()) {
            (Some(a), Some(b)) => b / a,
            _ => 1.0,
        }
    }
    /// Nanometres per pixel, if the image is calibrated in a length unit.
    pub fn nm_per_px(&self) -> Option<f64> {
        let f = crate::nm_per_unit(&self.unit)?;
        self.scale.filter(|s| *s > 0.0 && s.is_finite()).map(|s| s * f)
    }
}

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
    /// A list of whole numbers from 1 kept as weights (Patch-PCA's components left out), rounded;
    /// anything below 1 is dropped.
    pub fn numbers(&self) -> Vec<usize> {
        match self {
            Value::Weights(w) => w.iter().map(|x| x.round() as usize).filter(|x| *x > 0).collect(),
            _ => Vec::new(),
        }
    }
    /// The value into a hash, by its bits: Auto is NaN, which is equal to nothing, itself included.
    pub(crate) fn hash_into<H: Hasher>(&self, s: &mut H) {
        match self {
            Value::Num(v) => (0u8, v.to_bits()).hash(s),
            Value::Choice(v) => (1u8, *v).hash(s),
            Value::Weights(w) => {
                (2u8, w.len()).hash(s);
                for v in w {
                    v.to_bits().hash(s);
                }
            }
        }
    }
}

pub type Params = Vec<Value>;

/// Settings into a hash: the one way a layer's settings, a result's name and a graph's
/// fingerprint take them.
pub(crate) fn hash_params<H: Hasher>(v: &Params, s: &mut H) {
    v.len().hash(s);
    for x in v {
        x.hash_into(s);
    }
}

/// How a number is shown and what it means.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unit {
    None,
    Px,
    /// A length in the image's calibrated unit (in pixels if it has none).
    Length,
    /// A length shown as a period and a spatial frequency.
    Period,
    /// A plain number with this written after it (kV, mrad, nm).
    Text(&'static str),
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

/// The names a setting called `key` may be stored under: its own, then each old name listed for it
/// in `old` (pairs of old name and name now).
pub fn stored_as<'a>(key: &'a str, old: &'a [(&'static str, &'static str)]) -> impl Iterator<Item = &'a str> {
    std::iter::once(key).chain(old.iter().filter(move |o| o.1 == key).map(|o| o.0))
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
    /// The view its layer opens on when selected.
    fn opens_on(&self) -> OpensOn {
        OpensOn::After
    }
    /// The lattices in its settings, each as its reciprocal basis in cycles per pixel, offered to
    /// the other layers of its stack ([`Offer`]) and to measuring.
    fn lattices(&self, _v: &Params) -> Vec<[[f64; 2]; 2]> {
        Vec::new()
    }
    /// Settings it takes from the other layers of its stack, kept up to date by the window
    /// ([`links_due`]).
    fn links(&self) -> &'static [Link] {
        &[]
    }
    /// The setting a new run of this slow layer may renumber, given as [`SlowReport::left_out`]:
    /// the window writes each new report in once, and a change made after that stands
    /// (Patch-PCA's components left out).
    fn renumbers(&self) -> Option<usize> {
        None
    }
    /// Its settings, made for another image when they are in pixel units (frequencies in cycles
    /// per pixel, radii in FFT bins): the same physical spacings and sizes there. Applied to the
    /// settings it had before [`Filter::carry`] and the rest of the carrying.
    fn recalibrated(&self, v: &Params, _from: &ImageInfo, _to: &ImageInfo) -> Params {
        v.clone()
    }
    /// Its settings when its layer is copied to another image (Filters › Keep filters when
    /// changing image): `from` are the settings it had, `to` what was carried over, which this
    /// may change. Returns true when the copy must wait switched off until the user acts.
    fn carry(&self, _from: &Params, _to: &mut Params, _info: &ImageInfo) -> bool {
        false
    }
    /// Settings stored by an earlier version (a saved file's record of its filters, a remembered
    /// list), made into what they mean now.
    fn upgrade(&self, _v: &mut Params) {}
    /// Names its settings were stored under before, as (old name, the name now): a saved file that
    /// holds an old name is read as the setting that has the new one. A setting's name is
    /// permanent; one that is renamed gets its entry here.
    fn old_keys(&self) -> &'static [(&'static str, &'static str)] {
        &[]
    }
    /// With these settings, the outputs it has: a box of the graph has one for each, and with
    /// `save_each` Save's "Each output" saves a file for each.
    fn outputs(&self, _v: &Params) -> Option<Outputs> {
        None
    }
    /// How many settings at the end a list saved by an earlier version may lack: they come back
    /// at their defaults.
    fn added_settings(&self) -> usize {
        0
    }
    /// It is added from a view of its own rather than straight from the Add menu (Noise2Void is
    /// trained there first). Its menu item opens that view.
    fn added_from_view(&self) -> bool {
        false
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
    /// Where a point of its input lands in its output, or with `back` a point of its output in
    /// its input: for a filter that changes the size. Points are in full-size pixels, pixel `i`
    /// spanning `i` to `i + 1`. The window uses it to echo the pointer between Before and After
    /// and to draw on the input what the output keeps.
    fn map_point(&self, _v: &Params, _input: &ImageInfo, p: [f64; 2], _back: bool) -> [f64; 2] {
        p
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
    /// With these settings its output is a colour picture ([`Filter::colour_picture`]), not an image.
    fn colour_output(&self, _v: &Params) -> bool {
        false
    }
    /// Its output as a colour picture, for a filter whose [`Filter::colour_output`] is true.
    fn colour_picture(&self, _p: &Plane, _v: &Params, _cx: &Cx) -> Result<crate::graph::Coloured, FilterError> {
        Err(FilterError::Msg("no colour picture".into()))
    }
    /// What its box calls its Removed output: the engine makes it as its input less its result.
    fn removed_name(&self) -> &'static str {
        "Removed"
    }
    /// With these settings its row in a Filters list shows what was removed: the row then leaves
    /// by the box's Removed, and the box itself always works out the corrected image
    /// ([`Filter::as_box_settings`]).
    fn leaves_by_removed(&self, _v: &Params) -> bool {
        false
    }
    /// The settings its box runs with: a filter whose own choice of what to show is the engine's
    /// Removed sets that choice to its result.
    fn as_box_settings(&self, _v: &mut Params) {}
    /// What its box calls its first input.
    fn input_name(&self) -> &'static str {
        "Image"
    }
    /// Its box has no Removed output (a blend, a mask, local contrast).
    fn no_removed(&self) -> bool {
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
    /// Whether the Filters menu and the Add menu list it. A filter that is not offered still runs
    /// where an older list holds it.
    fn offered(&self) -> bool {
        true
    }
    /// Drops what the filter holds from earlier runs, so that a timed run does all its work again.
    fn forget_kept(&self) {}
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
    /// It names a file that is not there (a Noise2Void model whose file is gone).
    fn file_lost(&self) -> bool {
        false
    }
    /// What it says about a result (`Cx::say`) is a warning, not a plain note.
    fn note_warns(&self) -> bool {
        false
    }
    /// Which model it holds, for a record: its name, number and file (`name`, `id`, `path`).
    fn model_ref(&self) -> Option<serde_json::Value> {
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

/// Filters that had another name: the old name, the filter now, and its Method then, if it had
/// one.
const OLD_NAMES: &[(&str, &str, Option<usize>)] = &[("wiener", "fourier_noise", Some(0)), ("absf", "fourier_noise", Some(1)), ("mix", "channel_mix", None)];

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
        r.add(geometry::Crop);
        r.add(geometry::Bin);
        r.add(geometry::Rotate);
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
        Some((self.get(id)?, choice.map(|c| vec![(filters::FOURIER_METHOD, Value::Choice(c))]).unwrap_or_default()))
    }
    /// The id a filter has now, for an id or an older name.
    pub fn id_now(name: &str) -> &str {
        OLD_NAMES.iter().find(|o| o.0 == name).map_or(name, |o| o.1)
    }
    /// The filters the menus offer ([`Filter::offered`]) under their headings, in the order the headings first appear.
    pub fn grouped(&self) -> Vec<(&'static str, Vec<Arc<dyn Filter>>)> {
        let mut out: Vec<(&'static str, Vec<Arc<dyn Filter>>)> = Vec::new();
        for f in self.filters.iter().filter(|f| f.offered()) {
            match out.iter_mut().find(|g| g.0 == f.group()) {
                Some(g) => g.1.push(f.clone()),
                None => out.push((f.group(), vec![f.clone()])),
            }
        }
        out
    }
}

static NEXT_LAYER: AtomicU64 = AtomicU64::new(1);

/// A number no layer has had: for a box of a graph that was never a layer, as a layer's number
/// is its box's.
pub(crate) fn fresh_id() -> u64 {
    NEXT_LAYER.fetch_add(1, Ordering::Relaxed)
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::LatticeKind;

    fn info() -> ImageInfo {
        ImageInfo { w: 64, h: 64, ..Default::default() }
    }

    fn layer(id: &str) -> Layer {
        Layer::new(Registry::builtin().get(id).unwrap(), &info())
    }

    /// How a point moves between two levels of a list on an image like `info`, as the graph the
    /// list is a line of carries it.
    pub(crate) fn levels_of(layers: &[Layer], info: &ImageInfo) -> impl Fn(usize, usize, [f64; 2]) -> [f64; 2] {
        crate::graph::Graph::levels_of_list(layers, info)
    }

    fn bragg_with(objects: &[bragg::Object]) -> Layer {
        let mut b = layer("bragg");
        b.params[bragg::OBJECTS] = bragg::to_value(objects);
        b
    }

    #[test]
    fn a_frame_of_a_series_is_its_own_image_without_a_copy() {
        let series = Arc::new((0..12).map(|v| v as f32).collect::<Vec<f32>>());
        let (a, b) = (Plane::frame_of(series.clone(), 2, 2, 1), Plane::frame_of(series.clone(), 2, 2, 2));
        assert_eq!((&a.data[..], &b.data[..]), (&[4.0, 5.0, 6.0, 7.0][..], &[8.0, 9.0, 10.0, 11.0][..]));
        assert!(Arc::ptr_eq(a.data.buffer().0, &series) && a.data.buffer().1 == 4 && a.bytes() == 16);
        assert!(!a.data.same(&b.data) && a.data.same(&Plane::frame_of(series.clone(), 2, 2, 1).data));
        let (wa, wb) = (a.data.downgrade(), b.data.downgrade());
        assert!(wa.is(&a.data) && !wa.is(&b.data) && wa != wb && wa == a.data.downgrade());
        // Handed on, a frame gets pixels of its own; a whole image is shared as it is.
        let own = a.clone().owned();
        assert!(own.data.is_whole() && own.data[..] == a.data[..] && !own.data.same(&a.data));
        let whole = Plane::new(2, 1, vec![1.0, 2.0]);
        assert!(whole.clone().owned().data.same(&whole.data) && Arc::ptr_eq(&whole.data.to_arc(), whole.data.buffer().0));
    }

    #[test]
    fn a_lattice_is_offered_to_the_layers_that_take_it() {
        let info = ImageInfo { w: 64, h: 64, ..Default::default() };
        let g = [[0.1, 0.0], [0.0, 0.05]];
        let mut st = vec![bragg_with(&[bragg::Object::spot([0.2, 0.2], true), bragg::Object::lattice(LatticeKind::Rectangular, g, 1, true)]), layer("gpa"), layer("patch_pca")];
        // Switched off, a Bragg layer gives Patch-PCA no spacing: its hint is NaN and stays so, a
        // NaN being the same as a NaN. Strain picks its own spots and takes nothing.
        st[0].on = false;
        assert!(st[2].params[pca_layer::LATTICE_HINT].num().is_nan());
        assert!(links_due(&st, &levels_of(&st, &info)).is_empty());
        st[0].on = true;
        let due = links_due(&st, &levels_of(&st, &info));
        assert_eq!(due.len(), 1);
        assert_eq!((due[0].0, due[0].1, due[0].2.clone()), (2, pca_layer::LATTICE_HINT, Value::Num(10.0)));
        assert_eq!(st[1].params[gpa::SPOTS], Value::Weights(vec![]));
        // Only Patch-PCA takes anything.
        assert!(Registry::builtin().filters.iter().filter(|f| !f.links().is_empty()).all(|f| f.id() == "patch_pca"));
    }

    #[test]
    fn a_strain_read_back_without_spots_takes_them_from_the_lattice_it_used_to_take() {
        let info = ImageInfo { w: 64, h: 64, ..Default::default() };
        let g = [[0.1, 0.0], [0.0, 0.05]];
        let lattice = || bragg_with(&[bragg::Object::spot([0.2, 0.2], true), bragg::Object::lattice(LatticeKind::Rectangular, g, 1, true)]);
        // From a Bragg layer switched off as well as on, as Strain took them then.
        let mut st = vec![lattice(), layer("gpa")];
        st[0].on = false;
        gpa::spots_from_old_lattice(&mut st, &info);
        assert_eq!(st[1].params[gpa::SPOTS], Value::Weights(vec![0.1, 0.0, 0.0, 0.05]));
        // Spots of its own are kept.
        let mut st = vec![lattice(), layer("gpa")];
        st[1].params[gpa::SPOTS] = gpa::spots_value([[0.2, 0.0], [0.0, 0.2]]);
        gpa::spots_from_old_lattice(&mut st, &info);
        assert_eq!(gpa::spots(&st[1].params), Some([[0.2, 0.0], [0.0, 0.2]]));
        // No lattice in the list: none to take.
        let mut st = vec![bragg_with(&[bragg::Object::spot([0.2, 0.2], true)]), layer("gpa")];
        gpa::spots_from_old_lattice(&mut st, &info);
        assert_eq!(st[1].params[gpa::SPOTS], Value::Weights(vec![]));
    }

    #[test]
    fn a_lattice_taken_past_a_bin_or_rotate_is_in_the_taker_s_pixels() {
        let info = ImageInfo { w: 64, h: 48, ..Default::default() };
        let g = [[0.1, 0.0], [0.0, 0.05]];
        let bin = Layer::new(Arc::new(geometry::Bin), &info);
        let mut rot = Layer::new(Arc::new(geometry::Rotate), &info);
        rot.params[geometry::ANGLE] = Value::Num(90.0);
        let mut st = vec![bragg_with(&[bragg::Object::lattice(LatticeKind::Rectangular, g, 1, true)]), bin, rot, layer("gpa"), layer("patch_pca")];
        let due = links_due(&st, &levels_of(&st, &info));
        // Strain read back from a list stored when it took its spots from the lattice.
        gpa::spots_from_old_lattice(&mut st, &info);
        let Value::Weights(spots) = st[3].params[gpa::SPOTS].clone() else { panic!("no spots") };
        // Twice the cycles per pixel after the bin; a quarter turn anticlockwise: x along -y
        // turns to x, y to -x... as the image turns.
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9);
        assert!(close(&spots, &[0.0, -0.2, 0.1, 0.0]), "{spots:?}");
        // Patch-PCA's spacing: the finest, 1 / 0.2 px.
        let d = due.iter().find(|d| d.0 == 4).unwrap().2.num();
        assert!((d - 5.0).abs() < 1e-9, "{d}");
        // A point features at, in the input and the output, is one lattice step from another in
        // both: the turned basis is the right one.
        let map = levels_of(&st, &info);
        let (p, o) = (map(1, 3, [32.0 + 10.0, 24.0]), map(1, 3, [32.0, 24.0]));
        let step = [p[0] - o[0], p[1] - o[1]];
        assert!((step[0] * spots[0] + step[1] * spots[1] - 1.0).abs() < 1e-9, "{step:?}");
    }

    #[test]
    fn a_bragg_layer_carried_to_another_image_keeps_its_lattices_and_waits() {
        let lattice = bragg::Object { id: 4, ..bragg::Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, true) };
        let b = bragg_with(&[bragg::Object::spot([0.1, 0.0], true), lattice.clone()]);
        let mut to = layer("bragg").params;
        assert!(b.filter.carry(&b.params, &mut to, &info()));
        assert_eq!(bragg::objects(&to[bragg::OBJECTS]), vec![lattice]);
        let spots = bragg_with(&[bragg::Object::spot([0.1, 0.0], true)]);
        let mut to = layer("bragg").params;
        assert!(!spots.filter.carry(&spots.params, &mut to, &info()));
        assert!(bragg::objects(&to[bragg::OBJECTS]).is_empty());
        // A filter with nothing of its own to say leaves what was carried.
        let g = layer("gaussian");
        let mut to = vec![Value::Num(3.0)];
        assert!(!g.filter.carry(&g.params, &mut to, &info()));
        assert_eq!(to, vec![Value::Num(3.0)]);
    }

    fn calibrated(w: usize, nm: f64) -> ImageInfo {
        ImageInfo { w, h: w, scale: Some(nm), unit: "nm".into(), ..Default::default() }
    }

    /// A layer carried as the window and the graph carry it.
    fn carried_across(l: &Layer, from: &ImageInfo, to: &ImageInfo) -> Params {
        let src = l.filter.recalibrated(&l.params, from, to);
        let mut out = crate::graph::carried_params(&l.filter.params(from), &l.filter.params(to), &src, from, to).unwrap();
        l.filter.carry(&src, &mut out, to);
        out
    }

    #[test]
    fn carried_lattices_apertures_and_spots_keep_their_physical_size() {
        let (a, b) = (calibrated(64, 0.1), calibrated(128, 0.2));
        let mut lattice = bragg::Object { id: 4, radius: 6.0, ..bragg::Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, true) };
        lattice.leave_out(1, 0);
        let mut l = bragg_with(&[lattice.clone()]);
        l.params[bragg::RADIUS] = Value::Num(8.0);
        let to = carried_across(&l, &a, &b);
        let got = bragg::objects(&to[bragg::OBJECTS]);
        assert_eq!(got.len(), 1);
        // Twice the pixel size: twice the cycles per pixel, the same 1/nm.
        assert!((got[0].g[0][0] / 0.2 - 2.0).abs() < 1e-12 && (got[0].g[1][1] / 0.17 - 2.0).abs() < 1e-12);
        assert_eq!((got[0].id, got[0].order, got[0].left_out.clone()), (4, 2, lattice.left_out.clone()));
        // The aperture is the same distance in 1/nm: bins follow the FFT's length and the pixel.
        let nm = |r: f64, w: usize, px: f64| r / (w as f64 * px);
        assert!((nm(got[0].radius, 128, 0.2) - nm(6.0, 64, 0.1)).abs() < 1e-12);
        assert!((nm(to[bragg::RADIUS].num(), 128, 0.2) - nm(8.0, 64, 0.1)).abs() < 1e-12);
        // The shared Aperture left at its default stays at its default.
        let mut d = bragg_with(&[lattice.clone()]);
        d.params[bragg::RADIUS] = layer("bragg").params[bragg::RADIUS].clone();
        assert_eq!(carried_across(&d, &a, &b)[bragg::RADIUS], layer("bragg").params[bragg::RADIUS]);
        // Strain's two spots.
        let mut g = layer("gpa");
        g.params[gpa::SPOTS] = gpa::spots_value([[0.2, 0.0], [0.0, 0.1]]);
        let to = carried_across(&g, &a, &b);
        assert_eq!(gpa::spots(&to), Some([[0.4, 0.0], [0.0, 0.2]]));
        // An image without a calibration carries by pixels, whatever the other's pixel size.
        let plain = ImageInfo { w: 64, h: 64, ..Default::default() };
        assert_eq!(gpa::spots(&carried_across(&g, &plain, &b)), Some([[0.2, 0.0], [0.0, 0.1]]));
        let kept = bragg::objects(&carried_across(&l, &plain, &b)[bragg::OBJECTS]);
        assert_eq!((kept[0].g, kept[0].radius), (lattice.g, 12.0));
        // The same pixel size and size: nothing changes.
        assert_eq!(carried_across(&l, &a, &a)[bragg::RADIUS], Value::Num(8.0));
        assert_eq!(bragg::objects(&carried_across(&l, &a, &a)[bragg::OBJECTS]), vec![lattice]);
    }

    #[test]
    fn only_patch_pca_renumbers_and_only_noise2void_is_added_from_a_view() {
        for f in &Registry::builtin().filters {
            assert_eq!(f.renumbers(), (f.id() == "patch_pca").then_some(pca_layer::LEAVE_OUT_PARAM), "{}", f.id());
            assert_eq!(f.added_from_view(), f.id() == "noise2void", "{}", f.id());
            // Strain's eight maps are always there; Bragg's lattices come as they are drawn.
            assert_eq!(f.outputs(&f.params(&info()).into_iter().map(|d| d.default).collect()).filter(|o| o.save_each).map(|o| o.each.len()), (f.id() == "gpa").then_some(8), "{}: no outputs to save one file each by default", f.id());
        }
        assert_eq!(Value::Weights(vec![2.0, 0.0, 3.6, -1.0]).numbers(), vec![2, 4]);
    }
}
