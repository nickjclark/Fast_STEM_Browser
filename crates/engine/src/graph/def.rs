//! What a box is: its inputs and outputs, its settings, and how it is run. Every filter is a box
//! through one wrapper, [`FilterBox`].

use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};

use super::data::{Data, DataKind, Feed, Image, Shape};
use crate::filters::graph_box::FilterBox;
use crate::filters::{Channels, Filter, FilterError, ImageInfo, LayerView, OpensOn, ParamDef, Params, Quality, Registry, SlowReport, Stop};

/// One input of a box. Its `key` never changes; its `name` is what the user reads.
#[derive(Clone, Debug)]
pub struct InputDef {
    pub key: &'static str,
    pub name: &'static str,
    pub kind: DataKind,
    /// It may be left without a wire (Patch-PCA's "Patches from", Noise2Void's Model).
    pub optional: bool,
    /// It takes any number of wires, kept in order (Mix, Overlay, Patch-PCA's channels).
    pub many: bool,
    /// Settings each wire into it has: Mix's Weight.
    pub per_wire: Vec<ParamDef>,
}

/// One output of a box. Wires and saved graphs hold its `key`.
#[derive(Clone, Debug)]
pub struct OutputDef {
    pub key: String,
    pub name: String,
    pub kind: DataKind,
}

/// The frames of a series, each worked out when it is asked for.
pub trait Series: Sync {
    fn frames(&self) -> usize;
    fn frame(&self, k: usize) -> Result<Image, FilterError>;
}

/// What a wire brings.
pub enum In<'a> {
    /// The data: for an image, the frame the box is working on.
    One(Data),
    /// Every frame, for a box that works on a whole series (`Frames::Series`).
    Series(&'a dyn Series),
}

/// What one wire brings to an input: the data, and that wire's own settings.
pub struct Wired<'a> {
    pub data: In<'a>,
    pub v: &'a Params,
}

/// A quick result first, then the finished one. On the quick pass an image box is given a
/// reduced copy or the part on screen (its inputs say which, `Image::part`); a 4D box the binned
/// patterns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pass {
    Quick,
    Full,
}

/// What a box makes: one entry for each of its outputs, in order, `None` where it wasn't wanted.
pub type Made = Vec<Option<Data>>;

/// What a box is given to work with.
pub struct Job<'a> {
    /// For each input, what each wire into it brings: none, one, or several for a `many` input.
    pub inputs: &'a [Vec<Wired<'a>>],
    pub v: &'a Params,
    /// Which outputs to work out.
    pub wanted: &'a [bool],
    pub pass: Pass,
    /// Which frame of its outputs is asked for, for a box that is given its inputs as series and
    /// makes one frame at a time (`Frames::Series { all_at_once: false }`). 0 for every other box.
    pub frame: usize,
    pub stop: &'a Stop,
    /// Progress, 0 to 1000; a message for the user; what a slow box found. The same three things
    /// a filter is given, so a filter can be handed them as they are.
    pub progress: &'a AtomicU32,
    pub note: &'a Mutex<Option<String>>,
    pub slow: Option<&'a Mutex<SlowReport>>,
    /// The other channels of the file the main input came from, for the two filters that read
    /// them directly (Channel mix, Patch-PCA's "All together").
    pub channels: &'a dyn Channels,
    /// What this box keeps for itself between runs: one for each box in the graph, kept while the
    /// box is, across changes of its settings. A box checks that what it kept still goes with
    /// what it is given.
    pub kept: &'a Slot,
    /// Whether this many more bytes fit in memory, with some left over. A box that is about to
    /// make a copy asks first and fails with "Not enough memory" if not.
    pub room: &'a (dyn Fn(u64) -> bool + Sync),
}

/// What one box keeps between runs, with the memory it takes.
#[derive(Default)]
pub struct Slot(Mutex<Option<(u64, Arc<dyn std::any::Any + Send + Sync>)>>);

impl Slot {
    /// What is kept, if it is a `T`.
    pub fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.0.lock().unwrap().as_ref().and_then(|(_, a)| a.clone().downcast::<T>().ok())
    }
    /// Keep `value`, which takes `bytes` of memory, in place of what was kept.
    pub fn put<T: Send + Sync + 'static>(&self, bytes: u64, value: T) {
        let old = self.0.lock().unwrap().replace((bytes, Arc::new(value)));
        drop(old);
    }
    pub fn clear(&self) {
        let old = self.0.lock().unwrap().take();
        drop(old);
    }
    /// The memory what is kept takes.
    pub fn bytes(&self) -> u64 {
        self.0.lock().unwrap().as_ref().map_or(0, |(b, _)| *b)
    }
}

/// How a box's image outputs go with frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frames {
    /// Frame k of its outputs is made from frame k of its inputs; a single image serves every
    /// frame. Every filter.
    Each,
    /// Frame k of its outputs is made from frame `first + k` of its inputs, and it has `count`
    /// frames: the Frames box. With a count of 1 its output is one image, whatever frame is on
    /// screen.
    Picked { first: usize, count: usize },
    /// Its image inputs arrive as `In::Series`, each frame worked out when the box asks for it.
    /// `all_at_once`: it makes every frame of its outputs in one run, in one `Image` (PCA's maps;
    /// a sum of frames, which makes one). Otherwise it makes the frame `Job::frame` asks for
    /// (Align on a long series, which would not fit in memory as one result).
    Series { all_at_once: bool },
}

/// When a box is run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Runs {
    /// With the request that asks for it. A newer request stops it.
    WithRequest,
    /// In the background, for as long as its result is wanted. Only a change to its own settings
    /// or inputs stops it.
    Background,
    /// In the background, only when the user presses Run.
    OnRun,
}

/// The format a box that writes its input to a file writes it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveAs {
    Hspy,
    Tiff,
    Png,
}

/// What kind of box this is. Every filter and tool is one of these; the engine and the window
/// know nothing else about it.
pub trait BoxDef: Send + Sync {
    /// Its permanent name in saved graphs.
    fn id(&self) -> &'static str;
    fn name(&self) -> &'static str;
    /// The heading it is listed under.
    fn group(&self) -> &'static str;

    fn inputs(&self) -> Vec<InputDef>;
    /// Its outputs with these settings and these inputs: Bragg has one for each lattice drawn.
    fn outputs(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<OutputDef>;
    /// Its settings, with defaults and ranges suited to what is wired in.
    fn params(&self, inputs: &[Vec<Feed>]) -> Vec<ParamDef>;
    /// What each output will be, without working it out.
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape>;

    /// Works out the outputs wanted, checking `job.stop` regularly. A box that has something to
    /// show before it finishes hands it to `emit`, marked quick or finished. What it returns is
    /// its result. If it is stopped, the latest it emitted stands, quick or not.
    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError>;

    /// Short description of the settings, for a row of the Filters list and the box's title.
    fn summary(&self, _v: &Params, _inputs: &[Vec<Feed>]) -> String {
        String::new()
    }
    /// Whether the Add menu offers it for these inputs.
    fn available(&self, _inputs: &[Vec<Feed>]) -> bool {
        true
    }
    /// For a box that compares two images, the places of the two inputs it compares. The window
    /// shows what is wired into them as it shows two selected boxes.
    fn compares(&self) -> Option<(usize, usize)> {
        None
    }
    /// The input it passes through when it is switched off or fails. None for a box that joins
    /// things (Mix, Maths, Compare, Overlay) or makes another kind of thing (a virtual detector).
    fn main_input(&self) -> Option<usize> {
        None
    }
    /// The input a list follows back through the box. The main input unless the box says
    /// otherwise: a box that makes another kind of thing has a `follows` input and no main one.
    fn follows(&self) -> Option<usize> {
        self.main_input()
    }
    /// The kind of data this box makes a plain image of, by a window the view's own pane draws: a
    /// virtual detector on the pattern, an energy window on the spectrum. The view of a scan or a
    /// spectrum image shown by itself takes its picture from the first such box, as it is by default.
    fn image_of(&self) -> Option<DataKind> {
        None
    }
    /// The box has a settings bar under the picture, drawn by the window, in place of its settings
    /// in the row alone (the virtual detector's choice of detector).
    fn bar(&self) -> bool {
        false
    }
    /// The key of its output of maps and the key of its output of what each map is made of
    /// (patterns, spectra), if it finds components: the window shows them as a strip of pictures to
    /// pick from.
    fn components(&self) -> Option<(&'static str, &'static str)> {
        None
    }
    /// For a box that finds components: the places of its Rebuild tick, its choice of Keep or
    /// Remove, the list of components ticked for the rebuild, and the tick an earlier version
    /// stored (cleared when the window writes the others, so it is read only once). The window
    /// draws the ticks on the strip and the Rebuild button.
    fn rebuild_settings(&self) -> Option<(usize, usize, usize, usize)> {
        None
    }
    /// Settings stored by an earlier version, made into what they mean now. A filter's are the
    /// filter's own ([`Filter::upgrade`]).
    fn upgrade(&self, v: &mut Params) {
        if let Some(f) = self.as_filter() {
            f.upgrade(v);
        }
    }
    /// A setting that counts presses of a button, and what the button says (SSB's Guess).
    fn button(&self) -> Option<(usize, &'static str)> {
        None
    }
    /// Whether the run the button asked for writes setting `i` with the value it reports (SSB's
    /// Guess: what it found). By default each number: what an Auto setting reports is only what
    /// Auto took.
    fn button_writes(&self, _i: usize, kind: &crate::filters::Kind) -> bool {
        matches!(kind, crate::filters::Kind::Num { .. })
    }
    /// What the button says that brings the box's tool beside the picture, if the box has one:
    /// "Edit detector".
    fn edit_label(&self) -> Option<&'static str> {
        None
    }
    /// The places of its zero level for a spectrum image, if it has one: the tick and the level,
    /// in counts. The spectrum pane draws the level, to be dragged, while the box is in hand.
    fn zero_level(&self) -> Option<(usize, usize)> {
        None
    }
    /// What to mark on the spectrum pane while the box is the one in hand: energies in eV.
    fn spectrum_marks(&self, _v: &Params) -> SpectrumMarks {
        SpectrumMarks::default()
    }
    /// The same for the spectrum image on screen, in the units of its energy axis; a box whose
    /// marks depend on the axis overrides this.
    fn spectrum_marks_on(&self, v: &Params, _axis: &crate::spectrum::EnergyAxis) -> SpectrumMarks {
        self.spectrum_marks(v)
    }
    /// The input its Removed is taken against: that input minus its first output. None if that
    /// would mean nothing (edges, strain, a changed size, a blend, a mask). Patch-PCA's is "Patches from" when that is wired, else its image.
    fn removed_from(&self, _v: &Params, _inputs: &[Vec<Feed>]) -> Option<usize> {
        None
    }
    fn frames(&self, _v: &Params, _inputs: &[Vec<Feed>]) -> Frames {
        Frames::Each
    }
    /// Settings just changed by the user from `old` to `new`, brought into line with each other
    /// (a Last that would go below First follows it). The settings as they are by default.
    fn tidy_settings(&self, _old: &Params, new: &Params) -> Params {
        new.clone()
    }
    /// Whether the range each wire is brought to (`Low` and `High` of a wire's settings) is used
    /// with these settings; the window greys the handles when it is not.
    fn wire_ranges_used(&self, _v: &Params) -> bool {
        true
    }
    /// What a new wire into `input` starts with, when that depends on how many wires the input
    /// already has (an Overlay's colours); None for the settings' own defaults.
    fn wire_start(&self, _input: &str, _have: usize) -> Option<Params> {
        None
    }
    fn runs(&self, _v: &Params) -> Runs {
        Runs::WithRequest
    }
    /// The places of settings that only change how a result it has kept is read out, for a box
    /// that runs on Run: changing one makes it hand over its outputs again at once, from what it
    /// kept, with no Run. Every other setting changes the work, and its result waits for Run.
    fn readout_settings(&self, _v: &Params) -> &'static [usize] {
        &[]
    }
    /// With these settings it can't work from a reduced image.
    fn full_only(&self, _v: &Params) -> bool {
        false
    }
    /// Given the same inputs it makes a rougher result on the quick pass than on the full one
    /// (an energy window's quick image). The pass is then part of its result's name. No filter
    /// does: a filter isn't told the pass.
    fn quick_differs(&self) -> bool {
        false
    }
    /// The output a new row of a Filters list leaves by: its first, unless it says otherwise
    /// (Strain's is εxx, its third).
    fn default_output(&self, _v: &Params) -> usize {
        0
    }
    /// The key of the output a new row of a Filters list leaves by: the one at `default_output`,
    /// unless it says otherwise (a row showing what was removed leaves by the engine's `removed`).
    fn leaves_by(&self, v: &Params) -> String {
        let outs = self.outputs(v, &[]);
        outs.get(self.default_output(v)).or(outs.first()).map_or_else(|| FilterBox::RESULT.to_string(), |o| o.key.clone())
    }
    /// What its Removed output is called.
    fn removed_name(&self) -> &'static str {
        "Removed"
    }
    /// How many pixels around a pixel affect its result, for working on the part on screen; None
    /// if the whole image does.
    fn reach(&self, _v: &Params, _inputs: &[Vec<Feed>]) -> Option<usize> {
        None
    }
    /// Where a point of one input lands in one output, or back: for a box that changes the size.
    fn map_point(&self, _v: &Params, _inputs: &[Vec<Feed>], _input: usize, _output: &str, p: [f64; 2], _back: bool) -> [f64; 2] {
        p
    }
    /// Something it works with that isn't a setting (Noise2Void's model held inside it), as a
    /// number that changes when it does, so results made with another one aren't taken for these.
    fn state_key(&self) -> u64 {
        0
    }
    /// Its settings made for another file when some are in pixel units: the same physical sizes
    /// there. Applied before [`BoxDef::carry`].
    fn recalibrated(&self, v: &Params, _from: &ImageInfo, _to: &ImageInfo) -> Params {
        v.clone()
    }
    /// Its settings when it is carried to another file (Keep filters). True if the copy must wait
    /// switched off until the user acts.
    fn carry(&self, _from: &Params, _to: &mut Params, _inputs: &[Vec<Feed>]) -> bool {
        false
    }
    /// For a box that writes what is wired into it to a file, the format its settings choose. None
    /// for every other box. The engine never runs such a box; saving asks for what is wired in.
    fn saves_as(&self, _v: &Params) -> Option<SaveAs> {
        None
    }
    /// What the window shows when the box is selected, as a filter says.
    fn opens_on(&self) -> OpensOn {
        OpensOn::After
    }
    fn views(&self) -> &'static [LayerView] {
        &[]
    }
    /// The filter inside, for a filter's box. The Filters list draws a filter's row, plot and
    /// tools from the filter itself.
    fn as_filter(&self) -> Option<&Arc<dyn Filter>> {
        None
    }
    /// Keys its inputs and outputs were stored under before, as (old key, key now): a wire in a
    /// saved file that holds an old key is read as the one with the new. Keys are permanent; one
    /// that is renamed gets its entry here.
    fn old_keys(&self) -> &'static [(&'static str, &'static str)] {
        &[]
    }
    /// Names its settings, and its wires' settings, were stored under before, as (old name, name
    /// now). A filter's are the filter's own ([`Filter::old_keys`]).
    fn old_settings(&self) -> &'static [(&'static str, &'static str)] {
        self.as_filter().map_or(&[], |f| f.old_keys())
    }
}

/// What a box has the spectrum pane mark: a stretch of energy (the window a background is fitted
/// to), single energies with their names (the onset of an edge) and fainter ones (the other lines
/// of an element).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpectrumMarks {
    pub window: Option<(f64, f64)>,
    pub lines: Vec<(f64, String)>,
    pub faint: Vec<(f64, String)>,
}

/// Every kind of box there is, by `id`: for the Add menu and for loading a saved graph.
#[derive(Clone, Default)]
pub struct Boxes {
    pub defs: Vec<Arc<dyn BoxDef>>,
}

impl Boxes {
    /// Every built-in filter as a box, in Add-menu order, then the boxes that are not filters.
    pub fn builtin() -> Self {
        let mut defs: Vec<Arc<dyn BoxDef>> = Registry::builtin().filters.into_iter().map(|f| Arc::new(FilterBox(f)) as Arc<dyn BoxDef>).collect();
        defs.push(Arc::new(super::boxes::FramesBox));
        defs.push(Arc::new(super::boxes::Maths));
        defs.push(Arc::new(super::boxes::Compare));
        defs.push(Arc::new(super::boxes::Mix));
        defs.push(Arc::new(super::boxes::Overlay));
        defs.push(Arc::new(crate::spectrum::boxes::EnergyWindow));
        defs.push(Arc::new(crate::spectrum::boxes::ElementMap));
        defs.push(Arc::new(crate::spectrum::boxes::SumSpectrum));
        defs.push(Arc::new(crate::spectrum::boxes::ZeroLossPeak));
        defs.push(Arc::new(crate::spectrum::boxes::ShiftEnergy));
        defs.push(Arc::new(crate::spectrum::boxes::Background));
        defs.push(Arc::new(crate::spectrum::boxes::SpectrumReduce::pca()));
        defs.push(Arc::new(crate::spectrum::boxes::SpectrumReduce::nmf()));
        defs.push(Arc::new(crate::fourd::boxes::VirtualDetector));
        defs.push(Arc::new(crate::fourd::boxes::Prepare));
        defs.push(Arc::new(crate::fourd::boxes::CentreOfMass::centre()));
        defs.push(Arc::new(crate::fourd::boxes::CentreOfMass::dpc()));
        defs.push(Arc::new(crate::fourd::boxes::Integrate));
        defs.push(Arc::new(crate::fourd::boxes::MeanPattern));
        defs.push(Arc::new(crate::fourd::boxes::PatternProfile));
        defs.push(Arc::new(crate::fourd::boxes::FourDReduce::pca()));
        defs.push(Arc::new(crate::fourd::boxes::FourDReduce::nmf()));
        defs.push(Arc::new(crate::fourd::boxes::Ssb));
        defs.push(Arc::new(crate::fourd::boxes::Parallax));
        defs.push(Arc::new(super::boxes::Save));
        Boxes { defs }
    }
    pub fn get(&self, id: &str) -> Option<Arc<dyn BoxDef>> {
        self.defs.iter().find(|d| d.id() == id).cloned()
    }
}
