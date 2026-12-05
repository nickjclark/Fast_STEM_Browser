//! What the Filters panel asks of the engine for the image on screen, and what comes back.
//!
//! A request is the file's own recipe (its graph as it is), the file as the one the browser is
//! on, and one picture: what the main view shows. That is the end of the channel's list and,
//! with a comparison, the list's two points being compared and their difference. The engine's
//! results are read here into what the panel puts on screen.

use std::cell::OnceCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fsb_engine::graph::{self, Absent, Asked, BoxId, Curves, Data, DataKind, Feed, FileId, Files, Graph, Image, InRef, Node, OnDisk, OnScreen, OutRef, OutputDef, Picture, REMOVED, Recipe, Request, Results, Shape, Shown, What};
use fsb_engine::contrast::display_stats;
use fsb_engine::filters::video::VideoJob;
use fsb_engine::filters::{ImageInfo, Plane};
use fsb_engine::fourd::mask::MaskSettings;

use super::LayerPanel;
use crate::picture::compare::{Came, Probe, Shows};
use crate::picture::viewer::Viewer;

/// The image the filters work on: the frame on screen of one channel of a file.
#[derive(Clone)]
pub(crate) struct Source {
    /// File key, channel, frame.
    pub id: (u64, usize, usize),
    /// What else the image depends on, 0 for a file's own pixels: a pixel size set by hand, or a
    /// 4D-STEM file's detector. Results follow it; the frame stays the frame.
    pub version: u64,
    pub info: ImageInfo,
    pub plane: Plane,
    /// The file, to read its other channels.
    pub path: PathBuf,
    /// How many frames the channel has.
    pub frames: usize,
}

/// What is asked about the image on screen. Made again when the file's recipe or the image
/// changes; the graph is copied only when the recipe has changed.
pub(super) struct Asking {
    /// What this was made from: it is made again when any of it changes.
    of: AskedOf,
    /// The file's own graph, as the recipe has it.
    base: Arc<Graph>,
    /// The graph the engine is sent: the file's own, and when the picture is of a scan or a
    /// spectrum image by itself, with the box that makes the view's picture of it ([`Asking::view_out`]).
    pub(super) graph: Arc<Graph>,
    /// What the picture is asked for when what it shows ([`Asking::lead`]) is a 4D scan or a
    /// spectrum image, which is no picture: the scan's sum image, the spectrum image's total. The
    /// output of a box added to the graph sent, never to the file's.
    pub(super) view_out: Option<OutRef>,
    pub(super) files: Arc<dyn Files>,
    pub(super) file: FileId,
    /// The image after each switched-on row of the list on screen, where it starts first.
    pub(super) points: Vec<OutRef>,
    /// The file's own image of the channel on screen: the file box's output of that channel.
    own: OutRef,
    /// Whether the list starts somewhere, and it is not at the file's own image: at the output of
    /// a box that joins. With nothing wired in, the list has no start.
    pub(super) start_apart: bool,
    /// The list's start is what the picture shows (it is selected, and is not the file's own).
    pub(super) lead_start: bool,
    /// The list starts at a 4D scan or a spectrum image: with its bottom row selected, that is
    /// shown by itself, in its own view.
    pub(super) start_data: bool,
    /// Whether the list has a start: its first box has a wire.
    has_start: bool,
    /// See [`Asking::plain`]. Worked out when first needed.
    plain: OnceCell<u64>,
    /// See [`Asking::whole`]. Worked out when first needed.
    whole: OnceCell<u64>,
    /// What every output of the graph will be ([`Graph::shapes`]). Worked out when first needed.
    shapes: OnceCell<Arc<Vec<(OutRef, OutputDef, Shape)>>>,
    /// See [`Asking::viewer`]. Worked out when first needed.
    viewer: OnceCell<Viewer>,
}

/// Everything an [`Asking`] is made from besides the recipe's graph, which the stamp stands for:
/// when any of it changes, the asking is made again. Made in one place, [`LayerPanel::asked_of`],
/// and compared field by field in `eq`, which names every field: a field added here has to be
/// made and compared too, or the program does not build.
pub(super) struct AskedOf {
    /// The recipe's stamp.
    stamp: u64,
    /// The image.
    src: Arc<Source>,
    /// How many channel keys its file had.
    keys: usize,
    /// The file's other channels the window held ([`super::link::Link::siblings`]).
    siblings: Vec<Arc<Source>>,
    /// What was known of the graph's second files ([`super::second::Seconds`]).
    seconds: u64,
    /// The count of the live detector's changes ([`super::book::Book::view_dets`]).
    view_set: u64,
    /// The box whose tool is out beside the picture ([`super::pick::Pick::edit`]).
    edit: Option<u64>,
    /// The box that finds components and the one of them shown ([`super::pick::Pick::comp`]).
    comp: (BoxId, usize),
}

impl PartialEq for AskedOf {
    fn eq(&self, o: &Self) -> bool {
        let AskedOf { stamp, src, keys, siblings, seconds, view_set, edit, comp } = self;
        *stamp == o.stamp
            && Arc::ptr_eq(src, &o.src)
            && *keys == o.keys
            && siblings.len() == o.siblings.len()
            && siblings.iter().zip(&o.siblings).all(|(x, y)| Arc::ptr_eq(x, y))
            && *seconds == o.seconds
            && *view_set == o.view_set
            && *edit == o.edit
            && *comp == o.comp
    }
}

/// The components of the box that is the 4D view's tool: where its maps and patterns are, how
/// many, and the one shown.
pub(crate) struct Comps {
    pub tool: BoxId,
    pub maps: OutRef,
    pub patterns: OutRef,
    pub count: usize,
    pub frame: usize,
}

impl Asking {
    /// What a request for the list's end alone is identified by: the image and its switched-on
    /// rows, whatever is compared.
    pub(super) fn plain(&self) -> u64 {
        *self.plain.get_or_init(|| graph::content_of(self.request(None, false, None)))
    }

    /// What identifies the list's end on every frame of the file: the key of the background
    /// video run of it.
    pub(super) fn whole(&self) -> u64 {
        *self.whole.get_or_init(|| graph::output_content(&self.graph, &self.files, Some(&self.file), &self.points[self.points.len() - 1]))
    }

    /// The image is the file's own channel on screen: where a list that starts at the file starts.
    pub(super) fn is_own(&self, o: &OutRef) -> bool {
        *o == self.own
    }

    /// The list starts at the file's own channel on screen.
    pub(super) fn starts_at_own(&self) -> bool {
        self.has_start && self.is_own(&self.points[0])
    }

    /// What the picture shows: the list's start when that is selected and is a box's output, else
    /// the list's result.
    pub(super) fn lead(&self) -> &OutRef {
        if self.lead_start { &self.points[0] } else { self.end() }
    }

    /// The picture asked of the engine for what is shown: that itself, or for a 4D scan or a
    /// spectrum image the view's own picture of it.
    pub(super) fn picture(&self) -> &OutRef {
        self.view_out.as_ref().unwrap_or_else(|| self.lead())
    }

    /// The view the picture area is in: from what the picture shows ([`Asking::lead`]).
    pub(super) fn viewer(&self) -> Viewer {
        self.viewer.get_or_init(|| Viewer::of(self.lead(), &self.base, &self.shapes())).clone()
    }

    /// The scan or spectrum image the picture area draws its own pane for: the one the picture is
    /// of, or the scan the box being edited reads when the picture is of something else.
    pub(super) fn view_data(&self) -> Option<OutRef> {
        if let Some(d) = self.viewer().data() {
            return Some(d.clone());
        }
        let from = self.input_of(self.of.edit?)?;
        self.shapes().iter().any(|s| s.0 == from && matches!(s.1.kind, graph::DataKind::FourD | graph::DataKind::SpectrumImage)).then_some(from)
    }

    /// What an output of the graph is, as far as is known.
    pub(super) fn kind_of(&self, o: &OutRef) -> Option<graph::DataKind> {
        self.shapes().iter().find(|s| s.0 == *o).map(|s| s.1.kind)
    }

    /// The components the view shows: those of the box that reads the scan or spectrum image, if it finds some.
    pub(super) fn comps(&self) -> Option<Comps> {
        let (Viewer::FourD { tool: Some(tool), .. } | Viewer::Spectrum { tool: Some(tool), .. }) = self.viewer() else { return None };
        let What::Box(def) = &self.graph.node(tool)?.what else { return None };
        let (maps, patterns) = def.components()?;
        let (maps, patterns) = (OutRef { node: tool, output: maps.to_string() }, OutRef { node: tool, output: patterns.to_string() });
        let count = self.shapes().iter().find(|s| s.0 == maps).and_then(|s| if let Shape::Image { frames, .. } = &s.2 { Some(*frames) } else { None })?;
        let frame = if self.of.comp.0 == tool { self.of.comp.1 } else { 0 }.min(count.saturating_sub(1));
        Some(Comps { tool, maps, patterns, count, frame })
    }

    /// A request for what the picture shows and, with `probe`, the image at the list's two points
    /// and their difference. When the picture is of a 4D scan or a spectrum image, a second
    /// picture asks for that scan or spectrum image itself, for the view.
    fn request(&self, on_screen: Option<OnScreen>, settled: bool, probe: Option<&Probe>) -> Request {
        let mut asks = vec![Asked::Output(self.picture().clone())];
        if let Some(p) = probe {
            asks.extend([Asked::Output(p.before.clone()), Asked::Output(p.after.clone()), Asked::Difference(p.before.clone(), p.after.clone())]);
            // A third and a fourth side by side come after the difference.
            asks.extend(p.more.iter().map(|o| Asked::Output(o.clone())));
        }
        // The picture shows the component picked when it is a series of them.
        let comps = self.comps();
        let lead = self.lead();
        let frame = comps.as_ref().filter(|c| *lead == c.maps || *lead == c.patterns).map_or(self.of.src.id.2, |c| c.frame);
        let mut pictures = vec![Picture { asks, frame, on_screen }];
        if let Some(data) = self.view_data() {
            pictures.push(Picture { asks: vec![Asked::Output(data.clone())], frame: 0, on_screen: None });
        }
        // Then the pattern of the component shown and the map of each component, for the strip.
        if let (Some(c), 2) = (&comps, pictures.len()) {
            // Spectra come all together; a pattern is of the one shown.
            let frame = if self.kind_of(&c.patterns) == Some(graph::DataKind::Spectrum) { 0 } else { c.frame };
            pictures.push(Picture { asks: vec![Asked::Output(c.patterns.clone())], frame, on_screen: None });
            pictures.extend((0..c.count).map(|k| Picture { asks: vec![Asked::Output(c.maps.clone())], frame: k, on_screen: None }));
        }
        Request { graph: self.graph.clone(), files: self.files.clone(), following: Some(self.file.clone()), pictures, settled }
    }

    /// What every output of the graph will be ([`Graph::shapes`]).
    pub(super) fn shapes(&self) -> Arc<Vec<(OutRef, OutputDef, Shape)>> {
        self.shapes.get_or_init(|| Arc::new(self.graph.shapes(&*self.files, Some(&self.file)))).clone()
    }

    /// The outputs of the graph with what each will be, `end` among them shown.
    pub(super) fn shows(&self, end: Option<OutRef>) -> Shows {
        Shows::new((self.of.src.id.0, self.of.src.id.1), self.own.clone(), end, self.graph.clone(), self.shapes())
    }

    /// The whole image an output will be, at full size ([`Shows::info_of`]).
    pub(super) fn info_of(&self, o: &OutRef) -> Option<ImageInfo> {
        self.shows(None).info_of(o)
    }

    /// A point of one output at the same place of another ([`Shows::map`]).
    pub(super) fn map(&self, from: &OutRef, to: &OutRef, p: [f64; 2]) -> Option<[f64; 2]> {
        self.shows(None).map(from, to, p)
    }

    /// The image after this many switched-on rows of the list, the file's own at 0, the list's
    /// result past its end.
    pub(super) fn point(&self, level: usize) -> &OutRef {
        &self.points[level.min(self.points.len() - 1)]
    }

    /// The list's result.
    pub(super) fn end(&self) -> &OutRef {
        self.point(usize::MAX)
    }

    /// What a row reads: what its main input is wired to. A row switched off has one too.
    pub(super) fn input_of(&self, layer: u64) -> Option<OutRef> {
        let into = self.graph.main_in(BoxId(layer))?;
        Some(self.graph.wires_into(into).first()?.from.clone())
    }

    /// Where the row with this number is among the switched-on rows: its input is the point
    /// there, and its output the next. None if the list has no start, so that no row has an input.
    fn row(&self, layer: u64) -> Option<usize> {
        if !self.has_start {
            return None;
        }
        self.points[1..].iter().position(|o| o.node == BoxId(layer))
    }
}

/// A request sent, kept to read its results by.
pub(super) struct Sent {
    /// What its results carry (`Results::content`).
    pub(super) content: u64,
    /// [`Asking::plain`] when it was sent.
    pub(super) plain: u64,
    pub(super) src: Arc<Source>,
    /// The channel's rows then.
    pub(super) rows: Vec<super::recipes::Row>,
    pub(super) probe: Option<Probe>,
    /// The scan or spectrum image asked for beside the picture ([`Asking::view_data`]).
    pub(super) data_of: Option<OutRef>,
}

/// How many pixels across at most a box's small picture is asked for.
const SMALL_PX: u32 = 256;

/// How many requests are kept: those not yet answered differ only in what they compare.
const SENT_KEPT: usize = 8;

/// A request's results as the panel takes them: the list's result with what its rows said, and
/// the versions of a comparison.
pub(crate) struct Arrived {
    /// The image it belongs to, and its version.
    pub source: (u64, usize, usize),
    pub version: u64,
    /// Identifies the pixels at full size (same value = same pixels).
    pub key: u64,
    /// Identifies the request: the image and its switched-on rows.
    pub content: u64,
    /// False for a quick result.
    pub full: bool,
    pub plane: Plane,
    /// The whole result at full size: its size and pixel size, which crop, bin and rotate change.
    pub info: ImageInfo,
    /// Region of the result it covers: x0, y0, x1, y1 in the result's pixels at full size.
    pub rect: [usize; 4],
    /// Full-size pixels per pixel of `plane`.
    pub step: usize,
    /// For the contrast, and a full result's 4 x 4 shrunk copy.
    pub stats: graph::Stats,
    /// When the engine handed it over.
    #[cfg_attr(not(feature = "dev"), allow(dead_code))]
    pub at: Instant,
    /// Taken from what the engine kept, not worked out; and the time spent working it out.
    #[cfg_attr(not(feature = "dev"), allow(dead_code))]
    pub cached: bool,
    #[cfg_attr(not(feature = "dev"), allow(dead_code))]
    pub work_ms: f64,
    /// A slow row has no result for these settings yet, so it passed its input through: this is
    /// not that row's result.
    #[cfg_attr(not(feature = "dev"), allow(dead_code))]
    pub passed_through: bool,
    /// Rows that could not run (they pass their input through), with the reason.
    pub errors: Vec<(u64, String)>,
    /// What rows say about this result.
    pub notes: Vec<(u64, String)>,
    /// With a comparison: Before, After and their difference.
    pub compare: Option<(Probe, [Option<Came>; 3], Vec<Option<Came>>)>,
    /// The 4D scan or spectrum image the picture is of, when the view is of one and it is read.
    /// No statistics are made for it.
    pub data: Option<Data>,
    /// Which output `data` is.
    pub data_of: Option<OutRef>,
    /// The scans and spectrum images being read for the request.
    pub reading: Vec<graph::Reading>,
    /// The components' pictures, when the request asked for them: the pattern of the one shown,
    /// then the map of each, by the picture they came with.
    pub parts: Vec<(usize, Image)>,
    /// The spectra of the components, when the box finds spectra.
    pub curves: Option<Arc<Curves>>,
    /// The result when it is a colour picture: `plane` is its brightness.
    pub colour: Option<Arc<graph::Rgba>>,
}

/// What the engine last sent of the components of the box that is the 4D view's tool.
#[derive(Clone)]
pub(crate) struct CompNow {
    pub file: u64,
    pub tool: BoxId,
    /// The component whose pattern this is.
    pub frame: usize,
    pub pattern: Option<Image>,
    /// The spectra of the components, for a box that finds spectra.
    pub curves: Option<Arc<Curves>>,
    pub maps: Vec<Option<Image>>,
    /// Counts the sets taken in, so that what is drawn from them is made again for each.
    pub seq: u64,
}

/// What the engine last sent of the scan or spectrum image the picture area draws its own pane of:
/// the data when it is read, and what is being read.
#[derive(Clone)]
pub(crate) struct ScanNow {
    /// The file it is of.
    pub file: u64,
    pub data: Option<Data>,
    /// Which output `data` is.
    pub data_of: Option<OutRef>,
    pub reading: Vec<graph::Reading>,
    /// The picture beside it is the finished result, not a quick one.
    pub full: bool,
    /// How many results the window had taken in when this one came.
    #[cfg_attr(not(feature = "dev"), allow(dead_code))]
    pub seq: u64,
    /// The request it answers (`LayerPanel::last_asked`).
    #[cfg_attr(not(feature = "dev"), allow(dead_code))]
    pub content: u64,
}

impl ScanNow {
    /// The spectrum image, once it is read.
    pub(crate) fn signal(&self) -> Option<&Arc<fsb_engine::spectrum::EelsSignal>> {
        match &self.data {
            Some(Data::SpectrumImage(s)) => Some(s),
            _ => None,
        }
    }

    /// The 4D scan, once it is read.
    pub(crate) fn scan(&self) -> Option<&graph::Scan> {
        match &self.data {
            Some(Data::FourD(s)) => Some(s),
            _ => None,
        }
    }
}

/// The engine's results for a request, as the panel takes them. The first thing shown is the
/// list's result, and with a comparison the next three are its two points and their difference.
/// None when the list's result isn't there yet.
pub(super) fn arrived(sent: &Sent, r: Results) -> Option<Arrived> {
    let src = &sent.src;
    let mut shown: [Option<Shown>; 6] = Default::default();
    let handle = r.shown.iter().find(|s| s.picture == 1).and_then(|s| s.data.as_ref().ok().cloned());
    let reading = r.reading.clone();
    let mut parts: Vec<(usize, Image)> = Vec::new();
    let mut curves = None;
    for s in r.shown {
        if s.picture >= 2 {
            match &s.data {
                Ok(Data::Image(i)) => parts.push((s.picture, i.clone())),
                Ok(Data::Spectrum(c)) if s.picture == 2 => curves = Some(c.clone()),
                _ => {}
            }
        } else if let Some(place) = shown.get_mut(s.ask).filter(|_| s.picture == 0) {
            *place = Some(s);
        }
    }
    let [lead, before, after, residual, third, fourth] = shown;
    let lead = lead?;
    let (key, full, cached, work_ms) = (lead.key, lead.full, lead.cached, lead.work_ms);
    let on: Vec<&super::recipes::Row> = sent.rows.iter().filter(|l| l.on).collect();
    let state = |l: &super::recipes::Row| r.boxes.iter().find(|b| b.node == BoxId(l.id));
    let passed_through = on.iter().any(|l| l.filter.slow() && state(l).is_some_and(|b| b.passed));
    // A box that is not a row of the list (one that joins, on the way to its start) has its
    // errors and notes too.
    let others: Vec<&graph::BoxState> = r.boxes.iter().filter(|b| !sent.rows.iter().any(|l| l.id == b.node.0)).collect();
    let other_notes = others.iter().filter_map(|b| Some((b.node.0, b.note.clone()?)));
    let notes: Vec<(u64, String)> = on.iter().filter_map(|l| state(l)?.note.clone().map(|m| (l.id, m))).chain(other_notes).collect();
    let other_errors: Vec<(u64, String)> = others.iter().filter_map(|b| Some((b.node.0, b.error.clone()?))).collect();
    let colour = match &lead.data {
        Ok(Data::Colour(c)) => Some(c.clone()),
        _ => None,
    };
    let of = |plane: Plane, info: ImageInfo, rect: [usize; 4], step: usize, stats: graph::Stats, errors: Vec<(u64, String)>, compare| Arrived {
        source: src.id,
        version: src.version,
        key,
        content: sent.plain,
        full,
        plane,
        info,
        rect,
        step,
        stats,
        at: r.at,
        cached,
        work_ms,
        passed_through,
        errors,
        notes,
        compare,
        data: handle.clone(),
        data_of: sent.data_of.clone(),
        reading: reading.clone(),
        parts: parts.clone(),
        curves: curves.clone(),
        colour: colour.clone(),
    };
    let i = match lead.data {
        Ok(Data::Image(i)) => i,
        Ok(Data::Colour(c)) => c.as_image(),
        // After a crash outside any one row: the image without its filters, and the reason.
        Err(Absent::Failed(m)) if m == graph::CRASHED => {
            let plane = src.plane.clone().owned();
            let (sorted, hist, hist_range) = display_stats(&plane.data, 1 << 18);
            let stats = graph::Stats { sorted, hist, hist_range, small: fsb_engine::loader::shrink4(&plane.data, plane.w, plane.h, 1) };
            let errors = on.first().map(|l| (l.id, m)).into_iter().collect();
            return Some(Arrived { ..of(plane, src.info.clone(), [0, 0, src.info.w, src.info.h], 1, stats, errors, None) });
        }
        // The scan is still being read: what has been added up so far, as the rough image.
        Err(Absent::Working) => {
            let t = reading.iter().find_map(|x| x.totals.clone())?;
            let (sorted, hist, hist_range) = display_stats(&t.frame(0).data, 1 << 14);
            let stats = graph::Stats { sorted, hist, hist_range, small: fsb_engine::loader::shrink4(&t.frame(0).data, t.w, t.h, 1) };
            return Some(Arrived { full: false, ..of(t.frame(0), (*t.info).clone(), t.part.rect, t.part.step, stats, Vec::new(), None) });
        }
        _ => return None,
    };
    // A version of a comparison is an image with its statistics. Each image carries its own
    // size and pixel size, and which part of itself it is.
    let side = |s: Option<Shown>| {
        let s = s?;
        let (Ok(Data::Image(i)), Some(_)) = (&s.data, &s.stats) else { return None };
        Some(Came { info: (*i.info).clone(), shown: s })
    };
    let compare = sent.probe.clone().and_then(|probe| {
        let more = [third, fourth].into_iter().take(probe.more.len()).map(|s| Some(side(s)?)).collect::<Option<Vec<Came>>>()?;
        Some((probe, [Some(side(before)?), Some(side(after)?), side(residual)], more.into_iter().map(Some).collect()))
    });
    let errors = on.iter().filter(|l| !l.filter.slow()).filter_map(|l| state(l)?.error.clone().map(|m| (l.id, m))).chain(other_errors).collect();
    Some(Arrived { ..of(i.frame(0), (*i.info).clone(), i.part.rect, i.part.step, lead.stats?, errors, compare) })
}

/// Rotationally averaged power spectrum of a row's input.
pub(crate) struct Profile {
    /// Identifies the input it was made from.
    pub key: u64,
    /// Spatial frequency, cycles per pixel.
    pub freq: Vec<f32>,
    /// log10 of the mean power.
    pub power: Vec<f32>,
}

/// The radial FFTs worked out last, newest first, and whether one is being worked out. Several
/// are kept so that rows open at once, each with its plot, don't keep replacing each other's.
#[derive(Default)]
pub(super) struct Profiles {
    latest: Mutex<Vec<Arc<Profile>>>,
    busy: AtomicBool,
}

/// How many radial FFTs are kept.
const PROFILES_KEPT: usize = 8;

/// The file on screen, as the engine reads it: each channel known by the key the file's recipe
/// knows it by, the frame the window holds handed over as it is, and anything else of the file
/// read from it.
#[allow(clippy::too_many_arguments)]
fn on_screen(file: &FileId, keys: &[String], extras: &[(OutputDef, Shape)], convergence: Option<f64>, mask: MaskSettings, src: &Source, siblings: &[Arc<Source>], seconds: &[(FileId, Vec<(OutputDef, Shape)>)], scan: Option<usize>) -> Arc<dyn Files> {
    let mut disk = OnDisk::new();
    if let Some(mrad) = convergence {
        disk.set_convergence(&file.path, mrad);
    }
    if mask.key() != 0 {
        disk.set_mask(&file.path, mask);
    }
    tell_channels(&mut disk, file, keys, extras, src, siblings, scan);
    for (f, outs) in seconds {
        disk.tell(f, outs.clone());
    }
    // The rough picture of a scan is no image of the file's.
    for s in std::iter::once(src).chain(siblings.iter().map(|s| &**s)).filter(|s| Some(s.id.1) != scan) {
        if let Some(key) = keys.get(s.id.1) {
            disk.hold(file, key, s.id.2, &s.plane);
        }
    }
    Arc::new(disk)
}

/// What a file's scan is told as: from `extras` once the file has said what it holds, until then
/// a 4D scan nothing more is known of.
pub(super) fn scan_told(key: &str, extras: &[(OutputDef, Shape)]) -> (OutputDef, Shape) {
    let known = extras.iter().find(|e| e.0.key == key).cloned();
    known.unwrap_or_else(|| (OutputDef { key: key.to_string(), name: key.to_string(), kind: DataKind::FourD }, Shape::Unknown(DataKind::FourD)))
}

/// Tells `disk` what each channel of the file is: the one on screen and each of `siblings` (the
/// file's other channels the window holds) from what is known of it, any other like the one on
/// screen. After them, the file's other outputs, `extras`: its 4D scan and spectrum images. The
/// channel `scan` is the rough picture of the file's scan: it is told as the scan.
fn tell_channels(disk: &mut OnDisk, file: &FileId, keys: &[String], extras: &[(OutputDef, Shape)], src: &Source, siblings: &[Arc<Source>], scan: Option<usize>) {
    let known: Vec<Option<(ImageInfo, usize)>> = (0..keys.len())
        .map(|ch| {
            let own = if ch == src.id.1 { Some(src) } else { siblings.iter().map(|s| &**s).find(|s| s.id.1 == ch) };
            own.map(|s| (s.info.clone(), s.frames))
        })
        .collect();
    disk.tell_each(file, keys, &known, &src.info, src.frames);
    disk.tell_also(file, extras);
    if let Some(key) = scan.and_then(|c| keys.get(c)) {
        disk.tell_as(file, key, scan_told(key, extras));
    }
}

impl LayerPanel {

    /// What an asking about this image is made from now, besides the recipe's graph.
    fn asked_of(&self, r: &Recipe, src: &Arc<Source>, keys: usize) -> AskedOf {
        AskedOf { stamp: r.stamp(), src: src.clone(), keys, siblings: self.link.siblings.clone(), seconds: self.book.seconds.version, view_set: self.book.view_set, edit: self.pick.edit, comp: self.pick.comp }
    }

    /// What to ask about this image, or None if its channel has no list.
    pub(super) fn asking(&self, src: &Arc<Source>) -> Option<Arc<Asking>> {
        let k = (src.id.0, src.id.1);
        let r = self.book.recipes.get(&k.0)?;
        let keys = self.channel_keys(k.0);
        let last = self.link.asking.borrow().clone();
        // The Original row selected on a list that starts at a box, a scan or a spectrum image
        // asks for that start.
        let start_selected = |apart: bool, data: bool| self.pick.original && (apart || data);
        let of = self.asked_of(r, src, keys.len());
        if let Some(a) = last.as_ref().filter(|a| a.of == of && a.lead_start == start_selected(a.start_apart, a.start_data)) {
            return Some(a.clone());
        }
        let points = self.points(k)?;
        let own = self.channel_out(k).unwrap_or_else(|| OutRef::new(BoxId(0), ""));
        let has_start = self.end(k).is_some_and(|(r, end)| r.graph().route(end).start.is_some());
        let start_apart = has_start && points[0] != own;
        // The graph is copied when the recipe has changed, not when only the image has.
        let base = last.filter(|a| a.of.stamp == r.stamp()).map_or_else(|| Arc::new(r.graph().clone()), |a| a.base.clone());
        // A convergence angle typed for the scan makes everything from it afresh, as a pixel size set
        // by hand does for an image: the file is not read again.
        let typed = self.book.convergence.get(&src.path).copied();
        // So does a change to the scan's mask.
        let mask = self.book.masks.get(&src.path).copied().unwrap_or_default();
        let file = FileId { key: k.0, path: src.path.clone(), version: src.version ^ typed.map_or(0, |m| m.to_bits().rotate_left(13) | 1) ^ mask.key().rotate_left(29) };
        let extras: Vec<(OutputDef, Shape)> = self.book.seconds.extras(k.0).iter().cloned().map(|(d, mut s)| {
            if let (Shape::FourD { convergence, .. }, Some(m)) = (&mut s, typed) {
                *convergence = Some(m);
            }
            (d, s)
        }).collect();
        let files = on_screen(&file, keys, &extras, typed, mask, src, &self.link.siblings, &self.book.seconds.told(&base), self.scan_channel(k.0));
        let data_kind = |o: &OutRef| base.kind_at(o, &*files, Some(&file)).filter(|kind| matches!(kind, DataKind::FourD | DataKind::SpectrumImage));
        let start_data = has_start && data_kind(&points[0]).is_some();
        let lead_start = has_start && start_selected(start_apart, start_data);
        // A scan or a spectrum image is not a picture: the view's own picture of it is asked for.
        let lead = if lead_start { &points[0] } else { &points[points.len() - 1] };
        let (graph, view_out) = match data_kind(lead) {
            Some(kind) => self.with_view(k.0, &base, lead, kind, &*files, &file),
            None => (base.clone(), None),
        };
        let a = Arc::new(Asking { of, base, graph, view_out, files, file, points, own, start_apart, lead_start, start_data, has_start, plain: OnceCell::new(), whole: OnceCell::new(), shapes: OnceCell::new(), viewer: OnceCell::new() });
        *self.link.asking.borrow_mut() = Some(a.clone());
        Some(a)
    }

    /// The graph the engine is sent when the picture is of `lead`, a 4D scan or a spectrum image
    /// by itself: the file's own with a box added that reads `lead` and makes the view's picture
    /// of it: a virtual detector as set on the scan by itself (Sum until set), an energy window on
    /// every channel. The box has a number of its own for each file and is in no file's graph.
    fn with_view(&self, file_key: u64, base: &Arc<Graph>, lead: &OutRef, kind: DataKind, files: &dyn Files, file: &FileId) -> (Arc<Graph>, Option<OutRef>) {
        let none = || (base.clone(), None);
        let Some(def) = self.boxes.defs.iter().find(|d| d.image_of() == Some(kind)).cloned() else { return none() };
        let Some(input) = super::recipes::takes_in(&def) else { return none() };
        let shape = base.shapes(files, Some(file)).into_iter().find(|s| s.0 == *lead).map(|s| s.2);
        let mut feeds = vec![Vec::new(); def.inputs().len()];
        if let (Some(shape), Some(at)) = (shape, def.inputs().iter().position(|i| i.key == input.key)) {
            feeds[at] = vec![Feed { shape, v: Vec::new() }];
        }
        let mut v: Vec<_> = def.params(&feeds).into_iter().map(|p| p.default).collect();
        if let Some(set) = self.book.view_dets.get(&file_key).filter(|s| kind == DataKind::FourD && s.len() == v.len()) {
            v = set.clone();
        }
        let mut node = Node::new(What::Box(def.clone()), v);
        node.id = *self.link.view_boxes.borrow_mut().entry((file_key, kind == DataKind::FourD)).or_insert_with(BoxId::fresh);
        let out = OutRef { node: node.id, output: def.leaves_by(&node.v) };
        let mut g = (**base).clone();
        g.add(node);
        if g.connect(lead.clone(), kind, InRef { node: out.node, input: input.key }).is_err() {
            return none();
        }
        (Arc::new(g), Some(out))
    }

    /// The key of the background video run of a channel's list, for the image on screen if it
    /// is of that channel ([`Asking::whole`]).
    pub(super) fn whole_key(&self, k: (u64, usize)) -> Option<u64> {
        let src = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == k)?;
        Some(self.asking(src)?.whole())
    }

    /// The background video run of this image's list: the list's end on each of its frames (as
    /// many as the end will have, else `frames`), with the frames the window holds of the channel
    /// on screen (`series`) handed over and the file's other channels read from it a batch at a
    /// time, the batches counted in the run's memory.
    pub(super) fn video_job(&self, src: &Arc<Source>, series: Arc<Vec<f32>>, frames: usize) -> Option<VideoJob> {
        let a = self.asking(src)?;
        let keys = self.channel_keys(src.id.0);
        let mut disk = OnDisk::new().reading_ahead();
        let scan = self.scan_channel(src.id.0);
        tell_channels(&mut disk, &a.file, keys, self.book.seconds.extras(src.id.0), src, &self.link.siblings, scan);
        for (f, outs) in self.book.seconds.told(&a.graph) {
            disk.tell(&f, outs);
        }
        if scan != Some(src.id.1) {
            disk.hold_series(&a.file, keys.get(src.id.1)?, src.plane.w, src.plane.h, series);
        }
        let out = a.points.last()?.clone();
        let frames = a.shapes().iter().find(|s| s.0 == out).and_then(|s| if let Shape::Image { frames, .. } = &s.2 { Some(*frames) } else { None }).unwrap_or(frames);
        Some(VideoJob { graph: a.graph.clone(), files: Arc::new(disk), file: a.file.clone(), out, frames })
    }

    /// Asks the engine for this image's list and, with a comparison on, its two points and their
    /// difference. `settled`: the settings have stopped changing, so the full-size result can
    /// start at once. Gives what identifies the request without its comparison; None, and
    /// nothing is asked, if the channel has no list.
    pub(super) fn ask(&mut self, src: &Arc<Source>, settled: bool, probe: Option<Probe>) -> Option<u64> {
        let a = self.asking(src)?;
        let content = self.engine.submit(a.request(self.link.view, settled, probe.as_ref()));
        self.ask_small(&a);
        // The comparison is not part of what identifies the rows.
        let plain = a.plain();
        self.link.sent.retain(|s| s.content != content);
        self.link.sent.insert(0, Arc::new(Sent { content, plain, src: src.clone(), rows: self.rows((src.id.0, src.id.1)), probe, data_of: a.view_data() }));
        self.link.sent.truncate(SENT_KEPT);
        Some(plain)
    }

    /// Asks the engine, apart from the picture, for the small pictures the canvas wants; for none
    /// when it was not drawn last frame or a file is being passed.
    pub(super) fn ask_small(&mut self, a: &Asking) {
        let small = if self.link.small_on { self.small_wanted(a) } else { Vec::new() };
        if small.is_empty() {
            self.stop_small();
            return;
        }
        self.link.small_for = Some((a.of.src.id.0, a.of.src.version));
        self.engine.submit_small(fsb_engine::graph::SmallRequest { graph: a.graph.clone(), files: a.files.clone(), following: Some(a.file.clone()), small });
    }

    /// Stops the small pictures, if any are being asked for.
    pub(super) fn stop_small(&mut self) {
        if self.link.small_for.take().is_some() {
            self.engine.stop_small();
        }
    }

    /// The small pictures made so far for the file they were asked for, if there are more than at
    /// the last call.
    pub(super) fn answer_small(&self) -> Option<(u64, Vec<(OutRef, u64, Image)>)> {
        let made = self.engine.poll_small()?;
        Some((self.link.small_for?.0, made))
    }

    /// As [`LayerPanel::answer_small`], for the outputs that are colour pictures.
    pub(super) fn answer_small_colour(&self) -> Option<(u64, Vec<(OutRef, u64, Arc<graph::Rgba>)>)> {
        let made = self.engine.poll_small_colour()?;
        Some((self.link.small_for?.0, made))
    }

    /// The small pictures the canvas shows for the image on screen: one for each box that is drawn
    /// with its picture, of the output it leaves by (a file's box: each channel with a wire, and the
    /// one on screen). All of them, in view or not, so that panning changes nothing asked. Places
    /// and sizes are the recipe's as it is now, which `Asking` does not follow.
    pub(super) fn small_wanted(&self, a: &Asking) -> Vec<(OutRef, usize, u32)> {
        let Some(g) = self.book.recipes.get(&a.of.src.id.0).map(|r| r.graph()) else { return Vec::new() };
        let shapes = a.shapes();
        let mut wanted = Vec::new();
        for n in g.nodes().iter().filter(|n| n.size != 0) {
            let outs: Vec<OutRef> = if matches!(n.what, What::File(_)) {
                // A scan or a spectrum image has no small picture: the box that reads it has.
                let mut wired: Vec<OutRef> = shapes.iter().map(|s| &s.0).filter(|o| o.node == n.id && o.output != REMOVED && !self.is_extra(a.of.src.id.0, o) && g.wires().iter().any(|w| w.from == **o)).cloned().collect();
                if a.own.node == n.id && !wired.contains(&a.own) && !self.is_extra(a.of.src.id.0, &a.own) {
                    wired.push(a.own.clone());
                }
                wired
            } else {
                super::graph_face::leaves_by(g, &shapes, n.id).into_iter().collect()
            };
            wanted.extend(outs.into_iter().map(|o| (o, a.of.src.id.2, SMALL_PX)));
        }
        // What is wired into an opened box with a range for each wire (a Mix) has a histogram, so
        // a small picture even where its own box is drawn as a title only.
        for n in g.nodes().iter().filter(|n| n.size == super::OPEN) {
            let What::Box(def) = &n.what else { continue };
            for input in def.inputs().iter().filter(|i| !i.per_wire.is_empty()) {
                for w in g.wires_into(fsb_engine::graph::InRef { node: n.id, input: input.key }) {
                    if !wanted.iter().any(|x| x.0 == w.from) {
                        wanted.push((w.from.clone(), a.of.src.id.2, SMALL_PX));
                    }
                }
            }
        }
        wanted
    }

    /// The names the full results of these outputs have right now, for the image on screen: a
    /// small picture of another name is out of date.
    pub(super) fn names_now(&self, src: &Arc<Source>, outs: &[OutRef]) -> Vec<u64> {
        match self.asking(src) {
            Some(a) => self.engine.names_of(&a.graph, &a.files, Some(&a.file), outs, src.id.2),
            None => vec![0; outs.len()],
        }
    }

    /// As [`LayerPanel::answer`], and with it, when the list's result is not a picture (a box that
    /// has not been run, one that failed, a scan), what the request is identified by: there is
    /// nothing more to wait for. And, when the list's result is curves (a spectrum, a profile),
    /// the file they are of and the curves.
    pub(super) fn answered_by_engine(&self) -> Option<(Option<Arrived>, Option<u64>, Option<(u64, Arc<Curves>)>)> {
        let r = self.engine.poll()?;
        let sent = self.link.sent.iter().find(|s| s.content == r.content)?;
        let plain = sent.plain;
        let absent = (!r.shown.is_empty() && !r.shown.iter().any(|s| s.picture == 0 && s.ask == 0)) || r.shown.iter().any(|s| s.picture == 0 && s.ask == 0 && (matches!(&s.data, Err(a) if *a != Absent::Working) || matches!(&s.data, Ok(Data::FourD(_) | Data::Spectrum(_)))));
        let plot = r.shown.iter().find(|s| s.picture == 0 && s.ask == 0).and_then(|s| match &s.data {
            Ok(Data::Spectrum(c)) => Some((sent.src.id.0, c.clone())),
            _ => None,
        });
        let got = arrived(sent, r);
        let nothing = got.is_none() && absent;
        Some((got, nothing.then_some(plain), plot))
    }

    /// The key a full-size result of this image's list carries right now, counting how far its
    /// slow rows have got.
    pub(super) fn result_key(&self, src: &Arc<Source>) -> Option<u64> {
        let a = self.asking(src)?;
        Some(self.engine.name_of(&a.graph, &a.files, Some(&a.file), a.picture(), src.id.2))
    }

    /// What the shown file has besides its image channels: a 4D file's scan and its spectrum
    /// images, as the engine knows them, for a save to start from.
    pub(crate) fn scan_outputs(&self) -> Vec<(fsb_engine::graph::OutputDef, graph::Shape)> {
        let Some(a) = self.source.as_ref().and_then(|s| self.asking(s)) else { return Vec::new() };
        a.files.outputs(&a.file).into_iter().filter(|o| o.0.kind != graph::DataKind::Image).collect()
    }

    /// Those of `outs` that the engine holds at full size, for the frame on screen, each with
    /// its pixels: a save of one of them writes what is held.
    pub(crate) fn held_outputs(&self, graph: &Arc<Graph>, outs: &[OutRef]) -> Vec<(OutRef, Arc<Vec<f32>>)> {
        let Some((src, a)) = self.source.as_ref().and_then(|s| self.asking(s).map(|a| (s, a))) else { return Vec::new() };
        let names = self.engine.names_of(graph, &a.files, Some(&a.file), outs, src.id.2);
        outs.iter()
            .zip(names)
            .filter_map(|(o, name)| match self.engine.kept(name)? {
                Data::Image(i) if i.frames == 1 && i.part == graph::Part::whole(i.info.w, i.info.h, 1) && (i.w, i.h) == (i.info.w, i.info.h) => Some((o.clone(), i.data.to_arc())),
                _ => None,
            })
            .collect()
    }

    /// How far each file box's 4D scan is binned, for those the engine holds binned: the pattern
    /// pixels in each direction that one of its pixels stands for.
    pub(crate) fn scan_bins(&self, shapes: &[(OutRef, OutputDef, Shape)]) -> Vec<(BoxId, usize)> {
        let Some((src, a)) = self.source.as_ref().and_then(|s| self.asking(s).map(|a| (s, a))) else { return Vec::new() };
        let outs: Vec<OutRef> = shapes.iter().filter(|s| s.1.kind == graph::DataKind::FourD && a.graph.node(s.0.node).is_some_and(|n| matches!(n.what, What::File(_)))).map(|s| s.0.clone()).collect();
        if outs.is_empty() {
            return Vec::new();
        }
        let names = self.engine.names_of(&a.graph, &a.files, Some(&a.file), &outs, src.id.2);
        outs.iter().zip(names).filter_map(|(o, name)| match self.engine.kept(name)? {
            Data::FourD(s) if s.held.bin > 1 => Some((o.node, s.held.bin)),
            _ => None,
        }).collect()
    }

    /// The image at a point of the list, if the engine still keeps it: the file's own at 0.
    fn held(&self, src: &Source, at: usize, key: u64) -> Option<Plane> {
        if at == 0 {
            return Some(src.plane.clone());
        }
        match self.engine.kept(key)? {
            Data::Image(i) => Some(i.frame(0)),
            _ => None,
        }
    }

    /// A row's input and, if it has been worked out at full size, its output. None if the row is
    /// switched off or its input isn't there yet.
    pub(crate) fn layer_planes(&self, src: &Arc<Source>, layer: u64) -> Option<(Plane, Option<Plane>)> {
        let a = self.asking(src)?;
        let i = a.row(layer)?;
        let keys = self.engine.names_of(&a.graph, &a.files, Some(&a.file), &a.points[i..i + 2], src.id.2);
        let input = self.held(src, i, keys[0])?;
        Some((input, self.held(src, i + 1, keys[1])))
    }

    /// The radial FFT of a row's input, for its plot. Gives the one for that input if it is kept,
    /// else the latest one straight away while the new one is worked out in the background.
    pub(super) fn profile_for(&self, src: &Arc<Source>, layer: u64) -> Option<Arc<Profile>> {
        // A row of the list has its input among the list's points; any other box reads what is wired
        // into it.
        let Some((a, input, i)) = self.asking(src).and_then(|a| match a.row(layer) {
            Some(i) => Some((a.clone(), a.points[i].clone(), i)),
            None => a.input_of(layer).map(|o| (a.clone(), o.clone(), usize::from(!a.is_own(&o)))),
        }) else {
            return self.last_profile();
        };
        let key = self.engine.name_of(&a.graph, &a.files, Some(&a.file), &input, src.id.2);
        let found = self.link.profiles.latest.lock().unwrap().iter().find(|p| p.key == key).cloned();
        let have = found.clone().or_else(|| self.last_profile());
        if found.is_none() {
            if let Some(plane) = self.held(src, i, key) {
                if !self.link.profiles.busy.swap(true, Ordering::AcqRel) {
                    let (profiles, woken) = (self.link.profiles.clone(), self.engine.waker());
                    self.engine.spawn(move || {
                        let (freq, power) = fsb_engine::filters::spectral::radial_power(&plane.data, plane.w, plane.h);
                        let mut kept = profiles.latest.lock().unwrap();
                        kept.insert(0, Arc::new(Profile { key, freq, power }));
                        kept.truncate(PROFILES_KEPT);
                        drop(kept);
                        profiles.busy.store(false, Ordering::Release);
                        woken();
                    });
                }
            }
        }
        have
    }

    /// The radial FFT most recently worked out.
    pub(super) fn last_profile(&self) -> Option<Arc<Profile>> {
        self.link.profiles.latest.lock().unwrap().first().cloned()
    }

    /// Stop the slow rows running on any frame of this file's channel. Their latest results stay
    /// in use if the rows come back.
    pub(super) fn stop_slow_of(&self, k: (u64, usize)) {
        if let Some(key) = self.channel_keys(k.0).get(k.1) {
            self.engine.stop_runs_of(k.0, key);
        }
    }
}

