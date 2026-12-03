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

use fsb_engine::graph::{self, Absent, Asked, BoxId, Curves, Data, FileId, Files, Graph, Image, OnDisk, OnScreen, OutRef, OutputDef, Picture, REMOVED, Request, Results, Shape, Shown, What};
use fsb_engine::contrast::display_stats;
use fsb_engine::layers::video::VideoJob;
use fsb_engine::layers::{self, ImageInfo, Plane};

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
    /// The recipe's stamp, the image and how many channel keys its file had when this was made.
    stamp: u64,
    src: Arc<Source>,
    keys: usize,
    /// The file's other channels the window held ([`LayerPanel::siblings`]).
    siblings: Vec<Arc<Source>>,
    pub(super) graph: Arc<Graph>,
    pub(super) files: Arc<dyn Files>,
    pub(super) file: FileId,
    /// What was known of the graph's second files when this was made ([`super::second::Seconds`]).
    seconds: u64,
    /// The image after each switched-on row of the list on screen, where it starts first.
    pub(super) points: Vec<OutRef>,
    /// The file's own image of the channel on screen: the file box's output of that channel.
    own: OutRef,
    /// Whether the list starts somewhere, and it is not at the file's own image: at the output of
    /// a box that joins. With nothing wired in, the list has no start.
    pub(super) start_apart: bool,
    /// The list's start is what the picture shows (it is selected, and is not the file's own).
    pub(super) lead_start: bool,
    /// The list's start is the file's scan or a spectrum image, which is not a picture.
    start_extra: bool,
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
    /// The box whose tool is out beside the picture ([`LayerPanel::edit`]).
    edit: Option<u64>,
    /// The box that finds components and the one of them shown ([`LayerPanel::comp`]).
    comp: (BoxId, usize),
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

    /// The view the picture area is in: from what the picture shows ([`Asking::lead`]).
    pub(super) fn viewer(&self) -> Viewer {
        self.viewer.get_or_init(|| Viewer::of(self.lead(), &self.graph, &self.shapes())).clone()
    }

    /// The scan or spectrum image the picture area draws its own pane for: the one the picture is
    /// of, or the scan the box being edited reads when the picture is of something else.
    pub(super) fn view_data(&self) -> Option<OutRef> {
        if let Some(d) = self.viewer().data() {
            return Some(d.clone());
        }
        let from = self.input_of(self.edit?)?;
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
        let frame = if self.comp.0 == tool { self.comp.1 } else { 0 }.min(count.saturating_sub(1));
        Some(Comps { tool, maps, patterns, count, frame })
    }

    /// A request for what the picture shows and, with `probe`, the image at the list's two points
    /// and their difference. When the picture is of a 4D scan or a spectrum image, a second
    /// picture asks for that scan or spectrum image itself, for the view.
    fn request(&self, on_screen: Option<OnScreen>, settled: bool, probe: Option<&Probe>) -> Request {
        let mut asks = vec![Asked::Output(self.lead().clone())];
        if let Some(p) = probe {
            asks.extend([Asked::Output(p.before.clone()), Asked::Output(p.after.clone()), Asked::Difference(p.before.clone(), p.after.clone())]);
            // A third and a fourth side by side come after the difference.
            asks.extend(p.more.iter().map(|o| Asked::Output(o.clone())));
        }
        // The picture shows the component picked when it is a series of them.
        let comps = self.comps();
        let lead = self.lead();
        let frame = comps.as_ref().filter(|c| *lead == c.maps || *lead == c.patterns).map_or(self.src.id.2, |c| c.frame);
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
        Shows::new((self.src.id.0, self.src.id.1), self.own.clone(), end, self.graph.clone(), self.shapes())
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
fn on_screen(file: &FileId, keys: &[String], extras: &[(OutputDef, Shape)], convergence: Option<f64>, src: &Source, siblings: &[Arc<Source>], seconds: &[(FileId, Vec<(OutputDef, Shape)>)]) -> Arc<dyn Files> {
    let mut disk = OnDisk::new();
    if let Some(mrad) = convergence {
        disk.set_convergence(&file.path, mrad);
    }
    tell_channels(&mut disk, file, keys, extras, src, siblings);
    for (f, outs) in seconds {
        disk.tell(f, outs.clone());
    }
    for s in std::iter::once(src).chain(siblings.iter().map(|s| &**s)) {
        if let Some(key) = keys.get(s.id.1) {
            disk.hold(file, key, s.id.2, &s.plane);
        }
    }
    Arc::new(disk)
}

/// Tells `disk` what each channel of the file is: the one on screen and each of `siblings` (the
/// file's other channels the window holds) from what is known of it, any other like the one on
/// screen. After them, the file's other outputs, `extras`: its 4D scan and spectrum images.
fn tell_channels(disk: &mut OnDisk, file: &FileId, keys: &[String], extras: &[(OutputDef, Shape)], src: &Source, siblings: &[Arc<Source>]) {
    let known: Vec<Option<(ImageInfo, usize)>> = (0..keys.len())
        .map(|ch| {
            let own = if ch == src.id.1 { Some(src) } else { siblings.iter().map(|s| &**s).find(|s| s.id.1 == ch) };
            own.map(|s| (s.info.clone(), s.frames))
        })
        .collect();
    disk.tell_each(file, keys, &known, &src.info, src.frames);
    disk.tell_also(file, extras);
}

impl LayerPanel {
    /// The file's other channels the loader holds now. One that is the same as before is kept as
    /// it was, so that nothing asked is made again for it.
    pub(super) fn set_siblings(&mut self, now: Vec<Arc<Source>>) {
        let same = |o: &Arc<Source>, n: &Arc<Source>| o.id == n.id && o.version == n.version && o.plane.data.same(&n.plane.data);
        let kept: Vec<Arc<Source>> = now.into_iter().map(|n| self.siblings.iter().find(|o| same(o, &n)).cloned().unwrap_or(n)).collect();
        if kept.len() != self.siblings.len() || kept.iter().zip(&self.siblings).any(|(a, b)| !Arc::ptr_eq(a, b)) {
            self.siblings = kept;
            self.dirty = true;
        }
    }

    /// What to ask about this image, or None if its channel has no list.
    pub(super) fn asking(&self, src: &Arc<Source>) -> Option<Arc<Asking>> {
        let k = (src.id.0, src.id.1);
        let r = self.recipes.get(&k.0)?;
        let keys = self.channel_keys(k.0);
        let last = self.asking.borrow().clone();
        // The Original row selected on a list that starts at a box asks for that start.
        let start_selected = |apart: bool| self.original && apart;
        if let Some(a) = last.as_ref().filter(|a| a.edit == self.edit && a.stamp == r.stamp() && Arc::ptr_eq(&a.src, src) && a.keys == keys.len() && a.comp == self.comp && a.seconds == self.seconds.version && a.siblings.len() == self.siblings.len() && a.siblings.iter().zip(&self.siblings).all(|(x, y)| Arc::ptr_eq(x, y)) && a.lead_start == (start_selected(a.start_apart) && !a.start_extra)) {
            return Some(a.clone());
        }
        let points = self.points(k)?;
        let own = self.channel_out(k).unwrap_or_else(|| OutRef::new(BoxId(0), ""));
        let has_start = self.end(k).is_some_and(|(r, end)| r.graph().route(end).start.is_some());
        let start_apart = has_start && points[0] != own;
        // The graph is copied when the recipe has changed, not when only the image has.
        let graph = last.filter(|a| a.stamp == r.stamp()).map_or_else(|| Arc::new(r.graph().clone()), |a| a.graph.clone());
        // A convergence angle typed for the scan makes everything from it afresh, as a pixel size set
        // by hand does for an image: the file is not read again.
        let typed = self.convergence.get(&src.path).copied();
        let file = FileId { key: k.0, path: src.path.clone(), version: src.version ^ typed.map_or(0, |m| m.to_bits().rotate_left(13) | 1) };
        let extras: Vec<(OutputDef, Shape)> = self.seconds.extras(k.0).iter().cloned().map(|(d, mut s)| {
            if let (Shape::FourD { convergence, .. }, Some(m)) = (&mut s, typed) {
                *convergence = Some(m);
            }
            (d, s)
        }).collect();
        let files = on_screen(&file, keys, &extras, typed, src, &self.siblings, &self.seconds.told(&graph));
        // A scan or a spectrum image is not a picture: the list's result is what is shown.
        let start_extra = self.is_extra(k.0, &points[0]);
        let lead_start = start_selected(start_apart) && !start_extra;
        let a = Arc::new(Asking { stamp: r.stamp(), src: src.clone(), keys: keys.len(), siblings: self.siblings.clone(), graph, files, file, seconds: self.seconds.version, points, own, start_apart, lead_start, start_extra, has_start, plain: OnceCell::new(), whole: OnceCell::new(), shapes: OnceCell::new(), viewer: OnceCell::new(), edit: self.edit, comp: self.comp });
        *self.asking.borrow_mut() = Some(a.clone());
        Some(a)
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
        tell_channels(&mut disk, &a.file, keys, self.seconds.extras(src.id.0), src, &self.siblings);
        for (f, outs) in self.seconds.told(&a.graph) {
            disk.tell(&f, outs);
        }
        disk.hold_series(&a.file, keys.get(src.id.1)?, src.plane.w, src.plane.h, series);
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
        let content = self.engine.submit(a.request(self.view, settled, probe.as_ref()));
        self.ask_small(&a);
        // The comparison is not part of what identifies the rows.
        let plain = a.plain();
        self.sent.retain(|s| s.content != content);
        self.sent.insert(0, Arc::new(Sent { content, plain, src: src.clone(), rows: self.rows((src.id.0, src.id.1)), probe, data_of: a.view_data() }));
        self.sent.truncate(SENT_KEPT);
        Some(plain)
    }

    /// Asks the engine, apart from the picture, for the small pictures the canvas wants; for none
    /// when it was not drawn last frame or a file is being passed.
    pub(super) fn ask_small(&mut self, a: &Asking) {
        let small = if self.small_on { self.small_wanted(a) } else { Vec::new() };
        if small.is_empty() {
            self.stop_small();
            return;
        }
        self.small_for = Some((a.src.id.0, a.src.version));
        self.engine.submit_small(fsb_engine::graph::SmallRequest { graph: a.graph.clone(), files: a.files.clone(), following: Some(a.file.clone()), small });
    }

    /// Stops the small pictures, if any are being asked for.
    pub(super) fn stop_small(&mut self) {
        if self.small_for.take().is_some() {
            self.engine.stop_small();
        }
    }

    /// The small pictures made so far for the file they were asked for, if there are more than at
    /// the last call.
    pub(super) fn answer_small(&self) -> Option<(u64, Vec<(OutRef, u64, Image)>)> {
        let made = self.engine.poll_small()?;
        Some((self.small_for?.0, made))
    }

    /// As [`LayerPanel::answer_small`], for the outputs that are colour pictures.
    pub(super) fn answer_small_colour(&self) -> Option<(u64, Vec<(OutRef, u64, Arc<graph::Rgba>)>)> {
        let made = self.engine.poll_small_colour()?;
        Some((self.small_for?.0, made))
    }

    /// The small pictures the canvas shows for the image on screen: one for each box that is drawn
    /// with its picture, of the output it leaves by (a file's box: each channel with a wire, and the
    /// one on screen). All of them, in view or not, so that panning changes nothing asked. Places
    /// and sizes are the recipe's as it is now, which `Asking` does not follow.
    pub(super) fn small_wanted(&self, a: &Asking) -> Vec<(OutRef, usize, u32)> {
        let Some(g) = self.recipes.get(&a.src.id.0).map(|r| r.graph()) else { return Vec::new() };
        let shapes = a.shapes();
        let mut wanted = Vec::new();
        for n in g.nodes().iter().filter(|n| n.size != 0) {
            let outs: Vec<OutRef> = if matches!(n.what, What::File(_)) {
                // A scan or a spectrum image has no small picture: the box that reads it has.
                let mut wired: Vec<OutRef> = shapes.iter().map(|s| &s.0).filter(|o| o.node == n.id && o.output != REMOVED && !self.is_extra(a.src.id.0, o) && g.wires().iter().any(|w| w.from == **o)).cloned().collect();
                if a.own.node == n.id && !wired.contains(&a.own) {
                    wired.push(a.own.clone());
                }
                wired
            } else {
                super::graph_face::leaves_by(g, &shapes, n.id).into_iter().collect()
            };
            wanted.extend(outs.into_iter().map(|o| (o, a.src.id.2, SMALL_PX)));
        }
        // What is wired into an opened box with a range for each wire (a Mix) has a histogram, so
        // a small picture even where its own box is drawn as a title only.
        for n in g.nodes().iter().filter(|n| n.size == super::OPEN) {
            let What::Box(def) = &n.what else { continue };
            for input in def.inputs().iter().filter(|i| !i.per_wire.is_empty()) {
                for w in g.wires_into(fsb_engine::graph::InRef { node: n.id, input: input.key }) {
                    if !wanted.iter().any(|x| x.0 == w.from) {
                        wanted.push((w.from.clone(), a.src.id.2, SMALL_PX));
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

    /// The engine's newest results since the last call, if they answer a request still kept and
    /// its list's result is there.
    #[cfg(test)]
    pub(super) fn answer(&self) -> Option<Arrived> {
        self.answered_by_engine()?.0
    }

    /// As [`LayerPanel::answer`], and with it, when the list's result is not a picture (a box that
    /// has not been run, one that failed, a scan), what the request is identified by: there is
    /// nothing more to wait for. And, when the list's result is curves (a spectrum, a profile),
    /// the file they are of and the curves.
    pub(super) fn answered_by_engine(&self) -> Option<(Option<Arrived>, Option<u64>, Option<(u64, Arc<Curves>)>)> {
        let r = self.engine.poll()?;
        let sent = self.sent.iter().find(|s| s.content == r.content)?;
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
        Some(self.engine.name_of(&a.graph, &a.files, Some(&a.file), a.lead(), src.id.2))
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
    pub(super) fn layer_planes(&self, src: &Arc<Source>, layer: u64) -> Option<(Plane, Option<Plane>)> {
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
        let found = self.profiles.latest.lock().unwrap().iter().find(|p| p.key == key).cloned();
        let have = found.clone().or_else(|| self.last_profile());
        if found.is_none() {
            if let Some(plane) = self.held(src, i, key) {
                if !self.profiles.busy.swap(true, Ordering::AcqRel) {
                    let (profiles, woken) = (self.profiles.clone(), self.engine.waker());
                    self.engine.spawn(move || {
                        let (freq, power) = layers::spectral::radial_power(&plane.data, plane.w, plane.h);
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
        self.profiles.latest.lock().unwrap().first().cloned()
    }

    /// Stop the slow rows running on any frame of this file's channel. Their latest results stay
    /// in use if the rows come back.
    pub(super) fn stop_slow_of(&self, k: (u64, usize)) {
        if let Some(key) = self.channel_keys(k.0).get(k.1) {
            self.engine.stop_runs_of(k.0, key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsb_engine::graph::FileSpec;
    use fsb_engine::layers::video::process_output;
    use fsb_engine::layers::{Layer, Stop, Value};
    use std::time::Duration;

    const W: usize = 64;
    const H: usize = 48;

    fn source(frame: usize) -> Arc<Source> {
        let data: Vec<f32> = (0..W * H).map(|i| ((i % W) as f32 * 0.37).sin() * 40.0 + ((i / W) * (frame + 1)) as f32 + (i % 7) as f32).collect();
        let info = ImageInfo { w: W, h: H, scale: Some(0.1), unit: "nm".into(), channels: vec!["HAADF".into(), "BF".into()], ..Default::default() };
        Arc::new(Source { id: (1, 1, frame), version: 0, info, plane: Plane::new(W, H, data), path: PathBuf::new(), frames: 3 })
    }

    /// The list run as a line of boxes on the image, worked out now, with no engine.
    fn by_list(src: &Source, layers: &[Layer]) -> Vec<f32> {
        let file = FileId { key: 99, path: PathBuf::new(), version: 0 };
        let mut disk = OnDisk::new();
        disk.tell_like(&file, &["image".to_string()], &src.info, 1);
        disk.hold(&file, "image", 0, &src.plane);
        let files: Arc<dyn Files> = Arc::new(disk);
        let (graph, out) = Graph::of_list(FileSpec::Fixed(file), "image", layers);
        let (result, _) = process_output(&Arc::new(graph), &files, None, &out, 0, None, &Stop::never(), false, true).unwrap();
        result.map_or_else(|_| src.plane.data.to_vec(), |i| i.data.to_vec())
    }

    fn pixels(c: &Option<Came>) -> Vec<f32> {
        match &c.as_ref().unwrap().shown.data {
            Ok(Data::Image(i)) => i.frame(0).data.to_vec(),
            _ => panic!("not an image"),
        }
    }

    /// The full-size results of what was last asked.
    fn full(p: &LayerPanel) -> Arrived {
        let t = Instant::now();
        loop {
            if let Some(r) = p.answer().filter(|r| r.full) {
                return r;
            }
            assert!(t.elapsed() < Duration::from_secs(30), "no full result");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn the_request_s_files_hold_each_channel_the_loader_has_and_tell_each_its_own_size() {
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        let src = source(1);
        let names: Vec<String> = ["HAADF", "BF", "DF"].iter().map(|n| n.to_string()).collect();
        p.know_channels(1, &names);
        p.add_row((1, 1), Layer::new(p.reg.get("gaussian").unwrap(), &src.info));
        // The loader holds HAADF, a smaller image; DF it does not hold.
        let info = ImageInfo { w: 16, h: 12, scale: Some(0.4), unit: "nm".into(), channels: names.clone(), channel: 0, ..Default::default() };
        let data: Vec<f32> = (0..16 * 12).map(|i| i as f32 + 0.5).collect();
        let held = Arc::new(Source { id: (1, 0, 1), version: 0, info, plane: Plane::new(16, 12, data.clone()), path: PathBuf::new(), frames: 1 });
        p.set_siblings(vec![held]);
        let a = p.asking(&src).unwrap();
        let size = |key: &str| match a.files.outputs(&a.file).into_iter().find(|o| o.0.key == key).unwrap().1 {
            Shape::Image { info, frames, .. } => (info.w, info.h, info.scale, frames),
            _ => panic!("not an image"),
        };
        assert_eq!(size("HAADF"), (16, 12, Some(0.4), 1));
        assert_eq!(size("BF"), (W, H, Some(0.1), 3));
        assert_eq!(size("DF"), (W, H, Some(0.1), 3), "a channel nothing is known of is like the one on screen");
        // Held, not read: the file has no path.
        assert_eq!(a.files.image(&a.file, "HAADF", 1).unwrap().data.to_vec(), data);
        assert_eq!(a.files.image(&a.file, "BF", 1).unwrap().data.to_vec(), src.plane.data.to_vec());
        assert!(a.files.image(&a.file, "DF", 1).is_err());
        // The same channels held again: the same request is kept.
        let again = Arc::new(Source { ..(*p.siblings[0]).clone() });
        p.set_siblings(vec![again]);
        assert!(Arc::ptr_eq(&a, &p.asking(&src).unwrap()));
    }

    #[test]
    fn a_scan_and_a_spectrum_image_are_listed_after_the_channels_and_picking_one_gives_it_its_first_row_once() {
        use fsb_engine::graph::DataKind;
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        let src = source(0);
        let k = (src.id.0, src.id.1);
        let names = src.info.channels.clone();
        p.know_channels(k.0, &names);
        p.begin_list(k);
        p.source = Some(src.clone());
        let extra = |key: &str, name: &str, kind| (OutputDef { key: key.into(), name: name.into(), kind }, Shape::Unknown(kind));
        assert!(!p.pick_output(k, "4D scan", &names), "not known to be there");
        p.seconds.know_extras(k.0, vec![extra("4D scan", "4D scan", DataKind::FourD), extra("EELS low-loss", "EELS low-loss (-5–27 eV)", DataKind::SpectrumImage), extra("EELS core-loss", "EELS core-loss (400–432 eV)", DataKind::SpectrumImage)]);
        assert_eq!(p.extra_outputs(k.0).iter().map(|e| e.1.as_str()).collect::<Vec<_>>(), ["4D scan", "EELS low-loss (-5–27 eV)", "EELS core-loss (400–432 eV)"]);
        let a = p.asking(&src).unwrap();
        let keys: Vec<String> = a.files.outputs(&a.file).into_iter().map(|o| o.0.key).collect();
        assert_eq!(keys, ["HAADF", "BF", "4D scan", "EELS low-loss", "EELS core-loss"], "the request's file has every output, the images first");
        assert!(matches!(p.viewer(), Viewer::Image));
        assert!(p.lit_output(k).is_none() && p.start_output_name(k).is_none());
        // The scan: given a virtual detector, selected and shown, as the program's own change.
        assert!(p.pick_output(k, "4D scan", &names));
        assert_eq!(p.take_first_rows(), vec![k.0]);
        let detector = |p: &LayerPanel| p.recipe(k.0).unwrap().graph().nodes().iter().filter(|n| matches!(&n.what, What::Box(d) if d.first_row_of() == Some(DataKind::FourD))).map(|n| n.id).collect::<Vec<_>>();
        let rows = detector(&p);
        assert_eq!(rows.len(), 1);
        assert_eq!(p.selection(), vec![rows[0].0]);
        assert_eq!(p.lit_output(k).as_deref(), Some("4D scan"));
        assert_eq!(p.start_output_name(k).as_deref(), Some("4D scan"));
        assert!(p.lit_channel(k).is_none() && p.on_data(k.0));
        let a = p.asking(&src).unwrap();
        let scan = OutRef::new(p.recipe(k.0).unwrap().graph().node(rows[0]).map(|_| a.points[0].node).unwrap(), "4D scan");
        assert_eq!(a.viewer(), Viewer::FourD { scan: scan.clone(), tool: Some(rows[0]) });
        // The picture is the detector's image, and the scan is asked for beside it, for the view.
        let pictures = a.request(None, false, None).pictures;
        assert_eq!(pictures.len(), 2);
        assert!(matches!(&pictures[0].asks[0], Asked::Output(o) if o.node == rows[0]));
        assert!(matches!(&pictures[1].asks[0], Asked::Output(o) if *o == scan));
        // Picking it again adds nothing; the Original row, the scan, is not asked for as the picture.
        assert!(p.pick_output(k, "4D scan", &names));
        assert!(p.take_first_rows().is_empty() && detector(&p) == rows);
        p.original = true;
        assert!(matches!(&p.asking(&src).unwrap().request(None, false, None).pictures[0].asks[0], Asked::Output(o) if o.node == rows[0]));
        p.original = false;
        // The spectrum image: an energy window, and the spectrum view.
        assert!(p.pick_output(k, "EELS low-loss", &names));
        assert_eq!(p.take_first_rows(), vec![k.0]);
        assert!(matches!(p.viewer(), Viewer::Spectrum { tool: Some(_), .. }));
        assert_eq!(p.lit_output(k).as_deref(), Some("EELS low-loss"));
        // A channel picked takes the picture back to the image.
        p.picked_channel(k.0);
        assert!(matches!(p.viewer(), Viewer::Image) && !p.on_data(k.0));
        assert!(p.lit_output(k).is_none());
    }

    #[test]
    fn the_scan_s_pane_follows_the_box_that_reads_it_and_a_convergence_typed_makes_the_scan_afresh() {
        use fsb_engine::graph::DataKind;
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        let src = source(0);
        let k = (src.id.0, src.id.1);
        let names = src.info.channels.clone();
        p.know_channels(k.0, &names);
        p.begin_list(k);
        p.source = Some(src.clone());
        let scan_shape = Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: None, det_step: None, convergence: None, kv: None, quad: false };
        p.seconds.know_extras(k.0, vec![(OutputDef { key: "4D scan".into(), name: "4D scan".into(), kind: DataKind::FourD }, scan_shape)]);
        assert!(p.scan_view().is_none() && p.scan_now().is_none());
        assert!(p.pick_output(k, "4D scan", &names));
        let detector = p.recipe(k.0).unwrap().graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.first_row_of() == Some(DataKind::FourD))).map(|n| n.id).unwrap();
        // The pane is of the scan the picture leads back to, and the detector in hand is the one that makes it.
        let view = p.scan_view().unwrap();
        assert_eq!(view.tool, Some(detector));
        assert_eq!(p.detectors_of(k.0, &view.scan).len(), 1);
        let (id, params) = p.detector_in_hand(k.0, &view).unwrap();
        assert_eq!(id, detector);
        assert_eq!(fsb_engine::fourd::boxes::VirtualDetector::choice(&params), 0);
        assert_eq!(p.scan_dims(), Some([8, 8]));
        // The detector is selected: its settings bar is the virtual detector's own.
        assert_eq!(p.bar_box(), Some((k.0, detector)));
        // Its changes are steps of the whole graph's history, though the file is not a graph.
        assert!(!p.is_graph(k.0) && p.graph_history(k.0));
        // A convergence typed is the scan's, and the picture is asked for again.
        p.set_convergence(21.5);
        let a = p.asking(&src).unwrap();
        let conv = |a: &Asking| a.shapes().iter().find_map(|s| if let Shape::FourD { convergence, .. } = &s.2 { *convergence } else { None });
        assert_eq!(conv(&a), Some(21.5));
        assert_ne!(a.file.version, src.version);
        assert!(p.dirty);
    }

    #[test]
    fn a_scan_still_being_read_shows_what_has_been_added_up_so_far_as_the_rough_picture() {
        use fsb_engine::graph::{Part, Reading, Values};
        use std::sync::Arc;
        let src = source(0);
        let info = Arc::new(ImageInfo { w: 4, h: 3, ..Default::default() });
        let totals = Image { data: (0..12).map(|v| v as f32).collect::<Vec<f32>>().into(), w: 4, h: 3, frames: 1, part: Part::whole(4, 3, 1), info, values: Values::counts() };
        let node = BoxId(7);
        let reading = Reading { node, file: FileId { key: 1, path: PathBuf::new(), version: 0 }, output: "4D scan".into(), frac: 0.5, what: "Reading patterns".into(), totals: Some(totals) };
        let shown = |picture| Shown { picture, ask: 0, key: 1, full: false, data: Err(Absent::Working), stats: None, cached: false, work_ms: 0.0 };
        let results = |reading: Vec<Reading>| Results { content: 5, shown: vec![shown(0), shown(1)], boxes: Vec::new(), reading, ms: 0.0, at: Instant::now() };
        let sent = Sent { content: 5, plain: 5, src, rows: Vec::new(), probe: None, data_of: None };
        let got = arrived(&sent, results(vec![reading])).unwrap();
        assert!(!got.full && got.data.is_none() && got.reading.len() == 1);
        assert_eq!((got.plane.w, got.plane.h, got.plane.data.to_vec()[11]), (4, 3, 11.0));
        // Nothing read so far: nothing to show.
        assert!(arrived(&sent, results(Vec::new())).is_none());
    }

    #[test]
    fn a_file_s_recipe_asked_as_it_is_gives_what_its_channel_s_list_gives() {
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        let src = source(2);
        let k = (src.id.0, src.id.1);
        p.know_channels(k.0, &src.info.channels);
        assert!(p.asking(&src).is_none() && p.ask(&src, true, None).is_none(), "a channel with no list has nothing to ask");
        // Gaussian, Median switched off, Sobel, and a Blend with Gaussian's result.
        let layer = |id: &str| Layer::new(p.reg.get(id).unwrap(), &src.info);
        let (gaussian, mut median, sobel, mut blend) = (layer("gaussian"), layer("median"), layer("sobel"), layer("blend"));
        median.on = false;
        blend.params[0] = Value::Choice(1);
        let layers = vec![gaussian, median, sobel, blend];
        // Another channel of the file has a list of its own in the same recipe.
        p.add_row((k.0, 0), layer("median"));
        for l in &layers {
            p.add_row(k, l.clone());
        }
        // The list's result alone.
        let content = p.ask(&src, true, None).unwrap();
        let r = full(&p);
        assert_eq!((r.source, r.version, r.content, r.step, r.rect), (src.id, 0, content, 1, [0, 0, W, H]));
        assert_eq!(r.plane.data.to_vec(), by_list(&src, &layers));
        assert!(r.errors.is_empty() && r.compare.is_none());
        assert_eq!(p.result_key(&src), Some(r.key));
        assert_eq!(content, graph::content_of(p.asking(&src).unwrap().request(None, false, None)));
        // With a comparison: after one switched-on row and after all three, and their difference.
        let a = p.asking(&src).unwrap();
        let probe = Probe { before: a.point(1).clone(), after: a.point(3).clone(), from_file: false, more: Vec::new() };
        assert_eq!(p.ask(&src, true, Some(probe.clone())), Some(content), "what is compared is not part of what identifies the rows");
        let r = full(&p);
        let (came, sides, more) = r.compare.unwrap();
        assert!(more.is_empty());
        let (before, after) = (by_list(&src, &layers[..1]), by_list(&src, &layers));
        assert_eq!((came, r.plane.data.to_vec()), (probe, after.clone()));
        assert_eq!(pixels(&sides[0]), before);
        assert_eq!(pixels(&sides[1]), after);
        assert_eq!(pixels(&sides[2]), before.iter().zip(&after).map(|(b, a)| b - a).collect::<Vec<f32>>());
        // A row's input and output are those: Sobel reads what Gaussian made.
        let (input, output) = p.layer_planes(&src, layers[2].id).unwrap();
        assert_eq!(input.data.to_vec(), before);
        assert_eq!(output.unwrap().data.to_vec(), by_list(&src, &layers[..3]));
        assert!(p.layer_planes(&src, layers[1].id).is_none(), "a row switched off has none");
        let (first, _) = p.layer_planes(&src, layers[0].id).unwrap();
        assert_eq!(first.data.to_vec(), src.plane.data.to_vec());
    }

    #[test]
    fn three_and_four_outputs_are_asked_beside_the_two_and_come_back_in_order() {
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        let src = source(2);
        let k = (src.id.0, src.id.1);
        p.know_channels(k.0, &src.info.channels);
        let layer = |id: &str| Layer::new(p.reg.get(id).unwrap(), &src.info);
        let layers = vec![layer("gaussian"), layer("median"), layer("sobel")];
        for l in &layers {
            p.add_row(k, l.clone());
        }
        let a = p.asking(&src).unwrap();
        // One output beyond the two, then two: each is asked for after the difference.
        let (b, c, d, e) = (a.point(1).clone(), a.point(2).clone(), a.point(3).clone(), a.point(0).clone());
        let three = Probe { before: b.clone(), after: c.clone(), from_file: false, more: vec![d.clone()] };
        let four = Probe { more: vec![d.clone(), e.clone()], ..three.clone() };
        assert_eq!(a.request(None, true, Some(&three)).pictures[0].asks.len(), 5);
        assert_eq!(a.request(None, true, Some(&four)).pictures[0].asks.len(), 6);
        p.ask(&src, true, Some(four.clone())).unwrap();
        let r = full(&p);
        let (came, sides, more) = r.compare.unwrap();
        assert_eq!(came, four);
        assert_eq!(more.len(), 2);
        let by = |n: usize| by_list(&src, &layers[..n]);
        assert_eq!([pixels(&sides[0]), pixels(&sides[1])], [by(1), by(2)]);
        assert_eq!(pixels(&more[0]), by(3));
        assert_eq!(pixels(&more[1]), src.plane.data.to_vec(), "the file's own image beside the results");
    }

    #[test]
    fn the_graph_is_copied_when_the_recipe_changes_and_not_when_the_image_does() {
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        let src = source(0);
        let k = (src.id.0, src.id.1);
        p.know_channels(k.0, &src.info.channels);
        let id = p.add_row(k, Layer::new(p.reg.get("gaussian").unwrap(), &src.info));
        let first = p.asking(&src).unwrap();
        assert!(Arc::ptr_eq(&first, &p.asking(&src).unwrap()), "asked again with nothing changed, it is the same one");
        // Another frame: the same graph, another request.
        let next = source(1);
        let moved = p.asking(&next).unwrap();
        assert!(Arc::ptr_eq(&first.graph, &moved.graph));
        assert_ne!(first.plain(), moved.plain());
        // A setting changed: the graph as it is now.
        p.set_param(k, id, 0, Value::Num(3.0));
        let changed = p.asking(&next).unwrap();
        assert!(!Arc::ptr_eq(&moved.graph, &changed.graph));
        assert_ne!(moved.plain(), changed.plain());
        // A row switched off: the list's result is asked where the last switched-on row leaves.
        assert_eq!(changed.points.len(), 2);
        p.switch_row(k, id, false);
        assert_eq!(p.asking(&next).unwrap().points.len(), 1);
    }

    /// Channel BF of file 1 on screen, with a Maths box of it with itself and a Gaussian after
    /// that, looked at. Gives the panel, the image, the Maths output and the Gaussian's number.
    fn joined() -> (LayerPanel, Arc<Source>, OutRef, u64) {
        use fsb_engine::graph::{DataKind, InRef, Maths, Node, What};
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        let src = source(0);
        p.know_channels(1, &src.info.channels);
        p.begin_list((1, 1));
        p.source = Some(src.clone());
        let r = p.recipes.get_mut(&1).unwrap();
        let file = r.graph().nodes()[0].id;
        let maths = Node::new(What::Box(Arc::new(Maths)), vec![Value::Choice(0)]);
        let maths_id = maths.id;
        r.edit(|g| {
            g.add(maths);
            for input in [Maths::A, Maths::B] {
                g.connect(OutRef::new(file, "BF"), DataKind::Image, InRef { node: maths_id, input }).unwrap();
            }
        });
        let maths = OutRef::new(maths_id, Maths::RESULT);
        let gaussian = Layer::new(p.reg.get("gaussian").unwrap(), &src.info);
        let id = gaussian.id;
        let end = p.recipes.get_mut(&1).unwrap().edit(|g| g.add_chain(maths.clone(), &[gaussian]));
        p.look_at(1, Some(end));
        (p, src, maths, id)
    }

    #[test]
    fn a_list_that_starts_at_a_join_has_no_probe_from_the_file() {
        use crate::picture::compare::ViewMode;
        let (mut p, src, maths, gaussian) = joined();
        let a = p.asking(&src).unwrap();
        assert!(!a.is_own(a.point(0)) && !a.starts_at_own());
        assert_eq!(a.point(0), &maths);
        // The file's own channel on screen is the one a list from it starts at.
        let own = OutRef::new(p.recipes[&1].graph().nodes()[0].id, "BF");
        assert!(a.is_own(&own) && a.shows(None).is_own(&own) && !a.shows(None).is_own(&maths));
        // The Gaussian selected: its Before is the Maths output, which is not the file's image.
        p.set_selection(vec![gaussian]);
        let probe = p.wanted_probe((1, 1), ViewMode::SplitImage).unwrap();
        assert_eq!(probe, Probe { before: maths.clone(), after: a.point(1).clone(), from_file: false, more: Vec::new() });
        // Rows read what is before them; the first reads the start.
        assert_eq!(a.input_of(gaussian), Some(maths));
        // From the file's own channel, a probe from the start is from the file.
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        q.know_channels(1, &src.info.channels);
        let id = q.add_row((1, 1), Layer::new(q.reg.get("gaussian").unwrap(), &src.info));
        q.source = Some(src.clone());
        q.set_selection(vec![id]);
        assert!(q.wanted_probe((1, 1), ViewMode::SplitImage).unwrap().from_file);
    }

    /// A second Gaussian after the first, and a branch from the file's channel that is on no line.
    fn two_more(p: &mut LayerPanel, src: &Arc<Source>) -> (u64, OutRef) {
        let g2 = p.add_row((1, 1), Layer::new(p.reg.get("gaussian").unwrap(), &src.info));
        let file = p.recipes[&1].graph().nodes()[0].id;
        let side = Layer::new(p.reg.get("median").unwrap(), &src.info);
        let side_id = side.id;
        p.recipes.get_mut(&1).unwrap().edit(|g| drop(g.add_chain(OutRef::new(file, "BF"), &[side])));
        (g2, OutRef::new(BoxId(side_id), "result"))
    }

    #[test]
    fn two_selected_compare_their_results_on_one_line_or_across_branches_and_a_third_and_fourth_join_them() {
        use crate::picture::compare::{ViewMode, Which};
        let (mut p, src, maths, g1) = joined();
        let (g2, branch) = two_more(&mut p, &src);
        let out = |id: u64| OutRef::new(BoxId(id), "result");
        // One selected: its own input and output, as before.
        p.set_selection(vec![g1]);
        assert_eq!(p.wanted_probe((1, 1), ViewMode::Before).unwrap().before, maths);
        // Ctrl+click a second on the same line: the first's result and the second's.
        p.pick_second(out(g2));
        let probe = p.wanted_probe((1, 1), ViewMode::Before).unwrap();
        assert_eq!(probe, Probe { before: out(g1), after: out(g2), from_file: false, more: Vec::new() });
        assert_eq!(p.opens, Some(ViewMode::SplitImage));
        assert_eq!(p.view_modes(), vec![ViewMode::Before, ViewMode::After, ViewMode::Residual, ViewMode::SplitImage, ViewMode::SplitFft, ViewMode::Divider, ViewMode::Blink]);
        assert_eq!([p.view_name(ViewMode::Before), p.view_name(ViewMode::After), p.view_name(ViewMode::Residual)], ["Gaussian blur", "Gaussian blur", "Difference"].map(String::from));
        // A third makes three side by side, on another branch too; the bar offers the three views for them.
        p.pick_second(branch.clone());
        let probe = p.wanted_probe((1, 1), ViewMode::SplitImage).unwrap();
        assert_eq!(probe, Probe { before: out(g1), after: out(g2), from_file: false, more: vec![branch.clone()] });
        assert_eq!(p.opens, Some(ViewMode::SplitImage));
        assert_eq!(p.view_modes(), vec![ViewMode::SplitImage, ViewMode::SplitFft, ViewMode::Blink]);
        assert_eq!([p.side_name(Which::Before), p.side_name(Which::After), p.side_name(Which::Third)], ["Gaussian blur", "Gaussian blur", "Median"].map(String::from));
        // A fourth makes four; the Original row (the Maths output) can be one of them.
        p.pick_second(maths.clone());
        assert_eq!(p.wanted_probe((1, 1), ViewMode::SplitImage).unwrap().more, vec![branch.clone(), maths.clone()]);
        // A fifth replaces the fourth.
        let own = OutRef::new(p.recipes[&1].graph().nodes()[0].id, "BF");
        p.pick_second(own.clone());
        assert_eq!(p.wanted_probe((1, 1), ViewMode::SplitImage).unwrap().more, vec![branch.clone(), own.clone()]);
        // One already picked is taken out, the ones after it moving up: the second first.
        p.pick_second(out(g2));
        let probe = p.wanted_probe((1, 1), ViewMode::SplitImage).unwrap();
        assert_eq!((probe.after, probe.more), (branch.clone(), vec![own.clone()]));
        p.pick_second(own.clone());
        assert_eq!(p.wanted_probe((1, 1), ViewMode::Before).unwrap().after, branch);
        assert!(p.comparing_pair());
        // The last one out goes back to one.
        p.pick_second(branch.clone());
        assert_eq!(p.wanted_probe((1, 1), ViewMode::Before).unwrap().after, out(g1));
        assert!(!p.comparing_pair());
        assert_eq!(p.opens, Some(ViewMode::After));
        // A picked box that is deleted drops out of the picked.
        p.pick_second(out(g2));
        p.pick_second(branch.clone());
        p.unpick_node(g2);
        assert_eq!((p.second.clone(), p.more.len()), (Some(branch.clone()), 0));
        p.unpick();
        // The Original row first, a filter second.
        p.set_selection(vec![super::super::ORIGINAL]);
        p.pick_second(out(g2));
        assert_eq!(p.wanted_probe((1, 1), ViewMode::Before).unwrap(), Probe { before: maths.clone(), after: out(g2), from_file: false, more: Vec::new() });
        // Another box clicked alone: back to one.
        p.set_selection(vec![g2]);
        assert!(!p.comparing_pair());
        // The same box as the first is no second.
        p.pick_second(out(g2));
        assert!(!p.comparing_pair());
    }

    #[test]
    fn a_compare_box_selected_compares_what_is_wired_into_it_and_unwired_has_nothing_to_compare() {
        use crate::picture::compare::ViewMode;
        use fsb_engine::graph::{Compare, DataKind, InRef, Node, What};
        let (mut p, src, maths, g1) = joined();
        let (_, branch) = two_more(&mut p, &src);
        let node = Node::new(What::Box(Arc::new(Compare)), Vec::new());
        let id = node.id;
        p.recipes.get_mut(&1).unwrap().edit(|g| {
            g.add(node);
            g.connect(OutRef::new(BoxId(g1), "result"), DataKind::Image, InRef { node: id, input: Compare::A }).unwrap();
        });
        let diff = OutRef::new(id, Compare::DIFFERENCE);
        p.look_at(1, Some(diff.clone()));
        assert!(p.original_selected());
        assert_eq!(p.wanted_probe((1, 1), ViewMode::SplitImage), None, "B has no wire");
        p.recipes.get_mut(&1).unwrap().edit(|g| drop(g.connect(branch.clone(), DataKind::Image, InRef { node: id, input: Compare::B })));
        p.look_at(1, Some(diff.clone()));
        assert_eq!(p.wanted_probe((1, 1), ViewMode::SplitImage).unwrap(), Probe { before: OutRef::new(BoxId(g1), "result"), after: branch.clone(), from_file: false, more: Vec::new() });
        assert!(p.comparing_pair());
        assert_eq!(p.opens, Some(ViewMode::SplitImage));
        let _ = maths;
    }

    #[test]
    fn add_compare_makes_the_box_wires_both_and_looks_at_it() {
        use crate::picture::compare::ViewMode;
        use fsb_engine::graph::{Compare, InRef};
        let (mut p, src, _, g1) = joined();
        let (_, branch) = two_more(&mut p, &src);
        p.set_selection(vec![g1]);
        p.pick_second(branch.clone());
        p.add_compare((1, 1));
        let g = p.recipes[&1].graph();
        let node = g.nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.compares().is_some())).unwrap();
        let from = |input: &'static str| g.wires_into(InRef { node: node.id, input }).first().map(|w| w.from.clone());
        assert_eq!((from(Compare::A), from(Compare::B)), (Some(OutRef::new(BoxId(g1), "result")), Some(branch.clone())));
        assert!(p.original_selected() && p.second.is_none());
        assert_eq!(p.opens, Some(ViewMode::SplitImage));
        assert_eq!(p.wanted_probe((1, 1), ViewMode::SplitImage).unwrap().after, branch);
    }

    #[test]
    fn a_line_starts_at_the_join_or_at_the_channel() {
        let (p, src, maths, _) = joined();
        assert_eq!(p.line_start((1, 1)), Some(maths.node.0));
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        q.know_channels(1, &src.info.channels);
        q.add_row((1, 1), Layer::new(q.reg.get("gaussian").unwrap(), &src.info));
        assert_eq!(q.line_start((1, 1)), None);
    }

    #[test]
    fn a_list_from_a_join_is_worked_out_as_a_video_like_one_from_the_files_own_channel() {
        let (p, src, ..) = joined();
        assert!(p.runs_as_video((1, 1), &p.as_layers((1, 1))));
        let mut q = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        q.know_channels(1, &src.info.channels);
        q.add_row((1, 1), Layer::new(q.reg.get("gaussian").unwrap(), &src.info));
        q.source = Some(src);
        assert!(q.runs_as_video((1, 1), &q.as_layers((1, 1))));
    }

    #[test]
    fn with_the_start_selected_the_engine_is_asked_for_it() {
        let (mut p, src, ..) = joined();
        let doubled = |frame: usize| {
            let s = source(frame);
            let data: Vec<f32> = s.plane.data.iter().map(|v| v * 2.0).collect();
            Source { plane: Plane::new(W, H, data), ..(*s).clone() }
        };
        // The list's end: the Gaussian of the doubled image.
        p.ask(&src, true, None).unwrap();
        let end = full(&p);
        let gaussian = Layer::new(p.reg.get("gaussian").unwrap(), &src.info);
        assert_eq!(end.plane.data.to_vec(), by_list(&doubled(0), &[gaussian]));
        assert!(p.showing_processed());
        // The Original row, which for this list is the Maths output: the sum, not the file's image.
        p.set_selection(vec![super::super::ORIGINAL]);
        assert!(p.dirty && p.showing_processed());
        let lead = p.asking(&src).unwrap().lead().clone();
        assert_eq!(lead, p.asking(&src).unwrap().point(0).clone());
        p.ask(&src, true, None).unwrap();
        let start = full(&p);
        assert_eq!(start.plane.data.to_vec(), doubled(0).plane.data.to_vec());
        assert_eq!(p.result_key(&src), Some(start.key));
        assert_ne!(start.key, end.key);
        assert_eq!(p.shows().unwrap().end, Some(lead));
        // Another row selected: the end again.
        p.set_selection(Vec::new());
        assert_eq!(p.asking(&src).unwrap().lead(), p.asking(&src).unwrap().end());
        assert_eq!(p.result_key(&src), Some(end.key));
    }

    #[test]
    fn a_box_off_the_list_has_its_error_and_its_note() {
        use fsb_engine::graph::{Image, Part, Results, Shown, Values};
        let (p, src, maths, gaussian) = joined();
        let rows = p.rows((1, 1));
        let a = p.asking(&src).unwrap();
        let image = Image { data: src.plane.data.clone(), w: W, h: H, frames: 1, part: Part::whole(W, H, 1), info: Arc::new(src.info.clone()), values: Values::counts() };
        let stats = graph::Stats { sorted: vec![0.0, 1.0], hist: vec![0; 256], hist_range: (0.0, 1.0), small: (Vec::new(), (0, 0)) };
        let shown = Shown { picture: 0, ask: 0, key: 7, full: true, data: Ok(Data::Image(image)), stats: Some(stats), cached: false, work_ms: 0.0 };
        let boxes = vec![
            graph::BoxState { node: maths.node, error: Some("sizes differ".into()), note: Some("a note".into()), passed: false },
            graph::BoxState { node: BoxId(gaussian), error: None, note: Some("blurred".into()), passed: false },
        ];
        let results = Results { content: 0, shown: vec![shown], boxes, reading: Vec::new(), ms: 0.0, at: Instant::now() };
        let got = arrived(&Sent { content: 0, plain: a.plain(), src: src.clone(), rows, probe: None, data_of: None }, results).unwrap();
        assert_eq!(got.errors, vec![(maths.node.0, "sizes differ".to_string())]);
        assert_eq!(got.notes, vec![(gaussian, "blurred".to_string()), (maths.node.0, "a note".to_string())]);
    }

    #[test]
    fn small_pictures_are_asked_for_each_box_drawn_with_its_picture_and_named_by_their_results() {
        let (mut p, src, maths, gaussian) = joined();
        p.small_on = true;
        let a = p.asking(&src).unwrap();
        let file = p.recipes[&1].graph().nodes()[0].id;
        let (bf, gauss) = (OutRef::new(file, "BF"), OutRef::new(BoxId(gaussian), "result"));
        let wanted = p.small_wanted(&a);
        // The file's box gives the channel on screen (wired too), each of the others its output.
        assert_eq!(wanted.iter().map(|w| w.0.clone()).collect::<Vec<_>>(), vec![bf.clone(), maths.clone(), gauss.clone()]);
        assert!(wanted.iter().all(|w| w.1 == src.id.2 && w.2 == 256));
        // A box drawn with its title only has none; the file's box with another channel wired gives it too.
        p.set_box_size(1, gaussian, 0);
        assert_eq!(p.small_wanted(&p.asking(&src).unwrap()).len(), 2);
        p.set_box_size(1, gaussian, 1);
        // What is asked for does not change with a box moved.
        p.move_box(1, gaussian, [500.0, 900.0]);
        assert_eq!(p.small_wanted(&p.asking(&src).unwrap()), wanted);
        // Asked for apart from the picture: what identifies the rows is the same.
        let plain = p.ask(&src, true, None).unwrap();
        assert_eq!(plain, p.asking(&src).unwrap().plain());
        let t = Instant::now();
        let (file, small) = loop {
            if let Some(r) = p.answer_small().filter(|r| r.1.len() == 3) {
                break r;
            }
            assert!(t.elapsed() < Duration::from_secs(30), "no small pictures");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(file, src.id.0);
        let outs = vec![bf.clone(), maths.clone(), gauss.clone()];
        let names = p.names_now(&src, &outs);
        for ((o, name, i), (want, now)) in small.iter().zip(outs.iter().zip(&names)) {
            assert_eq!((o, name), (want, now));
            assert!(i.w.max(i.h) <= 256);
        }
        // A setting changed changes the names of what is after it, and only those.
        p.set_param((1, 1), gaussian, 0, Value::Num(3.0));
        let after = p.names_now(&src, &outs);
        assert_eq!((after[0], after[1]), (names[0], names[1]));
        assert_ne!(after[2], names[2]);
    }
}
