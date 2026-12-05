//! The PCA and NMF boxes for a 4D scan: components of the patterns, their maps over the scan, and
//! the scan rebuilt from those ticked, or with those ticked taken away.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::detector::{VirtualDetector, data_of, step_of};
use super::reporting;
use crate::fourd::reduce::{self, Method, Prepared, Reduced};
use crate::fourd::bright_disc;
use crate::graph::{BoxDef, Data, DataKind, Feed, Frames, Image, In, InputDef, Job, Made, OutputDef, Part, Pass, Runs, Scan, Shape, Values};
use crate::filters::{FilterError, ImageInfo, Kind, ParamDef, Params, Quality, Shading, SlowReport, Unit, Value};
use crate::ResultId;

/// PCA or NMF of a scan's patterns, over the whole pattern, the bright disc or what is outside it.
pub struct FourDReduce {
    method: Method,
    /// How many times the components were searched for, in tests.
    #[cfg(test)]
    searches: Arc<AtomicU64>,
}

impl FourDReduce {
    pub const SCAN: &'static str = "scan";
    pub const MAPS: &'static str = "maps";
    pub const PATTERNS: &'static str = "patterns";
    pub const REBUILT: &'static str = "rebuilt";
    /// The places of its settings.
    pub const COMPONENTS: usize = 0;
    pub const REGION: usize = 1;
    /// Rebuild from and First components, as earlier versions stored them: read into the ticks.
    pub const OLD_REBUILD: usize = 2;
    pub const OLD_FIRST: usize = 3;
    pub const POISSON: usize = 4;
    /// Rebuild on or off, Keep or Remove, and the components ticked (from 1).
    pub const REBUILD: usize = 5;
    pub const WAY: usize = 6;
    pub const TICKED: usize = 7;
    pub const REGIONS: &'static [&'static str] = &["Whole pattern", "Inside disc", "Outside disc"];
    /// Where Outside disc starts, in the disc's radii: the disc's own rim is bright.
    pub const OUTSIDE_FROM: f64 = 1.2;
    /// The most components.
    pub const MOST: usize = 32;

    pub fn pca() -> Self {
        FourDReduce { method: Method::Pca, #[cfg(test)] searches: Default::default() }
    }
    pub fn nmf() -> Self {
        FourDReduce { method: Method::Nmf, #[cfg(test)] searches: Default::default() }
    }

    /// How many components are asked for.
    fn components(v: &Params) -> usize {
        v.get(Self::COMPONENTS).map_or(8.0, |v| v.num()).round().clamp(1.0, Self::MOST as f64) as usize
    }

    fn region(v: &Params) -> usize {
        v.get(Self::REGION).map_or(0, |v| v.choice()).min(Self::REGIONS.len() - 1)
    }

    /// Whether the ticked components are taken away, and those ticked (from 1), if the scan is
    /// rebuilt.
    fn rebuild(v: &Params) -> Option<(bool, Vec<usize>)> {
        rebuild_of(v, Self::REBUILD, Self::WAY, Self::TICKED)
    }

    /// Whether the data is Poisson-scaled first: by default for NMF, not for PCA.
    fn poisson(&self, v: &Params) -> bool {
        v.get(Self::POISSON).map_or(self.method == Method::Nmf, |v| v.choice() & 1 == 1)
    }

    /// The look of the patterns: PCA's have both signs.
    fn pattern_values(&self) -> Values {
        match self.method {
            Method::Pca => Values { unit: String::new(), look: Shading::Signed(fsb_colormaps::Colormap::ICEBURN) },
            Method::Nmf => Values::counts(),
        }
    }

    /// The patterns' image: the finest copy's size and pixel size.
    fn pattern_info(det: [usize; 2], step: Option<(f64, String)>) -> ImageInfo {
        let (scale, unit) = step.map_or((None, String::new()), |(s, u)| (Some(s), u));
        ImageInfo { w: det[1], h: det[0], scale, unit, channels: vec!["Patterns".to_string()], channel: 0, timing: Default::default() }
    }

    /// The pattern pixels each region leaves out, on patterns of `det` with the bright disc at `c`
    /// of radius `r` (in the same pixels): `base`, and for Inside disc everything beyond the
    /// radius, for Outside disc everything within `OUTSIDE_FROM` times it. A pixel counts by its
    /// centre.
    fn region_mask(region: usize, base: Option<&[bool]>, det: [usize; 2], c: [f64; 2], r: f64) -> Option<Vec<bool>> {
        if region == 0 {
            return base.map(|b| b.to_vec());
        }
        let w = det[1];
        let out = Self::OUTSIDE_FROM * r;
        Some(
            (0..det[0] * w)
                .map(|p| {
                    let d = ((p % w) as f64 + 0.5 - c[0]).hypot((p / w) as f64 + 0.5 - c[1]);
                    base.is_some_and(|b| b[p]) || if region == 1 { d >= r } else { d < out }
                })
                .collect(),
        )
    }

    /// How many matrix columns are kept when `mask` is left out of patterns binned `extra` more.
    fn columns(det: [usize; 2], extra: usize, mask: Option<&[bool]>) -> u64 {
        let (dh, dw) = (det[0] / extra, det[1] / extra);
        (0..dh * dw).filter(|p| !mask.is_some_and(|m| (p / dw * extra..(p / dw + 1) * extra).any(|y| (p % dw * extra..(p % dw + 1) * extra).any(|x| m[y * det[1] + x])))).count() as u64
    }
}

/// What a box keeps for one pass over the patterns: the matrix made from them, and the last
/// components found from it. The graphics card's rule (`Ledger`) may empty it.
#[derive(Default)]
struct Cell(Mutex<Contents>);

#[derive(Default)]
struct Contents {
    prep: Option<Arc<Prepared>>,
    /// The count asked for, Poisson or not, and what was found.
    last: Option<(usize, bool, Arc<Reduced>)>,
}

/// What the box keeps: a cell for the binned patterns and one for the full-size ones.
#[derive(Default)]
struct Last {
    cells: [Arc<Cell>; 2],
}

impl Last {
    fn bytes(&self) -> u64 {
        self.cells.iter().filter_map(|c| c.0.lock().unwrap().last.clone()).map(|(_, _, r)| 4 * (r.maps.iter().chain(&r.patterns).map(|m| m.len()).sum::<usize>() as u64)).sum()
    }
}

/// The matrices the boxes keep, one entry for each: so that PCA and NMF of the same patterns share
/// one, and for the room on the graphics card, which for the patterns of one scan is never more
/// than the whole scan's matrix. Before a matrix is made there, those used longest ago are emptied
/// until the old and the new fit.
struct Entry {
    /// The boxes' cells that hold it.
    cells: Vec<Weak<Cell>>,
    /// The patterns it was made from.
    data: ResultId,
    /// Matrix elements on the card (0: on the processor).
    units: u64,
    used: u64,
}

static LEDGER: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static USES: AtomicU64 = AtomicU64::new(0);

/// Which of `kept` (a number, its elements on the card, when it was last used) to empty, those
/// used longest ago first, so that what is left and `new` more come to no more than `whole`.
fn to_empty(kept: &[(usize, u64, u64)], whole: u64, new: u64) -> Vec<usize> {
    let mut order: Vec<&(usize, u64, u64)> = kept.iter().collect();
    order.sort_by_key(|k| k.2);
    let mut total: u64 = kept.iter().map(|k| k.1).sum::<u64>() + new;
    let mut out = Vec::new();
    for k in order {
        if total <= whole {
            break;
        }
        total -= k.1;
        out.push(k.0);
    }
    out
}

/// Empty the cells that must make room for a matrix of `new` elements for the patterns `data`,
/// whose whole matrix is `whole`; `mine` is the cell it goes into, which is let go of.
fn make_room(data: ResultId, whole: u64, new: u64, mine: &Arc<Cell>) {
    let mut ledger = LEDGER.lock().unwrap();
    forget(&mut ledger, mine);
    let kept: Vec<(usize, u64, u64)> = ledger.iter().enumerate().filter(|(_, e)| e.data == data && e.units > 0).map(|(i, e)| (i, e.units, e.used)).collect();
    for i in to_empty(&kept, whole, new) {
        // Every box that holds it lets go, or its room would not be freed.
        for c in ledger[i].cells.drain(..).filter_map(|c| c.upgrade()) {
            *c.0.lock().unwrap() = Contents::default();
        }
    }
    ledger.retain(|e| !e.cells.is_empty());
}

/// Takes `cell`, and cells that are gone, out of the ledger.
fn forget(ledger: &mut Vec<Entry>, cell: &Arc<Cell>) {
    for e in ledger.iter_mut() {
        e.cells.retain(|c| c.strong_count() > 0 && !std::ptr::eq(c.as_ptr(), Arc::as_ptr(cell)));
    }
    ledger.retain(|e| !e.cells.is_empty());
}

/// `cell` holds a matrix of `units` elements on the card, made or used again.
fn on_card(data: ResultId, cell: &Arc<Cell>, units: u64) {
    let prep = cell.0.lock().unwrap().prep.clone();
    let mut ledger = LEDGER.lock().unwrap();
    let used = USES.fetch_add(1, Ordering::Relaxed);
    forget(&mut ledger, cell);
    let same = |c: &Weak<Cell>| c.upgrade().is_some_and(|c| c.0.lock().unwrap().prep.as_ref().zip(prep.as_ref()).is_some_and(|(a, b)| Arc::ptr_eq(a, b)));
    match ledger.iter_mut().find(|e| e.cells.iter().any(same)) {
        Some(e) => {
            e.cells.push(Arc::downgrade(cell));
            (e.data, e.units, e.used) = (data, units, used);
        }
        None => ledger.push(Entry { cells: vec![Arc::downgrade(cell)], data, units, used }),
    }
}

/// A matrix another box holds that is the one wanted here.
fn shared(held: &Arc<crate::fourd::Held>, bin: usize, mask: Option<&[bool]>) -> Option<Arc<Prepared>> {
    let ledger = LEDGER.lock().unwrap();
    ledger.iter().flat_map(|e| &e.cells).filter_map(|c| c.upgrade()).find_map(|c| c.0.lock().unwrap().prep.clone().filter(|p| p.made_from(held, bin, mask)))
}

impl FourDReduce {
    /// The components of one pass over the patterns: from the kept matrix and components where
    /// they are for these settings, else made.
    fn pass(&self, job: &Job, scan: &Scan, full: bool, k: usize, last: &Last) -> Result<Arc<Reduced>, FilterError> {
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let (held, base, _) = data_of(scan, if full { Pass::Full } else { Pass::Quick });
        let region = Self::region(job.v);
        let mask = if region == 0 {
            base.map(|b| b.to_vec())
        } else {
            let (c, r) = bright_disc(&crate::fourd::mask::mean_without(&held.mean, held.det, base), held.det).ok_or_else(|| FilterError::Msg("No bright disc".into()))?;
            Self::region_mask(region, base, held.det, c, r)
        };
        // The full-size patterns are binned further only where the sums would not fit in memory.
        let bin = if full { held.bin * reduce::full_size_bin(held, k) } else { held.bin };
        let cell = &last.cells[full as usize];
        let poisson = self.poisson(job.v);
        let have = {
            let c = cell.0.lock().unwrap();
            c.prep.clone().filter(|p| p.made_from(held, bin, mask.as_deref())).map(|p| (p, c.last.clone().filter(|(n, s, _)| *n == k && *s == poisson)))
        };
        let (prep, reduced) = match have {
            Some((p, r)) => (p, r),
            None => {
                *cell.0.lock().unwrap() = Contents::default();
                let prep = match shared(held, bin, mask.as_deref()) {
                    Some(p) => p,
                    None => {
                        let extra = (bin / held.bin.max(1)).max(1);
                        let n = (held.scan[0] * held.scan[1]) as u64;
                        if held.is_rebuilt() && !(job.room)(4 * n * Self::columns(held.det, extra, mask.as_deref())) {
                            return Err(FilterError::Msg("Not enough memory".into()));
                        }
                        let (stop, progress, note) = (job.stop, job.progress, job.note);
                        if reduce::card().is_some() {
                            make_room(held.id(), n * Self::columns(held.det, extra, None), n * Self::columns(held.det, extra, mask.as_deref()), cell);
                        }
                        Arc::new(reporting(progress, note, || reduce::prepare(held, bin, mask.as_deref(), stop)).map_err(failed)?)
                    }
                };
                cell.0.lock().unwrap().prep = Some(prep.clone());
                (prep, None)
            }
        };
        // Listed whether or not it is used again now, so that the other box finds it.
        let units = prep.card().map_or(0, |(_, cols, _)| cols as u64) * (held.scan[0] * held.scan[1]) as u64;
        on_card(held.id(), cell, units);
        if let Some((_, _, r)) = reduced {
            return Ok(r);
        }
        let (stop, progress, note, method) = (job.stop, job.progress, job.note, self.method);
        #[cfg(test)]
        self.searches.fetch_add(1, Ordering::Relaxed);
        let r = Arc::new(reporting(progress, note, || reduce::run_with(&prep, method, k, poisson, stop)).map_err(failed)?);
        cell.0.lock().unwrap().last = Some((k, poisson, r.clone()));
        Ok(r)
    }

    /// The outputs for components found from `scan`'s patterns.
    fn made(&self, v: &Params, scan: &Scan, r: &Reduced, wanted: &[bool], room: &(dyn Fn(u64) -> bool + Sync)) -> Result<Made, FilterError> {
        let want = |o: usize| wanted.get(o).copied().unwrap_or(false);
        let step = step_of(scan);
        let finest = scan.full.as_ref().unwrap_or(&scan.held);
        let det_step = scan.cube.det_step.as_ref().map(|s| (s.size * finest.bin as f64, s.unit.clone()));
        let k = r.maps.len();
        let maps = want(0).then(|| {
            let info = VirtualDetector::info(r.scan, step, "Maps");
            let (w, h) = (info.w, info.h);
            Data::Image(Image { data: r.maps.concat().into(), w, h, frames: k, part: Part::whole(w, h, 1), info: Arc::new(info), values: Values::counts() })
        });
        let patterns = want(1).then(|| {
            let info = Self::pattern_info(finest.det, det_step);
            let (w, h) = (r.det[1], r.det[0]);
            let part = Part { rect: [0, 0, info.w, info.h], step: (info.w / w.max(1)).max(1) };
            Data::Image(Image { data: r.patterns.concat().into(), w, h, frames: r.patterns.len(), part, info: Arc::new(info), values: self.pattern_values() })
        });
        let mut t = std::time::Instant::now();
        let picked = Self::rebuild(v).map(|(remove, t)| (remove, t.iter().map(|c| c - 1).filter(|&c| c < k).collect::<Vec<usize>>())).filter(|(_, t)| !t.is_empty());
        let rebuilt = match (want(2), picked) {
            (false, _) => None,
            (true, None) => Some(Data::FourD(scan.clone())),
            (true, Some((false, picked))) => {
                // The pixels left out stay left out: they are 0 in every rebuilt pattern.
                let held = Arc::new(r.rebuilt_from(&picked));
                let left_out = scan.marks.as_ref().and_then(|m| m.on(held.det, held.bin)).map(Arc::new);
                Some(Data::FourD(Scan { held, full: None, left_out, left_out_full: None, ..scan.clone() }))
            }
            (true, Some((true, picked))) => {
                // Taken from the patterns as held, written out as floats.
                let h = &scan.held;
                if !room(4 * (h.scan[0] * h.scan[1] * h.det[0] * h.det[1]) as u64) {
                    return Err(FilterError::Msg("Not enough memory".into()));
                }
                let held = Arc::new(r.removed_from(h, &picked).ok_or_else(|| FilterError::Msg("The components do not fit the scan".into()))?);
                Some(Data::FourD(Scan { held, full: None, left_out_full: None, ..scan.clone() }))
            }
        };
        if want(2) && Self::rebuild(v).is_some() {
            reduce::lap("rebuilt scan", &mut t);
        }
        Ok(vec![maps, patterns, rebuilt])
    }
}

impl BoxDef for FourDReduce {
    fn id(&self) -> &'static str {
        if self.method == Method::Pca { "fourd_pca" } else { "fourd_nmf" }
    }
    fn name(&self) -> &'static str {
        if self.method == Method::Pca { "PCA" } else { "NMF" }
    }
    fn group(&self) -> &'static str {
        "4D"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SCAN, name: "4D scan", kind: DataKind::FourD, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![
            OutputDef { key: Self::MAPS.to_string(), name: "Maps".to_string(), kind: DataKind::Image },
            OutputDef { key: Self::PATTERNS.to_string(), name: "Patterns".to_string(), kind: DataKind::Image },
            OutputDef { key: Self::REBUILT.to_string(), name: "Rebuilt".to_string(), kind: DataKind::FourD },
        ]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Components", kind: Kind::Num { min: 1.0, max: Self::MOST as f64, log: false, int: true, unit: Unit::None }, default: Value::Num(8.0), show_if: None },
            ParamDef { label: "Region", kind: Kind::Choice(Self::REGIONS), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Rebuild from", kind: Kind::Flags(&["Rebuild from"]), default: Value::Choice(0), show_if: Some((Self::OLD_REBUILD, &[])) },
            ParamDef { label: "First components", kind: Kind::Num { min: 1.0, max: Self::MOST as f64, log: false, int: true, unit: Unit::None }, default: Value::Num(1.0), show_if: Some((Self::OLD_REBUILD, &[])) },
            ParamDef { label: "Poisson", kind: Kind::Flags(&["Poisson"]), default: Value::Choice((self.method == Method::Nmf) as usize), show_if: None },
            ParamDef { label: "Rebuild", kind: Kind::Flags(&["Rebuild"]), default: Value::Choice(0), show_if: Some((Self::REBUILD, &[])) },
            ParamDef { label: "Keep or remove", kind: Kind::Choice(WAYS), default: Value::Choice(0), show_if: Some((Self::REBUILD, &[])) },
            ParamDef { label: "Rebuild components", kind: Kind::Points, default: Value::Weights(Vec::new()), show_if: None },
        ]
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(shape @ Shape::FourD { scan, det, scan_step, det_step, .. }) => {
                let k = Self::components(v);
                vec![
                    Shape::Image { info: VirtualDetector::info(*scan, scan_step.clone(), "Maps"), frames: k, values: Values::counts() },
                    Shape::Image { info: Self::pattern_info(*det, det_step.clone()), frames: k, values: self.pattern_values() },
                    shape.clone(),
                ]
            }
            _ => vec![Shape::Unknown(DataKind::Image), Shape::Unknown(DataKind::Image), Shape::Unknown(DataKind::FourD)],
        }
    }

    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(In::One(Data::FourD(scan))) = job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if !job.wanted.iter().any(|w| *w) {
            return Ok(vec![None; 3]);
        }
        job.stop.check()?;
        let k = Self::components(job.v);
        let last = job.kept.get::<Last>().unwrap_or_default();
        let two = job.pass == Pass::Full && scan.full.as_ref().is_some_and(|f| f.det != scan.held.det);
        let quick = self.pass(job, scan, false, k, &last)?;
        job.kept.put(last.bytes(), Last { cells: last.cells.clone() });
        let report = |r: &Reduced| {
            if let Some(s) = job.slow {
                let mut s = s.lock().unwrap();
                *s = SlowReport { scree: r.weight.clone(), used: r.maps.len(), text: r.misfit.map_or(r.on.clone(), |m| format!("{}  ·  misfit {:.1} %", r.on, m * 100.0)), ..SlowReport::default() };
            }
        };
        report(&quick);
        let made = self.made(job.v, scan, &quick, job.wanted, job.room)?;
        if !two {
            return Ok(made);
        }
        emit(made, Quality::Interim);
        job.stop.check()?;
        // As many components as the binned run made.
        let full = self.pass(job, scan, true, quick.maps.len(), &last)?;
        job.kept.put(last.bytes(), Last { cells: last.cells.clone() });
        report(&full);
        let made = self.made(job.v, scan, &full, job.wanted, job.room)?;
        emit(made.clone(), Quality::Complete);
        Ok(made)
    }

    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        let k = Self::components(v);
        let mut s = format!("{k} {}, {}", if k == 1 { "component" } else { "components" }, Self::REGIONS[Self::region(v)]);
        if self.poisson(v) {
            s += ", Poisson";
        }
        if let Some(t) = Self::rebuild(v) {
            s += &format!(", {}", rebuild_text(t.0, &t.1));
        }
        s
    }
    fn main_input(&self) -> Option<usize> {
        Some(0)
    }
    fn frames(&self, _: &Params, _: &[Vec<Feed>]) -> Frames {
        Frames::Series { all_at_once: true }
    }
    fn runs(&self, _: &Params) -> Runs {
        Runs::OnRun
    }
    /// The rebuilt scan is made from the components kept.
    fn readout_settings(&self, _: &Params) -> &'static [usize] {
        &[Self::REBUILD, Self::WAY, Self::TICKED]
    }
    fn rebuild_settings(&self) -> Option<(usize, usize, usize, usize)> {
        Some((Self::REBUILD, Self::WAY, Self::TICKED, Self::OLD_REBUILD))
    }
    /// Rebuild from the first N, as stored before, is the first N ticked.
    fn upgrade(&self, v: &mut Params) {
        upgrade_rebuild(v, (Self::OLD_REBUILD, Self::OLD_FIRST), (Self::REBUILD, Self::TICKED));
    }
    fn components(&self) -> Option<(&'static str, &'static str)> {
        Some((Self::MAPS, Self::PATTERNS))
    }
    fn bar(&self) -> bool {
        true
    }
    /// A row that rebuilds leaves by the rebuilt scan.
    fn default_output(&self, v: &Params) -> usize {
        if Self::rebuild(v).is_some() { 2 } else { 0 }
    }
}

/// What Rebuild does with the components ticked: keeps only them, or takes them away.
pub const WAYS: &[&str] = &["Keep", "Remove"];

/// The components ticked in a list of them (from 1), in order.
pub fn ticked_of(v: &Params, at: usize) -> Vec<usize> {
    let mut t = v.get(at).map_or(Vec::new(), |x| x.numbers());
    t.sort_unstable();
    t.dedup();
    t
}

/// Whether the ticked components are taken away, and those ticked, if the Rebuild tick at `on`
/// is on and some are ticked.
pub fn rebuild_of(v: &Params, on: usize, way: usize, ticked: usize) -> Option<(bool, Vec<usize>)> {
    let t = ticked_of(v, ticked);
    (v.get(on).is_some_and(|x| x.choice() & 1 == 1) && !t.is_empty()).then(|| (v.get(way).is_some_and(|x| x.choice() == 1), t))
}

/// A list of components as it is written: runs of three or more as "1–3", others one by one.
pub fn list_text(t: &[usize]) -> String {
    let mut parts = Vec::new();
    let mut i = 0;
    while i < t.len() {
        let mut j = i;
        while j + 1 < t.len() && t[j + 1] == t[j] + 1 {
            j += 1;
        }
        if j >= i + 2 {
            parts.push(format!("{}–{}", t[i], t[j]));
        } else {
            parts.extend(t[i..=j].iter().map(|c| c.to_string()));
        }
        i = j + 1;
    }
    parts.join(", ")
}

/// What a rebuild is, in words: "Rebuild from 1–3, 5" or "Remove 2".
pub fn rebuild_text(remove: bool, t: &[usize]) -> String {
    format!("{} {}", if remove { "Remove" } else { "Rebuild from" }, list_text(t))
}

/// Rebuild from the first N (`old`: the tick and N), as stored before: Rebuild on (`now`: the tick
/// and the list) with 1 to N ticked, where Rebuild is off with nothing ticked. The old settings
/// stay as they were stored.
pub fn upgrade_rebuild(v: &mut Params, old: (usize, usize), now: (usize, usize)) {
    if !v.get(old.0).is_some_and(|x| x.choice() & 1 == 1) || v.len() <= now.0.max(now.1) {
        return;
    }
    if v[now.0].choice() & 1 == 1 || !ticked_of(v, now.1).is_empty() {
        return;
    }
    let n = v.get(old.1).map_or(1.0, |x| x.num()).round().max(1.0) as usize;
    v[now.0] = Value::Choice(1);
    v[now.1] = Value::Weights((1..=n).map(|c| c as f64).collect());
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::fourd::{Detector, Held};
    use crate::fourd::boxes::made_up::{read_scan, tiny_file};
    use crate::graph::{Absent, Asked, Boxes, Engine, FileId, FileSpec, Graph, InRef, Node, OnDisk, OutRef, Picture, Request, Slot, What, Wired};
    use crate::filters::{NoChannels, Stop};

    /// The settings, rebuilt from the first `rebuild` if given.
    fn settings(k: usize, region: usize, rebuild: Option<usize>) -> Params {
        let v = vec![Value::Num(k as f64), Value::Choice(region)];
        match rebuild {
            Some(n) => ticks(v, &(1..=n).collect::<Vec<_>>(), false),
            None => v,
        }
    }

    /// `v` with the settings after it at PCA's defaults, up to `n` of them.
    fn padded(mut v: Params, n: usize) -> Params {
        let d = FourDReduce::pca().params(&[]);
        while v.len() < n {
            v.push(d[v.len()].default.clone());
        }
        v
    }

    /// `v` rebuilt from the components `t` (from 1), kept or taken away.
    fn ticks(v: Params, t: &[usize], remove: bool) -> Params {
        let mut v = padded(v, FourDReduce::TICKED + 1);
        v[FourDReduce::REBUILD] = Value::Choice(1);
        v[FourDReduce::WAY] = Value::Choice(remove as usize);
        v[FourDReduce::TICKED] = Value::Weights(t.iter().map(|c| *c as f64).collect());
        v
    }

    fn with_poisson(v: Params, on: bool) -> Params {
        let mut v = padded(v, FourDReduce::POISSON + 1);
        v[FourDReduce::POISSON] = Value::Choice(on as usize);
        v
    }

    type Seen = Vec<(Quality, Made)>;

    fn run_on(def: &FourDReduce, scan: &Scan, v: &Params, pass: Pass, kept: &Slot, room: &(dyn Fn(u64) -> bool + Sync)) -> (Result<Made, FilterError>, Seen) {
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let mut seen = Vec::new();
        let made = def.run(&Job { inputs: &wired, v, wanted: &[true; 3], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept, room }, &mut |m, q| seen.push((q, m)));
        (made, seen)
    }

    fn image(d: &Option<Data>) -> &Image {
        match d {
            Some(Data::Image(i)) => i,
            _ => panic!("not an image"),
        }
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        let range = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(worst <= 1e-5 * range, "worst difference {worst} of a range {range}");
    }

    /// The pixels an Inside or Outside disc keeps, worked out from the detector's own disc and ring.
    fn kept_by(scan: &Scan, region: usize) -> Vec<bool> {
        let held = &scan.held;
        let (c, r) = bright_disc(&scan.disc_mean(), held.det).unwrap();
        let det = if region == 1 { Detector::ring(held.det, c[0], c[1], 0.0, r) } else { Detector::ring(held.det, c[0], c[1], FourDReduce::OUTSIDE_FROM * r, 1e6) };
        let mut kept = vec![false; held.det[0] * held.det[1]];
        det.pixels.iter().for_each(|(p, _)| kept[*p as usize] = true);
        kept
    }

    #[test]
    fn the_maps_and_patterns_are_what_the_maths_makes() {
        let path = tiny_file("pca");
        let scan = read_scan(&path);
        let held = scan.held.clone();
        let hot = scan.left_out.as_ref().map(|m| m.as_slice());
        for def in [FourDReduce::pca(), FourDReduce::nmf()] {
            let want = reduce::reduce(&held, def.method, 4, hot, &Stop::never()).unwrap();
            let (made, seen) = run_on(&def, &scan, &settings(4, 0, None), Pass::Full, &Slot::default(), &|_| true);
            let made = made.unwrap();
            assert!(seen.is_empty(), "one pass makes no interim result");
            let (maps, patterns) = (image(&made[0]), image(&made[1]));
            assert_eq!((maps.w, maps.h, maps.frames, patterns.w, patterns.h, patterns.frames), (8, 8, 4, 16, 16, 4));
            if def.method == Method::Pca {
                close(&maps.data.to_vec(), &want.maps.concat());
                close(&patterns.data.to_vec(), &want.patterns.concat());
            } else {
                // NMF's sums are added in an order that changes: the fit and the shares are as good.
                let got = reduce::run(&reduce::prepare(&held, held.bin, hot, &Stop::never()).unwrap(), Method::Nmf, 4, &Stop::never()).unwrap();
                assert!((got.misfit.unwrap() - want.misfit.unwrap()).abs() < 1e-3);
                assert_eq!(maps.data.to_vec().len(), want.maps.concat().len());
            }
            // Not ticked, the scan goes through.
            assert!(matches!(&made[2], Some(Data::FourD(s)) if Arc::ptr_eq(&s.held, &held)));
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn inside_and_outside_the_disc_leave_out_what_the_other_keeps_and_the_rim_between() {
        let path = tiny_file("pcaregion");
        let scan = read_scan(&path);
        let held = scan.held.clone();
        let (inside, outside) = (kept_by(&scan, 1), kept_by(&scan, 2));
        let rim = (0..inside.len()).filter(|p| !inside[*p] && !outside[*p]).count();
        assert!(rim > 0 && (0..inside.len()).all(|p| !(inside[p] && outside[p])));
        let hot = scan.left_out.as_ref().map(|m| m.as_slice());
        let (c, r) = bright_disc(&scan.disc_mean(), held.det).unwrap();
        for region in [1, 2] {
            let kept = if region == 1 { &inside } else { &outside };
            let mask = FourDReduce::region_mask(region, hot, held.det, c, r).unwrap();
            assert!((0..mask.len()).all(|p| mask[p] == (!kept[p] || hot.is_some_and(|h| h[p]))));
            let want = reduce::reduce(&held, Method::Pca, 3, Some(&mask), &Stop::never()).unwrap();
            let (made, _) = run_on(&FourDReduce::pca(), &scan, &settings(3, region, None), Pass::Full, &Slot::default(), &|_| true);
            let made = made.unwrap();
            close(&image(&made[0]).data.to_vec(), &want.maps.concat());
            close(&image(&made[1]).data.to_vec(), &want.patterns.concat());
            // What was left out is zero in every pattern.
            let patterns = image(&made[1]).data.to_vec();
            for f in 0..3 {
                assert!((0..256).all(|p| kept[p] || patterns[f * 256 + p] == 0.0));
            }
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn rebuilt_gives_the_same_detector_images_as_the_rebuilt_data() {
        let path = tiny_file("pcarebuilt");
        let scan = read_scan(&path);
        let want = reduce::reduce(&scan.held, Method::Pca, 4, scan.left_out.as_ref().map(|m| m.as_slice()), &Stop::never()).unwrap();
        let (made, _) = run_on(&FourDReduce::pca(), &scan, &settings(4, 0, Some(2)), Pass::Full, &Slot::default(), &|_| true);
        let Some(Data::FourD(s)) = &made.unwrap()[2] else { panic!("not a scan") };
        assert!(s.held.is_rebuilt() && s.full.is_none());
        let det = Detector::ring(s.held.det, 8.0, 8.0, 0.0, 5.0);
        let (got, expect) = (s.held.images(&[det.clone()]).remove(0), want.rebuilt(2).images(&[det]).remove(0));
        close(&got, &expect);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_binned_scan_gives_the_binned_result_first_and_the_full_size_one_after() {
        let path = tiny_file("pcabinned");
        let one = read_scan(&path);
        let raw = one.held.clone();
        let binned = Arc::new(raw.binned(2));
        let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out: None, left_out_full: None, ..one };
        let def = FourDReduce::pca();
        let (made, seen) = run_on(&def, &scan, &settings(3, 0, None), Pass::Full, &Slot::default(), &|_| true);
        let made = made.unwrap();
        assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), vec![Quality::Interim, Quality::Complete]);
        let quick = image(&seen[0].1[1]);
        assert_eq!((quick.w, quick.info.w, quick.part.step), (8, 16, 2));
        close(&quick.data.to_vec(), &reduce::reduce(&binned, Method::Pca, 3, None, &Stop::never()).unwrap().patterns.concat());
        let full = image(&made[1]);
        assert_eq!((full.w, full.part.step), (16, 1));
        close(&full.data.to_vec(), &reduce::reduce(&raw, Method::Pca, 3, None, &Stop::never()).unwrap().patterns.concat());
        close(&image(&made[0]).data.to_vec(), &reduce::reduce(&raw, Method::Pca, 3, None, &Stop::never()).unwrap().maps.concat());
        // The quick pass alone stops at the binned result.
        let (made, seen) = run_on(&def, &scan, &settings(3, 0, None), Pass::Quick, &Slot::default(), &|_| true);
        assert!(seen.is_empty() && image(&made.unwrap()[1]).w == 8);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// The scan's matrix as it is, positions by pattern pixels, without the pixels left out; with
    /// each value divided by the square roots of its position's and its pixel's totals if
    /// `poisson`. Also the pixels kept, and the factors (1 where not scaled).
    fn dense(scan: &Scan, poisson: bool) -> (Vec<Vec<f64>>, Vec<usize>, Vec<f64>, Vec<f64>) {
        let held = &scan.held;
        let cols: Vec<usize> = (0..held.det[0] * held.det[1]).filter(|p| !scan.left_out.as_ref().is_some_and(|m| m[*p])).collect();
        let a: Vec<Vec<f64>> = (0..held.scan[0] * held.scan[1]).map(|i| {
            let pat = held.pattern(i / held.scan[1], i % held.scan[1]);
            cols.iter().map(|&j| pat[j] as f64).collect()
        }).collect();
        let (n, p) = (a.len(), cols.len());
        let inv = |t: f64| if poisson && t > 0.0 { 1.0 / t.sqrt() } else if poisson { 0.0 } else { 1.0 };
        let rows: Vec<f64> = a.iter().map(|r| inv(r.iter().sum())).collect();
        let colf: Vec<f64> = (0..p).map(|j| inv((0..n).map(|i| a[i][j]).sum())).collect();
        let a = a.iter().enumerate().map(|(i, r)| r.iter().enumerate().map(|(j, v)| v * rows[i] * colf[j]).collect()).collect();
        (a, cols, rows, colf)
    }

    /// The eigenvalues of A^T A, largest first, and the first eigenvector.
    fn eigen(a: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
        let p = a[0].len();
        let mut g = faer::Mat::<f64>::zeros(p, p);
        for r in a {
            for j in 0..p {
                for k in 0..p {
                    g[(j, k)] += r[j] * r[k];
                }
            }
        }
        let e = g.self_adjoint_eigen(faer::Side::Lower).unwrap();
        let vals: Vec<f64> = (0..p).rev().map(|c| e.S().column_vector()[c]).collect();
        let first = (0..p).map(|j| e.U()[(j, p - 1)]).collect();
        (vals, first)
    }

    fn cosine(a: &[f64], b: &[f64]) -> f64 {
        let d: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        d.abs() / (a.iter().map(|x| x * x).sum::<f64>() * b.iter().map(|y| y * y).sum::<f64>()).sqrt()
    }

    /// The components the box last found.
    fn found(kept: &Slot) -> Arc<Reduced> {
        kept.get::<Last>().unwrap().cells[0].0.lock().unwrap().last.clone().unwrap().2
    }

    #[test]
    fn poisson_on_and_off_give_what_the_dense_maths_gives() {
        let path = tiny_file("poisson");
        let scan = read_scan(&path);
        for poisson in [false, true] {
            // PCA: each component's share and the first pattern, against the eigenvalues of the
            // matrix (centred when not Poisson-scaled, as the box's PCA is then).
            let kept = Slot::default();
            run_on(&FourDReduce::pca(), &scan, &with_poisson(settings(3, 0, None), poisson), Pass::Full, &kept, &|_| true).0.unwrap();
            let r = found(&kept);
            let (mut a, cols, _, colf) = dense(&scan, poisson);
            let n = a.len();
            if !poisson {
                for j in 0..cols.len() {
                    let m = a.iter().map(|r| r[j]).sum::<f64>() / n as f64;
                    a.iter_mut().for_each(|r| r[j] -= m);
                }
            }
            let (vals, first) = eigen(&a);
            let total: f64 = vals.iter().map(|v| v.max(0.0)).sum();
            for c in 0..2 {
                let want = vals[c] / total;
                assert!((r.weight[c] - want).abs() < 2e-3 * want.max(0.01), "Poisson {poisson}, component {c}: {} against {want}", r.weight[c]);
            }
            // The pattern in counts: scaled back by the square root of each pixel's total.
            let got: Vec<f64> = cols.iter().zip(&colf).map(|(&j, f)| r.patterns[0][j] as f64 * f).collect();
            assert!(cosine(&got, &first) > 0.999, "Poisson {poisson}: first pattern {}", cosine(&got, &first));
            assert_eq!(r.mean.as_ref().unwrap().iter().all(|v| *v == 0.0), poisson);
            // NMF: its misfit is that of the data scaled (or not) as asked, and the scan rebuilt is
            // in counts: the sum of each map times its pattern.
            let kept = Slot::default();
            let (made, _) = run_on(&FourDReduce::nmf(), &scan, &with_poisson(settings(3, 0, Some(3)), poisson), Pass::Full, &kept, &|_| true);
            let made = made.unwrap();
            let r = found(&kept);
            let (a, cols, rows, colf) = dense(&scan, poisson);
            let (mut err, mut size) = (0f64, 0f64);
            for (i, row) in a.iter().enumerate() {
                for (jj, &j) in cols.iter().enumerate() {
                    let m: f64 = (0..3).map(|c| r.maps[c][i] as f64 * r.patterns[c][j] as f64).sum();
                    err += (row[jj] - m * rows[i] * colf[jj]).powi(2);
                    size += row[jj].powi(2);
                }
            }
            let want = (err / size).sqrt();
            assert!((r.misfit.unwrap() - want).abs() < 1e-3, "Poisson {poisson}: misfit {:?} against {want}", r.misfit);
            let Some(Data::FourD(rb)) = &made[2] else { panic!("not a scan") };
            let (i, (y, x)) = (19, (2, 3));
            let pat = rb.held.pattern(y, x);
            for &j in cols.iter().take(40) {
                let m: f32 = (0..3).map(|c| r.maps[c][i] * r.patterns[c][j]).sum();
                assert!((pat[j] - m).abs() <= 1e-4 * m.abs().max(1.0), "rebuilt {} against {m}", pat[j]);
            }
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn the_matrix_and_the_components_are_kept_for_the_next_run() {
        let path = tiny_file("pcakept");
        let scan = read_scan(&path);
        let def = FourDReduce::pca();
        let kept = Slot::default();
        run_on(&def, &scan, &settings(3, 0, None), Pass::Full, &kept, &|_| true).0.unwrap();
        let first = kept.get::<Last>().unwrap();
        let (prep, reduced) = {
            let c = first.cells[0].0.lock().unwrap();
            (c.prep.clone().unwrap(), c.last.clone().unwrap().2)
        };
        assert!(kept.bytes() > 0);
        // Another rebuild count: the same components. Another count of them: the same matrix.
        run_on(&def, &scan, &settings(3, 0, Some(2)), Pass::Full, &kept, &|_| true).0.unwrap();
        {
            let c = first.cells[0].0.lock().unwrap();
            assert!(Arc::ptr_eq(c.prep.as_ref().unwrap(), &prep) && Arc::ptr_eq(&c.last.as_ref().unwrap().2, &reduced));
        }
        run_on(&def, &scan, &settings(5, 0, None), Pass::Full, &kept, &|_| true).0.unwrap();
        {
            let c = first.cells[0].0.lock().unwrap();
            assert!(Arc::ptr_eq(c.prep.as_ref().unwrap(), &prep) && c.last.as_ref().unwrap().0 == 5);
        }
        // Another region needs another matrix.
        run_on(&def, &scan, &settings(5, 1, None), Pass::Full, &kept, &|_| true).0.unwrap();
        assert!(!Arc::ptr_eq(first.cells[0].0.lock().unwrap().prep.as_ref().unwrap(), &prep));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn nmf_after_pca_uses_the_matrix_pca_made() {
        let path = tiny_file("pcashared");
        let scan = read_scan(&path);
        let (pca, nmf) = (Slot::default(), Slot::default());
        run_on(&FourDReduce::pca(), &scan, &settings(3, 0, None), Pass::Full, &pca, &|_| true).0.unwrap();
        run_on(&FourDReduce::nmf(), &scan, &settings(3, 0, None), Pass::Full, &nmf, &|_| true).0.unwrap();
        let prep = |s: &Slot| s.get::<Last>().unwrap().cells[0].0.lock().unwrap().prep.clone().unwrap();
        let first = prep(&pca);
        assert!(Arc::ptr_eq(&first, &prep(&nmf)));
        // Another region is another matrix. (On a graphics card the first may be let go for it.)
        run_on(&FourDReduce::nmf(), &scan, &settings(3, 1, None), Pass::Full, &nmf, &|_| true).0.unwrap();
        assert!(!Arc::ptr_eq(&first, &prep(&nmf)));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_copy_of_rebuilt_patterns_that_does_not_fit_says_so() {
        let path = tiny_file("pcaroom");
        let scan = read_scan(&path);
        let (made, _) = run_on(&FourDReduce::pca(), &scan, &settings(3, 0, Some(2)), Pass::Full, &Slot::default(), &|_| true);
        let Some(Data::FourD(rebuilt)) = &made.unwrap()[2] else { panic!("not a scan") };
        let again = FourDReduce::nmf();
        let (made, _) = run_on(&again, rebuilt, &settings(2, 0, None), Pass::Full, &Slot::default(), &|_| false);
        assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Not enough memory"));
        let (made, _) = run_on(&again, rebuilt, &settings(2, 0, None), Pass::Full, &Slot::default(), &|_| true);
        assert!(made.is_ok());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn the_cards_room_goes_to_the_matrices_used_most_lately() {
        // The whole matrix is 100: a first of 40 (used first), a second of 40, and a third of 60
        // arriving takes the room of whichever was used longest ago, and of the other if need be.
        let kept = [(0, 40, 1), (1, 40, 2)];
        assert_eq!(to_empty(&kept, 100, 20), Vec::<usize>::new());
        assert_eq!(to_empty(&kept, 100, 60), vec![0]);
        assert_eq!(to_empty(&kept, 100, 100), vec![0, 1]);
        assert_eq!(to_empty(&[(0, 40, 5), (1, 40, 2)], 100, 60), vec![1]);
        // Inside and Outside together are less than the whole: both stay.
        assert!(to_empty(&[(0, 30, 1)], 100, 50).is_empty());
        // The ledger empties the cells of one scan's patterns and no others.
        let data = ResultId::fresh();
        let cells: Vec<Arc<Cell>> = (0..3).map(|_| Arc::new(Cell::default())).collect();
        for c in &cells {
            c.0.lock().unwrap().last = Some((1, false, Arc::new(reduce::reduce(&read_tiny(), Method::Pca, 1, None, &Stop::never()).unwrap())));
        }
        on_card(data, &cells[0], 40);
        on_card(data, &cells[1], 40);
        on_card(ResultId::fresh(), &cells[2], 90);
        let mine = Arc::new(Cell::default());
        make_room(data, 100, 60, &mine);
        assert!(cells[0].0.lock().unwrap().last.is_none());
        assert!(cells[1].0.lock().unwrap().last.is_some() && cells[2].0.lock().unwrap().last.is_some());
        // The first used again is the later one: the second goes.
        cells[0].0.lock().unwrap().last = cells[2].0.lock().unwrap().last.clone();
        on_card(data, &cells[0], 40);
        make_room(data, 100, 60, &mine);
        assert!(cells[1].0.lock().unwrap().last.is_none() && cells[0].0.lock().unwrap().last.is_some());
    }

    fn read_tiny() -> Arc<Held> {
        let path = tiny_file("pcaledger");
        let held = read_scan(&path).held.clone();
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
        held
    }

    #[test]
    fn their_names_outputs_and_settings() {
        let boxes = Boxes::builtin();
        let (p, n) = (boxes.get("fourd_pca").expect("registered"), boxes.get("fourd_nmf").expect("registered"));
        assert_eq!((p.name(), n.name(), p.group(), p.main_input(), p.runs(&Vec::new()), p.frames(&Vec::new(), &[])), ("PCA", "NMF", "4D", Some(0), Runs::OnRun, Frames::Series { all_at_once: true }));
        let names = p.outputs(&Vec::new(), &[]).into_iter().map(|o| (o.name, o.kind)).collect::<Vec<_>>();
        assert_eq!(names, [("Maps".to_string(), DataKind::Image), ("Patterns".to_string(), DataKind::Image), ("Rebuilt".to_string(), DataKind::FourD)]);
        let labels = p.params(&[]).iter().map(|d| d.label).collect::<Vec<_>>();
        assert_eq!(labels, ["Components", "Region", "Rebuild from", "First components", "Poisson", "Rebuild", "Keep or remove", "Rebuild components"]);
        assert_eq!((p.components(), n.components(), p.bar()), (Some(("maps", "patterns")), Some(("maps", "patterns")), true));
        assert_eq!(p.summary(&settings(8, 1, None), &[]), "8 components, Inside disc");
        assert_eq!(n.summary(&with_poisson(settings(1, 0, Some(1)), true), &[]), "1 component, Whole pattern, Poisson, Rebuild from 1");
        assert_eq!(p.summary(&ticks(settings(8, 0, None), &[5, 1, 2, 3, 7, 8], false), &[]), "8 components, Whole pattern, Rebuild from 1–3, 5, 7, 8");
        assert_eq!(p.summary(&ticks(settings(8, 0, None), &[2], true), &[]), "8 components, Whole pattern, Remove 2");
        // Rebuild on with nothing ticked is no rebuild.
        assert_eq!((p.summary(&ticks(settings(8, 0, None), &[], false), &[]), p.default_output(&ticks(settings(8, 0, None), &[], false))), ("8 components, Whole pattern".to_string(), 0));
        assert_eq!(p.rebuild_settings(), Some((FourDReduce::REBUILD, FourDReduce::WAY, FourDReduce::TICKED, FourDReduce::OLD_REBUILD)));
        assert_eq!(n.summary(&with_poisson(settings(1, 0, None), false), &[]), "1 component, Whole pattern");
        assert_eq!(p.summary(&with_poisson(settings(2, 0, None), true), &[]), "2 components, Whole pattern, Poisson");
        // NMF is Poisson-scaled and PCA not, unless the setting says otherwise; a saved box
        // without the setting is read with its default.
        let defaults = |d: &Arc<dyn BoxDef>| d.params(&[]).into_iter().map(|p| p.default).collect::<Vec<_>>();
        assert_eq!((defaults(&p)[FourDReduce::POISSON].choice(), defaults(&n)[FourDReduce::POISSON].choice()), (0, 1));
        assert_eq!((p.default_output(&settings(8, 0, None)), p.default_output(&settings(8, 0, Some(3))), p.leaves_by(&settings(8, 0, Some(3)))), (0, 2, "rebuilt".to_string()));
        let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: Some((0.5, "nm".into())), det_step: Some((0.2, "mrad".into())), convergence: None, kv: None, quad: false }, v: Vec::new() }]];
        let shapes = p.shapes(&settings(5, 0, None), &feed);
        let (Shape::Image { info: a, frames: fa, .. }, Shape::Image { info: b, frames: fb, .. }, Shape::FourD { .. }) = (&shapes[0], &shapes[1], &shapes[2]) else { panic!("wrong shapes") };
        assert_eq!(((a.w, a.h, a.scale), fa, (b.w, b.h, b.scale), fb), ((8, 8, Some(0.5)), &5, (16, 16, Some(0.2)), &5));
        assert!(matches!(p.shapes(&settings(5, 0, None), &[])[0], Shape::Unknown(DataKind::Image)));
    }

    #[test]
    fn a_rebuild_from_a_set_is_the_sum_of_its_maps_times_patterns_and_remove_is_the_rest() {
        let path = tiny_file("pcaset");
        let scan = read_scan(&path);
        for def in [FourDReduce::pca(), FourDReduce::nmf()] {
            let kept = Slot::default();
            let v = with_poisson(ticks(settings(4, 0, None), &[1, 3], false), def.method == Method::Nmf);
            let (made, _) = run_on(&def, &scan, &v, Pass::Full, &kept, &|_| true);
            let Some(Data::FourD(keep)) = &made.unwrap()[2] else { panic!("not a scan") };
            let r = found(&kept);
            let none = vec![0f32; r.det[0] * r.det[1]];
            let mean = if def.method == Method::Pca { r.mean.clone().unwrap() } else { none.clone() };
            // Rebuilt: the mean (PCA) and components 1 and 3, each map times its pattern.
            for (y, x) in [(0, 0), (2, 3), (7, 5)] {
                let i = y * scan.held.scan[1] + x;
                let want: Vec<f32> = (0..mean.len()).map(|p| mean[p] + r.maps[0][i] * r.patterns[0][p] + r.maps[2][i] * r.patterns[2][p]).collect();
                close(&keep.held.pattern(y, x), &want);
            }
            // Remove: the data less what Keep gives without the mean, on every pattern pixel.
            let v = with_poisson(ticks(settings(4, 0, None), &[1, 3], true), def.method == Method::Nmf);
            let (made, _) = run_on(&def, &scan, &v, Pass::Full, &kept, &|_| true);
            let Some(Data::FourD(rest)) = &made.unwrap()[2] else { panic!("not a scan") };
            assert!(!rest.held.is_rebuilt() && rest.held.det == scan.held.det);
            for (y, x) in [(0, 0), (2, 3), (7, 5)] {
                let (data, kept_part) = (scan.held.pattern(y, x), keep.held.pattern(y, x));
                let want: Vec<f32> = (0..data.len()).map(|p| data[p] - (kept_part[p] - mean[p])).collect();
                close(&rest.held.pattern(y, x), &want);
            }
            // Remove that does not fit in memory says so.
            let (made, _) = run_on(&def, &scan, &v, Pass::Full, &kept, &|_| false);
            assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Not enough memory"));
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn an_old_rebuild_from_the_first_n_loads_as_those_ticked() {
        let def: Arc<dyn BoxDef> = Arc::new(FourDReduce::pca());
        let mut v = padded(vec![Value::Num(8.0), Value::Choice(0), Value::Choice(1), Value::Num(3.0)], FourDReduce::TICKED + 1);
        def.upgrade(&mut v);
        assert_eq!((v[FourDReduce::REBUILD].choice(), v[FourDReduce::WAY].choice(), v[FourDReduce::TICKED].numbers()), (1, 0, vec![1, 2, 3]));
        // Read once: ticks written since are kept.
        v[FourDReduce::TICKED] = Value::Weights(vec![2.0]);
        def.upgrade(&mut v);
        assert_eq!(v[FourDReduce::TICKED].numbers(), [2]);
        // Through a saved recipe: the old names read into the ticks.
        let mut g = Graph::default();
        let mut old = padded(vec![Value::Num(8.0), Value::Choice(0), Value::Choice(1), Value::Num(2.0)], FourDReduce::TICKED + 1);
        old[FourDReduce::REBUILD] = Value::Choice(0);
        g.add(Node::new(What::Box(def.clone()), old));
        let json = crate::graph::Recipe::new(g).to_json(&crate::graph::Hooks::plain());
        let back = crate::graph::Recipe::from_json(&json, &Boxes::builtin(), &crate::graph::Hooks::plain()).unwrap();
        let v = &back.graph().nodes()[0].v;
        assert_eq!((v[FourDReduce::REBUILD].choice(), v[FourDReduce::TICKED].numbers()), (1, vec![1, 2]));
        // Nothing to read when the old tick was off.
        let mut v = padded(vec![Value::Num(8.0)], FourDReduce::TICKED + 1);
        def.upgrade(&mut v);
        assert_eq!((v[FourDReduce::REBUILD].choice(), v[FourDReduce::TICKED].numbers()), (0, Vec::<usize>::new()));
        assert_eq!(list_text(&[1, 2, 4, 5, 6, 9]), "1, 2, 4–6, 9");
    }

    /// A graph of the tiny file's scan into a PCA box, and the engine that runs it.
    fn engine_rig(name: &str) -> (std::path::PathBuf, Graph, crate::graph::BoxId, Arc<dyn crate::graph::Files>) {
        let path = tiny_file(name);
        let file = Node::new(What::File(FileSpec::Fixed(FileId { key: 1, path: path.clone(), version: 0 })), Vec::new());
        let pca = Node::new(What::Box(Arc::new(FourDReduce::pca())), settings(3, 0, None));
        let (file_id, pca_id) = (file.id, pca.id);
        let mut graph = Graph::default();
        graph.add(file);
        graph.add(pca);
        graph.connect(OutRef::new(file_id, "4D scan"), DataKind::FourD, InRef { node: pca_id, input: "scan" }).unwrap();
        (path, graph, pca_id, Arc::new(OnDisk::new()))
    }

    #[test]
    fn run_makes_every_component_at_once_and_a_frame_of_them_is_asked_for() {
        let (path, graph, pca, files) = engine_rig("pcaengine");
        let e = Engine::new(1 << 28, Box::new(|| {}));
        let graph = Arc::new(graph);
        let ask = |outs: &[(&str, usize)]| Request {
            graph: graph.clone(),
            files: files.clone(),
            following: None,
            pictures: outs.iter().map(|(o, frame)| Picture { asks: vec![Asked::Output(OutRef::new(pca, o))], frame: *frame, on_screen: None }).collect(),
            settled: true,
        };
        let wait = |ok: &dyn Fn(&crate::graph::Results) -> bool| {
            let t = Instant::now();
            loop {
                if let Some(r) = e.poll().filter(|r| ok(r)) {
                    return r;
                }
                assert!(t.elapsed() < Duration::from_secs(60), "gave up waiting for results that fit");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        // Not run: no maps.
        e.submit(ask(&[("maps", 0)]));
        wait(&|r| r.shown.len() == 1 && matches!(r.shown[0].data, Err(Absent::NotRun)));
        e.run(pca);
        let r = wait(&|r| r.shown.len() == 1 && r.shown[0].data.is_ok() && r.shown[0].full);
        let Ok(Data::Image(maps)) = &r.shown[0].data else { panic!("no maps") };
        assert_eq!((maps.w, maps.h, maps.frames), (8, 8, 1));
        // The third component.
        e.submit(ask(&[("maps", 2)]));
        let r = wait(&|r| r.shown.len() == 1 && r.shown[0].data.is_ok() && r.shown[0].full);
        let Ok(Data::Image(third)) = &r.shown[0].data else { panic!("no maps") };
        let scan = read_scan(&path);
        let want = reduce::reduce(&scan.held, Method::Pca, 3, scan.left_out.as_ref().map(|m| m.as_slice()), &Stop::never()).unwrap();
        close(&third.data.to_vec(), &want.maps[2]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_changed_rebuild_gives_the_new_rebuilt_scan_without_a_run_and_a_changed_count_waits_for_run() {
        let (path, mut graph, pca, files) = engine_rig("pcareadout");
        let def = FourDReduce::pca();
        let searches = def.searches.clone();
        graph.set_def(pca, Arc::new(def));
        let e = Engine::new(1 << 28, Box::new(|| {}));
        let scan = read_scan(&path);
        let held = scan.held.clone();
        let runs = || searches.load(Ordering::Relaxed);
        let ask = |graph: &Graph, output: &str| Request {
            graph: Arc::new(graph.clone()),
            files: files.clone(),
            following: None,
            pictures: vec![Picture { asks: vec![Asked::Output(OutRef::new(pca, output))], frame: 0, on_screen: None }],
            settled: true,
        };
        let wait = |ok: &dyn Fn(&crate::graph::Results) -> bool| {
            let t = Instant::now();
            let mut last = String::new();
            loop {
                let polled = e.poll();
                if polled.as_ref().is_some_and(|r| ok(r)) {
                    return polled.unwrap();
                }
                if let Some(r) = &polled {
                    last = format!("{:?}", r.shown.iter().map(|s| s.data.as_ref().map(|d| d.kind()).map_err(|a| format!("{a:?}"))).collect::<Vec<_>>());
                }
                assert!(t.elapsed() < Duration::from_secs(20), "gave up waiting: last {last}");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        let rebuilt_from = |r: &crate::graph::Results| match &r.shown[0].data {
            Ok(Data::FourD(s)) if s.held.is_rebuilt() => Some(s.held.clone()),
            _ => None,
        };
        let mut graph = graph;
        e.submit(ask(&graph, "maps"));
        wait(&|r| r.shown.len() == 1 && matches!(r.shown[0].data, Err(Absent::NotRun)));
        e.run(pca);
        wait(&|r| r.shown.len() == 1 && r.shown[0].data.is_ok() && r.shown[0].full);
        assert_eq!(runs(), 1);
        // Rebuild from 2 and then 1: each gives its rebuilt scan with no new search for components.
        let mut got = Vec::new();
        for n in [2, 1] {
            graph.set(pca, with_poisson(settings(3, 0, Some(n)), false));
            e.submit(ask(&graph, "rebuilt"));
            let r = wait(&|r| r.shown.len() == 1 && rebuilt_from(r).is_some() && r.shown[0].full);
            got.push(rebuilt_from(&r).unwrap());
        }
        assert_eq!(runs(), 1);
        let want = |n: usize| reduce::reduce(&held, Method::Pca, 3, scan.left_out.as_ref().map(|m| m.as_slice()), &Stop::never()).unwrap().rebuilt(n);
        let det = Detector::ring(held.det, 8.0, 8.0, 0.0, 5.0);
        for (g, n) in got.iter().zip([2, 1]) {
            close(&g.images(&[det.clone()]).remove(0), &want(n).images(&[det.clone()]).remove(0));
        }
        // Another count of components waits for Run.
        graph.set(pca, with_poisson(settings(4, 0, Some(1)), false));
        e.submit(ask(&graph, "maps"));
        wait(&|r| r.shown.len() == 1 && matches!(r.shown[0].data, Err(Absent::NotRun)));
        assert_eq!(runs(), 1);
        e.run(pca);
        wait(&|r| r.shown.len() == 1 && r.shown[0].data.is_ok() && r.shown[0].full);
        assert_eq!(runs(), 2);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
