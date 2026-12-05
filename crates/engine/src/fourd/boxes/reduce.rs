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
#[path = "reduce_tests.rs"]
mod tests;
