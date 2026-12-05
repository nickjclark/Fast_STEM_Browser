//! The 4D filters box: heal, centring, binning, and changes to the pixels left out, made to the
//! patterns a scan holds before anything is made from them.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::fourd::mask::{self, Cross, Fill, Marks};
use crate::fourd::{Detector, Held, bright_disc, prep};
use crate::graph::{BoxDef, Data, DataKind, Feed, In, InputDef, Job, Made, OutputDef, Runs, Scan, Shape};
use crate::filters::{FilterError, Kind, ParamDef, Params, Quality, Unit, Value};
use crate::ResultId;

/// A scan with its patterns healed, centred, binned, and its pattern pixels to leave out chosen.
///
/// The scan comes with its own mask (the file's, the cross, hot and blinking pixels). Here Hot
/// pixels finds them again and adds them; Cross on Auto keeps the scan's cross, Off takes it out
/// of the mask, On puts one `Width` pixels either side of the middle in its place. Heal fills
/// every pixel left out from its kept neighbours in each pattern, before centring and binning:
/// after it nothing is left out.
pub struct Prepare;

impl Prepare {
    pub const SCAN: &'static str = "scan";
    pub const OUT: &'static str = "scan";
    /// The places of its settings.
    pub const HOT: usize = 0;
    pub const CENTRE: usize = 1;
    pub const BIN: usize = 2;
    pub const CROSS: usize = 3;
    pub const WIDTH: usize = 4;
    pub const HEAL: usize = 5;
    pub const BINS: &'static [&'static str] = &["Off", "2 × 2", "4 × 4"];
    pub const CROSSES: &'static [&'static str] = &["Auto", "Off", "On"];

    fn on(v: &Params, i: usize) -> bool {
        v.get(i).is_some_and(|v| v.choice() & 1 == 1)
    }

    /// The binning the Bin setting asks for: 1, 2 or 4.
    pub fn bin_of(v: &Params) -> usize {
        match v.get(Self::BIN).map_or(0, |v| v.choice()) {
            1 => 2,
            2 => 4,
            _ => 1,
        }
    }

    /// The cross: the scan's own on Auto, none on Off, `Width` pixels either side of the middle
    /// of full patterns `full` on On.
    fn cross_of(v: &Params, scan: Option<Cross>, full: [usize; 2]) -> Option<Cross> {
        match v.get(Self::CROSS).map_or(0, |v| v.choice()) {
            1 => None,
            2 => {
                let w = 2.0 * v.get(Self::WIDTH).map_or(1.0, |v| v.num()).round().clamp(1.0, 8.0);
                Some(Cross { width: w, height: w, ..Cross::middle(full) })
            }
            _ => scan,
        }
    }

    fn copies(v: &Params) -> bool {
        Self::on(v, Self::CENTRE) || Self::bin_of(v) > 1 || Self::on(v, Self::HEAL)
    }
}

/// The copy the box made last, and what it was made from, so that the pixels left out can
/// change without the patterns being copied again.
struct Copied {
    from: ResultId,
    from_full: Option<ResultId>,
    centre: bool,
    bin: usize,
    /// The pixels healed, when healed.
    healed: Option<Vec<bool>>,
    held: Arc<Held>,
    full: Option<Arc<Held>>,
    /// Each pattern's shift, when centred (held pixels).
    shift: Option<Vec<(f64, f64)>>,
}

impl Copied {
    fn bytes(&self) -> u64 {
        self.held.held_bytes() + self.full.as_ref().map_or(0, |f| f.held_bytes())
    }
}

/// The scan's marks with this box's changes: its cross in place of the scan's, and hot pixels
/// found again on the finest patterns `finest` if `hot`. None if nothing is left out.
fn marks_with(scan: &Scan, finest: &Held, v: &Params, hot: bool) -> Option<Marks> {
    let full = [finest.det[0] * finest.bin, finest.det[1] * finest.bin];
    let base = scan.marks.as_deref().cloned().filter(|m| m.det[0] * m.bin == full[0] && m.det[1] * m.bin == full[1]).unwrap_or(Marks { det: finest.det, bin: finest.bin, kind: vec![0; finest.det[0] * finest.det[1]] });
    let cross = Prepare::cross_of(v, scan.cross, full).map(|c| c.covers(base.det, base.bin));
    let mut m = base.with(mask::CROSS, cross.as_deref());
    if hot && m.det == finest.det {
        let found = prep::hot_pixels(&finest.mean, finest.det, 5.0);
        for (k, h) in m.kind.iter_mut().zip(found) {
            if h && *k == 0 {
                *k = mask::HOT;
            }
        }
    }
    m.kind.iter().any(|k| *k != 0).then_some(m)
}

impl BoxDef for Prepare {
    fn id(&self) -> &'static str {
        "prepare"
    }
    fn name(&self) -> &'static str {
        "4D filters"
    }
    fn group(&self) -> &'static str {
        "4D"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::SCAN, name: "4D scan", kind: DataKind::FourD, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::OUT.to_string(), name: "4D scan".to_string(), kind: DataKind::FourD }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Hot pixels", kind: Kind::Flags(&["Hot pixels"]), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Centre", kind: Kind::Flags(&["Centre"]), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Bin", kind: Kind::Choice(Self::BINS), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Cross", kind: Kind::Choice(Self::CROSSES), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Width", kind: Kind::Num { min: 1.0, max: 8.0, log: false, int: true, unit: Unit::Px }, default: Value::Num(1.0), show_if: Some((Self::CROSS, &[2])) },
            ParamDef { label: "Heal", kind: Kind::Flags(&["Heal"]), default: Value::Choice(0), show_if: None },
        ]
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        let b = Self::bin_of(v);
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::FourD { scan, det, scan_step, det_step, convergence, kv, quad }) => Shape::FourD {
                scan: *scan,
                det: [det[0] / b, det[1] / b],
                scan_step: scan_step.clone(),
                det_step: det_step.as_ref().map(|(s, u)| (s * b as f64, u.clone())),
                convergence: *convergence,
                kv: *kv,
                quad: *quad,
            },
            _ => Shape::Unknown(DataKind::FourD),
        }]
    }

    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(In::One(Data::FourD(scan))) = job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if !job.wanted.first().copied().unwrap_or(false) {
            return Ok(vec![None]);
        }
        job.stop.check()?;
        let failed = |e: String| if job.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let (hot, centre, bin, heal) = (Self::on(job.v, Self::HOT), Self::on(job.v, Self::CENTRE), Self::bin_of(job.v), Self::on(job.v, Self::HEAL));
        let raw = &scan.held;
        let finest = scan.full.as_ref().unwrap_or(raw);
        let full_det = [finest.det[0] * finest.bin, finest.det[1] * finest.bin];
        let cross = Self::cross_of(job.v, scan.cross, full_det);
        // The pixels left out of the patterns as they come in, with this box's changes.
        let marks = marks_with(scan, finest, job.v, hot);
        if let Some(s) = job.slow {
            let c = marks.as_ref().map_or([0; 4], |m| m.counts());
            s.lock().unwrap().text = format!("Left out: cross {}, hot {}, blinking {}", c[1], c[2], c[3]);
        }
        let on = |m: &Option<Marks>, h: &Held| m.as_ref().and_then(|m| m.on(h.det, h.bin)).map(Arc::new);
        if !Self::copies(job.v) {
            let (left_out, left_out_full) = (on(&marks, raw), scan.full.as_ref().and_then(|f| on(&marks, f)));
            return Ok(vec![Some(Data::FourD(Scan { left_out, left_out_full, marks: marks.map(Arc::new), cross, ..scan.clone() }))]);
        }
        let mask_in = marks.as_ref().and_then(|m| m.on(raw.det, raw.bin));
        let healed = if heal { mask_in.clone().filter(|m| m.iter().any(|v| *v)) } else { None };
        let kept = job.kept.get::<Copied>();
        let same = |k: &Copied| k.from == raw.id() && k.from_full == scan.full.as_ref().map(|f| f.id()) && k.centre == centre && k.bin == bin && k.healed == healed;
        let (held, full, shift) = match kept.filter(|k| same(k)) {
            // The same patterns, made the same: only the pixels left out change.
            Some(k) => (k.held.clone(), k.full.clone(), k.shift.clone()),
            None => {
                if !(job.room)(copy_size(scan, centre || bin > 1, bin, heal)) {
                    return Err(FilterError::Msg("Not enough memory".into()));
                }
                job.progress.store(0, Ordering::Relaxed);
                // Healed first: centring and binning then move and add whole patterns. Patterns
                // in memory that are centred or binned are healed in their new copy (the same
                // numbers, no healed copy of them all at full size); otherwise a healed copy is made
                // (full-size frames are healed as they are read, with no copy).
                let fill = healed.as_ref().map(|m| Arc::new(Fill::of(m, raw.det)));
                let after = fill.is_some() && raw.in_memory() && (centre || bin > 1);
                let healed_raw = match &fill {
                    Some(f) if !after => {
                        *job.note.lock().unwrap() = Some("Healing patterns".into());
                        Some(Arc::new(raw.healed_while(f, job.stop).ok_or(FilterError::Cancelled)?))
                    }
                    _ => None,
                };
                let from: &Arc<Held> = healed_raw.as_ref().unwrap_or(raw);
                job.progress.store(150, Ordering::Relaxed);
                let mut shift: Option<Vec<(f64, f64)>> = None;
                let made = if centre {
                    *job.note.lock().unwrap() = Some("Centring patterns".into());
                    // The pixels left out do not count where each pattern's disc is.
                    let m = if healed_raw.is_some() { None } else { mask_in.as_deref() };
                    let (c, r) = bright_disc(&mask::mean_without(&from.mean, from.det, m), from.det).ok_or_else(|| FilterError::Msg("No bright disc".into()))?;
                    let disc = Detector::ring(from.det, c[0], c[1], 0.0, r).without(m);
                    let s = prep::descan(from, &disc);
                    job.stop.check()?;
                    job.progress.store(250, Ordering::Relaxed);
                    // Centred and binned in one pass, without a centred copy.
                    let h = from.shifted_binned_while(&s, bin, job.stop);
                    shift = Some(s);
                    h.map(Arc::new)
                } else if bin > 1 {
                    *job.note.lock().unwrap() = Some("Binning patterns".into());
                    from.binned_while(bin, job.stop).map(Arc::new)
                } else {
                    Some(from.clone())
                };
                drop(healed_raw);
                let made = made.ok_or(FilterError::Cancelled)?;
                job.progress.store(400, Ordering::Relaxed);
                let made = match Arc::try_unwrap(made) {
                    Ok(mut h) => {
                        if let (true, Some(f)) = (after, &fill) {
                            *job.note.lock().unwrap() = Some("Healing patterns".into());
                            h.heal_made_from(raw, f, shift.as_deref(), bin, job.stop).map_err(failed)?;
                        }
                        Arc::new(totalled(h, job.stop).map_err(failed)?)
                    }
                    // Nothing to heal, nor centre or bin: the patterns as they came.
                    Err(same) => same,
                };
                // The binned copy is there to show while the full-size one is made.
                let early = if healed.is_some() { None } else { moved_marks(&marks, shift.as_deref(), raw.bin).as_ref().and_then(|m| m.on(made.det, made.bin)).map(Arc::new) };
                emit(vec![Some(Data::FourD(Scan { held: made.clone(), full: None, left_out: early, left_out_full: None, marks: None, cross, ..scan.clone() }))], Quality::Interim);
                let full = match &scan.full {
                    Some(rf) => {
                        *job.note.lock().unwrap() = Some("Full-size copy".into());
                        let mut hf: Option<Held> = None;
                        if healed.is_some() {
                            let m = marks.as_ref().and_then(|m| m.on(rf.det, rf.bin)).unwrap_or_else(|| vec![false; rf.det[0] * rf.det[1]]);
                            hf = Some(rf.healed_while(&Arc::new(Fill::of(&m, rf.det)), job.stop).ok_or(FilterError::Cancelled)?);
                        }
                        if let Some(s) = &shift {
                            let b = (raw.bin / rf.bin.max(1)).max(1) as f64;
                            let moved: Vec<(f64, f64)> = s.iter().map(|(x, y)| (x * b, y * b)).collect();
                            hf = Some(hf.as_ref().unwrap_or(rf).shifted_while(&moved, job.stop).ok_or(FilterError::Cancelled)?);
                        }
                        job.progress.store(700, Ordering::Relaxed);
                        if bin > 1 {
                            hf = Some(hf.as_ref().unwrap_or(rf).binned_while(bin, job.stop).ok_or(FilterError::Cancelled)?);
                        }
                        match hf {
                            Some(h) => Some(Arc::new(totalled(h, job.stop).map_err(failed)?)),
                            None => Some(rf.clone()),
                        }
                    }
                    None => None,
                };
                job.stop.check()?;
                let copied = Copied { from: raw.id(), from_full: scan.full.as_ref().map(|f| f.id()), centre, bin, healed: healed.clone(), held: made.clone(), full: full.clone(), shift: shift.clone() };
                job.kept.put(copied.bytes(), copied);
                (made, full, shift)
            }
        };
        job.progress.store(1000, Ordering::Relaxed);
        // Healed, nothing is left out; centred, a pixel is left out where it is in any pattern.
        let out_marks = if heal { None } else { moved_marks(&marks, shift.as_deref(), raw.bin) };
        let (left_out, left_out_full) = (on(&out_marks, &held), full.as_ref().and_then(|f| on(&out_marks, f)));
        let cross = if heal { None } else { cross };
        let out = vec![Some(Data::FourD(Scan { held, full, left_out, left_out_full, marks: out_marks.map(Arc::new), cross, ..scan.clone() }))];
        // Handed over as final too: a box run to its end (a save, Batch) counts by that alone.
        emit(out.clone(), Quality::Complete);
        Ok(out)
    }

    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        let mut parts: Vec<String> = Vec::new();
        if Self::on(v, Self::HEAL) {
            parts.push("Heal".into());
        }
        if Self::on(v, Self::HOT) {
            parts.push("Hot pixels".into());
        }
        if Self::on(v, Self::CENTRE) {
            parts.push("Centre".into());
        }
        let b = Self::bin_of(v);
        if b > 1 {
            parts.push(format!("Bin {b} × {b}"));
        }
        match v.get(Self::CROSS).map_or(0, |v| v.choice()) {
            1 => parts.push("No cross".into()),
            2 => parts.push("Cross".into()),
            _ => {}
        }
        if parts.is_empty() { "Off".to_string() } else { parts.join(", ") }
    }
    fn main_input(&self) -> Option<usize> {
        Some(0)
    }
    fn runs(&self, v: &Params) -> Runs {
        if Self::copies(v) { Runs::Background } else { Runs::WithRequest }
    }
}

/// Memory the box's copies take at most: the held patterns centred or binned `bin` more, and
/// a healed copy of them (none for full-size frames, healed as they are read).
fn copy_size(scan: &Scan, moved: bool, bin: usize, heal: bool) -> u64 {
    let made = if moved { scan.cube.held_size(scan.held.bin * bin) } else { 0 };
    let healed = if heal && scan.held.full_from_file().is_none() { scan.held.held_bytes() } else { 0 };
    made + healed
}

/// `marks` moved as the patterns were centred by `shift` (in pixels of patterns binned `bin`).
fn moved_marks(marks: &Option<Marks>, shift: Option<&[(f64, f64)]>, bin: usize) -> Option<Marks> {
    let m = marks.as_ref()?;
    match shift {
        Some(s) => {
            let k = bin as f64 / m.bin.max(1) as f64;
            let whole: Vec<(i64, i64)> = s.iter().map(|(x, y)| ((x.round() * k) as i64, (y.round() * k) as i64)).collect();
            Some(m.moved(&whole))
        }
        None => Some(m.clone()),
    }
}

/// `held` with its totals added up (a pass over every frame of full-size ones).
fn totalled(held: Held, stop: &crate::filters::Stop) -> Result<Held, String> {
    let totals = held.totals_while(stop)?;
    Ok(held.with_totals(totals))
}

#[cfg(test)]
#[path = "prepare_tests.rs"]
mod tests;
