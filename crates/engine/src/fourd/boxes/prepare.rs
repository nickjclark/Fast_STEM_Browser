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
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32};

    use super::*;
    use crate::fourd::boxes::made_up::{read_scan, tiny_file};
    use crate::graph::{Pass, Slot, Wired};
    use crate::filters::{NoChannels, Stop};

    fn settings(hot: bool, centre: bool, bin: usize, cross: usize, width: f64) -> Params {
        vec![Value::Choice(hot as usize), Value::Choice(centre as usize), Value::Choice(bin), Value::Choice(cross), Value::Num(width), Value::Choice(0)]
    }

    fn healing(centre: bool, bin: usize) -> Params {
        let mut v = settings(false, centre, bin, 0, 1.0);
        v[Prepare::HEAL] = Value::Choice(1);
        v
    }

    fn run_on(scan: &Scan, v: &Params, kept: &Slot, room: &(dyn Fn(u64) -> bool + Sync), stop: &Stop) -> (Result<Made, FilterError>, Vec<Scan>) {
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let (progress, note) = (AtomicU32::new(0), Mutex::new(None));
        let mut seen = Vec::new();
        let made = Prepare.run(&Job { inputs: &wired, v, wanted: &[true], pass: Pass::Full, frame: 0, stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept, room }, &mut |m, q| {
            if q == Quality::Complete {
                return;
            }
            if let Some(Some(Data::FourD(s))) = m.into_iter().next() {
                seen.push(s);
            }
        });
        (made, seen)
    }

    fn made_scan(made: Result<Made, FilterError>) -> Scan {
        match made.ok().and_then(|m| m.into_iter().next().flatten()) {
            Some(Data::FourD(s)) => s,
            _ => panic!("no scan"),
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The images of a few detectors on `held`, for comparing two copies of the same patterns.
    fn images(held: &Held) -> Vec<Vec<u32>> {
        let all = held.det[0] * held.det[1];
        let sum = Detector { pixels: (0..all as u32).map(|p| (p, 1.0)).collect() };
        let disc = Detector::ring(held.det, held.det[1] as f64 / 2.0, held.det[0] as f64 / 2.0, 0.0, held.det[1] as f64 / 3.0);
        let ring = Detector::ring(held.det, held.det[1] as f64 / 2.0, held.det[0] as f64 / 2.0, held.det[1] as f64 / 5.0, held.det[1] as f64 / 2.0);
        held.images(&[sum, disc, ring]).iter().map(|i| bits(i)).collect()
    }

    /// The tiny scan's own mask: its one hot pixel, at row 3, column 2.
    const HOT: usize = 3 * 16 + 2;

    /// What the maths makes of the patterns with centring and binning: the patterns as held and
    /// the pixels left out of them (the hot pixel wherever any pattern's shift takes it).
    fn by_the_maths(scan: &Scan, centre: bool, bin: usize) -> (Arc<Held>, Vec<bool>) {
        let raw = &scan.held;
        let stop = Stop::never();
        let mask = scan.left_out.as_ref().unwrap().to_vec();
        let mut shifts = vec![(0i64, 0i64)];
        let held = if centre {
            let (c, r) = bright_disc(&mask::mean_without(&raw.mean, raw.det, Some(&mask)), raw.det).unwrap();
            let shift = prep::descan(raw, &Detector::ring(raw.det, c[0], c[1], 0.0, r).without(Some(&mask)));
            shifts = shift.iter().map(|(x, y)| (x.round() as i64, y.round() as i64)).collect();
            raw.shifted_binned_while(&shift, bin, &stop).unwrap()
        } else {
            raw.binned_while(bin, &stop).unwrap()
        };
        let held = Arc::new(held);
        // The hot pixel at (2, 3) shows at p where p + shift is it.
        let mut out = vec![false; held.det[0] * held.det[1]];
        for (sx, sy) in shifts {
            let (x, y) = (2 - sx, 3 - sy);
            if (0..16).contains(&x) && (0..16).contains(&y) {
                out[(y as usize / bin) * held.det[1] + x as usize / bin] = true;
            }
        }
        (held, out)
    }

    #[test]
    fn the_scan_comes_with_its_hot_pixel_left_out() {
        let path = tiny_file("own");
        let scan = read_scan(&path);
        let m = scan.left_out.as_ref().expect("a mask");
        assert_eq!((0..256).filter(|p| m[*p]).collect::<Vec<_>>(), vec![HOT]);
        assert_eq!(scan.marks.as_ref().unwrap().counts(), [0, 0, 1, 0]);
        assert_eq!(scan.cross, None);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn each_filter_gives_the_patterns_the_maths_makes() {
        let path = tiny_file("maths");
        let scan = read_scan(&path);
        let room = |_: u64| true;
        let stop = Stop::never();
        for (centre, bin) in [(true, 1), (false, 2), (true, 2)] {
            let (want, mask) = by_the_maths(&scan, centre, bin);
            let (made, seen) = run_on(&scan, &settings(false, centre, if bin == 2 { 1 } else { 0 }, 0, 1.0), &Slot::default(), &room, &stop);
            let out = made_scan(made);
            assert_eq!((out.held.det, out.held.bin), (want.det, want.bin), "{centre} {bin}");
            assert_eq!(images(&out.held), images(&want), "{centre} {bin}");
            assert_eq!(out.left_out.as_ref().map(|m| m.to_vec()), Some(mask), "{centre} {bin}");
            // A copy is shown binned first, with no full-size one yet.
            assert_eq!(seen.len(), 1);
            // Its totals are there.
            assert_eq!(bits(&out.held.totals_while(&stop).unwrap()), bits(&out.held.totals()));
        }
        // Nothing copied: the scan's own mask, passed on.
        let out = made_scan(run_on(&scan, &settings(false, false, 0, 0, 1.0), &Slot::default(), &room, &stop).0);
        assert!(Arc::ptr_eq(&out.held, &scan.held));
        assert_eq!(out.left_out, scan.left_out);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn heal_fills_the_pixels_left_out_from_their_neighbours_and_leaves_nothing_out() {
        let path = tiny_file("heal");
        let scan = read_scan(&path);
        let (room, stop) = (|_: u64| true, Stop::never());
        let out = made_scan(run_on(&scan, &healing(false, 0), &Slot::default(), &room, &stop).0);
        assert!(out.left_out.is_none() && out.marks.is_none());
        let fill = Fill::of(scan.left_out.as_ref().unwrap(), scan.held.det);
        for (y, x) in [(0, 0), (3, 5), (7, 7)] {
            let raw = scan.held.pattern(y, x);
            let got = out.held.pattern(y, x);
            let want = fill.filled(&raw);
            // Whole numbers, rounded.
            assert_eq!(got, want.iter().map(|v| v.round()).collect::<Vec<_>>());
            assert!(got[HOT] < 2000.0 && raw[HOT] == 60000.0);
        }
        // Healed then centred: centring sees no hot pixel, and nothing is left out.
        let both = made_scan(run_on(&scan, &healing(true, 1), &Slot::default(), &room, &stop).0);
        assert!(both.left_out.is_none() && both.held.bin == 2);
        // The same as healing every pattern first (in numbers, not rounded) and then centring by
        // the shifts found leaving the pixels out, to within the rounding of each binned value.
        let raw = &scan.held;
        let mask = scan.left_out.as_ref().unwrap();
        let (c, r) = bright_disc(&mask::mean_without(&raw.mean, raw.det, Some(mask)), raw.det).unwrap();
        let shift = prep::descan(raw, &Detector::ring(raw.det, c[0], c[1], 0.0, r).without(Some(mask)));
        let floats = Held::from_f32(raw.scan, raw.det, raw.runs());
        let want = floats.healed_while(&Arc::new(fill.clone()), &stop).unwrap().shifted_binned_while(&shift, 2, &stop).unwrap();
        for (y, x) in [(0, 0), (2, 6), (7, 7)] {
            let (g, w) = (both.held.pattern(y, x), want.pattern(y, x));
            assert!(g.iter().zip(&w).all(|(a, b)| (a - b).abs() <= 0.5 + 1e-3), "{y} {x}: {g:?} against {w:?}");
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_copying_run_ends_with_its_result_handed_over_as_final() {
        // A save or Batch runs the box to its end and keeps only what is handed over as final.
        let path = tiny_file("final");
        let scan = read_scan(&path);
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let (progress, note) = (AtomicU32::new(0), Mutex::new(None));
        let (kept, room, stop) = (Slot::default(), |_: u64| true, Stop::never());
        let v = settings(false, false, 2, 0, 1.0);
        let mut qualities = Vec::new();
        let made = Prepare.run(&Job { inputs: &wired, v: &v, wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &kept, room: &room }, &mut |_, q| qualities.push(q));
        assert!(made.is_ok());
        assert_eq!(qualities.last(), Some(&Quality::Complete));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn the_full_size_copy_is_centred_and_binned_like_the_held_one() {
        let path = tiny_file("full");
        let one = read_scan(&path);
        let raw = one.held.clone();
        let binned = Arc::new(raw.binned(2));
        let left_out = one.marks.as_ref().and_then(|m| m.on(binned.det, binned.bin)).map(Arc::new);
        let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out, left_out_full: one.left_out.clone(), ..one };
        let room = |_: u64| true;
        let (made, seen) = run_on(&scan, &settings(true, true, 1, 0, 1.0), &Slot::default(), &room, &Stop::never());
        let out = made_scan(made);
        assert_eq!(seen.len(), 1);
        assert!(seen[0].full.is_none() && seen[0].held.id() == out.held.id());
        // The held copy: centred and binned 2 x 2 again from the binned patterns.
        let mask = scan.left_out.as_ref().unwrap();
        let (c, r) = bright_disc(&mask::mean_without(&binned.mean, binned.det, Some(mask)), binned.det).unwrap();
        let shift = prep::descan(&binned, &Detector::ring(binned.det, c[0], c[1], 0.0, r).without(Some(mask)));
        let want = binned.shifted_binned_while(&shift, 2, &Stop::never()).unwrap();
        assert_eq!(images(&out.held), images(&want));
        // The full-size one: moved by the same shifts in full-size pixels, and binned 2 x 2.
        let b = (binned.bin / raw.bin) as f64;
        let moved: Vec<(f64, f64)> = shift.iter().map(|(x, y)| (x * b, y * b)).collect();
        let want_full = raw.shifted_while(&moved, &Stop::never()).unwrap().binned_while(2, &Stop::never()).unwrap();
        let full = out.full.as_ref().expect("a full-size copy");
        assert_eq!((full.det, full.bin), (want_full.det, want_full.bin));
        assert_eq!(images(full), images(&want_full));
        assert_eq!(bits(&full.totals_while(&Stop::never()).unwrap()), bits(&want_full.totals()));
        assert!(out.left_out_full.is_some());
        // Healed, the full-size copy is filled as it is read, as the held one is.
        let healed = made_scan(run_on(&scan, &healing(false, 0), &Slot::default(), &room, &Stop::never()).0);
        let f = healed.full.as_ref().unwrap();
        let fill = Fill::of(scan.left_out_full.as_ref().unwrap(), raw.det);
        assert_eq!(f.pattern(2, 3), fill.filled(&raw.pattern(2, 3)).iter().map(|v| v.round()).collect::<Vec<_>>());
        assert!(healed.left_out_full.is_none());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn the_cross_follows_its_setting() {
        let path = tiny_file("cross");
        let scan = read_scan(&path);
        let (room, stop) = (|_: u64| true, Stop::never());
        let cross = |v: Params| made_scan(run_on(&scan, &v, &Slot::default(), &room, &stop).0).left_out.map(|m| m.iter().filter(|x| **x).count());
        // The scan has none of its own (it is not a Quad), only its hot pixel: Auto and Off leave
        // that out, On two middle rows and columns as well.
        assert_eq!(cross(settings(false, false, 0, 0, 1.0)), Some(1));
        assert_eq!(cross(settings(false, false, 0, 1, 1.0)), Some(1));
        assert_eq!(cross(settings(false, false, 0, 2, 1.0)), Some(2 * 16 + 2 * 16 - 4 + 1));
        assert_eq!(cross(settings(false, false, 0, 2, 2.0)), Some(4 * 16 + 4 * 16 - 16 + 1));
        // A scan with a cross of its own: Off takes it out, Auto keeps it.
        let own = Cross { x: 5.0, y: 9.0, width: 2.0, height: 0.0 };
        let marks = scan.marks.as_ref().unwrap().with(mask::CROSS, Some(&own.covers([16, 16], 1)));
        let with = Scan { left_out: marks.on([16, 16], 1).map(Arc::new), marks: Some(Arc::new(marks)), cross: Some(own), ..scan.clone() };
        let count = |v: Params| made_scan(run_on(&with, &v, &Slot::default(), &room, &stop).0).left_out.map(|m| m.iter().filter(|x| **x).count());
        assert_eq!(count(settings(false, false, 0, 0, 1.0)), Some(2 * 16 + 1));
        assert_eq!(count(settings(false, false, 0, 1, 1.0)), Some(1));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_new_mask_does_not_copy_the_patterns_again() {
        let path = tiny_file("kept");
        let scan = read_scan(&path);
        let (room, stop, kept) = (|_: u64| true, Stop::never(), Slot::default());
        let first = made_scan(run_on(&scan, &settings(false, true, 1, 0, 1.0), &kept, &room, &stop).0);
        assert!(kept.bytes() > 0);
        let (made, seen) = run_on(&scan, &settings(true, true, 1, 2, 1.0), &kept, &room, &stop);
        let second = made_scan(made);
        assert!(seen.is_empty() && Arc::ptr_eq(&first.held, &second.held));
        assert!(second.left_out.unwrap().iter().filter(|m| **m).count() > first.left_out.unwrap().iter().filter(|m| **m).count());
        // Binned differently, it is made again.
        let third = made_scan(run_on(&scan, &settings(true, true, 2, 2, 1.0), &kept, &room, &stop).0);
        assert!(!Arc::ptr_eq(&first.held, &third.held) && third.held.bin == 4);
        // Healed, it is made again, and again only if the pixels to heal change.
        let healed = made_scan(run_on(&scan, &healing(false, 0), &kept, &room, &stop).0);
        let (again, seen) = run_on(&scan, &healing(false, 0), &kept, &room, &stop);
        assert!(seen.is_empty() && Arc::ptr_eq(&healed.held, &made_scan(again).held));
        let mut wider = healing(false, 0);
        wider[Prepare::CROSS] = Value::Choice(2);
        assert!(!Arc::ptr_eq(&healed.held, &made_scan(run_on(&scan, &wider, &kept, &room, &stop).0).held));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn no_room_and_a_stop_are_said() {
        let path = tiny_file("room");
        let scan = read_scan(&path);
        let kept = Slot::default();
        let (made, seen) = run_on(&scan, &settings(false, false, 1, 0, 1.0), &kept, &|_| false, &Stop::never());
        assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Not enough memory") && seen.is_empty());
        // Only a mask to change: nothing to fit.
        assert!(run_on(&scan, &settings(true, false, 0, 0, 1.0), &kept, &|_| false, &Stop::never()).0.is_ok());
        // Stopped: nothing kept, the last result stands.
        let flag = Arc::new(AtomicBool::new(true));
        let (made, _) = run_on(&scan, &settings(false, true, 1, 0, 1.0), &kept, &|_| true, &Stop::flag(flag));
        assert!(matches!(made, Err(FilterError::Cancelled)));
        assert_eq!(kept.bytes(), 0);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn its_settings_summary_and_what_it_passes_on() {
        let b = crate::graph::Boxes::builtin().get("prepare").expect("registered");
        assert_eq!((b.name(), b.group(), b.main_input(), b.follows(), b.quick_differs()), ("4D filters", "4D", Some(0), Some(0), false));
        assert_eq!(b.params(&[]).len(), 6);
        assert_eq!(b.runs(&settings(true, false, 0, 0, 1.0)), Runs::WithRequest);
        assert_eq!(b.runs(&settings(false, true, 0, 0, 1.0)), Runs::Background);
        assert_eq!(b.runs(&settings(false, false, 2, 0, 1.0)), Runs::Background);
        assert_eq!(b.runs(&healing(false, 0)), Runs::Background);
        assert_eq!(b.summary(&settings(false, true, 1, 0, 1.0), &[]), "Centre, Bin 2 × 2");
        assert_eq!(b.summary(&settings(true, false, 0, 1, 1.0), &[]), "Hot pixels, No cross");
        assert_eq!(b.summary(&settings(false, false, 0, 0, 1.0), &[]), "Off");
        assert_eq!(b.summary(&healing(true, 0), &[]), "Heal, Centre");
        // A recipe saved before Heal, with five settings, runs as before: nothing healed.
        let path = tiny_file("old");
        let scan = read_scan(&path);
        let old: Params = settings(false, true, 1, 0, 1.0)[..5].to_vec();
        let out = made_scan(run_on(&scan, &old, &Slot::default(), &|_| true, &Stop::never()).0);
        assert!(out.left_out.is_some() && out.held.bin == 2);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
        let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: Some((0.5, "nm".into())), det_step: Some((0.2, "mrad".into())), convergence: None, kv: None, quad: false }, v: Vec::new() }]];
        let Shape::FourD { det, det_step, scan, .. } = &b.shapes(&settings(false, false, 2, 0, 1.0), &feed)[0] else { panic!("not a scan") };
        assert_eq!((*scan, *det, det_step.as_ref().map(|s| s.0)), ([8, 8], [4, 4], Some(0.8)));
    }
}
