//! The 4D filters box: hot pixels, centring, binning and the cross, changes to the patterns a scan
//! holds before anything is made from them.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::fourd::read::twin_mask_of;
use crate::fourd::{Detector, Held, bright_disc, prep};
use crate::graph::{BoxDef, Data, DataKind, Feed, In, InputDef, Job, Made, OutputDef, Runs, Scan, Shape};
use crate::layers::{FilterError, Kind, ParamDef, Params, Quality, Unit, Value};
use crate::ResultId;

/// A scan with its patterns centred, binned, and its pattern pixels to leave out chosen.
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

    /// The cross to leave out: the scan's own on Auto, none on Off, `Width` pixels wide on On.
    fn cross_of(v: &Params, scan: Option<usize>) -> Option<usize> {
        match v.get(Self::CROSS).map_or(0, |v| v.choice()) {
            1 => None,
            2 => Some(v.get(Self::WIDTH).map_or(1.0, |v| v.num()).round().clamp(1.0, 8.0) as usize),
            _ => scan,
        }
    }

    fn copies(v: &Params) -> bool {
        Self::on(v, Self::CENTRE) || Self::bin_of(v) > 1
    }
}

/// The copy the box made last, and what it was made from, so that hot pixels and the cross can
/// change without the patterns being copied again.
struct Copied {
    from: ResultId,
    from_full: Option<ResultId>,
    centre: bool,
    bin: usize,
    held: Arc<Held>,
    full: Option<Arc<Held>>,
}

impl Copied {
    fn bytes(&self) -> u64 {
        self.held.held_bytes() + self.full.as_ref().map_or(0, |f| f.held_bytes())
    }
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
        let (hot, centre, bin) = (Self::on(job.v, Self::HOT), Self::on(job.v, Self::CENTRE), Self::bin_of(job.v));
        let cross = Self::cross_of(job.v, scan.cross);
        let cube = &scan.cube;
        if hot {
            if let Some(s) = job.slow {
                let found = prep::hot_pixels(&scan.held.mean, scan.held.det, 5.0).iter().filter(|h| **h).count();
                s.lock().unwrap().text = format!("{found} found");
            }
        }
        // The pixels left out of each copy: the file's mask, the cross, and hot pixels found on
        // that copy's own mean pattern.
        let masks = |held: &Held, full: Option<&Held>| (twin_mask_of(cube, held, cross, hot).map(Arc::new), full.and_then(|f| twin_mask_of(cube, f, cross, hot)).map(Arc::new));
        if !Self::copies(job.v) {
            let (left_out, left_out_full) = masks(&scan.held, scan.full.as_deref());
            return Ok(vec![Some(Data::FourD(Scan { left_out, left_out_full, cross, ..scan.clone() }))]);
        }
        let kept = job.kept.get::<Copied>();
        let same = |k: &Copied| k.from == scan.held.id() && k.from_full == scan.full.as_ref().map(|f| f.id()) && k.centre == centre && k.bin == bin;
        let (held, full) = match kept.filter(|k| same(k)) {
            // The same patterns, centred and binned the same: only the pixels left out change.
            Some(k) => (k.held.clone(), k.full.clone()),
            None => {
                if !(job.room)(cube.held_size(scan.held.bin * bin)) {
                    return Err(FilterError::Msg("Not enough memory".into()));
                }
                let raw = &scan.held;
                job.progress.store(0, Ordering::Relaxed);
                // The pixels left out do not count where each pattern's disc is.
                let mask = twin_mask_of(cube, raw, cross, hot);
                let mut shift: Option<Vec<(f64, f64)>> = None;
                let made = if centre {
                    *job.note.lock().unwrap() = Some("Centring patterns".into());
                    let (c, r) = bright_disc(&raw.mean, raw.det).ok_or_else(|| FilterError::Msg("No bright disc".into()))?;
                    let disc = Detector::ring(raw.det, c[0], c[1], 0.0, r).without(mask.as_deref());
                    let s = prep::descan(raw, &disc);
                    job.stop.check()?;
                    job.progress.store(200, Ordering::Relaxed);
                    // Centred and binned in one pass, without a centred copy.
                    let h = raw.shifted_binned_while(&s, bin, job.stop);
                    shift = Some(s);
                    h
                } else {
                    *job.note.lock().unwrap() = Some("Binning patterns".into());
                    raw.binned_while(bin, job.stop)
                };
                let made = made.ok_or(FilterError::Cancelled)?;
                job.progress.store(400, Ordering::Relaxed);
                let made = totalled(made, job.stop).map_err(failed)?;
                let made = Arc::new(made);
                // The binned copy is there to show while the full-size one is made.
                let (left_out, _) = masks(&made, None);
                emit(vec![Some(Data::FourD(Scan { held: made.clone(), full: None, left_out, left_out_full: None, cross, ..scan.clone() }))], Quality::Interim);
                let full = match &scan.full {
                    Some(rf) => {
                        *job.note.lock().unwrap() = Some("Full-size copy".into());
                        let mut hf: Option<Held> = None;
                        if let Some(s) = &shift {
                            let b = (raw.bin / rf.bin.max(1)).max(1) as f64;
                            let moved: Vec<(f64, f64)> = s.iter().map(|(x, y)| (x * b, y * b)).collect();
                            hf = Some(rf.shifted_while(&moved, job.stop).ok_or(FilterError::Cancelled)?);
                        }
                        job.progress.store(700, Ordering::Relaxed);
                        if bin > 1 {
                            hf = Some(hf.as_ref().unwrap_or(rf).binned_while(bin, job.stop).ok_or(FilterError::Cancelled)?);
                        }
                        let hf = hf.expect("a full-size copy is made when the held one is");
                        Some(Arc::new(totalled(hf, job.stop).map_err(failed)?))
                    }
                    None => None,
                };
                job.stop.check()?;
                let copied = Copied { from: raw.id(), from_full: scan.full.as_ref().map(|f| f.id()), centre, bin, held: made.clone(), full: full.clone() };
                job.kept.put(copied.bytes(), copied);
                (made, full)
            }
        };
        job.progress.store(1000, Ordering::Relaxed);
        let (left_out, left_out_full) = masks(&held, full.as_deref());
        let out = vec![Some(Data::FourD(Scan { held, full, left_out, left_out_full, cross, ..scan.clone() }))];
        // Handed over as final too: a box run to its end (a save, Batch) counts by that alone.
        emit(out.clone(), Quality::Complete);
        Ok(out)
    }

    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        let mut parts: Vec<String> = Vec::new();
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

/// `held` with its totals added up (a pass over every frame of full-size ones).
fn totalled(held: Held, stop: &crate::layers::Stop) -> Result<Held, String> {
    let totals = held.totals_while(stop)?;
    Ok(held.with_totals(totals))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32};

    use super::*;
    use crate::fourd::boxes::made_up::{read_scan, tiny_file};
    use crate::fourd::session::Session;
    use crate::graph::{Pass, Slot, Wired};
    use crate::layers::{NoChannels, Stop};

    fn settings(hot: bool, centre: bool, bin: usize, cross: usize, width: f64) -> Params {
        vec![Value::Choice(hot as usize), Value::Choice(centre as usize), Value::Choice(bin), Value::Choice(cross), Value::Num(width)]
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

    fn step_until(s: &mut Session, done: impl Fn(&Session) -> bool) {
        let t = std::time::Instant::now();
        while !done(s) {
            assert!(t.elapsed() < std::time::Duration::from_secs(20), "it never happened");
            s.step();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// The session's held data after it is told to leave out hot pixels, centre and bin, and its mask.
    fn session_after(path: &std::path::Path, hot: bool, centre: bool, bin: usize) -> (Arc<Held>, Option<Vec<bool>>) {
        let mut s = Session::open(path, &[0.0; 64], 64, 0, || {});
        step_until(&mut s, |s| s.reading.is_none());
        s.hot = hot;
        s.centre = centre;
        s.bin = bin;
        step_until(&mut s, |s| s.prep_job.is_none() && s.twin_job.is_none() && s.applied == (centre, bin));
        s.step();
        let held = s.held.clone().unwrap();
        let mask = s.mask(held.bin);
        s.stop_all();
        (held, mask)
    }

    #[test]
    fn each_filter_gives_the_sessions_patterns() {
        let path = tiny_file("session");
        let scan = read_scan(&path);
        let room = |_: u64| true;
        let stop = Stop::never();
        for (hot, centre, bin) in [(true, false, 1), (false, true, 1), (false, false, 2), (true, true, 2), (false, false, 1)] {
            let (want, mask) = session_after(&path, hot, centre, bin);
            let (made, seen) = run_on(&scan, &settings(hot, centre, if bin == 2 { 1 } else { 0 }, 0, 1.0), &Slot::default(), &room, &stop);
            let out = made_scan(made);
            assert_eq!((out.held.det, out.held.bin), (want.det, want.bin), "{hot} {centre} {bin}");
            assert_eq!(images(&out.held), images(&want), "{hot} {centre} {bin}");
            assert_eq!(out.left_out.as_ref().map(|m| m.to_vec()), mask, "{hot} {centre} {bin}");
            // A copy is shown binned first, with no full-size one yet; a mask change makes none.
            assert_eq!(seen.len(), (centre || bin > 1) as usize);
            // Its totals are there.
            assert_eq!(bits(&out.held.totals_while(&stop).unwrap()), bits(&out.held.totals()));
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
        let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out: None, left_out_full: None, ..one };
        let room = |_: u64| true;
        let (made, seen) = run_on(&scan, &settings(true, true, 1, 0, 1.0), &Slot::default(), &room, &Stop::never());
        let out = made_scan(made);
        assert_eq!(seen.len(), 1);
        assert!(seen[0].full.is_none() && seen[0].held.id() == out.held.id());
        // The held copy: centred and binned 2 x 2 again from the binned patterns, as the session does.
        let mask = twin_mask_of(&scan.cube, &binned, None, true);
        let (c, r) = bright_disc(&binned.mean, binned.det).unwrap();
        let shift = prep::descan(&binned, &Detector::ring(binned.det, c[0], c[1], 0.0, r).without(mask.as_deref()));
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
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn the_cross_follows_its_setting() {
        let path = tiny_file("cross");
        let scan = read_scan(&path);
        let (room, stop) = (|_: u64| true, Stop::never());
        let cross = |v: Params| made_scan(run_on(&scan, &v, &Slot::default(), &room, &stop).0).left_out.map(|m| m.iter().filter(|x| **x).count());
        // The scan has none of its own (it is not a Quad): Auto leaves out nothing, On two middle rows and columns.
        assert_eq!(cross(settings(false, false, 0, 0, 1.0)), None);
        assert_eq!(cross(settings(false, false, 0, 1, 1.0)), None);
        assert_eq!(cross(settings(false, false, 0, 2, 1.0)), Some(2 * 16 + 2 * 16 - 4));
        assert_eq!(cross(settings(false, false, 0, 2, 2.0)), Some(4 * 16 + 4 * 16 - 16));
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
        assert!(second.left_out.unwrap().iter().any(|m| *m));
        // Binned differently, it is made again.
        let third = made_scan(run_on(&scan, &settings(true, true, 2, 2, 1.0), &kept, &room, &stop).0);
        assert!(!Arc::ptr_eq(&first.held, &third.held) && third.held.bin == 4);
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
        assert_eq!(b.params(&[]).len(), 5);
        assert_eq!(b.runs(&settings(true, false, 0, 0, 1.0)), Runs::WithRequest);
        assert_eq!(b.runs(&settings(false, true, 0, 0, 1.0)), Runs::Background);
        assert_eq!(b.runs(&settings(false, false, 2, 0, 1.0)), Runs::Background);
        assert_eq!(b.summary(&settings(false, true, 1, 0, 1.0), &[]), "Centre, Bin 2 × 2");
        assert_eq!(b.summary(&settings(true, false, 0, 1, 1.0), &[]), "Hot pixels, No cross");
        assert_eq!(b.summary(&settings(false, false, 0, 0, 1.0), &[]), "Off");
        let feed = vec![vec![Feed { shape: Shape::FourD { scan: [8, 8], det: [16, 16], scan_step: Some((0.5, "nm".into())), det_step: Some((0.2, "mrad".into())), convergence: None, kv: None, quad: false }, v: Vec::new() }]];
        let Shape::FourD { det, det_step, scan, .. } = &b.shapes(&settings(false, false, 2, 0, 1.0), &feed)[0] else { panic!("not a scan") };
        assert_eq!((*scan, *det, det_step.as_ref().map(|s| s.0)), ([8, 8], [4, 4], Some(0.8)));
    }
}
