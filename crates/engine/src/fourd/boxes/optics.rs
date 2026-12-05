//! The optics the centre of mass, DPC, SSB and Parallax boxes share for a scan: the turn and
//! mirroring from the pattern's axes to the scan's, the defocus and the two-fold astigmatism.
//! Found once for each copy of the patterns (the binned one, then the full-size one) and kept, so
//! that every box working on the scan uses and shows the same:
//!
//! - where the standard parallax fit's shifts fit, from it (the full-size fit starting from the
//!   binned one's);
//! - else the turn with the least curl of the centre of mass over the bright disc of the binned
//!   patterns, and the defocus and astigmatism SSB's guess finds with that turn.
//!
//! Either turn is known only to half a turn (the turn plus 180 degrees, with the defocus and
//! astigmatism the other way, gives the same shifts and the same curl); which half is settled on
//! the binned patterns by the centre of mass's integral agreeing in sign with the dark field
//! ([`com::half_turn`]), and every copy's turn is put on that half.
//!
//! A value typed in a box's settings is used in place of the shared one by that box. Whichever box
//! asks first works them out; the others wait for it and take the same. SSB starts from the fit's
//! defocus and astigmatism and refines them by its own signal.

use std::sync::{Arc, Mutex, Weak};

use super::detector::{data_of, step_of};
use crate::ResultId;
use crate::fourd::parallax::{self, Aligned, Method};
use crate::fourd::ssb::{self, Optics, Prepared};
use crate::fourd::{Detector, bright_disc, com};
use crate::graph::{Pass, Scan};
use crate::task::Stop;

/// The standard method's smoothing of the cross-correlation, pm: it finds the peak away from the
/// lattice's own spacings, which the plain cross-correlation then places (two thin WS2 scans: the
/// shifts went astray to the lattice without it).
pub const SMOOTH_PM: f64 = 80.0;

/// What was found for one copy of the patterns.
pub struct Found {
    /// The turn (degrees, 0 to 180) and mirroring with the least curl of the centre of mass over
    /// the bright disc of the binned patterns.
    pub com: (f64, bool),
    /// The standard parallax fit: its shift matrix (scan pixels per pattern pixel of this copy),
    /// the disc's radius in those pixels, and how far the shifts are from it (pixels).
    pub m: [[f64; 2]; 2],
    pub radius: f64,
    pub spread: f64,
    /// Whether its shifts fit, and are large enough to say the turn.
    pub fits: bool,
    /// The alignment itself while a Parallax box keeps it.
    aligned: Mutex<Weak<Aligned>>,
    /// SSB's guess with the centre of mass's turn, for when the fit does not fit, with the optics
    /// it was made from: kept with the binned copy's, which the full-size copy's leads to.
    guess: Mutex<Option<(Optics, Optics)>>,
    quick: Option<Arc<Found>>,
    /// Why the alignment could not be made, if it could not.
    pub failed: Option<String>,
    /// The half turn, settled on the binned patterns: the turn (degrees, 0 to 360) the turns of
    /// every copy are put near (the turn found, unless the test is sure it is the other half), and
    /// how sure the test was (its t value; see [`com::half_turn`]).
    pub half: (f64, f64),
}

impl Found {
    /// Whether the shifts are close to the fit, so that it does not fit for their being too small
    /// (near focus).
    pub fn close(&self) -> bool {
        parallax::close(self.spread, self.m, self.radius)
    }

    /// The shared optics in SSB's terms, `base` giving the wavelength, convergence semi-angle and
    /// scan step, and the aberrations when the fit does not fit (SSB's guess, or none). Three-fold
    /// astigmatism and spherical aberration are `base`'s.
    pub fn optics(&self, base: &Optics) -> Optics {
        if self.fits {
            let o = parallax::optics_of(self.m, base.semi_angle / self.radius, base);
            return Optics { trefoil: base.trefoil, cs: base.cs, ..parallax::near_turn(o, self.half.0) };
        }
        // SSB's guess was made with the settled turn.
        let kept = self.guessed().lock().unwrap();
        match kept.as_ref().filter(|(b, _)| same_base(b, base)) {
            Some((_, g)) => Optics { turn: self.com_turn(), defocus: g.defocus, astig: g.astig, ..*base },
            None => Optics { turn: self.com_turn(), ..*base },
        }
    }

    /// The turn and mirroring alone (they need no calibration).
    pub fn turn(&self) -> (f64, bool) {
        if self.fits {
            parallax::near_turn(parallax::optics_of(self.m, 1.0, &unit()), self.half.0).turn
        } else {
            self.com_turn()
        }
    }

    /// The centre of mass's turn put on the settled half.
    fn com_turn(&self) -> (f64, bool) {
        (near(self.com.0, self.half.0), self.com.1)
    }

    /// Whether the half turn was settled surely (else it is the test's best guess).
    pub fn half_sure(&self) -> bool {
        self.half.1.abs() >= com::HALF_SURE
    }

    /// Whether the shared optics say a defocus without SSB's guess.
    pub fn needs_guess(&self, base: &Optics) -> bool {
        !self.fits && !self.guessed().lock().unwrap().as_ref().is_some_and(|(b, _)| same_base(b, base))
    }

    /// SSB's guess made (from `prep`, the first step of SSB on the binned patterns) and kept, when
    /// the fit does not fit and it has not been made for `base`.
    pub fn guess_with(&self, prep: &Prepared, base: &Optics, stop: &Stop, report: &dyn Fn(f32)) -> Result<(), String> {
        if !self.needs_guess(base) {
            return Ok(());
        }
        let start = Optics { turn: self.com_turn(), defocus: 0.0, astig: (0.0, 0.0), ..*base };
        let g = ssb::guess(prep, &start, stop, report)?;
        // Another box's guess made meanwhile is the one kept: both then show the same.
        let mut kept = self.guessed().lock().unwrap();
        if !kept.as_ref().is_some_and(|(b, _)| same_base(b, base)) {
            *kept = Some((*base, g));
        }
        Ok(())
    }

    fn guessed(&self) -> &Mutex<Option<(Optics, Optics)>> {
        self.quick.as_ref().map_or(&self.guess, |q| &q.guess)
    }
}

/// `turn` (degrees) or `turn` plus 180, whichever is nearer `to`, from 0 to 360.
fn near(turn: f64, to: f64) -> f64 {
    let d = (turn - to).rem_euclid(360.0);
    if d > 90.0 && d < 270.0 { (turn + 180.0).rem_euclid(360.0) } else { turn.rem_euclid(360.0) }
}

fn unit() -> Optics {
    Optics { wavelength: 1.0, semi_angle: 1.0, step: 1.0, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 }
}

fn same_base(a: &Optics, b: &Optics) -> bool {
    (a.wavelength, a.semi_angle, a.step, a.trefoil, a.cs) == (b.wavelength, b.semi_angle, b.step, b.trefoil, b.cs)
}

/// The optics a scan's record gives, without aberrations: None without the convergence angle and
/// scan step.
pub fn base(scan: &Scan) -> Option<Optics> {
    let step_nm = step_of(scan).and_then(|(s, unit)| crate::nm_per_unit(&unit).map(|k| s * k)).filter(|s| *s > 0.0)?;
    let semi = scan.microscope.semi_angle?;
    let volts = scan.microscope.volts.unwrap_or(200e3);
    Some(Optics { wavelength: ssb::wavelength_nm(volts), semi_angle: semi, step: step_nm, turn: (0.0, false), defocus: 0.0, astig: (0.0, 0.0), trefoil: (0.0, 0.0), cs: 0.0 })
}

/// The least smoothing (scan pixels) when there is any: under a pixel it smooths nothing, and on a
/// coarse scan the peak then locks onto the lattice (two WS2 scans taken at twice their step read
/// 12 and 3.5 nm where the full scans read 23 and 6.4; at 1.25 pixels 23 and 6.0). Not more: the
/// peak is placed on the unsmoothed correlation within the smoothing's reach, and at 1.5 or 2
/// pixels noise there won on simulations with 2000 electrons a pattern.
pub const SMOOTH_LEAST_PX: f64 = 1.25;

/// The standard method's settings for `pm` of smoothing on this scan (in scan pixels, at least
/// [`SMOOTH_LEAST_PX`]; 2 when the step is not known; 0 none), the shifts fitted with those
/// astray weighted down.
pub fn standard(scan: &Scan, pm: f64) -> parallax::Standard {
    let px = match base(scan) {
        Some(b) => pm.max(0.0) * 1e-3 / b.step,
        None => pm.max(0.0) / 40.0,
    };
    let px = if px > 0.0 { px.max(SMOOTH_LEAST_PX) } else { 0.0 };
    parallax::Standard { smooth: px, smooth_finest: px, robust: true, ..Default::default() }
}

/// What is kept: for each copy of the patterns, pixels left out and smoothing, what was found,
/// the latest last.
type Key = (ResultId, u64, u64);
type Slot = Arc<Mutex<Option<Arc<Found>>>>;
static KEPT: Mutex<Vec<(Key, Slot)>> = Mutex::new(Vec::new());
/// Copies kept, at most (the binned and full-size ones of a few scans: each is a few numbers).
const MOST_KEPT: usize = 8;

fn mask_key(mask: Option<&[bool]>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    mask.hash(&mut h);
    h.finish()
}

fn slot(key: Key) -> Slot {
    let mut kept = KEPT.lock().unwrap();
    if let Some(i) = kept.iter().position(|(k, _)| *k == key) {
        let e = kept.remove(i);
        let s = e.1.clone();
        kept.push(e);
        return s;
    }
    let s: Slot = Arc::default();
    kept.push((key, s.clone()));
    if kept.len() > MOST_KEPT {
        kept.remove(0);
    }
    s
}

/// The shared optics found for the binned patterns (`full` false) or the full-size ones, and the
/// standard alignment itself when `images` asks for it (the Parallax box, which keeps it).
pub fn found(scan: &Scan, full: bool, images: bool, stop: &Stop) -> Result<(Arc<Found>, Option<Arc<Aligned>>), String> {
    let full = full && scan.full.as_ref().is_some_and(|f| f.id() != scan.held.id());
    let (held, mask, _) = data_of(scan, if full { Pass::Full } else { Pass::Quick });
    let settings = standard(scan, SMOOTH_PM);
    let slot = slot((held.id(), mask_key(mask), settings.smooth.to_bits()));
    // The binned copy's first, for the centre of mass's turn and as the full-size search's start.
    let quick = if full { Some(found(scan, false, false, stop)?.0) } else { None };
    // Nothing is held locked while the work is done: a box waiting for it could be the one
    // doing it, taken up by the same thread while it waits inside the work's parallel loops. Two
    // boxes asking at once may both do it; the same numbers come out, and the first kept is
    // the one both take.
    let kept = slot.lock().unwrap().clone();
    if let Some(f) = &kept {
        let a = f.aligned.lock().unwrap().upgrade();
        if !images || a.is_some() {
            return Ok((f.clone(), a));
        }
    }
    let (c, r) = bright_disc(&crate::fourd::mask::mean_without(&held.mean, held.det, mask), held.det).ok_or("no bright disc")?;
    let seed = quick.as_ref().filter(|q| q.failed.is_none()).map(|q| {
        let k = held.bin as f64 / scan.held.bin as f64;
        q.m.map(|row| row.map(|v| v * k))
    });
    // An alignment that can't be made (too few pixels in the disc, too small a scan) leaves the
    // centre of mass's turn.
    let a = match parallax::align_with(held, c, r, mask, Method::Standard, &settings, seed, stop) {
        Ok(a) => Ok(Arc::new(a)),
        Err(e) => {
            stop.check().map_err(|_| e.clone())?;
            Err(e)
        }
    };
    if let (Some(f), Ok(a)) = (&kept, &a) {
        // Made again for its images: the same alignment.
        *f.aligned.lock().unwrap() = Arc::downgrade(a);
        return Ok((f.clone(), Some(a.clone())));
    }
    let cm = match &quick {
        Some(_) => None,
        None => Some(com::com_while(held, &Detector::ring(held.det, c[0], c[1], 0.0, r), stop)?),
    };
    let com = match (&quick, &cm) {
        (Some(q), _) => q.com,
        (_, Some(cm)) => com::best_turn(&cm.x, &cm.y, held.scan),
        (None, None) => unreachable!(),
    };
    let (m, spread, ok) = match &a {
        Ok(a) => {
            let (spread, ok) = a.fits();
            // A full-size fit that does not fit where the binned one did: the binned one's.
            match (&quick, seed) {
                (Some(q), Some(s)) if !ok && q.fits => (s, q.spread, true),
                _ => (a.m, spread, ok),
            }
        }
        Err(_) => ([[0.0; 2]; 2], f64::INFINITY, false),
    };
    // The half turn: the binned copy's settled on the turn it uses (the fit's, else the centre of
    // mass's), turned on half a turn only when the test is sure; the full-size copy takes it.
    let half = match (&quick, &cm) {
        (Some(q), _) => q.half,
        (_, Some(cm)) => {
            let turn = if ok { parallax::optics_of(m, 1.0, &unit()).turn } else { com };
            let t = com::half_turn(&cm.x, &cm.y, &com::dark_share(held, c, r, mask, &cm.sum, stop)?, held.scan, turn);
            ((turn.0 + if t <= -com::HALF_SURE { 180.0 } else { 0.0 }).rem_euclid(360.0), t)
        }
        (None, None) => unreachable!(),
    };
    let aligned = a.as_ref().map_or_else(|_| Weak::new(), Arc::downgrade);
    let f = Arc::new(Found { com, m, radius: r, spread, fits: ok, aligned: Mutex::new(aligned), guess: Mutex::new(None), quick, failed: a.as_ref().err().cloned(), half });
    let mut kept = slot.lock().unwrap();
    let f = match kept.as_ref() {
        Some(first) => {
            if let Ok(a) = &a {
                let mut held = first.aligned.lock().unwrap();
                if held.upgrade().is_none() {
                    *held = Arc::downgrade(a);
                }
            }
            first.clone()
        }
        None => {
            *kept = Some(f.clone());
            f
        }
    };
    Ok((f, a.ok().filter(|_| images)))
}

/// SSB's first step on the binned patterns, for its guess (see [`Found::guess_with`]).
pub fn prepare_quick(scan: &Scan, stop: &Stop) -> Result<Prepared, String> {
    let (held, mask, _) = data_of(scan, Pass::Quick);
    let (c, r) = bright_disc(&crate::fourd::mask::mean_without(&held.mean, held.det, mask), held.det).ok_or("no bright disc")?;
    let b = held.bin as f64;
    ssb::prepare(held, [c[0] * b, c[1] * b], r * b, mask, stop)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;

    use super::*;
    use crate::filters::{FilterError, NoChannels, Params, SlowReport, Value};
    use crate::fourd::boxes::made_up::{read_scan, tiny_file};
    use crate::fourd::boxes::{CentreOfMass, Parallax, Ssb};
    use crate::fourd::parallax::tests::{made_up, made_up_dark, specimen};
    use crate::graph::{BoxDef, Data, In, Job, Made, Slot, Wired};

    /// The made-up scan of `parallax`'s tests (each disc pixel's image moved by `per_px` R(`turn`)
    /// k), with a convergence angle and step: 0.5 scan pixels a pattern pixel is 20 nm.
    fn scan(name: &str, per_px: f64, turn: f64) -> (Scan, std::path::PathBuf) {
        scan_of(name, made_up(per_px, turn, &[]))
    }

    fn scan_of(name: &str, held: crate::fourd::Held) -> (Scan, std::path::PathBuf) {
        let path = tiny_file(name);
        let one = read_scan(&path);
        let mic = crate::fourd::Microscope { volts: Some(80e3), semi_angle: Some(0.02), step_m: Some(1e-10), defocus_m: None };
        (Scan { held: Arc::new(held), full: None, left_out: None, left_out_full: None, microscope: Arc::new(mic), ..one }, path)
    }

    /// A box run on the scan with settings `v`: the values its Auto settings took, and its note.
    fn told(def: &dyn BoxDef, scan: &Scan, v: &Params) -> (Result<Made, FilterError>, Vec<(usize, f64)>, String) {
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let report = Mutex::new(SlowReport::default());
        let wanted = vec![true; def.outputs(v, &[]).len()];
        let kept = Slot::default();
        let made = def.run(&Job { inputs: &wired, v, wanted: &wanted, pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: Some(&report), channels: &NoChannels, kept: &kept, room: &|_| true }, &mut |_, _| {});
        let r = report.into_inner().unwrap();
        (made, r.values, r.text)
    }

    fn defaults(def: &dyn BoxDef) -> Params {
        def.params(&[]).into_iter().map(|d| d.default).collect()
    }

    fn at(told: &[(usize, f64)], i: usize) -> f64 {
        told.iter().find(|t| t.0 == i).map(|t| t.1).unwrap_or_else(|| panic!("setting {i} not told: {told:?}"))
    }

    #[test]
    fn the_centre_of_mass_ssb_and_parallax_use_the_same_optics() {
        let (scan, path) = scan("optics1", 0.5, 30.0);
        let (found, _) = found(&scan, false, false, &Stop::never()).unwrap();
        assert!(found.fits, "spread {}", found.spread);
        let (_, com, _) = told(&CentreOfMass::centre(), &scan, &defaults(&CentreOfMass::centre()));
        let (_, dpc, _) = told(&CentreOfMass::dpc(), &scan, &defaults(&CentreOfMass::dpc()));
        let (made, ssb, ssb_note) = told(&Ssb, &scan, &defaults(&Ssb));
        made.unwrap();
        let (made, par, note) = told(&Parallax, &scan, &defaults(&Parallax));
        made.unwrap();
        // The parallax fit's turn everywhere: 30 degrees, or 210 with the defocus the other way.
        let turn = at(&par, Parallax::TURN);
        assert!(((turn - 30.0 + 90.0).rem_euclid(180.0) - 90.0).abs() < 1.0, "{par:?}");
        for t in [&com, &dpc] {
            assert_eq!((at(t, CentreOfMass::TURN), at(t, CentreOfMass::MIRROR)), (turn, at(&par, Parallax::MIRROR)));
        }
        assert_eq!((at(&ssb, Ssb::TURN), at(&ssb, Ssb::MIRROR)), (turn, at(&par, Parallax::MIRROR)));
        // The fit's defocus and astigmatism in Parallax.
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-6 * (1.0 + b.abs());
        let shared = found.optics(&base(&scan).unwrap());
        assert!(near(at(&par, Parallax::DEFOCUS), shared.defocus) && near(at(&par, Parallax::A1), shared.astig.0) && near(at(&par, Parallax::A1_ANGLE), shared.astig.1), "{par:?} against {shared:?}");
        assert!((at(&par, Parallax::DEFOCUS).abs() - 20.0).abs() < 0.6 && at(&par, Parallax::A1) < 0.4, "{par:?}");
        assert!(!note.contains("don't fit") && !note.contains("too small"), "{note}");
        // SSB's refined from them by its own signal, with the shared turn; its note shows both.
        let prep = prepare_quick(&scan, &Stop::never()).unwrap();
        let refined = |turn: (f64, bool)| ssb::refine(&prep, &Optics { turn, ..shared }, &Stop::never(), &|_| {}).unwrap();
        let r = refined(shared.turn);
        assert!(near(at(&ssb, Ssb::DEFOCUS), r.defocus) && near(at(&ssb, Ssb::A1), r.astig.0) && near(at(&ssb, Ssb::A1_ANGLE), r.astig.1), "{ssb:?} against {r:?}");
        assert!((r.defocus - shared.defocus).abs() > 1e-3, "not refined: {r:?}");
        assert_eq!(ssb_note, format!("Defocus {:.1} nm (shared {:.1}), A1 {:.1} nm at {:.0}° (shared {:.1} nm at {:.0}°)", r.defocus, shared.defocus, r.astig.0, r.astig.1, shared.astig.0, shared.astig.1));
        // A turn typed in SSB is SSB's alone, its defocus refined with it; the others keep the
        // shared turn.
        let mut v = defaults(&Ssb);
        v[Ssb::TURN] = Value::Num(45.0);
        let (_, typed, _) = told(&Ssb, &scan, &v);
        let r = refined((45.0, false));
        assert!(!typed.iter().any(|t| t.0 == Ssb::TURN) && near(at(&typed, Ssb::DEFOCUS), r.defocus) && near(at(&typed, Ssb::A1), r.astig.0), "{typed:?} against {r:?}");
        // A defocus typed is used: nothing refined, the astigmatism the shared one.
        let mut v = defaults(&Ssb);
        v[Ssb::DEFOCUS] = Value::Num(5.0);
        let (_, typed, typed_note) = told(&Ssb, &scan, &v);
        assert!(!typed.iter().any(|t| t.0 == Ssb::DEFOCUS) && near(at(&typed, Ssb::A1), shared.astig.0) && near(at(&typed, Ssb::A1_ANGLE), shared.astig.1), "{typed:?}");
        assert_eq!(typed_note, "");
        let (_, again, _) = told(&CentreOfMass::centre(), &scan, &defaults(&CentreOfMass::centre()));
        assert_eq!(at(&again, CentreOfMass::TURN), turn);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// The correlation of two images.
    fn correlation(a: &[f32], b: &[f32]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().map(|v| *v as f64).sum::<f64>() / n, b.iter().map(|v| *v as f64).sum::<f64>() / n);
        let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (*x as f64 - ma, *y as f64 - mb);
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        ab / (aa * bb).sqrt()
    }

    #[test]
    fn the_half_turn_is_the_one_that_integrates_bright_where_the_dark_field_is() {
        // The same shifts with the defocus either way: the turn 180 degrees apart; and with the
        // dark field the other way round, the turn the other way too.
        let specimen_image: Vec<f32> = (0..48 * 48).map(|i| specimen((i % 48) as f64, (i / 48) as f64) as f32).collect();
        let mut turns = Vec::new();
        for (k, (per_px, turn, dark)) in [(0.5, 30.0, 0.5), (-0.5, 30.0, 0.5), (0.5, 120.0, 0.5), (-0.5, 300.0, 0.5), (0.5, 30.0, -0.5)].into_iter().enumerate() {
            let (scan, path) = scan_of(&format!("half{k}"), made_up_dark(per_px, turn, dark));
            let (f, _) = found(&scan, false, false, &Stop::never()).unwrap();
            assert!(f.fits && f.half_sure(), "{per_px} {turn}: fits {} t {}", f.fits, f.half.1);
            // The centre of mass turned by the shared turn integrates to the specimen, bright
            // where the dark field is.
            let held = &scan.held;
            let (c, r) = bright_disc(&held.mean, held.det).unwrap();
            let cm = com::com(held, &Detector::ring(held.det, c[0], c[1], 0.0, r));
            let (x, y) = com::turned(&cm.x, &cm.y, f.turn().0, f.turn().1);
            let phase = com::integrate(&x, &y, held.scan);
            let agree = correlation(&phase, &specimen_image) * dark.signum();
            assert!(agree > 0.5, "{per_px} {turn} {dark}: {agree} at turn {:?}", f.turn());
            // The optics say the same turn, and give back the fitted shifts.
            let b = base(&scan).unwrap();
            let o = f.optics(&b);
            assert!((o.turn.0 - f.turn().0).abs() < 1e-9 && o.turn.1 == f.turn().1, "{:?} {:?}", o.turn, f.turn());
            let m = parallax::shifts_of(&o, b.semi_angle / f.radius);
            assert!((0..4).all(|i| (m[i / 2][i % 2] - f.m[i / 2][i % 2]).abs() < 1e-9), "{m:?} {:?}", f.m);
            turns.push(f.turn().0);
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }
        let apart = |a: f64, b: f64| (a - b).rem_euclid(360.0);
        assert!((apart(turns[0], turns[1]) - 180.0).abs() < 2.0, "{turns:?}");
        assert!((apart(turns[0], turns[4]) - 180.0).abs() < 2.0, "{turns:?}");
        assert!((apart(turns[2], turns[0]) - 90.0).abs() < 2.0 || (apart(turns[2], turns[0]) - 270.0).abs() < 2.0, "{turns:?}");
    }

    #[test]
    fn in_focus_the_turn_is_the_centre_of_masss_and_the_defocus_ssbs_guess() {
        // Every disc pixel sees the same image: no shifts to give the turn.
        let (scan, path) = scan("optics2", 0.0, 0.0);
        let (found, _) = found(&scan, false, false, &Stop::never()).unwrap();
        assert!(!found.fits);
        let held = &scan.held;
        let (c, r) = bright_disc(&held.mean, held.det).unwrap();
        let cm = com::com(held, &Detector::ring(held.det, c[0], c[1], 0.0, r));
        let want = com::best_turn(&cm.x, &cm.y, held.scan);
        let (_, par, note) = told(&Parallax, &scan, &defaults(&Parallax));
        let (_, ssb, _) = told(&Ssb, &scan, &defaults(&Ssb));
        let (_, com_told, _) = told(&CentreOfMass::centre(), &scan, &defaults(&CentreOfMass::centre()));
        assert_eq!((at(&par, Parallax::TURN), at(&ssb, Ssb::TURN), at(&com_told, CentreOfMass::TURN)), (want.0, want.0, want.0));
        let b = base(&scan).unwrap();
        let g = ssb::guess(&prepare_quick(&scan, &Stop::never()).unwrap(), &Optics { turn: want, ..b }, &Stop::never(), &|_| {}).unwrap();
        assert_eq!((at(&ssb, Ssb::DEFOCUS), at(&par, Parallax::DEFOCUS)), (g.defocus, g.defocus));
        assert!(note.contains("too small to give the turn"), "{note}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
