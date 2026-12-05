use super::super::made_up::{run, signal};
use super::*;
use crate::graph::{Pass, Slot};
use crate::spectrum::EelsSignal;

fn index_of(symbol: &str) -> usize {
    ELEMENTS.iter().position(|e| e.symbol == symbol).unwrap() + 1
}

fn line_index(name: &str) -> usize {
    LINE_NAMES.iter().position(|l| *l == name).unwrap() + 1
}

fn settings(symbol: &str, line: Option<&str>, width: f64) -> Params {
    vec![Value::Choice(index_of(symbol)), Value::Choice(line.map_or(0, line_index)), Value::Num(width)]
}

/// A spectrum image in keV, 0 to 10 in 10 eV channels, whose pixels hold a peak at Fe Ka
/// (6.4039) as high as the pixel's number plus one, and a flat background of 1.
fn eds() -> EelsSignal {
    let mut s = signal();
    let (ne, dispersion) = (1000, 0.01);
    s.ne = ne;
    s.energy = EnergyAxis { offset: 0.0, dispersion, unit: "keV".into(), channels: ne, calibrated: true };
    let mut data = Vec::new();
    for p in 0..s.nx * s.ny {
        for c in 0..ne {
            let at = c as f64 * dispersion;
            let peak = (-((at - 6.4039) / 0.05).powi(2)).exp();
            data.extend((1.0 + (p + 1) as f32 * peak as f32).to_le_bytes());
        }
    }
    s.store = crate::spectrum::store::Store { px: crate::reader::Px::F32, nx: s.nx, ne, data: crate::spectrum::store::Backing::Dense(data) };
    s
}

fn map_of(sig: &Arc<EelsSignal>, v: &Params) -> Result<Image, FilterError> {
    match run(&ElementMap, sig, v, Pass::Full, &Slot::default()).0?.into_iter().next().flatten() {
        Some(Data::Image(i)) => Ok(i),
        _ => panic!("no image"),
    }
}

#[test]
fn a_peak_at_a_line_gives_that_elements_map() {
    let sig = Arc::new(eds());
    let v = settings("Fe", None, f64::NAN);
    let plan = ElementMap::plan(&v, &sig.energy).unwrap();
    assert_eq!((plan.element, plan.line), ("Fe", "Ka"));
    let img = map_of(&sig, &v).unwrap();
    // Each pixel: the channels' background plus its peak, so the map rises with the pixel's number.
    let n = plan.channels.len() as f32;
    assert!(n > 5.0);
    for (p, v) in img.data.iter().enumerate() {
        assert!(*v >= n + (p + 1) as f32 * 2.0, "pixel {p}: {v}");
    }
    assert!(img.data.windows(2).all(|w| w[1] > w[0]));
    // An element with no peak is flat: the background alone.
    let img = map_of(&sig, &settings("Cu", None, f64::NAN)).unwrap();
    let flat = ElementMap::plan(&settings("Cu", None, f64::NAN), &sig.energy).unwrap().channels.len() as f32;
    assert!(img.data.iter().all(|v| (*v - flat).abs() < 1e-3));
}

#[test]
fn auto_takes_the_strongest_line_in_range_and_a_named_line_its_own() {
    let axis = eds().energy;
    let at = |v: &Params| ElementMap::plan(v, &axis);
    assert_eq!(at(&settings("Fe", None, f64::NAN)).unwrap().line, "Ka");
    assert_eq!(at(&settings("Pt", None, f64::NAN)).unwrap().line, "La");
    let kb = at(&settings("Fe", Some("Kb"), f64::NAN)).unwrap();
    assert_eq!((kb.line, kb.energy), ("Kb", 7.058));
    // A line the element has not, one outside the axis, and no element.
    assert!(at(&settings("Fe", Some("Ma"), f64::NAN)).is_err());
    assert_eq!(at(&settings("Au", Some("Ka"), f64::NAN)), Err("Line out of range"));
    assert_eq!(at(&vec![Value::Choice(0), Value::Choice(0), Value::Num(f64::NAN)]), Err("No element"));
}

#[test]
fn the_default_window_is_exspys_and_a_width_replaces_it() {
    // Mn Ka resolves to 130 eV, and 2 x that is the window.
    assert!((fwhm_kev(MN_KA) - 0.130).abs() < 1e-12);
    let axis = eds().energy;
    let p = ElementMap::plan(&settings("Fe", None, f64::NAN), &axis).unwrap();
    let w = 2.0 * fwhm_kev(6.4039);
    assert!((p.window.1 - p.window.0 - w).abs() < 1e-12 && (w - 0.2696).abs() < 1e-3);
    let p = ElementMap::plan(&settings("Fe", None, 0.5), &axis).unwrap();
    assert!((p.window.1 - p.window.0 - 0.5).abs() < 1e-12);
    // Channels as HyperSpy slices them: each end's nearest channel, the last one left out.
    let eds_ev = EnergyAxis { offset: 0.0, dispersion: 10.0, unit: "eV".into(), channels: 1000, calibrated: true };
    assert_eq!(ElementMap::plan(&settings("Fe", None, f64::NAN), &eds_ev).unwrap().channels, p_channels(6.4039 - w / 2.0, 6.4039 + w / 2.0));
}

fn p_channels(lo: f64, hi: f64) -> Range<usize> {
    ((lo * 100.0).round() as usize)..((hi * 100.0).round() as usize)
}

#[test]
fn the_marks_are_the_window_the_line_and_the_other_lines_in_range() {
    let axis = eds().energy;
    let m = ElementMap.spectrum_marks_on(&settings("Fe", None, f64::NAN), &axis);
    let (a, b) = m.window.unwrap();
    let w = 2.0 * fwhm_kev(6.4039);
    assert!((a - (6.4039 - w / 2.0)).abs() < 1e-9 && (b - (6.4039 + w / 2.0)).abs() < 1e-9);
    assert_eq!(m.lines, vec![(6.4039, "Fe Ka".to_string())]);
    assert!(m.faint.contains(&(7.058, "Fe Kb".to_string())) && m.faint.contains(&(0.7045, "Fe La".to_string())) && m.faint.iter().all(|f| f.1 != "Fe Ka"));
    // On an axis in eV the energies are in eV, and a named line is the one marked.
    let ev = EnergyAxis { offset: 0.0, dispersion: 10.0, unit: "eV".into(), channels: 1000, calibrated: true };
    let m = ElementMap.spectrum_marks_on(&settings("Fe", Some("Kb"), 0.5), &ev);
    assert!(m.lines.len() == 1 && m.lines[0].1 == "Fe Kb" && (m.lines[0].0 - 7058.0).abs() < 1e-6);
    assert!(m.faint.iter().any(|f| f.1 == "Fe Ka" && (f.0 - 6403.9).abs() < 1e-6) && m.faint.iter().all(|f| f.1 != "Fe Kb"));
    assert!((m.window.unwrap().1 - m.window.unwrap().0 - 500.0).abs() < 1e-6);
    // No element, or a line out of range: nothing.
    assert_eq!(ElementMap.spectrum_marks_on(&vec![Value::Choice(0), Value::Choice(0), Value::Num(f64::NAN)], &axis), SpectrumMarks::default());
    assert_eq!(ElementMap.spectrum_marks_on(&settings("Au", Some("Ka"), f64::NAN), &axis), SpectrumMarks::default());
}

#[test]
fn the_summary_names_the_line() {
    let sig = eds();
    let feeds = vec![vec![Feed { shape: Shape::SpectrumImage { nx: sig.nx, ny: sig.ny, energy: sig.energy.clone(), step: None }, v: Vec::new() }]];
    assert_eq!(ElementMap.summary(&settings("Fe", None, f64::NAN), &feeds), "Fe Ka");
    assert_eq!(ElementMap.summary(&settings("Fe", Some("Kb"), f64::NAN), &[]), "Fe Kb");
    assert_eq!(ElementMap.summary(&settings("Fe", None, f64::NAN), &[]), "Fe");
    assert_eq!(ElementMap.summary(&vec![Value::Choice(0), Value::Choice(0), Value::Num(f64::NAN)], &feeds), "None");
}
