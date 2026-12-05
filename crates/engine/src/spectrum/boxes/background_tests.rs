use super::super::made_up::{run, signal};
use super::*;
use crate::graph::Pass;
use crate::spectrum::store::{Backing, Store};
use crate::spectrum::{EelsSignal, EnergyAxis, LossKind};

/// A 6 x 4 scan of 400-channel spectra from 1000 eV in 1 eV steps: at each pixel a power law
/// (whose size and exponent change over the scan) and above 1300 eV an edge, a step of 300
/// counts that falls away, and nothing else.
fn cube() -> (EelsSignal, Vec<f64>, Vec<f64>) {
    let (nx, ny, ne) = (6usize, 4usize, 400usize);
    let (mut data, mut a, mut r) = (Vec::new(), Vec::new(), Vec::new());
    for y in 0..ny {
        for x in 0..nx {
            let (pa, pr) = ((1.0 + 0.3 * x as f64 + 0.2 * y as f64) * 1e11, 2.5 + 0.1 * x as f64 + 0.05 * y as f64);
            a.push(pa);
            r.push(pr);
            for e in 0..ne {
                let ev = 1000.0 + e as f64;
                let edge = if ev >= 1300.0 { 300.0 * (-(ev - 1300.0) / 80.0).exp() } else { 0.0 };
                data.extend(((pa * ev.powf(-pr) + edge) as f32).to_le_bytes());
            }
        }
    }
    let mut s = signal();
    s.kind = LossKind::CoreLoss;
    s.nx = nx;
    s.ny = ny;
    s.ne = ne;
    s.energy = EnergyAxis { offset: 1000.0, dispersion: 1.0, unit: "eV".into(), channels: ne, calibrated: true };
    s.store = Store { px: crate::reader::Px::F32, nx, ne, data: Backing::Dense(data) };
    (s, a, r)
}

fn settings(from: f64, to: f64, element: usize, edge: usize) -> Params {
    vec![Value::Num(from), Value::Num(to), Value::Choice(element), Value::Choice(edge)]
}

fn spectrum_image(made: Result<Made, FilterError>) -> Arc<EelsSignal> {
    match made.unwrap().into_iter().next().flatten() {
        Some(Data::SpectrumImage(s)) => s,
        _ => panic!("a spectrum image"),
    }
}

#[test]
fn the_power_law_is_taken_off_and_the_edge_is_left() {
    let (s, _, _) = cube();
    let sig = Arc::new(s);
    let (made, _) = run(&Background, &sig, &settings(1200.0, 1290.0, 0, 0), Pass::Full, &Default::default());
    let out = spectrum_image(made);
    assert_eq!((out.nx, out.ny, out.ne), (6, 4, 400));
    for (x, y) in [(0, 0), (3, 2), (5, 3)] {
        let (before, after) = (sig.spectrum(x, y).unwrap(), out.spectrum(x, y).unwrap());
        // Zero below the window.
        assert!(after[..200].iter().all(|&v| v == 0.0));
        for e in 200..400 {
            let edge = if e >= 300 { 300.0 * (-((e - 300) as f64) / 80.0).exp() } else { 0.0 };
            // The two-area fit of a power law is close, not exact: within 0.3 % of the signal.
            let tol = 0.003 * before[e] as f64 + 0.5;
            assert!((after[e] - edge).abs() <= tol, "pixel {x},{y} channel {e}: {} for {edge} (was {})", after[e], before[e]);
        }
    }
}

#[test]
fn an_edge_places_the_window_before_it() {
    // Fe L2,3 is at 708 eV: the window is the 70.8 eV (kept to 60) before 703 eV.
    let fe = crate::spectrum::edges::ELEMENT_CHOICES.iter().position(|e| *e == "Fe").unwrap();
    let (from, to) = Background::window(&settings(f64::NAN, f64::NAN, fe, 4)).unwrap();
    assert!((from - 643.0).abs() < 1e-9 && (to - 703.0).abs() < 1e-9, "{from} {to}");
    // What is set stays.
    assert_eq!(Background::window(&settings(600.0, f64::NAN, fe, 4)), Some((600.0, 703.0)));
    assert_eq!(Background::window(&settings(f64::NAN, 690.0, fe, 4)), Some((630.0, 690.0)));
    // Nothing to go on.
    assert_eq!(Background::window(&settings(f64::NAN, f64::NAN, 0, 4)), None);
    assert_eq!(Background::window(&settings(f64::NAN, 100.0, 0, 4)), None);
}

#[test]
fn a_window_the_data_cannot_have_says_so() {
    let (s, _, _) = cube();
    let sig = Arc::new(s);
    let (made, _) = run(&Background, &sig, &settings(f64::NAN, f64::NAN, 0, 4), Pass::Full, &Default::default());
    assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Set From and To"));
    let (made, _) = run(&Background, &sig, &settings(5000.0, 5100.0, 0, 4), Pass::Full, &Default::default());
    assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Window off the axis"));
}

#[test]
fn it_is_named_by_its_window_and_runs_in_the_background() {
    let feed = vec![vec![Feed { shape: Shape::SpectrumImage { nx: 2, ny: 2, energy: EnergyAxis { offset: 500.0, dispersion: 0.5, unit: "eV".into(), channels: 1000, calibrated: true }, step: None }, v: Vec::new() }]];
    assert_eq!(Background.summary(&settings(640.0, 700.0, 0, 4), &feed), "Power law 640–700 eV");
    assert_eq!(Background.summary(&settings(f64::NAN, f64::NAN, 0, 4), &feed), "");
    assert_eq!((Background.runs(&Vec::new()), Background.follows()), (Runs::Background, Some(0)));
}
