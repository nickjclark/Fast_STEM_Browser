use super::super::made_up::{run, signal};
use super::*;
use crate::graph::Slot;

/// Each scan position's sum over `channels`.
fn window_sums(channels: Range<usize>) -> Vec<f32> {
    let s = signal();
    let mut out = Vec::new();
    for y in 0..s.ny {
        for x in 0..s.nx {
            out.push(s.spectrum(x, y).unwrap()[channels.clone()].iter().sum::<f64>() as f32);
        }
    }
    out
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-3 * y.abs().max(1.0))
}

fn image_of(made: Result<Made, FilterError>) -> Image {
    match made.unwrap().into_iter().next().flatten() {
        Some(Data::Image(i)) => i,
        _ => panic!("no image"),
    }
}

fn window(from: f64, to: f64) -> Params {
    vec![Value::Num(from), Value::Num(to)]
}

fn feeds(sig: &EelsSignal) -> Vec<Vec<Feed>> {
    vec![vec![Feed { shape: Shape::SpectrumImage { nx: sig.nx, ny: sig.ny, energy: sig.energy.clone(), step: Some((0.25, "nm".into())) }, v: Vec::new() }]]
}

#[test]
fn the_image_follows_the_energy_window() {
    let sig = Arc::new(signal());
    let kept = Slot::default();
    // Both Auto: every channel, called Sum.
    let (made, note) = run(&EnergyWindow, &sig, &window(f64::NAN, f64::NAN), Pass::Full, &kept);
    let img = image_of(made);
    assert!(close(&img.data, &window_sums(0..40)));
    assert_eq!((img.w, img.h, img.frames, note), (8, 6, 1, None));
    assert_eq!((img.info.scale, img.info.unit.as_str(), img.values.unit.as_str()), (Some(0.25), "nm", ""));
    assert_eq!(EnergyWindow.summary(&window(f64::NAN, f64::NAN), &feeds(&sig)), "Sum");
    // A window: the image of its channels, named by their energies. The table is kept.
    let v = window(104.0, 107.0);
    let img = image_of(run(&EnergyWindow, &sig, &v, Pass::Full, &kept).0);
    assert!(close(&img.data, &window_sums(8..15)));
    assert!(kept.bytes() > 0);
    assert_eq!(EnergyWindow.summary(&v, &feeds(&sig)), "104.0–107.5 eV");
    // The quick pass of a table that stores every channel is exact too, and says nothing.
    let (made, note) = run(&EnergyWindow, &sig, &v, Pass::Quick, &kept);
    assert!(close(&image_of(made).data, &window_sums(8..15)) && note.is_none());
    // One end Auto runs to the end of the axis.
    let img = image_of(run(&EnergyWindow, &sig, &window(115.0, f64::NAN), Pass::Full, &kept).0);
    assert!(close(&img.data, &window_sums(30..40)));
}

#[test]
fn a_table_that_skips_gives_a_rough_quick_image_and_an_exact_full_one() {
    let sig = Arc::new(signal());
    let table = (1500..20000).step_by(100).find_map(|lim| EnergyIndex::build(&sig, lim, &crate::spectrum::Control::none()).ok().filter(|ix| ix.step() > 1)).expect("a limit that skips channels");
    let (step, stored) = (table.step(), table.window(8..15).unwrap());
    assert!(!stored.1.exact);
    let kept = Slot::default();
    kept.put(table.memory_bytes() as u64, Table { of: Arc::downgrade(&sig), ix: Some(Arc::new(table)) });
    let v = window(104.0, 107.0);
    let (made, note) = run(&EnergyWindow, &sig, &v, Pass::Quick, &kept);
    let quick: Vec<f32> = stored.0.iter().map(|&x| x as f32).collect();
    assert!(close(&image_of(made).data, &quick), "step {step}");
    assert_eq!(note.as_deref(), Some("≈ 104.0–107.5 eV"));
    let (made, note) = run(&EnergyWindow, &sig, &v, Pass::Full, &kept);
    assert!(close(&image_of(made).data, &window_sums(8..15)) && note.is_none());
    // The table is not made again.
    assert!(kept.get::<Table>().is_some_and(|t| t.ix.as_ref().is_some_and(|i| i.step() == step)));
}

#[test]
fn the_window_is_kept_where_the_next_file_has_its_energies() {
    let sig = signal();
    let feeds = feeds(&sig);
    let mut to = window(f64::NAN, f64::NAN);
    assert!(!EnergyWindow.carry(&window(104.0, 107.0), &mut to, &feeds));
    assert_eq!(to[0].num(), 104.0);
    assert_eq!(to[1].num(), 107.0);
    EnergyWindow.carry(&window(1830.0, 1900.0), &mut to, &feeds);
    assert!(to[0].num().is_nan() && to[1].num().is_nan());
    EnergyWindow.carry(&window(110.0, 1900.0), &mut to, &feeds);
    assert!(to[0].num() == 110.0 && to[1].num().is_nan());
}
