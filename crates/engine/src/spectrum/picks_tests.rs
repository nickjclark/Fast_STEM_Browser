use std::time::Instant;

use super::super::boxes::made_up::signal;
use super::*;

fn step_until(p: &mut Picks, sig: &Arc<EelsSignal>, pick: Option<Rect>, done: impl Fn(&mut Picks) -> bool) {
    let t = Instant::now();
    while !done(p) {
        p.step(sig, pick, false, || {});
        assert!(t.elapsed().as_secs() < 20, "the sums did not finish");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn the_curve_is_the_pointers_then_the_picks_then_the_whole_images() {
    let sig = Arc::new(signal());
    let mut p = Picks::default();
    step_until(&mut p, &sig, None, |p| p.total.is_some());
    let (c, name) = p.curve(&sig, None, None).unwrap();
    assert_eq!(name, "Sum");
    let want: f64 = (0..6).flat_map(|y| (0..8).map(move |x| (x, y))).map(|(x, y)| sig.spectrum(x, y).unwrap()[10]).sum();
    assert!((c.v[10] - want).abs() < 1e-6 * want);
    // A rectangle's sum.
    let r = Rect { x: 1, y: 1, w: 3, h: 2 };
    step_until(&mut p, &sig, Some(r), |p| p.sum.as_ref().is_some_and(|(pr, _)| *pr == r));
    let (c, name) = p.curve(&sig, None, Some(r)).unwrap();
    assert_eq!(name, "Sum of 3 × 2 at (1, 1)");
    let want: f64 = (1..3).flat_map(|y| (1..4).map(move |x| (x, y))).map(|(x, y)| sig.spectrum(x, y).unwrap()[10]).sum();
    assert!((c.v[10] - want).abs() < 1e-6 * want);
    // One position picked, and the pointer's coming first.
    let one = Rect { x: 2, y: 3, w: 1, h: 1 };
    assert_eq!(p.curve(&sig, None, Some(one)).unwrap().1, "Pixel (2, 3)");
    assert_eq!(p.curve(&sig, Some([7, 5]), Some(one)).unwrap().1, "Pixel (7, 5)");
    assert_eq!((p.curve(&sig, None, None).unwrap().0.spectra, p.curve(&sig, None, Some(r)).unwrap().0.spectra, p.curve(&sig, Some([7, 5]), None).unwrap().0.spectra), (48, 6, 1));
    // Another spectrum image starts the curves again.
    let other = Arc::new(signal());
    p.step(&other, None, false, || {});
    assert!(p.total.is_none() && p.sum.is_none() && !p.settled());
}

#[test]
fn the_share_below_a_level_is_of_every_value_or_of_positions_spread_over_the_scan() {
    let sig = Arc::new(signal());
    let all: Vec<f64> = (0..6).flat_map(|y| (0..8).map(move |x| (x, y))).flat_map(|(x, y)| sig.spectrum(x, y).unwrap()).collect();
    let mut p = Picks::default();
    assert!(p.share_below(15.0).is_none());
    let t = Instant::now();
    while p.share_below(15.0).is_none() {
        p.step(&sig, None, true, || {});
        assert!(t.elapsed().as_secs() < 20, "the values were not read");
        std::thread::sleep(Duration::from_millis(2));
    }
    for level in [0.0, 10.0, 10.5, 15.0, 200.0, 1e9] {
        let want = all.iter().filter(|v| **v < level).count() as f64 / all.len() as f64;
        assert_eq!(p.share_below(level), Some(want), "level {level}");
    }
    // A sample: every third position.
    let few = sorted_values(&sig, 40 * 16, || false).unwrap();
    assert_eq!(few.len(), 16 * 40);
    assert!(few.windows(2).all(|w| w[0] <= w[1]));
    let want: Vec<f32> = {
        let mut v: Vec<f32> = (0..48).step_by(3).flat_map(|i| sig.spectrum(i % 8, i / 8).unwrap()).map(|x| x as f32).collect();
        v.sort_by(f32::total_cmp);
        v
    };
    assert_eq!(few, want);
}
