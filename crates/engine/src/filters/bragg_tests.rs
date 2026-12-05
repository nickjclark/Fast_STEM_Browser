use super::*;

#[test]
fn a_fine_lattice_on_a_large_image_still_shows_in_its_outputs() {
    // 1024 px, spots at 0.3 cycles a pixel: shrunk to 512 px they were past its finest
    // frequency, and Lattice 1 came out flat.
    let n = 1024;
    let t = std::f64::consts::TAU;
    let data: Vec<f32> = (0..n * n).map(|i| (2.0 + (t * 0.3 * (i % n) as f64).cos() + (t * 0.3 * (i / n) as f64).cos()) as f32).collect();
    let p = Plane::new(n, n, data);
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let mut v: Params = Bragg::default().params(&info).into_iter().map(|d| d.default).collect();
    v[OBJECTS] = to_value(&[Object::lattice(LatticeKind::Rectangular, [[0.3, 0.0], [0.0, 0.3]], 1, true)]);
    let d = Bragg::default().tool_data(&p, &v, &info, &Stop::never()).unwrap();
    assert_eq!(d.tiles[0].title, "Outputs, centre");
    let one = &d.tiles[0].tiles[1].data;
    let mean = one.iter().map(|x| *x as f64).sum::<f64>() / one.len() as f64;
    let sd = (one.iter().map(|x| (*x as f64 - mean).powi(2)).sum::<f64>() / one.len() as f64).sqrt();
    assert!(sd > 0.5, "Lattice 1 is flat: sd {sd}");
}

#[test]
fn objects_go_into_the_setting_and_back() {
    let list = vec![
        Object::spot([0.1, -0.05], true),
        Object { id: 3, ..Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, false) },
        Object { radius: 7.5, id: 7, ..Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.2]], 1, true) },
        Object::boxed([0.1, 0.3], [0.2, 0.2], false),
        // Five points: a group of eight for the first two and one more for the other three;
        // three points: the same two groups.
        Object::polygon(vec![[0.1, 0.1], [0.2, 0.1], [0.25, 0.2], [0.15, 0.3], [0.05, 0.2]], true).unwrap(),
        Object { radius: 3.0, ..Object::polygon(vec![[-0.1, 0.0], [-0.2, 0.0], [-0.15, 0.1]], false).unwrap() },
        Object::spot([0.05, 0.05], true),
    ];
    let v = to_value(&list);
    let Value::Weights(w) = &v else { unreachable!() };
    assert_eq!(w.len(), (4 + 2 + 2 + 1) * FIELDS);
    assert_eq!(objects(&v), list);
    let flipped_v = flipped(&v);
    assert_eq!(objects(&flipped_v).iter().map(|o| o.on).collect::<Vec<_>>(), [false, true, false, true, false, true, false]);
    // Some were on, so the rest was off; flipped, it is on.
    assert!(!rest_on(&v) && rest_on(&flipped_v) && !rest_on(&flipped(&flipped_v)));
    // A polygon short of its points is skipped; what follows it is still read.
    let mut short = to_value(&[Object::polygon(vec![[0.1, 0.1], [0.2, 0.1], [0.25, 0.2], [0.15, 0.3]], true).unwrap()]);
    if let Value::Weights(w) = &mut short {
        w.truncate(FIELDS);
        w.extend([0.0, 1.0, 1.0, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0]);
    }
    assert_eq!(objects(&short), vec![Object::spot([0.3, 0.3], true)]);
    // Moving a polygon moves its points.
    let m = list[4].moved_by([0.01, -0.02]);
    assert!((m.pts[0][0] - 0.11).abs() < 1e-12 && (m.pts[0][1] - 0.08).abs() < 1e-12 && (m.g[0][1] - (list[4].g[0][1] - 0.02)).abs() < 1e-12);
    assert!(Object::polygon(vec![[0.0, 0.0], [0.1, 0.0]], true).is_none());
    // A box is its centre and half-size, whichever corners it was drawn from.
    assert!((list[3].g[0][0] - 0.15).abs() < 1e-12 && (list[3].g[0][1] - 0.25).abs() < 1e-12);
    assert_eq!(list[3].g[1], Object::boxed([0.2, 0.2], [0.1, 0.3], true).g[1]);
    // A damaged setting can't make a box larger than the FFT, or turned inside out.
    let b = objects(&Value::Weights(vec![4.0, 1.0, 1.0, 0.0, 0.0, -3.0, 9.0, 0.0]));
    assert_eq!(b[0].g[1], [0.5, 0.5]);
    // A hexagonal lattice to order 2 has nine spots, one of each mirror pair.
    assert_eq!(list[1].spots().len(), 9);
    // Odd lengths and unknown shapes are skipped.
    assert!(objects(&Value::Weights(vec![1.0, 2.0])).is_empty());
    assert!(objects(&Value::Weights(vec![9.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])).is_empty());
    // Lattices keep their numbers: those stored in the form of eight numbers are numbered by place.
    let ids = |v: &Value| objects(v).iter().filter(|o| matches!(o.shape, Shape::Lattice(_))).map(|o| o.id).collect::<Vec<_>>();
    assert_eq!(ids(&v), [3, 7]);
    let old: Vec<f64> = [vec![0.0, 1.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0], vec![1.0, 1.0, 1.0, 0.2, 0.0, 0.1, 0.17, 0.0], vec![8.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![2.0, 1.0, 1.0, 0.1, 0.0, 0.0, 0.2, 0.0]].concat();
    assert_eq!(ids(&Value::Weights(old.clone())), [1, 2]);
    assert_eq!(objects(&Value::Weights(old.clone())).len(), 3);
    // Eight groups of nine and nine groups of eight are the same length.
    let mut eights = old.clone();
    for _ in 0..5 {
        eights.extend([0.0, 1.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0]);
    }
    assert_eq!(eights.len(), 72);
    assert_eq!(objects(&Value::Weights(eights)).len(), 8);
    let nines = to_value(&(0..8).map(|k| Object { id: k + 1, ..Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.2]], 1, true) }).collect::<Vec<_>>());
    assert_eq!(ids(&nines), (1..=8).collect::<Vec<_>>());
    // A lattice with its own aperture keeps it; the others use the shared one.
    assert_eq!((list[2].radius_or(4.0), list[1].radius_or(4.0)), (7.5, 4.0));
}

#[test]
fn the_finest_spacing_is_of_the_first_lattice_s_first_order() {
    // A rectangular lattice of 0.1 and 0.05 cycles a pixel: 10 px is the finest.
    let list = [Object::spot([0.3, 0.0], true), Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.05]], 3, true)];
    assert!((finest_spacing(&list).unwrap() - 10.0).abs() < 1e-9);
    // Hexagonal, 0.1 cycles a pixel at 0 and 120 degrees: 10 px.
    let (s, c) = 120f64.to_radians().sin_cos();
    let hex = Object::lattice(LatticeKind::Hexagonal, [[0.1, 0.0], [0.1 * c, 0.1 * s]], 2, true);
    assert!((finest_spacing(&[hex]).unwrap() - 10.0).abs() < 1e-9);
    assert_eq!(finest_spacing(&[Object::spot([0.3, 0.0], true)]), None);
}

#[test]
fn each_lattice_and_the_rest_come_out_of_one_filter() {
    use crate::filters::{NoChannels, Stop};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU32;
    let n = 64;
    // Two waves, one per lattice, on a flat background.
    let wave = |fx: f64, fy: f64| (0..n * n).map(move |i| (std::f64::consts::TAU * (fx * (i % n) as f64 + fy * (i / n) as f64)).cos());
    let a: Vec<f64> = wave(8.0 / 64.0, 0.0).collect();
    let b: Vec<f64> = wave(0.0, 12.0 / 64.0).collect();
    let img = Plane::new(n, n, a.iter().zip(&b).map(|(x, y)| (10.0 + x + y) as f32).collect());
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let list = [
        Object::lattice(LatticeKind::Rectangular, [[8.0 / 64.0, 0.0], [0.0, 40.0 / 64.0]], 1, true),
        Object::lattice(LatticeKind::Rectangular, [[0.0, 12.0 / 64.0], [40.0 / 64.0, 0.0]], 1, false),
    ];
    let mut v: Params = Bragg::default().params(&info).into_iter().map(|d| d.default).collect();
    v[OBJECTS] = to_value(&list);
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    let corr = |o: &[f32], w: &[f64]| o.iter().zip(w).map(|(p, q)| (*p as f64 - 10.0) * q).sum::<f64>() / w.iter().map(|q| q * q).sum::<f64>();
    // Lattice 2 alone: its wave, not lattice 1's, though lattice 2 is switched off.
    v[OUTPUT] = Value::Choice(lattice_output(2));
    let o = Bragg::default().apply(&img, &v, &cx).unwrap();
    assert!(corr(&o, &b) > 0.9 && corr(&o, &a).abs() < 0.1);
    // The rest: both waves gone.
    v[OUTPUT] = Value::Choice(OUTPUT_REST);
    let o = Bragg::default().apply(&img, &v, &cx).unwrap();
    assert!(corr(&o, &a).abs() < 0.1 && corr(&o, &b).abs() < 0.1);
    // A lattice that isn't there says so.
    v[OUTPUT] = Value::Choice(lattice_output(3));
    assert!(Bragg::default().apply(&img, &v, &cx).is_err());
}

#[test]
fn a_box_switched_on_or_off_keeps_or_removes_what_it_covers() {
    use crate::filters::{NoChannels, Stop};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU32;
    let n = 64;
    let wave = |fx: f64, fy: f64| (0..n * n).map(move |i| (std::f64::consts::TAU * (fx * (i % n) as f64 + fy * (i / n) as f64)).cos()).collect::<Vec<f64>>();
    // One wave inside the box (8 cycles across), one outside it (20 cycles down).
    let (a, b) = (wave(8.0 / 64.0, 0.0), wave(0.0, 20.0 / 64.0));
    let img = Plane::new(n, n, a.iter().zip(&b).map(|(x, y)| (10.0 + x + y) as f32).collect());
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let mut v: Params = Bragg::default().params(&info).into_iter().map(|d| d.default).collect();
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    let corr = |o: &[f32], w: &[f64]| o.iter().zip(w).map(|(p, q)| (*p as f64 - 10.0) * q).sum::<f64>() / w.iter().map(|q| q * q).sum::<f64>();
    // From 4 to 12 cycles across and -4 to 4 down.
    let boxed = Object::boxed([4.0 / 64.0, -4.0 / 64.0], [12.0 / 64.0, 4.0 / 64.0], true);
    v[OBJECTS] = to_value(&[boxed.clone()]);
    let o = Bragg::default().apply(&img, &v, &cx).unwrap();
    assert!(corr(&o, &a) > 0.95 && corr(&o, &b).abs() < 0.05, "kept: {} {}", corr(&o, &a), corr(&o, &b));
    v[OBJECTS] = to_value(&[Object { on: false, ..boxed }]);
    let o = Bragg::default().apply(&img, &v, &cx).unwrap();
    assert!(corr(&o, &a).abs() < 0.05 && corr(&o, &b) > 0.95, "removed: {} {}", corr(&o, &a), corr(&o, &b));
    assert_eq!(Bragg::default().summary(&v, &info), "1 box");
    // A triangle round the first wave's spot does the same as the box.
    let tri = Object::polygon(vec![[4.0 / 64.0, -5.0 / 64.0], [14.0 / 64.0, 0.0], [4.0 / 64.0, 5.0 / 64.0]], true).unwrap();
    v[OBJECTS] = to_value(&[tri.clone()]);
    let o = Bragg::default().apply(&img, &v, &cx).unwrap();
    assert!(corr(&o, &a) > 0.95 && corr(&o, &b).abs() < 0.05, "triangle kept: {} {}", corr(&o, &a), corr(&o, &b));
    v[OBJECTS] = to_value(&[Object { on: false, ..tri }]);
    let o = Bragg::default().apply(&img, &v, &cx).unwrap();
    assert!(corr(&o, &a).abs() < 0.05 && corr(&o, &b) > 0.95, "triangle removed: {} {}", corr(&o, &a), corr(&o, &b));
    assert_eq!(Bragg::default().summary(&v, &info), "1 polygon");
}

/// A small made-up image: a wave for each of two lattices, one under a single spot, one
/// under a box, and a bumpy background, on a mean of 10.
fn made_up(n: usize) -> Plane {
    let t = std::f64::consts::TAU;
    let wave = |fx: f64, fy: f64, i: usize| (t * (fx * (i % n) as f64 + fy * (i / n) as f64)).cos();
    let data = (0..n * n).map(|i| {
        let bumpy = ((i * 7919) % 101) as f64 / 101.0 - 0.5;
        10.0 + wave(8.0 / 64.0, 0.0, i) + 0.8 * wave(0.0, 12.0 / 64.0, i) + 0.6 * wave(20.0 / 64.0, 20.0 / 64.0, i) + 0.5 * wave(-20.0 / 64.0, 6.0 / 64.0, i) + 0.3 * bumpy
    });
    Plane::new(n, n, data.map(|x| x as f32).collect())
}

/// Lattice 1, a spot, lattice 2 and a box, none overlapping, with Keep (true) or Remove.
fn four(keep: [bool; 4]) -> Vec<Object> {
    vec![
        Object::lattice(LatticeKind::Rectangular, [[8.0 / 64.0, 0.0], [0.0, 40.0 / 64.0]], 1, keep[0]),
        Object::spot([20.0 / 64.0, 20.0 / 64.0], keep[1]),
        Object::lattice(LatticeKind::Rectangular, [[0.0, 12.0 / 64.0], [40.0 / 64.0, 0.0]], 1, keep[2]),
        Object::boxed([-23.0 / 64.0, 3.0 / 64.0], [-17.0 / 64.0, 9.0 / 64.0], keep[3]),
    ]
}

/// What the filter gave before the switches: Output 0 Keep/Remove, 1 to 4 that lattice alone,
/// 5 the rest. Its own working, word for word.
fn old_apply(p: &Plane, list: &[Object], output: usize, shared: f64, soft: f64) -> Vec<f32> {
    let (fw, fh) = (p.w as f64, p.h as f64);
    let lattices: Vec<&Object> = list.iter().filter(|o| matches!(o.shape, Shape::Lattice(_))).collect();
    let chosen: Vec<(&Object, bool)> = match output {
        1..=4 => vec![(lattices[output - 1], true)],
        5 => list.iter().map(|o| (o, false)).collect(),
        _ => list.iter().map(|o| (o, o.on)).collect(),
    };
    let (mut keep, mut remove) = (Vec::new(), Vec::new());
    for (o, k) in chosen {
        let to: &mut Vec<Aperture> = if k { &mut keep } else { &mut remove };
        let r = o.radius_or(shared);
        if o.shape == Shape::Box {
            to.push(Aperture { at: [o.g[0][0] * fw, o.g[0][1] * fh], radius: r, half: Some([o.g[1][0] * fw, o.g[1][1] * fh]), poly: None });
            continue;
        }
        for (_, _, q) in o.spots() {
            to.push(Aperture::disc([q[0] * fw, q[1] * fh], r));
        }
    }
    spectral::bragg_mask(&p.data, p.w, p.h, &keep, &remove, soft, [1.0, 1.0], &Stop::never()).unwrap()
}

fn run(p: &Plane, v: &Params) -> Vec<f32> {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU32;
    let info = ImageInfo { w: p.w, h: p.h, ..Default::default() };
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    Bragg::default().apply(p, v, &cx).unwrap()
}

fn defaults() -> Params {
    Bragg::default().params(&ImageInfo::default()).into_iter().map(|d| d.default).collect()
}

#[test]
fn old_keep_remove_and_output_settings_become_switches_that_give_the_same_image() {
    let img = made_up(64);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // (Keep or Remove for each, old Output, then each one's switch and the rest's.)
    let cases: [([bool; 4], usize, [bool; 4], bool); 7] = [
        // Keep on some: those on, the rest off.
        ([true, false, true, false], 0, [true, false, true, false], false),
        ([true, true, true, true], 0, [true, true, true, true], false),
        ([false, true, false, false], 0, [false, true, false, false], false),
        // Everything on Remove: only the rest on.
        ([false, false, false, false], 0, [false, false, false, false], true),
        // Lattice k: only lattice k on, whatever its Keep or Remove.
        ([true, true, false, true], 2, [false, false, true, false], false),
        ([false, true, true, false], 1, [true, false, false, false], false),
        // The rest: only the rest on.
        ([true, false, true, true], 5, [false, false, false, false], true),
    ];
    for (n, (keep, output, on, rest)) in cases.into_iter().enumerate() {
        let list = four(keep);
        let old = old_apply(&img, &list, output, 4.0, 0.5);
        let mut v = defaults();
        v[OBJECTS] = to_value(&list);
        v[OUTPUT] = Value::Choice(output);
        upgrade(&mut v);
        assert_eq!(v[OUTPUT], Value::Choice(0), "case {n}");
        assert_eq!(objects(&v[OBJECTS]).iter().map(|o| o.on).collect::<Vec<_>>(), on, "case {n}");
        assert_eq!(rest_on(&v[OBJECTS]), rest, "case {n}");
        assert_eq!(bits(&run(&img, &v)), bits(&old), "case {n}: not the image it was");
        // Upgraded once is upgraded: a second time changes nothing.
        let again = v.clone();
        upgrade(&mut v);
        assert_eq!(v, again, "case {n}");
    }
    // The outputs Save's Each output and the Outputs view make are each lattice and the rest
    // as they were.
    let list = four([true, false, true, false]);
    let mut v = defaults();
    v[OBJECTS] = with_rest(&list, false);
    for (output, old) in [(lattice_output(1), 1), (lattice_output(2), 2), (OUTPUT_REST, 5)] {
        v[OUTPUT] = Value::Choice(output);
        assert_eq!(bits(&run(&img, &v)), bits(&old_apply(&img, &list, old, 4.0, 0.5)), "output {output}");
    }
}

#[test]
fn the_switches_add_up_to_the_image() {
    let img = made_up(64);
    let list = four([true; 4]);
    let with = |on: [bool; 4], rest: bool| {
        let mut v = defaults();
        let l: Vec<Object> = list.iter().zip(on).map(|(o, on)| Object { on, ..o.clone() }).collect();
        v[OBJECTS] = with_rest(&l, rest);
        run(&img, &v)
    };
    let mean = (img.data.iter().map(|x| *x as f64).sum::<f64>() / img.data.len() as f64) as f32;
    // Everything on: the image. Nothing on: its mean.
    assert_eq!(with([true; 4], true), img.data.to_vec());
    assert!(with([false; 4], false).iter().all(|x| *x == mean));
    // The rest alone and the apertures alone add up to the image and its mean. (Each aperture
    // on its own doesn't quite add up to them all at once: the border the image is extended
    // by is made from the filter's own result.)
    let worst = with([false; 4], true).iter().zip(with([true; 4], false)).zip(img.data.iter()).map(|((a, b), x)| ((a - mean) + (b - mean) - (x - mean)).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-4, "{worst}");
    // The rest with one lattice on: the image less the other three.
    let a = with([true, false, false, false], true);
    let b = with([false, true, true, true], false);
    let worst = a.iter().zip(&b).zip(img.data.iter()).map(|((a, b), x)| ((a - mean) + (b - mean) - (x - mean)).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-4, "{worst}");
}

#[test]
fn where_an_aperture_on_overlaps_one_off_the_one_on_wins() {
    let img = made_up(64);
    let lattice = Object::lattice(LatticeKind::Rectangular, [[8.0 / 64.0, 0.0], [0.0, 40.0 / 64.0]], 1, true);
    let on_top = Object::spot([8.0 / 64.0, 0.0], false);
    let mut v = defaults();
    v[OBJECTS] = with_rest(std::slice::from_ref(&lattice), false);
    let alone = run(&img, &v);
    v[OBJECTS] = with_rest(&[lattice.clone(), on_top.clone()], false);
    assert_eq!(run(&img, &v), alone);
    // With the rest on, the spot switched off takes away only the soft edge the lattice's
    // aperture fades over, not its wave.
    v[OBJECTS] = with_rest(&[lattice, on_top], true);
    let t = std::f64::consts::TAU;
    let corr = |o: &[f32]| o.iter().enumerate().map(|(i, x)| (*x as f64 - 10.0) * (t * 8.0 / 64.0 * (i % 64) as f64).cos()).sum::<f64>() / (64.0 * 64.0 / 2.0);
    let (kept, whole) = (corr(&run(&img, &v)), corr(&img.data));
    assert!((kept - whole).abs() < 0.02 * whole, "{kept} of {whole}");
}

#[test]
fn a_lattice_s_spots_left_out_are_kept_and_have_no_aperture() {
    let mut hex = Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, true);
    assert_eq!(hex.spots().len(), 9);
    // A spot and its mirror are one pair, whichever is clicked.
    hex.leave_out(-1, 0);
    hex.leave_out(1, 0);
    hex.leave_out(1, 1);
    hex.leave_out(2, -1);
    hex.leave_out(0, 2);
    assert_eq!(hex.left_out, vec![(1, 0), (1, 1), (2, -1), (0, 2)]);
    assert_eq!((hex.spots().len(), hex.all_spots().len()), (5, 9));
    assert!(!hex.spots().iter().any(|(h, k, _)| (*h, *k) == (1, 0)));
    // Stored and read back, the rest's switch with them; four spots take two groups.
    let list = vec![Object::spot([0.3, 0.1], false), Object { id: 1, ..hex.clone() }, Object { id: 2, ..Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.2]], 1, true) }];
    let v = with_rest(&list, true);
    let Value::Weights(w) = &v else { unreachable!() };
    assert_eq!(w.len(), (1 + 1 + 2 + 1 + 1) * FIELDS);
    assert_eq!(objects(&v), list);
    assert!(rest_on(&v));
    // Kept through the order going down and up, a new basis (Fit), and Duplicate.
    let mut back = objects(&v)[1].clone();
    back.order = 1;
    assert_eq!(back.spots().len(), 2);
    back.order = 2;
    back.g = [[0.21, 0.01], [0.09, 0.18]];
    assert_eq!(back.spots().len(), 5);
    assert_eq!(objects(&flipped(&v))[1].left_out, hex.left_out);
    // Carried to the next image with its lattice, and the rest's switch.
    let mut from = defaults();
    from[OBJECTS] = v.clone();
    let mut to = defaults();
    assert!(Bragg::default().carry(&from, &mut to, &ImageInfo::default()));
    assert_eq!(objects(&to[OBJECTS]), vec![list[1].clone(), list[2].clone()]);
    assert!(rest_on(&to[OBJECTS]));
    // A spot left out of the image's lattice is not in the result.
    let img = made_up(64);
    let mut lattice = Object::lattice(LatticeKind::Rectangular, [[8.0 / 64.0, 0.0], [0.0, 12.0 / 64.0]], 1, true);
    let mut v = defaults();
    let corr = |o: &[f32], fx: f64, fy: f64| {
        let t = std::f64::consts::TAU;
        o.iter().enumerate().map(|(i, x)| (*x as f64 - 10.0) * (t * (fx * (i % 64) as f64 + fy * (i / 64) as f64)).cos()).sum::<f64>() / (64.0 * 64.0 / 2.0)
    };
    v[OBJECTS] = with_rest(std::slice::from_ref(&lattice), false);
    let all = run(&img, &v);
    assert!(corr(&all, 8.0 / 64.0, 0.0) > 0.9 && corr(&all, 0.0, 12.0 / 64.0) > 0.7);
    lattice.leave_out(0, 1);
    v[OBJECTS] = with_rest(std::slice::from_ref(&lattice), false);
    let less = run(&img, &v);
    assert!(corr(&less, 8.0 / 64.0, 0.0) > 0.9 && corr(&less, 0.0, 12.0 / 64.0).abs() < 0.05, "{}", corr(&less, 0.0, 12.0 / 64.0));
}

#[test]
fn outputs_are_the_result_each_lattice_however_many_and_the_rest() {
    let lattice = |f: f64| Object::lattice(LatticeKind::Rectangular, [[f, 0.0], [0.0, f]], 1, true);
    let mut v = defaults();
    v[OBJECTS] = with_rest(&[Object::spot([0.3, 0.0], true)], false);
    assert!(Bragg::default().outputs(&v).is_none());
    v[OBJECTS] = with_rest(&(1..=6).map(|k| lattice(0.05 * k as f64)).collect::<Vec<_>>(), false);
    let o = Bragg::default().outputs(&v).unwrap();
    assert_eq!(o.each.len(), 8);
    assert_eq!(o.each[0], (0, String::new(), "Result".to_string(), String::new()));
    assert_eq!(o.each[6], (lattice_output(6), "_lattice6".to_string(), "Lattice 6".to_string(), "lattice6".to_string()));
    assert_eq!(o.each[7], (OUTPUT_REST, "_rest".to_string(), "The rest".to_string(), String::new()));
    v[OUTPUT] = Value::Choice(lattice_output(5));
    assert_eq!(Bragg::default().summary(&v, &ImageInfo::default()), "lattice 5");
}

#[test]
fn a_lattice_keeps_its_output_key_when_one_before_it_is_deleted() {
    let lattice = |f: f64, id: u32| Object { id, ..Object::lattice(LatticeKind::Rectangular, [[f, 0.0], [0.0, f]], 1, true) };
    let mut list = vec![lattice(0.1, 1), lattice(0.2, 2)];
    assert_eq!(next_id(&list), 3);
    let mut v = defaults();
    v[OBJECTS] = with_rest(&list, false);
    let keys = |v: &Params| Bragg::default().outputs(v).unwrap().each.into_iter().map(|e| (e.1, e.2, e.3)).collect::<Vec<_>>();
    assert_eq!(keys(&v)[1..3], [("_lattice1".to_string(), "Lattice 1".to_string(), "lattice1".to_string()), ("_lattice2".to_string(), "Lattice 2".to_string(), "lattice2".to_string())]);
    list.remove(0);
    v[OBJECTS] = with_rest(&list, false);
    assert_eq!(keys(&v)[1], ("_lattice1".to_string(), "Lattice 1".to_string(), "lattice2".to_string()));
    assert_eq!(next_id(&list), 3);
    // Output 1 is still the first lattice in the list: the one now called Lattice 1.
    assert_eq!(objects(&v[OBJECTS])[0].g[0][0], 0.2);
}
