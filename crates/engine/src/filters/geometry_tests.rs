use super::*;
use crate::filters::{NoChannels, Stop, video::tests::run_list, Layer};
use std::sync::Mutex;
use std::sync::atomic::AtomicU32;
use std::sync::Arc;

fn run(f: &dyn Filter, p: &Plane, v: &Params, info: &ImageInfo, step: f64) -> Plane {
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let cx = Cx { info, step, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    f.apply_plane(p, v, &cx).unwrap()
}

fn ramp(w: usize, h: usize) -> Plane {
    Plane::new(w, h, (0..w * h).map(|i| i as f32).collect())
}

#[test]
fn crop_keeps_its_rectangle_and_says_its_size() {
    let info = ImageInfo { w: 10, h: 8, scale: Some(0.2), unit: "nm".into(), ..Default::default() };
    let v = vec![Value::Num(2.0), Value::Num(3.0), Value::Num(4.0), Value::Num(2.0)];
    let out = run(&Crop, &ramp(10, 8), &v, &info, 1.0);
    assert_eq!((out.w, out.h), (4, 2));
    assert_eq!(*out.data, vec![32.0, 33.0, 34.0, 35.0, 42.0, 43.0, 44.0, 45.0]);
    let i = Crop.output_info(&v, &info).unwrap();
    assert_eq!((i.w, i.h, i.scale), (4, 2, Some(0.2)));
    // A rectangle past the edge is cut back to the image; a new layer keeps everything.
    let past = vec![Value::Num(8.0), Value::Num(0.0), Value::Num(50.0), Value::Num(50.0)];
    assert_eq!(crop_rect(&past, 10, 8), [8, 0, 2, 8]);
    let whole: Params = Crop.params(&info).into_iter().map(|d| d.default).collect();
    assert_eq!(crop_rect(&whole, 10, 8), [0, 0, 10, 8]);
    // On a preview reduced 2 x 2, the same rectangle in its pixels.
    let small = run(&Crop, &ramp(5, 4), &vec![Value::Num(2.0), Value::Num(2.0), Value::Num(6.0), Value::Num(4.0)], &info, 2.0);
    assert_eq!((small.w, small.h), (3, 2));
}

#[test]
fn bin_averages_whole_blocks_and_doubles_the_pixel_size() {
    let info = ImageInfo { w: 5, h: 4, scale: Some(0.1), unit: "nm".into(), ..Default::default() };
    let v = vec![Value::Num(2.0)];
    let out = run(&Bin, &ramp(5, 4), &v, &info, 1.0);
    // The fifth column is a part block: left out.
    assert_eq!((out.w, out.h), (2, 2));
    assert_eq!(*out.data, vec![(0.0 + 1.0 + 5.0 + 6.0) / 4.0, (2.0 + 3.0 + 7.0 + 8.0) / 4.0, (10.0 + 11.0 + 15.0 + 16.0) / 4.0, (12.0 + 13.0 + 17.0 + 18.0) / 4.0]);
    let i = Bin.output_info(&v, &info).unwrap();
    assert_eq!((i.w, i.h), (2, 2));
    assert!((i.scale.unwrap() - 0.2).abs() < 1e-12);
}

#[test]
fn quarter_turns_are_exact_and_anticlockwise() {
    let info = ImageInfo { w: 3, h: 2, ..Default::default() };
    // 0 1 2
    // 3 4 5
    let p = ramp(3, 2);
    let turn = |deg: f64| run(&Rotate, &p, &vec![Value::Num(deg)], &info, 1.0);
    let q = turn(90.0);
    // Anticlockwise: the right column comes to the top.
    assert_eq!((q.w, q.h), (2, 3));
    assert_eq!(*q.data, vec![2.0, 5.0, 1.0, 4.0, 0.0, 3.0]);
    assert_eq!(*turn(180.0).data, vec![5.0, 4.0, 3.0, 2.0, 1.0, 0.0]);
    assert_eq!(*turn(-90.0).data, vec![3.0, 0.0, 4.0, 1.0, 5.0, 2.0]);
    assert_eq!(*turn(360.0).data, *p.data);
}

#[test]
fn a_turn_moves_a_feature_round_and_leaves_no_empty_corners() {
    let n = 101;
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    // A smooth bump 30 px right of the centre.
    let (c, r) = (50.0f64, 30.0f64);
    let p = Plane::new(n, n, (0..n * n).map(|i| {
        let (x, y) = ((i % n) as f64, (i / n) as f64);
        (-(((x - c - r).powi(2) + (y - c).powi(2)) / 18.0)).exp() as f32
    }).collect());
    let out = run(&Rotate, &p, &vec![Value::Num(30.0)], &info, 1.0);
    let (w, h) = (out.w, out.h);
    assert_eq!((w, h), inside(n, n, 30.0));
    // A square turned 30 degrees keeps a square of side n / (cos + sin).
    let side = n as f64 / (30f64.to_radians().cos() + 30f64.to_radians().sin());
    assert!((w as f64 - side).abs() <= 1.0 && w == h, "{w} x {h}, {side}");
    // The bump is now 30 degrees anticlockwise from the right: up and to the right.
    let (i, _) = out.data.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b });
    let (ox, oy) = ((i % w) as f64 - (w as f64 - 1.0) / 2.0, (i / w) as f64 - (h as f64 - 1.0) / 2.0);
    assert!((ox - r * 30f64.to_radians().cos()).abs() < 1.0 && (oy + r * 30f64.to_radians().sin()).abs() < 1.0, "{ox} {oy}");
    assert!(out.data.iter().all(|v| v.is_finite()));
}

#[test]
fn points_map_through_each_and_back() {
    let info = ImageInfo { w: 30, h: 20, ..Default::default() };
    let crop = vec![Value::Num(4.0), Value::Num(3.0), Value::Num(10.0), Value::Num(8.0)];
    assert_eq!(Crop.map_point(&crop, &info, [5.5, 3.5], false), [1.5, 0.5]);
    assert_eq!(Bin.map_point(&vec![Value::Num(2.0)], &info, [5.0, 3.0], false), [2.5, 1.5]);
    for (f, v) in [(&Crop as &dyn Filter, crop.clone()), (&Bin, vec![Value::Num(3.0)]), (&Rotate, vec![Value::Num(30.0)]), (&Rotate, vec![Value::Num(-90.0)])] {
        let q = f.map_point(&v, &info, [7.25, 11.5], false);
        let back = f.map_point(&v, &info, q, true);
        assert!((back[0] - 7.25).abs() < 1e-9 && (back[1] - 11.5).abs() < 1e-9, "{} {back:?}", f.id());
    }
    // A quarter turn as the exact turn does it: input pixel (x, y) to (y, w - 1 - x).
    let q = Rotate.map_point(&vec![Value::Num(90.0)], &info, [2.5, 7.5], false);
    assert_eq!(q, [7.5, 30.0 - 2.5]);
    let p = ramp(30, 20);
    let out = run(&Rotate, &p, &vec![Value::Num(90.0)], &info, 1.0);
    assert_eq!(out.data[(30 - 1 - 2) * out.w + 7], p.data[7 * 30 + 2]);
    // The centre stays the centre at any angle.
    assert_eq!(Rotate.map_point(&vec![Value::Num(17.0)], &info, [15.0, 10.0], false).map(|v| (v * 1e6).round() / 1e6), {
        let (ow, oh) = inside(30, 20, 17.0);
        [ow as f64 / 2.0, oh as f64 / 2.0]
    });
}

#[test]
fn filters_after_them_work_on_the_new_image() {
    let info = ImageInfo { w: 64, h: 48, scale: Some(0.1), unit: "nm".into(), ..Default::default() };
    let mut crop = Layer::new(Arc::new(Crop), &info);
    crop.params = vec![Value::Num(8.0), Value::Num(8.0), Value::Num(40.0), Value::Num(32.0)];
    let bin = Layer::new(Arc::new(Bin), &info);
    let mut rot = Layer::new(Arc::new(Rotate), &info);
    rot.params[ANGLE] = Value::Num(90.0);
    let layers = vec![crop, bin, rot];
    let (d, failure) = run_list(ramp(64, 48), &info, &layers, false);
    assert!(failure.is_none(), "{failure:?}");
    assert_eq!(d.len(), 16 * 20);
}
