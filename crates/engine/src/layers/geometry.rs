//! Crop, bin and rotate: filters that change the image's size, so every filter after them works on
//! the new image (`Filter::output_info`). Positions and sizes are in pixels of the image they are
//! given at full size; on a reduced preview they are divided by `Cx::step`.

use rayon::prelude::*;

use super::{Cx, Filter, FilterError, ImageInfo, Kind, OpensOn, ParamDef, Params, Plane, Unit, Value};

/// Crop's settings.
pub const LEFT: usize = 0;
pub const TOP: usize = 1;
pub const WIDTH: usize = 2;
pub const HEIGHT: usize = 3;

/// Keeps a rectangle of the image.
pub struct Crop;

/// The rectangle kept, within an image `w` x `h`: left, top, width, height, at least one pixel.
fn crop_rect(v: &Params, w: usize, h: usize) -> [usize; 4] {
    let at = |i: usize| v.get(i).map_or(0.0, |x| x.num()).max(0.0).round() as usize;
    let (x0, y0) = (at(LEFT).min(w.saturating_sub(1)), at(TOP).min(h.saturating_sub(1)));
    let cw = at(WIDTH).clamp(1, (w - x0).max(1));
    let ch = at(HEIGHT).clamp(1, (h - y0).max(1));
    [x0, y0, cw, ch]
}

fn cut(p: &Plane, [x0, y0, cw, ch]: [usize; 4]) -> Plane {
    let d: Vec<f32> = (y0..y0 + ch).flat_map(|y| p.data[y * p.w + x0..y * p.w + x0 + cw].iter().copied()).collect();
    Plane::new(cw, ch, d)
}

impl Filter for Crop {
    fn group(&self) -> &'static str {
        "Size"
    }
    fn id(&self) -> &'static str {
        "crop"
    }
    /// The input with what it keeps drawn on it, beside the result.
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Crop"
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let px = |label, max: usize, default: usize| ParamDef { label, kind: Kind::Num { min: 0.0, max: max.max(1) as f64, log: false, int: true, unit: Unit::Px }, default: Value::Num(default as f64), show_if: None };
        vec![px("Left", info.w, 0), px("Top", info.h, 0), px("Width", info.w, info.w), px("Height", info.h, info.h)]
    }
    fn summary(&self, v: &Params, info: &ImageInfo) -> String {
        let [x0, y0, cw, ch] = crop_rect(v, info.w, info.h);
        format!("{cw} x {ch} at {x0}, {y0}")
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, _: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Err(FilterError::Msg("Crop changes the size".into()))
    }
    fn output_info(&self, v: &Params, input: &ImageInfo) -> Option<ImageInfo> {
        let [_, _, cw, ch] = crop_rect(v, input.w, input.h);
        Some(ImageInfo { w: cw, h: ch, ..input.clone() })
    }
    fn apply_plane(&self, p: &Plane, v: &Params, cx: &Cx) -> Result<Plane, FilterError> {
        let [x0, y0, cw, ch] = crop_rect(v, cx.info.w.max(p.w), cx.info.h.max(p.h));
        if cx.step == 1.0 && (p.w, p.h) == (cx.info.w, cx.info.h) {
            return Ok(cut(p, [x0, y0, cw, ch]));
        }
        // A reduced preview: the same rectangle in its pixels.
        let k = cx.step.max(1.0);
        let s = |v: usize| (v as f64 / k).round() as usize;
        let (x, y) = (s(x0).min(p.w.saturating_sub(1)), s(y0).min(p.h.saturating_sub(1)));
        Ok(cut(p, [x, y, s(cw).clamp(1, p.w - x), s(ch).clamp(1, p.h - y)]))
    }
    fn map_point(&self, v: &Params, input: &ImageInfo, p: [f64; 2], back: bool) -> [f64; 2] {
        let [x0, y0, ..] = crop_rect(v, input.w, input.h);
        let (x0, y0) = (x0 as f64, y0 as f64);
        if back { [p[0] + x0, p[1] + y0] } else { [p[0] - x0, p[1] - y0] }
    }
}

/// Bin's setting.
pub const FACTOR: usize = 0;

/// Averages blocks of factor x factor pixels: the image smaller by the factor, its pixels larger.
/// A part block at the right or bottom edge is left out.
pub struct Bin;

fn factor(v: &Params) -> usize {
    v.get(FACTOR).map_or(2.0, |x| x.num()).round().clamp(1.0, 64.0) as usize
}

/// Mean of each `k` x `k` block, whole blocks only (at least one).
fn bin(p: &Plane, k: usize) -> Plane {
    let (bw, bh) = ((p.w / k).max(1), (p.h / k).max(1));
    let (kx, ky) = (k.min(p.w), k.min(p.h));
    let scale = 1.0 / (kx * ky) as f32;
    let mut out = vec![0f32; bw * bh];
    out.par_chunks_mut(bw).enumerate().for_each(|(by, row)| {
        for y in by * ky..by * ky + ky {
            let src = &p.data[y * p.w..y * p.w + p.w];
            for (bx, o) in row.iter_mut().enumerate() {
                *o += src[bx * kx..bx * kx + kx].iter().sum::<f32>();
            }
        }
        row.iter_mut().for_each(|o| *o *= scale);
    });
    Plane::new(bw, bh, out)
}

impl Filter for Bin {
    fn group(&self) -> &'static str {
        "Size"
    }
    fn id(&self) -> &'static str {
        "bin"
    }
    /// The input with what it keeps drawn on it, beside the result.
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Bin"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![ParamDef { label: "Factor", kind: Kind::Num { min: 2.0, max: 16.0, log: false, int: true, unit: Unit::None }, default: Value::Num(2.0), show_if: None }]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        format!("{0} x {0}", factor(v))
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, _: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Err(FilterError::Msg("Bin changes the size".into()))
    }
    fn output_info(&self, v: &Params, input: &ImageInfo) -> Option<ImageInfo> {
        let k = factor(v);
        Some(ImageInfo { w: (input.w / k).max(1), h: (input.h / k).max(1), scale: input.scale.map(|s| s * k as f64), ..input.clone() })
    }
    fn apply_plane(&self, p: &Plane, v: &Params, cx: &Cx) -> Result<Plane, FilterError> {
        cx.stop.check()?;
        Ok(bin(p, factor(v)))
    }
    fn map_point(&self, v: &Params, _: &ImageInfo, p: [f64; 2], back: bool) -> [f64; 2] {
        let k = factor(v) as f64;
        if back { [p[0] * k, p[1] * k] } else { [p[0] / k, p[1] / k] }
    }
}

/// Rotate's setting: degrees, anticlockwise on screen.
pub const ANGLE: usize = 0;

/// Turns the image and keeps the largest upright rectangle inside it, so there are no empty
/// corners for later filters to see. Quarter turns are exact; other angles are interpolated
/// (bicubic).
pub struct Rotate;

fn angle(v: &Params) -> f64 {
    let a = v.get(ANGLE).map_or(0.0, |x| x.num());
    if a.is_finite() { a.rem_euclid(360.0) } else { 0.0 }
}

/// Quarter turns, if the angle is one (0 to 3).
fn quarter(a: f64) -> Option<usize> {
    let q = a / 90.0;
    ((q - q.round()).abs() < 1e-9).then(|| (q.round() as usize) % 4)
}

/// The largest upright rectangle inside a `w` x `h` image turned by `a` degrees.
fn inside(w: usize, h: usize, a: f64) -> (usize, usize) {
    if let Some(q) = quarter(a) {
        return if q % 2 == 0 { (w, h) } else { (h, w) };
    }
    let (w, h) = (w as f64, h as f64);
    let (s, c) = (a.to_radians().sin().abs(), a.to_radians().cos().abs());
    let (long, short) = if w >= h { (w, h) } else { (h, w) };
    let (wr, hr) = if short <= 2.0 * s * c * long || (s - c).abs() < 1e-10 {
        let x = 0.5 * short;
        if w >= h { (x / s, x / c) } else { (x / c, x / s) }
    } else {
        let c2 = c * c - s * s;
        ((w * c - h * s) / c2, (h * c - w * s) / c2)
    };
    ((wr.floor() as usize).max(1), (hr.floor() as usize).max(1))
}

/// Keys' cubic (a = -0.5): its four weights for a point `t` (0 to 1) past the second sample.
fn cubic(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2]
}

fn rotate(p: &Plane, a: f64, cx: &Cx) -> Result<Plane, FilterError> {
    let (w, h) = (p.w, p.h);
    let (ow, oh) = inside(w, h, a);
    if let Some(q) = quarter(a) {
        // Exact: each output pixel is one input pixel. Anticlockwise on screen, y down.
        let src = |x: usize, y: usize| match q {
            0 => p.data[y * w + x],
            1 => p.data[x * w + (w - 1 - y)],
            2 => p.data[(h - 1 - y) * w + (w - 1 - x)],
            _ => p.data[(h - 1 - x) * w + y],
        };
        let d: Vec<f32> = (0..oh).into_par_iter().flat_map_iter(|y| (0..ow).map(move |x| src(x, y))).collect();
        return Ok(Plane::new(ow, oh, d));
    }
    let (s, c) = (a.to_radians().sin(), a.to_radians().cos());
    let (icx, icy) = ((w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0);
    let (ocx, ocy) = ((ow as f64 - 1.0) / 2.0, (oh as f64 - 1.0) / 2.0);
    let at = |x: isize, y: isize| p.data[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize];
    let mut out = vec![0f32; ow * oh];
    out.par_chunks_mut(ow).enumerate().try_for_each(|(y, row)| {
        cx.stop.check()?;
        let v = y as f64 - ocy;
        for (x, o) in row.iter_mut().enumerate() {
            let u = x as f64 - ocx;
            // The input point this output pixel shows: turned back.
            let (sx, sy) = (icx + u * c - v * s, icy + u * s + v * c);
            let (fx, fy) = (sx.floor(), sy.floor());
            let (wx, wy) = (cubic((sx - fx) as f32), cubic((sy - fy) as f32));
            let (ix, iy) = (fx as isize, fy as isize);
            let mut acc = 0f32;
            for (j, wyj) in wy.iter().enumerate() {
                let yy = iy - 1 + j as isize;
                let mut r = 0f32;
                for (i, wxi) in wx.iter().enumerate() {
                    r += wxi * at(ix - 1 + i as isize, yy);
                }
                acc += wyj * r;
            }
            *o = acc;
        }
        Ok::<(), FilterError>(())
    })?;
    Ok(Plane::new(ow, oh, out))
}

impl Filter for Rotate {
    fn group(&self) -> &'static str {
        "Size"
    }
    fn id(&self) -> &'static str {
        "rotate"
    }
    /// The input with what it keeps drawn on it, beside the result.
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Rotate"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![ParamDef { label: "Angle", kind: Kind::Typed { min: -180.0, max: 180.0, suffix: "°" }, default: Value::Num(90.0), show_if: None }]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        format!("{:.1}°", v.get(ANGLE).map_or(0.0, |x| x.num()))
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, _: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Err(FilterError::Msg("Rotate changes the size".into()))
    }
    fn output_info(&self, v: &Params, input: &ImageInfo) -> Option<ImageInfo> {
        let (w, h) = inside(input.w, input.h, angle(v));
        Some(ImageInfo { w, h, ..input.clone() })
    }
    fn apply_plane(&self, p: &Plane, v: &Params, cx: &Cx) -> Result<Plane, FilterError> {
        if !p.data.iter().all(|x| x.is_finite()) {
            return Err(FilterError::Msg("Image has NaN or infinite values".into()));
        }
        rotate(p, angle(v), cx)
    }
    fn map_point(&self, v: &Params, input: &ImageInfo, p: [f64; 2], back: bool) -> [f64; 2] {
        let a = angle(v);
        let (ow, oh) = inside(input.w, input.h, a);
        let (s, c) = (a.to_radians().sin(), a.to_radians().cos());
        let (ic, oc) = ([input.w as f64 / 2.0, input.h as f64 / 2.0], [ow as f64 / 2.0, oh as f64 / 2.0]);
        if back {
            // As `rotate` samples: the output point turned back into the input.
            let (u, w) = (p[0] - oc[0], p[1] - oc[1]);
            [ic[0] + u * c - w * s, ic[1] + u * s + w * c]
        } else {
            let (a, b) = (p[0] - ic[0], p[1] - ic[1]);
            [oc[0] + a * c + b * s, oc[1] - a * s + b * c]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{NoChannels, Stop, infos, video::process_plane, Layer};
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
        let sizes: Vec<(usize, usize)> = infos(&layers, &info).iter().map(|i| (i.w, i.h)).collect();
        assert_eq!(sizes, [(64, 48), (40, 32), (20, 16), (16, 20)]);
        let (d, failure) = process_plane(ramp(64, 48), &info, &layers, &NoChannels, &Stop::never(), false, true).unwrap();
        assert!(failure.is_none(), "{failure:?}");
        assert_eq!(d.len(), 16 * 20);
    }
}
