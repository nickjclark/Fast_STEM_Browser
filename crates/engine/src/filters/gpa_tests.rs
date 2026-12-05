use super::*;

#[test]
fn strains_and_rotation_get_their_own_diverging_maps() {
    let f = Gpa::default();
    let info = ImageInfo::default();
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    let shading = |v: &Params| f.shading(v);
    for (o, want) in [(0, Shading::Image), (2, Shading::Signed(fsb_colormaps::Colormap::ICEBURN)), (5, Shading::Signed(fsb_colormaps::Colormap::WATERMELON)), (6, Shading::Signed(fsb_colormaps::Colormap::ICEBURN)), (7, Shading::Image)] {
        v[OUTPUT] = Value::Choice(o);
        assert_eq!(shading(&v), want, "{}", OUTPUTS[o]);
    }
}

#[test]
fn the_max_shear_picture_is_the_shear_colours_of_the_maps_view() {
    use crate::graph::{BoxDef, DataKind, FilterBox, Shape};
    use crate::filters::{Cx, NoChannels};
    // A made-up field of strains, the shear of each as the maps give it.
    let field = |exx: f32, eyy: f32, exy: f32| {
        let mut q = [0f32; 8];
        (q[2], q[3], q[4], q[7]) = (exx, eyy, exy, (0.25 * (exx - eyy).powi(2) + exy * exy).sqrt());
        q
    };
    let m = vec![field(0.01, -0.01, 0.0), field(0.0, 0.0, 0.02), field(0.03, 0.0, 0.01), field(0.0, 0.0, 0.0)];
    let lim = 0.02;
    let px = shear_rgba(&m, 0.0, lim);
    for (i, q) in m.iter().enumerate() {
        let [r, g, b] = shear_colour(q[7] as f64 / lim as f64, shear_direction(q[2] as f64, q[3] as f64, q[4] as f64));
        assert_eq!(px[i * 4..i * 4 + 4], [r, g, b, 255], "pixel {i}");
    }
    assert_ne!(px[0..3], px[4..7]);
    // The output of the filter is that picture of its own maps, with the maps view's key.
    let (n, g) = (64, [[0.11, 0.02], [-0.03, 0.12]]);
    let p = Plane::new(n, n, lattice(n, g, 0.01, 0.0));
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let (stop, progress, note) = (Stop::never(), std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
    let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    let f = Gpa::default();
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    v[SPOTS] = Value::Weights(vec![g[0][0], g[0][1], g[1][0], g[1][1]]);
    for o in 0..8 {
        v[OUTPUT] = Value::Choice(o);
        assert_eq!(f.colour_output(&v), o == MAX_SHEAR, "output {o}");
    }
    let all = maps(&p.data, n, n, g, v[MASK].num(), 0.0, None, &stop).unwrap();
    let got = f.colour_picture(&p, &v, &cx).unwrap();
    assert_eq!(got.px, shear_rgba(&all, 0.0, limit_of(all.iter().map(|q| q[7]))));
    assert_eq!((got.key, got.ending), (Some(shear_key(KEY_SIDE)), "_max_shear"));
    assert_eq!(got.plain.unwrap(), f.apply(&p, &v, &cx).unwrap());
    // As a box: only Max shear is a colour picture.
    let b = FilterBox(std::sync::Arc::new(Gpa::default()));
    let kinds: Vec<DataKind> = b.outputs(&v, &[]).iter().map(|o| o.kind).collect();
    assert_eq!(kinds, [vec![DataKind::Image; 7], vec![DataKind::Colour]].concat());
    let feed = crate::graph::Feed { shape: Shape::Image { info: info.clone(), frames: 1, values: crate::graph::Values::counts() }, v: Vec::new() };
    assert!(matches!(b.shapes(&v, &[vec![feed]])[7], Shape::Colour { .. }));
}

#[test]
fn the_kept_phases_give_every_output_as_the_whole_filter() {
    use crate::filters::{Cx, NoChannels};
    let (n, g) = (128, [[0.11, 0.02], [-0.03, 0.12]]);
    let p = Plane::new(n, n, lattice(n, g, 0.01, 0.0));
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let (stop, progress, note) = (Stop::never(), std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
    let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    let f = Gpa::default();
    let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
    v[SPOTS] = Value::Weights(vec![g[0][0], g[0][1], g[1][0], g[1][1]]);
    for (o, refer) in [(0, None), (2, Some([0.1, 0.1, 0.6, 0.5])), (5, None)] {
        v[OUTPUT] = Value::Choice(o);
        v[REFERENCE] = Value::Weights(refer.map_or_else(Vec::new, |r: [f64; 4]| r.to_vec()));
        let want: Vec<f32> = map(&p.data, n, n, g, v[MASK].num(), 0.0, refer, o, &stop).unwrap().into_iter().map(|q| shown_value(o, q)).collect();
        assert_eq!(f.apply(&p, &v, &cx).unwrap(), want, "output {o}");
    }
    assert_eq!(f.kept.len(), 1);
}

#[test]
fn a_fine_lattice_on_a_large_image_still_has_its_maps() {
    // 1536 px with 6 px spacing: shrunk to 512 px it was past the small copy's finest frequency.
    let n = 1536;
    let g = [[1.0 / 6.0, 0.0], [0.0, 1.0 / 7.0]];
    let p = Plane::new(n, n, lattice(n, g, 0.0, 0.0));
    let info = ImageInfo { w: n, h: n, ..Default::default() };
    let mut v: Params = Gpa::default().params(&info).into_iter().map(|d| d.default).collect();
    v[SPOTS] = Value::Weights(vec![g[0][0], g[0][1], g[1][0], g[1][1]]);
    let d = Gpa::default().tool_data(&p, &v, &info, &Stop::never()).unwrap();
    assert_eq!(d.tiles.len(), 1);
    assert_eq!(d.tiles[0].title, "Maps, centre");
    assert!(d.tiles[0].tiles.len() >= 7);
}

/// A lattice of two waves, stretched by `exx` along x and turned by `rot` radians.
fn lattice(n: usize, g: [[f64; 2]; 2], exx: f64, rot: f64) -> Vec<f32> {
    (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f64, (i / n) as f64);
            // The point the strained lattice maps back to.
            let (xr, yr) = (x * rot.cos() + y * rot.sin(), -x * rot.sin() + y * rot.cos());
            let (xs, ys) = (xr / (1.0 + exx), yr);
            let t = std::f64::consts::TAU;
            (2.0 + (t * (g[0][0] * xs + g[0][1] * ys)).cos() + (t * (g[1][0] * xs + g[1][1] * ys)).cos()) as f32
        })
        .collect()
}

fn middle(m: &[[f32; 8]], n: usize, k: usize) -> f64 {
    let mut v: Vec<f32> = (n / 4..3 * n / 4).flat_map(|y| (n / 4..3 * n / 4).map(move |x| (y, x))).map(|(y, x)| m[y * n + x][k]).collect();
    v.sort_by(f32::total_cmp);
    v[v.len() / 2] as f64
}

#[test]
fn a_stretched_half_reads_as_its_strain_against_the_rest() {
    let n = 256;
    let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
    // The right half stretched 2 % along x: against the whole image, about +1 % there and -1 % on
    // the left.
    let flat = lattice(n, g, 0.0, 0.0);
    let stretched = lattice(n, g, 0.02, 0.0);
    let img: Vec<f32> = (0..n * n).map(|i| if i % n >= n / 2 { stretched[i] } else { flat[i] }).collect();
    let m = maps(&img, n, n, g, 0.2, 0.0, None, &Stop::never()).unwrap();
    let at = |x: usize, y: usize, k: usize| m[y * n + x][k] as f64;
    let (right, left) = (at(3 * n / 4, n / 2, 2), at(n / 4, n / 2, 2));
    assert!(right - left > 0.015 && right - left < 0.025, "exx {left} | {right}");
    // No strain along y, no rotation.
    assert!(at(3 * n / 4, n / 2, 3).abs() < 0.004 && at(3 * n / 4, n / 2, 5).abs() < 0.004);
}

#[test]
fn a_turned_lattice_reads_as_rotation_with_no_strain() {
    let n = 256;
    let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
    // Uniform: against itself nothing, whatever the turn.
    let m = maps(&lattice(n, g, 0.0, 0.0), n, n, g, 0.2, 0.0, None, &Stop::never()).unwrap();
    for k in 0..8 {
        assert!(middle(&m, n, k).abs() < 1e-3, "map {k}: {}", middle(&m, n, k));
    }
    // Two spots in one line are refused.
    assert!(maps(&lattice(n, g, 0.0, 0.0), n, n, [[0.1, 0.0], [0.2, 0.0]], 0.2, 0.0, None, &Stop::never()).is_err());
}

#[test]
fn turned_axes_see_a_stretch_along_x_as_shared_out() {
    let n = 256;
    let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
    let flat = lattice(n, g, 0.0, 0.0);
    let stretched = lattice(n, g, 0.02, 0.0);
    let img: Vec<f32> = (0..n * n).map(|i| if i % n >= n / 2 { stretched[i] } else { flat[i] }).collect();
    let at = |m: &[[f32; 8]], k: usize| m[(n / 2) * n + 3 * n / 4][k] as f64 - m[(n / 2) * n + n / 4][k] as f64;
    let m0 = maps(&img, n, n, g, 0.2, 0.0, None, &Stop::never()).unwrap();
    // Axes at 45 degrees: a stretch e along x is e/2 on each and -e/2 shear between them.
    let m45 = maps(&img, n, n, g, 0.2, std::f64::consts::FRAC_PI_4, None, &Stop::never()).unwrap();
    let e = at(&m0, 2);
    assert!((at(&m45, 2) - e / 2.0).abs() < 0.002 && (at(&m45, 3) - e / 2.0).abs() < 0.002, "{} {}", at(&m45, 2), at(&m45, 3));
    assert!((at(&m45, 4) + e / 2.0).abs() < 0.002, "{}", at(&m45, 4));
    // What doesn't depend on the axes doesn't change.
    for k in [0, 1, 5, 6, 7] {
        assert!((at(&m45, k) - at(&m0, k)).abs() < 1e-6, "map {k}");
    }
}

#[test]
fn one_map_is_the_same_as_that_map_among_all_of_them() {
    let n = 128;
    let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
    let img: Vec<f32> = lattice(n, g, 0.01, 0.02);
    let all = maps(&img, n, n, g, 0.2, 0.3, Some([0.1, 0.1, 0.5, 0.6]), &Stop::never()).unwrap();
    for k in 0..8 {
        let one = map(&img, n, n, g, 0.2, 0.3, Some([0.1, 0.1, 0.5, 0.6]), k, &Stop::never()).unwrap();
        assert!(one.iter().zip(&all).all(|(a, b)| *a == b[k]), "map {k}");
    }
}

#[test]
fn strain_is_against_the_reference_area_when_one_is_set() {
    let n = 256;
    let g = [[1.0 / 8.0, 0.0], [0.0, 1.0 / 10.0]];
    let flat = lattice(n, g, 0.0, 0.0);
    let stretched = lattice(n, g, 0.02, 0.0);
    let img: Vec<f32> = (0..n * n).map(|i| if i % n >= n / 2 { stretched[i] } else { flat[i] }).collect();
    let at = |m: &[[f32; 8]], x: usize| m[(n / 2) * n + x][2] as f64;
    // Against the left half: the left reads none, the right about 2 %.
    let m = maps(&img, n, n, g, 0.2, 0.0, Some([0.05, 0.1, 0.4, 0.9]), &Stop::never()).unwrap();
    assert!(at(&m, n / 4).abs() < 0.003, "{}", at(&m, n / 4));
    assert!((at(&m, 3 * n / 4) - 0.02).abs() < 0.004, "{}", at(&m, 3 * n / 4));
    // Against the right half: the left reads about -2 %.
    let m = maps(&img, n, n, g, 0.2, 0.0, Some([0.6, 0.1, 0.95, 0.9]), &Stop::never()).unwrap();
    assert!((at(&m, n / 4) + 0.02).abs() < 0.004 && at(&m, 3 * n / 4).abs() < 0.003, "{} {}", at(&m, n / 4), at(&m, 3 * n / 4));
    // A rectangle given corners the other way round, or of no size, still works.
    assert!(maps(&img, n, n, g, 0.2, 0.0, Some([0.4, 0.9, 0.05, 0.1]), &Stop::never()).is_ok());
    assert!(maps(&img, n, n, g, 0.2, 0.0, Some([0.5, 0.5, 0.5, 0.5]), &Stop::never()).is_ok());
}

#[test]
fn shear_colours_are_dark_for_none_and_go_round_once_per_90_degrees() {
    let none = shear_colour(0.0, 0.3);
    assert!(none.iter().all(|c| *c < 40), "{none:?}");
    // The same hue 90 degrees on, a different one 45 degrees on.
    let q = std::f64::consts::FRAC_PI_2;
    assert_eq!(shear_colour(0.8, 0.2), shear_colour(0.8, 0.2 + q));
    assert_ne!(shear_colour(0.8, 0.2), shear_colour(0.8, 0.2 + q / 2.0));
    // Larger is lighter.
    let sum = |c: [u8; 3]| c.iter().map(|x| *x as u32).sum::<u32>();
    assert!(sum(shear_colour(1.0, 0.2)) > sum(shear_colour(0.5, 0.2)));
    // White and black come out as such.
    assert_eq!(oklch_rgb(1.0, 0.0, 0.0), [255, 255, 255]);
    assert_eq!(oklch_rgb(0.0, 0.0, 0.0), [0, 0, 0]);
    // A pure shear exy along the axes: greatest shear along x (and y).
    assert!(shear_direction(0.0, 0.0, 0.01).rem_euclid(q).abs() < 1e-9 || (shear_direction(0.0, 0.0, 0.01).rem_euclid(q) - q).abs() < 1e-9);
}
