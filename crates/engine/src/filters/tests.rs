use super::*;
use crate::lattice::LatticeKind;

fn info() -> ImageInfo {
    ImageInfo { w: 64, h: 64, ..Default::default() }
}

fn layer(id: &str) -> Layer {
    Layer::new(Registry::builtin().get(id).unwrap(), &info())
}

/// How a point moves between two levels of a list on an image like `info`, as the graph the
/// list is a line of carries it.
pub(crate) fn levels_of(layers: &[Layer], info: &ImageInfo) -> impl Fn(usize, usize, [f64; 2]) -> [f64; 2] {
    crate::graph::Graph::levels_of_list(layers, info)
}

fn bragg_with(objects: &[bragg::Object]) -> Layer {
    let mut b = layer("bragg");
    b.params[bragg::OBJECTS] = bragg::to_value(objects);
    b
}

#[test]
fn a_frame_of_a_series_is_its_own_image_without_a_copy() {
    let series = Arc::new((0..12).map(|v| v as f32).collect::<Vec<f32>>());
    let (a, b) = (Plane::frame_of(series.clone(), 2, 2, 1), Plane::frame_of(series.clone(), 2, 2, 2));
    assert_eq!((&a.data[..], &b.data[..]), (&[4.0, 5.0, 6.0, 7.0][..], &[8.0, 9.0, 10.0, 11.0][..]));
    assert!(Arc::ptr_eq(a.data.buffer().0, &series) && a.data.buffer().1 == 4 && a.bytes() == 16);
    assert!(!a.data.same(&b.data) && a.data.same(&Plane::frame_of(series.clone(), 2, 2, 1).data));
    let (wa, wb) = (a.data.downgrade(), b.data.downgrade());
    assert!(wa.is(&a.data) && !wa.is(&b.data) && wa != wb && wa == a.data.downgrade());
    // Handed on, a frame gets pixels of its own; a whole image is shared as it is.
    let own = a.clone().owned();
    assert!(own.data.is_whole() && own.data[..] == a.data[..] && !own.data.same(&a.data));
    let whole = Plane::new(2, 1, vec![1.0, 2.0]);
    assert!(whole.clone().owned().data.same(&whole.data) && Arc::ptr_eq(&whole.data.to_arc(), whole.data.buffer().0));
}

#[test]
fn a_lattice_is_offered_to_the_layers_that_take_it() {
    let info = ImageInfo { w: 64, h: 64, ..Default::default() };
    let g = [[0.1, 0.0], [0.0, 0.05]];
    let mut st = vec![bragg_with(&[bragg::Object::spot([0.2, 0.2], true), bragg::Object::lattice(LatticeKind::Rectangular, g, 1, true)]), layer("gpa"), layer("patch_pca")];
    // Switched off, a Bragg layer gives Patch-PCA no spacing: its hint is NaN and stays so, a
    // NaN being the same as a NaN. Strain picks its own spots and takes nothing.
    st[0].on = false;
    assert!(st[2].params[pca_layer::LATTICE_HINT].num().is_nan());
    assert!(links_due(&st, &levels_of(&st, &info)).is_empty());
    st[0].on = true;
    let due = links_due(&st, &levels_of(&st, &info));
    assert_eq!(due.len(), 1);
    assert_eq!((due[0].0, due[0].1, due[0].2.clone()), (2, pca_layer::LATTICE_HINT, Value::Num(10.0)));
    assert_eq!(st[1].params[gpa::SPOTS], Value::Weights(vec![]));
    // Only Patch-PCA takes anything.
    assert!(Registry::builtin().filters.iter().filter(|f| !f.links().is_empty()).all(|f| f.id() == "patch_pca"));
}

#[test]
fn a_strain_read_back_without_spots_takes_them_from_the_lattice_it_used_to_take() {
    let info = ImageInfo { w: 64, h: 64, ..Default::default() };
    let g = [[0.1, 0.0], [0.0, 0.05]];
    let lattice = || bragg_with(&[bragg::Object::spot([0.2, 0.2], true), bragg::Object::lattice(LatticeKind::Rectangular, g, 1, true)]);
    // From a Bragg layer switched off as well as on, as Strain took them then.
    let mut st = vec![lattice(), layer("gpa")];
    st[0].on = false;
    gpa::spots_from_old_lattice(&mut st, &info);
    assert_eq!(st[1].params[gpa::SPOTS], Value::Weights(vec![0.1, 0.0, 0.0, 0.05]));
    // Spots of its own are kept.
    let mut st = vec![lattice(), layer("gpa")];
    st[1].params[gpa::SPOTS] = gpa::spots_value([[0.2, 0.0], [0.0, 0.2]]);
    gpa::spots_from_old_lattice(&mut st, &info);
    assert_eq!(gpa::spots(&st[1].params), Some([[0.2, 0.0], [0.0, 0.2]]));
    // No lattice in the list: none to take.
    let mut st = vec![bragg_with(&[bragg::Object::spot([0.2, 0.2], true)]), layer("gpa")];
    gpa::spots_from_old_lattice(&mut st, &info);
    assert_eq!(st[1].params[gpa::SPOTS], Value::Weights(vec![]));
}

#[test]
fn a_lattice_taken_past_a_bin_or_rotate_is_in_the_taker_s_pixels() {
    let info = ImageInfo { w: 64, h: 48, ..Default::default() };
    let g = [[0.1, 0.0], [0.0, 0.05]];
    let bin = Layer::new(Arc::new(geometry::Bin), &info);
    let mut rot = Layer::new(Arc::new(geometry::Rotate), &info);
    rot.params[geometry::ANGLE] = Value::Num(90.0);
    let mut st = vec![bragg_with(&[bragg::Object::lattice(LatticeKind::Rectangular, g, 1, true)]), bin, rot, layer("gpa"), layer("patch_pca")];
    let due = links_due(&st, &levels_of(&st, &info));
    // Strain read back from a list stored when it took its spots from the lattice.
    gpa::spots_from_old_lattice(&mut st, &info);
    let Value::Weights(spots) = st[3].params[gpa::SPOTS].clone() else { panic!("no spots") };
    // Twice the cycles per pixel after the bin; a quarter turn anticlockwise: x along -y
    // turns to x, y to -x... as the image turns.
    let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9);
    assert!(close(&spots, &[0.0, -0.2, 0.1, 0.0]), "{spots:?}");
    // Patch-PCA's spacing: the finest, 1 / 0.2 px.
    let d = due.iter().find(|d| d.0 == 4).unwrap().2.num();
    assert!((d - 5.0).abs() < 1e-9, "{d}");
    // A point features at, in the input and the output, is one lattice step from another in
    // both: the turned basis is the right one.
    let map = levels_of(&st, &info);
    let (p, o) = (map(1, 3, [32.0 + 10.0, 24.0]), map(1, 3, [32.0, 24.0]));
    let step = [p[0] - o[0], p[1] - o[1]];
    assert!((step[0] * spots[0] + step[1] * spots[1] - 1.0).abs() < 1e-9, "{step:?}");
}

#[test]
fn a_bragg_layer_carried_to_another_image_keeps_its_lattices_and_waits() {
    let lattice = bragg::Object { id: 4, ..bragg::Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, true) };
    let b = bragg_with(&[bragg::Object::spot([0.1, 0.0], true), lattice.clone()]);
    let mut to = layer("bragg").params;
    assert!(b.filter.carry(&b.params, &mut to, &info()));
    assert_eq!(bragg::objects(&to[bragg::OBJECTS]), vec![lattice]);
    let spots = bragg_with(&[bragg::Object::spot([0.1, 0.0], true)]);
    let mut to = layer("bragg").params;
    assert!(!spots.filter.carry(&spots.params, &mut to, &info()));
    assert!(bragg::objects(&to[bragg::OBJECTS]).is_empty());
    // A filter with nothing of its own to say leaves what was carried.
    let g = layer("gaussian");
    let mut to = vec![Value::Num(3.0)];
    assert!(!g.filter.carry(&g.params, &mut to, &info()));
    assert_eq!(to, vec![Value::Num(3.0)]);
}

fn calibrated(w: usize, nm: f64) -> ImageInfo {
    ImageInfo { w, h: w, scale: Some(nm), unit: "nm".into(), ..Default::default() }
}

/// A layer carried as the window and the graph carry it.
fn carried_across(l: &Layer, from: &ImageInfo, to: &ImageInfo) -> Params {
    let src = l.filter.recalibrated(&l.params, from, to);
    let mut out = crate::graph::carried_params(&l.filter.params(from), &l.filter.params(to), &src, from, to).unwrap();
    l.filter.carry(&src, &mut out, to);
    out
}

#[test]
fn carried_lattices_apertures_and_spots_keep_their_physical_size() {
    let (a, b) = (calibrated(64, 0.1), calibrated(128, 0.2));
    let mut lattice = bragg::Object { id: 4, radius: 6.0, ..bragg::Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, true) };
    lattice.leave_out(1, 0);
    let mut l = bragg_with(&[lattice.clone()]);
    l.params[bragg::RADIUS] = Value::Num(8.0);
    let to = carried_across(&l, &a, &b);
    let got = bragg::objects(&to[bragg::OBJECTS]);
    assert_eq!(got.len(), 1);
    // Twice the pixel size: twice the cycles per pixel, the same 1/nm.
    assert!((got[0].g[0][0] / 0.2 - 2.0).abs() < 1e-12 && (got[0].g[1][1] / 0.17 - 2.0).abs() < 1e-12);
    assert_eq!((got[0].id, got[0].order, got[0].left_out.clone()), (4, 2, lattice.left_out.clone()));
    // The aperture is the same distance in 1/nm: bins follow the FFT's length and the pixel.
    let nm = |r: f64, w: usize, px: f64| r / (w as f64 * px);
    assert!((nm(got[0].radius, 128, 0.2) - nm(6.0, 64, 0.1)).abs() < 1e-12);
    assert!((nm(to[bragg::RADIUS].num(), 128, 0.2) - nm(8.0, 64, 0.1)).abs() < 1e-12);
    // The shared Aperture left at its default stays at its default.
    let mut d = bragg_with(&[lattice.clone()]);
    d.params[bragg::RADIUS] = layer("bragg").params[bragg::RADIUS].clone();
    assert_eq!(carried_across(&d, &a, &b)[bragg::RADIUS], layer("bragg").params[bragg::RADIUS]);
    // Strain's two spots.
    let mut g = layer("gpa");
    g.params[gpa::SPOTS] = gpa::spots_value([[0.2, 0.0], [0.0, 0.1]]);
    let to = carried_across(&g, &a, &b);
    assert_eq!(gpa::spots(&to), Some([[0.4, 0.0], [0.0, 0.2]]));
    // An image without a calibration carries by pixels, whatever the other's pixel size.
    let plain = ImageInfo { w: 64, h: 64, ..Default::default() };
    assert_eq!(gpa::spots(&carried_across(&g, &plain, &b)), Some([[0.2, 0.0], [0.0, 0.1]]));
    let kept = bragg::objects(&carried_across(&l, &plain, &b)[bragg::OBJECTS]);
    assert_eq!((kept[0].g, kept[0].radius), (lattice.g, 12.0));
    // The same pixel size and size: nothing changes.
    assert_eq!(carried_across(&l, &a, &a)[bragg::RADIUS], Value::Num(8.0));
    assert_eq!(bragg::objects(&carried_across(&l, &a, &a)[bragg::OBJECTS]), vec![lattice]);
}

#[test]
fn only_patch_pca_renumbers_and_only_noise2void_is_added_from_a_view() {
    for f in &Registry::builtin().filters {
        assert_eq!(f.renumbers(), (f.id() == "patch_pca").then_some(pca_layer::LEAVE_OUT_PARAM), "{}", f.id());
        assert_eq!(f.added_from_view(), f.id() == "noise2void", "{}", f.id());
        // Strain's eight maps are always there; Bragg's lattices come as they are drawn.
        assert_eq!(f.outputs(&f.params(&info()).into_iter().map(|d| d.default).collect()).filter(|o| o.save_each).map(|o| o.each.len()), (f.id() == "gpa").then_some(8), "{}: no outputs to save one file each by default", f.id());
    }
    assert_eq!(Value::Weights(vec![2.0, 0.0, 3.6, -1.0]).numbers(), vec![2, 4]);
}
