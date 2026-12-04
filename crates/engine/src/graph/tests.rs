//! Tests of the graph's data: wires, lists, sizes, a filter as a box, and recipes.

use std::path::PathBuf;
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};

use super::*;
use crate::lattice::LatticeKind;
use crate::filters::{Channels, Cx, Filter, FilterError, ImageInfo, Kind, Layer, NoChannels, ParamDef, Params, Plane, Quality, Registry, Stop, Unit, Value, bragg, geometry};

fn info() -> ImageInfo {
    ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() }
}

fn layer(id: &str) -> Layer {
    Layer::new(Registry::builtin().get(id).unwrap(), &info())
}

/// A layer with the setting labelled `label` set.
fn layer_with(id: &str, label: &str, value: Value) -> Layer {
    let mut l = layer(id);
    let at = l.filter.params(&info()).iter().position(|d| d.label == label).unwrap();
    l.params[at] = value;
    l
}

fn bragg_with_a_lattice(output: usize) -> Layer {
    let mut l = layer("bragg");
    l.params[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true)]);
    l.params[bragg::OUTPUT] = Value::Choice(output);
    l
}

/// A new box of a built-in filter, with its settings as they start.
fn boxed(id: &str) -> Node {
    let def = Boxes::builtin().get(id).unwrap();
    let v = def.params(&[]).into_iter().map(|d| d.default).collect();
    Node::new(What::Box(def), v)
}

fn result(node: BoxId) -> OutRef {
    OutRef::new(node, FilterBox::RESULT)
}
fn image_of(node: BoxId) -> InRef {
    InRef { node, input: FilterBox::IMAGE }
}
fn second_of(node: BoxId) -> InRef {
    InRef { node, input: FilterBox::SECOND }
}

/// Every wire, as (from, output, to, input).
fn wires(g: &Graph) -> Vec<(BoxId, String, BoxId, &'static str)> {
    g.wires().iter().map(|w| (w.from.node, w.from.output.clone(), w.to.node, w.to.input)).collect()
}
/// What the one wire into an input comes from.
fn read_by(g: &Graph, to: InRef) -> Option<OutRef> {
    let w = g.wires_into(to);
    assert!(w.len() <= 1);
    w.first().map(|w| w.from.clone())
}
fn rows(g: &Graph, end: &OutRef) -> Vec<BoxId> {
    g.route(end).rows.iter().map(|r| r.node).collect()
}

/// A box that joins any number of images, each with a weight, and may take a spectrum. With
/// `spectrum_through`, it is instead a box that works on a spectrum.
struct Join {
    spectrum_through: bool,
}

impl BoxDef for Join {
    fn id(&self) -> &'static str {
        "join"
    }
    fn name(&self) -> &'static str {
        "Join"
    }
    fn group(&self) -> &'static str {
        "Test"
    }
    fn inputs(&self) -> Vec<InputDef> {
        let weight = ParamDef { label: "Weight", kind: Kind::Num { min: 0.0, max: 100.0, log: false, int: false, unit: Unit::None }, default: Value::Num(1.0), show_if: None };
        vec![
            InputDef { key: "images", name: "Images", kind: DataKind::Image, optional: false, many: true, per_wire: vec![weight] },
            InputDef { key: "spectrum", name: "Spectrum", kind: DataKind::Spectrum, optional: true, many: false, per_wire: Vec::new() },
        ]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        let kind = if self.spectrum_through { DataKind::Spectrum } else { DataKind::Image };
        vec![OutputDef { key: "out".into(), name: "Out".into(), kind }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![inputs[0].first().map_or(Shape::Unknown(DataKind::Image), |f| f.shape.clone())]
    }
    fn run(&self, _: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        Err(FilterError::Msg("a test box".into()))
    }
    fn main_input(&self) -> Option<usize> {
        self.spectrum_through.then_some(1)
    }
}

fn join() -> Node {
    Node::new(What::Box(Arc::new(Join { spectrum_through: false })), Vec::new())
}
fn images_of(node: BoxId) -> InRef {
    InRef { node, input: "images" }
}

/// Files that are only their channel names: file `key` has `.1`, each a 64 x 48 image.
struct Named(Vec<(u64, Vec<&'static str>)>);

impl Files for Named {
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)> {
        let names = self.0.iter().find(|f| f.0 == file.key).map_or(&[][..], |f| &f.1[..]);
        names.iter().map(|n| (OutputDef { key: n.to_string(), name: n.to_string(), kind: DataKind::Image }, Shape::Image { info: info(), frames: 1, values: Values::counts() })).collect()
    }
    fn image(&self, _: &FileId, _: &str, _: usize) -> Result<Plane, String> {
        Err("no pixels".into())
    }
}

fn file(key: u64) -> FileId {
    FileId { key, path: PathBuf::from(format!("{key}.emd")), version: 0 }
}

/// A graph with one file box and a list on its HAADF channel: the graph, the channel, and the
/// list's end.
fn listed(layers: &[Layer]) -> (Graph, OutRef, OutRef) {
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let channel = OutRef::new(f, "HAADF");
    let end = g.add_chain(channel.clone(), layers);
    (g, channel, end)
}

#[test]
fn a_wire_is_refused_for_its_kind_or_for_making_a_loop_and_the_graph_stays_as_it_was() {
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let (a, b) = (boxed("gaussian"), boxed("median"));
    let (a, b) = {
        let ids = (a.id, b.id);
        g.add(a);
        g.add(b);
        ids
    };
    assert_eq!(g.connect(OutRef::new(f, "HAADF"), DataKind::Image, image_of(a)), Ok(()));
    assert_eq!(g.connect(result(a), DataKind::Image, image_of(b)), Ok(()));
    let before = (wires(&g), g.fingerprint_of(&result(b)));
    assert_eq!(g.connect(OutRef::new(f, "Sum"), DataKind::Spectrum, image_of(a)), Err(Refused::Kind { from: DataKind::Spectrum, to: DataKind::Image }));
    assert_eq!(g.connect(result(b), DataKind::Image, image_of(a)), Err(Refused::Loop));
    assert_eq!(g.connect(result(a), DataKind::Image, image_of(a)), Err(Refused::Loop));
    assert_eq!((wires(&g), g.fingerprint_of(&result(b))), before);
    // An input or a box that isn't there.
    assert_eq!(g.connect(result(a), DataKind::Image, second_of(b)), Err(Refused::Missing));
    assert_eq!(g.connect(result(BoxId::fresh()), DataKind::Image, image_of(b)), Err(Refused::Missing));
    assert_eq!(wires(&g), before.0);
}

#[test]
fn an_input_takes_one_wire_unless_it_takes_many_which_stay_in_order() {
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let (a, b, j) = (boxed("gaussian"), boxed("median"), join());
    let (a, b, j) = {
        let ids = (a.id, b.id, j.id);
        g.add(a);
        g.add(b);
        g.add(j);
        ids
    };
    let (haadf, bf) = (OutRef::new(f, "HAADF"), OutRef::new(f, "BF"));
    g.connect(haadf.clone(), DataKind::Image, image_of(a)).unwrap();
    g.connect(haadf.clone(), DataKind::Image, image_of(b)).unwrap();
    // A second wire into an input that takes one replaces the first.
    g.connect(bf.clone(), DataKind::Image, image_of(a)).unwrap();
    assert_eq!(read_by(&g, image_of(a)), Some(bf.clone()));
    assert_eq!(g.wires().len(), 2);
    // Into one that takes many they stay in the order made, each with its own settings.
    for from in [result(a), result(b), haadf.clone()] {
        g.connect(from, DataKind::Image, images_of(j)).unwrap();
    }
    let into = |g: &Graph| g.wires_into(images_of(j)).iter().map(|w| (w.from.clone(), w.v.clone())).collect::<Vec<_>>();
    let one = vec![Value::Num(1.0)];
    assert_eq!(into(&g), vec![(result(a), one.clone()), (result(b), one.clone()), (haadf.clone(), one.clone())]);
    g.set_wire(images_of(j), 1, vec![Value::Num(3.0)]);
    g.reorder(images_of(j), 2, 0);
    assert_eq!(into(&g), vec![(haadf.clone(), one.clone()), (result(a), one.clone()), (result(b), vec![Value::Num(3.0)])]);
    g.reorder(images_of(j), 0, 9);
    assert_eq!(into(&g).iter().map(|w| w.0.clone()).collect::<Vec<_>>(), vec![result(a), result(b), haadf.clone()]);
    g.disconnect(images_of(j), 1);
    assert_eq!(into(&g), vec![(result(a), one.clone()), (haadf, one)]);
    // The other wires are as they were; a place past the last does nothing.
    g.disconnect(images_of(j), 5);
    g.disconnect(image_of(b), 0);
    assert_eq!((g.wires().len(), read_by(&g, image_of(a)), read_by(&g, image_of(b))), (3, Some(bf), None));
    // A box's settings are changed whole.
    g.set(a, vec![Value::Num(7.0)]);
    assert_eq!(g.node(a).unwrap().v, vec![Value::Num(7.0)]);
}

#[test]
fn a_list_of_layers_becomes_a_line_of_boxes_and_the_list_comes_back() {
    let gaussian = layer("gaussian");
    let mut off = layer("median");
    off.on = false;
    // Levels count the rows switched on: 1 is Gaussian, 2 Bragg, which leaves by its lattice.
    let lattice = bragg_with_a_lattice(bragg::lattice_output(1));
    let blend = layer_with("blend", "With", Value::Choice(1));
    let mask = layer_with("mask", "Apply to", Value::Choice(0));
    let pca = layer_with("patch_pca", "Patches from", Value::Choice(2));
    // A level at or above the row itself is its own input.
    let own = layer_with("blend", "With", Value::Choice(9));
    let layers = [gaussian, off, lattice, blend, mask, pca, own];
    let id = |i: usize| BoxId(layers[i].id);
    let (g, channel, end) = listed(&layers);

    assert_eq!(end, result(id(6)));
    assert_eq!(g.nodes().len(), 8);
    let by_lattice = OutRef::new(id(2), "lattice1");
    let leaves = [result(id(0)), result(id(1)), by_lattice.clone(), result(id(3)), result(id(4)), result(id(5)), result(id(6))];
    for i in 0..layers.len() {
        let n = g.node(id(i)).unwrap();
        // Compared as text: a setting on Auto is NaN, which is never equal to itself.
        assert!(n.on == layers[i].on && format!("{:?}", n.v) == format!("{:?}", layers[i].params));
        let What::Box(def) = &n.what else { panic!("a file") };
        assert!(Arc::ptr_eq(def.as_filter().unwrap(), &layers[i].filter));
        assert_eq!(read_by(&g, image_of(id(i))), Some(if i == 0 { channel.clone() } else { leaves[i - 1].clone() }));
    }
    assert_eq!(read_by(&g, second_of(id(3))), Some(result(id(0))));
    assert_eq!(read_by(&g, second_of(id(4))), Some(channel.clone()));
    assert_eq!(read_by(&g, second_of(id(5))), Some(by_lattice));
    assert_eq!(read_by(&g, second_of(id(6))), None);
    assert_eq!(g.wires().len(), 7 + 3);

    let route = g.route(&end);
    assert_eq!(route.start, Some(channel.clone()));
    assert_eq!(route.rows, (0..layers.len()).map(|i| Row { node: id(i), leaves_by: leaves[i].output.clone() }).collect::<Vec<_>>());
    // A list shown by another output of its last row, a file's own channel, and a box with
    // nothing wired in.
    let rest = g.route(&OutRef::new(id(2), "rest"));
    assert_eq!((rest.rows.len(), rest.rows[2].leaves_by.as_str()), (3, "rest"));
    assert_eq!(g.route(&channel), Route { start: Some(channel), rows: Vec::new() });
    let mut g = g;
    let alone = boxed("sobel");
    let alone_id = alone.id;
    g.add(alone);
    assert_eq!(g.route(&result(alone_id)), Route { start: None, rows: vec![Row { node: alone_id, leaves_by: "result".into() }] });
}

#[test]
fn removing_a_box_joins_its_neighbours() {
    let layers = [layer("gaussian"), bragg_with_a_lattice(bragg::lattice_output(1)), layer("median")];
    let id = |i: usize| BoxId(layers[i].id);
    let (mut g, channel, end) = listed(&layers);
    // Something else reads the Bragg box: its rest, and what it removed.
    let j = join();
    let j = {
        let id = j.id;
        g.add(j);
        id
    };
    g.connect(OutRef::new(id(1), "rest"), DataKind::Image, images_of(j)).unwrap();
    g.connect(OutRef::new(id(1), REMOVED), DataKind::Image, images_of(j)).unwrap();
    let mut r = Recipe::new(g);
    r.set_end(channel.clone(), end.clone());
    r.show(Some(OutRef::new(id(1), "lattice1")));

    // The row leaves by an output that isn't its first: what read it reads what it read.
    r.remove(id(1));
    let g = r.graph();
    assert!(g.node(id(1)).is_none());
    assert_eq!(read_by(g, image_of(id(2))), Some(result(id(0))));
    assert_eq!(g.wires_into(images_of(j)).iter().map(|w| w.from.clone()).collect::<Vec<_>>(), vec![result(id(0))]);
    assert_eq!(rows(g, &end), vec![id(0), id(2)]);
    assert_eq!((r.end_of(&channel), r.shown()), (Some(&end), Some(&result(id(0)))));

    // A box an end is on: the end moves to what the box read, down to the channel itself.
    r.remove(id(2));
    assert_eq!(r.end_of(&channel), Some(&result(id(0))));
    r.remove(id(0));
    assert_eq!((r.end_of(&channel), r.shown()), (Some(&channel), Some(&channel)));
    assert_eq!(read_by(r.graph(), images_of(j)), Some(channel.clone()));
    // A joining box has nothing to hand on; nor has a file.
    r.show(Some(OutRef::new(j, "out")));
    r.remove(j);
    assert!(r.shown().is_none() && r.graph().wires().is_empty());
    r.remove(channel.node);
    assert!(r.ends().is_empty() && r.graph().nodes().is_empty());
}

#[test]
fn a_box_is_put_on_a_wire() {
    let layers = [layer("gaussian"), layer("median")];
    let id = |i: usize| BoxId(layers[i].id);
    let (mut g, _, end) = listed(&layers);
    let new = boxed("despike");
    let new_id = new.id;
    assert_eq!(g.insert_on(image_of(id(1)), 0, new), Ok(()));
    assert_eq!(rows(&g, &end), vec![id(0), new_id, id(1)]);
    assert_eq!((read_by(&g, image_of(new_id)), read_by(&g, image_of(id(1)))), (Some(result(id(0))), Some(result(new_id))));
    // A box that works on another kind of thing is refused, and nothing changes.
    let before = wires(&g);
    let odd = Node::new(What::Box(Arc::new(Join { spectrum_through: true })), Vec::new());
    assert_eq!(g.insert_on(image_of(id(1)), 0, odd), Err(Refused::Kind { from: DataKind::Image, to: DataKind::Spectrum }));
    // Where there is no wire, it is refused; nothing is done for a box that has no main input.
    assert_eq!(g.insert_on(image_of(id(1)), 3, boxed("sobel")), Err(Refused::Missing));
    assert_eq!(g.insert_on(image_of(id(1)), 0, join()), Ok(()));
    assert_eq!((wires(&g), g.nodes().len()), (before, 4));
    // On a wire into an input that takes many, the wire keeps its place and settings.
    let (j, new) = (join(), boxed("sobel"));
    let (j_id, new_id) = (j.id, new.id);
    g.add(j);
    g.connect(result(id(0)), DataKind::Image, images_of(j_id)).unwrap();
    g.connect(end.clone(), DataKind::Image, images_of(j_id)).unwrap();
    g.set_wire(images_of(j_id), 0, vec![Value::Num(4.0)]);
    g.insert_on(images_of(j_id), 0, new).unwrap();
    assert_eq!(g.wires_into(images_of(j_id)).iter().map(|w| (w.from.clone(), w.v[0].num())).collect::<Vec<_>>(), vec![(result(new_id), 4.0), (end, 1.0)]);
    assert_eq!(read_by(&g, image_of(new_id)), Some(result(id(0))));
}

#[test]
fn a_row_moves_and_a_side_wire_that_would_make_a_loop_is_dropped() {
    // Blend's With reads Gaussian; Mask's Apply to reads the image itself.
    let layers = [layer("gaussian"), layer("median"), layer_with("blend", "With", Value::Choice(1)), layer_with("mask", "Apply to", Value::Choice(0))];
    let id = |i: usize| BoxId(layers[i].id);
    let (mut g, channel, end) = listed(&layers);
    // Something else reads the Blend box.
    let j = join();
    let j_id = j.id;
    g.add(j);
    g.connect(result(id(2)), DataKind::Image, images_of(j_id)).unwrap();

    // Up or down among rows that don't read each other: nothing is lost.
    assert!(g.move_row(&end, 0, 1).is_empty());
    assert_eq!(rows(&g, &end), vec![id(1), id(0), id(2), id(3)]);
    assert_eq!((read_by(&g, image_of(id(1))), read_by(&g, image_of(id(0))), read_by(&g, image_of(id(2)))), (Some(channel.clone()), Some(result(id(1))), Some(result(id(0)))));
    assert!(g.move_row(&end, 1, 0).is_empty());
    assert_eq!(rows(&g, &end), vec![id(0), id(1), id(2), id(3)]);
    assert!(g.move_row(&end, 1, 1).is_empty() && g.move_row(&end, 7, 0).is_empty());
    assert_eq!(g.wires().len(), 4 + 2 + 1);

    // Blend below the row its With reads: that wire goes, and is given back.
    let removed = g.move_row(&end, 2, 0);
    assert_eq!(removed.iter().map(|w| (w.from.clone(), w.to)).collect::<Vec<_>>(), vec![(result(id(0)), second_of(id(2)))]);
    assert_eq!(rows(&g, &end), vec![id(2), id(0), id(1), id(3)]);
    assert_eq!((read_by(&g, image_of(id(2))), read_by(&g, second_of(id(2)))), (Some(channel.clone()), None));
    // Mask still reads the image, and the other box still reads Blend.
    assert_eq!((read_by(&g, second_of(id(3))), read_by(&g, images_of(j_id))), (Some(channel.clone()), Some(result(id(2)))));

    // The last row moved down: the list now ends at the row that was before it.
    assert!(g.move_row(&end, 3, 1).is_empty());
    let new_end = result(id(1));
    assert_eq!(rows(&g, &new_end), vec![id(2), id(3), id(0), id(1)]);
    assert_eq!(rows(&g, &end), vec![id(2), id(3)]);

    // A row moved above one that reads it by a side wire.
    let layers = [layer("gaussian"), layer("median"), layer_with("blend", "With", Value::Choice(1))];
    let id = |i: usize| BoxId(layers[i].id);
    let (mut g, _, end) = listed(&layers);
    let removed = g.move_row(&end, 0, 2);
    assert_eq!(removed.iter().map(|w| (w.from.clone(), w.to)).collect::<Vec<_>>(), vec![(result(id(0)), second_of(id(2)))]);
    assert_eq!(rows(&g, &result(id(0))), vec![id(1), id(2), id(0)]);
}

/// The image each switched-on layer works on, then the image after the last, as each filter says
/// it changes the size: what the graph's sizes are checked against.
fn by_filters(layers: &[Layer], src: &ImageInfo) -> Vec<ImageInfo> {
    let mut out = vec![src.clone()];
    for l in layers.iter().filter(|l| l.on) {
        let cur = out.last().unwrap();
        out.push(l.filter.output_info(&l.params, cur).unwrap_or_else(|| cur.clone()));
    }
    out
}

/// A point at one of those levels at another, through each filter's own map.
fn between(layers: &[Layer], src: &ImageInfo, from: usize, to: usize, p: [f64; 2]) -> [f64; 2] {
    let on: Vec<&Layer> = layers.iter().filter(|l| l.on).collect();
    let all = by_filters(layers, src);
    let mut q = p;
    if from <= to {
        for j in from..to {
            q = on[j].filter.map_point(&on[j].params, &all[j], q, false);
        }
    } else {
        for j in (to..from).rev() {
            q = on[j].filter.map_point(&on[j].params, &all[j], q, true);
        }
    }
    q
}

fn same_size(shape: &Shape, want: &ImageInfo) -> bool {
    matches!(shape, Shape::Image { info, frames: 1, .. } if (info.w, info.h, info.scale, &info.unit) == (want.w, want.h, want.scale, &want.unit))
}

/// A list through a crop, a filter switched off, a bin and a rotation.
fn resized() -> Vec<Layer> {
    let mut crop = layer("crop");
    for (at, v) in [(geometry::LEFT, 4.0), (geometry::TOP, 6.0), (geometry::WIDTH, 40.0), (geometry::HEIGHT, 30.0)] {
        crop.params[at] = Value::Num(v);
    }
    let mut off = layer("bin");
    off.on = false;
    let mut rotate = layer("rotate");
    rotate.params[geometry::ANGLE] = Value::Num(30.0);
    vec![layer("gaussian"), crop, off, layer("bin"), rotate, layer("median")]
}

#[test]
fn sizes_through_a_crop_a_bin_and_a_rotation_are_those_of_the_list() {
    let layers = resized();
    let (g, channel, _) = listed(&layers);
    let files = Named(vec![(1, vec!["HAADF", "BF"])]);
    let shapes = g.shapes(&files, Some(&file(1)));
    let shape = |o: &OutRef| &shapes.iter().find(|s| s.0 == *o).unwrap().2;
    let want = by_filters(&layers, &info());
    assert_eq!(want.len(), 6);
    assert!((want[5].w, want[5].h) != (64, 48) && want[5].scale == Some(1.0));
    assert!(same_size(shape(&channel), &want[0]));
    let mut level = 0;
    for l in &layers {
        // A box switched off gives what it is given.
        level += l.on as usize;
        assert!(same_size(shape(&result(BoxId(l.id))), &want[level]), "{}", l.filter.id());
    }
    // What a filter removed is the size of its input; a filter that changes the size has none.
    assert!(same_size(shape(&OutRef::new(BoxId(layers[5].id), REMOVED)), &want[4]));
    assert!(!shapes.iter().any(|s| s.0 == OutRef::new(BoxId(layers[1].id), REMOVED)));
    // The file's outputs come first, in its order.
    assert_eq!(shapes.iter().take(2).map(|s| s.1.key.as_str()).collect::<Vec<_>>(), ["HAADF", "BF"]);
    // With no file known, nothing is known of the sizes.
    let unknown = g.shapes(&files, None);
    assert!(unknown.iter().all(|s| matches!(s.2, Shape::Unknown(DataKind::Image))) && unknown.len() == shapes.len() - 2);
}

#[test]
fn a_point_is_carried_between_two_outputs_as_between_two_levels_of_the_list() {
    let layers = resized();
    let (mut g, channel, _) = listed(&layers);
    let files = Named(vec![(1, vec!["HAADF"])]);
    let on: Vec<&Layer> = layers.iter().filter(|l| l.on).collect();
    let level = |k: usize| if k == 0 { channel.clone() } else { result(BoxId(on[k - 1].id)) };
    let close = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9;
    let shapes = g.shapes(&files, Some(&file(1)));
    let p = [21.25, 13.5];
    for from in 0..=on.len() {
        for to in 0..=on.len() {
            let got = g.map_point(&shapes, &level(from), &level(to), p).unwrap();
            let want = between(&layers, &info(), from, to, p);
            assert!(close(got, want), "{from} to {to}: {got:?}, not {want:?}");
        }
    }
    assert!(!close(g.map_point(&shapes, &level(0), &level(5), p).unwrap(), p));

    // Two branches off one channel: back down one to the channel, and up the other.
    let mut bin = layer("bin");
    bin.params[geometry::FACTOR] = Value::Num(4.0);
    let other = [bin, layer("gaussian")];
    let other_end = g.add_chain(channel.clone(), &other);
    let shapes = g.shapes(&files, Some(&file(1)));
    let got = g.map_point(&shapes, &level(5), &other_end, p).unwrap();
    let want = between(&other, &info(), 0, 2, between(&layers, &info(), 5, 0, p));
    assert!(close(got, want), "{got:?}, not {want:?}");
    let back = g.map_point(&shapes, &other_end, &level(5), got).unwrap();
    assert!(close(back, p), "{back:?}");

    // Two files share nothing.
    let alone = Node::new(What::File(FileSpec::Fixed(file(2))), Vec::new());
    let alone_id = alone.id;
    g.add(alone);
    assert_eq!(g.map_point(&shapes, &OutRef::new(alone_id, "HAADF"), &other_end, p), None);
}

/// A small image with something in it for every filter: a lattice, a slope, a spike and noise.
fn made_up(w: usize, h: usize) -> Plane {
    let mut seed = 12345u32;
    let mut data = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (seed >> 8) as f32 / (1u32 << 24) as f32;
            data.push(100.0 + 40.0 * ((x as f32 * 0.8).sin() * (y as f32 * 0.6).cos()) + 0.5 * x as f32 + 10.0 * noise);
        }
    }
    data[w * 5 + 7] = 900.0;
    Plane::new(w, h, data)
}

/// The same image for every channel asked for.
struct Same(Plane);
impl Channels for Same {
    fn get(&self, _: usize) -> Result<Plane, String> {
        Ok(self.0.clone())
    }
}

/// An image on a wire: the whole of it at full size.
fn on_wire(p: &Plane, info: &ImageInfo) -> Image {
    Image { data: p.data.clone(), w: p.w, h: p.h, frames: 1, part: Part::whole(info.w, info.h, 1), info: Arc::new(info.clone()), values: Values::counts() }
}

/// What a filter's box makes of `image` (and `second`, if given), for the outputs wanted.
fn run_box(b: &FilterBox, v: &Params, image: &Image, second: Option<&Image>, wanted: &[bool], channels: &dyn Channels, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
    let none = Vec::new();
    let wire = |i: &Image| vec![Wired { data: In::One(Data::Image(i.clone())), v: &none }];
    let inputs = [wire(image), second.map_or_else(Vec::new, wire)];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    b.run(&Job { inputs: &inputs, v, wanted, pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels, kept: &Slot::default(), room: &|_| true }, emit)
}

fn bits(d: &[f32]) -> Vec<u32> {
    d.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn every_filter_s_box_gives_exactly_what_the_filter_gives() {
    let info = ImageInfo { w: 32, h: 24, scale: Some(0.1), unit: "nm".into(), channels: vec!["A".into(), "B".into()], ..Default::default() };
    let plane = made_up(32, 24);
    let image = on_wire(&plane, &info);
    let channels = Same(plane.clone());
    let mut ran = 0;
    for f in Registry::builtin().filters.into_iter().filter(|f| !f.slow()) {
        let v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &channels, progress: &progress, note: &note, slow: None, second: None };
        let want = f.apply_plane(&plane, &v, &cx);
        let b = FilterBox(f.clone());
        let got = run_box(&b, &v, &image, None, &[true], &channels, &mut |_, _| panic!("{}: nothing is shown early", f.id()));
        match (want, got) {
            (Ok(want), Ok(got)) => {
                let Some(Data::Image(got)) = got.into_iter().next().flatten() else { panic!("{}: no image", f.id()) };
                assert_eq!((got.w, got.h, got.frames), (want.w, want.h, 1), "{}", f.id());
                assert_eq!(bits(&got.frame(0).data), bits(&want.data), "{}", f.id());
                // The whole image it is part of: the filter's own size after it.
                let after = f.output_info(&v, &info).unwrap_or_else(|| info.clone());
                assert_eq!((got.info.w, got.info.h, got.info.scale, got.part), (after.w, after.h, after.scale, Part::whole(after.w, after.h, 1)), "{}", f.id());
                ran += 1;
            }
            (Err(want), Err(got)) => assert_eq!(got, want, "{}", f.id()),
            (want, got) => panic!("{}: the filter {:?}, its box {:?}", f.id(), want.map(|_| ()), got.map(|_| ())),
        }
    }
    assert!(ran >= 18, "only {ran} filters gave an image");

    // A wire into the second input is the filter's other level.
    let other = Plane::new(32, 24, plane.data.iter().map(|x| 200.0 - x).collect());
    for id in ["blend", "mask"] {
        let f = Registry::builtin().get(id).unwrap();
        let v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: Some(&other) };
        let want = f.apply_plane(&plane, &v, &cx).unwrap();
        let got = run_box(&FilterBox(f.clone()), &v, &image, Some(&on_wire(&other, &info)), &[true], &NoChannels, &mut |_, _| {}).unwrap();
        let Some(Data::Image(got)) = &got[0] else { panic!("no image") };
        assert_eq!(bits(&got.frame(0).data), bits(&want.data), "{id}");
        let alone = run_box(&FilterBox(f), &v, &image, None, &[true], &NoChannels, &mut |_, _| {}).unwrap();
        let Some(Data::Image(alone)) = &alone[0] else { panic!("no image") };
        assert_ne!(bits(&alone.frame(0).data), bits(&want.data), "{id}");
    }

    // Each output of a choice is the filter run with that choice; one not wanted isn't made.
    let l = bragg_with_a_lattice(0);
    let got = run_box(&FilterBox(l.filter.clone()), &l.params, &image, None, &[false, true, true], &NoChannels, &mut |_, _| {}).unwrap();
    assert!(got.len() == 3 && got[0].is_none());
    for (place, choice) in [(1, bragg::lattice_output(1)), (2, bragg::OUTPUT_REST)] {
        let mut v = l.params.clone();
        v[bragg::OUTPUT] = Value::Choice(choice);
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let want = l.filter.apply_plane(&plane, &v, &cx).unwrap();
        let Some(Data::Image(got)) = &got[place] else { panic!("no image") };
        assert_eq!(bits(&got.frame(0).data), bits(&want.data));
    }
    let Some(Data::Image(a)) = &got[1] else { panic!() };
    let Some(Data::Image(b)) = &got[2] else { panic!() };
    assert_ne!(bits(&a.frame(0).data), bits(&b.frame(0).data));

    // A reduced copy: the filter is told the step, and the result is the same part.
    let half = Image { part: Part::whole(64, 48, 2), info: Arc::new(ImageInfo { w: 64, h: 48, ..info.clone() }), ..image.clone() };
    let f = Registry::builtin().get("gaussian").unwrap();
    let v: Params = f.params(&half.info).into_iter().map(|d| d.default).collect();
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let cx = Cx { info: &half.info, step: 2.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    let want = f.apply_plane(&plane, &v, &cx).unwrap();
    let got = run_box(&FilterBox(f), &v, &half, None, &[true], &NoChannels, &mut |_, _| {}).unwrap();
    let Some(Data::Image(got)) = &got[0] else { panic!("no image") };
    assert_eq!((bits(&got.frame(0).data), got.part), (bits(&want.data), half.part));
}

/// The outputs of every filter's box, by key and name, and what they are.
#[test]
fn every_filter_s_box_names_its_outputs_as_the_boxes_document_does() {
    let boxes = Boxes::builtin();
    let fed = |n: usize| -> Vec<Vec<Feed>> { (0..n).map(|_| vec![Feed { shape: Shape::Image { info: info(), frames: 1, values: Values::counts() }, v: Vec::new() }]).collect() };
    let names = |id: &str| -> Vec<(String, String)> {
        let l = layer(id);
        let b = FilterBox(l.filter.clone());
        let mut out: Vec<_> = b.outputs(&l.params, &[]).into_iter().map(|o| (o.key, o.name)).collect();
        if b.removed_from(&l.params, &fed(1)).is_some() {
            out.push((REMOVED.to_string(), b.removed_name().to_string()));
        }
        out
    };
    let pair = |k: &str, n: &str| (k.to_string(), n.to_string());
    // Every filter has a Removed, but those that make another quantity or size, and the three that join.
    for d in boxes.defs.iter().filter(|d| d.as_filter().is_some()) {
        let id = d.id();
        let got = names(id);
        let removed = match id {
            "sobel" | "entropy" | "gpa" | "crop" | "bin" | "rotate" | "channel_mix" | "blend" | "mask" | "clahe" => None,
            "flatten" => Some("Background"),
            "bragg" => continue,
            _ => Some("Removed"),
        };
        assert_eq!(got.iter().find(|o| o.0 == REMOVED).map(|o| o.1.as_str()), removed, "{id}: {got:?}");
    }
    assert_eq!(names("flatten"), vec![pair("result", "Result"), pair("removed", "Background")]);
    // Scan lines and mains have Corrected and Removed: the engine's.
    for id in ["scanlines", "mains"] {
        assert_eq!(names(id), vec![pair("result", "Result"), pair("removed", "Removed")], "{id}");
    }
    assert_eq!(names("blend"), vec![pair("result", "Result")]);
    assert_eq!(names("clahe"), vec![pair("result", "Result")]);
    assert_eq!(names("mask"), vec![pair("result", "Masked"), pair("mask", "Mask")]);
    // Mask's first input is what the mask is made from, its second the level it is applied to.
    let ins = |id: &str| boxes.get(id).unwrap().inputs().iter().map(|i| i.name).collect::<Vec<_>>();
    assert_eq!(ins("mask"), ["Mask from", "Apply to"]);
    assert_eq!(ins("blend"), ["Image", "With"]);
    assert_eq!(ins("gaussian"), ["Image"]);
}

#[test]
fn noise2void_with_a_deconvolving_model_has_denoised_and_deconvolved() {
    use crate::n2v::filter::{Model, Noise2Void};
    let plain = Noise2Void::default();
    let v: Params = plain.params(&info()).into_iter().map(|d| d.default).collect();
    assert_eq!(FilterBox(Arc::new(plain)).outputs(&v, &[]).len(), 1);
    let meta = serde_json::json!({ "settings": { "deco": true } });
    let deco = Noise2Void::with(Model::new("m".into(), Vec::new(), meta));
    let v: Params = deco.params(&info()).into_iter().map(|d| d.default).collect();
    let b = FilterBox(Arc::new(deco));
    assert_eq!(b.outputs(&v, &[]).iter().map(|o| (o.key.as_str(), o.name.as_str())).collect::<Vec<_>>(), [("result", "Denoised"), ("deconvolved", "Deconvolved")]);
    assert!(!b.0.outputs(&v).unwrap().save_each);
}

#[test]
fn mask_gives_the_mask_as_0_to_1_and_the_image_masked_by_it() {
    let info = ImageInfo { w: 32, h: 24, scale: Some(0.1), unit: "nm".into(), ..Default::default() };
    let plane = made_up(32, 24);
    let image = on_wire(&plane, &info);
    let other = Plane::new(32, 24, plane.data.iter().map(|x| 200.0 - x).collect());
    let second = on_wire(&other, &info);
    let mut l = Layer::new(Registry::builtin().get("mask").unwrap(), &info);
    l.params[4] = Value::Num(0.6);
    let got = run_box(&FilterBox(l.filter.clone()), &l.params, &image, Some(&second), &[true, true], &NoChannels, &mut |_, _| {}).unwrap();
    let (Some(Data::Image(masked)), Some(Data::Image(mask))) = (&got[0], &got[1]) else { panic!("no images") };
    let mask = mask.frame(0).data.to_vec();
    assert!(mask.iter().all(|k| (0.0..=1.0).contains(k)));
    assert!(mask.iter().any(|k| *k > 0.0 && *k < 1.0) && mask.iter().any(|k| *k == 1.0) && mask.iter().any(|k| *k == 0.0));
    let s = 0.6f32;
    let want: Vec<f32> = other.data.iter().zip(&mask).map(|(a, k)| a * (1.0 - s * (1.0 - k))).collect();
    assert_eq!(bits(&masked.frame(0).data), bits(&want));
}

#[test]
fn a_row_showing_what_was_removed_leaves_by_the_engine_s_removed_and_its_pixels_are_unchanged() {
    let info = ImageInfo { w: 32, h: 24, scale: Some(0.1), unit: "nm".into(), ..Default::default() };
    let plane = made_up(32, 24);
    let image = on_wire(&plane, &info);
    let mut l = Layer::new(Registry::builtin().get("scanlines").unwrap(), &info);
    l.params[2] = Value::Choice(1);
    let corrected = l.params.clone();
    l.params[4] = Value::Choice(1);
    let b = FilterBox(l.filter.clone());
    assert_eq!(b.leaves_by(&corrected), "result");
    assert_eq!(b.leaves_by(&l.params), REMOVED);
    // The box works out the corrected image whatever Show says, and its Removed is against its input.
    let feed = vec![vec![Feed { shape: Shape::Image { info: info.clone(), frames: 1, values: Values::counts() }, v: Vec::new() }]];
    assert_eq!(b.removed_from(&l.params, &feed), Some(0));
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
    let before = l.filter.apply(&plane, &l.params, &cx).unwrap();
    let made = run_box(&b, &l.params, &image, None, &[true], &NoChannels, &mut |_, _| {}).unwrap();
    let Some(Data::Image(result)) = &made[0] else { panic!("no image") };
    let want = l.filter.apply(&plane, &corrected, &cx).unwrap();
    assert_eq!(bits(&result.frame(0).data), bits(&want));
    let removed: Vec<f32> = plane.data.iter().zip(result.frame(0).data.iter()).map(|(a, b)| a - b).collect();
    assert_eq!(bits(&removed), bits(&before));

    // In a list: the row leaves by `removed`, and moves back when Show does.
    let (mut g, end) = Graph::of_list(FileSpec::Fixed(file(1)), "image", &[l.clone()]);
    assert_eq!(end.output, REMOVED);
    let id = BoxId(l.id);
    let end = g.set_row(&end, id, corrected.clone());
    assert_eq!(end.output, "result");
    assert_eq!(g.set_row(&end, id, l.params.clone()).output, REMOVED);
}

/// A slow filter that hands over a quick result and then its finished one.
struct TwoSteps;
impl Filter for TwoSteps {
    fn id(&self) -> &'static str {
        "two_steps"
    }
    fn name(&self) -> &'static str {
        "Two steps"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, _: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Err(FilterError::Msg("slow".into()))
    }
    fn slow(&self) -> bool {
        true
    }
    fn iterate_marked(&self, input: &Plane, _: &Params, cx: &Cx, emit: &mut dyn FnMut(Vec<f32>, Quality)) -> Result<(), FilterError> {
        emit(input.data.iter().map(|x| x + 1.0).collect(), Quality::Interim);
        cx.report(0.5);
        emit(input.data.iter().map(|x| x + 2.0).collect(), Quality::Complete);
        Ok(())
    }
}

#[test]
fn a_slow_filter_s_box_runs_on_run_and_shows_each_result_it_is_handed() {
    let b = FilterBox(Arc::new(TwoSteps));
    assert_eq!(b.runs(&Vec::new()), Runs::OnRun);
    let plane = made_up(8, 6);
    let image = on_wire(&plane, &ImageInfo { w: 8, h: 6, ..Default::default() });
    let mut shown = Vec::new();
    let made = run_box(&b, &Vec::new(), &image, None, &[true], &NoChannels, &mut |made, quality| {
        let Some(Data::Image(i)) = &made[0] else { panic!("no image") };
        shown.push((i.frame(0).data[0], quality));
    })
    .unwrap();
    assert_eq!(shown, vec![(plane.data[0] + 1.0, Quality::Interim), (plane.data[0] + 2.0, Quality::Complete)]);
    let Some(Data::Image(made)) = &made[0] else { panic!("no image") };
    assert_eq!(made.frame(0).data[0], plane.data[0] + 2.0);
    for d in &Boxes::builtin().defs {
        // Noise2Void applies a trained model: quick, so it runs with the request. PCA and NMF of a
        // scan or spectrum image run on Run, SSB, the zero-loss peak and the background by themselves in the background.
        let way = match d.id() {
            "patch_pca" | "fourd_pca" | "fourd_nmf" | "spectrum_pca" | "spectrum_nmf" => Runs::OnRun,
            "ssb" | "zero_loss_peak" | "background" => Runs::Background,
            _ => Runs::WithRequest,
        };
        assert_eq!(d.runs(&Vec::new()), way, "{}", d.id());
    }
}

#[test]
fn a_filter_s_box_has_the_filter_s_inputs_and_outputs() {
    let boxes = Boxes::builtin();
    // The filters come first and in the filters' order; what follows them is not a filter.
    let filters: Vec<_> = boxes.defs.iter().filter(|d| d.as_filter().is_some()).cloned().collect();
    assert_eq!(filters.iter().map(|d| d.id()).collect::<Vec<_>>(), Registry::builtin().filters.iter().map(|f| f.id()).collect::<Vec<_>>());
    assert!(boxes.defs[..filters.len()].iter().all(|d| d.as_filter().is_some()));
    let fed = |n: usize| -> Vec<Vec<Feed>> { (0..n).map(|_| vec![Feed { shape: Shape::Image { info: info(), frames: 1, values: Values::counts() }, v: Vec::new() }]).collect() };
    let inputs = |id: &str| boxes.get(id).unwrap().inputs().iter().map(|i| (i.key, i.name, i.kind, i.optional, i.many)).collect::<Vec<_>>();
    let outputs = |l: &Layer| FilterBox(l.filter.clone()).outputs(&l.params, &[]).iter().map(|o| (o.key.clone(), o.name.clone(), o.kind)).collect::<Vec<_>>();
    let image = ("image", "Image", DataKind::Image, false, false);
    let one = vec![("result".to_string(), "Result".to_string(), DataKind::Image)];

    // Every filter: its image, which is its main input; and one more only for the three that
    // read another level of their list.
    for d in &filters {
        let second = match d.id() {
            "blend" => Some("With"),
            "mask" => Some("Apply to"),
            "patch_pca" => Some("Patches from"),
            _ => None,
        };
        let image = if d.id() == "mask" { ("image", "Mask from", DataKind::Image, false, false) } else { image };
        let want: Vec<_> = std::iter::once(image).chain(second.map(|name| ("second", name, DataKind::Image, true, false))).collect();
        assert_eq!(inputs(d.id()), want, "{}", d.id());
        assert_eq!(d.main_input(), Some(0));
        assert!(d.inputs().iter().all(|i| i.per_wire.is_empty()));
        // The setting keeps its place among the others.
        assert_eq!(d.params(&fed(1)).len(), d.as_filter().unwrap().params(&info()).len());
    }
    let gaussian = boxes.get("gaussian").unwrap();
    let v: Params = gaussian.params(&fed(1)).into_iter().map(|d| d.default).collect();
    assert_eq!(outputs(&layer("gaussian")), one);
    assert_eq!((gaussian.removed_from(&v, &fed(1)), gaussian.default_output(&v), gaussian.frames(&v, &fed(1))), (Some(0), 0, Frames::Each));
    assert!(gaussian.reach(&v, &fed(1)).is_some() && !gaussian.summary(&v, &fed(1)).is_empty());
    assert_eq!(outputs(&layer("blend")), one);
    assert_eq!(outputs(&layer("mask")), vec![("result".to_string(), "Masked".to_string(), DataKind::Image), ("mask".to_string(), "Mask".to_string(), DataKind::Image)]);

    // Patch-PCA: what it removed is taken against the image its patches are cut from.
    let pca = layer("patch_pca");
    let b = FilterBox(pca.filter.clone());
    assert_eq!(outputs(&pca), one);
    assert_eq!((b.removed_from(&pca.params, &fed(1)), b.removed_from(&pca.params, &fed(2))), (Some(0), Some(1)));
    let blend = layer("blend");
    assert_eq!(FilterBox(blend.filter.clone()).removed_from(&blend.params, &fed(2)), None);
    // Edges are another quantity and a crop another size: nothing was removed.
    for id in ["sobel", "crop", "bin", "gpa"] {
        let l = layer(id);
        assert_eq!(FilterBox(l.filter.clone()).removed_from(&l.params, &fed(1)), None, "{id}");
    }

    // Bragg: one output until a lattice is drawn, then one for each and the rest. The first
    // keeps its key, so a wire from it stays.
    assert_eq!(outputs(&layer("bragg")), one);
    let lattice = bragg_with_a_lattice(bragg::OUTPUT_REST);
    let keys = [("result", "Result"), ("lattice1", "Lattice 1"), ("rest", "The rest")];
    assert_eq!(outputs(&lattice), keys.iter().map(|k| (k.0.to_string(), k.1.to_string(), DataKind::Image)).collect::<Vec<_>>());
    let b = FilterBox(lattice.filter.clone());
    assert_eq!((b.default_output(&lattice.params), b.shapes(&lattice.params, &fed(1)).len(), b.shapes(&lattice.params, &[]).len()), (2, 3, 3));
    assert!(matches!(b.shapes(&lattice.params, &[])[0], Shape::Unknown(DataKind::Image)));
    // Strain: eight outputs, none keyed result; a new row leaves by εxx.
    let strain = layer("gpa");
    let keys: Vec<String> = outputs(&strain).into_iter().map(|o| o.0).collect();
    assert_eq!(keys, ["spot1", "spot2", "exx", "eyy", "exy", "rotation", "hydrostatic", "max_shear"]);
    let names: Vec<String> = outputs(&strain).into_iter().map(|o| o.1).collect();
    assert_eq!(names, ["Along spot 1", "Along spot 2", "εxx", "εyy", "εxy", "Rotation", "Hydrostatic", "Max shear"]);
    assert_eq!(FilterBox(strain.filter.clone()).leaves_by(&strain.params), "exx");
    // A lattice is keyed by its own number: deleting the one before it changes its name, not its key.
    let mut two = bragg_with_a_lattice(0);
    let numbered = |id: u32| bragg::Object { id, ..bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true) };
    two.params[bragg::OBJECTS] = bragg::to_value(&[numbered(2), numbered(5)]);
    let named = |l: &Layer| outputs(l).into_iter().map(|o| (o.0, o.1)).collect::<Vec<_>>();
    let pair = |k: &str, n: &str| (k.to_string(), n.to_string());
    assert_eq!(named(&two), [pair("result", "Result"), pair("lattice2", "Lattice 1"), pair("lattice5", "Lattice 2"), pair("rest", "The rest")]);
    two.params[bragg::OBJECTS] = bragg::to_value(&[numbered(5)]);
    assert_eq!(named(&two), [pair("result", "Result"), pair("lattice5", "Lattice 1"), pair("rest", "The rest")]);
    // A size-changing filter says its size, and carries a point as the filter does.
    let mut bin = layer("bin");
    bin.params[geometry::FACTOR] = Value::Num(4.0);
    let b = FilterBox(bin.filter.clone());
    assert!(same_size(&b.shapes(&bin.params, &fed(1))[0], &ImageInfo { w: 16, h: 12, scale: Some(2.0), unit: "nm".into(), ..Default::default() }));
    assert_eq!((b.map_point(&bin.params, &fed(1), 0, "result", [8.0, 4.0], false), b.map_point(&bin.params, &fed(1), 0, "result", [8.0, 4.0], true)), ([2.0, 1.0], [32.0, 16.0]));
}

/// A recipe on a file with two channels: a list on HAADF with a side wire, and one on BF.
fn recipe() -> (Recipe, [OutRef; 2], Vec<Layer>) {
    let layers = vec![layer("gaussian"), layer("median"), layer_with("blend", "With", Value::Choice(1)), layer("sobel")];
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let channels = [OutRef::new(f, "HAADF"), OutRef::new(f, "BF")];
    let a = g.add_chain(channels[0].clone(), &layers[..3]);
    let b = g.add_chain(channels[1].clone(), &layers[3..]);
    let mut r = Recipe::new(g);
    r.set_end(channels[0].clone(), a);
    r.set_end(channels[1].clone(), b);
    (r, channels, layers)
}

#[test]
fn moving_a_recipe_s_last_row_moves_the_channel_s_end_and_the_picture_with_it() {
    let (mut r, channels, layers) = recipe();
    let id = |i: usize| BoxId(layers[i].id);
    let end = r.end_of(&channels[0]).unwrap().clone();
    r.show(Some(end.clone()));
    // A row moved within the list: the end stays.
    assert!(r.move_row(&end, 0, 1).is_empty());
    assert_eq!((r.end_of(&channels[0]), rows(r.graph(), &end)), (Some(&end), vec![id(1), id(0), id(2)]));
    // The last row moved down: the end and the picture are the new last row's.
    r.move_row(&end, 2, 0);
    let new_end = result(id(0));
    assert_eq!((r.end_of(&channels[0]), r.shown()), (Some(&new_end), Some(&new_end)));
    assert_eq!(rows(r.graph(), &new_end), vec![id(2), id(1), id(0)]);
    // The other channel's end is where it was, and a move that isn't made changes nothing.
    assert_eq!(r.end_of(&channels[1]), Some(&result(id(3))));
    assert!(r.move_row(&new_end, 9, 0).is_empty());
    assert_eq!(r.end_of(&channels[0]), Some(&new_end));
}

#[test]
fn a_copied_recipe_has_new_numbers_and_the_same_fingerprint() {
    let (r, channels, layers) = recipe();
    let id = |i: usize| BoxId(layers[i].id);
    let copy = r.copied();
    assert_eq!(copy.fingerprint(), r.fingerprint());
    assert_eq!((copy.graph().nodes().len(), copy.graph().wires().len(), copy.ends().len()), (5, 5, 2));
    assert!(copy.graph().nodes().iter().all(|n| r.graph().node(n.id).is_none()));
    assert!(copy.graph().wires().iter().all(|w| copy.graph().node(w.from.node).is_some() && copy.graph().node(w.to.node).is_some()));
    assert!(copy.ends().iter().all(|e| copy.graph().node(e.channel.node).is_some() && copy.graph().node(e.out.node).is_some()));
    // Each list's own number is the same too, and the two lists' differ.
    let ends = |r: &Recipe| r.ends().iter().map(|e| r.graph().fingerprint_of(&e.out)).collect::<Vec<_>>();
    assert_eq!(ends(&copy), ends(&r));
    assert_ne!(ends(&r)[0], ends(&r)[1]);

    // A box moved or folded changes nothing.
    let mut moved = r.clone();
    moved.edit(|g| {
        g.set_pos(id(1), [300.0, -40.0]);
        g.set_size(id(0), 2);
    });
    assert_eq!(moved.fingerprint(), r.fingerprint());
    // A setting, a box switched off, a wire, an end or the picture each change it.
    let changed = |change: &dyn Fn(&mut Recipe)| {
        let mut c = r.clone();
        change(&mut c);
        c.fingerprint()
    };
    let mut seen = vec![r.fingerprint()];
    seen.push(changed(&|c| c.edit(|g| g.set(id(0), vec![Value::Num(2.5)]))));
    seen.push(changed(&|c| c.edit(|g| g.set_on(id(1), false))));
    seen.push(changed(&|c| c.edit(|g| g.disconnect(second_of(id(2)), 0))));
    seen.push(changed(&|c| c.edit(|g| g.connect(channels[0].clone(), DataKind::Image, second_of(id(2))).unwrap())));
    seen.push(changed(&|c| c.set_end(channels[0].clone(), result(id(1)))));
    seen.push(changed(&|c| c.show(Some(result(id(3))))));
    seen.push(changed(&|c| c.remove(id(3))));
    for (i, a) in seen.iter().enumerate() {
        assert!(seen[i + 1..].iter().all(|b| b != a), "change {i} is not told apart");
    }
    // A file can't be switched off, and a change undone is the same number again.
    assert_eq!(changed(&|c| c.edit(|g| g.set_on(channels[0].node, false))), r.fingerprint());
    assert_eq!(changed(&|c| c.edit(|g| g.set(id(0), r.graph().node(id(0)).unwrap().v.clone()))), r.fingerprint());
}

#[test]
fn a_list_is_copied_onto_another_channel() {
    let (mut r, channels, layers) = recipe();
    let id = |i: usize| BoxId(layers[i].id);
    let end = r.end_of(&channels[0]).unwrap().clone();
    let new_end = r.copy_route(&end, channels[1].clone());
    let g = r.graph();
    let route = g.route(&new_end);
    assert_eq!((route.start.as_ref(), route.rows.len()), (Some(&channels[1]), 3));
    assert!(route.rows.iter().all(|row| ![id(0), id(1), id(2)].contains(&row.node)));
    // The copy's Blend reads the copy's Gaussian; the first list is as it was.
    assert_eq!(read_by(g, second_of(route.rows[2].node)), Some(result(route.rows[0].node)));
    assert_eq!(rows(g, &end), vec![id(0), id(1), id(2)]);
    assert_eq!((r.end_of(&channels[1]), r.ends().len()), (Some(&new_end), 2));
    // It is the same list but for the channel it is on.
    let mut again = r.clone();
    let third = again.copy_route(&new_end, channels[0].clone());
    assert_eq!(again.graph().fingerprint_of(&third), r.graph().fingerprint_of(&end));
    assert_ne!(r.graph().fingerprint_of(&new_end), r.graph().fingerprint_of(&end));
    // A list with no rows is the channel itself.
    assert_eq!(again.copy_route(&channels[0].clone(), channels[1].clone()), channels[1]);
}

#[test]
fn a_recipe_is_fitted_to_the_next_file_by_name_then_by_place() {
    let (mut r, channels, layers) = recipe();
    let id = |i: usize| BoxId(layers[i].id);
    let f = channels[0].node;
    let files = Named(vec![(1, vec!["HAADF", "BF"]), (2, vec!["BF", "HAADF"]), (3, vec!["DF4", "DF2"]), (4, vec!["Only"]), (5, vec![])]);
    let on = |r: &Recipe| (read_by(r.graph(), image_of(id(0))).unwrap().output, read_by(r.graph(), image_of(id(3))).unwrap().output);
    let ends = |r: &Recipe| r.ends().iter().map(|e| (e.channel.output.clone(), e.out.clone())).collect::<Vec<_>>();
    r.show(Some(channels[1].clone()));

    // Its own file, then one with the same channels in another order: everything stays.
    assert!(r.refit(&files, Some(&file(1))).is_empty());
    assert!(r.refit(&files, Some(&file(2))).is_empty());
    assert_eq!(on(&r), ("HAADF".to_string(), "BF".to_string()));
    assert_eq!(ends(&r), vec![("HAADF".to_string(), result(id(2))), ("BF".to_string(), result(id(3)))]);
    // Other names: each goes to the channel in the place its own had in the file before.
    assert!(r.refit(&files, Some(&file(3))).is_empty());
    assert_eq!(on(&r), ("DF2".to_string(), "DF4".to_string()));
    assert_eq!(ends(&r), vec![("DF2".to_string(), result(id(2))), ("DF4".to_string(), result(id(3)))]);
    assert_eq!(r.shown(), Some(&OutRef::new(f, "DF4")));
    // A file not opened yet, or none: nothing changes.
    assert!(r.refit(&files, Some(&file(5))).is_empty() && r.refit(&files, None).is_empty());
    assert_eq!(on(&r), ("DF2".to_string(), "DF4".to_string()));
    // A file with one channel: the second channel's wires are left broken and its end goes.
    let copy = r.copied();
    let broken = r.refit(&files, Some(&file(4)));
    assert_eq!(broken.iter().map(|w| (w.from.clone(), w.to)).collect::<Vec<_>>(), vec![(OutRef::new(f, "DF2"), image_of(id(0)))]);
    assert_eq!(on(&r), ("DF2".to_string(), "Only".to_string()));
    assert_eq!(ends(&r), vec![("Only".to_string(), result(id(3)))]);
    assert_eq!(r.shown(), Some(&OutRef::new(f, "Only")));
    // A copy remembers the places as its original did.
    let mut copy = copy;
    assert_eq!(copy.refit(&files, Some(&file(4))).len(), 1);
    assert_eq!(copy.ends().len(), 1);
    // The broken wire finds its channel again by name.
    assert!(r.refit(&files, Some(&file(3))).is_empty());
    assert_eq!(on(&r), ("DF2".to_string(), "DF4".to_string()));
}

#[test]
fn every_change_to_a_recipe_gives_it_a_new_stamp() {
    let (mut r, [ch1, _], layers) = recipe();
    let mut seen = vec![Recipe::default().stamp(), r.stamp()];
    // A copy made with `clone` is the same recipe; one with new numbers is another.
    assert_eq!(r.clone().stamp(), r.stamp());
    seen.push(r.copied().stamp());
    let mut changed = |r: &mut Recipe, change: &dyn Fn(&mut Recipe)| {
        change(r);
        assert!(!seen.contains(&r.stamp()), "a change kept a stamp already used");
        seen.push(r.stamp());
    };
    let end = r.end_of(&ch1).unwrap().clone();
    changed(&mut r, &|r| r.edit(|g| g.set_on(BoxId(layers[0].id), false)));
    changed(&mut r, &|r| drop(r.move_row(&end, 0, 1)));
    changed(&mut r, &|r| r.show(Some(ch1.clone())));
    changed(&mut r, &|r| r.set_end(ch1.clone(), ch1.clone()));
    changed(&mut r, &|r| r.remove(BoxId(layers[1].id)));
    changed(&mut r, &|r| drop(r.copy_route(&ch1, ch1.clone())));
    changed(&mut r, &|r| drop(r.refit(&Named(vec![(1, vec!["HAADF", "BF"])]), Some(&file(1)))));
    // Reading changes nothing.
    let was = r.stamp();
    let _ = (r.graph().route(&ch1), r.fingerprint(), r.ends().len(), r.shown());
    assert_eq!(r.stamp(), was);
}

#[test]
fn a_file_s_channels_are_keyed_by_name_with_no_two_the_same() {
    let keys = |names: &[&str]| channel_keys(&names.iter().map(|n| n.to_string()).collect::<Vec<_>>());
    assert_eq!(keys(&["HAADF", "BF", "DF4"]), ["HAADF", "BF", "DF4"]);
    assert_eq!(keys(&["", "", ""]), ["Channel 1", "Channel 2", "Channel 3"]);
    assert_eq!(keys(&["Fe", "Fe", "O", "Fe"]), ["Fe", "Fe 2", "O", "Fe 3"]);
    // A name made for one channel isn't given to another, and keys given stay when more follow.
    assert_eq!(keys(&["Channel 2", ""]), ["Channel 2", "Channel 2 2"]);
    assert_eq!(keys(&["Fe", "Fe 2", "", "Fe"])[..2], keys(&["Fe", "Fe 2"])[..]);
    assert_eq!(keys(&keys(&["Fe", "Fe", ""]).iter().map(|k| k.as_str()).collect::<Vec<_>>()), keys(&["Fe", "Fe", ""]));
}

/// A graph with a file and a gaussian, median and sobel line on its HAADF channel, as a recipe.
fn line() -> (Recipe, OutRef, Vec<BoxId>) {
    let layers = [layer("gaussian"), layer("median"), layer("sobel")];
    let ids: Vec<BoxId> = layers.iter().map(|l| BoxId(l.id)).collect();
    let (g, channel, end) = listed(&layers);
    let mut r = Recipe::new(g);
    r.set_end(channel.clone(), end);
    (r, channel, ids)
}

fn added(r: &mut Recipe, node: Node) -> BoxId {
    let id = node.id;
    r.edit(|g| g.add(node));
    id
}

#[test]
fn a_wire_asked_about_is_answered_as_making_it_would() {
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let (a, b, j) = (boxed("gaussian"), boxed("median"), join());
    let (a, b, j) = {
        let ids = (a.id, b.id, j.id);
        g.add(a);
        g.add(b);
        g.add(j);
        ids
    };
    g.connect(OutRef::new(f, "HAADF"), DataKind::Image, image_of(a)).unwrap();
    g.connect(result(a), DataKind::Image, image_of(b)).unwrap();
    let cases = [
        (OutRef::new(f, "HAADF"), DataKind::Image, image_of(b)),
        (OutRef::new(f, "Sum"), DataKind::Spectrum, image_of(a)),
        (result(b), DataKind::Image, image_of(a)),
        (result(a), DataKind::Image, image_of(a)),
        (result(a), DataKind::Image, second_of(b)),
        (result(BoxId::fresh()), DataKind::Image, image_of(b)),
        (result(b), DataKind::Image, images_of(j)),
        (result(b), DataKind::Spectrum, images_of(j)),
        (OutRef::new(j, "out"), DataKind::Image, image_of(a)),
        (OutRef::new(j, "out"), DataKind::Image, image_of(b)),
    ];
    for (from, kind, to) in cases {
        let before = wires(&g);
        let asked = g.can_connect(&from, kind, to);
        assert_eq!(wires(&g), before, "asking changed the graph");
        assert_eq!(asked, g.clone().connect(from.clone(), kind, to), "{from:?} to {to:?}");
    }
    assert!(g.can_connect(&result(b), DataKind::Image, images_of(j)).is_ok());
    assert_eq!(g.can_connect(&result(b), DataKind::Image, image_of(a)), Err(Refused::Loop));
}

#[test]
fn a_refusal_gives_its_reason_in_a_few_words() {
    assert_eq!(Refused::Kind { from: DataKind::Image, to: DataKind::Model }.reason(), "Takes a model, not an image");
    assert_eq!(Refused::Kind { from: DataKind::Model, to: DataKind::Spectrum }.reason(), "Takes a spectrum, not a model");
    assert_eq!(Refused::Loop.reason(), "Would make a loop");
    assert_eq!(Refused::Missing.reason(), "Not in the graph");
    let kinds = [DataKind::Image, DataKind::Colour, DataKind::SpectrumImage, DataKind::FourD, DataKind::Spectrum, DataKind::Model];
    let names: std::collections::HashSet<&str> = kinds.iter().map(|k| k.name()).collect();
    assert_eq!(names.len(), kinds.len());
}

#[test]
fn a_box_has_a_size_that_changes_no_fingerprint_and_boxes_are_set_apart() {
    let layers = [layer("gaussian"), layer("median")];
    let (mut g, _, end) = listed(&layers);
    let id = BoxId(layers[0].id);
    assert!(g.nodes().iter().all(|n| n.size == 1) && boxed("sobel").size == 1);
    let before = g.fingerprint_of(&end);
    g.set_size(id, 0);
    g.set_size(BoxId::fresh(), 2);
    assert_eq!(g.node(id).unwrap().size, 0);
    assert_eq!(g.fingerprint_of(&end), before);
    // A list's boxes are further apart than a box with its picture is wide.
    let x = |i: usize| g.node(BoxId(layers[i].id)).unwrap().pos[0];
    assert_eq!(x(1) - x(0), 250.0);
}

#[test]
fn every_wire_from_an_output_is_taken_off_and_what_reads_it_is_listed() {
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let (a, b, j) = (boxed("gaussian"), boxed("median"), join());
    let (a, b, j) = {
        let ids = (a.id, b.id, j.id);
        g.add(a);
        g.add(b);
        g.add(j);
        ids
    };
    let ch = OutRef::new(f, "HAADF");
    for to in [image_of(a), image_of(b), images_of(j)] {
        g.connect(ch.clone(), DataKind::Image, to).unwrap();
    }
    g.connect(result(a), DataKind::Image, images_of(j)).unwrap();
    assert_eq!(g.readers(&ch), vec![image_of(a), image_of(b), images_of(j)]);
    assert_eq!(g.readers(&result(b)), Vec::<InRef>::new());
    g.disconnect_from(&ch);
    assert_eq!(wires(&g), vec![(a, "result".to_string(), j, "images")]);
    assert!(g.readers(&ch).is_empty());
    // An output with no wires: nothing happens.
    g.disconnect_from(&ch);
    assert_eq!(g.wires().len(), 1);
}

#[test]
fn a_box_in_the_graph_is_put_on_a_wire() {
    let layers = [layer("gaussian"), layer("median")];
    let id = |i: usize| BoxId(layers[i].id);
    let (mut g, channel, end) = listed(&layers);
    let loose = boxed("despike");
    let loose_id = loose.id;
    g.add(loose);
    assert_eq!(g.put_on(image_of(id(1)), 0, loose_id), Ok(()));
    assert_eq!(rows(&g, &end), vec![id(0), loose_id, id(1)]);
    assert_eq!((read_by(&g, image_of(loose_id)), read_by(&g, image_of(id(1)))), (Some(result(id(0))), Some(result(loose_id))));
    assert_eq!(g.nodes().len(), 4);
    // It has wires now: nothing is done.
    let before = wires(&g);
    assert_eq!(g.put_on(image_of(id(0)), 0, loose_id), Ok(()));
    assert_eq!(wires(&g), before);
    // No wire there, a box that isn't there, a box with no main input, a file: refused or nothing.
    let other = boxed("sobel");
    let other_id = other.id;
    g.add(other);
    assert_eq!(g.put_on(image_of(id(0)), 5, other_id), Err(Refused::Missing));
    assert_eq!(g.put_on(image_of(id(0)), 0, BoxId::fresh()), Err(Refused::Missing));
    let j = join();
    let j_id = j.id;
    g.add(j);
    assert_eq!(g.put_on(image_of(id(0)), 0, j_id), Ok(()));
    assert_eq!(g.put_on(image_of(id(0)), 0, channel.node), Ok(()));
    assert_eq!(wires(&g), before);
    // A box that works on a spectrum is refused.
    let odd = Node::new(What::Box(Arc::new(Join { spectrum_through: true })), Vec::new());
    let odd_id = odd.id;
    g.add(odd);
    assert_eq!(g.put_on(image_of(id(0)), 0, odd_id), Err(Refused::Kind { from: DataKind::Image, to: DataKind::Spectrum }));
    assert_eq!(wires(&g), before);
    // On a wire into an input that takes many, the wire keeps its place and settings.
    g.connect(result(id(0)), DataKind::Image, images_of(j_id)).unwrap();
    g.connect(end.clone(), DataKind::Image, images_of(j_id)).unwrap();
    g.set_wire(images_of(j_id), 0, vec![Value::Num(4.0)]);
    assert_eq!(g.put_on(images_of(j_id), 0, other_id), Ok(()));
    assert_eq!(g.wires_into(images_of(j_id)).iter().map(|w| (w.from.clone(), w.v[0].num())).collect::<Vec<_>>(), vec![(result(other_id), 4.0), (end, 1.0)]);
}

#[test]
fn the_end_of_a_branch_is_found_along_main_inputs() {
    let layers = [layer("gaussian"), layer("median"), layer("sobel")];
    let id = |i: usize| BoxId(layers[i].id);
    let (mut g, channel, end) = listed(&layers);
    // A line: from the channel, or from the middle, it ends at the last.
    assert_eq!(g.end_from(&channel, &[]), end);
    assert_eq!(g.end_from(&result(id(1)), &[]), end);
    assert_eq!(g.end_from(&end, &[]), end);
    // A box that reads it by a joining input doesn't count.
    let j = join();
    let j_id = j.id;
    g.add(j);
    g.connect(end.clone(), DataKind::Image, images_of(j_id)).unwrap();
    assert_eq!(g.end_from(&channel, &[]), end);
    // A fork: it stops, unless the list on screen goes one way.
    let branch = boxed("despike");
    let branch_id = branch.id;
    g.add(branch);
    g.connect(result(id(0)), DataKind::Image, image_of(branch_id)).unwrap();
    assert_eq!(g.end_from(&channel, &[]), result(id(0)));
    assert_eq!(g.end_from(&channel, &[id(1), id(2)]), end);
    assert_eq!(g.end_from(&channel, &[branch_id]), result(branch_id));
    assert_eq!(g.end_from(&channel, &[id(1), branch_id]), result(id(0)));
    // A row that leaves by an output that isn't its first: the list on screen says so.
    let layers = [layer("gaussian"), bragg_with_a_lattice(bragg::lattice_output(1)), layer("median")];
    let id = |i: usize| BoxId(layers[i].id);
    let (g, channel, end) = listed(&layers);
    assert_eq!(end, OutRef::new(id(2), "result"));
    assert_eq!(g.end_from(&channel, &[]), OutRef::new(id(1), "result"));
    assert_eq!(g.end_from(&channel, &[id(1), id(2)]), end);
    // From the lattice, the line goes on to the last.
    assert_eq!(g.end_from(&OutRef::new(id(1), "lattice1"), &[]), end);
}

#[test]
fn the_end_of_the_line_through_a_box_leaves_it_by_the_output_that_is_read() {
    let layers = [layer("gaussian"), layer("median"), layer("sobel")];
    let id = |i: usize| BoxId(layers[i].id);
    let (g, _, end) = listed(&layers);
    for i in 0..3 {
        assert_eq!(g.end_through(id(i), &[]), Some(end.clone()));
    }
    // A box that leaves by an output other than its first: that one is followed.
    let layers = [layer("gaussian"), bragg_with_a_lattice(bragg::lattice_output(1)), layer("median")];
    let id = |i: usize| BoxId(layers[i].id);
    let (g, _, end) = listed(&layers);
    assert_eq!(g.end_through(id(1), &[]), Some(end.clone()));
    assert_eq!(g.end_through(id(2), &[]), Some(end));
    assert_eq!(g.end_through(BoxId(u64::MAX), &[]), None);
}

#[test]
fn what_the_picture_shows_is_no_part_of_the_recipe_s_work() {
    let (r, channels, layers) = recipe();
    let id = |i: usize| BoxId(layers[i].id);
    let mut looked = r.clone();
    looked.show(Some(result(id(1))));
    assert_ne!(looked.fingerprint(), r.fingerprint());
    assert_eq!(looked.fingerprint_of_work(), r.fingerprint_of_work());
    // A setting, a box off, a wire or an end change it.
    let mut set = r.clone();
    set.edit(|g| g.set(id(0), vec![Value::Num(2.5)]));
    assert_ne!(set.fingerprint_of_work(), r.fingerprint_of_work());
    let mut ended = r.clone();
    ended.set_end(channels[0].clone(), result(id(1)));
    assert_ne!(ended.fingerprint_of_work(), r.fingerprint_of_work());
    // With nothing shown the two numbers are the same one.
    assert_eq!(r.fingerprint(), r.fingerprint_of_work());
}

#[test]
fn boxes_are_laid_out_each_right_of_what_feeds_it() {
    let layers = [layer("gaussian"), layer("median")];
    let id = |i: usize| BoxId(layers[i].id);
    let (mut g, channel, end) = listed(&layers);
    let j = join();
    let j_id = j.id;
    g.add(j);
    g.connect(OutRef::new(channel.node, "BF"), DataKind::Image, images_of(j_id)).unwrap();
    g.connect(end, DataKind::Image, images_of(j_id)).unwrap();
    g.tidy(&|_| [100.0, 50.0]);
    let pos = |b: BoxId| g.node(b).unwrap().pos;
    assert!(pos(channel.node)[0] < pos(id(0))[0] && pos(id(0))[0] < pos(id(1))[0] && pos(id(1))[0] < pos(j_id)[0]);
    assert_eq!(pos(id(1))[0] - pos(id(0))[0], 170.0);
    assert_eq!(pos(channel.node), [0.0, 0.0]);
    for p in g.nodes() {
        for q in g.nodes() {
            assert!(p.id == q.id || p.pos != q.pos);
        }
    }
    // More than 8 in a column go into a second.
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let ids: Vec<BoxId> = (0..10)
        .map(|_| {
            let n = boxed("gaussian");
            let id = n.id;
            g.add(n);
            g.connect(OutRef::new(f, "HAADF"), DataKind::Image, image_of(id)).unwrap();
            id
        })
        .collect();
    g.tidy(&|n| if n.id == ids[0] { [160.0, 60.0] } else { [100.0, 50.0] });
    let xs: Vec<f32> = ids.iter().map(|b| g.node(*b).unwrap().pos[0]).collect();
    assert_eq!(xs.iter().filter(|x| **x == 170.0).count(), 8);
    // The second column starts after the widest of the first.
    assert_eq!(xs.iter().filter(|x| **x != 170.0).copied().collect::<Vec<_>>(), vec![170.0 + 160.0 + 70.0; 2]);
    // The order of a column is kept.
    assert_eq!(g.node(ids[0]).unwrap().pos[1], 0.0);
    assert_eq!(g.node(ids[1]).unwrap().pos[1], 84.0);
}

#[test]
fn a_wire_is_broken_when_its_output_is_not_there() {
    let layers = [layer("gaussian"), layer("median")];
    let id = |i: usize| BoxId(layers[i].id);
    let (mut g, _, _) = listed(&layers);
    let j = join();
    let j_id = j.id;
    g.add(j);
    g.connect(OutRef::new(id(0), "nowhere"), DataKind::Image, images_of(j_id)).unwrap();
    let files = Named(vec![(1, vec!["HAADF", "BF"]), (2, vec!["Other"])]);
    // The file's channel is there, the output a box doesn't have isn't.
    assert_eq!(g.broken(&g.shapes(&files, Some(&file(1)))), vec![2]);
    // Another file has not the channel: its wire is broken too.
    assert_eq!(g.broken(&g.shapes(&files, Some(&file(2)))), vec![0, 2]);
    // A file not read yet has no outputs: its wires are not drawn broken.
    assert_eq!(g.broken(&g.shapes(&files, Some(&file(9)))), vec![2]);
    assert_eq!(g.broken(&g.shapes(&files, None)), vec![2]);
}

#[test]
fn a_place_on_the_canvas_changes_no_stamp_and_a_box_moved_makes_the_recipe_arranged() {
    let (mut r, _, ids) = line();
    let stamp = r.stamp();
    assert!(!r.arranged());
    r.arrange(|g| g.set_size(ids[0], 2));
    assert!(!r.arranged());
    r.tidy(&|_| [100.0, 50.0]);
    assert!(!r.arranged());
    r.arrange(|g| g.set_pos(ids[1], [300.0, -40.0]));
    assert!(r.arranged());
    assert_eq!(r.graph().node(ids[1]).unwrap().pos, [300.0, -40.0]);
    assert_eq!(r.stamp(), stamp);
    // A copy is as arranged as the original.
    assert!(r.copied().arranged());
    // A box put where it already was is not a move.
    let (mut r, _, ids) = line();
    let at = r.graph().node(ids[1]).unwrap().pos;
    r.arrange(|g| g.set_pos(ids[1], at));
    assert!(!r.arranged());
}

#[test]
fn a_box_wired_after_a_channel_s_last_box_becomes_its_end() {
    let (mut r, channel, ids) = line();
    let end = result(ids[2]);
    assert_eq!(r.end_of(&channel), Some(&end));
    // Nothing changed: nothing happens, not even a new stamp.
    let stamp = r.stamp();
    r.settle_ends();
    assert_eq!((r.end_of(&channel), r.stamp()), (Some(&end), stamp));
    // A box inserted in the middle: the end is where it was.
    r.edit(|g| g.insert_on(image_of(ids[1]), 0, boxed("despike")).unwrap());
    r.settle_ends();
    assert_eq!(r.end_of(&channel), Some(&end));
    // A box appended: it is the end, and the picture follows.
    r.show(Some(end.clone()));
    let last = added(&mut r, boxed("bin"));
    r.edit(|g| g.connect(end.clone(), DataKind::Image, image_of(last)).unwrap());
    r.settle_ends();
    assert_eq!((r.end_of(&channel), r.shown()), (Some(&result(last)), Some(&result(last))));
    // A fork made after the end: it stays where it is.
    let (a, b) = (added(&mut r, boxed("sobel")), added(&mut r, boxed("sobel")));
    r.edit(|g| {
        g.connect(result(last), DataKind::Image, image_of(a)).unwrap();
        g.connect(result(last), DataKind::Image, image_of(b)).unwrap();
    });
    r.settle_ends();
    assert_eq!(r.end_of(&channel), Some(&result(last)));
    // One of the two taken off: the other is the end.
    r.edit(|g| g.disconnect(image_of(b), 0));
    r.settle_ends();
    assert_eq!(r.end_of(&channel), Some(&result(a)));
    // Its first wire taken off: the end goes back to where the channel's branch ends, the channel.
    r.edit(|g| g.disconnect(image_of(ids[0]), 0));
    r.settle_ends();
    assert_eq!(r.end_of(&channel), Some(&channel));
}

#[test]
fn a_recipe_is_lines_until_something_makes_it_a_graph() {
    assert!(!Recipe::default().is_graph());
    assert!(!Recipe::new(Graph::of_file(FileSpec::Follow).0).is_graph());
    let (r, channels, layers) = recipe();
    assert!(!r.is_graph());
    let id = |i: usize| BoxId(layers[i].id);
    let is_graph_after = |change: &dyn Fn(&mut Graph)| {
        let mut c = r.clone();
        c.edit(change);
        c.is_graph()
    };
    // A branch, a box that joins, a box with nothing wired in, a second file.
    assert!(is_graph_after(&|g| {
        let n = boxed("despike");
        let new = n.id;
        g.add(n);
        g.connect(result(id(0)), DataKind::Image, image_of(new)).unwrap();
    }));
    assert!(is_graph_after(&|g| g.add(join())));
    assert!(is_graph_after(&|g| g.add(boxed("despike"))));
    assert!(is_graph_after(&|g| g.add(Node::new(What::File(FileSpec::Follow), Vec::new()))));
    assert!(is_graph_after(&|g| g.add(Node::new(What::File(FileSpec::Fixed(file(7))), Vec::new()))));
    // A box with its main input unwired.
    assert!(is_graph_after(&|g| g.disconnect(image_of(id(1)), 0)));
    // Two lines from one channel.
    assert!(is_graph_after(&|g| {
        let n = boxed("despike");
        let new = n.id;
        g.add(n);
        g.connect(channels[1].clone(), DataKind::Image, image_of(new)).unwrap();
    }));
    // A side wire from another channel; from the same line it is lines.
    assert!(is_graph_after(&|g| g.connect(channels[1].clone(), DataKind::Image, second_of(id(2))).unwrap()));
    assert!(!is_graph_after(&|g| g.connect(channels[0].clone(), DataKind::Image, second_of(id(2))).unwrap()));
    assert!(!is_graph_after(&|g| g.connect(result(id(1)), DataKind::Image, second_of(id(2))).unwrap()));
    // Delete what made it a graph and it is lines again.
    let mut c = r.clone();
    let j = added(&mut c, join());
    assert!(c.is_graph());
    c.remove(j);
    assert!(!c.is_graph());
}

#[test]
fn the_fft_filter_s_box_has_low_band_and_high_and_a_wire_on_band_breaks_when_keep_leaves_band_pass() {
    let fft = layer("fft");
    let (mut g, channel, _) = listed(&[fft.clone()]);
    let id = BoxId(fft.id);
    let j = join();
    let j_id = j.id;
    g.add(j);
    g.connect(OutRef::new(id, "band"), DataKind::Image, images_of(j_id)).unwrap();
    g.connect(OutRef::new(id, "high"), DataKind::Image, images_of(j_id)).unwrap();
    let files = Named(vec![(1, vec!["HAADF"])]);
    let outputs = |g: &Graph| g.shapes(&files, Some(&file(1))).into_iter().filter(|s| s.0.node == id).map(|s| (s.0.output, s.1.name)).collect::<Vec<_>>();
    let named = |k: &[(&str, &str)]| k.iter().map(|k| (k.0.to_string(), k.1.to_string())).collect::<Vec<_>>();
    // Band-pass: two cut-offs and three parts, and what was removed.
    assert_eq!(outputs(&g), named(&[("result", "Result"), ("low", "Low"), ("band", "Band"), ("high", "High"), ("removed", "Removed")]));
    assert!(g.broken(&g.shapes(&files, Some(&file(1)))).is_empty());
    // Low-pass: one cut-off, two parts. The wire on Band is left, to an output that isn't there.
    let mut v = g.node(id).unwrap().v.clone();
    v[0] = Value::Choice(0);
    g.set(id, v.clone());
    assert_eq!(outputs(&g), named(&[("result", "Result"), ("low", "Low"), ("high", "High"), ("removed", "Removed")]));
    assert_eq!(g.broken(&g.shapes(&files, Some(&file(1)))), vec![1]);
    assert_eq!(g.wires()[1].from, OutRef::new(id, "band"));
    // Band-pass again: the wire is there as it was.
    v[0] = Value::Choice(2);
    g.set(id, v);
    assert!(g.broken(&g.shapes(&files, Some(&file(1)))).is_empty());
    // A list with the filter's four settings of before has the one output.
    let mut old = layer("fft").params;
    old.truncate(4);
    g.set(id, old);
    assert_eq!(outputs(&g), named(&[("result", "Result"), ("removed", "Removed")]));
    let _ = channel;
}

/// Files whose channels each have an image of their own: file `key` has these (name, image).
struct Like(Vec<(u64, Vec<(&'static str, ImageInfo)>)>);

impl Files for Like {
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)> {
        let chans = self.0.iter().find(|f| f.0 == file.key).map_or(&[][..], |f| &f.1[..]);
        chans.iter().map(|(n, i)| (OutputDef { key: n.to_string(), name: n.to_string(), kind: DataKind::Image }, Shape::Image { info: i.clone(), frames: 1, values: Values::counts() })).collect()
    }
    fn image(&self, _: &FileId, _: &str, _: usize) -> Result<Plane, String> {
        Err("no pixels".into())
    }
}

/// An image `w` square, `nm` per pixel, with these channels.
fn scaled(w: usize, nm: Option<f64>, channels: &[&str]) -> ImageInfo {
    ImageInfo { w, h: w, scale: nm, unit: if nm.is_some() { "nm".into() } else { String::new() }, channels: channels.iter().map(|s| s.to_string()).collect(), ..Default::default() }
}

/// A recipe of one list on HAADF, fitted to file 1, and what its outputs are on file 1.
fn list_on(layers: &[Layer], files: &dyn Files) -> (Recipe, Vec<(OutRef, OutputDef, Shape)>) {
    let (g, channel, end) = listed(layers);
    let mut r = Recipe::new(g);
    r.set_end(channel, end);
    assert!(r.refit(files, Some(&file(1))).is_empty());
    let old = r.graph().shapes(files, Some(&file(1)));
    (r, old)
}

fn settings(r: &Recipe, id: BoxId) -> Params {
    r.graph().node(id).unwrap().v.clone()
}

/// The `i`-th box of a recipe's first list, by place (a carried recipe has new numbers).
fn nth(r: &Recipe, i: usize) -> BoxId {
    let end = r.ends()[0].out.clone();
    r.graph().route(&end).rows[i].node
}

fn layer_in(id: &str, info: &ImageInfo) -> Layer {
    Layer::new(Registry::builtin().get(id).unwrap(), info)
}

#[test]
fn a_line_carried_to_another_file_has_the_settings_a_list_carried_gives() {
    let big = scaled(1024, Some(0.02), &["HAADF"]);
    let mut fft = layer_in("fft", &big);
    fft.params[2] = Value::Num(0.4);
    fft.params[3] = Value::Num(20.0);
    let clahe = layer_in("clahe", &big);
    let patch = layer_in("patch_pca", &big);
    let mut median = layer_in("median", &big);
    median.on = false;
    let layers = [fft.clone(), clahe.clone(), patch.clone(), median.clone()];
    let carry = |to: ImageInfo| {
        let files = Like(vec![(1, vec![("HAADF", big.clone())]), (2, vec![("HAADF", to)])]);
        let (r, old) = list_on(&layers, &files);
        r.carried(&files, Some(&file(2)), &old, &Default::default())
    };
    // The same nm on another magnification.
    let other = scaled(512, Some(0.05), &["HAADF"]);
    let c = carry(other.clone());
    let (f, cl, p, m) = (nth(&c.recipe, 0), nth(&c.recipe, 1), nth(&c.recipe, 2), nth(&c.recipe, 3));
    assert!((settings(&c.recipe, f)[2].num() - 0.4).abs() < 1e-9 && (settings(&c.recipe, f)[3].num() - 20.0).abs() < 1e-9);
    // A feature larger than the new image comes down to its largest; one below two pixels comes
    // up to two.
    let small = carry(scaled(128, Some(0.02), &["HAADF"]));
    assert!((settings(&small.recipe, nth(&small.recipe, 0))[3].num() - 128.0 * 0.02).abs() < 1e-9);
    let coarse = carry(scaled(512, Some(0.5), &["HAADF"]));
    assert!((settings(&coarse.recipe, nth(&coarse.recipe, 0))[2].num() - 1.0).abs() < 1e-9);
    // Auto is worked out again, and a setting left Auto stays Auto.
    assert_eq!(settings(&c.recipe, cl)[0], layer_in("clahe", &other).params[0]);
    assert!(settings(&c.recipe, p)[0].num().is_nan());
    // A box switched off stays off; the copy has numbers of its own; nothing is broken or parked.
    assert!(!c.recipe.graph().node(m).unwrap().on);
    assert!(c.recipe.graph().nodes().iter().all(|n| ![fft.id, clahe.id, patch.id, median.id].contains(&n.id.0)));
    assert!(c.broken.is_empty() && c.parked.is_empty());
    // A length in another unit is converted; without a calibration the pixels stay.
    let mut angstrom = scaled(1024, Some(0.2), &["HAADF"]);
    angstrom.unit = "Å".into();
    let mut in_angstrom = fft.clone();
    in_angstrom.params[2] = Value::Num(0.5);
    let files = Like(vec![(1, vec![("HAADF", big.clone())]), (2, vec![("HAADF", angstrom)])]);
    let (r, old) = list_on(&[in_angstrom], &files);
    let c = r.carried(&files, Some(&file(2)), &old, &Default::default());
    assert!((settings(&c.recipe, nth(&c.recipe, 0))[2].num() - 5.0).abs() < 1e-9);
    let files = Like(vec![(1, vec![("HAADF", big.clone())]), (2, vec![("HAADF", scaled(1024, None, &["HAADF"]))])]);
    let (r, old) = list_on(&[fft], &files);
    let c = r.carried(&files, Some(&file(2)), &old, &Default::default());
    assert!((settings(&c.recipe, nth(&c.recipe, 0))[2].num() - 20.0).abs() < 1e-9, "0.4 nm at 0.02 nm a pixel is 20 pixels");
}

#[test]
fn a_box_the_next_file_cannot_run_is_switched_off_and_comes_back_where_it_can() {
    let two = scaled(256, Some(0.02), &["HAADF", "BF"]);
    let one = scaled(256, Some(0.02), &["HAADF"]);
    let mix = layer_in("channel_mix", &two);
    let files = Like(vec![(1, vec![("HAADF", two.clone()), ("BF", two.clone())]), (2, vec![("HAADF", one.clone())]), (3, vec![("HAADF", two.clone()), ("BF", two.clone())])]);
    let (r, old) = list_on(&[mix.clone()], &files);
    let c = r.carried(&files, Some(&file(2)), &old, &Default::default());
    let id = nth(&c.recipe, 0);
    assert!(!c.recipe.graph().node(id).unwrap().on);
    assert_eq!(c.parked, vec![id]);
    // On to a file that can run it: it is on again, as it was before the file that couldn't.
    let on_one = c.recipe.graph().shapes(&files, Some(&file(2)));
    let back = c.recipe.carried(&files, Some(&file(3)), &on_one, &c.parked.iter().copied().collect());
    assert!(back.recipe.graph().node(nth(&back.recipe, 0)).unwrap().on && back.parked.is_empty());
    // Switched off by hand, it stays off and is not parked.
    let mut by_hand = r.clone();
    by_hand.edit(|g| g.set_on(BoxId(mix.id), false));
    let c = by_hand.carried(&files, Some(&file(2)), &old, &Default::default());
    assert!(!c.recipe.graph().node(nth(&c.recipe, 0)).unwrap().on && c.parked.is_empty());
}

#[test]
fn a_bragg_lattice_comes_along_switched_off_until_fit() {
    let a = scaled(256, Some(0.02), &["HAADF"]);
    let files = Like(vec![(1, vec![("HAADF", a.clone())]), (2, vec![("HAADF", a.clone())])]);
    let (r, old) = list_on(&[bragg_with_a_lattice(0)], &files);
    let c = r.carried(&files, Some(&file(2)), &old, &Default::default());
    let node = c.recipe.graph().node(nth(&c.recipe, 0)).unwrap();
    assert!(!node.on);
    assert_eq!(bragg::objects(&node.v[bragg::OBJECTS]).len(), 1);
}

/// A Mix of the file's HAADF and DF channels, with the second wire's own settings.
fn mix_of_two() -> (Recipe, ImageInfo, Params) {
    let info = scaled(128, Some(0.1), &["HAADF", "DF"]);
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let mix = boxed("mix");
    let id = mix.id;
    g.add(mix);
    for key in ["HAADF", "DF"] {
        g.connect(OutRef::new(f, key), DataKind::Image, InRef { node: id, input: Mix::IN }).unwrap();
    }
    let wire_two = vec![Value::Num(3.0), Value::Choice(1), Value::Num(f64::NAN), Value::Num(f64::NAN)];
    g.set_wire(InRef { node: id, input: Mix::IN }, 1, wire_two.clone());
    let mut r = Recipe::new(g);
    r.show(Some(OutRef::new(id, Mix::RESULT)));
    (r, info, wire_two)
}

/// What the Mix's wires come from, by place, on a carried recipe, and their settings.
fn mix_reads(r: &Recipe) -> Vec<(String, Params)> {
    let mix = r.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == "mix")).unwrap().id;
    r.graph().wires_into(InRef { node: mix, input: Mix::IN }).iter().map(|w| (w.from.output.clone(), w.v.clone())).collect()
}

fn read_keys(r: &Recipe) -> Vec<String> {
    mix_reads(r).into_iter().map(|w| w.0).collect()
}

#[test]
fn a_mix_finds_its_channels_by_name_then_by_place_and_a_missing_one_leaves_its_wire_broken() {
    let (mut r, info, wire_two) = mix_of_two();
    let like = |names: &[&'static str]| names.iter().map(|n| (*n, info.clone())).collect::<Vec<_>>();
    let files = Like(vec![(1, like(&["HAADF", "DF"])), (2, like(&["DF", "HAADF"])), (3, like(&["A", "B", "C"])), (4, like(&["Only"])), (5, like(&["HAADF", "BF", "DF"]))]);
    assert!(r.refit(&files, Some(&file(1))).is_empty());
    let old = r.graph().shapes(&files, Some(&file(1)));
    // The same names in another order: by name, with the wires' own settings as they were.
    let c = r.carried(&files, Some(&file(2)), &old, &Default::default());
    assert_eq!(read_keys(&c.recipe), ["HAADF", "DF"]);
    assert_eq!(format!("{:?}", mix_reads(&c.recipe)[1].1), format!("{:?}", wire_two));
    assert!(c.broken.is_empty());
    // Other names: by place.
    let c = r.carried(&files, Some(&file(3)), &old, &Default::default());
    assert_eq!(read_keys(&c.recipe), ["A", "B"]);
    // Fewer channels: the second wire stays, broken, and the Mix is still there, shown.
    let c = r.carried(&files, Some(&file(4)), &old, &Default::default());
    assert_eq!(read_keys(&c.recipe), ["Only", "DF"]);
    assert_eq!(c.broken.len(), 1);
    assert!(c.recipe.shown().is_some(), "the picture stays on the Mix");
    let shapes = c.recipe.graph().shapes(&files, Some(&file(4)));
    assert_eq!(c.recipe.graph().broken(&shapes).len(), 1);
    // Carried on to a file that has DF, the wire works again.
    let on = c.recipe.carried(&files, Some(&file(5)), &shapes, &Default::default());
    assert_eq!(read_keys(&on.recipe), ["HAADF", "DF"]);
    let shapes = on.recipe.graph().shapes(&files, Some(&file(5)));
    assert!(on.recipe.graph().broken(&shapes).is_empty());
}

#[test]
fn a_file_box_that_is_fixed_is_left_alone_when_a_recipe_is_carried() {
    let a = scaled(64, Some(0.1), &["HAADF", "DF"]);
    let (mut g, follow) = Graph::of_file(FileSpec::Follow);
    let fixed = Node::new(What::File(FileSpec::Fixed(file(9))), Vec::new());
    let fixed_id = fixed.id;
    g.add(fixed);
    let m = boxed("maths");
    let mid = m.id;
    g.add(m);
    g.connect(OutRef::new(follow, "HAADF"), DataKind::Image, InRef { node: mid, input: Maths::A }).unwrap();
    g.connect(OutRef::new(fixed_id, "DF"), DataKind::Image, InRef { node: mid, input: Maths::B }).unwrap();
    let mut r = Recipe::new(g);
    let files = Like(vec![(1, vec![("HAADF", a.clone())]), (2, vec![("DF", a.clone()), ("HAADF", a.clone())]), (9, vec![("HAADF", a.clone()), ("DF", a.clone())])]);
    assert!(r.refit(&files, Some(&file(1))).is_empty());
    let old = r.graph().shapes(&files, Some(&file(1)));
    let c = r.carried(&files, Some(&file(2)), &old, &Default::default());
    let from_fixed = |w: &Wire| matches!(c.recipe.graph().node(w.from.node).map(|n| &n.what), Some(What::File(FileSpec::Fixed(_))));
    let wires: Vec<(String, bool)> = c.recipe.graph().wires().iter().map(|w| (w.from.output.clone(), from_fixed(w))).collect();
    assert_eq!(wires, vec![("HAADF".to_string(), false), ("DF".to_string(), true)]);
    assert!(c.broken.is_empty());
}

#[test]
fn fitting_a_recipe_again_to_the_same_file_changes_nothing() {
    let (mut r, info, _) = mix_of_two();
    let files = Like(vec![(1, vec![("HAADF", info.clone()), ("DF", info.clone())])]);
    assert!(r.refit(&files, Some(&file(1))).is_empty());
    let stamp = r.stamp();
    assert!(r.refit(&files, Some(&file(1))).is_empty());
    assert_eq!(r.stamp(), stamp, "nothing changed");
}

/// A box that changes the kind of what it reads: its one input is followed by a list. With
/// `passes` it is also the input it passes through when off, as a filter's is.
struct Change {
    from: DataKind,
    to: DataKind,
    passes: bool,
}

impl BoxDef for Change {
    fn id(&self) -> &'static str {
        "change"
    }
    fn name(&self) -> &'static str {
        "Change"
    }
    fn group(&self) -> &'static str {
        "Test"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: "in", name: "In", kind: self.from, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: "out".into(), name: "Out".into(), kind: self.to }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<Shape> {
        vec![Shape::Unknown(self.to)]
    }
    fn run(&self, _: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        Err(FilterError::Msg("a test box".into()))
    }
    fn main_input(&self) -> Option<usize> {
        self.passes.then_some(0)
    }
    fn follows(&self) -> Option<usize> {
        Some(0)
    }
}

/// "Scan to image": follows its input and passes nothing through.
fn scan_to_image() -> Node {
    Node::new(What::Box(Arc::new(Change { from: DataKind::FourD, to: DataKind::Image, passes: false })), Vec::new())
}
/// "Scan to scan": the same kind in and out.
fn scan_to_scan() -> Node {
    Node::new(What::Box(Arc::new(Change { from: DataKind::FourD, to: DataKind::FourD, passes: true })), Vec::new())
}
fn out_of(node: BoxId) -> OutRef {
    OutRef::new(node, "out")
}
fn in_of(node: BoxId) -> InRef {
    InRef { node, input: "in" }
}

/// A file with one scan, "Scan".
struct Scans;

impl Files for Scans {
    fn outputs(&self, _: &FileId) -> Vec<(OutputDef, Shape)> {
        vec![(OutputDef { key: "Scan".into(), name: "Scan".into(), kind: DataKind::FourD }, Shape::Unknown(DataKind::FourD))]
    }
    fn image(&self, _: &FileId, _: &str, _: usize) -> Result<Plane, String> {
        Err("no pixels".into())
    }
}

/// The file's scan, read by a scan to scan, then a scan to image, then a Gaussian.
struct Through {
    g: Graph,
    scan: OutRef,
    to_scan: BoxId,
    to_image: BoxId,
    gauss: BoxId,
}

fn through() -> Through {
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let scan = OutRef::new(f, "Scan");
    let (a, b, c) = (scan_to_scan(), scan_to_image(), boxed("gaussian"));
    let ids = (a.id, b.id, c.id);
    for n in [a, b, c] {
        g.add(n);
    }
    let (a, b, c) = ids;
    g.connect(scan.clone(), DataKind::FourD, in_of(a)).unwrap();
    g.connect(out_of(a), DataKind::FourD, in_of(b)).unwrap();
    g.connect(out_of(b), DataKind::Image, image_of(c)).unwrap();
    Through { g, scan, to_scan: a, to_image: b, gauss: c }
}

#[test]
fn a_list_follows_back_through_a_box_that_changes_the_kind() {
    let t = through();
    let end = result(t.gauss);
    let route = t.g.route(&end);
    assert_eq!(route.start, Some(t.scan.clone()));
    assert_eq!(route.rows.iter().map(|r| r.node).collect::<Vec<_>>(), vec![t.to_scan, t.to_image, t.gauss]);
    // It is still a line, and the end is found forward from the channel.
    let mut r = Recipe::new(t.g.clone());
    assert!(!r.is_graph());
    assert_eq!(t.g.end_from(&t.scan, &[]), end);
    // A second box that reads the scan makes a branch.
    let second = scan_to_image();
    let second_id = second.id;
    r.edit(|g| {
        g.add(second);
        g.connect(out_of(t.to_scan), DataKind::FourD, in_of(second_id)).unwrap();
    });
    assert!(r.is_graph());
    // A box with no input a list follows is a graph too; a box that changes the kind cannot be switched off.
    let mut g = t.g.clone();
    g.set_on(t.to_image, false);
    assert!(g.node(t.to_image).unwrap().on);
    g.set_on(t.to_scan, false);
    assert!(!g.node(t.to_scan).unwrap().on);
}

#[test]
fn a_row_that_changes_the_kind_is_not_moved() {
    let mut t = through();
    let end = result(t.gauss);
    let before = wires(&t.g);
    assert!(t.g.move_row(&end, 1, 0).is_empty());
    assert!(t.g.move_row(&end, 1, 2).is_empty());
    assert!(t.g.move_row(&end, 0, 1).is_empty());
    assert_eq!(wires(&t.g), before);
}

#[test]
fn the_nearest_output_of_a_kind_is_found_back_along_the_line() {
    let t = through();
    let shapes = t.g.shapes(&Scans, Some(&file(1)));
    let end = result(t.gauss);
    assert_eq!(t.g.nearest(&end, DataKind::Image, &shapes), Some(end.clone()));
    assert_eq!(t.g.nearest(&end, DataKind::FourD, &shapes), Some(out_of(t.to_scan)));
    assert_eq!(t.g.nearest(&out_of(t.to_scan), DataKind::FourD, &shapes), Some(out_of(t.to_scan)));
    assert_eq!(t.g.nearest(&end, DataKind::Spectrum, &shapes), None);
    // A line that starts at a box that joins stops there.
    let mut g = t.g.clone();
    let (j, after) = (join(), boxed("median"));
    let (j_id, after_id) = (j.id, after.id);
    g.add(j);
    g.add(after);
    g.connect(end.clone(), DataKind::Image, images_of(j_id)).unwrap();
    g.connect(OutRef::new(j_id, "out"), DataKind::Image, image_of(after_id)).unwrap();
    let shapes = g.shapes(&Scans, Some(&file(1)));
    assert_eq!(g.nearest(&result(after_id), DataKind::Image, &shapes), Some(result(after_id)));
    assert_eq!(g.nearest(&result(after_id), DataKind::FourD, &shapes), None);
}

#[test]
fn a_box_added_to_read_a_line_goes_after_it_on_it_beside_it_or_nowhere() {
    // After the end of the line: wired on, and the line's end, and the picture, move to it.
    let t = through();
    let shapes = t.g.shapes(&Scans, Some(&file(1)));
    let mut r = Recipe::new(t.g.clone());
    r.set_end(t.scan.clone(), out_of(t.to_scan));
    r.show(Some(out_of(t.to_scan)));
    let n = scan_to_scan();
    let n_id = n.id;
    assert_eq!(r.add_reading(&out_of(t.to_scan), n, &shapes), Added::After);
    assert_eq!(read_by(r.graph(), in_of(n_id)), Some(out_of(t.to_scan)));
    assert_eq!(r.end_of(&t.scan), Some(&out_of(n_id)));
    assert_eq!(r.shown(), Some(&out_of(n_id)));

    // On the line: the kind it makes is the kind it reads, so it goes between.
    let t = through();
    let shapes = t.g.shapes(&Scans, Some(&file(1)));
    let mut r = Recipe::new(t.g.clone());
    let n = scan_to_scan();
    let n_id = n.id;
    assert_eq!(r.add_reading(&result(t.gauss), n, &shapes), Added::Between);
    assert_eq!(read_by(r.graph(), in_of(n_id)), Some(out_of(t.to_scan)));
    assert_eq!(read_by(r.graph(), in_of(t.to_image)), Some(out_of(n_id)));
    assert_eq!(rows(r.graph(), &result(t.gauss)), vec![t.to_scan, n_id, t.to_image, t.gauss]);
    assert!(!r.is_graph());

    // Beside the line: it makes another kind, so it reads the scan as a second reader and is shown.
    let t = through();
    let shapes = t.g.shapes(&Scans, Some(&file(1)));
    let mut r = Recipe::new(t.g.clone());
    let n = scan_to_image();
    let n_id = n.id;
    assert_eq!(r.add_reading(&result(t.gauss), n, &shapes), Added::Reader);
    assert_eq!(read_by(r.graph(), in_of(n_id)), Some(out_of(t.to_scan)));
    assert_eq!(rows(r.graph(), &result(t.gauss)), vec![t.to_scan, t.to_image, t.gauss]);
    assert_eq!(r.shown(), Some(&out_of(n_id)));
    assert!(r.is_graph());

    // Nothing along the line makes what it reads: added with no wire.
    let (g, channel, end) = listed(&[layer("gaussian")]);
    let mut r = Recipe::new(g);
    let shapes = r.graph().shapes(&Named(vec![(1, vec!["HAADF"])]), Some(&file(1)));
    let n = scan_to_image();
    let n_id = n.id;
    let wires_before = r.graph().wires().len();
    assert_eq!(r.add_reading(&end, n, &shapes), Added::Unwired);
    assert!(r.graph().node(n_id).is_some());
    assert_eq!(r.graph().wires().len(), wires_before);
    assert_eq!(read_by(r.graph(), in_of(n_id)), None);
    let _ = channel;
}

#[test]
fn a_box_with_no_main_input_added_to_read_a_line_is_wired_from_its_end_by_its_first_input_and_shown() {
    let (g, _, end) = listed(&[layer("gaussian")]);
    let mut r = Recipe::new(g);
    let shapes = r.graph().shapes(&Named(vec![(1, vec!["HAADF"])]), Some(&file(1)));
    let mix = boxed("mix");
    let mix_id = mix.id;
    assert_eq!(r.add_reading(&end, mix, &shapes), Added::Reader);
    assert_eq!(read_by(r.graph(), InRef { node: mix_id, input: "in" }), Some(end.clone()));
    assert_eq!(r.shown(), Some(&OutRef::new(mix_id, "result")));
    assert!(r.is_graph());
    // The line it was added to still ends where it did.
    assert_eq!(rows(r.graph(), &end).len(), 1);
}

#[test]
fn boxes_are_copied_with_their_wires_and_pasted_in_the_graph_or_in_another_files() {
    // A file, a Gaussian and a Median in a line, and a Gaussian from the file's other channel.
    let layers = [layer("gaussian"), layer("median")];
    let id = |i: usize| BoxId(layers[i].id);
    let (mut g, channel, end) = listed(&layers);
    let bf = OutRef::new(channel.node, "BF");
    let other = layer("gaussian");
    let other_id = BoxId(other.id);
    g.add_chain(bf.clone(), &[other]);
    let mut r = Recipe::new(g);
    r.set_end(channel.clone(), end.clone());
    let keys: Vec<String> = ["HAADF", "BF"].iter().map(|k| k.to_string()).collect();

    // Two joined boxes: both are in the copy, the file's box is not, and one wire comes in.
    let clip = r.graph().copy_of(&[id(0), id(1), channel.node]);
    assert!(!clip.is_empty());
    let before = r.graph().nodes().len();
    let made = r.paste(&clip, [500.0, 300.0], &keys);
    assert_eq!(made.len(), 2);
    assert_eq!(r.graph().nodes().len(), before + 2);
    assert!(made.iter().all(|m| ![id(0), id(1), other_id].contains(m)));
    // They read what the first two read: the channel, and the first of them.
    assert_eq!(read_by(r.graph(), image_of(made[0])), Some(channel.clone()));
    assert_eq!(read_by(r.graph(), image_of(made[1])), Some(result(made[0])));
    // The first line is as it was, and the new boxes have the same fingerprint behind them.
    assert_eq!(rows(r.graph(), &end), vec![id(0), id(1)]);
    assert_eq!(r.graph().fingerprint_of(&result(made[1])), r.graph().fingerprint_of(&end));
    // They are put with their top left at the place asked for.
    let at = |i: usize| r.graph().node(made[i]).unwrap().pos;
    assert_eq!([at(0)[0].min(at(1)[0]), at(0)[1].min(at(1)[1])], [500.0, 300.0]);
    // A box alone: it reads what the first read, so what it read is read twice.
    let one = r.graph().copy_of(&[id(1)]);
    let again = r.paste(&one, [0.0, 0.0], &keys);
    assert_eq!(read_by(r.graph(), image_of(again[0])), Some(result(id(0))));
    assert_eq!(r.graph().wires().iter().filter(|w| w.from == result(id(0))).count(), 2);

    // Another file's graph: a box that read the first file's box reads the second's own channel
    // of that name; one that read a box of the first is left with nothing wired in.
    let (g2, channel2, _) = listed(&[layer("median")]);
    let mut r2 = Recipe::new(g2);
    let clip = r.graph().copy_of(&[id(0), other_id, id(1)]);
    let made = r2.paste(&clip, [0.0, 0.0], &keys);
    assert_eq!(made.len(), 3);
    assert_eq!(read_by(r2.graph(), image_of(made[0])), Some(channel2.clone()));
    assert_eq!(read_by(r2.graph(), image_of(made[2])), Some(OutRef::new(channel2.node, "BF")));
    assert_eq!(read_by(r2.graph(), image_of(made[1])), Some(result(made[0])));
    // A channel the other file has not got is not wired.
    let mut r3 = Recipe::new(listed(&[]).0);
    let made = r3.paste(&clip, [0.0, 0.0], &["HAADF".to_string()]);
    assert!(read_by(r3.graph(), image_of(made[2])).is_none());
    // Nothing copied, nothing pasted; a file's box is never copied.
    assert!(r.paste(&r.graph().copy_of(&[channel.node]).clone(), [0.0, 0.0], &keys).is_empty());
    assert!(r.paste(&r.graph().copy_of(&[]).clone(), [0.0, 0.0], &keys).is_empty());
}

/// Files that each give a 4D scan (scan size, pattern size) and a spectrum image (energy offset and
/// channels, 1 eV a channel), by key.
struct ScanFiles(Vec<(u64, [usize; 2], f64, usize)>);

impl Files for ScanFiles {
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)> {
        let Some(f) = self.0.iter().find(|f| f.0 == file.key) else { return Vec::new() };
        let energy = crate::spectrum::EnergyAxis { offset: f.2, dispersion: 1.0, unit: "eV".into(), channels: f.3, calibrated: true };
        vec![
            (OutputDef { key: "4D scan".into(), name: "4D scan".into(), kind: DataKind::FourD }, Shape::FourD { scan: [8, 8], det: f.1, scan_step: None, det_step: None, convergence: None, kv: None, quad: false }),
            (OutputDef { key: "EELS core-loss".into(), name: "EELS core-loss".into(), kind: DataKind::SpectrumImage }, Shape::SpectrumImage { nx: 8, ny: 8, energy, step: None }),
        ]
    }
    fn image(&self, _: &FileId, _: &str, _: usize) -> Result<Plane, String> {
        Err("no pixels".into())
    }
}

/// A file box with `def` reading its output `key`, optionally through 4D filters set to `bin`
/// (0 off, 1 is 2 x 2): the recipe and the box.
fn read_from_file(def: &str, key: &str, kind: DataKind, v: Params, bin: Option<usize>) -> (Recipe, BoxId) {
    let (mut g, file_box) = Graph::of_file(FileSpec::Follow);
    let mut from = OutRef::new(file_box, key);
    if let Some(bin) = bin {
        let mut prepare = boxed("prepare");
        if let What::Box(d) = &prepare.what {
            let at = d.params(&[]).iter().position(|p| p.label == "Bin").unwrap();
            prepare.v[at] = Value::Choice(bin);
        }
        let id = prepare.id;
        g.add(prepare);
        g.connect(from, kind, InRef { node: id, input: "scan" }).unwrap();
        from = OutRef::new(id, "scan");
    }
    let mut node = boxed(def);
    node.v = v;
    let id = node.id;
    let input = match &node.what {
        What::Box(d) => d.inputs().first().unwrap().key,
        _ => unreachable!(),
    };
    g.add(node);
    g.connect(from, kind, InRef { node: id, input }).unwrap();
    (Recipe::new(g), id)
}

fn carried_to(r: &Recipe, files: &ScanFiles) -> Carried {
    let mut r = r.clone();
    assert!(r.refit(files, Some(&file(1))).is_empty());
    let old = r.graph().shapes(files, Some(&file(1)));
    r.carried(files, Some(&file(2)), &old, &Default::default())
}

fn box_of(c: &Carried, name: &str) -> BoxId {
    c.recipe.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == name)).unwrap().id
}

#[test]
fn a_detector_carried_to_another_scan_is_kept_where_it_fits_and_is_sum_where_it_does_not() {
    // A disc of radius 4 at (8, 8), drawn on 16 x 16 patterns.
    let disc = vec![Value::Choice(5), Value::Weights(vec![8.0, 8.0, 4.0])];
    let (r, _) = read_from_file("virtual_detector", "4D scan", DataKind::FourD, disc.clone(), None);
    let same = carried_to(&r, &ScanFiles(vec![(1, [16, 16], 0.0, 100), (2, [32, 32], 0.0, 100)]));
    assert_eq!(settings(&same.recipe, box_of(&same, "virtual_detector")), disc);
    let small = carried_to(&r, &ScanFiles(vec![(1, [16, 16], 0.0, 100), (2, [6, 6], 0.0, 100)]));
    assert_eq!(settings(&small.recipe, box_of(&small, "virtual_detector"))[0], Value::Choice(0));
    // A preset stays a preset.
    let (bf, _) = read_from_file("virtual_detector", "4D scan", DataKind::FourD, vec![Value::Choice(1), Value::Weights(Vec::new())], None);
    let c = carried_to(&bf, &ScanFiles(vec![(1, [16, 16], 0.0, 100), (2, [6, 6], 0.0, 100)]));
    assert_eq!(settings(&c.recipe, box_of(&c, "virtual_detector"))[0], Value::Choice(1));
}

#[test]
fn a_detector_after_binning_is_compared_with_the_full_size_patterns() {
    // Drawn on full-size 16 x 16 patterns; binned 2 x 2 they are 8 x 8, and the disc still fits.
    let disc = vec![Value::Choice(5), Value::Weights(vec![8.0, 8.0, 4.0])];
    let (r, _) = read_from_file("virtual_detector", "4D scan", DataKind::FourD, disc.clone(), Some(1));
    let c = carried_to(&r, &ScanFiles(vec![(1, [16, 16], 0.0, 100), (2, [16, 16], 0.0, 100)]));
    assert_eq!(settings(&c.recipe, box_of(&c, "virtual_detector")), disc, "kept: it lies inside the full-size patterns");
    let c = carried_to(&r, &ScanFiles(vec![(1, [16, 16], 0.0, 100), (2, [8, 8], 0.0, 100)]));
    assert_eq!(settings(&c.recipe, box_of(&c, "virtual_detector"))[0], Value::Choice(0), "Sum: patterns of 8 x 8 binned are 4 x 4");
}

#[test]
fn an_energy_window_carried_to_a_spectrum_image_is_kept_in_ev_where_it_lies_inside_and_is_auto_where_it_does_not() {
    let (r, _) = read_from_file("energy_window", "EELS core-loss", DataKind::SpectrumImage, vec![Value::Num(450.0), Value::Num(480.0)], None);
    let inside = carried_to(&r, &ScanFiles(vec![(1, [16, 16], 400.0, 200), (2, [16, 16], 420.0, 200)]));
    let v = settings(&inside.recipe, box_of(&inside, "energy_window"));
    assert_eq!((v[0].num(), v[1].num()), (450.0, 480.0));
    let outside = carried_to(&r, &ScanFiles(vec![(1, [16, 16], 400.0, 200), (2, [16, 16], 0.0, 100)]));
    let v = settings(&outside.recipe, box_of(&outside, "energy_window"));
    assert!(v[0].num().is_nan() && v[1].num().is_nan());
    let mut ranged = boxed("spectrum_pca").v;
    (ranged[3], ranged[4], ranged[5]) = (Value::Choice(1), Value::Num(450.0), Value::Num(480.0));
    let (pca, _) = read_from_file("spectrum_pca", "EELS core-loss", DataKind::SpectrumImage, ranged, None);
    let kept = carried_to(&pca, &ScanFiles(vec![(1, [16, 16], 400.0, 200), (2, [16, 16], 420.0, 200)]));
    assert_eq!(settings(&kept.recipe, box_of(&kept, "spectrum_pca"))[4].num(), 450.0);
    let c = carried_to(&pca, &ScanFiles(vec![(1, [16, 16], 400.0, 200), (2, [16, 16], 0.0, 100)]));
    assert!(settings(&c.recipe, box_of(&c, "spectrum_pca"))[4].num().is_nan());
}

#[test]
fn a_box_given_another_definition_keeps_its_place_wires_and_settings_that_fit() {
    use crate::n2v::filter::{Model, Noise2Void};
    let plain = Noise2Void::default();
    let deco = Noise2Void::with(Model::new("m".into(), Vec::new(), serde_json::json!({ "settings": { "deco": true } })));
    let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[Layer::new(Arc::new(plain), &info())]);
    let mut r = Recipe::new(g);
    let id = r.graph().node(end.node).unwrap().id;
    let before = r.graph().nodes().len();
    r.edit(|g| {
        g.set_pos(id, [12.0, 34.0]);
        g.set_label(id, "mine".into());
        let mut v = g.node(id).unwrap().v.clone();
        v[0] = Value::Choice(1);
        g.set(id, v);
    });
    let wires = r.graph().wires().len();
    let stamp = r.stamp();
    r.set_def(id, Arc::new(FilterBox(Arc::new(deco))));
    assert_ne!(r.stamp(), stamp);
    let n = r.graph().node(id).unwrap();
    assert_eq!((r.graph().nodes().len(), r.graph().wires().len()), (before, wires));
    assert_eq!((n.pos, n.label.as_str(), n.on), ([12.0, 34.0], "mine", true));
    // Average flips kept, Output added at Denoised.
    assert_eq!(n.v, vec![Value::Choice(1), Value::Choice(0)]);
    r.set_def(id, Arc::new(FilterBox(Arc::new(Noise2Void::default()))));
    assert_eq!(r.graph().node(id).unwrap().v, vec![Value::Choice(1)]);
}
