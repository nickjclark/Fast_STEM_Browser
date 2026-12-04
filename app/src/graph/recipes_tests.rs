use super::*;
use fsb_engine::graph::{FilterBox, InRef};
use fsb_engine::lattice::LatticeKind;
use fsb_engine::filters::{ImageInfo, bragg};

fn panel() -> LayerPanel {
    LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default())
}

/// Puts `layers` in the place of a channel's whole list, keeping how open each box was.
fn replace_list(p: &mut LayerPanel, k: (u64, usize), layers: Vec<Layer>) {
    p.change_list(k, |r, channel, _| {
        let Some(end) = r.end_of(channel) else { return };
        let sizes: Vec<(BoxId, u8)> = r.graph().route(end).rows.iter().filter_map(|row| Some((row.node, r.graph().node(row.node)?.size))).collect();
        for row in r.graph().route(end).rows {
            r.remove(row.node);
        }
        let end = r.edit(|g| g.add_chain(channel.clone(), &layers));
        r.arrange(|g| sizes.iter().for_each(|(id, size)| g.set_size(*id, *size)));
        r.set_end(channel.clone(), end);
    });
}

fn layer(p: &LayerPanel, id: &str) -> Layer {
    let info = ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() };
    Layer::new(p.reg.get(id).unwrap(), &info)
}

/// A layer with the setting labelled `label` set.
fn layer_with(p: &LayerPanel, id: &str, label: &str, value: Value) -> Layer {
    let mut l = layer(p, id);
    let at = setting(&l, label);
    l.params[at] = value;
    l
}

fn setting(l: &Layer, label: &str) -> usize {
    l.filter.params(&ImageInfo::default()).iter().position(|d| d.label == label).unwrap()
}

/// Everything a list says: each row's number, filter, settings, and whether it is on.
fn said(layers: &[Layer]) -> Vec<(u64, &'static str, String, bool)> {
    layers.iter().map(|l| (l.id, l.filter.id(), format!("{:?}", l.params), l.on)).collect()
}

/// The channel's list is `want`, and its boxes are wired as that list's would be.
fn check(p: &LayerPanel, k: (u64, usize), want: &[Layer], after: &str) {
    assert_eq!(said(&p.as_layers(k)), said(want), "{after}");
    let r = &p.recipes[&k.0];
    let channel = p.channel_out(k).unwrap();
    let (mut g, file) = Graph::of_file(FileSpec::Follow);
    let end = g.add_chain(OutRef::new(file, &channel.output), want);
    assert_eq!(r.graph().fingerprint_of(r.end_of(&channel).unwrap()), g.fingerprint_of(&end), "{after}: the wires");
}

/// What a row's second input is wired to: the box's number, or 0 for the file's.
fn second_from(p: &LayerPanel, k: (u64, usize), id: u64) -> Option<u64> {
    let r = &p.recipes[&k.0];
    let file = file_box(r).unwrap();
    r.graph().wires_into(InRef { node: BoxId(id), input: FilterBox::SECOND }).first().map(|w| if w.from.node == file { 0 } else { w.from.node.0 })
}

/// Gaussian, Median, a Blend with Gaussian's result, Flatten switched off, a Mask applied to
/// the original, a Patch-PCA with its patches from Median's result, a Blend with its own input.
fn seven(p: &LayerPanel) -> Vec<Layer> {
    let mut flatten = layer(p, "flatten");
    flatten.on = false;
    let mut mask = layer_with(p, "mask", "Apply to", Value::Choice(0));
    let strength = setting(&mask, "Strength");
    mask.params[strength] = Value::Num(0.25);
    let mut gaussian = layer(p, "gaussian");
    gaussian.params[0] = Value::Num(3.0);
    vec![
        gaussian,
        layer(p, "median"),
        layer_with(p, "blend", "With", Value::Choice(1)),
        flatten,
        mask,
        layer_with(p, "patch_pca", "Patches from", Value::Choice(2)),
        layer_with(p, "blend", "With", Value::Choice(9)),
    ]
}

#[test]
fn a_list_read_back_from_the_graph_is_the_list_put_in() {
    let mut p = panel();
    let k = (1, 0);
    assert!(!p.has_list(k) && p.rows(k).is_empty());
    let layers = seven(&p);
    replace_list(&mut p, k, layers.clone());
    check(&p, k, &layers, "put in whole");
    // Each "With" is a wire: to Gaussian's box, to the file's, to Median's, and none.
    let from: Vec<Option<u64>> = [2, 4, 5, 6].iter().map(|i| second_from(&p, k, layers[*i].id)).collect();
    assert_eq!(from, [Some(layers[0].id), Some(0), Some(layers[1].id), None]);
    // Put in a row at a time, it is the same list.
    let mut q = panel();
    for l in &layers {
        assert_eq!(q.add_row(k, l.clone()), l.id);
    }
    check(&q, k, &layers, "put in row by row");
    // The rows are the boxes, in order, each with where its wire comes from.
    let rows = p.rows(k);
    assert_eq!(rows.iter().map(|r| r.id).collect::<Vec<_>>(), layers.iter().map(|l| l.id).collect::<Vec<_>>());
    assert_eq!(rows[2].with, Some(OutRef::new(BoxId(layers[0].id), FilterBox::RESULT)));
    assert_eq!(rows[6].with, None);
}

/// What every output of the file's graph will be: each an image of 64 by 48.
fn shapes_of(p: &LayerPanel, k: (u64, usize)) -> Vec<(OutRef, fsb_engine::graph::OutputDef, fsb_engine::graph::Shape)> {
    use fsb_engine::graph::{OutputDef, Shape, Values};
    let info = ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() };
    let image = || Shape::Image { info: info.clone(), frames: 1, values: Values::counts() };
    let channel = p.channel_out(k).unwrap();
    let mut shapes = vec![(channel.clone(), OutputDef { key: channel.output.clone(), name: "Channel".into(), kind: DataKind::Image }, image())];
    for n in p.recipes[&k.0].graph().nodes() {
        if let What::Box(def) = &n.what {
            for o in def.outputs(&n.v, &vec![Vec::new(); def.inputs().len()]) {
                shapes.push((OutRef { node: n.id, output: o.key.clone() }, o, image()));
            }
        }
    }
    shapes
}

#[test]
fn a_box_added_goes_at_the_end_of_the_selected_boxs_line_and_one_that_joins_is_wired_from_it() {
    use fsb_engine::graph::{Added, Boxes};
    let mut p = panel();
    let k = (1, 0);
    let (gaussian, median) = (layer(&p, "gaussian"), layer(&p, "median"));
    let (gaussian_id, median_id) = (gaussian.id, median.id);
    p.add_row(k, gaussian);
    p.add_row(k, median);
    // A lower row selected: the new box still goes at the end of the line, and is selected.
    p.set_selection(vec![gaussian_id]);
    let sobel = Arc::new(FilterBox(p.reg.get("sobel").unwrap()));
    let shapes = shapes_of(&p, k);
    let (sobel_id, added) = p.add_box_on_line(k, sobel, &shapes).unwrap();
    assert_eq!(added, Added::After);
    assert_eq!(p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>(), [gaussian_id, median_id, sobel_id.0]);
    assert_eq!(p.selection(), [sobel_id.0]);
    assert!(!p.is_graph(k.0));
    // Its settings are the defaults for the image it reads.
    let want: Params = p.reg.get("sobel").unwrap().params(&ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() }).into_iter().map(|d| d.default).collect();
    assert_eq!(format!("{:?}", p.rows(k)[2].params), format!("{want:?}"));
    // A box with no main input is wired from the end of the line by its first input, and the file is a graph.
    let mix = Boxes::builtin().get("mix").unwrap();
    let shapes = shapes_of(&p, k);
    let (mix_id, added) = p.add_box_on_line(k, mix, &shapes).unwrap();
    assert_eq!(added, Added::Reader);
    let g = p.recipes[&k.0].graph();
    let fed: Vec<OutRef> = g.wires_into(InRef { node: mix_id, input: "in" }).iter().map(|w| w.from.clone()).collect();
    assert_eq!(fed, [OutRef::new(sobel_id, FilterBox::RESULT)]);
    assert!(p.is_graph(k.0));
    assert_eq!(p.selection(), [mix_id.0]);
}

#[test]
fn a_noise2void_box_given_a_model_keeps_its_place_wires_and_settings_and_a_deconvolving_one_has_an_output() {
    use fsb_engine::n2v::filter::{Model, Noise2Void};
    let mut p = panel();
    let k = (1, 0);
    let ls = vec![layer(&p, "gaussian"), layer(&p, "noise2void"), layer(&p, "median")];
    replace_list(&mut p, k, ls);
    let id = p.as_layers(k)[1].id;
    p.move_box(1, id, [30.0, 40.0]);
    let flips = Value::Choice(1);
    p.set_param(k, id, 0, flips.clone());
    let wires = p.recipe(1).unwrap().graph().wires().len();
    let ids_before: Vec<u64> = p.as_layers(k).iter().map(|l| l.id).collect();
    let model = |deco: bool| Model::new("m".into(), Vec::new(), serde_json::json!({"settings": {"deco": deco}, "steps_done": 3 + deco as u64}));
    let (stamp, boxes) = (p.recipe(1).unwrap().stamp(), p.recipe(1).unwrap().graph().nodes().len());
    p.set_box_def(1, id, Arc::new(FilterBox(Arc::new(Noise2Void::with(model(true))))), &[]);
    let r = p.recipe(1).unwrap();
    assert_ne!(r.stamp(), stamp);
    let n = r.graph().node(BoxId(id)).unwrap();
    assert_eq!((n.pos, r.graph().wires().len(), r.graph().nodes().len()), ([30.0, 40.0], wires, boxes));
    assert_eq!(n.v, vec![flips.clone(), Value::Choice(0)]);
    assert_eq!(p.as_layers(k).iter().map(|l| l.id).collect::<Vec<_>>(), ids_before);
    assert_eq!(p.as_layers(k)[1].filter.model().unwrap().steps_done(), 4);
    // A plain model drops Output; the view's flips and output can go with a model.
    p.set_box_def(1, id, Arc::new(FilterBox(Arc::new(Noise2Void::with(model(false))))), &[(0, Value::Choice(0)), (1, Value::Choice(1))]);
    assert_eq!(p.recipe(1).unwrap().graph().node(BoxId(id)).unwrap().v, vec![Value::Choice(0)]);
    p.set_box_def(1, id, Arc::new(FilterBox(Arc::new(Noise2Void::with(model(true))))), &[(1, Value::Choice(1))]);
    assert_eq!(p.recipe(1).unwrap().graph().node(BoxId(id)).unwrap().v, vec![Value::Choice(0), Value::Choice(1)]);
    // A box that is not there, or a file that is not: nothing happens.
    let stamp = p.recipe(1).unwrap().stamp();
    p.set_box_def(1, 999, Arc::new(FilterBox(Arc::new(Noise2Void::default()))), &[]);
    p.set_box_def(2, id, Arc::new(FilterBox(Arc::new(Noise2Void::default()))), &[]);
    assert_eq!(p.recipe(1).unwrap().stamp(), stamp);
}

#[test]
fn a_line_put_back_keeps_its_boxes_numbers_and_every_boxs_place() {
    let mut p = panel();
    let (a, b) = ((1, 0), (1, 1));
    let first = vec![layer(&p, "gaussian"), layer(&p, "median")];
    replace_list(&mut p, a, first.clone());
    let ls = vec![layer(&p, "gaussian")];
    replace_list(&mut p, b, ls);
    for (i, id) in p.places(1).iter().map(|(id, _)| *id).collect::<Vec<_>>().into_iter().enumerate() {
        p.move_box(1, id, [10.0 * i as f32, 7.0]);
    }
    let mut placed = p.places(1);
    placed.sort_by_key(|(id, _)| *id);
    // The line is set again: its boxes keep their numbers, and every place comes back.
    replace_list(&mut p, a, first.clone());
    assert_eq!(p.as_layers(a).iter().map(|l| l.id).collect::<Vec<_>>(), first.iter().map(|l| l.id).collect::<Vec<_>>());
    p.set_places(1, &placed);
    let mut back = p.places(1);
    back.sort_by_key(|(id, _)| *id);
    assert_eq!(back, placed);
}

#[test]
fn a_with_stays_on_its_box_when_rows_move_switch_off_or_go() {
    let mut p = panel();
    let k = (7, 0);
    let layers = seven(&p);
    replace_list(&mut p, k, layers.clone());
    let ids: Vec<u64> = layers.iter().map(|l| l.id).collect();
    let (gaussian, median, blend, pca) = (ids[0], ids[1], ids[2], ids[5]);
    // A lower row switched off, a row put in below, rows moved: each wire stays where it was.
    p.switch_row(k, gaussian, false);
    let sobel = layer(&p, "sobel");
    p.insert_row(k, sobel.clone(), 1);
    p.move_row(k, median, 0);
    assert_eq!((second_from(&p, k, blend), second_from(&p, k, pca)), (Some(gaussian), Some(median)));
    // Moved below the row it reads, a "With" would read from above: its wire goes.
    p.move_row(k, blend, 0);
    assert_eq!(second_from(&p, k, blend), None);
    // A row removed takes the wires from it with it; the others stay.
    p.remove_row(k, median);
    assert_eq!(second_from(&p, k, pca), None);
    assert!(p.rows(k).iter().all(|r| r.id != median));
    // Chosen in the list: a wire from that row, or none for the row's own input.
    let choices = p.with_choices(k, pca);
    let after_sobel = choices.iter().find(|c| c.1.node == BoxId(sobel.id)).unwrap().1.clone();
    p.set_with(k, pca, Some(after_sobel));
    assert_eq!(second_from(&p, k, pca), Some(sobel.id));
    p.set_with(k, pca, None);
    assert_eq!(second_from(&p, k, pca), None);
}

#[test]
fn a_strain_row_leaves_by_the_map_chosen_and_an_old_row_by_the_default() {
    let mut p = panel();
    let k = (3, 0);
    let ls = vec![layer(&p, "gpa"), layer(&p, "median")];
    replace_list(&mut p, k, ls);
    let strain_id = p.rows(k)[0].id;
    let next = BoxId(p.rows(k)[1].id);
    let wired = |p: &LayerPanel| {
        let g = p.recipes[&k.0].graph();
        g.wires_into(g.main_in(next).unwrap())[0].from.clone()
    };
    assert_eq!(wired(&p), OutRef::new(BoxId(strain_id), "exx"));
    for (choice, key) in [(4, "exy"), (5, "rotation"), (4, "exy")] {
        p.set_param(k, strain_id, 0, Value::Choice(choice));
        assert_eq!(wired(&p), OutRef::new(BoxId(strain_id), key));
    }
    // A wire from `result`, as a Strain row had before it had eight outputs, is read as leaving by the map chosen.
    let old = OutRef::new(BoxId(strain_id), FilterBox::RESULT);
    p.recipes.get_mut(&k.0).unwrap().edit(|g| {
        drop(g.connect(old.clone(), DataKind::Image, g.main_in(next).unwrap()));
    });
    assert_eq!(wired(&p), old);
    let end = p.recipes[&k.0].ends()[0].out.clone();
    let leaves: Vec<String> = p.recipes[&k.0].graph().route(&end).rows.iter().map(|r| r.leaves_by.clone()).collect();
    assert_eq!(leaves[0], "exy");
    // The next change of settings puts the wire right.
    p.set_param(k, strain_id, 0, Value::Choice(3));
    assert_eq!(wired(&p), OutRef::new(BoxId(strain_id), "eyy"));
}

#[test]
fn a_row_with_a_choice_of_outputs_leaves_by_the_one_chosen() {
    let mut p = panel();
    let k = (3, 0);
    let ls = vec![layer(&p, "gaussian"), layer(&p, "median")];
    replace_list(&mut p, k, ls);
    let mut lattice = layer(&p, "bragg");
    lattice.params[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true)]);
    let bragg_id = lattice.id;
    p.insert_row(k, lattice, 1);
    let next = BoxId(p.rows(k)[2].id);
    for (output, key) in [(bragg::OUTPUT_REST, "rest"), (0, FilterBox::RESULT)] {
        p.set_param(k, bragg_id, bragg::OUTPUT, Value::Choice(output));
        let g = p.recipes[&k.0].graph();
        assert_eq!(g.wires_into(g.main_in(next).unwrap())[0].from, OutRef::new(BoxId(bragg_id), key));
    }
    p.move_row(k, bragg_id, 99);
    p.set_param(k, bragg_id, bragg::OUTPUT, Value::Choice(bragg::OUTPUT_REST));
    assert_eq!(p.recipes[&k.0].ends()[0].out, OutRef::new(BoxId(bragg_id), "rest"));
    // Cleared, the channel still has a list, an empty one; nothing but the file's box is left.
    p.clear_rows(k);
    assert!(p.has_list(k) && p.rows(k).is_empty());
    assert_eq!((p.recipes[&k.0].graph().nodes().len(), p.recipes[&k.0].graph().wires().len()), (1, 0));
}

#[test]
fn two_channels_of_a_file_keep_separate_lists_in_one_recipe() {
    let mut p = panel();
    p.know_channels(1, &["HAADF".to_string(), "BF".to_string(), "BF".to_string()]);
    let (a, b) = (seven(&p), vec![layer(&p, "sobel"), layer_with(&p, "blend", "With", Value::Choice(0))]);
    replace_list(&mut p, (1, 0), a.clone());
    for l in &b {
        p.add_row((1, 2), l.clone());
    }
    p.add_row((2, 0), layer(&p, "median"));
    check(&p, (1, 0), &a, "the first channel");
    check(&p, (1, 2), &b, "the third channel");
    assert!(!p.has_list((1, 1)), "a channel with no filters has no list");
    // One recipe for the file, with one file box; a channel's key is its name.
    assert_eq!(p.recipes.len(), 2);
    let r = &p.recipes[&1];
    assert_eq!(r.graph().nodes().iter().filter(|n| matches!(n.what, What::File(FileSpec::Follow))).count(), 1);
    assert_eq!(r.graph().nodes().len(), 1 + a.len() + b.len());
    let keys: Vec<&str> = r.ends().iter().map(|e| e.channel.output.as_str()).collect();
    assert_eq!(keys, ["HAADF", "BF 2"]);
    // A change to one channel's list leaves the other's as it was.
    p.remove_row((1, 2), b[0].id);
    p.switch_row((1, 0), a[6].id, false);
    let mut a2 = a.clone();
    a2[6].on = false;
    check(&p, (1, 0), &a2, "the first channel, changed");
    assert_eq!(said(&p.as_layers((1, 2))), said(&b[1..]), "the third channel, a row gone");
    // Its Blend still reads the original, by a wire, now that the original is its input too.
    assert_eq!(second_from(&p, (1, 2), b[1].id), Some(0));
    // A row is removed only from the list it is in.
    p.remove_row((1, 2), a[0].id);
    check(&p, (1, 0), &a2, "the first channel, after a row of it was asked of the third");
    // The keys given stay when the file is seen again with other names.
    p.know_channels(1, &["DF4".to_string()]);
    check(&p, (1, 0), &a2, "the first channel, the file seen again");
    // A file never seen has its channels keyed by their place.
    assert_eq!(p.recipes[&2].ends()[0].channel.output, "Channel 1");
}

/// Two channels of file 1 joined by a Maths box, then Gaussian, Bin and Median after it, with
/// the image on screen the file's first channel.
struct Joined {
    p: LayerPanel,
    maths: OutRef,
    gaussian: u64,
    bin: u64,
    median: u64,
}

impl Joined {
    fn new() -> Joined {
        use crate::graph::asking::Source;
        use fsb_engine::graph::Maths;
        use fsb_engine::filters::Plane;
        let mut p = panel();
        let names = ["HAADF".to_string(), "BF".to_string()];
        p.know_channels(1, &names);
        p.begin_list((1, 0));
        p.begin_list((1, 1));
        let info = ImageInfo { w: 8, h: 6, scale: Some(0.1), unit: "nm".into(), channels: names.to_vec(), ..Default::default() };
        let data: Vec<f32> = (0..48).map(|v| v as f32).collect();
        p.source = Some(Arc::new(Source { id: (1, 0, 0), version: 0, info, plane: Plane::new(8, 6, data), path: Default::default(), frames: 1 }));
        let r = p.recipes.get_mut(&1).unwrap();
        let file = file_box(r).unwrap();
        let maths = Node::new(What::Box(Arc::new(Maths)), vec![Value::Choice(0)]);
        let maths_id = maths.id;
        r.edit(|g| {
            g.add(maths);
            g.connect(OutRef::new(file, "HAADF"), DataKind::Image, InRef { node: maths_id, input: Maths::A }).unwrap();
            g.connect(OutRef::new(file, "BF"), DataKind::Image, InRef { node: maths_id, input: Maths::B }).unwrap();
        });
        let maths = OutRef::new(maths_id, Maths::RESULT);
        let layers = [layer(&p, "gaussian"), layer(&p, "bin"), layer(&p, "median")];
        let ids = [layers[0].id, layers[1].id, layers[2].id];
        let r = p.recipes.get_mut(&1).unwrap();
        r.edit(|g| g.add_chain(maths.clone(), &layers));
        Joined { p, maths, gaussian: ids[0], bin: ids[1], median: ids[2] }
    }

    fn out(&self, id: u64) -> OutRef {
        OutRef::new(BoxId(id), FilterBox::RESULT)
    }
}

/// File 1 with these channels, as a window sees it, and the image left of it.
fn two_channel_file(p: &mut LayerPanel, names: &[&str]) -> ImageInfo {
    let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
    p.know_channels(1, &names);
    ImageInfo { w: 8, h: 6, scale: Some(0.1), unit: "nm".into(), channels: names, ..Default::default() }
}

/// What the file's Mix box is wired to, by channel name.
fn mix_sources(p: &LayerPanel, file: u64) -> Vec<String> {
    let g = p.recipe(file).unwrap().graph();
    let mix = g.nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_none() && d.inputs().iter().any(|i| i.key == fsb_engine::graph::Mix::IN))).unwrap().id;
    g.wires_into(InRef { node: mix, input: fsb_engine::graph::Mix::IN }).iter().map(|w| w.from.output.clone()).collect()
}

#[test]
fn a_carried_mix_follows_the_channel_names_and_a_box_that_cannot_run_is_switched_off_and_listed() {
    use fsb_engine::graph::Mix;
    let mut p = panel();
    let from_info = two_channel_file(&mut p, &["HAADF", "BF"]);
    p.begin_list((1, 0));
    let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(0)]);
    let mix_id = mix.id;
    let channel_mix = layer(&p, "channel_mix");
    let cm = channel_mix.id;
    p.recipes.get_mut(&1).unwrap().edit(|g| {
        let file = g.nodes().iter().find(|n| matches!(n.what, What::File(_))).unwrap().id;
        g.add(mix);
        for key in ["HAADF", "BF"] {
            g.connect(OutRef::new(file, key), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
        }
        g.add_chain(OutRef::new(file, "HAADF"), &[channel_mix]);
    });
    assert_eq!(mix_sources(&p, 1), ["HAADF", "BF"]);
    let to = |key: u64| FileId { key, path: PathBuf::new(), version: 0 };
    // The same channels in the other order: the wires follow the names.
    p.know_channels(2, &["BF".to_string(), "HAADF".to_string()]);
    let info = ImageInfo { channels: vec!["BF".into(), "HAADF".into()], ..from_info.clone() };
    let (print, off, slow) = p.carry_graph(1, &from_info, &to(2), &info, 1, &HashSet::new()).unwrap();
    assert!(off.is_empty() && slow.is_empty());
    assert_eq!(print, p.recipe(2).unwrap().fingerprint());
    assert_eq!(mix_sources(&p, 2), ["HAADF", "BF"], "the same names, not the same places");
    assert!(p.is_graph(2));
    // The file left is as it was.
    assert_eq!(mix_sources(&p, 1), ["HAADF", "BF"]);
    // A file with one channel can't run Channel mix: that box is off and listed.
    p.know_channels(3, &["HAADF".to_string()]);
    let one = ImageInfo { channels: vec!["HAADF".into()], ..from_info.clone() };
    let (_, off, _) = p.carry_graph(1, &from_info, &to(3), &one, 1, &HashSet::new()).unwrap();
    assert_eq!(off.len(), 1);
    let carried = p.recipe(3).unwrap().graph().nodes().iter().find(|n| n.id == off[0]).unwrap();
    assert!(!carried.on);
    assert!(matches!(&carried.what, What::Box(d) if d.as_filter().is_some_and(|f| f.id() == "channel_mix")));
    assert!(p.recipe(1).unwrap().graph().node(BoxId(cm)).unwrap().on, "the file left keeps it on");
    // Carried again to a file that can run it, the box parked comes back on.
    p.know_channels(4, &["HAADF".to_string(), "BF".to_string()]);
    let two = ImageInfo { channels: vec!["HAADF".into(), "BF".into()], ..from_info.clone() };
    let (_, off4, _) = p.carry_graph(3, &one, &to(4), &two, 1, &off.iter().copied().collect()).unwrap();
    assert!(off4.is_empty());
    assert!(p.recipe(4).unwrap().graph().nodes().iter().filter(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_some())).all(|n| n.on));
    // Nothing to carry from a file with no recipe.
    assert!(p.carry_graph(99, &from_info, &to(5), &info, 1, &HashSet::new()).is_none());
}

#[test]
fn each_channel_wired_on_the_canvas_has_a_branch_of_its_own_and_a_mix_joins_them() {
    use fsb_engine::graph::Mix;
    let mut p = panel();
    two_channel_file(&mut p, &["HAADF", "BF"]);
    p.begin_list((1, 0));
    let r = p.recipes.get_mut(&1).unwrap();
    assert!(r.end_of(&OutRef::new(file_box(r).unwrap(), "BF")).is_none(), "the channel on screen has an end, the other has none yet");
    let (gaussian, median) = (layer(&p, "gaussian"), layer(&p, "median"));
    let (gaussian_id, median_id) = (gaussian.id, median.id);
    let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(0)]);
    let mix_id = mix.id;
    let r = p.recipes.get_mut(&1).unwrap();
    let file = file_box(r).unwrap();
    r.edit(|g| {
        g.add_chain(OutRef::new(file, "HAADF"), &[gaussian]);
        g.add_chain(OutRef::new(file, "BF"), &[median]);
        g.add(mix);
        g.connect(OutRef::new(BoxId(gaussian_id), FilterBox::RESULT), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
        g.connect(OutRef::new(BoxId(median_id), FilterBox::RESULT), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
    });
    r.settle_ends();
    // Each channel's list goes through its own box, and the other channel's box is not in it.
    let rows = |ch: &str| r.graph().route(r.end_of(&OutRef::new(file, ch)).expect("an end")).rows.iter().map(|x| x.node.0).collect::<Vec<u64>>();
    assert!(rows("HAADF").contains(&gaussian_id) && !rows("HAADF").contains(&median_id));
    assert!(rows("BF").contains(&median_id) && !rows("BF").contains(&gaussian_id));
    let before: Vec<(OutRef, OutRef)> = r.ends().iter().map(|e| (e.channel.clone(), e.out.clone())).collect();
    r.settle_ends();
    assert_eq!(r.ends().iter().map(|e| (e.channel.clone(), e.out.clone())).collect::<Vec<_>>(), before, "settling again changes nothing");
    // The channel numbers are the picker's: the keys never change.
    assert_eq!(p.channel_keys(1), ["HAADF", "BF"]);
}

#[test]
fn what_is_wired_into_a_box_is_its_own_image_and_not_the_files() {
    use crate::graph::feed::Feed;
    use fsb_engine::task::Stop;
    let mut j = Joined::new();
    // The Median reads the Bin's result, which is smaller than the file's image.
    let Feed::Wired(binned) = j.p.feed_of(1, BoxId(j.median)) else { panic!("not wired to a box") };
    assert!(binned.info.w < 8 && binned.info.h <= 6);
    // The Bin reads the Gaussian's result, at the file's size.
    let Feed::Wired(w) = j.p.feed_of(1, BoxId(j.bin)) else { panic!("not wired to a box") };
    assert_eq!((w.info.w, w.info.h, w.frames), (8, 6, 1));
    assert_ne!(binned.name, w.name);
    // A chain from the file's channel on screen: the box after the first reads the first's result, whose pixels come out.
    let layers = [layer(&j.p, "gaussian"), layer(&j.p, "bin"), layer(&j.p, "median")];
    let ids = [layers[0].id, layers[1].id, layers[2].id];
    let r = j.p.recipes.get_mut(&1).unwrap();
    let file = file_box(r).unwrap();
    r.edit(|g| g.add_chain(OutRef::new(file, "HAADF"), &layers));
    let Feed::Wired(after_gaussian) = j.p.feed_of(1, BoxId(ids[1])) else { panic!("not wired to a box") };
    assert_eq!(after_gaussian.frame(0, &Stop::never()).unwrap().len(), 48);
    let Feed::Wired(after_bin) = j.p.feed_of(1, BoxId(ids[2])) else { panic!("not wired to a box") };
    assert_eq!(after_bin.frame(0, &Stop::never()).unwrap().len(), after_bin.info.w * after_bin.info.h);
    assert!(after_bin.info.w < 8);
    // A box wired to the file's channel on screen takes the file's own image.
    assert!(matches!(j.p.feed_of(1, BoxId(ids[0])), Feed::Own));
    // Another file's box, or one that is not there: nothing.
    assert!(matches!(j.p.feed_of(2, BoxId(ids[0])), Feed::Nothing));
    assert!(matches!(j.p.feed_of(1, BoxId(u64::MAX)), Feed::Nothing));
}

#[test]
fn the_list_on_screen_is_the_line_that_leads_to_the_box_looked_at() {
    let mut j = Joined::new();
    let k = (1, 0);
    // Nothing looked at: the channel's own list, which is empty.
    assert!(j.p.has_list(k) && j.p.rows(k).is_empty());
    j.p.look_at(1, Some(j.out(j.median)));
    let rows: Vec<u64> = j.p.rows(k).iter().map(|r| r.id).collect();
    assert_eq!(rows, [j.gaussian, j.bin, j.median]);
    // The line starts at the Maths output, then each switched-on row's output.
    assert_eq!(j.p.points(k).unwrap(), vec![j.maths.clone(), j.out(j.gaussian), j.out(j.bin), j.out(j.median)]);
    assert_eq!(j.p.selected_one(), Some(j.median));
    // A row switched off has no place among the points.
    j.p.switch_row(k, j.bin, false);
    assert_eq!(j.p.points(k).unwrap(), vec![j.maths.clone(), j.out(j.gaussian), j.out(j.median)]);
    j.p.switch_row(k, j.bin, true);
    // What a save writes is the end of that line, and the list as layers is the line's.
    let (_, out, keys) = j.p.for_saving(k, &[]);
    assert_eq!((out, keys), (j.out(j.median), vec!["HAADF".to_string(), "BF".to_string()]));
    assert_eq!(j.p.as_layers(k).iter().map(|l| l.id).collect::<Vec<_>>(), rows);
    // The start looked at: the picture is still the line's end, and the Original row is on.
    j.p.look_at(1, Some(j.maths.clone()));
    assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.median)));
    assert!(j.p.original_selected());
    // Back to the channel's own end.
    j.p.look_at(1, None);
    assert!(j.p.rows(k).is_empty());
    let own = OutRef::new(file_box(j.p.recipe(1).unwrap()).unwrap(), "HAADF");
    assert_eq!(j.p.points(k).unwrap(), vec![own.clone()]);
    assert_eq!(j.p.for_saving(k, &[]).1, own);
}

#[test]
fn a_box_of_another_branch_is_changed_by_its_number_and_the_line_on_screen_stays() {
    let mut j = Joined::new();
    let k = (1, 0);
    let branch = layer(&j.p, "gaussian");
    let branch_id = branch.id;
    let maths = j.maths.clone();
    j.p.recipes.get_mut(&1).unwrap().edit(|g| g.add_chain(maths, std::slice::from_ref(&branch)));
    j.p.look_at(1, Some(j.out(j.median)));
    let line = |p: &LayerPanel| p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>();
    assert_eq!(line(&j.p), [j.gaussian, j.bin, j.median]);
    // The branch is not a row of the list on screen: a change to a row of it does nothing.
    let before = j.p.box_row(1, branch_id).unwrap().params;
    j.p.set_params(k, branch_id, vec![Value::Num(9.0)]);
    j.p.switch_row(k, branch_id, false);
    assert_eq!(j.p.box_row(1, branch_id).map(|r| (r.params, r.on)), Some((before, true)));
    // By its number it is changed, and the line on screen is as it was.
    let gaussian_before = j.p.rows(k)[0].params.clone();
    let mut v = j.p.box_row(1, branch_id).unwrap().params;
    v[0] = Value::Num(7.0);
    j.p.set_box(1, branch_id, v.clone());
    j.p.switch_box(1, branch_id, false);
    let changed = j.p.box_row(1, branch_id).unwrap();
    assert_eq!((changed.params, changed.on), (v, false));
    assert_eq!(line(&j.p), [j.gaussian, j.bin, j.median]);
    assert_eq!(j.p.rows(k)[0].params, gaussian_before);
    // Looking at it puts the line on screen on that branch.
    j.p.look_at(1, Some(j.out(branch_id)));
    assert_eq!(line(&j.p), [branch_id]);
    assert_eq!(j.p.selected_one(), Some(branch_id));
    assert_eq!(j.p.points(k).unwrap()[0], j.maths);
    // Picking a channel clears it and selects nothing.
    j.p.picked_channel(1);
    assert!(j.p.recipe(1).unwrap().shown().is_none() && j.p.rows(k).is_empty());
    assert!(!j.p.has_selection());
}

#[test]
fn a_changed_setting_is_brought_into_line_by_the_box_itself() {
    let mut j = Joined::new();
    let node = Node::new(What::Box(std::sync::Arc::new(fsb_engine::graph::FramesBox)), vec![Value::Num(2.0), Value::Num(5.0)]);
    let id = node.id;
    j.p.recipes.get_mut(&1).unwrap().edit(|g| g.add(node));
    let v = |p: &LayerPanel| p.recipes[&1].graph().node(id).unwrap().v.iter().map(|v| v.num()).collect::<Vec<_>>();
    j.p.set_box(1, id.0, vec![Value::Num(7.0), Value::Num(5.0)]);
    assert_eq!(v(&j.p), [7.0, 7.0]);
    j.p.set_box(1, id.0, vec![Value::Num(7.0), Value::Num(3.0)]);
    assert_eq!(v(&j.p), [3.0, 3.0]);
}

#[test]
fn a_box_gives_its_settings_and_the_size_of_what_it_reads() {
    let mut j = Joined::new();
    j.p.look_at(1, Some(j.out(j.median)));
    let size = |p: &LayerPanel, id: u64| p.box_at(1, id).map(|o| (o.info.w, o.info.h, o.k, o.vals));
    let gaussian = j.p.box_row(1, j.gaussian).unwrap().params;
    assert_eq!(size(&j.p, j.gaussian), Some((8, 6, (1, 0), gaussian)));
    // Median reads what Bin made.
    assert_eq!(size(&j.p, j.median).map(|s| (s.0, s.1)), Some((4, 3)));
    // Nothing that isn't a filter's box, and no file but the one on screen.
    assert!(j.p.box_at(1, j.maths.node.0).is_none() && j.p.box_at(2, j.median).is_none());
}

#[test]
fn a_setting_changed_by_number_moves_the_end_of_the_line_it_ends() {
    let mut j = Joined::new();
    let k = (1, 0);
    let mut l = layer(&j.p, "bragg");
    l.params[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true)]);
    let id = l.id;
    let maths = j.maths.clone();
    let end = j.p.recipes.get_mut(&1).unwrap().edit(|g| g.add_chain(maths, &[l]));
    j.p.look_at(1, Some(end));
    assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&OutRef::new(BoxId(id), FilterBox::RESULT)));
    // Its Output chosen as the rest of the picture: the picture follows it.
    let mut v = j.p.box_row(1, id).unwrap().params;
    v[bragg::OUTPUT] = Value::Choice(bragg::OUTPUT_REST);
    j.p.set_box(1, id, v);
    assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&OutRef::new(BoxId(id), "rest")));
    assert_eq!(j.p.points(k).unwrap().last(), Some(&OutRef::new(BoxId(id), "rest")));
}

#[test]
fn a_row_added_to_a_list_that_starts_at_a_join_follows_the_end() {
    let mut j = Joined::new();
    let k = (1, 0);
    j.p.look_at(1, Some(j.out(j.median)));
    let sobel = layer(&j.p, "sobel");
    let id = j.p.add_row(k, sobel);
    let rows: Vec<u64> = j.p.rows(k).iter().map(|r| r.id).collect();
    assert_eq!(rows, [j.gaussian, j.bin, j.median, id]);
    // The picture and the end of what is saved went with it.
    assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(id)));
    assert_eq!(j.p.for_saving(k, &[]).1, j.out(id));
    j.p.remove_row(k, id);
    assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.median)));
}

#[test]
fn the_channel_picker_lights_a_channel_only_when_the_list_starts_at_one() {
    let mut j = Joined::new();
    let k = (1, 0);
    assert_eq!(j.p.lit_channel(k), Some(0));
    j.p.look_at(1, Some(j.out(j.median)));
    assert_eq!(j.p.lit_channel(k), None);
    j.p.picked_channel(1);
    assert_eq!(j.p.lit_channel(k), Some(0));
    // An image with no list lights its own channel.
    assert_eq!(j.p.lit_channel((5, 1)), Some(1));
    // What was looked at on one channel goes when another comes on screen.
    j.p.look_at(1, Some(j.out(j.median)));
    j.p.arrived_at((1, 1));
    assert!(j.p.recipe(1).unwrap().shown().is_none());
}

#[test]
fn a_recipe_put_back_keeps_what_is_shown_unless_its_box_is_gone() {
    let mut j = Joined::new();
    let k = (1, 0);
    j.p.look_at(1, Some(j.out(j.median)));
    let sobel = layer(&j.p, "sobel");
    let id = j.p.add_row(k, sobel);
    j.p.look_at(1, Some(j.out(id)));
    assert_eq!(j.p.selected_one(), Some(id));
    // Back to the list as it was: the box looked at is gone, so the picture and the selection
    // go to what it read.
    let mut then = j.p.recipe(1).unwrap().clone();
    then.remove(BoxId(id));
    j.p.set_recipe(1, then);
    assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.median)));
    assert_eq!(j.p.selected_one(), Some(j.median));
    // A box that is still there stays shown.
    let same = j.p.recipe(1).unwrap().clone();
    j.p.set_recipe(1, same);
    assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.median)));
    // A recipe with none of the line in it: nothing of it is left, so the picture is the
    // channel's own end.
    let mut bare = j.p.recipe(1).unwrap().clone();
    for id in [j.median, j.bin, j.gaussian, j.maths.node.0] {
        bare.remove(BoxId(id));
    }
    j.p.set_recipe(1, bare);
    assert!(j.p.recipe(1).unwrap().shown().is_none());
}

#[test]
fn a_box_deleted_on_the_canvas_takes_what_reads_it_with_it_and_the_file_box_stays() {
    let mut j = Joined::new();
    let k = (1, 0);
    // The Bin in the middle of the line: Median reads what Bin read, and the line ends there.
    j.p.look_at(1, Some(j.out(j.median)));
    j.p.remove_box(1, j.bin);
    assert!(j.p.recipe(1).unwrap().graph().node(BoxId(j.bin)).is_none());
    assert_eq!(j.p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>(), [j.gaussian, j.median]);
    // The box at the end: the picture goes to what it read.
    j.p.remove_box(1, j.median);
    assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.gaussian)));
    // The Maths box that joins two channels goes with the wires from it.
    let wires = j.p.recipe(1).unwrap().graph().wires().len();
    j.p.remove_box(1, j.maths.node.0);
    assert!(j.p.recipe(1).unwrap().graph().wires().len() < wires);
    // Nothing is done for the file's box, or for a box that isn't there.
    let file = file_box(j.p.recipe(1).unwrap()).unwrap();
    let nodes = j.p.recipe(1).unwrap().graph().nodes().len();
    j.p.remove_box(1, file.0);
    j.p.remove_box(1, 12345);
    j.p.remove_box(9, j.gaussian);
    assert_eq!(j.p.recipe(1).unwrap().graph().nodes().len(), nodes);
}

#[test]
fn a_box_moved_or_resized_is_no_change_to_the_filters_and_tidy_leaves_the_boxes_unplaced() {
    let mut j = Joined::new();
    let stamp = j.p.recipe(1).unwrap().stamp();
    assert!(!j.p.recipe(1).unwrap().arranged());
    j.p.set_box_size(1, j.gaussian, 0);
    assert_eq!(j.p.recipe(1).unwrap().graph().node(BoxId(j.gaussian)).unwrap().size, 0);
    assert!(!j.p.recipe(1).unwrap().arranged(), "a size is not a place");
    j.p.tidy_boxes(1, &|n| [100.0, if n.size == 0 { 26.0 } else { 80.0 }]);
    let places: Vec<[f32; 2]> = j.p.recipe(1).unwrap().graph().nodes().iter().map(|n| n.pos).collect();
    assert!(places.windows(2).any(|w| w[0] != w[1]));
    assert!(!j.p.recipe(1).unwrap().arranged());
    j.p.move_box(1, j.median, [5.0, 6.0]);
    assert_eq!(j.p.recipe(1).unwrap().graph().node(BoxId(j.median)).unwrap().pos, [5.0, 6.0]);
    assert!(j.p.recipe(1).unwrap().arranged());
    // None of it changed the filters.
    assert_eq!(j.p.recipe(1).unwrap().stamp(), stamp);
    // A box that isn't there, or a file that isn't: nothing happens.
    j.p.move_box(1, 999, [1.0, 1.0]);
    j.p.set_box_size(2, j.median, 0);
}

#[cfg(feature = "dev")]
#[test]
fn each_graph_the_dev_build_can_put_on_an_image_is_a_graph_with_every_wire_on_an_output() {
    use super::super::canvas::sample::shapes_of;
    use crate::graph::asking::Source;
    use fsb_engine::filters::Plane;
    // (name, boxes, wires)
    for (name, boxes, wires) in [("mix", 2, 2), ("overlay", 2, 2), ("bands", 4, 5), ("branches", 4, 3)] {
        let mut p = panel();
        let names = ["HAADF".to_string(), "BF".to_string()];
        p.know_channels(1, &names);
        let info = ImageInfo { w: 8, h: 6, scale: Some(0.1), unit: "nm".into(), channels: names.to_vec(), ..Default::default() };
        p.source = Some(Arc::new(Source { id: (1, 0, 0), version: 0, info, plane: Plane::new(8, 6, vec![0.0; 48]), path: Default::default(), frames: 1 }));
        p.graph_demo(name, (1, 0));
        let r = p.recipe(1).unwrap();
        assert!(r.is_graph(), "{name}");
        assert_eq!((r.graph().nodes().len(), r.graph().wires().len()), (boxes, wires), "{name}");
        assert!(r.graph().broken(&shapes_of(r.graph())).is_empty(), "{name}: a wire from an output that is not there");
        assert_eq!(p.is_graph(1), p.graph_files().contains(&1));
    }
    // A name it does not know changes nothing.
    let mut p = panel();
    p.graph_demo("nothing", (1, 0));
    assert!(p.recipe(1).is_none_or(|r| !r.is_graph()));
}

#[test]
fn the_face_drawn_is_the_switch_or_a_graph_and_a_graph_is_marked() {
    let mut j = Joined::new();
    let lines = seven(&j.p);
    replace_list(&mut j.p, (2, 0), lines);
    let p = &mut j.p;
    // File 1 is a graph (a Maths box joins its channels), file 2 is lines.
    assert!(p.graph_shown(1) && !p.graph_shown(2) && !p.graph_shown(3));
    p.graph_face = true;
    assert!(p.graph_shown(2) && p.graph_shown(3), "the switch says Graph");
    p.toggle_graph_face();
    assert!(!p.graph_face && p.graph_shown(1), "a graph is drawn as one whatever it says");
    // The mark is on the graph's file only, and is not worked out again while nothing changes.
    assert_eq!(p.graph_files(), HashSet::from([1]));
    let before = p.graph_marks.borrow().0.clone();
    assert_eq!(p.graph_files(), HashSet::from([1]));
    assert_eq!(p.graph_marks.borrow().0, before);
    // It goes when the graph does: with the Maths box and the line after it gone, the file
    // has its box alone.
    for id in [j.median, j.bin, j.gaussian, j.maths.node.0] {
        p.remove_box(1, id);
    }
    assert!(!p.graph_shown(1));
    assert!(p.graph_files().is_empty());
}

#[test]
fn with_the_canvas_in_its_own_window_the_section_holds_the_list_and_the_canvas_is_still_on_screen() {
    let mut j = Joined::new();
    let p = &mut j.p;
    // File 1 is a graph: drawn as one in the section, unless the canvas has a window.
    assert!(p.graph_shown(1) && p.graph_in_panel() && p.graph_on_screen());
    p.set_window(true);
    assert!(!p.graph_shown(1) && !p.graph_in_panel(), "the section draws the list");
    assert!(p.graph_on_screen(), "the canvas is on screen, in its window");
    // The switch saying Graph makes no difference while the window is open.
    p.graph_face = true;
    assert!(!p.graph_shown(1) && !p.graph_shown(2));
    p.set_window(false);
    assert!(p.graph_shown(1) && p.graph_shown(2) && p.graph_in_panel());
    // With no image there is no canvas.
    p.source = None;
    p.set_window(true);
    assert!(!p.graph_on_screen());
}

#[test]
fn a_list_that_starts_at_a_box_names_it_for_its_start_and_for_what_a_row_can_read() {
    let mut j = Joined::new();
    let k = (1, 0);
    j.p.look_at(1, Some(j.out(j.median)));
    let maths = j.maths.node;
    assert_eq!(j.p.line_start(k), Some(maths.0), "the list starts at the Maths box");
    let name = match &j.p.recipe(1).unwrap().graph().node(maths).unwrap().what {
        What::Box(d) => d.name().to_string(),
        _ => unreachable!(),
    };
    let choices = j.p.with_choices(k, j.median);
    assert_eq!(choices[0].0, name, "the start is named by its box, not Original");
    assert_eq!(choices[0].1, j.maths);
    assert!(choices.iter().all(|c| c.0 != "Original"));
    // The row after the start, and the start's own row, read it.
    assert_eq!(j.p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>(), [j.gaussian, j.bin, j.median]);
    // A line that starts at the file's channel has Original for its start.
    j.p.look_at(1, Some(OutRef::new(file_box(j.p.recipe(1).unwrap()).unwrap(), "HAADF")));
    assert_eq!(j.p.line_start(k), None);
}

#[test]
fn what_a_save_writes_is_what_the_picture_shows_and_the_others_are_named() {
    let mut j = Joined::new();
    let k = (1, 0);
    let name = |p: &LayerPanel, id: u64| p.box_row(1, id).unwrap().filter.name().to_string();
    let removed = |id: u64| OutRef::new(BoxId(id), fsb_engine::graph::REMOVED);
    j.p.look_at(1, Some(j.out(j.median)));
    // Nothing selected: the end of the line on screen, as a save has always written.
    j.p.deselect();
    let none = j.p.save_choices(k, &[], false);
    assert_eq!((none.choices.clone(), none.shown, none.line_end.clone()), (vec![(name(&j.p, j.median), j.out(j.median))], 0, j.out(j.median)));
    assert_eq!(none.line_end, j.p.for_saving(k, &[]).1);
    // One box selected: its result, then its Removed; with Residual on screen that one is shown.
    j.p.set_selection(vec![j.gaussian]);
    let one = j.p.save_choices(k, &[], false);
    assert_eq!(one.choices, vec![(name(&j.p, j.gaussian), j.out(j.gaussian)), ("Removed".to_string(), removed(j.gaussian))]);
    assert_eq!((one.shown, one.line_end.clone()), (0, j.out(j.median)));
    assert_eq!(j.p.save_choices(k, &[], true).shown, 1);
    // A box with no Removed (Bin changes the size) has only its result, Residual or not.
    j.p.set_selection(vec![j.bin]);
    let bin = j.p.save_choices(k, &[], true);
    assert_eq!((bin.choices, bin.shown), (vec![(name(&j.p, j.bin), j.out(j.bin))], 0));
    // Two selected: each in the order of the line, the later one shown, and no Removed.
    j.p.set_selection(vec![j.median, j.gaussian]);
    let two = j.p.save_choices(k, &[], false);
    assert_eq!((two.choices, two.shown), (vec![(name(&j.p, j.gaussian), j.out(j.gaussian)), (name(&j.p, j.median), j.out(j.median))], 1));
    // The Original row selected: the end of the line, as before.
    j.p.set_selection(vec![ORIGINAL]);
    assert_eq!(j.p.save_choices(k, &[], false).choices.len(), 1);
}

#[test]
fn two_compared_are_saved_each_and_as_their_difference_from_a_compare_box_in_the_copy() {
    let mut j = Joined::new();
    let k = (1, 0);
    j.p.look_at(1, Some(j.out(j.median)));
    let nodes = j.p.recipe(1).unwrap().graph().nodes().len();
    // Of one size: both, and their difference.
    j.p.set_selection(vec![j.gaussian]);
    j.p.pick_second(j.maths.clone());
    let s = j.p.save_choices(k, &[], false);
    let names: Vec<&str> = s.choices.iter().map(|c| c.0.as_str()).collect();
    assert_eq!(names, ["Gaussian blur", "Maths", "Difference"]);
    assert_eq!((s.choices[0].1.clone(), s.choices[1].1.clone(), s.shown), (j.out(j.gaussian), j.maths.clone(), 1));
    assert_eq!(j.p.save_choices(k, &[], true).shown, 2);
    // The Compare box is in the copy the save is given, wired, and not in the file's graph.
    let diff = s.choices[2].1.clone();
    let copy = &s.graph;
    assert_eq!(copy.nodes().len(), nodes + 1);
    assert_eq!(copy.wires_into(InRef { node: diff.node, input: "a" }).first().map(|w| w.from.clone()), Some(j.out(j.gaussian)));
    assert_eq!(copy.wires_into(InRef { node: diff.node, input: "b" }).first().map(|w| w.from.clone()), Some(j.maths.clone()));
    assert_eq!(j.p.recipe(1).unwrap().graph().nodes().len(), nodes);
    assert_eq!(s.line_end, j.out(j.median));
    // Of two sizes (a Bin between them): the two, and no difference.
    j.p.set_selection(vec![j.gaussian]);
    j.p.unpick();
    j.p.pick_second(j.out(j.median));
    assert_eq!(j.p.save_choices(k, &[], true).choices.len(), 2);
    // A third beside them is offered by its name too, and there is no difference of three.
    j.p.pick_second(j.maths.clone());
    let three = j.p.save_choices(k, &[], false);
    assert_eq!(three.choices.len(), 3);
    assert_eq!(three.choices[2].1, j.maths);
}

#[test]
fn a_save_box_is_a_box_of_a_graph_that_no_line_runs_through() {
    use fsb_engine::graph::Save;
    let mut j = Joined::new();
    let k = (1, 0);
    j.p.look_at(1, Some(j.out(j.median)));
    let node = Node::new(What::Box(Arc::new(Save)), vec![Value::Choice(1)]);
    let id = node.id;
    let median = j.out(j.median);
    j.p.recipes.get_mut(&1).unwrap().edit(|g| {
        g.add(node);
        g.connect(median.clone(), DataKind::Image, InRef { node: id, input: Save::IN }).unwrap();
    });
    // The line on screen still ends at the Median, and the Save box is not a row.
    assert_eq!(j.p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>(), [j.gaussian, j.bin, j.median]);
    assert_eq!(j.p.for_saving(k, &[]).1, median);
    // Selected alone it has no result of its own to save: the line's end is.
    j.p.set_selection(vec![id.0]);
    assert_eq!(j.p.save_choices(k, &[], false).choices.len(), 1);
    // Its label is part of the recipe, and typing one changes nothing it reads.
    let before = j.p.recipe(1).unwrap().fingerprint();
    j.p.set_box_label(1, id.0, "_x".into());
    assert_ne!(j.p.recipe(1).unwrap().fingerprint(), before);
    assert_eq!(j.p.recipe(1).unwrap().graph().ending_of(id), "_x");
    assert_eq!(j.p.for_saving(k, &[]).1, median);
}

/// A Mix in file 1 reading the file's two channels.
fn add_mix(j: &mut Joined) -> u64 {
    use fsb_engine::graph::Mix;
    let node = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(1)]);
    let id = node.id;
    let r = j.p.recipes.get_mut(&1).unwrap();
    let file = file_box(r).unwrap();
    r.edit(|g| {
        g.add(node);
        for name in ["HAADF", "BF"] {
            g.connect(OutRef::new(file, name), DataKind::Image, InRef { node: id, input: Mix::IN }).unwrap();
        }
    });
    id.0
}

/// One frame of a box's settings drawn in a window, with these events.
fn draw_settings(p: &mut LayerPanel, ctx: &eframe::egui::Context, id: u64, events: Vec<eframe::egui::Event>) {
    use eframe::egui;
    let raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 600.0))), time: Some(ctx.input(|i| i.time) + 0.1), events, ..Default::default() };
    let out = ctx.run_ui(raw, |ui| {
        let b = p.plain_box(1, id).unwrap();
        let mut vals = b.vals;
        p.box_controls(ui, &crate::style::DARK, 1, id, &b.def, &b.feeds, &mut vals);
    });
    out.drop_without_applying_deltas();
}

/// A click on `at`, over three frames drawn after the first (which shows where things are).
fn click_settings(p: &mut LayerPanel, ctx: &eframe::egui::Context, id: u64, at: eframe::egui::Pos2) {
    use eframe::egui::{Event, PointerButton};
    let button = |pressed| Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Default::default() };
    draw_settings(p, ctx, id, vec![Event::PointerMoved(at)]);
    draw_settings(p, ctx, id, vec![button(true)]);
    draw_settings(p, ctx, id, vec![button(false)]);
    draw_settings(p, ctx, id, vec![]);
}

#[test]
fn a_mix_opened_out_shows_a_line_for_each_wire_and_its_changes_reach_the_graph() {
    use fsb_engine::graph::Mix;
    let mut j = Joined::new();
    let id = add_mix(&mut j);
    crate::dev::places::start();
    let ctx = eframe::egui::Context::default();
    let before = j.p.selection();
    draw_settings(&mut j.p, &ctx, id, vec![]);
    let lines = j.p.wire_lines(1, id);
    assert_eq!(lines.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["HAADF", "BF"]);
    let to = InRef { node: BoxId(id), input: Mix::IN };
    let wire = |j: &Joined, place: usize| j.p.recipe(1).unwrap().graph().wires_into(to)[place].v.clone();
    // The second wire's Invert tick.
    let tick = crate::dev::places::at(&format!("wire_setting:{id}:1:1"));
    click_settings(&mut j.p, &ctx, id, tick.center());
    assert_eq!(wire(&j, 1)[Mix::INVERT], Value::Choice(1));
    assert_eq!(wire(&j, 0)[Mix::INVERT], Value::Choice(0));
    // Normalise, the box's own tick, is on and goes off.
    let normalise = crate::dev::places::at(&format!("box_setting:{id}:0"));
    let node = |j: &Joined| j.p.recipe(1).unwrap().graph().node(BoxId(id)).unwrap().v.clone();
    assert_eq!(node(&j), [Value::Choice(1)]);
    click_settings(&mut j.p, &ctx, id, eframe::egui::pos2(normalise.left() + 6.0, normalise.center().y));
    assert_eq!(node(&j), [Value::Choice(0)]);
    // A weight dragged to the left end of its slider is exactly 0.
    let slider = crate::dev::places::at(&format!("wire_setting:{id}:0:0"));
    click_settings(&mut j.p, &ctx, id, eframe::egui::pos2(slider.left() + 0.5, slider.center().y));
    assert_eq!(wire(&j, 0)[Mix::WEIGHT], Value::Num(0.0));
    assert_eq!(wire(&j, 1)[Mix::WEIGHT], Value::Num(1.0));
    // None of it touched what is selected.
    assert_eq!(j.p.selection(), before);
}

#[test]
fn a_weight_steps_from_0_to_one_thousandth_and_back() {
    use crate::routing::nudged;
    let (min, max) = (0.0, 100.0);
    assert_eq!(nudged(0.0, min, max, true, false, true), 0.001);
    assert_eq!(nudged(0.001, min, max, true, false, false), 0.0);
    assert_eq!(nudged(0.0, min, max, true, false, false), 0.0);
    let up = nudged(1.0, min, max, true, false, true);
    assert!(up > 1.0 && up < 1.2);
    assert_eq!(nudged(100.0, min, max, true, false, true), 100.0);
}

#[test]
fn a_save_box_opened_out_draws_its_format_and_changes_nothing_until_asked() {
    let mut j = Joined::new();
    let node = Node::new(What::Box(Arc::new(fsb_engine::graph::Save)), vec![Value::Choice(0)]);
    let id = node.id;
    j.p.recipes.get_mut(&1).unwrap().edit(|g| g.add(node));
    crate::dev::places::start();
    let ctx = eframe::egui::Context::default();
    let stamp = j.p.recipe(1).unwrap().stamp();
    draw_settings(&mut j.p, &ctx, id.0, vec![]);
    draw_settings(&mut j.p, &ctx, id.0, vec![]);
    assert!(crate::dev::places::get(&format!("box_setting:{}:0", id.0)).is_some());
    assert_eq!(j.p.recipe(1).unwrap().stamp(), stamp);
}

#[test]
fn a_dragged_range_handle_sets_that_wires_low_alone_and_a_double_click_gives_auto_again() {
    use eframe::egui::{Event, PointerButton, pos2};
    use fsb_engine::graph::{Image, Part, Values};
    use fsb_engine::filters::PlaneData;
    let mut j = Joined::new();
    let id = add_mix(&mut j);
    // The small pictures of what the Mix reads: a ramp.
    let info = Arc::new(ImageInfo { w: 100, h: 100, ..Default::default() });
    let ramp = || Image { data: PlaneData::frame(Arc::new((0..10000).map(|v| v as f32 / 10000.0).collect()), 0, 10000), w: 100, h: 100, frames: 1, part: Part::whole(100, 100, 1), info: info.clone(), values: Values::counts() };
    let file = file_box(j.p.recipes.get(&1).unwrap()).unwrap();
    j.p.canvas.keep_small(1, vec![(OutRef::new(file, "HAADF"), 1, ramp()), (OutRef::new(file, "BF"), 1, ramp())]);
    crate::dev::places::start();
    let ctx = eframe::egui::Context::default();
    draw_settings(&mut j.p, &ctx, id, vec![]);
    let wire = |j: &Joined| j.p.recipe(1).unwrap().graph().wires_into(InRef { node: BoxId(id), input: fsb_engine::graph::Mix::IN })[0].v.clone();
    assert!(wire(&j)[2].num().is_nan() && wire(&j)[3].num().is_nan());
    let at = crate::dev::places::at(&format!("wire_setting:{id}:0:2"));
    let (y, x) = (at.top() + 20.0, |f: f32| at.left() + f * at.width());
    let button = |p, pressed| Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Default::default() };
    // Drag from near the Low handle to a third of the way.
    let from = pos2(x(0.03), y);
    draw_settings(&mut j.p, &ctx, id, vec![Event::PointerMoved(from)]);
    draw_settings(&mut j.p, &ctx, id, vec![button(from, true)]);
    draw_settings(&mut j.p, &ctx, id, vec![Event::PointerMoved(pos2(x(0.2), y))]);
    draw_settings(&mut j.p, &ctx, id, vec![Event::PointerMoved(pos2(x(0.3), y))]);
    draw_settings(&mut j.p, &ctx, id, vec![button(pos2(x(0.3), y), false)]);
    draw_settings(&mut j.p, &ctx, id, vec![]);
    let v = wire(&j);
    assert!((v[2].num() - 0.3).abs() < 0.06, "{:?}", v[2]);
    assert_eq!(v[3].num().to_bits(), f64::NAN.to_bits());
    // The other wire is as it was.
    let other = j.p.recipe(1).unwrap().graph().wires_into(InRef { node: BoxId(id), input: fsb_engine::graph::Mix::IN })[1].v.clone();
    assert!(other[2].num().is_nan());
    // A double-click on that handle gives Auto again.
    let on = pos2(x(v[2].num() as f32), y);
    for pressed in [true, false, true, false] {
        draw_settings(&mut j.p, &ctx, id, vec![Event::PointerMoved(on), button(on, pressed)]);
    }
    draw_settings(&mut j.p, &ctx, id, vec![]);
    assert_eq!(wire(&j)[2].num().to_bits(), f64::NAN.to_bits());
    // With Normalise off the handles are greyed and do nothing.
    j.p.set_box(1, id, vec![Value::Choice(0)]);
    draw_settings(&mut j.p, &ctx, id, vec![]);
    for e in [Event::PointerMoved(from), button(from, true), Event::PointerMoved(pos2(x(0.3), y)), Event::PointerMoved(pos2(x(0.4), y)), button(pos2(x(0.4), y), false)] {
        draw_settings(&mut j.p, &ctx, id, vec![e]);
    }
    assert!(wire(&j)[2].num().is_nan());
}

/// A file's filters as a filters file holds them: a Flatten with a ball radius of 1 nm, a Patch-PCA
/// at its Auto patch size, and a Mix of the two channels, on a 64 by 48 file of 0.1 nm pixels.
fn saved_filters(p: &mut LayerPanel) -> (String, ImageInfo) {
    use fsb_engine::graph::Mix;
    let info = two_channel_file(p, &["HAADF", "BF"]);
    let info = ImageInfo { w: 64, h: 48, ..info };
    p.begin_list((1, 0));
    let mut flatten = Layer::new(p.reg.get("flatten").unwrap(), &info);
    flatten.params[0] = Value::Choice(3);
    flatten.params[3] = Value::Num(1.0);
    let patch = Layer::new(p.reg.get("patch_pca").unwrap(), &info);
    assert!(patch.params[0].num().is_nan(), "Auto");
    p.add_row((1, 0), flatten);
    p.add_row((1, 0), patch);
    let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(0)]);
    let mix_id = mix.id;
    p.recipes.get_mut(&1).unwrap().edit(|g| {
        let file = g.nodes().iter().find(|n| matches!(n.what, What::File(_))).unwrap().id;
        g.add(mix);
        for key in ["HAADF", "BF"] {
            g.connect(OutRef::new(file, key), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
        }
    });
    let file = FileId { key: 1, path: PathBuf::from("a.emd"), version: 0 };
    let made = p.made_on(&file, "a.emd", &info, 1);
    assert!(made.is_some());
    (serde_json::to_string(&crate::graph::saved::filters_json(p.recipe(1).unwrap(), made.as_ref())).unwrap(), info)
}

fn radius(p: &LayerPanel, file: u64) -> f64 {
    let n = p.recipe(file).unwrap().graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.id() == "flatten"))).unwrap();
    n.v[3].num()
}

fn read_filters(text: &str, info: &ImageInfo) -> Recipe {
    crate::graph::saved::filters_from(text, info, "HAADF", (None, None)).unwrap()
}

#[test]
fn loaded_filters_replace_what_the_file_has_and_find_their_channels_by_name_then_place_then_are_left_broken() {
    let mut p = panel();
    let (text, info) = saved_filters(&mut p);
    let to = |key: u64| FileId { key, path: PathBuf::from(format!("{key}.emd")), version: 0 };
    let finer = |channels: &[&str]| ImageInfo { w: 128, h: 96, scale: Some(0.05), channels: channels.iter().map(|c| c.to_string()).collect(), ..info.clone() };
    // A file with a Gaussian of its own and its channels the other way round.
    let two = finer(&["BF", "HAADF"]);
    p.know_channels(2, &two.channels);
    p.begin_list((2, 0));
    let had = p.add_row((2, 0), layer(&p, "gaussian"));
    let before = p.recipe(2).unwrap().clone();
    assert!(p.load_filters(read_filters(&text, &info), &to(2), &two, 1, &HashSet::new()).unwrap().is_empty());
    let r = p.recipe(2).unwrap();
    assert!(r.graph().node(BoxId(had)).is_none() && r.fingerprint() != before.fingerprint(), "replaced, not added to");
    assert!(p.is_graph(2));
    assert_eq!(mix_sources(&p, 2), ["HAADF", "BF"], "by name");
    // The same length in nm on pixels half the size; Auto is Auto.
    assert_eq!(radius(&p, 2), 1.0);
    let patch = r.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.id() == "patch_pca"))).unwrap();
    assert!(patch.v[0].num().is_nan());
    // What Undo does to bring back what was there.
    let loaded = r.clone();
    p.set_recipe(2, before.clone());
    assert_eq!(p.recipe(2).unwrap().fingerprint_of_work(), before.fingerprint_of_work());
    assert_ne!(loaded.fingerprint_of_work(), before.fingerprint_of_work());
    // Names that are not there: the channels in the same places.
    let other = finer(&["A", "B"]);
    p.know_channels(3, &other.channels);
    p.load_filters(read_filters(&text, &info), &to(3), &other, 1, &HashSet::new()).unwrap();
    assert_eq!(mix_sources(&p, 3), ["A", "B"], "by place");
    // A file with one channel: the wire from the second is left broken, named by its channel.
    let one = finer(&["HAADF"]);
    p.know_channels(4, &one.channels);
    p.load_filters(read_filters(&text, &info), &to(4), &one, 1, &HashSet::new()).unwrap();
    assert_eq!(mix_sources(&p, 4), ["HAADF", "BF"]);
}

#[test]
fn loaded_filters_with_no_file_they_were_made_on_are_brought_into_range() {
    let mut p = panel();
    let (text, info) = saved_filters(&mut p);
    let mut j: serde_json::Value = serde_json::from_str(&text).unwrap();
    j.as_object_mut().unwrap().remove("made_on");
    let at = j["boxes"].as_array().unwrap().iter().position(|b| b["id"] == serde_json::json!("flatten")).unwrap();
    j["boxes"][at]["settings"]["ball_radius"] = serde_json::json!(100.0);
    let to = FileId { key: 2, path: PathBuf::from("2.emd"), version: 0 };
    p.know_channels(2, &info.channels);
    p.load_filters(read_filters(&j.to_string(), &info), &to, &info, 1, &HashSet::new()).unwrap();
    // The most a 64 by 48 file of 0.1 nm pixels takes: half its short side.
    assert!((radius(&p, 2) - 2.4).abs() < 1e-9, "{}", radius(&p, 2));
    assert_eq!(mix_sources(&p, 2), ["HAADF", "BF"]);
}

#[test]
fn filters_made_on_another_kind_of_file_or_with_no_filters_are_refused_and_the_file_stays_as_it_was() {
    let mut p = panel();
    let (text, info) = saved_filters(&mut p);
    let to = FileId { key: 2, path: PathBuf::from("2.emd"), version: 0 };
    p.know_channels(2, &info.channels);
    p.begin_list((2, 0));
    p.add_row((2, 0), layer(&p, "gaussian"));
    let before = p.recipe(2).unwrap().fingerprint();
    let mut j: serde_json::Value = serde_json::from_str(&text).unwrap();
    j["made_on"]["kind"] = serde_json::json!("4d");
    let refused = p.load_filters(read_filters(&j.to_string(), &info), &to, &info, 1, &HashSet::new());
    assert_eq!(refused.err().as_deref(), Some("Made for a 4D file"));
    assert_eq!(p.recipe(2).unwrap().fingerprint(), before);
    // No filters in it.
    let empty = Recipe::new(Graph::of_file(FileSpec::Follow).0).to_filters_json(&fsb_engine::graph::Hooks::plain(), "x", None);
    let refused = p.load_filters(read_filters(&empty.to_string(), &info), &to, &info, 1, &HashSet::new());
    assert_eq!(refused.err().as_deref(), Some("No filters in this file"));
    assert_eq!(p.recipe(2).unwrap().fingerprint(), before);
    // Newer, and not filters: refused as it is read.
    j["graph_version"] = serde_json::json!(99);
    assert_eq!(crate::graph::saved::filters_from(&j.to_string(), &info, "HAADF", (None, None)).err().unwrap().to_string(), "Saved by a newer version");
    assert_eq!(crate::graph::saved::filters_from("[1, 2", &info, "HAADF", (None, None)).err().unwrap().to_string(), "Not a filters file");
    assert_eq!(crate::graph::saved::filters_from("{\"a\": 1}", &info, "HAADF", (None, None)).err().unwrap().to_string(), "Not a filters file");
}

fn filters_of(p: &LayerPanel, k: (u64, usize)) -> Vec<&'static str> {
    p.as_layers(k).iter().map(|l| l.filter.id()).collect()
}

#[test]
fn filters_carried_to_another_file_go_to_every_channel_whose_name_matches() {
    let mut p = panel();
    let on = |names: &[&str]| ImageInfo { w: 64, h: 48, scale: Some(0.1), unit: "nm".into(), channels: names.iter().map(|c| c.to_string()).collect(), ..Default::default() };
    let one = on(&["HAADF", "BF"]);
    p.know_channels(1, &one.channels);
    p.begin_list((1, 0));
    p.add_row((1, 0), layer(&p, "gaussian"));
    p.begin_list((1, 1));
    p.add_row((1, 1), layer(&p, "median"));
    assert!(!p.is_graph(1));
    let to = |key: u64| FileId { key, path: PathBuf::from(format!("{key}.emd")), version: 0 };
    // Its channels in another order, and one more: each gets the line of the channel of its name.
    let two = on(&["BF", "HAADF", "DF"]);
    p.know_channels(2, &two.channels);
    assert!(p.carry_graph(1, &one, &to(2), &two, 1, &HashSet::new()).is_some());
    assert_eq!(filters_of(&p, (2, 0)), ["median"]);
    assert_eq!(filters_of(&p, (2, 1)), ["gaussian"]);
    assert!(filters_of(&p, (2, 2)).is_empty());
    // A file with fewer channels gets the line of the one it has.
    let three = on(&["HAADF"]);
    p.know_channels(3, &three.channels);
    assert!(p.carry_graph(1, &one, &to(3), &three, 1, &HashSet::new()).is_some());
    assert_eq!(filters_of(&p, (3, 0)), ["gaussian"]);
    // The file left is as it was.
    assert_eq!(filters_of(&p, (1, 0)), ["gaussian"]);
    assert_eq!(filters_of(&p, (1, 1)), ["median"]);
}

#[test]
fn changing_channel_inside_a_file_copies_the_line_until_the_copy_is_changed_or_run() {
    let mut p = panel();
    let info = ImageInfo { w: 64, h: 48, channels: vec!["A".into(), "B".into()], ..Default::default() };
    p.know_channels(1, &info.channels);
    p.begin_list((1, 0));
    let first = p.add_row((1, 0), layer(&p, "gaussian"));
    let slow = p.add_row((1, 0), layer(&p, "patch_pca"));
    let copy = |p: &mut LayerPanel| {
        let (line, slow) = p.copy_line((1, 0), (1, 1))?;
        p.follow.took_line((1, 1), line, 0, 0, &slow);
        Some(slow)
    };
    let waiting = copy(&mut p).unwrap();
    assert_eq!(filters_of(&p, (1, 1)), ["gaussian", "patch_pca"]);
    let ids = |p: &LayerPanel, k| p.as_layers(k).iter().map(|l| l.id).collect::<Vec<u64>>();
    assert!(ids(&p, (1, 1)).iter().all(|id| ![first, slow].contains(id)), "boxes of its own");
    assert_eq!(waiting.len(), 1, "the slow box waits");
    assert_eq!(filters_of(&p, (1, 0)), ["gaussian", "patch_pca"], "the channel left is as it was");
    // A copy left as it was takes the next setting.
    let mut v = p.recipe(1).unwrap().graph().node(BoxId(first)).unwrap().v.clone();
    v[0] = Value::Num(4.0);
    p.set_box(1, first, v);
    assert!(copy(&mut p).is_some());
    let sigma = |p: &LayerPanel| p.as_layers((1, 1))[0].params[0].clone();
    assert_eq!(sigma(&p), Value::Num(4.0));
    // Changed by hand, it is the channel's own.
    let mine = ids(&p, (1, 1))[0];
    let mut v = p.recipe(1).unwrap().graph().node(BoxId(mine)).unwrap().v.clone();
    v[0] = Value::Num(9.0);
    p.set_box(1, mine, v);
    assert!(copy(&mut p).is_none());
    assert_eq!(sigma(&p), Value::Num(9.0));
    // A channel with a line of its own, never copied onto, keeps it.
    let mut q = panel();
    q.know_channels(2, &info.channels);
    q.begin_list((2, 0));
    q.add_row((2, 0), layer(&q, "gaussian"));
    q.begin_list((2, 1));
    let own = q.add_row((2, 1), layer(&q, "median"));
    assert!(q.copy_line((2, 0), (2, 1)).is_none());
    assert_eq!(ids(&q, (2, 1)), [own]);
}
