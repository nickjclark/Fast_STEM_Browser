use super::*;
use fsb_engine::graph::{FilterBox, InRef};
use fsb_engine::filters::ImageInfo;

fn panel() -> LayerPanel {
    LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default())
}


fn layer(p: &LayerPanel, id: &str) -> Layer {
    let info = ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() };
    Layer::new(p.reg.get(id).unwrap(), &info)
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
        let r = p.book.recipes.get_mut(&1).unwrap();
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
        let r = p.book.recipes.get_mut(&1).unwrap();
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
    p.book.recipes.get_mut(&1).unwrap().edit(|g| {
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

