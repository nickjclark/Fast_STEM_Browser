use super::*;
use crate::graph::{DataKind, Mix};
use crate::lattice::LatticeKind;
use crate::filters::{Layer, bragg};
use crate::n2v::filter::{Model, Noise2Void};

fn info() -> ImageInfo {
    ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), channels: vec!["HAADF".into(), "DF".into()], ..Default::default() }
}

fn layer(id: &str) -> Layer {
    Layer::new(Registry::builtin().get(id).unwrap(), &info())
}

fn boxed(id: &str) -> Node {
    let def = Boxes::builtin().get(id).unwrap();
    let v = def.params(&[]).into_iter().map(|d| d.default).collect();
    Node::new(What::Box(def), v)
}

/// Through text, as on disk, and back.
fn round(r: &Recipe, hooks: &Hooks) -> Recipe {
    let text = r.to_json(hooks).to_string();
    Recipe::from_json(&serde_json::from_str(&text).unwrap(), &Boxes::builtin(), hooks).unwrap()
}

fn same(r: &Recipe) -> Recipe {
    let back = round(r, &Hooks::plain());
    assert_eq!(back.fingerprint(), r.fingerprint());
    assert_eq!(back.graph().nodes().len(), r.graph().nodes().len());
    assert_eq!(back.graph().wires().len(), r.graph().wires().len());
    back
}

#[test]
fn pca_and_nmf_saved_before_poisson_and_the_zero_level_load_with_their_defaults() {
    for id in ["fourd_pca", "fourd_nmf", "spectrum_pca", "spectrum_nmf"] {
        let (mut g, _) = Graph::of_file(FileSpec::Follow);
        let mut node = boxed(id);
        node.v[0] = Value::Num(5.0);
        g.add(node);
        let mut j = Recipe::new(g).to_json(&Hooks::plain());
        let settings = j["boxes"][1]["settings"].as_object_mut().unwrap();
        for key in ["poisson", "zero_level", "level"] {
            settings.remove(key);
        }
        let back = Recipe::from_json(&j, &Boxes::builtin(), &Hooks::plain()).unwrap();
        let n = back.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == id)).unwrap();
        let What::Box(def) = &n.what else { unreachable!() };
        let labels: Vec<&str> = def.params(&[]).iter().map(|d| d.label).collect();
        let at = |l: &str| labels.iter().position(|x| *x == l).unwrap();
        assert_eq!(n.v.len(), labels.len());
        assert_eq!(n.v[0].num(), 5.0);
        assert_eq!(n.v[at("Poisson")].choice(), id.ends_with("nmf") as usize, "{id}");
        if id.starts_with("spectrum") {
            assert_eq!((n.v[at("Zero level")].choice(), n.v[at("Level")].num()), (0, 0.0));
        }
    }
}

#[test]
fn a_4d_filters_box_saved_before_heal_loads_with_heal_off() {
    let (mut g, _) = Graph::of_file(FileSpec::Follow);
    let mut node = boxed("prepare");
    node.v[1] = Value::Choice(1);
    g.add(node);
    let mut j = Recipe::new(g).to_json(&Hooks::plain());
    assert!(j["boxes"][1]["settings"].as_object_mut().unwrap().remove("heal").is_some());
    let back = Recipe::from_json(&j, &Boxes::builtin(), &Hooks::plain()).unwrap();
    let n = back.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == "prepare")).unwrap();
    assert_eq!(n.v.len(), 6);
    assert_eq!((n.v[1].choice(), n.v[5].choice()), (1, 0));
}

#[test]
fn a_line_with_a_with_wire_comes_back() {
    let mut with = layer("blend");
    let at = with.filter.params(&info()).iter().position(|d| matches!(d.kind, Kind::Level)).unwrap();
    with.params[at] = Value::Choice(1);
    let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer("gaussian"), layer("median"), with]);
    let mut r = Recipe::new(g);
    let channel = OutRef::new(r.graph().nodes()[0].id, "HAADF");
    r.set_end(channel, end.clone());
    r.show(Some(end));
    let back = same(&r);
    assert_eq!(back.graph().wires().iter().filter(|w| w.to.input == FilterBox::SECOND).count(), 1);
    assert!(back.shown().is_some());
    // New numbers for every box.
    assert!(back.graph().nodes().iter().all(|n| r.graph().node(n.id).is_none()));
}

#[test]
fn a_mix_of_three_wires_keeps_their_settings() {
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let mix = boxed("mix");
    let id = mix.id;
    g.add(mix);
    let to = InRef { node: id, input: Mix::IN };
    for key in ["HAADF", "DF", "HAADF"] {
        g.connect(OutRef::new(f, key), DataKind::Image, to).unwrap();
    }
    g.set_wire(to, 0, vec![Value::Num(1.5), Value::Choice(0), Value::Num(f64::NAN), Value::Num(2.0)]);
    g.set_wire(to, 1, vec![Value::Num(3.0), Value::Choice(1), Value::Num(f64::NAN), Value::Num(f64::NAN)]);
    g.set_wire(to, 2, vec![Value::Num(0.0), Value::Choice(1), Value::Num(0.25), Value::Num(f64::NAN)]);
    let mut r = Recipe::new(g);
    r.show(Some(OutRef::new(id, Mix::RESULT)));
    let back = same(&r);
    let mix = back.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == "mix")).unwrap().id;
    let read: Vec<_> = back.graph().wires_into(InRef { node: mix, input: Mix::IN }).iter().map(|w| (w.from.output.clone(), w.v.clone())).collect();
    let was: Vec<_> = r.graph().wires().iter().map(|w| (w.from.output.clone(), w.v.clone())).collect();
    assert_eq!(read.len(), 3);
    for (a, b) in read.iter().zip(&was) {
        assert_eq!(a.0, b.0);
        assert_eq!(format!("{:?}", a.1), format!("{:?}", b.1));
    }
}

#[test]
fn a_fork_a_broken_wire_and_a_second_file_come_back() {
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    let other = Node::new(What::File(FileSpec::Fixed(FileId { key: 4, path: PathBuf::from("b.emd"), version: 2 })), Vec::new());
    let o = other.id;
    g.add(other);
    let end = g.add_chain(OutRef::new(f, "HAADF"), &[layer("gaussian")]);
    g.add_chain(end.clone(), &[layer("median")]);
    g.add_chain(end, &[layer("local_wiener")]);
    // A wire from a channel the box doesn't have.
    let tail = g.add_chain(OutRef::new(o, "Gone"), &[layer("gaussian")]);
    let mut r = Recipe::new(g);
    r.set_end(OutRef::new(f, "HAADF"), tail);
    let back = same(&r);
    assert!(back.graph().wires().iter().any(|w| w.from.output == "Gone"));
    assert!(back.graph().nodes().iter().any(|n| matches!(&n.what, What::File(FileSpec::Fixed(f)) if f.path == PathBuf::from("b.emd") && f.version == 2)));
}

#[test]
fn a_bragg_with_two_lattices_comes_back() {
    let mut b = layer("bragg");
    b.params[bragg::OBJECTS] = bragg::with_rest(
        &[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true), bragg::Object::lattice(LatticeKind::Rectangular, [[0.2, 0.0], [0.0, 0.25]], 1, true)],
        true,
    );
    b.params[bragg::OUTPUT] = Value::Choice(bragg::lattice_output(2));
    let (mut g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[b]);
    let tail = g.add_chain(OutRef::new(end.node, &end.output), &[layer("gaussian")]);
    let mut r = Recipe::new(g);
    r.show(Some(tail));
    let back = same(&r);
    let node = back.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.id() == "bragg")).unwrap();
    assert_eq!(bragg::objects(&node.v[bragg::OBJECTS]).len(), 2);
}

#[test]
fn a_noise2void_names_its_model_and_comes_back_with_it_through_the_hooks() {
    let model = Model::new("run 3".into(), crate::n2v::stand_in::model_file(&json!({ "steps_done": 400 })), json!({ "steps_done": 400 }));
    crate::n2v::filter::set_file(model.uid, PathBuf::from("some/where/run3.safetensors"));
    let mut n2v = layer("noise2void");
    n2v.filter = Arc::new(Noise2Void::with(model.clone()));
    let (g, _) = Graph::of_list(FileSpec::Follow, "HAADF", &[n2v]);
    let r = Recipe::new(g);
    let kept = model.clone();
    let read_refs = std::sync::Mutex::new(Vec::new());
    let read = |j: &Json| {
        read_refs.lock().unwrap().push(j.clone());
        (j["id"].as_u64() == Some(kept.uid)).then(|| Arc::new(Noise2Void::with(kept.clone())) as Arc<dyn Filter>)
    };
    let hooks = Hooks { model_from: &read, list: None };
    let text = r.to_json(&hooks);
    let boxed = text["boxes"].as_array().unwrap().iter().find(|b| b["id"] == "noise2void").unwrap();
    assert_eq!(boxed["model"], json!({ "name": "run3", "id": model.uid, "path": "some/where/run3.safetensors" }));
    let back = round(&r, &hooks);
    assert_eq!(read_refs.lock().unwrap().len(), 1);
    assert_eq!(back.fingerprint(), r.fingerprint());
    let f = back.graph().nodes().iter().find_map(|n| if let What::Box(d) = &n.what { d.as_filter().filter(|f| f.model().is_some()) } else { None }).unwrap();
    assert_eq!(f.model().unwrap().name, "run 3");
    // The model gone: the box comes back without it, and says nothing but what the hook gives.
    let gone = |_: &Json| None;
    let back = round(&r, &Hooks { model_from: &gone, list: None });
    assert!(back.graph().nodes().iter().all(|n| !matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.model().is_some()))));
}

#[test]
fn what_cannot_be_read_is_an_error() {
    let (g, _) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer("gaussian")]);
    let r = Recipe::new(g);
    let good = r.to_json(&Hooks::plain());
    let read = |j: &Json| Recipe::from_json(j, &Boxes::builtin(), &Hooks::plain());

    let mut unknown = good.clone();
    unknown["boxes"][1]["id"] = json!("no_such_box");
    assert!(read(&unknown).err().unwrap().to_string().contains("no_such_box"));

    let mut wrong = good.clone();
    let key = wrong["boxes"][1]["settings"].as_object().unwrap().keys().next().unwrap().clone();
    wrong["boxes"][1]["settings"][&key] = json!({ "choice": 1 });
    assert!(read(&wrong).err().unwrap().to_string().contains(&key));

    // A setting the record lacks is its default.
    let mut lacking = good.clone();
    lacking["boxes"][1]["settings"] = json!({});
    assert_eq!(read(&lacking).unwrap().fingerprint(), r.fingerprint());

    let mut looped = good.clone();
    looped["wires"].as_array_mut().unwrap().push(json!({ "from": { "box": 1, "output": "result" }, "to": { "box": 1, "input": "image" }, "settings": {} }));
    assert!(read(&looped).err().unwrap().to_string().contains("loop"));
    let (g, _) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer("gaussian"), layer("median")]);
    let mut round_about = Recipe::new(g).to_json(&Hooks::plain());
    round_about["wires"].as_array_mut().unwrap().push(json!({ "from": { "box": 2, "output": "result" }, "to": { "box": 1, "input": "image" }, "settings": {} }));
    assert!(read(&round_about).err().unwrap().to_string().contains("loop"));

    let mut newer = good;
    newer["graph_version"] = json!(VERSION + 1);
    assert!(read(&newer).err().unwrap().to_string().contains("newer"));
}

#[test]
fn a_list_from_a_saved_file_loads_as_a_line_like_add_chain_makes() {
    let mut a = layer("gaussian");
    a.params[0] = Value::Num(2.5);
    let mut b = layer("median");
    b.on = false;
    let layers = [a, b, layer("local_wiener")];
    let (g, channel, end) = {
        let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &layers);
        let c = OutRef::new(g.nodes()[0].id, "HAADF");
        (g, c, end)
    };
    let mut want = Recipe::new(g);
    want.set_end(channel, end.clone());
    let g = want.graph().clone();
    let record = crate::export::recipe_of(&g, &end, &info()).unwrap().to_json();
    let reg = Registry::builtin();
    let info = info();
    let hooks = Hooks { list: Some(OldList { reg: &reg, info: &info, channel: "HAADF" }), ..Hooks::plain() };
    let got = Recipe::from_json(&record, &Boxes::builtin(), &hooks).unwrap();
    assert_eq!(got.fingerprint(), want.fingerprint());
    assert!(Recipe::from_json(&record, &Boxes::builtin(), &Hooks::plain()).is_err());
}

/// The forms of record that earlier versions wrote, each as the JSON text they wrote (small, made here).
mod old_records {
    use super::*;
    use crate::filters::bragg;

    fn read_list(j: &Json, info: &ImageInfo) -> Result<Recipe, Load> {
        let reg = Registry::builtin();
        let hooks = Hooks { list: Some(OldList { reg: &reg, info, channel: "HAADF" }), ..Hooks::plain() };
        Recipe::from_json(j, &Boxes::builtin(), &hooks)
    }

    fn list_record() -> Json {
        json!({"recipe_version": 2, "layers": [
            {"filter": "gaussian", "on": true, "settings": {"sigma": {"num": 2.5}}},
            {"filter": "median", "on": false, "settings": {}},
        ]})
    }

    fn filter_ids(r: &Recipe) -> Vec<&'static str> {
        r.graph().nodes().iter().filter_map(|n| match &n.what { What::Box(d) => d.as_filter().map(|f| f.id()), _ => None }).collect()
    }

    #[test]
    fn a_list_record_loads_as_a_line_on_the_channel() {
        let got = read_list(&list_record(), &info()).unwrap();
        assert_eq!(filter_ids(&got), ["gaussian", "median"]);
        let mut a = layer("gaussian");
        a.params[0] = Value::Num(2.5);
        let mut b = layer("median");
        b.on = false;
        let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[a, b]);
        let mut want = Recipe::new(g);
        want.set_end(OutRef::new(want.graph().nodes()[0].id, "HAADF"), end);
        assert_eq!(got.fingerprint(), want.fingerprint());
    }

    #[test]
    fn a_graph_record_loads_as_it_was_written() {
        let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer("gaussian"), layer("local_wiener")]);
        let mut r = Recipe::new(g);
        r.set_end(OutRef::new(r.graph().nodes()[0].id, "HAADF"), end);
        let text = r.to_json(&Hooks::plain()).to_string();
        let got = Recipe::from_json(&serde_json::from_str(&text).unwrap(), &Boxes::builtin(), &Hooks::plain()).unwrap();
        assert_eq!(got.fingerprint(), r.fingerprint());
        assert_eq!(filter_ids(&got), ["gaussian", "local_wiener"]);
    }

    #[test]
    fn an_old_filters_file_is_a_list_record_with_its_version_and_loads_for_the_channel_on_screen() {
        let text = r#"{"recipe_version": 2, "layers": [{"filter": "gaussian", "on": true, "settings": {"sigma": {"num": 1.5}}}]}"#;
        let got = read_list(&serde_json::from_str(text).unwrap(), &info()).unwrap();
        assert_eq!(filter_ids(&got), ["gaussian"]);
        let (n, v) = got.graph().nodes().iter().find_map(|n| matches!(&n.what, What::Box(_)).then(|| (n.id, n.v.clone()))).unwrap();
        assert_eq!((n.0 > 0, v[0].num()), (true, 1.5));
        // Without an image to put it on, or without its version, it is refused.
        assert!(Recipe::from_json(&serde_json::from_str(text).unwrap(), &Boxes::builtin(), &Hooks::plain()).err().unwrap().to_string().contains("only be read for an image"));
        let unversioned = json!({"layers": [{"filter": "gaussian", "on": true, "settings": {}}]});
        assert!(matches!(read_list(&unversioned, &info()), Err(Load::NotFilters)));
        let newer = json!({"recipe_version": fsb_save::RECIPE_VERSION + 1, "layers": []});
        assert!(matches!(read_list(&newer, &info()), Err(Load::Newer)));
    }

    #[test]
    fn a_renamed_filter_and_old_setting_names_are_read_as_what_they_became() {
        let info = ImageInfo { w: 64, h: 64, channels: vec!["HAADF".into(), "DF".into()], ..Default::default() };
        let lattice = bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.1]], 1, true);
        let Value::Weights(w) = bragg::to_value(&[lattice]) else { unreachable!() };
        let text = json!({"recipe_version": 2, "layers": [
            {"filter": "wiener", "on": true, "settings": {}},
            {"filter": "mix", "on": true, "settings": {"weights": {"weights": [0.25, 0.75]}}},
            {"filter": "bragg", "on": true, "settings": {"aperture": {"num": 6.0}, "apertures": {"weights": w}, "output": {"choice": 2}}},
        ]});
        let got = read_list(&text, &info).unwrap();
        assert_eq!(filter_ids(&got), ["fourier_noise", "channel_mix", "bragg"]);
        let params = |id: &str| got.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.id() == id))).unwrap().v.clone();
        assert_eq!(params("fourier_noise")[crate::filters::basic::FOURIER_METHOD].choice(), 0);
        assert_eq!(params("channel_mix")[0], Value::Weights(vec![0.25, 0.75]));
        assert_eq!((params("bragg")[bragg::RADIUS].num(), params("bragg")[bragg::OUTPUT].choice()), (6.0, 0));
    }

    #[test]
    fn a_list_record_read_then_written_is_a_graph_record_that_loads_again() {
        let got = read_list(&list_record(), &info()).unwrap();
        let written = got.to_json(&Hooks::plain());
        assert!(written.get("boxes").is_some() && written.get("layers").is_none());
        let again = Recipe::from_json(&written, &Boxes::builtin(), &Hooks::plain()).unwrap();
        assert_eq!(again.fingerprint(), got.fingerprint());
    }
}
