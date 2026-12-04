use super::*;
use fsb_save::RecipeValue;
use crate::filters::Registry;

#[test]
fn a_hand_set_pixel_size_goes_on_both_axes_in_nm() {
    let info = SourceInfo { x: reader::Cal { scale: 3.0, offset: 1.0, unit: "px".into() }, ..Default::default() };
    let got = hand_calibrated(info.clone(), Some(0.02));
    assert_eq!((got.x.scale, got.y.scale, got.x.unit.as_str(), got.y.unit.as_str(), got.x.offset), (0.02, 0.02, "nm", "nm", 0.0));
    assert_eq!(hand_calibrated(info, None).x.scale, 3.0);
}

#[test]
fn a_crash_inside_a_save_becomes_a_failure() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let text: Result<(), String> = guarded(|| panic!("no such frame"));
    let other: Result<(), String> = guarded(|| std::panic::panic_any(7));
    std::panic::set_hook(hook);
    assert_eq!(text.unwrap_err(), "it stopped unexpectedly (no such frame)");
    assert_eq!(other.unwrap_err(), "it stopped unexpectedly");
    assert_eq!(guarded(|| Ok(3)), Ok(3));
    assert_eq!(guarded::<()>(|| Err("Cancelled".into())), Err("Cancelled".to_string()));
}

fn capture(name: &str, key: u64, channel: usize, frame: usize) -> Capture {
    let info = ImageInfo { w: 2, h: 1, channels: vec!["A".into(), "B".into()], channel, ..Default::default() };
    let layers = vec![Layer::new(Registry::builtin().get("gaussian").unwrap(), &info)];
    let mut c = Capture {
        file: PathBuf::from(name),
        file_key: key,
        channel,
        frame,
        nframes: 4,
        info,
        data: Arc::new(vec![key as f32; 8]),
        graph: Arc::new(Graph::default()),
        out: OutRef::new(BoxId(0), ""),
        files: Arc::new(OnDisk::new()),
        following: None,
        finished: vec![None; 4],
        held: Vec::new(),
        total_frames: 4,
        shows_processed: true,
        look: fsb_colormaps::Look::plain(Colormap::INFERNO, 1.0, 2.0),
        unseen: fsb_colormaps::Look::plain(Colormap::INFERNO, 0.0, 0.0),
        percentiles: (1.0, 99.0),
        removed: fsb_colormaps::Look { map: Colormap::ICEBURN, lo: 0.0, hi: 0.0, gamma: 1.0, mode: fsb_colormaps::Mode::Diverging },
        threads: 2,
        made: None,
        pixel_size: None,
        line_end: OutRef::new(BoxId(0), ""),
        choices: Vec::new(),
        own_type: "uint16".into(),
    };
    c.set_list(&layers);
    c
}

#[test]
fn tiff_choices_name_each_type_with_its_loss_and_size() {
    let mut c = capture("a.emd", 1, 0, 0);
    c.info.w = 64;
    c.info.h = 64;
    c.nframes = 1;
    c.total_frames = 1;
    c.data = Arc::new((0..64 * 64).map(|i| (i % 3000) as f32).collect());
    let layers = c.layers();
    c.set_list(&layers);
    // A 16-bit file as it is: its own type and 32-bit float, nothing lost by either.
    let ch = tiff_choices(&c, What::Original);
    assert_eq!(ch.iter().map(|c| (c.ty, c.type_name)).collect::<Vec<_>>(), [(TiffType::Own, "uint16"), (TiffType::Float32, "float32")]);
    assert_eq!(ch[0].label(), "uint16 (0% information loss, 0.0 MB)");
    assert_eq!((ch[0].bytes, ch[1].bytes, ch[1].loss_pct), (8192, 16384, 0.0));
    // 32-bit counts above 2^24 lose their last bits as floats; scaled to 16 bits, more.
    c.own_type = "uint32".into();
    c.data = Arc::new((0..64 * 64).map(|i| 3.0e7 + (i * 977) as f32).collect());
    let ch = tiff_choices(&c, What::Original);
    assert_eq!(ch.iter().map(|c| c.ty).collect::<Vec<_>>(), [TiffType::Own, TiffType::Float32, TiffType::Scaled16]);
    assert!(ch[1].loss_pct > 0.0 && ch[1].loss_pct < ch[2].loss_pct, "{ch:?}");
    // 64-bit floats and signed bytes go as 32-bit floats, which ImageJ reads.
    for (t, want) in [("float64", "float32"), ("int8", "float32"), ("int16", "int16")] {
        c.own_type = t.into();
        assert_eq!(tiff_choices(&c, What::Original)[0].type_name, want, "{t}");
    }
    c.own_type = "uint32".into();
    // 32-bit counts that fit 16 bits lose nothing either way.
    c.data = Arc::new((0..64 * 64).map(|i| (i % 5000) as f32).collect());
    assert!(tiff_choices(&c, What::Original).iter().all(|c| c.loss_pct == 0.0));
    // A filtered result is 32-bit float; 16-bit scaled rounds it.
    c.data = Arc::new((0..64 * 64).map(|i| (i as f32 * 0.37).sin()).collect());
    c.finished = vec![Some(c.data.clone())];
    let ch = tiff_choices(&c, What::Processed);
    assert_eq!(ch.iter().map(|c| (c.ty, c.type_name)).collect::<Vec<_>>(), [(TiffType::Own, "float32"), (TiffType::Scaled16, "uint16")]);
    assert!(ch[1].loss_pct > 0.0 && ch[1].loss_pct < 0.01, "{}", ch[1].label());
    assert!(ch[1].label().starts_with("uint16, scaled (0.00"), "{}", ch[1].label());
    // With no filtered result made yet, the loss isn't guessed from the unfiltered image.
    c.finished = vec![None];
    let gaussian = Layer::new(Registry::builtin().get("gaussian").unwrap(), &c.info);
    c.set_list(&[gaussian]);
    let ch = tiff_choices(&c, What::Processed);
    assert!(ch[1].loss_pct.is_nan() && ch[1].label() == "uint16, scaled (loss not known yet, 0.0 MB)", "{}", ch[1].label());
    let big = TiffChoice { ty: TiffType::Own, type_name: "float32", scaled: false, loss_pct: 2.345, bytes: 3_400_000_000 };
    assert_eq!(big.label(), "float32 (2.3% information loss, 3.4 GB)");
}

#[test]
fn a_save_is_of_what_was_chosen_whatever_is_selected_later() {
    let chosen = capture("first.dm4", 1, 1, 3);
    // The user moves on to another image while the file dialog is open.
    let _now_on_screen = capture("second.dm4", 2, 0, 0);
    let r = chosen.request(Format::Hspy, What::Processed, false, PathBuf::from("out.hspy"), IfExists::Replace, false);
    assert_eq!((r.file.to_str(), r.file_key, r.channel, r.frame), (Some("first.dm4"), 1, 1, 3));
    assert!(Arc::ptr_eq(&r.data, &chosen.data));
    assert!(Arc::ptr_eq(&r.graph, &chosen.graph) && r.out == chosen.out);
}

/// A layer that fails on the frame whose pixels hold this value.
struct FailsOn(f32);
impl crate::filters::Filter for FailsOn {
    fn id(&self) -> &'static str {
        "fails_on"
    }
    fn name(&self) -> &'static str {
        "Test filter"
    }
    fn params(&self, _: &ImageInfo) -> Vec<crate::filters::ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &crate::filters::Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &crate::filters::Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &crate::filters::Plane, _: &crate::filters::Params, _: &crate::filters::Cx) -> Result<Vec<f32>, crate::filters::FilterError> {
        if p.data[0] == self.0 {
            return Err(crate::filters::FilterError::Msg("no peaks found".into()));
        }
        Ok(p.data.iter().map(|v| v + 100.0).collect())
    }
}

fn failing_request() -> Request {
    let info = ImageInfo { w: 2, h: 1, channels: vec!["A".into()], ..Default::default() };
    let layers = vec![Layer::new(Arc::new(FailsOn(2.0)), &info)];
    let mut c = Capture {
        file: PathBuf::from("none.dm4"),
        file_key: 1,
        channel: 0,
        frame: 0,
        nframes: 3,
        info,
        data: Arc::new(vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0]),
        graph: Arc::new(Graph::default()),
        out: OutRef::new(BoxId(0), ""),
        files: Arc::new(OnDisk::new()),
        following: None,
        finished: vec![None; 3],
        held: Vec::new(),
        total_frames: 3,
        shows_processed: true,
        look: fsb_colormaps::Look::plain(Colormap::GREY, 0.0, 1.0),
        unseen: fsb_colormaps::Look::plain(Colormap::GREY, 0.0, 0.0),
        percentiles: (1.0, 99.0),
        removed: fsb_colormaps::Look { map: Colormap::ICEBURN, lo: 0.0, hi: 0.0, gamma: 1.0, mode: fsb_colormaps::Mode::Diverging },
        threads: 1,
        made: None,
        pixel_size: None,
        line_end: OutRef::new(BoxId(0), ""),
        choices: Vec::new(),
        own_type: "uint16".into(),
    };
    c.set_list(&layers);
    c.request(Format::Hspy, What::Processed, false, PathBuf::from("never.hspy"), IfExists::Refuse, false)
}

#[test]
fn a_failed_layer_stops_the_save_and_names_the_layer_and_frame() {
    let r = failing_request();
    let e = process_frames(&r, 0..3, 3, &Arc::new(AtomicBool::new(false)), &Arc::new(Mutex::new((0.0, String::new()))), 0.8).err().expect("the save must stop");
    assert!(e.contains("Test filter") && e.contains("frame 3 of 3") && e.contains("no peaks found"), "{e}");
}

/// An image's `ImageList` entry with these X and Y pixel sizes in `plane info`, one per frame.
fn planes(sizes: &[(f64, f64)]) -> openreadout_em::dm::TagGroup {
    use openreadout_em::dm::{Tag, TagGroup, TagValue};
    let data = |v: Value| Tag::Data(TagValue::Json(v));
    let group = |e: Vec<(&str, Tag)>| Tag::Group(TagGroup { entries: e.into_iter().map(|(n, t)| (n.to_string(), t)).collect() });
    let axis = |s: f64| group(vec![("scale", data(json!(s))), ("unit", data(json!("nm"))), ("origin", data(json!(0.0)))]);
    let entries = sizes.iter().map(|&(x, y)| (String::new(), group(vec![("calibration", group(vec![("X", axis(x)), ("Y", axis(y))]))]))).collect();
    let list = Tag::Group(TagGroup { entries });
    TagGroup { entries: vec![("ImageTags".to_string(), group(vec![("plane info", list)]))] }
}

#[test]
fn a_stack_whose_frames_disagree_is_not_given_one_of_their_scales() {
    let c = reader::dm_calibration(&[], Some(&planes(&[(0.05, 0.05), (0.07, 0.07)])));
    assert_eq!(c, reader::Calibration::default());
        // A stack calibrated in plane info gets both axes.
    {
        let c = reader::dm_calibration(&[], Some(&planes(&[(0.05, 0.06)])));
        assert_eq!((c.x.scale, c.y.scale, c.x.unit.as_str(), c.y.unit.as_str()), (0.05, 0.06, "nm", "nm"));

    }
}

#[test]
fn saved_settings_are_stored_by_name_with_a_format_version() {
    let info = ImageInfo { w: 8, h: 8, channels: vec!["A".into()], ..Default::default() };
    let layers = vec![Layer::new(Registry::builtin().get("gaussian").unwrap(), &info)];
    let (g, out) = Graph::of_list(crate::graph::FileSpec::Follow, "A", &layers);
    let v = recipe_of(&g, &out, &info).unwrap().to_json();
    assert_eq!(v["recipe_version"], 2);
    let names: Vec<String> = layers[0].filter.params(&info).iter().map(|d| d.key()).collect();
    assert!(!names.is_empty() && names.iter().all(|k| v["layers"][0]["settings"].get(k).is_some()), "{v}");
}

#[test]
fn moving_a_setting_does_not_change_what_is_stored() {
    struct TwoSettings(bool);
    impl crate::filters::Filter for TwoSettings {
        fn id(&self) -> &'static str {
            "two"
        }
        fn name(&self) -> &'static str {
            "Two"
        }
        fn params(&self, _: &ImageInfo) -> Vec<crate::filters::ParamDef> {
            let def = |label| crate::filters::ParamDef { label, kind: crate::filters::Kind::Typed { min: 0.0, max: 9.0, suffix: "" }, default: LayerValue::Num(0.0), show_if: None };
            if self.0 { vec![def("Low cut"), def("High cut")] } else { vec![def("High cut"), def("Low cut")] }
        }
        fn summary(&self, _: &crate::filters::Params, _: &ImageInfo) -> String {
            String::new()
        }
        fn reach(&self, _: &crate::filters::Params, _: &ImageInfo) -> Option<usize> {
            None
        }
        fn apply(&self, p: &crate::filters::Plane, _: &crate::filters::Params, _: &crate::filters::Cx) -> Result<Vec<f32>, crate::filters::FilterError> {
            Ok(p.data.to_vec())
        }
    }
    let info = ImageInfo::default();
    let mut a = Layer::new(Arc::new(TwoSettings(true)), &info);
    a.params = vec![LayerValue::Num(1.0), LayerValue::Num(2.0)];
    let mut b = Layer::new(Arc::new(TwoSettings(false)), &info);
    b.params = vec![LayerValue::Num(2.0), LayerValue::Num(1.0)];
    let record = |l: Layer| {
        let (g, out) = Graph::of_list(crate::graph::FileSpec::Follow, "A", &[l]);
        recipe_of(&g, &out, &info).unwrap()
    };
    assert_eq!(record(a), record(b));
}

#[test]
fn a_saved_record_of_filters_comes_back_and_old_bragg_settings_mean_what_they_did() {
    use crate::lattice::LatticeKind;
    use crate::filters::bragg::{self, Object};
    let reg = Registry::builtin();
    let info = ImageInfo { w: 64, h: 64, ..Default::default() };
    let lattice = |f: f64, keep: bool| Object::lattice(LatticeKind::Rectangular, [[f, 0.0], [0.0, f]], 1, keep);
    let old = vec![lattice(0.1, true), Object::spot([0.3, 0.1], false), lattice(0.15, false)];
    let LayerValue::Weights(w) = bragg::to_value(&old) else { unreachable!() };
    // As a file saved before the switches stored it: Output was Lattice 2.
    let text = serde_json::json!({"recipe_version": 2, "layers": [
        {"filter": "gaussian", "on": true, "settings": {"sigma": {"num": 1.5}}},
        {"filter": "bragg", "on": false, "settings": {"aperture": {"num": 6.0}, "apertures": {"weights": w}, "softness": {"num": 0.25}, "output": {"choice": 2}}},
    ]});
    let recipe = Recipe::from_json(&text).unwrap();
    let layers = layers_of_recipe(&recipe, &reg, &info).unwrap();
    assert_eq!((layers[0].filter.id(), layers[1].filter.id(), layers[1].on), ("gaussian", "bragg", false));
    let v = &layers[1].params;
    assert_eq!((v[bragg::RADIUS].num(), v[bragg::SOFT].num(), v[bragg::OUTPUT].choice()), (6.0, 0.25, 0));
    assert_eq!(bragg::objects(&v[bragg::OBJECTS]).iter().map(|o| o.on).collect::<Vec<_>>(), [false, false, true]);
    assert!(!bragg::rest_on(&v[bragg::OBJECTS]));
    // Old The rest: only the rest on.
    let mut rest = recipe.clone();
    rest.layers[1].settings.insert("output".into(), RecipeValue::Choice(5));
    let v = &layers_of_recipe(&rest, &reg, &info).unwrap()[1].params;
    assert!(bragg::objects(&v[bragg::OBJECTS]).iter().all(|o| !o.on) && bragg::rest_on(&v[bragg::OBJECTS]));
    // Saved now, it comes back as it was.
    let mut now = Layer::new(reg.get("bragg").unwrap(), &info);
    now.params[bragg::OBJECTS] = bragg::with_rest(&old, true);
    let (mut g, f) = Graph::of_file(crate::graph::FileSpec::Follow);
    let end = g.add_chain(OutRef::new(f, "HAADF"), std::slice::from_ref(&now));
    let back = layers_of_recipe(&recipe_of(&g, &end, &info).unwrap(), &reg, &info).unwrap();
    assert_eq!(back[0].params, now.params);
    // A filter that has gone, or a setting of another kind, is refused.
    let mut gone = recipe.clone();
    gone.layers[0].filter = "no_such_filter".into();
    assert!(layers_of_recipe(&gone, &reg, &info).is_err());
    let mut wrong = recipe;
    wrong.layers[0].settings.insert("sigma".into(), RecipeValue::Choice(1));
    assert!(layers_of_recipe(&wrong, &reg, &info).is_err());
}

#[test]
fn a_record_that_names_channel_mix_as_mix_comes_back_as_channel_mix() {
    let reg = Registry::builtin();
    let info = ImageInfo { w: 64, h: 64, channels: vec!["A".into(), "B".into()], ..Default::default() };
    let text = serde_json::json!({"recipe_version": 2, "layers": [
        {"filter": "mix", "on": true, "settings": {"weights": {"weights": [0.25, 0.75]}}},
    ]});
    let layers = layers_of_recipe(&Recipe::from_json(&text).unwrap(), &reg, &info).unwrap();
    assert_eq!((layers[0].filter.id(), layers[0].params.clone()), ("channel_mix", vec![LayerValue::Weights(vec![0.25, 0.75])]));
}

#[test]
fn a_record_of_the_fft_filter_from_before_its_output_was_a_setting_reads_back_at_the_result() {
    let reg = Registry::builtin();
    let info = ImageInfo { w: 64, h: 64, ..Default::default() };
    let text = serde_json::json!({"recipe_version": 2, "layers": [
        {"filter": "fft", "on": true, "settings": {"keep": {"choice": 1}, "sharpness": {"num": 3.0}}},
    ]});
    let layers = layers_of_recipe(&Recipe::from_json(&text).unwrap(), &reg, &info).unwrap();
    let v = &layers[0].params;
    assert_eq!((v.len(), v[0].choice(), v[1].num(), v[4].choice()), (5, 1, 3.0, 0));
    // And the filter's record is written with its Output, which reads back as it was.
    let (g, end) = Graph::of_list(crate::graph::FileSpec::Follow, "A", &layers);
    let back = layers_of_recipe(&recipe_of(&g, &end, &info).unwrap(), &reg, &info).unwrap();
    assert_eq!(back[0].params, layers[0].params);
}

#[test]
fn a_strain_record_without_spots_takes_them_from_the_lattice_in_its_list() {
    use crate::lattice::LatticeKind;
    use crate::filters::bragg::{self, Object};
    use crate::filters::gpa;
    let reg = Registry::builtin();
    let info = ImageInfo { w: 64, h: 64, ..Default::default() };
    let mut b = Layer::new(reg.get("bragg").unwrap(), &info);
    b.params[bragg::OBJECTS] = bragg::to_value(&[Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.05]], 1, true)]);
    let strain = Layer::new(reg.get("gpa").unwrap(), &info);
    let (g, end) = Graph::of_list(crate::graph::FileSpec::Follow, "HAADF", &[b, strain]);
    let mut recipe = recipe_of(&g, &end, &info).unwrap();
    // A record saved before Strain picked its own spots, with none stored.
    assert!(recipe.layers[1].settings.remove("spots").is_some());
    let back = layers_of_recipe(&recipe, &reg, &info).unwrap();
    assert_eq!(gpa::spots(&back[1].params), Some([[0.1, 0.0], [0.0, 0.05]]));
    // Spots of its own come back as they were.
    recipe.layers[1].settings.insert("spots".into(), RecipeValue::Weights(vec![0.2, 0.0, 0.0, 0.25]));
    let back = layers_of_recipe(&recipe, &reg, &info).unwrap();
    assert_eq!(gpa::spots(&back[1].params), Some([[0.2, 0.0], [0.0, 0.25]]));
}

#[test]
fn each_bragg_output_is_a_file_of_its_own() {
    use crate::lattice::LatticeKind;
    use crate::filters::bragg;
    let mut c = capture("a.dm4", 1, 0, 0);
    let mut b = Layer::new(Registry::builtin().get("bragg").unwrap(), &c.info);
    let lattice = |g| bragg::Object::lattice(LatticeKind::Rectangular, g, 1, true);
    b.params[bragg::OBJECTS] = bragg::to_value(&[lattice([[0.1, 0.0], [0.0, 0.1]]), bragg::Object::spot([0.2, 0.2], false), lattice([[0.15, 0.0], [0.0, 0.15]])]);
    let mut layers = c.layers();
    layers.push(b);
    c.set_list(&layers);
    c.finished = vec![Some(Arc::new(vec![0.0; 2])); 4];
    let rs = c.each_output(Format::Tiff { ty: TiffType::Own }, PathBuf::from("dir/out.tif"), IfExists::Refuse, false);
    let names: Vec<String> = rs.iter().map(|r| r.path.to_string_lossy().replace('\\', "/")).collect();
    assert_eq!(names, ["dir/out.tif", "dir/out_lattice1.tif", "dir/out_lattice2.tif", "dir/out_rest.tif"]);
    let outputs: Vec<usize> = rs.iter().map(|r| r.graph.list(&r.out)[1].params[bragg::OUTPUT].choice()).collect();
    assert_eq!(outputs, [0, bragg::lattice_output(1), bragg::lattice_output(2), bragg::OUTPUT_REST]);
    // Each saves the output it chose: the list ends where the Bragg row now leaves.
    let leaves: Vec<String> = rs.iter().map(|r| r.out.output.clone()).collect();
    assert_eq!(leaves.iter().collect::<std::collections::HashSet<_>>().len(), 4, "{leaves:?}");
    // The output on screen keeps the frames already made and the contrast; the others start
    // afresh, with the same percentiles.
    assert!(rs[0].finished.iter().all(|f| f.is_some()) && rs[0].look.look.lo == 1.0);
    assert!(rs[1..].iter().all(|r| r.finished.is_empty() && r.look.percentiles == Some((1.0, 99.0))));
    // The chosen file was new; the others are never refused part way.
    assert_eq!(rs[0].if_exists, IfExists::Refuse);
    assert!(rs[1..].iter().all(|r| r.if_exists == IfExists::KeepBoth));
    // Switched off, or with only spots: the one save.
    layers[1].on = false;
    c.set_list(&layers);
    assert_eq!(c.each_output(Format::Hspy, PathBuf::from("o.hspy"), IfExists::Replace, false).len(), 1);
    assert_eq!(outputs_of(&c.layers()), None);
}

#[test]
fn each_strain_map_is_a_file_of_its_own() {
    use crate::filters::gpa;
    let mut c = capture("a.dm4", 1, 0, 0);
    let mut layers = c.layers();
    layers.push(Layer::new(Registry::builtin().get("gpa").unwrap(), &c.info));
    c.set_list(&layers);
    let rs = c.each_output(Format::Tiff { ty: TiffType::Own }, PathBuf::from("dir/out.tif"), IfExists::Refuse, false);
    let names: Vec<String> = rs.iter().map(|r| r.path.to_string_lossy().replace('\\', "/")).collect();
    let endings = ["spot1", "spot2", "exx", "eyy", "exy", "rotation", "hydrostatic", "max_shear"];
    assert_eq!(names, endings.map(|e| format!("dir/out_{e}.tif")));
    let outputs: Vec<usize> = rs.iter().map(|r| r.graph.list(&r.out)[1].params[gpa::OUTPUT].choice()).collect();
    assert_eq!(outputs, (0..8).collect::<Vec<_>>());
    let leaves: Vec<String> = rs.iter().map(|r| r.out.output.clone()).collect();
    assert_eq!(leaves, endings);
}

#[test]
fn what_is_on_screen_is_saved_as_it_looks_and_anything_else_in_the_image_s_own_map() {
    use fsb_colormaps::{Look, Mode};
    let mut c = capture("a.dm4", 1, 0, 0);
    // A signed result on screen, the image itself on a log scale.
    c.look = Look { map: Colormap::ICEBURN, lo: -2.0, hi: 2.0, gamma: 0.5, mode: Mode::Diverging };
    c.unseen = Look { map: Colormap::TORCH, lo: 0.0, hi: 0.0, gamma: 0.8, mode: Mode::Log };
    let shown = c.request(Format::Png, What::Processed, false, PathBuf::from("o.png"), IfExists::Refuse, true);
    assert!(shown.look.look == c.look && shown.look.percentiles.is_none());
    let other = c.request(Format::Png, What::Original, false, PathBuf::from("o.png"), IfExists::Refuse, true);
    assert!(other.look.look == c.unseen && other.look.percentiles == Some((1.0, 99.0)));
    let opt = other.look.options(None);
    assert!(opt.mode == Mode::Log && opt.gamma == 0.8 && opt.contrast == Contrast::Percentile { low: 1.0, high: 99.0 });
}

#[test]
fn a_removed_output_is_saved_in_the_two_sided_map() {
    use fsb_colormaps::Mode;
    let mut c = capture("a.dm4", 1, 0, 0);
    c.unseen = fsb_colormaps::Look::plain(Colormap::TORCH, 0.0, 0.0);
    c.out = OutRef::new(BoxId(3), crate::graph::REMOVED);
    let r = c.request(Format::Png, What::Processed, false, PathBuf::from("o.png"), IfExists::Refuse, true);
    assert!(r.look.look.map == Colormap::ICEBURN && r.look.look.mode == Mode::Diverging && r.look.percentiles == Some((0.2, 99.8)));
}

#[test]
fn original_saves_carry_no_layers_and_use_percentile_contrast() {
    let r = capture("a.dm4", 1, 0, 0).request(Format::Png, What::Original, false, PathBuf::from("o.png"), IfExists::Refuse, true);
    assert!(r.graph.list(&r.out).is_empty() && r.finished.is_empty());
    assert_eq!(r.look.percentiles, Some((1.0, 99.0)));
}
