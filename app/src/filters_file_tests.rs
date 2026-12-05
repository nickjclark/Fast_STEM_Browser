use fsb_engine::graph::{Graph, FileSpec, What};
use fsb_engine::filters::{Layer, Registry};
use fsb_save::{Hdf5Options, Job, Signal};

use super::*;

fn info() -> ImageInfo {
    ImageInfo { w: 8, h: 6, scale: Some(0.5), unit: "nm".into(), channels: vec!["HAADF".into(), "DF".into()], ..Default::default() }
}

fn the_filters(r: &Recipe) -> Vec<String> {
    r.graph().nodes().iter().filter_map(|n| match &n.what {
        What::Box(d) => Some(d.id().to_string()),
        _ => None,
    }).collect()
}

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fsb_filters_file_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a_model_with_no_file_is_written_beside_the_filters_and_found_again_when_they_move_together() {
    use fsb_engine::n2v::filter::Noise2Void;
    let d = folder("model");
    let (from, to) = (d.join("a"), d.join("b"));
    std::fs::create_dir_all(&from).unwrap();
    let meta = serde_json::json!({"steps_done": 7});
    let model = Model::new("trained on x.emd".into(), fsb_engine::n2v::stand_in::model_file(&meta), meta);
    let reg = Registry::builtin();
    let mut layer = Layer::new(reg.get("noise2void").unwrap(), &info());
    layer.filter = Arc::new(Noise2Void::with(model.clone()));
    let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &[layer]);
    let mut r = Recipe::new(g);
    r.show(Some(end));
    let unsaved = unsaved_models(&r);
    assert_eq!(unsaved.len(), 1);
    let written = write_filters(filters_json(&r, None), &from.join("x filters.json"), &unsaved).unwrap();
    assert_eq!(written, 1);
    assert!(from.join("x filters model 1.safetensors").is_file());
    // It has a file now, and is not written again.
    assert!(unsaved_models(&r).is_empty());
    // The folder moved with both files in it: the model is read from its new place.
    std::fs::rename(&from, &to).unwrap();
    let back = filters_in(&to.join("x filters.json"), &info(), "HAADF", "HAADF", None).unwrap();
    let box_model = |r: &Recipe| r.graph().nodes().iter().find_map(|n| match &n.what {
        What::Box(d) => d.as_filter().map(|f| (f.model().map(|m| m.uid), f.file_lost())),
        _ => None,
    });
    assert_eq!(box_model(&back), Some((Some(model.uid), false)));
    // The model's file gone: the box says so.
    std::fs::remove_file(to.join("x filters model 1.safetensors")).unwrap();
    let lost = filters_in(&to.join("x filters.json"), &info(), "HAADF", "HAADF", None).unwrap();
    assert_eq!(box_model(&lost), Some((None, true)));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_filters_of_a_saved_image_go_onto_another_image_by_the_channel_s_name() {
    let d = folder("hspy");
    let reg = Registry::builtin();
    let line = |id: &str| [Layer::new(reg.get(id).unwrap(), &info())];
    let pixels = vec![1.0f32; 48];
    // HAADF was saved with a plain line of filters, DF with a graph.
    let (g, end) = Graph::of_list(FileSpec::Follow, "HAADF", &line("gaussian"));
    let mut a = Signal::image("HAADF", 6, 8, &pixels);
    a.recipe = Some(fsb_engine::export::recipe_of(&g, &end, &info()).unwrap());
    let (g, end) = Graph::of_list(FileSpec::Follow, "DF", &line("median"));
    let mut b = Signal::image("DF", 6, 8, &pixels);
    let mut graph = Recipe::new(g.behind(&end));
    graph.show(Some(end));
    b.graph = Some(graph.to_json(&Hooks::plain()));
    let path = d.join("saved.hspy");
    fsb_save::save_hdf5(&path, &[a, b], &Hdf5Options::default(), &Job::new()).unwrap();
    let on = |channel: &str, name: &str| filters_in(&path, &info(), channel, name, None).unwrap();
    // The one whose title is the channel on screen's name, as a line on that channel or as the graph.
    let got = on("HAADF", "HAADF");
    assert_eq!(the_filters(&got), ["gaussian"]);
    assert!(got.graph().nodes().iter().any(|n| matches!(n.what, What::File(FileSpec::Follow))));
    assert_eq!(the_filters(&on("DF", "DF")), ["median"]);
    // A name it has not got: the first.
    assert_eq!(the_filters(&on("HAADF", "Other")), ["gaussian"]);
    // An image saved with no filters, and a file that is not an image of ours.
    let plain = d.join("plain.hspy");
    fsb_save::save_hdf5(&plain, &[Signal::image("HAADF", 6, 8, &pixels)], &Hdf5Options::default(), &Job::new()).unwrap();
    assert_eq!(filters_in(&plain, &info(), "HAADF", "HAADF", None).err().unwrap(), "No filters in this file");
    let junk = d.join("junk.hspy");
    std::fs::write(&junk, "not hdf5").unwrap();
    assert_eq!(filters_in(&junk, &info(), "HAADF", "HAADF", None).err().unwrap(), "Not a filters file");
    let _ = std::fs::remove_dir_all(&d);
}
