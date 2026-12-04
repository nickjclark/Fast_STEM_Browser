//! Saving from a graph: a Mix's result and the record of what made it, a box's Removed, and the
//! files a Save box writes beside the one chosen.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use fsb_engine::export::{self, Capture, Format, Look, Request, What};
use fsb_engine::graph::{BoxId, Boxes, DataKind, FileId, FileSpec, Graph, Hooks, InRef, Mix, Node, OutRef, Recipe, Save};
use fsb_engine::filters::*;
use fsb_save::IfExists;
use rust_hdf5::H5File;

const H: usize = 6;
const W: usize = 8;

fn pixel(frame: usize, y: usize, x: usize) -> f32 {
    (frame * 1000 + y * 10 + x) as f32
}

fn write_emd(path: &Path, frames: usize) {
    let f = H5File::create(path).unwrap();
    let g = f.create_group("Data").unwrap().create_group("Image").unwrap().create_group("image0").unwrap();
    let d: Vec<f32> = (0..H).flat_map(|y| (0..W).flat_map(move |x| (0..frames).map(move |k| pixel(k, y, x)))).collect();
    g.new_dataset::<f32>().shape([H, W, frames]).create("Data").unwrap().write_raw(&d).unwrap();
    f.close().unwrap();
}

/// Adds 100.
struct Plus100;

impl Filter for Plus100 {
    fn id(&self) -> &'static str {
        "plus_100"
    }
    fn name(&self) -> &'static str {
        "Plus 100"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(0)
    }
    fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Ok(p.data.iter().map(|v| v + 100.0).collect())
    }
}

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("stem_save_graph_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn info() -> ImageInfo {
    ImageInfo { w: W, h: H, channels: vec!["image".into()], ..Default::default() }
}

fn frames(held: usize) -> Arc<Vec<f32>> {
    Arc::new((0..held).flat_map(|k| (0..H).flat_map(move |y| (0..W).map(move |x| pixel(k, y, x)))).collect())
}

fn look() -> Look {
    Look { look: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 1.0), scale_bar: false, percentiles: None }
}

/// A request for `out` of `g` on the file, as the viewer makes it.
fn request(file: &Path, path: PathBuf, g: &Graph, out: &OutRef, held: usize) -> Request {
    let id = FileId { key: 1, path: file.to_path_buf(), version: 0 };
    let files = export::held_files(&id, &["image".to_string()], &info(), held, frames(held));
    Request {
        path,
        if_exists: IfExists::Refuse,
        format: Format::Hspy,
        what: What::Processed,
        all_channels: false,
        file: file.to_path_buf(),
        file_key: 1,
        channel: 0,
        frame: 0,
        nframes: held,
        info: info(),
        data: frames(held),
        graph: Arc::new(g.clone()),
        out: out.clone(),
        files,
        following: Some(id),
        finished: vec![None; held],
        look: look(),
        threads: 2,
        made: None,
        pixel_size: None,
    }
}

fn run(r: &Request) -> Result<export::Outcome, String> {
    export::run(r, Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new((0.0, String::new()))))
}

fn read(path: &Path) -> Vec<f32> {
    let f = hdf5_pure::File::open(path).unwrap();
    let raw = f.dataset("Experiments/000_image/data").unwrap().read_raw().unwrap();
    raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

/// The file's graph with a Gaussian line and a Mix of the channel and the Gaussian's result.
fn mixed() -> (Graph, OutRef) {
    let gaussian = Layer::new(Registry::builtin().get("gaussian").unwrap(), &info());
    let (mut g, end) = Graph::of_list(FileSpec::Follow, "image", &[gaussian]);
    let file = g.nodes()[0].id;
    let mix = Node::new(fsb_engine::graph::What::Box(Arc::new(Mix)), vec![Value::Choice(1)]);
    let id = mix.id;
    g.add(mix);
    g.connect(OutRef::new(file, "image"), DataKind::Image, InRef { node: id, input: Mix::IN }).unwrap();
    g.connect(end, DataKind::Image, InRef { node: id, input: Mix::IN }).unwrap();
    (g, OutRef::new(id, Mix::RESULT))
}

#[test]
fn a_mixs_result_is_saved_with_the_graph_behind_it_as_its_record() {
    let d = folder("mix");
    let file = d.join("in.emd");
    write_emd(&file, 2);
    let (g, out) = mixed();
    run(&request(&file, d.join("mix.hspy"), &g, &out, 2)).unwrap();
    // No list of filters: the graph is stored under a name of its own.
    assert!(fsb_save::read_recipes(&d.join("mix.hspy")).unwrap().is_empty());
    let stored = fsb_save::read_graphs(&d.join("mix.hspy")).unwrap();
    assert_eq!(stored.len(), 1);
    assert!(stored[0].graph.get("layers").is_none());
    let back = Recipe::from_json(&stored[0].graph, &Boxes::builtin(), &Hooks::plain()).unwrap();
    let mut want = Recipe::new(g.behind(&out));
    want.show(Some(out));
    assert_eq!(back.fingerprint(), want.fingerprint());
    assert_eq!(back.graph().nodes().len(), 3);
    // The pixels are the Mix's.
    let pixels = read(&d.join("mix.hspy"));
    assert_eq!(pixels.len(), 2 * H * W);
    assert!(pixels.iter().all(|v| v.is_finite()));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_plain_line_is_recorded_as_a_list_as_before() {
    let d = folder("line");
    let file = d.join("in.emd");
    write_emd(&file, 1);
    let layers = vec![Layer::new(Arc::new(Plus100), &info())];
    let (mut g, end) = Graph::of_list(FileSpec::Follow, "image", &layers);
    // Another branch off the file does not make what is behind the output a graph.
    let other = Layer::new(Arc::new(Plus100), &info());
    g.add_chain(OutRef::new(g.nodes()[0].id, "image"), &[other]);
    run(&request(&file, d.join("line.hspy"), &g, &end, 1)).unwrap();
    assert_eq!(fsb_save::read_recipes(&d.join("line.hspy")).unwrap().len(), 1);
    assert!(fsb_save::read_graphs(&d.join("line.hspy")).unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_boxs_removed_is_what_is_saved_when_it_is_chosen() {
    let d = folder("removed");
    let file = d.join("in.emd");
    write_emd(&file, 2);
    let layer = Layer::new(Arc::new(Plus100), &info());
    let id = BoxId(layer.id);
    let (g, end) = Graph::of_list(FileSpec::Follow, "image", &[layer]);
    let removed = g.removed_of(id).expect("a filter has a Removed");
    assert_eq!(removed.node, id);
    run(&request(&file, d.join("result.hspy"), &g, &end, 2)).unwrap();
    run(&request(&file, d.join("removed.hspy"), &g, &removed, 2)).unwrap();
    let want: Vec<f32> = (0..2).flat_map(|k| (0..H).flat_map(move |y| (0..W).map(move |x| pixel(k, y, x)))).collect();
    assert_eq!(read(&d.join("result.hspy")), want.iter().map(|v| v + 100.0).collect::<Vec<_>>());
    // What the filter took away: its input less its result.
    assert_eq!(read(&d.join("removed.hspy")), vec![-100.0; 2 * H * W]);
    let _ = std::fs::remove_dir_all(&d);
}

fn capture(file: &Path, g: Graph, out: OutRef) -> Capture {
    let id = FileId { key: 1, path: file.to_path_buf(), version: 0 };
    Capture {
        file: file.to_path_buf(),
        file_key: 1,
        channel: 0,
        frame: 0,
        nframes: 1,
        info: info(),
        data: frames(1),
        graph: Arc::new(g),
        out: out.clone(),
        line_end: out,
        choices: Vec::new(),
        files: export::held_files(&id, &["image".to_string()], &info(), 1, frames(1)),
        following: Some(id),
        finished: vec![None],
        held: Vec::new(),
        total_frames: 1,
        shows_processed: true,
        look: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 1.0),
        unseen: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 0.0),
        percentiles: (1.0, 99.0),
        removed: fsb_engine::Look { map: fsb_engine::Colormap::ICEBURN, lo: 0.0, hi: 0.0, gamma: 1.0, mode: fsb_engine::Mode::Diverging },
        threads: 2,
        made: None,
        pixel_size: None,
        own_type: "float32".into(),
    }
}

#[test]
fn each_save_box_writes_its_file_beside_the_one_chosen_with_its_ending() {
    let d = folder("boxes");
    let file = d.join("in.emd");
    write_emd(&file, 1);
    let layer = Layer::new(Arc::new(Plus100), &info());
    let (mut g, end) = Graph::of_list(FileSpec::Follow, "image", &[layer]);
    let channel = OutRef::new(g.nodes()[0].id, "image");
    let mut saver = |from: &OutRef, format: usize, label: &str| {
        let mut n = Node::new(fsb_engine::graph::What::Box(Arc::new(Save)), vec![Value::Choice(format)]);
        n.label = label.to_string();
        let id = n.id;
        g.add(n);
        g.connect(from.clone(), DataKind::Image, InRef { node: id, input: Save::IN }).unwrap();
    };
    saver(&end, 0, "");
    saver(&end, 1, "_second");
    saver(&channel, 0, "_own");
    // A Save box with nothing wired in writes nothing.
    let loose = Node::new(fsb_engine::graph::What::Box(Arc::new(Save)), vec![Value::Choice(2)]);
    g.add(loose);
    let c = capture(&file, g, end);
    let rs = c.save_box_requests(&d.join("chosen.hspy"), false);
    let names: Vec<String> = rs.iter().map(|r| r.path.file_name().unwrap().to_string_lossy().into_owned()).collect();
    assert_eq!(names, ["chosen_plus_100.hspy", "chosen_second.tif", "chosen_own.hspy"]);
    assert!(rs.iter().all(|r| r.if_exists == IfExists::KeepBoth));
    // The file's own channel is saved as it is, anything else as processed.
    assert_eq!(rs.iter().map(|r| r.what).collect::<Vec<_>>(), [What::Processed, What::Processed, What::Original]);
    for r in &rs {
        run(r).unwrap();
    }
    assert_eq!(read(&d.join("chosen_plus_100.hspy")), frames(1).iter().map(|v| v + 100.0).collect::<Vec<_>>());
    assert_eq!(read(&d.join("chosen_own.hspy")), *frames(1));
    assert!(d.join("chosen_second.tif").exists());
    // A name taken is kept: the new file gets another.
    let again = c.save_box_requests(&d.join("chosen.hspy"), false);
    let r = run(&again[0]).unwrap();
    assert_ne!(r.path.unwrap(), d.join("chosen_plus_100.hspy"));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_capture_saves_the_output_chosen_and_the_frames_made_for_the_end_only_with_it() {
    let d = folder("choose");
    let file = d.join("in.emd");
    write_emd(&file, 1);
    let layers = vec![Layer::new(Arc::new(Plus100), &info()), Layer::new(Arc::new(Plus100), &info())];
    let first = BoxId(layers[0].id);
    let (g, end) = Graph::of_list(FileSpec::Follow, "image", &layers);
    let mut c = capture(&file, g, end.clone());
    c.finished = vec![Some(Arc::new(vec![7.0; H * W]))];
    let one = OutRef::new(first, "result");
    c.choices = vec![("Plus 100".into(), one.clone()), ("Plus 100".into(), end.clone())];
    assert_eq!(c.chosen(), Some(1));
    let r = c.request(Format::Hspy, What::Processed, false, d.join("a.hspy"), IfExists::Refuse, false);
    assert_eq!((r.out.clone(), r.finished.len()), (end, 1));
    c.choose(0);
    assert_eq!(c.out_name(), Some("Plus 100"));
    let r = c.request(Format::Hspy, What::Processed, false, d.join("b.hspy"), IfExists::Refuse, false);
    assert_eq!((r.out.clone(), r.finished.len()), (one, 0));
    run(&r).unwrap();
    // The first of the two, which adds 100 once.
    assert_eq!(read(&d.join("b.hspy")), frames(1).iter().map(|v| v + 100.0).collect::<Vec<_>>());
    let _ = std::fs::remove_dir_all(&d);
}
