use super::*;

/// A run, as Start runs it, waited for.
fn run_to_end(plan: Plan) -> Ran {
    let mut t = Task::spawn(|| {}, move |cx| run(plan, cx));
    match t.wait(std::time::Duration::from_secs(60)) {
        Poll::Done(r) => r,
        _ => panic!("the run didn't end"),
    }
}

#[test]
fn every_ticked_file_is_filtered_and_saved_and_a_bad_one_listed() {
    use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
    let dir = std::env::temp_dir().join(format!("fsb_batch_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let (h, w) = (32, 48);
    let mut files = Vec::new();
    for k in 0..2 {
        let img: Vec<f32> = (0..h * w).map(|i| ((i * (k + 3)) % 17) as f32).collect();
        let p = dir.join(format!("im{k}.tif"));
        let s = fsb_save::Signal::image("HAADF", h, w, &img).calibrated(0.1, "nm");
        export_tiff(&p, &s, &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &fsb_save::Job::new()).unwrap();
        files.push(p);
    }
    files.push(dir.join("missing.tif"));
    let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
    let layers = vec![Layer::new(fsb_engine::filters::Registry::builtin().get("gaussian").unwrap(), &from)];
    let look = Look::at_percentiles(fsb_engine::Colormap::TORCH, 1.0, 0.5, 99.5, true);
    let (graph, out_ref) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &layers);
    let keys = keys_for(&from.channels, from.channel + 1);
    let first = files[0].clone();
    let plan = Plan::of(files, graph, out_ref, &first, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_g".into(), look, threads: 2 }, None);
    let p = run_to_end(plan);
    assert_eq!((p.done, p.total), (3, 3));
    assert_eq!(p.failed.len(), 1, "{:?}", p.failed);
    assert_eq!(p.failed[0].0, "missing.tif");
    for k in 0..2 {
        let saved = fsb_engine::reader::open(&out.join(format!("im{k}_g.tif")), 0).unwrap();
        assert_eq!((saved.w, saved.h), (w, h));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn each_result_is_named_after_its_file() {
    let p = out_path(Path::new("/out"), Path::new("/data/1350 HAADF.emd"), "_filtered", "tif");
    assert_eq!(p, Path::new("/out").join("1350 HAADF_filtered.tif"));
}

/// Train on one image, Use as filter, then Batch: the Noise2Void filter goes to every file
/// with its model, which the trainer that applies it loads once, not once a file.
#[test]
fn a_noise2void_filter_carries_its_model_to_every_file() {
    use fsb_engine::n2v::filter::{Model, Noise2Void, set_starter};
    use fsb_engine::n2v::stand_in;
    use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
    let dir = std::env::temp_dir().join(format!("fsb_batch_n2v_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let (h, w) = (24, 40);
    let mut files = Vec::new();
    let mut inputs = Vec::new();
    for (k, n) in [1usize, 3].into_iter().enumerate() {
        let img: Vec<f32> = (0..n * h * w).map(|i| ((i * (k + 3)) % 17) as f32).collect();
        let p = dir.join(format!("im{k}.tif"));
        let s = if n == 1 { fsb_save::Signal::image("HAADF", h, w, &img) } else { fsb_save::Signal::series("HAADF", n, h, w, &img) };
        export_tiff(&p, &s.calibrated(0.1, "nm"), &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &fsb_save::Job::new()).unwrap();
        files.push(p);
        inputs.push((n, img));
    }
    let log: stand_in::Log = Default::default();
    let l2 = log.clone();
    set_starter(Some(Box::new(move || Ok(stand_in::logging(0, l2.clone())))));
    let meta = serde_json::json!({"settings": {"deco": false}, "steps_done": 10, "source": "im0.tif"});
    let model_path = dir.join("im0_n2v.safetensors");
    std::fs::write(&model_path, stand_in::model_file(&meta)).unwrap();
    let (bytes, meta) = crate::n2v::n2v_box::read_model_file(&model_path).unwrap();
    let model = Model::new("im0_n2v".into(), bytes, meta);
    let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
    let layers = vec![Layer::new(Arc::new(Noise2Void::with(model)), &from)];
    let look = Look::at_percentiles(fsb_engine::Colormap::TORCH, 1.0, 0.5, 99.5, true);
    let (graph, out_ref) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &layers);
    let keys = keys_for(&from.channels, from.channel + 1);
    let first = files[0].clone();
    let plan = Plan::of(files, graph, out_ref, &first, &keys, from, Some("HAADF".into()), SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_n2v".into(), look, threads: 2 }, None);
    let p = run_to_end(plan);
    let cmds = stand_in::commands(&log);
    set_starter(None);
    assert!(p.done == 2 && p.failed.is_empty(), "{:?}", p.failed);
    // The stand-in halves each frame.
    for (k, (n, img)) in inputs.iter().enumerate() {
        let saved = fsb_engine::reader::open(&out.join(format!("im{k}_n2v.tif")), 0).unwrap();
        assert_eq!((saved.w, saved.h, saved.frames), (w, h, *n));
        let got = saved.frames_up_to(*n).unwrap();
        assert!(got.iter().zip(img).all(|(a, b)| *a == 0.5 * b));
    }
    assert_eq!(cmds, ["load", "denoise", "denoise", "denoise", "denoise"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Made-up TIFFs of one channel, "HAADF", 32 by 48 pixels, calibrated in nm.
fn made_up_files(dir: &Path, n: usize) -> (Vec<PathBuf>, Vec<Vec<f32>>) {
    use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
    let (h, w) = (32, 48);
    let (mut files, mut images) = (Vec::new(), Vec::new());
    for k in 0..n {
        let img: Vec<f32> = (0..h * w).map(|i| ((i * (k + 3)) % 17) as f32).collect();
        let p = dir.join(format!("im{k}.tif"));
        let s = fsb_save::Signal::image("HAADF", h, w, &img).calibrated(0.1, "nm");
        export_tiff(&p, &s, &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &fsb_save::Job::new()).unwrap();
        files.push(p);
        images.push(img);
    }
    (files, images)
}

fn scratch(name: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("fsb_batch_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    (dir, out)
}

fn look() -> Look {
    Look::at_percentiles(fsb_engine::Colormap::TORCH, 1.0, 0.5, 99.5, true)
}

#[test]
fn a_graph_with_a_save_box_on_a_branch_is_run_on_every_ticked_file_and_a_second_file_box_stays_on_its_file() {
    use fsb_engine::graph::{DataKind, InRef, Maths, Node, Save};
    use fsb_engine::filters::Value;
    let (dir, out) = scratch("graph");
    let (mut files, images) = made_up_files(&dir, 3);
    files.push(dir.join("missing.tif"));
    let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
    let keys = keys_for(&from.channels, 1);
    // Each file's image less the first file's, whatever file the browser is on.
    let (mut g, _) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &[]);
    let follow = g.nodes()[0].id;
    let other = Node::new(What::File(FileSpec::Fixed(FileId { key: 7, path: files[0].clone(), version: 0 })), Vec::new());
    let other_id = other.id;
    let maths = Node::new(What::Box(Arc::new(Maths)), vec![Value::Choice(1)]);
    let maths_id = maths.id;
    let mut save = Node::new(What::Box(Arc::new(Save)), vec![Value::Choice(1)]);
    save.label = "_diff".into();
    let save_id = save.id;
    for n in [other, maths, save] {
        g.add(n);
    }
    let image = DataKind::Image;
    g.connect(OutRef::new(follow, &keys[0]), image, InRef { node: maths_id, input: Maths::A }).unwrap();
    g.connect(OutRef::new(other_id, &keys[0]), image, InRef { node: maths_id, input: Maths::B }).unwrap();
    g.connect(OutRef::new(maths_id, Maths::RESULT), image, InRef { node: save_id, input: Save::IN }).unwrap();
    let first = files[0].clone();
    let plan = Plan::of(files, g, OutRef::new(maths_id, Maths::RESULT), &first, &keys, from, None, SaveTo { kind: Kind::Hspy, folder: out.clone(), suffix: "_unused".into(), look: look(), threads: 2 }, None);
    let p = run_to_end(plan);
    assert_eq!((p.done, p.total), (4, 4));
    assert_eq!(p.failed.len(), 1, "{:?}", p.failed);
    assert_eq!(p.failed[0].0, "missing.tif");
    // The Save box's file for each, by its ending and format, and nothing else.
    let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    assert_eq!(names, ["im0_diff.tif", "im1_diff.tif", "im2_diff.tif"]);
    for (k, img) in images.iter().enumerate() {
        let saved = fsb_engine::reader::open(&out.join(format!("im{k}_diff.tif")), 0).unwrap();
        let got = saved.frames_up_to(1).unwrap();
        assert!(got.iter().zip(img.iter().zip(&images[0])).all(|(g, (a, b))| *g == a - b), "file {k}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Can run only on an image with a pixel size.
struct NeedsPixelSize;

impl fsb_engine::filters::Filter for NeedsPixelSize {
    fn id(&self) -> &'static str {
        "needs_pixel_size"
    }
    fn name(&self) -> &'static str {
        "Needs pixel size"
    }
    fn params(&self, _: &ImageInfo) -> Vec<fsb_engine::filters::ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &fsb_engine::filters::Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &fsb_engine::filters::Params, _: &ImageInfo) -> Option<usize> {
        Some(0)
    }
    fn available(&self, info: &ImageInfo) -> bool {
        info.nm_per_px().is_some()
    }
    fn apply(&self, p: &fsb_engine::filters::Plane, _: &fsb_engine::filters::Params, _: &fsb_engine::filters::Cx) -> Result<Vec<f32>, fsb_engine::filters::FilterError> {
        Ok(p.data.to_vec())
    }
}

#[test]
fn a_file_a_box_in_the_graph_cannot_run_on_is_passed_over_and_listed() {
    use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
    let (dir, out) = scratch("cant");
    let (mut files, _) = made_up_files(&dir, 1);
    let bare = dir.join("bare.tif");
    let img: Vec<f32> = (0..32 * 48).map(|i| (i % 7) as f32).collect();
    export_tiff(&bare, &fsb_save::Signal::image("HAADF", 32, 48, &img), &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &fsb_save::Job::new()).unwrap();
    files.push(bare);
    let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
    let keys = keys_for(&from.channels, 1);
    let layers = vec![Layer::new(Arc::new(NeedsPixelSize), &from)];
    let (graph, out_ref) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &layers);
    let first = files[0].clone();
    let plan = Plan::of(files, graph, out_ref, &first, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_x".into(), look: look(), threads: 2 }, None);
    let p = run_to_end(plan);
    assert_eq!((p.done, p.failed.clone()), (2, vec![("bare.tif".to_string(), "Needs pixel size can't run on it".to_string())]));
    assert!(out.join("im0_x.tif").exists() && !out.join("bare_x.tif").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn with_no_save_box_what_the_picture_shows_is_saved_and_a_graph_is_no_reason_to_refuse() {
    use fsb_engine::graph::{DataKind, InRef, Mix, Node};
    use fsb_engine::filters::Value;
    let (dir, out) = scratch("shows");
    let (files, images) = made_up_files(&dir, 2);
    let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
    let keys = keys_for(&from.channels, 1);
    // A Mix of the channel with itself, twice over: the picture shows it.
    let (mut g, _) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &[]);
    let follow = g.nodes()[0].id;
    let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(0)]);
    let mix_id = mix.id;
    g.add(mix);
    for _ in 0..2 {
        g.connect(OutRef::new(follow, &keys[0]), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
    }
    let first = files[0].clone();
    let plan = Plan::of(files, g, OutRef::new(mix_id, Mix::RESULT), &first, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_mixed".into(), look: look(), threads: 2 }, None);
    let p = run_to_end(plan);
    assert_eq!((p.done, p.failed.len()), (2, 0), "{:?}", p.failed);
    for (k, img) in images.iter().enumerate() {
        let got = fsb_engine::reader::open(&out.join(format!("im{k}_mixed.tif")), 0).unwrap().frames_up_to(1).unwrap();
        // Two copies with weight 1, summed: twice the image.
        assert!(got.iter().zip(img).all(|(g, a)| *g == 2.0 * a), "file {k}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Merlin file of an 8 x 8 scan of 16 x 16 patterns, each a bright disc at the middle.
fn made_up_scan(path: &Path, k: u32) {
    let mut bytes = Vec::new();
    for f in 0..64u32 {
        let mut h = format!("MQ1,{:06},00064,01,0016,0016,U16,   1x1", f + 1).into_bytes();
        h.resize(64, b' ');
        bytes.extend(h);
        for p in 0..256u32 {
            let (x, y) = ((p % 16) as f64 + 0.5, (p / 16) as f64 + 0.5);
            let v: u16 = if (x - 8.0).hypot(y - 8.0) < 4.0 { 1000 + ((f + k) % 7) as u16 * 10 } else { 5 + ((p + f * k) % 3) as u16 };
            bytes.extend(v.to_be_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn two_scans_each_give_a_detector_image_through_a_save_box() {
    use fsb_engine::fourd::boxes::VirtualDetector;
    use fsb_engine::graph::{DataKind, InRef, Node, Save};
    use fsb_engine::filters::Value;
    let (dir, out) = scratch("scans");
    let files: Vec<PathBuf> = (0..2).map(|k| dir.join(format!("scan{k}.mib"))).collect();
    for (k, f) in files.iter().enumerate() {
        made_up_scan(f, k as u32 + 1);
    }
    let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
    let keys = keys_for(&from.channels, 1);
    let (mut g, _) = Graph::of_list(FileSpec::Follow, &keys[0], &[]);
    let follow = g.nodes()[0].id;
    let detector = Node::new(What::Box(Arc::new(VirtualDetector)), vec![Value::Choice(0), Value::Weights(Vec::new())]);
    let det_id = detector.id;
    let save = Node::new(What::Box(Arc::new(Save)), vec![Value::Choice(1)]);
    let save_id = save.id;
    g.add(detector);
    g.add(save);
    g.connect(OutRef::new(follow, "4D scan"), DataKind::FourD, InRef { node: det_id, input: VirtualDetector::SCAN.into() }).unwrap();
    g.connect(OutRef::new(det_id, VirtualDetector::IMAGE), DataKind::Image, InRef { node: save_id, input: Save::IN }).unwrap();
    let first = files[0].clone();
    let plan = Plan::of(files, g, OutRef::new(det_id, VirtualDetector::IMAGE), &first, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_unused".into(), look: look(), threads: 2 }, None);
    let p = run_to_end(plan);
    assert_eq!((p.done, p.total), (2, 2));
    assert!(p.failed.is_empty(), "{:?}", p.failed);
    let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    assert_eq!(names.len(), 2, "{names:?}");
    for n in &names {
        let saved = fsb_engine::reader::open(&out.join(n), 0).unwrap();
        assert_eq!((saved.w, saved.h), (8, 8));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_scan_or_a_spectrum_image_cannot_be_wired_into_a_save_box() {
    use fsb_engine::graph::{DataKind, InRef, Node, Save};
    use fsb_engine::filters::Value;
    let mut g = Graph::default();
    let file = Node::new(What::File(FileSpec::Follow), Vec::new());
    let file_id = file.id;
    let save = Node::new(What::Box(Arc::new(Save)), vec![Value::Choice(1)]);
    let save_id = save.id;
    g.add(file);
    g.add(save);
    for kind in [DataKind::FourD, DataKind::SpectrumImage] {
        assert!(g.connect(OutRef::new(file_id, "scan"), kind, InRef { node: save_id, input: Save::IN }).is_err());
    }
}

#[test]
fn a_scan_that_is_what_the_picture_shows_is_passed_over_as_a_4d_file() {
    let (dir, out) = scratch("scanshown");
    let file = dir.join("scan.mib");
    made_up_scan(&file, 1);
    let from = ImageInfo::of(&fsb_engine::loader::read_file(&file, 0).unwrap());
    let keys = keys_for(&from.channels, 1);
    let (g, _) = Graph::of_list(FileSpec::Follow, &keys[0], &[]);
    let scan = OutRef::new(g.nodes()[0].id, "4D scan");
    let plan = Plan::of(vec![file.clone()], g, scan, &file, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_x".into(), look: look(), threads: 2 }, None);
    let p = run_to_end(plan);
    assert_eq!(p.failed, vec![("scan.mib".to_string(), "4D file".to_string())]);
    let _ = std::fs::remove_dir_all(&dir);
}
