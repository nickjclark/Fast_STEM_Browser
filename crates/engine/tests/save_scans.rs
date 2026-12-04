//! Saving what a 4D scan makes: a virtual detector's image written as the picture shows it, and
//! the image the engine holds written as it is.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use fsb_engine::export::{self, Capture, Format, Look, TiffType, What};
use fsb_engine::fourd::boxes::VirtualDetector;
use fsb_engine::graph::{DataKind, FileId, FileSpec, Graph, InRef, Node, OutRef};
use fsb_engine::filters::{ImageInfo, Stop, Value};
use fsb_save::IfExists;

/// A Merlin file of an 8 x 8 scan of 16 x 16 patterns, each a bright disc of radius 4 at the
/// middle on a faint background.
fn made_up_scan(dir: &Path) -> PathBuf {
    let path = dir.join("scan.mib");
    let mut bytes = Vec::new();
    for f in 0..64u32 {
        let mut h = format!("MQ1,{:06},00064,01,0016,0016,U16,   1x1", f + 1).into_bytes();
        h.resize(64, b' ');
        bytes.extend(h);
        for p in 0..256u32 {
            let (x, y) = ((p % 16) as f64 + 0.5, (p / 16) as f64 + 0.5);
            let v: u16 = if (x - 8.0).hypot(y - 8.0) < 4.0 { 1000 + (f % 7) as u16 * 10 } else { 5 + ((p + f) % 3) as u16 };
            bytes.extend(v.to_be_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    path
}

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("stem_save_scans_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A capture of the detector image of the file's scan, as the window makes it for a 4D file:
/// the graph, the file's own channel as the line's end, and the detector image the one chosen.
fn capture(file: &Path, choice: usize, held: Vec<(OutRef, Arc<Vec<f32>>)>) -> (Capture, OutRef) {
    let loaded = fsb_engine::loader::read_file(file, 0).unwrap();
    let info = ImageInfo::of(&loaded);
    let keys = fsb_engine::graph::keys_for(&info.channels, 1);
    let id = FileId { key: 1, path: file.to_path_buf(), version: 0 };
    let (mut g, line_end) = Graph::of_list(FileSpec::Follow, &keys[0], &[]);
    let follow = g.nodes()[0].id;
    let detector = Node::new(fsb_engine::graph::What::Box(Arc::new(VirtualDetector)), vec![Value::Choice(choice), Value::Weights(Vec::new())]);
    let det = detector.id;
    g.add(detector);
    g.connect(OutRef::new(follow, "4D scan"), DataKind::FourD, InRef { node: det, input: VirtualDetector::SCAN.into() }).unwrap();
    let out = OutRef::new(det, VirtualDetector::IMAGE);
    let files = export::held_files_with(&id, &keys, &info, 1, loaded.data.clone(), &export::scans_of(&id));
    let c = Capture {
        file: file.to_path_buf(),
        file_key: 1,
        channel: 0,
        frame: 0,
        nframes: 1,
        info: info.clone(),
        data: loaded.data.clone(),
        graph: Arc::new(g),
        out: out.clone(),
        line_end,
        choices: Vec::new(),
        files,
        following: Some(id),
        finished: vec![None],
        held,
        total_frames: 1,
        shows_processed: true,
        look: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 1.0),
        unseen: fsb_engine::Look::plain(fsb_engine::Colormap::GREY, 0.0, 0.0),
        percentiles: (1.0, 99.0),
        removed: fsb_engine::Look { map: fsb_engine::Colormap::ICEBURN, lo: 0.0, hi: 0.0, gamma: 1.0, mode: fsb_engine::Mode::Diverging },
        threads: 2,
        made: Some("BF".into()),
        pixel_size: None,
        own_type: "uint16".into(),
    };
    (c, out)
}

fn save(c: &Capture, path: PathBuf) -> Vec<f32> {
    let r = c.request(Format::Tiff { ty: TiffType::Float32 }, What::Processed, false, path.clone(), IfExists::Refuse, false);
    let look = Look { scale_bar: false, ..r.look };
    let r = fsb_engine::export::Request { look, ..r };
    export::run(&r, Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new((0.0, String::new())))).unwrap();
    let im = fsb_engine::reader::open(&path, 0).unwrap();
    assert_eq!((im.w, im.h), (8, 8));
    im.frames_up_to(1).unwrap()
}

/// The detector image as the engine makes it, which the picture shows.
fn picture(c: &Capture, out: &OutRef) -> Vec<f32> {
    let done = fsb_engine::filters::video::process_output(&c.graph, &c.files, c.following.as_ref(), out, 0, None, &Stop::never(), true, true).unwrap();
    done.0.unwrap().data.to_vec()
}

#[test]
fn a_detector_image_is_saved_as_the_picture_shows_it() {
    let d = folder("picture");
    let file = made_up_scan(&d);
    let (c, out) = capture(&file, 1, Vec::new());
    let shown = picture(&c, &out);
    assert!(shown.iter().any(|v| *v > 0.0));
    let saved = save(&c, d.join("bf.tif"));
    assert_eq!(saved, shown);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn an_image_the_engine_holds_is_saved_as_it_is_and_not_made_again() {
    let d = folder("held");
    let file = made_up_scan(&d);
    let (mut c, out) = capture(&file, 1, Vec::new());
    let held: Arc<Vec<f32>> = Arc::new(picture(&c, &out).iter().map(|v| v + 1.0).collect());
    // The line's end is the file's own channel, so the detector image is another output.
    c.held = vec![(out, held.clone())];
    assert_eq!(save(&c, d.join("held.tif")), *held);
    let _ = std::fs::remove_dir_all(&d);
}
