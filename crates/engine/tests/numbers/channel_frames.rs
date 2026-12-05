//! Channel mix on a series: the other channel's frame must be the same moment in time. A channel
//! with fewer frames is reported, as Save does. A single-frame channel goes with every frame.

use crate::list_engine;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use list_engine::{Engine, Published, Source};
use fsb_engine::filters::*;
use rust_hdf5::H5File;

const H: usize = 4;
const W: usize = 6;

fn pixel(channel: usize, frame: usize) -> f32 {
    (1000 * (channel + 1) + frame) as f32
}

/// Channels of 4, 2 and 1 frames, each frame one flat value.
fn write(path: &Path) {
    let f = H5File::create(path).unwrap();
    let images = f.create_group("Data").unwrap().create_group("Image").unwrap();
    for (c, n) in [4usize, 2, 1].into_iter().enumerate() {
        let d: Vec<f32> = (0..H * W).flat_map(|_| (0..n).map(move |k| pixel(c, k))).collect();
        images.create_group(&format!("image{c}")).unwrap().new_dataset::<f32>().shape([H, W, n]).create("Data").unwrap().write_raw(&d).unwrap();
    }
    f.close().unwrap();
}

fn file(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("stem_channels_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join("series.emd");
    write(&p);
    p
}

fn info() -> ImageInfo {
    ImageInfo { w: W, h: H, channels: vec!["a".into(), "b".into(), "c".into()], channel: 0, ..Default::default() }
}

/// A Channel mix that shows only channel `k`.
fn mix(k: usize) -> Layer {
    let reg = Registry::builtin();
    let mut l = Layer::new(reg.get("channel_mix").unwrap(), &info());
    let mut w = vec![0.0; 3];
    w[k] = 1.0;
    l.params[0] = Value::Weights(w);
    l
}

fn viewed(e: &Engine, path: &Path, frame: usize, k: usize) -> Published {
    let src = Arc::new(Source { id: (40 + frame as u64, 0, frame), version: 0, info: info(), plane: Plane::new(W, H, vec![pixel(0, frame); W * H]), path: path.to_path_buf() });
    let layers = [mix(k)];
    let want = Engine::content_of(&src, &layers);
    e.submit(src, &layers, None, true);
    let t = Instant::now();
    loop {
        if let Some(p) = e.poll() {
            if p.full && p.content == want {
                return p;
            }
        }
        assert!(t.elapsed() < Duration::from_secs(20), "timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn the_viewer_mixes_the_same_frame_or_says_it_cannot() {
    let p = file("view");
    let e = Engine::new(1 << 24, Box::new(|| {}));
    let r = viewed(&e, &p, 1, 1);
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert_eq!(r.plane.data[0], pixel(1, 1), "frame 1 of a channel that has it");
    // A single frame goes with every frame.
    let r = viewed(&e, &p, 3, 2);
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert_eq!(r.plane.data[0], pixel(2, 0));
    // Frame 3 of a channel with two frames: said, and not filled in from frame 1.
    let r = viewed(&e, &p, 3, 1);
    assert_eq!(r.errors.len(), 1, "the viewer should report it");
    assert!(r.errors[0].1.contains("only 2 frames"), "{}", r.errors[0].1);
    assert_ne!(r.plane.data[0], pixel(1, 1), "a different moment in time");
    drop(e);
    std::fs::remove_dir_all(p.parent().unwrap()).ok();
}

#[test]
fn video_processing_mixes_the_same_frame_or_says_it_cannot() {
    use fsb_engine::filters::video::process_output;
    let p = file("video");
    let data: Vec<f32> = (0..4).flat_map(|k| vec![pixel(0, k); W * H]).collect();
    let data = Arc::new(data);
    let stop = Stop::never();
    // One frame of the video run's work: the list on frame `f`, the series held and the other
    // channels read from the file.
    let frame = |k: usize, f: usize| {
        let job = list_engine::video_job(&p, &info(), 4, data.clone(), &[mix(k)]);
        let (r, fail) = process_output(&job.graph, &job.files, Some(&job.file), &job.out, f, None, &stop, false, false).unwrap();
        (r.unwrap().data.to_vec(), fail)
    };
    let (d, fail) = frame(1, 1);
    assert!(fail.is_none());
    assert_eq!(d[0], pixel(1, 1));
    let (d, fail) = frame(2, 3);
    assert!(fail.is_none());
    assert_eq!(d[0], pixel(2, 0));
    let (_, fail) = frame(1, 3);
    assert!(fail.expect("the frame should be reported").message.contains("only 2 frames"));
    std::fs::remove_dir_all(p.parent().unwrap()).ok();
}

#[test]
fn one_late_frame_is_read_on_its_own() {
    let p = file("late");
    let im = fsb_engine::reader::open(&p, 0).unwrap();
    assert_eq!(im.frames_range(3, 1).unwrap(), vec![pixel(0, 3); W * H]);
    std::fs::remove_dir_all(p.parent().unwrap()).ok();
}
