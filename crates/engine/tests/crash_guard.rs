//! A filter that crashes shows as that layer's error, and the background threads carry on.

mod list_engine;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use list_engine::{Engine, Published, Source};
use fsb_engine::layers::video::{Video, VideoSource};
use fsb_engine::layers::*;

const W: usize = 8;
const H: usize = 6;

/// Crashes if `crash` is set, otherwise adds 1.
struct Crashes {
    crash: bool,
    slow: bool,
}

impl Filter for Crashes {
    fn id(&self) -> &'static str {
        if self.crash { "crashes" } else { "works" }
    }
    fn name(&self) -> &'static str {
        "Crashes"
    }
    fn slow(&self) -> bool {
        self.slow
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
        assert!(!self.crash, "a deliberate crash in a test");
        Ok(p.data.iter().map(|v| v + 1.0).collect())
    }
    fn iterate_marked(&self, p: &Plane, v: &Params, cx: &Cx, emit: &mut dyn FnMut(Vec<f32>, Quality)) -> Result<(), FilterError> {
        let d = self.apply(p, v, cx)?;
        emit(d, Quality::Complete);
        Ok(())
    }
}

fn info() -> ImageInfo {
    ImageInfo { w: W, h: H, channels: vec!["a".into()], ..Default::default() }
}

fn layer(crash: bool, slow: bool) -> Layer {
    Layer::new(Arc::new(Crashes { crash, slow }), &info())
}

fn source(id: u64) -> Arc<Source> {
    Arc::new(Source { id: (id, 0, 0), version: 0, info: info(), plane: Plane::new(W, H, vec![10.0; W * H]), path: PathBuf::new() })
}

fn wait(e: &Engine, src: &Arc<Source>, layers: &[Layer]) -> Published {
    let want = Engine::content_of(src, layers);
    let t = Instant::now();
    loop {
        if let Some(p) = e.poll() {
            if p.full && p.content == want {
                return p;
            }
        }
        assert!(t.elapsed() < Duration::from_secs(15), "the layer thread stopped");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_crashing_layer_shows_an_error_and_the_next_request_works() {
    let e = Engine::new(1 << 22, Box::new(|| {}));
    let (src, bad) = (source(1), [layer(true, false)]);
    e.submit(src.clone(), &bad, None, true);
    let r = wait(&e, &src, &bad);
    assert_eq!(r.errors.len(), 1, "the crash should show as the layer's error");
    assert!(r.errors[0].1.contains("crashed"), "{}", r.errors[0].1);
    assert_eq!(r.plane.data[0], 10.0, "the layer passes its input on");
    let (src, good) = (source(2), [layer(false, false)]);
    e.submit(src.clone(), &good, None, true);
    assert_eq!(wait(&e, &src, &good).plane.data[0], 11.0);
}

#[test]
fn a_crashing_slow_layer_stops_with_an_error() {
    let e = Engine::new(1 << 22, Box::new(|| {}));
    let (src, bad) = (source(3), [layer(true, true)]);
    e.submit(src.clone(), &bad, None, true);
    e.run_slow(bad[0].id);
    let t = Instant::now();
    let message = loop {
        if let Some((_, _, Some(m))) = e.slow_detail(bad[0].id) {
            break m;
        }
        assert!(t.elapsed() < Duration::from_secs(15), "the slow layer never reported its crash");
        std::thread::sleep(Duration::from_millis(1));
    };
    assert!(message.contains("crashed"), "{message}");
    let (src, good) = (source(4), [layer(false, false)]);
    e.submit(src.clone(), &good, None, true);
    assert_eq!(wait(&e, &src, &good).plane.data[0], 11.0);
}

fn video(n: usize) -> Arc<VideoSource> {
    Arc::new(VideoSource { file: (70 + n as u64, 0), info: info(), nframes: n, data: Arc::new(vec![10.0; n * W * H]), path: PathBuf::new() })
}

#[test]
fn a_crash_on_a_video_frame_is_reported_and_processing_carries_on() {
    let v = Video::new(1, 1 << 22, Box::new(|| {}));
    v.start(video(3), &[layer(true, false)], 0, 1, false);
    let t = Instant::now();
    while !v.status().is_some_and(|s| s.finished) {
        assert!(t.elapsed() < Duration::from_secs(15), "the video thread stopped");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(v.frame(0).is_some(), "the frame is still shown");
    assert!(v.finished_frame(0).is_none(), "but never saved as processed");
    assert!(v.status().unwrap().error.is_some_and(|m| m.contains("crashed")));
    v.start(video(2), &[layer(false, false)], 0, 2, false);
    let t = Instant::now();
    while !v.status().is_some_and(|s| s.finished) {
        assert!(t.elapsed() < Duration::from_secs(15), "the video thread stopped");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(v.finished_frame(1).unwrap()[0], 11.0);
}
