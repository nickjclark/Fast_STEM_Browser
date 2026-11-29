//! Layers that change the image's size (crop, bin, rotate): every layer after one works on the
//! new size and pixel size, in the engine and frame by frame. Test-only filters.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use browse_core::layers::engine::{Engine, Published, Source};
use browse_core::layers::video::process_plane;
use browse_core::layers::*;

/// Bins 2 x 2: half the size, twice the pixel size.
struct Bin2;

impl Filter for Bin2 {
    fn id(&self) -> &'static str {
        "bin2"
    }
    fn name(&self) -> &'static str {
        "Bin 2"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, _: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Err(FilterError::Msg("changes the size".into()))
    }
    fn output_info(&self, _: &Params, input: &ImageInfo) -> Option<ImageInfo> {
        Some(ImageInfo { w: input.w.div_ceil(2), h: input.h.div_ceil(2), scale: input.scale.map(|s| s * 2.0), ..input.clone() })
    }
    fn apply_plane(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Plane, FilterError> {
        let (d, w, h) = dsp::box_down(&p.data, p.w, p.h, 2);
        Ok(Plane::new(w, h, d))
    }
}

/// Says what it was told: every pixel becomes the width it was given times 1000 plus its pixel
/// size in pm.
struct Tell;

impl Filter for Tell {
    fn id(&self) -> &'static str {
        "tell"
    }
    fn name(&self) -> &'static str {
        "Tell"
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
    fn apply(&self, p: &Plane, _: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError> {
        let v = cx.info.w as f32 * 1000.0 + (cx.info.px_len() * 1000.0) as f32;
        Ok(vec![v; p.w * p.h])
    }
}

/// Claims a size it doesn't give.
struct Liar;

impl Filter for Liar {
    fn id(&self) -> &'static str {
        "liar"
    }
    fn name(&self) -> &'static str {
        "Liar"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, _: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Err(FilterError::Msg("changes the size".into()))
    }
    fn output_info(&self, _: &Params, input: &ImageInfo) -> Option<ImageInfo> {
        Some(ImageInfo { w: input.w / 2, h: input.h / 2, ..input.clone() })
    }
    fn apply_plane(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Plane, FilterError> {
        Ok(Plane::new(3, 1, p.data[..3].to_vec()))
    }
}

fn info(w: usize, h: usize) -> ImageInfo {
    ImageInfo { w, h, scale: Some(0.1), unit: "nm".into(), channels: vec!["A".into()], channel: 0, ..Default::default() }
}

fn stack(filters: Vec<Arc<dyn Filter>>, i: &ImageInfo) -> Vec<Layer> {
    filters.into_iter().map(|f| Layer::new(f, i)).collect()
}

#[test]
fn every_layer_after_a_bin_is_told_the_new_size_and_pixel_size() {
    let i = info(64, 48);
    let layers = stack(vec![Arc::new(Tell), Arc::new(Bin2), Arc::new(Tell)], &i);
    let sizes: Vec<(usize, usize, f64)> = infos(&layers, &i).iter().map(|x| (x.w, x.h, x.px_len())).collect();
    assert_eq!(sizes, [(64, 48, 0.1), (64, 48, 0.1), (32, 24, 0.2), (32, 24, 0.2)]);
    // Frame by frame, as for video and saving.
    let (d, failure) = process_plane(Plane::new(64, 48, vec![1.0; 64 * 48]), &i, &layers, &NoChannels, &Stop::never(), false, true).unwrap();
    assert!(failure.is_none());
    assert_eq!(d.len(), 32 * 24);
    assert_eq!(d[0], 32.0 * 1000.0 + 200.0);
    // Switched off, it changes nothing.
    let mut off = layers.clone();
    off[1].on = false;
    assert_eq!(infos(&off, &i).last().unwrap().w, 64);
    let (d, _) = process_plane(Plane::new(64, 48, vec![1.0; 64 * 48]), &i, &off, &NoChannels, &Stop::never(), false, true).unwrap();
    assert_eq!((d.len(), d[0]), (64 * 48, 64.0 * 1000.0 + 100.0));
}

#[test]
fn a_layer_that_gives_another_size_than_it_said_fails() {
    let i = info(16, 16);
    let layers = stack(vec![Arc::new(Liar)], &i);
    let (_, failure) = process_plane(Plane::new(16, 16, vec![1.0; 256]), &i, &layers, &NoChannels, &Stop::never(), false, true).unwrap();
    assert!(failure.is_some_and(|f| f.message.contains("3 x 1")));
}

fn wait_full(e: &Engine) -> Published {
    let t = Instant::now();
    loop {
        if let Some(p) = e.poll().filter(|p| p.full) {
            return p;
        }
        assert!(t.elapsed() < Duration::from_secs(20), "timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn the_engine_gives_the_smaller_result_and_tells_later_layers() {
    for (w, h) in [(64, 48), (2048, 2048)] {
        let i = info(w, h);
        let src = Arc::new(Source { id: (w as u64, 0, 0), version: 0, info: i.clone(), plane: Plane::new(w, h, vec![10.0; w * h]), path: PathBuf::new() });
        let layers = stack(vec![Arc::new(Bin2), Arc::new(Tell)], &i);
        let e = Engine::new(1 << 30, Box::new(|| {}));
        // A large image is previewed reduced first; the full result comes after.
        e.submit(src, &layers, None, false);
        let p = wait_full(&e);
        assert!(p.errors.is_empty(), "{:?}", p.errors);
        assert_eq!((p.plane.w, p.plane.h), (w / 2, h / 2));
        assert_eq!(p.plane.data[0], (w / 2) as f32 * 1000.0 + 200.0);
    }
}
