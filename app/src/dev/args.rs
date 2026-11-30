//! The dev build's command-line options: the test and timing runs, and those that copy the
//! Settings window. The table is in CONTRIBUTING.md, "The dev build".

use std::path::PathBuf;

use fsb_engine::{Colormap, Family};

use crate::args::Args;

/// What the test and timing runs were asked for.
#[derive(Clone, Default)]
pub(crate) struct DevArgs {
    pub(crate) bench: Option<PathBuf>,
    pub(crate) shot: Option<PathBuf>,
    pub(crate) scroll_speed: Option<f64>,
    /// Test switch: one of each measurement on the first image shown.
    pub(crate) measure_demo: bool,
    pub(crate) bench_layers: Option<PathBuf>,
    pub(crate) bench_video: Option<PathBuf>,
    pub(crate) bench_pca: Option<PathBuf>,
    /// Test run: a 4D file's tools, binned and then at full size, timed into this file.
    pub(crate) bench_4d: Option<PathBuf>,
    /// Save once to this file through the normal save code, then quit (for tests).
    pub(crate) save_to: Option<PathBuf>,
    pub(crate) save_original: bool,
    pub(crate) save_all: bool,
}

impl DevArgs {
    /// A test or benchmark run, which must not use the person's saved settings.
    pub(crate) fn scripted(&self) -> bool {
        self.bench.is_some() || self.bench_layers.is_some() || self.bench_video.is_some() || self.bench_pca.is_some() || self.bench_4d.is_some() || self.save_to.is_some() || self.shot.is_some()
    }

    /// A run that needs a folder or file to open.
    pub(crate) fn needs_file(&self) -> bool {
        self.bench.is_some() || self.bench_layers.is_some() || self.bench_video.is_some() || self.bench_pca.is_some() || self.bench_4d.is_some() || self.save_to.is_some()
    }

    /// A timing run, which measures real frame times rather than the monitor's refresh.
    pub(crate) fn timed(&self) -> bool {
        self.bench.is_some() || self.bench_layers.is_some() || self.bench_video.is_some() || self.bench_4d.is_some()
    }
}

/// Reads one dev option, with `next` the word after it. Gives how many words after it were used,
/// or None if `opt` is not one.
pub(crate) fn option(a: &mut Args, opt: &str, next: &str) -> Option<usize> {
    let d = &mut a.dev;
    let path = || Some(PathBuf::from(next));
    match opt {
        "--open" => a.open = path(),
        "--recursive" => a.recursive = true,
        "--list" => a.list = true,
        "--light" => a.light = true,
        "--cmap" => a.cmap = Colormap::from_key(next).filter(|c| c.family() == Family::Sequential),
        "--select" => a.select = next.parse().ok(),
        "--columns" => a.columns = next.parse().ok(),
        "--size" => {
            if let Some((w, h)) = next.split_once('x') {
                a.size = Some((w.parse().unwrap_or(1600.0), h.parse().unwrap_or(1000.0)));
            }
        }
        "--cache" => a.cache = path(),
        "--clear-cache" => a.clear_cache = true,
        "--uncached" => fsb_engine::reader::set_uncached(true),
        "--layers" => a.layers = next.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect(),
        "--before" => a.before = true,
        "--view" => a.view = Some(next.to_string()),
        "--select-name" => a.select_name = Some(next.to_string()),
        "--offscreen" => a.offscreen = true,
        "--bench" => d.bench = path(),
        "--scroll-speed" => d.scroll_speed = next.parse().ok(),
        "--screenshot" => d.shot = path(),
        "--measure-demo" => d.measure_demo = true,
        "--bench-layers" => d.bench_layers = path(),
        "--bench-video" => d.bench_video = path(),
        "--bench-pca" => d.bench_pca = path(),
        "--bench-4d" => d.bench_4d = path(),
        "--save-to" => d.save_to = path(),
        "--save-original" => d.save_original = true,
        "--save-all" => d.save_all = true,
        _ => return None,
    }
    let takes_value = !matches!(
        opt,
        "--recursive" | "--list" | "--light" | "--clear-cache" | "--uncached" | "--before" | "--offscreen" | "--measure-demo" | "--save-original" | "--save-all"
    );
    Some(usize::from(takes_value))
}
