//! The dev build's command-line options: the screenshot, and those that set up the window for it
//! (the same choices as the Settings window). The table is in CONTRIBUTING.md, "The dev build".

use std::path::PathBuf;

use fsb_engine::{Colormap, Family};

use crate::args::Args;

/// What the dev build was asked for.
#[derive(Clone, Default)]
pub(crate) struct DevArgs {
    pub(crate) shot: Option<PathBuf>,
    /// The canvas in a window of its own from the start. With `--screenshot` the window is drawn
    /// inside the main window, which is the only way to save a picture of it.
    pub(crate) graph_window: bool,
    /// The picture at one image pixel to a screen pixel from the start.
    pub(crate) actual_pixels: bool,
}

impl DevArgs {
    /// A screenshot run, which must not use the person's saved settings.
    pub(crate) fn scripted(&self) -> bool {
        self.shot.is_some()
    }
}

/// Said after `--help`.
pub(crate) const HELP_NOTE: &str = "\n\nThis is a dev build: its options are listed in CONTRIBUTING.md.";

/// Reads one dev option, with `next` the word after it. Gives how many words after it were used,
/// or None if `opt` is not one.
pub(crate) fn option(a: &mut Args, opt: &str, next: &str) -> Result<Option<usize>, String> {
    let d = &mut a.dev;
    let path = || Some(PathBuf::from(next));
    match opt {
        "--open" => a.open = path(),
        "--recursive" => a.recursive = true,
        "--list" => a.list = true,
        "--graph" => a.graph = true,
        "--column" => a.column = next.parse().ok(),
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
        "--layers" => a.layers = next.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect(),
        "--before" => a.before = true,
        "--view" => a.view = Some(next.to_string()),
        "--select-name" => a.select_name = Some(next.to_string()),
        "--offscreen" => a.offscreen = true,
        "--screenshot" => d.shot = path(),
        "--graph-window" => d.graph_window = true,
        "--actual-pixels" => d.actual_pixels = true,
        _ => return Ok(None),
    }
    let takes_value = !matches!(
        opt,
        "--recursive" | "--list" | "--graph" | "--light" | "--clear-cache" | "--before" | "--offscreen" | "--graph-window" | "--actual-pixels"
    );
    Ok(Some(usize::from(takes_value)))
}

/// The whole command line read.
pub(crate) fn check(_: &Args) -> Result<(), String> {
    Ok(())
}
