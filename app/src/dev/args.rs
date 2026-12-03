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
    /// Test switch: a distance, an angle and a line profile on the first image shown, and two marks on its FFT.
    pub(crate) colour_demo: bool,
    pub(crate) bench_layers: Option<PathBuf>,
    /// Test run: wiring on the Graph face, played in with pointer and key events.
    pub(crate) bench_graph: Option<PathBuf>,
    /// Test switch: the canvas in a window of its own from the start. With `--screenshot` the window
    /// is drawn inside the main window, which is the only way to save a picture of it.
    pub(crate) graph_window: bool,
    /// Test switch: a fixed graph (`mix`, `bands` or `branches`) put on the first image shown.
    pub(crate) graph_demo: Option<String>,
    /// Test switch: the picture at one image pixel to a screen pixel from the start.
    pub(crate) actual_pixels: bool,
    pub(crate) bench_video: Option<PathBuf>,
    pub(crate) bench_pca: Option<PathBuf>,
    /// Test run: a 4D file's tools, binned and then at full size, timed into this file.
    pub(crate) bench_4d: Option<PathBuf>,
    /// Test run: a drag, a jump or a click timed with nothing else going on and while other work is, written to this file.
    pub(crate) bench_busy: Option<PathBuf>,
    /// Which case `--bench-busy` runs (the first, `slider_while_run`, if none is named).
    pub(crate) busy_case: Option<String>,
    /// Test run: the 4D view played with pointer and key events, its checks written to this file.
    pub(crate) check_4d: Option<PathBuf>,
    /// Test run: the spectrum view played with pointer and key events, its checks written to this file.
    pub(crate) check_spectrum: Option<PathBuf>,
    /// Save once to this file through the normal save code, then quit (for tests).
    pub(crate) save_to: Option<PathBuf>,
    pub(crate) save_original: bool,
    pub(crate) save_all: bool,
    /// Frames drawn as fast as they are made, not at the screen's rate.
    pub(crate) unpaced: bool,
}

impl DevArgs {
    /// A test or benchmark run, which must not use the person's saved settings.
    pub(crate) fn scripted(&self) -> bool {
        self.bench.is_some() || self.bench_layers.is_some() || self.bench_graph.is_some() || self.bench_video.is_some() || self.bench_pca.is_some() || self.bench_4d.is_some() || self.bench_busy.is_some() || self.check_4d.is_some() || self.check_spectrum.is_some() || self.save_to.is_some() || self.shot.is_some()
    }

    /// A run that needs a folder or file to open.
    pub(crate) fn needs_file(&self) -> bool {
        self.bench.is_some() || self.bench_layers.is_some() || self.bench_graph.is_some() || self.bench_video.is_some() || self.bench_pca.is_some() || self.bench_4d.is_some() || self.bench_busy.is_some() || self.check_4d.is_some() || self.check_spectrum.is_some() || self.save_to.is_some()
    }

    /// A timing run, which measures real frame times rather than the monitor's refresh.
    pub(crate) fn timed(&self) -> bool {
        self.bench.is_some() || self.bench_layers.is_some() || self.bench_graph.is_some() || self.bench_video.is_some() || self.bench_4d.is_some() || self.bench_busy.is_some()
    }
}

/// Said after `--help`.
pub(crate) const HELP_NOTE: &str = "\n\nThis is a dev build: its test options are listed in CONTRIBUTING.md.";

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
        "--colour-demo" => d.colour_demo = true,
        "--bench-layers" => d.bench_layers = path(),
        "--bench-graph" => d.bench_graph = path(),
        "--check-4d" => d.check_4d = path(),
        "--check-spectrum" => d.check_spectrum = path(),
        "--graph-window" => d.graph_window = true,
        "--actual-pixels" => d.actual_pixels = true,
        "--graph-demo" => d.graph_demo = Some(next.to_string()),
        "--bench-video" => d.bench_video = path(),
        "--bench-pca" => d.bench_pca = path(),
        "--bench-4d" => d.bench_4d = path(),
        "--bench-busy" => d.bench_busy = path(),
        "--busy-case" => d.busy_case = Some(next.to_string()),
        "--save-to" => d.save_to = path(),
        "--save-original" => d.save_original = true,
        "--save-all" => d.save_all = true,
        "--unpaced" => d.unpaced = true,
        _ => return Ok(None),
    }
    let takes_value = !matches!(
        opt,
        "--recursive" | "--list" | "--graph" | "--light" | "--clear-cache" | "--uncached" | "--before" | "--offscreen" | "--measure-demo" | "--colour-demo" | "--save-original" | "--save-all" | "--unpaced" | "--graph-window" | "--actual-pixels"
    );
    Ok(Some(usize::from(takes_value)))
}

/// The whole command line read: a run that needs a folder or file must have one.
pub(crate) fn check(a: &Args) -> Result<(), String> {
    if a.dev.needs_file() && a.open.is_none() && a.paths.is_empty() {
        return Err("This option needs a folder or file to open.".into());
    }
    if a.dev.bench_busy.is_some() {
        let case = a.dev.busy_case.as_deref().unwrap_or(super::busy::CASES[0]);
        if !super::busy::CASES.contains(&case) {
            return Err(format!("--busy-case is one of: {}.", super::busy::CASES.join(", ")));
        }
        // A file that is not there skips its case, with a line in the result.
        let file = a.open.clone().or_else(|| a.paths.first().cloned());
        // (Not under test, where ending the process would end the tests.)
        if let (false, Some(out), Some(file)) = (cfg!(test), &a.dev.bench_busy, file.filter(|f| !f.exists())) {
            let why = format!("{} is not here", file.display());
            let _ = std::fs::write(out, serde_json::to_string_pretty(&serde_json::json!({"case": case, "skipped": why})).unwrap());
            println!("{case}: skipped, {why}");
            std::process::exit(0);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::args::{Cli, parse};
    use std::path::PathBuf;

    fn run(v: &[&str]) -> Result<Cli, String> {
        parse(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn the_dev_build_reads_the_test_options() {
        let Ok(Cli::Run(a)) = run(&["--bench", "out.json", "--select-name", "a.dm4", "--offscreen", "--size", "800x600", "folder"]) else { panic!() };
        assert_eq!(a.dev.bench, Some(PathBuf::from("out.json")));
        assert_eq!(a.select_name.as_deref(), Some("a.dm4"));
        assert!(a.offscreen && a.scripted());
        assert_eq!(a.size, Some((800.0, 600.0)));
        assert!(a.paths.len() == 1 && a.paths[0].ends_with("folder"));
    }

    #[test]
    fn the_busy_run_reads_its_case_and_skips_a_missing_file() {
        let Ok(Cli::Run(a)) = run(&["--bench-busy", "out.json", "--busy-case", "jump", "folder"]) else { panic!() };
        assert_eq!(a.dev.bench_busy, Some(PathBuf::from("out.json")));
        assert_eq!(a.dev.busy_case.as_deref(), Some("jump"));
        assert!(a.scripted() && a.dev.timed());
        let e = run(&["--bench-busy", "out.json", "--busy-case", "nothing", "folder"]).err().unwrap();
        assert!(e.contains("slider_while_run"), "{e}");
        let e = run(&["--bench-busy", "out.json"]).err().unwrap();
        assert!(e.contains("needs a folder or file"), "{e}");
    }

    #[test]
    fn a_run_that_needs_a_file_says_so() {
        let e = run(&["--bench", "out.json"]).err().unwrap();
        assert!(e.contains("needs a folder or file"), "{e}");
    }
}
