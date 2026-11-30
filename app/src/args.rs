//! Command-line options, and where thumbnails would be kept.

use super::*;

#[derive(Clone, Default)]
pub(crate) struct Args {
    /// Folders or files named on the command line; the first is opened.
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) open: Option<PathBuf>,
    pub(crate) recursive: bool,
    pub(crate) list: bool,
    pub(crate) light: bool,
    pub(crate) cmap: Option<Colormap>,
    pub(crate) select: Option<usize>,
    pub(crate) size: Option<(f32, f32)>,
    pub(crate) cache: Option<PathBuf>,
    pub(crate) clear_cache: bool,
    pub(crate) bench: Option<PathBuf>,
    pub(crate) shot: Option<PathBuf>,
    pub(crate) columns: Option<usize>,
    pub(crate) scroll_speed: Option<f64>,
    /// Filters to start with on the first image, by id.
    pub(crate) layers: Vec<String>,
    /// Show the original (the "before" side) at start.
    pub(crate) before: bool,
    /// The view on the comparison bar to start in, by its name.
    pub(crate) view: Option<String>,
    /// Test switch: one of each measurement on the first image shown.
    pub(crate) measure_demo: bool,
    pub(crate) bench_layers: Option<PathBuf>,
    pub(crate) bench_video: Option<PathBuf>,
    pub(crate) bench_pca: Option<PathBuf>,
    /// Test run: a 4D file's tools, binned and then at full size, timed into this file.
    pub(crate) bench_4d: Option<PathBuf>,
    /// Start on the file with this name.
    pub(crate) select_name: Option<String>,
    /// Save once to this file through the normal save code, then quit (for tests).
    pub(crate) save_to: Option<PathBuf>,
    pub(crate) save_original: bool,
    pub(crate) save_all: bool,
    /// Open the window off-screen and without taking the focus (for scripted runs).
    pub(crate) offscreen: bool,
    /// Most threads to use for background work.
    pub(crate) threads: Option<usize>,
    /// Draw with the CPU instead of the graphics card.
    pub(crate) software: bool,
    /// Draw with the graphics built into the processor.
    pub(crate) integrated: bool,
    /// Print details such as the graphics adapter in use.
    pub(crate) verbose: bool,
}

impl Args {
    /// A test or benchmark run, which must not use the person's saved settings.
    pub(crate) fn scripted(&self) -> bool {
        self.bench.is_some() || self.bench_layers.is_some() || self.bench_video.is_some() || self.bench_pca.is_some() || self.bench_4d.is_some() || self.save_to.is_some() || self.shot.is_some()
    }
}

pub(crate) fn parse_args() -> Args {
    let mut a = Args::default();
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let next = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--open" => { a.open = Some(next.into()); i += 1 }
            "--recursive" => a.recursive = true,
            "--list" => a.list = true,
            "--light" => a.light = true,
            "--cmap" => {
                a.cmap = Colormap::from_key(&next).filter(|c| c.family() == Family::Sequential);
                i += 1
            }
            "--select" => { a.select = next.parse().ok(); i += 1 }
            "--columns" => { a.columns = next.parse().ok(); i += 1 }
            "--scroll-speed" => { a.scroll_speed = next.parse().ok(); i += 1 }
            "--size" => {
                if let Some((w, h)) = next.split_once('x') {
                    a.size = Some((w.parse().unwrap_or(1600.0), h.parse().unwrap_or(1000.0)));
                }
                i += 1
            }
            "--cache" => { a.cache = Some(next.into()); i += 1 }
            "--clear-cache" => a.clear_cache = true,
            "--uncached" => fsb_engine::reader::set_uncached(true),
            "--bench" => { a.bench = Some(next.into()); i += 1 }
            "--screenshot" => { a.shot = Some(next.into()); i += 1 }
            "--layers" => { a.layers = next.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect(); i += 1 }
            "--before" => a.before = true,
            "--view" => { a.view = Some(next.clone()); i += 1 }
            "--measure-demo" => a.measure_demo = true,
            "--bench-layers" => { a.bench_layers = Some(next.into()); i += 1 }
            "--bench-video" => { a.bench_video = Some(next.into()); i += 1 }
            "--bench-pca" => { a.bench_pca = Some(next.into()); i += 1 }
            "--bench-4d" => { a.bench_4d = Some(next.into()); i += 1 }
            "--select-name" => { a.select_name = Some(next.clone()); i += 1 }
            "--save-to" => { a.save_to = Some(next.into()); i += 1 }
            "--save-original" => a.save_original = true,
            "--save-all" => a.save_all = true,
            "--offscreen" => a.offscreen = true,
            "--threads" => { a.threads = next.parse().ok().filter(|n: &usize| *n > 0); i += 1 }
            "--software" => a.software = true,
            "--integrated" => a.integrated = true,
            "--verbose" => a.verbose = true,
            p => a.paths.push(nav::tidy(p.into())),
        }
        i += 1;
    }
    a.open = a.open.map(nav::tidy);
    a
}

/// canonicalize gives \\?\C:\... on Windows; keep paths readable.
pub(crate) fn strip_unc(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(r) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{r}"));
    }
    match s.strip_prefix(r"\\?\") {
        Some(r) => PathBuf::from(r),
        None => p,
    }
}

pub(crate) fn default_cache_dir() -> PathBuf {
    let var = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty()).map(PathBuf::from);
    let os = std::env::consts::OS;
    crate::identity::folder_in(&cache_base(os, var).unwrap_or_else(std::env::temp_dir), os).join("thumbs")
}

/// The usual folder for caches on this operating system. On Linux, `XDG_CACHE_HOME` counts only
/// if it is an absolute path, as its specification says.
pub(crate) fn cache_base(os: &str, var: impl Fn(&str) -> Option<PathBuf>) -> Option<PathBuf> {
    match os {
        "windows" => var("LOCALAPPDATA"),
        "macos" => var("HOME").map(|h| h.join("Library/Caches")),
        _ => var("XDG_CACHE_HOME").filter(|p| p.has_root()).or_else(|| var("HOME").map(|h| h.join(".cache"))),
    }
}
