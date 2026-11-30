//! Command-line options, and where thumbnails would be kept.
//!
//! The program people download answers a folder or file, `--threads`, `--integrated`,
//! `--software`, `--verbose`, `--help` and `--version`. The test options, and those that copy the
//! Settings window, are read only by the dev build (`dev::args`); the fields they set are kept
//! here because ordinary code reads them, and stay at their defaults without it.

use super::*;

#[derive(Clone, Default)]
pub(crate) struct Args {
    /// Folders or files named on the command line; the first is opened.
    pub(crate) paths: Vec<PathBuf>,
    /// Most threads to use for background work.
    pub(crate) threads: Option<usize>,
    /// Draw with the CPU instead of the graphics card.
    pub(crate) software: bool,
    /// Draw with the graphics built into the processor.
    pub(crate) integrated: bool,
    /// Print details such as the graphics adapter in use.
    pub(crate) verbose: bool,

    // Set only in the dev build.
    pub(crate) open: Option<PathBuf>,
    pub(crate) recursive: bool,
    pub(crate) list: bool,
    pub(crate) light: bool,
    pub(crate) cmap: Option<Colormap>,
    pub(crate) select: Option<usize>,
    pub(crate) size: Option<(f32, f32)>,
    pub(crate) cache: Option<PathBuf>,
    pub(crate) clear_cache: bool,
    pub(crate) columns: Option<usize>,
    /// Filters to start with on the first image, by id.
    pub(crate) layers: Vec<String>,
    /// Show the original (the "before" side) at start.
    pub(crate) before: bool,
    /// The view on the comparison bar to start in, by its name.
    pub(crate) view: Option<String>,
    /// Start on the file with this name.
    pub(crate) select_name: Option<String>,
    /// Open the window off-screen and without taking the focus (for scripted runs).
    pub(crate) offscreen: bool,
    /// The test and timing runs.
    #[cfg(feature = "dev")]
    pub(crate) dev: crate::dev::args::DevArgs,
}

impl Args {
    /// A test or benchmark run, which must not use the person's saved settings.
    pub(crate) fn scripted(&self) -> bool {
        #[cfg(feature = "dev")]
        return self.dev.scripted();
        #[cfg(not(feature = "dev"))]
        false
    }
}

/// What the command line asks for.
pub(crate) enum Cli {
    Run(Args),
    Help,
    Version,
}

/// The options moved to the dev build, for a clear message when one is given to the program
/// people download.
#[cfg(not(feature = "dev"))]
const DEV_ONLY: &[&str] = &[
    "--bench", "--bench-4d", "--bench-layers", "--bench-pca", "--bench-video", "--scroll-speed", "--screenshot", "--layers",
    "--before", "--view", "--measure-demo", "--select", "--select-name", "--save-to", "--save-original", "--save-all",
    "--offscreen", "--cache", "--clear-cache", "--uncached", "--open", "--recursive", "--list", "--light", "--cmap",
    "--columns", "--size",
];

pub(crate) const HELP: &str = "\
Usage: fast_stem_browser [folder or file] [options]

Opens the folder, or the file's folder with the file selected.

Options:
  --threads N    Use at most N threads for background work
  --integrated   Draw with the processor's built-in graphics
  --software     Draw without graphics hardware (software renderer)
  --verbose      Print details such as the graphics adapter in use
  --help         Show this help
  --version      Show the version";

/// Reads the command line (without the program's name). An error is the message to print.
pub(crate) fn parse(v: &[String]) -> Result<Cli, String> {
    let mut a = Args::default();
    let mut i = 0;
    while i < v.len() {
        let next = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--help" | "-h" => return Ok(Cli::Help),
            "--version" | "-V" => return Ok(Cli::Version),
            "--threads" => { a.threads = next.parse().ok().filter(|n: &usize| *n > 0); i += 1 }
            "--software" => a.software = true,
            "--integrated" => a.integrated = true,
            "--verbose" => a.verbose = true,
            o if o.starts_with("--") => {
                #[cfg(feature = "dev")]
                if let Some(used) = crate::dev::args::option(&mut a, o, &next) {
                    i += used + 1;
                    continue;
                }
                #[cfg(not(feature = "dev"))]
                if DEV_ONLY.contains(&o) {
                    return Err(format!("{o} is a test option, only in the dev build (see CONTRIBUTING.md)."));
                }
                return Err(format!("Unknown option {o}. See --help."));
            }
            p => a.paths.push(nav::tidy(p.into())),
        }
        i += 1;
    }
    a.open = a.open.map(nav::tidy);
    Ok(Cli::Run(a))
}

/// The command line as given; `--help`, `--version` and mistakes print and exit here.
pub(crate) fn parse_args() -> Args {
    let v: Vec<String> = std::env::args().skip(1).collect();
    match parse(&v) {
        Ok(Cli::Run(a)) => a,
        Ok(Cli::Help) => {
            println!("{} {}\n\n{HELP}", crate::identity::NAME, env!("CARGO_PKG_VERSION"));
            #[cfg(feature = "dev")]
            println!("\nThis is a dev build: its test options are listed in CONTRIBUTING.md.");
            std::process::exit(0)
        }
        Ok(Cli::Version) => {
            println!("{} {} ({})", crate::identity::NAME, env!("CARGO_PKG_VERSION"), env!("FSB_COMMIT"));
            std::process::exit(0)
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2)
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn run(v: &[&str]) -> Result<Cli, String> {
        parse(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn the_user_options_are_read_and_a_folder_is_a_path() {
        let Ok(Cli::Run(a)) = run(&["some folder", "--threads", "4", "--integrated", "--verbose"]) else { panic!() };
        assert!(a.paths.len() == 1 && a.paths[0].ends_with("some folder"));
        assert_eq!(a.threads, Some(4));
        assert!(a.integrated && a.verbose && !a.software);
    }

    #[test]
    fn help_and_version_stop_before_anything_else() {
        assert!(matches!(run(&["--help"]), Ok(Cli::Help)));
        assert!(matches!(run(&["x", "-h"]), Ok(Cli::Help)));
        assert!(matches!(run(&["--version"]), Ok(Cli::Version)));
    }

    #[test]
    fn an_unknown_option_is_a_mistake_not_a_path() {
        let e = run(&["--frobnicate", "folder"]).err().unwrap();
        assert!(e.contains("--frobnicate") && e.contains("--help"), "{e}");
    }

    #[cfg(not(feature = "dev"))]
    #[test]
    fn a_test_option_says_it_needs_the_dev_build() {
        for o in ["--bench", "--screenshot", "--offscreen", "--open", "--cmap"] {
            let e = run(&[o, "x"]).err().unwrap();
            assert!(e.contains("dev build"), "{e}");
        }
    }

    #[cfg(feature = "dev")]
    #[test]
    fn the_dev_build_reads_the_test_options() {
        let Ok(Cli::Run(a)) = run(&["--bench", "out.json", "--select-name", "a.dm4", "--offscreen", "--size", "800x600", "folder"]) else { panic!() };
        assert_eq!(a.dev.bench, Some(PathBuf::from("out.json")));
        assert_eq!(a.select_name.as_deref(), Some("a.dm4"));
        assert!(a.offscreen && a.scripted());
        assert_eq!(a.size, Some((800.0, 600.0)));
        assert!(a.paths.len() == 1 && a.paths[0].ends_with("folder"));
    }
}
