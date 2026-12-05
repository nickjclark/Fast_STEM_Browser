//! In place of `dev/` in the program people download (built without the `dev` feature): the dev
//! build's hooks, doing nothing, so that the window calls them with no `cfg` at each place.

use eframe::egui;

use crate::App;

impl App {
    pub(crate) fn dev_start_layout(&mut self) {}
    pub(crate) fn dev_frame_end(&mut self, _: &egui::Context) {}
}

pub(crate) mod args {
    use crate::args::Args;

    #[derive(Clone, Default)]
    pub(crate) struct DevArgs;

    impl DevArgs {
        pub(crate) fn scripted(&self) -> bool {
            false
        }
    }

    /// The dev build's options, for a clear message when one is given here.
    const DEV_ONLY: &[&str] = &[
        "--screenshot", "--layers", "--before", "--view", "--select", "--select-name", "--offscreen", "--graph-window",
        "--actual-pixels", "--cache", "--clear-cache", "--open", "--recursive", "--list", "--light", "--cmap", "--columns",
        "--size", "--graph", "--column",
    ];

    pub(crate) const HELP_NOTE: &str = "";

    pub(crate) fn option(_: &mut Args, opt: &str, _: &str) -> Result<Option<usize>, String> {
        if DEV_ONLY.contains(&opt) {
            return Err(format!("{opt} is a test option, only in the dev build (see CONTRIBUTING.md)."));
        }
        Ok(None)
    }

    pub(crate) fn check(_: &Args) -> Result<(), String> {
        Ok(())
    }
}
