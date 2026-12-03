//! In place of `dev/` in the program people download (built without the `dev` feature): the dev
//! build's hooks, doing nothing, so that the window calls them with no `cfg` at each place.

use std::fmt::Display;

use eframe::egui;

use crate::{App, Switch};

pub(crate) struct Dev;

impl Dev {
    pub(crate) fn new(_: &args::DevArgs) -> Dev {
        Dev
    }
    pub(crate) fn listed(&mut self, _ms: f64) {}
    pub(crate) fn scroll_to(&self) -> Option<f32> {
        None
    }
    pub(crate) fn scrolled(&mut self, _max: f32, _now: f32) {}
    pub(crate) fn switched(&mut self, _: Switch) {}
}

impl App {
    pub(crate) fn dev_input(&mut self, _: &mut egui::RawInput) {}
    pub(crate) fn dev_start_layout(&mut self) {}
    pub(crate) fn dev_frame_start(&mut self, _: &egui::Context) {}
    pub(crate) fn dev_frame_end(&mut self, _: &egui::Context) {}
}

pub(crate) fn window_options(_: &args::DevArgs, _: &mut eframe::NativeOptions) {}

pub(crate) fn note_rect(_: impl Display, _: egui::Rect) {}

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
        "--bench", "--bench-4d", "--bench-layers", "--bench-graph", "--bench-pca", "--bench-video", "--bench-busy", "--busy-case", "--scroll-speed", "--screenshot", "--layers",
        "--before", "--view", "--measure-demo", "--select", "--select-name", "--save-to", "--save-original", "--save-all",
        "--offscreen", "--graph-window", "--cache", "--clear-cache", "--uncached", "--open", "--recursive", "--list", "--light", "--cmap",
        "--columns", "--size", "--unpaced", "--graph", "--graph-demo", "--column",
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

pub(crate) mod trace {
    use crate::filters::asking::Arrived;

    pub(crate) fn sent(_: impl FnOnce() -> u64, _: bool) {}
    pub(crate) fn got(_: &Arrived, _: u64) {}
    pub(crate) fn preview_drawn(_: u64) {}
    pub(crate) fn on_card(_: u64) {}
    pub(crate) fn image_drawn(_: u64) {}
    pub(crate) fn fft_asked(_: u64, _: u64) {}
    pub(crate) fn fft_shown(_: u64) {}
}

#[cfg(test)]
mod tests {
    use crate::args::parse;

    #[test]
    fn a_test_option_says_it_needs_the_dev_build() {
        for o in ["--bench", "--bench-busy", "--screenshot", "--offscreen", "--open", "--cmap"] {
            let e = parse(&[o.to_string(), "x".to_string()]).err().unwrap();
            assert!(e.contains("dev build"), "{e}");
        }
    }
}
