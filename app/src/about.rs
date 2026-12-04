//! Help › About, Help › Copy diagnostics, and the message shown when the program stops on an
//! error.

use eframe::egui::{self, RichText};

use crate::App;
use crate::identity::NAME;

/// The licences of the colour maps, fonts and libraries, carried inside the program so they go
/// wherever it goes.
const NOTICES: &str = include_str!("../../THIRD_PARTY_NOTICES.md");

/// "Fast STEM Browser 0.1.0 (1a2b3c4d5)": the version and the commit it was built from.
pub(crate) fn version_line() -> String {
    format!("{NAME} {} ({})", env!("CARGO_PKG_VERSION"), env!("FSB_COMMIT"))
}

/// When the program stops on an error in the window's thread, a message says what failed and
/// where, and the same text goes on the clipboard to paste into an email. Nothing is written to
/// disk. `show`: false for scripted runs, which must not wait on a message.
pub(crate) fn crash_message(show: bool) {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default(info);
        // A background thread that fails doesn't stop the program: it reports in its own way.
        if !show || std::thread::current().name() != Some("main") {
            return;
        }
        let payload = info.payload();
        let what = payload.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| payload.downcast_ref::<String>().cloned()).unwrap_or_else(|| "unknown error".into());
        let at = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        let details = format!("{what}\n{at}\n{}\n{}", version_line(), system_line());
        let copied = arboard::Clipboard::new().and_then(|mut c| c.set_text(details.clone())).is_ok();
        let tail = if copied { "\n\nThese details are on the clipboard." } else { "" };
        let _ = rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title(NAME)
            .set_description(format!("{NAME} stopped because of an error.\n\n{details}{tail}"))
            .set_buttons(rfd::MessageButtons::Ok)
            .show();
    }));
}

/// The system, its processor threads and memory.
fn system_line() -> String {
    let threads = std::thread::available_parallelism().map_or(0, |n| n.get());
    let ram = fsb_engine::system_ram().map_or("unknown".into(), |b| format!("{:.0} GB", b as f64 / 1e9));
    format!("{} {}, {threads} threads, {ram} memory", std::env::consts::OS, std::env::consts::ARCH)
}

impl App {
    /// What someone helping with a problem needs to know, as text.
    pub(crate) fn diagnostics(&self) -> String {
        let addon = match fsb_engine::n2v::addon::installed() {
            Some(a) => format!("{} (libtorch {})", a.kind.name(), a.libtorch),
            None => "not installed".into(),
        };
        let drawing = if self.args.software {
            "software"
        } else if self.args.integrated {
            "built-in graphics"
        } else {
            "graphics card"
        };
        let limit = self.args.threads.map_or(String::new(), |n| format!(", limited to {n} threads"));
        [
            version_line(),
            system_line() + &limit,
            format!("Graphics: {} (drawing with the {drawing})", self.help.gpu_info),
            format!("Noise2Void add-on: {addon}"),
        ]
        .join("\n")
    }

    /// Help › About.
    pub(crate) fn about_window(&mut self, ctx: &egui::Context) {
        let mut open = self.help.show_about;
        egui::Window::new("About").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
            ui.horizontal(|ui| {
                let icon = self.help.about_icon.get_or_insert_with(|| {
                    let i = crate::identity::window_icon();
                    ctx.load_texture("about_icon", egui::ColorImage::from_rgba_unmultiplied([i.width as usize, i.height as usize], &i.rgba), Default::default())
                });
                ui.add(egui::Image::new((icon.id(), egui::vec2(48.0, 48.0))));
                ui.vertical(|ui| {
                    ui.label(RichText::new(NAME).size(20.0).strong());
                    ui.label(format!("Version {} ({})", env!("CARGO_PKG_VERSION"), env!("FSB_COMMIT")));
                    ui.label("GPL-3.0-or-later");
                });
            });
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Licences").clicked() {
                    self.help.show_notices = !self.help.show_notices;
                }
                if ui.button("Copy diagnostics").clicked() {
                    ui.ctx().copy_text(self.diagnostics());
                }
            });
            if self.help.show_notices {
                ui.separator();
                egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                    ui.add(egui::Label::new(RichText::new(NOTICES).monospace().size(11.0)).wrap());
                });
            }
        });
        self.help.show_about = open;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_version_line_names_the_program_and_its_build() {
        let v = version_line();
        assert!(v.starts_with("Fast STEM Browser "));
        assert!(v.contains(env!("CARGO_PKG_VERSION")));
        assert!(v.ends_with(')'));
    }

    #[test]
    fn the_notices_are_built_in() {
        assert!(NOTICES.contains("CMasher"));
    }
}
