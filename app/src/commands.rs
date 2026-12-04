//! Every menu command and keyboard shortcut, in one list. A menu item's label, shortcut and
//! whether it can run now all come from here, and the key handler and Help › Keyboard shortcuts
//! read the same list, so they can't disagree. The menus themselves are arranged by hand in
//! `menu_bar`, one `self.item(ui, Command::...)` per item.
//!
//! The arrow keys aren't here: what they do depends on what was clicked last (`routing.rs`).

use eframe::egui::{self, Key, Modifiers, RichText};

use crate::{App, layout::Layout, out::save_ui, style};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Command {
    OpenFolder,
    OpenFile,
    TypePath,
    Refresh,
    Save,
    ExportTiff,
    ExportPng,
    ExportFigure,
    ExportVideo,
    Quit,
    Settings,
    Fit,
    ActualPixels,
    NextChannel,
    KeepLayers,
    SaveFilters,
    LoadFilters,
    GraphFace,
    LayoutBrowse,
    LayoutGraph,
    LayoutGraphWindow,
    Tick,
    TickAllShown,
    UntickAll,
    Batch,
    KeyboardShortcuts,
    CopyDiagnostics,
    About,
    Back,
    Forward,
    Up,
    PlayPause,
    PrevFrame,
    NextFrame,
    Undo,
    Redo,
    Blink,
}

/// A shortcut: the command, its keys, how they are written, and whether it works while typing
/// in a text box.
pub(crate) struct Shortcut {
    pub command: Command,
    pub mods: Modifiers,
    pub key: Key,
    pub text: &'static str,
    pub while_typing: bool,
}

const fn sc(command: Command, mods: Modifiers, key: Key, text: &'static str, while_typing: bool) -> Shortcut {
    Shortcut { command, mods, key, text, while_typing }
}

/// Every keyboard shortcut except the arrows. Written for Windows; `style::keys` shows them as a
/// Mac writes them.
pub(crate) const SHORTCUTS: &[Shortcut] = &[
    sc(Command::OpenFolder, Modifiers::COMMAND, Key::O, "Ctrl+O", true),
    sc(Command::TypePath, Modifiers::COMMAND, Key::L, "Ctrl+L", true),
    sc(Command::Save, Modifiers::COMMAND, Key::S, "Ctrl+S", false),
    // Redo's Ctrl+Shift+Z before Undo's Ctrl+Z, which would take it too.
    sc(Command::Redo, Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::Z, "Ctrl+Shift+Z", false),
    sc(Command::Undo, Modifiers::COMMAND, Key::Z, "Ctrl+Z", false),
    sc(Command::Redo, Modifiers::COMMAND, Key::Y, "Ctrl+Y", false),
    sc(Command::TickAllShown, Modifiers::COMMAND, Key::A, "Ctrl+A", false),
    sc(Command::GraphFace, Modifiers::COMMAND, Key::E, "Ctrl+E", false),
    sc(Command::Back, Modifiers::ALT, Key::ArrowLeft, "Alt+←", false),
    sc(Command::Back, Modifiers::NONE, Key::Backspace, "Backspace", false),
    sc(Command::Forward, Modifiers::ALT, Key::ArrowRight, "Alt+→", false),
    sc(Command::Up, Modifiers::ALT, Key::ArrowUp, "Alt+↑", false),
    sc(Command::PlayPause, Modifiers::NONE, Key::Space, "Space", false),
    sc(Command::Tick, Modifiers::NONE, Key::T, "T", false),
    sc(Command::PrevFrame, Modifiers::NONE, Key::Comma, ",", false),
    sc(Command::NextFrame, Modifiers::NONE, Key::Period, ".", false),
    sc(Command::Blink, Modifiers::NONE, Key::F, "F", false),
];

/// Keys that aren't commands, for the shortcuts window.
const OTHER_KEYS: &[(&str, &str)] = &[
    ("← →", "previous / next image or view, or a step of a setting"),
    ("↑ ↓", "frames, grid rows or filters"),
    ("Esc", "close a menu, put a measuring tool away, deselect filters"),
    ("Home End", "first / last image"),
    ("Page Up / Down", "a screen of images"),
    ("Enter", "open the subfolder picked out"),
    ("mouse back / forward", "back / forward a folder"),
    ("drag, wheel, double-click", "pan, zoom, fit"),
];

impl Command {
    /// What it does, for the shortcuts window.
    fn description(self) -> &'static str {
        match self {
            Command::OpenFolder => "open a folder",
            Command::OpenFile => "open a file",
            Command::TypePath => "type or paste a path",
            Command::Refresh => "list the folder again",
            Command::Save => "save",
            Command::ExportTiff => "export a TIFF",
            Command::ExportPng => "export a PNG",
            Command::ExportFigure => "the image as a figure: size, scale bar, colour bar, letter",
            Command::ExportVideo => "the series as a GIF or numbered PNG frames, as on screen",
            Command::Quit => "quit",
            Command::Settings => "settings",
            Command::Fit => "fit to window",
            Command::ActualPixels => "actual pixels",
            Command::NextChannel => "the file's next channel",
            Command::KeepLayers => "keep filters when changing image",
            Command::SaveFilters => "save this file's filters to a file",
            Command::LoadFilters => "put the filters of a saved file on this file",
            Command::GraphFace => "switch the Filters between the list and the graph",
            Command::LayoutBrowse => "the browser open, the right column at its usual width, the Filters as a list",
            Command::LayoutGraph => "the browser folded, the right column half the window, the Filters as a graph",
            Command::LayoutGraphWindow => "the browser open and the Filters as a list, the graph in a window of its own",
            Command::Tick => "tick or untick the image (Ctrl+click a thumbnail too), for Batch",
            Command::TickAllShown => "tick every file the browser shows (after the filter box or the metadata filter), for Batch",
            Command::UntickAll => "untick every file",
            Command::Batch => "run the filters on every ticked file and save each",
            Command::KeyboardShortcuts => "this list",
            Command::CopyDiagnostics => "copy details of this computer and program, for a bug report",
            Command::About => "version and licences",
            Command::Back => "back",
            Command::Forward => "forward",
            Command::Up => "up one folder",
            Command::PlayPause => "play / pause a video",
            Command::PrevFrame => "previous frame",
            Command::NextFrame => "next frame",
            Command::Undo => "undo",
            Command::Redo => "redo",
            Command::Blink => "swap between the two compared, in Blink",
        }
    }

    /// The shortcut shown beside it in a menu: the first one listed.
    fn shortcut(self) -> Option<&'static str> {
        SHORTCUTS.iter().find(|s| s.command == self).map(|s| s.text)
    }

}

impl App {
    /// Its name in a menu, which for some depends on the state.
    fn label(&self, c: Command) -> &'static str {
        match c {
            Command::OpenFolder => "Open folder…",
            Command::OpenFile => "Open file…",
            Command::TypePath => "Type a path",
            Command::Refresh => "Refresh",
            Command::Save => "Save…",
            Command::ExportTiff => "Export TIFF…",
            Command::ExportPng => "Export PNG…",
            Command::ExportFigure => "Export figure…",
            Command::ExportVideo => "Export video…",
            Command::Quit => "Quit",
            Command::Settings => "Settings…",
            Command::Fit => "Fit to window",
            Command::ActualPixels => "Actual pixels",
            Command::NextChannel => "Next channel",
            Command::KeepLayers => "Keep filters when changing image",
            Command::SaveFilters => "Save filters…",
            Command::LoadFilters => "Load filters…",
            Command::GraphFace => "List / Graph",
            Command::LayoutBrowse => "Browse",
            Command::LayoutGraph => "Graph",
            Command::LayoutGraphWindow => "Graph in its own window",
            Command::Tick => "Tick",
            Command::TickAllShown => "Tick all shown",
            Command::UntickAll => "Untick all",
            Command::Batch => "Batch…",
            Command::KeyboardShortcuts => "Keyboard shortcuts…",
            Command::CopyDiagnostics => "Copy diagnostics",
            Command::About => "About",
            Command::Back => "Back",
            Command::Forward => "Forward",
            Command::Up => "Up",
            Command::PlayPause if self.pic.playing => "Pause",
            Command::PlayPause => "Play",
            Command::PrevFrame => "Previous frame",
            Command::NextFrame => "Next frame",
            Command::Undo => "Undo",
            Command::Redo => "Redo",
            Command::Blink => "Blink",
        }
    }

    /// For a command that is a tick box, whether it is on.
    fn ticked(&self, c: Command) -> Option<bool> {
        match c {
            Command::KeepLayers => Some(self.layers.follow.on),
            Command::Tick => Some(self.sel_entry().is_some_and(|e| self.browser.ticked.contains(&e.path))),
            _ => None,
        }
    }

    /// The image on screen is a video.
    fn video_frames(&self) -> Option<usize> {
        self.shown.as_ref().filter(|s| s.nframes > 1).map(|s| s.nframes)
    }

    /// Whether it can run now. A menu item that can't is greyed out, and its shortcut does nothing.
    pub(crate) fn can(&self, c: Command) -> bool {
        match c {
            Command::OpenFolder | Command::OpenFile | Command::TypePath | Command::Quit | Command::Settings | Command::KeyboardShortcuts | Command::CopyDiagnostics | Command::About | Command::KeepLayers | Command::GraphFace | Command::LayoutBrowse | Command::LayoutGraph => true,
            Command::LayoutGraphWindow => cfg!(target_os = "windows"),
            Command::SaveFilters => self.can_save_filters(),
            Command::LoadFilters => self.can_load_filters(),
            Command::Refresh => self.browser.folder.is_some(),
            Command::Tick => self.sel_entry().is_some(),
            Command::UntickAll | Command::Batch => !self.browser.ticked.is_empty(),
            Command::TickAllShown => !self.browser.order.is_empty(),
            Command::Save | Command::ExportTiff | Command::ExportPng => !self.out.save.busy() && self.shown_for_save().is_some(),
            Command::Fit | Command::ActualPixels | Command::ExportFigure => self.shown.is_some(),
            Command::NextChannel => self.shown.as_ref().is_some_and(|s| s.meta.channels.len() > 1),
            Command::Back => self.browser.can_back(),
            Command::Forward => self.browser.can_forward(),
            Command::Up => self.browser.can_up(),
            Command::PlayPause | Command::PrevFrame | Command::NextFrame | Command::ExportVideo => self.video_frames().is_some(),
            Command::Undo => self.can_undo(false),
            Command::Redo => self.can_undo(true),
            Command::Blink => self.pic.cmp.mode == crate::picture::compare::ViewMode::Blink && self.pic.cmp.probe.is_some(),
        }
    }

    pub(crate) fn run(&mut self, c: Command, ctx: &egui::Context) {
        if !self.can(c) {
            return;
        }
        match c {
            Command::OpenFolder => self.browser.pick_folder(&self.ctx),
            Command::OpenFile => self.browser.pick_file(&self.ctx),
            Command::TypePath => {
                self.show_side = true;
                self.browser.focus_path = true;
            }
            Command::Refresh => self.reload(),
            Command::Save => self.open_save(save_ui::Kind::Hspy),
            Command::ExportTiff => self.open_save(save_ui::Kind::Tiff),
            Command::ExportPng => self.open_save(save_ui::Kind::Png),
            Command::ExportFigure => self.out.figure.show = true,
            Command::ExportVideo => self.out.video.show = true,
            Command::Quit => ctx.send_viewport_cmd_to(egui::ViewportId::ROOT, egui::ViewportCommand::Close),
            Command::Settings => self.open_settings(),
            Command::Fit => self.zoom_fit(),
            Command::ActualPixels => self.zoom_actual(ctx.pixels_per_point()),
            Command::NextChannel => self.next_channel(),
            Command::KeepLayers => self.layers.follow.on = !self.layers.follow.on,
            Command::SaveFilters => self.save_filters(),
            Command::LoadFilters => self.load_filters(),
            Command::GraphFace => self.layers.toggle_graph_face(),
            Command::LayoutBrowse => self.apply_layout(Layout::Browse),
            Command::LayoutGraph => self.apply_layout(Layout::Graph),
            Command::LayoutGraphWindow => self.apply_layout(Layout::GraphWindow),
            Command::Tick => {
                if let Some(p) = self.sel_entry().map(|e| e.path.clone()) {
                    self.browser.toggle_tick(p);
                }
            }
            Command::Batch => self.open_batch(),
            Command::TickAllShown => {
                let paths: Vec<_> = self.browser.order.iter().map(|&i| self.browser.files[i].path.clone()).collect();
                self.browser.ticked.extend(paths);
            }
            Command::UntickAll => {
                self.browser.ticked.clear();
                self.browser.only_ticked = false;
                self.browser.reorder_keeping_selection();
            }
            Command::KeyboardShortcuts => self.help.show_keys = true,
            Command::CopyDiagnostics => ctx.copy_text(self.diagnostics()),
            Command::About => self.help.show_about = true,
            Command::Back => self.go_back(),
            Command::Forward => self.go_forward(),
            Command::Up => self.go_up(),
            Command::PlayPause => self.pic.playing = !self.pic.playing,
            Command::PrevFrame | Command::NextFrame => {
                let n = self.video_frames().unwrap_or(1);
                self.pic.playing = false;
                self.pic.frame = (self.pic.frame + if c == Command::NextFrame { 1 } else { n - 1 }) % n;
            }
            Command::Undo => self.undo(false),
            Command::Redo => self.undo(true),
            Command::Blink => self.pic.cmp.step_blink(),
        }
    }

    /// A menu item for a command: its label, shortcut, tick and greyed-out state come from the
    /// command. Choosing it runs the command and closes the menu.
    pub(crate) fn item(&mut self, ui: &mut egui::Ui, c: Command) {
        let label = self.label(c);
        let enabled = self.can(c);
        let resp = match self.ticked(c) {
            Some(mut on) => ui.add_enabled(enabled, egui::Checkbox::new(&mut on, label)),
            None => {
                let mut b = egui::Button::new(label);
                if let Some(s) = c.shortcut() {
                    b = b.shortcut_text(style::keys(s));
                }
                ui.add_enabled(enabled, b)
            }
        };
        if resp.clicked() {
            self.run(c, ui.ctx());
            ui.close();
        }
    }

    /// Run the shortcut pressed, if any. Not while typing, except those marked for it.
    pub(crate) fn shortcut_keys(&mut self, ctx: &egui::Context) {
        let typing = ctx.text_edit_focused();
        for s in SHORTCUTS {
            if typing && !s.while_typing {
                continue;
            }
            if ctx.input_mut(|i| i.consume_key(s.mods, s.key)) {
                self.run(s.command, ctx);
            }
        }
    }

    /// Help › Keyboard shortcuts.
    pub(crate) fn keys_window(&mut self, ctx: &egui::Context) {
        let mut open = self.help.show_keys;
        egui::Window::new("Keyboard shortcuts").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
            egui::Grid::new("keys").num_columns(2).spacing([16.0, 4.0]).show(ui, |ui| {
                let rows = OTHER_KEYS.iter().copied().chain(SHORTCUTS.iter().map(|s| (s.text, s.command.description())));
                for (k, v) in rows {
                    ui.label(RichText::new(style::keys(k)).strong());
                    ui.label(v);
                    ui.end_row();
                }
            });
        });
        self.help.show_keys = open;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_two_shortcuts_share_keys() {
        for (i, a) in SHORTCUTS.iter().enumerate() {
            for b in &SHORTCUTS[i + 1..] {
                assert!(!(a.key == b.key && a.mods == b.mods), "{} and {} share keys", a.text, b.text);
            }
        }
    }
}
