//! What the windows that work in the background share: the system's file dialogs, waited for on a
//! thread of their own so the window keeps running, and the progress bar with Cancel. The work
//! itself runs as a `fsb_engine::task::Task`.

use std::future::Future;
use std::path::PathBuf;
use std::time::Duration;

use eframe::egui;
use fsb_engine::task::{Cx, Task};

/// The path chosen in a file dialog (`rfd::AsyncFileDialog`'s `save_file`, `pick_file` or
/// `pick_folder`), or None. The window is woken when it is answered. On a Mac the dialog has to
/// be made on the window's thread: make it there and pass it here.
pub(crate) fn ask(ctx: &egui::Context, dialog: impl Future<Output = Option<rfd::FileHandle>> + Send + 'static) -> Task<Option<PathBuf>> {
    ask_then(ctx, dialog, |path, _| path)
}

/// As [`ask`], then `then` with the answer, on the same thread.
pub(crate) fn ask_then<T: Send + 'static>(ctx: &egui::Context, dialog: impl Future<Output = Option<rfd::FileHandle>> + Send + 'static, then: impl FnOnce(Option<PathBuf>, &Cx) -> T + Send + 'static) -> Task<T> {
    Task::spawn(crate::repaint(ctx), move |cx| then(pollster::block_on(dialog).map(|h| h.path().to_path_buf()), cx))
}

/// A progress bar at `frac` saying `text`, with Cancel under it, which stops `task`. The window
/// is redrawn while it shows, for the bar to move.
pub(crate) fn progress_row<T>(ui: &mut egui::Ui, task: &Task<T>, frac: f32, text: impl Into<egui::WidgetText>) {
    ui.add(egui::ProgressBar::new(frac).text(text));
    if ui.add_enabled(!task.stopping(), egui::Button::new("Cancel")).clicked() {
        task.stop();
    }
    ui.ctx().request_repaint_after(Duration::from_millis(100));
}
