//! Where controls are on screen, noted while a scripted check runs (`--bench-layers`) so that it
//! can click and drag them. The window notes them with `LayerPanel::note_rect`; each note first
//! reads one flag.

use std::collections::HashMap;
use std::fmt::Display;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};

use eframe::egui::Rect;

static ON: AtomicBool = AtomicBool::new(false);
static PLACES: LazyLock<Mutex<HashMap<String, Rect>>> = LazyLock::new(Default::default);

/// Start noting.
pub(crate) fn start() {
    ON.store(true, Ordering::Relaxed);
}

pub(crate) fn note(name: impl Display, r: Rect) {
    if ON.load(Ordering::Relaxed) {
        PLACES.lock().unwrap().insert(name.to_string(), r);
    }
}

/// Where the control was last drawn, if it has been.
pub(crate) fn get(name: &str) -> Option<Rect> {
    PLACES.lock().unwrap().get(name).copied()
}

/// Where the control was last drawn; one that never was ends the check.
pub(crate) fn at(name: &str) -> Rect {
    get(name).unwrap_or_else(|| panic!("{name} was never drawn"))
}

/// Forget where the control was, to see it drawn again.
pub(crate) fn forget(name: &str) {
    PLACES.lock().unwrap().remove(name);
}

/// Forget every control whose name passes `f`.
pub(crate) fn forget_if(f: impl Fn(&str) -> bool) {
    PLACES.lock().unwrap().retain(|n, _| !f(n));
}
