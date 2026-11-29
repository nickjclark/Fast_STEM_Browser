//! Installing and removing the Noise2Void add-on (libtorch's libraries, from pytorch.org), in
//! the Noise2Void view when it is missing and in Settings. See `browse_core::n2v::addon`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, channel};

use browse_core::n2v::{self, addon};
use browse_core::n2v::addon::{Addon, Kind, Package, Progress};
use eframe::egui::{self, RichText};

use crate::App;

/// The add-on's place is remembered here, beside the settings file, only when it was put
/// somewhere other than beside the viewer.
fn pointer_file() -> Option<PathBuf> {
    Some(crate::prefs::settings_file()?.parent()?.join("n2v_addon.txt"))
}

/// Read where the add-on was put, at start-up.
pub(crate) fn load_pointer() {
    let p = pointer_file().and_then(|f| std::fs::read_to_string(f).ok()).map(|s| PathBuf::from(s.trim())).filter(|p| p.is_dir());
    addon::set_chosen(p);
}

struct Install {
    /// The package's kind, once known: an install from a file knows it only once the file is
    /// chosen and read (it named the choice on screen, while the file picker was still open).
    kind: Arc<std::sync::Mutex<Option<Kind>>>,
    folder: PathBuf,
    pr: Arc<Progress>,
    rx: Receiver<Result<Addon, String>>,
}

#[derive(Default)]
pub(crate) struct AddonUi {
    card: Option<Option<String>>,
    card_rx: Option<Receiver<Option<String>>>,
    kind: Option<Kind>,
    folder: Option<PathBuf>,
    folder_rx: Option<Receiver<Option<PathBuf>>>,
    install: Option<Install>,
    confirm_remove: bool,
    /// The add-on being deleted, on a thread (4.4 GB took seconds, with the window frozen).
    removing: Option<Receiver<Result<(), String>>>,
    note: Option<(String, bool)>,
    /// What was found last time it was looked for; None to look again.
    state: Option<(Option<Addon>, bool)>,
    /// The installed add-on's size on disk, added up once (every file of it is looked at).
    bytes: Option<u64>,
    /// Folders asked about, and whether the viewer may write there (asking writes a file).
    writable: Vec<(PathBuf, bool)>,
}

impl AddonUi {
    /// The installed add-on, and whether the trainer can run at all (a development copy of
    /// libtorch counts).
    fn state(&mut self) -> (Option<Addon>, bool) {
        self.state.get_or_insert_with(|| (addon::installed(), n2v::ready())).clone()
    }
    pub(crate) fn ready(&mut self) -> bool {
        self.state().1
    }
    pub(crate) fn installing(&self) -> bool {
        self.install.is_some()
    }
    pub(crate) fn look_again(&mut self) {
        self.state = None;
        self.writable.clear();
    }
    fn can_write(&mut self, f: &PathBuf) -> bool {
        if let Some(w) = self.writable.iter().find(|w| &w.0 == f) {
            return w.1;
        }
        let ok = addon::writable(f);
        self.writable.push((f.clone(), ok));
        ok
    }
}

fn size(b: u64) -> String {
    if b >= 1 << 30 { format!("{:.1} GB", b as f64 / 1e9) } else { format!("{:.0} MB", b as f64 / 1e6) }
}

impl App {
    /// The add-on: what is installed and Remove, or the card found, the package to download,
    /// where it goes, and Download; with progress and Cancel while it installs.
    pub(crate) fn n2v_addon_section(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let small = |s: String| RichText::new(s).size(11.5).color(p.text3);
        let ctx = ui.ctx().clone();
        let a = &mut self.n2v.addon;

        // Things finished in the background.
        if let Some(rx) = &a.removing {
            match rx.try_recv() {
                Ok(r) => {
                    a.note = Some(match r {
                        Ok(()) => {
                            if let Some(f) = pointer_file() {
                                let _ = std::fs::remove_file(f);
                            }
                            addon::set_chosen(None);
                            ("Removed".into(), false)
                        }
                        Err(e) => (format!("Couldn't remove it all: {e}"), true),
                    });
                    a.removing = None;
                    a.state = None;
                    a.bytes = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ui.label(RichText::new("Removing the add-on…").size(11.5).color(p.text2));
                    ctx.request_repaint_after(std::time::Duration::from_millis(200));
                    return;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => a.removing = None,
            }
        }
        if let Some(rx) = &a.card_rx {
            if let Ok(c) = rx.try_recv() {
                a.card = Some(c);
                a.card_rx = None;
            }
        }
        if a.card.is_none() && a.card_rx.is_none() {
            let (tx, rx) = channel();
            let c = ctx.clone();
            std::thread::spawn(move || {
                let _ = tx.send(addon::graphics_card());
                c.request_repaint();
            });
            a.card_rx = Some(rx);
        }
        if let Some(rx) = &a.folder_rx {
            if let Ok(f) = rx.try_recv() {
                if let Some(f) = f {
                    a.folder = Some(f);
                }
                a.folder_rx = None;
            }
        }
        if let Some(job) = &a.install {
            if let Ok(r) = job.rx.try_recv() {
                let job = a.install.take().unwrap();
                match r {
                    Ok(done) => {
                        // Remember the place only when it isn't the usual one.
                        let usual = addon::default_folder().is_some_and(|d| d == job.folder);
                        let saved = match (usual, pointer_file()) {
                            (true, Some(f)) => {
                                let _ = std::fs::remove_file(f);
                                Ok(())
                            }
                            (false, Some(f)) => f.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|_| std::fs::write(&f, job.folder.to_string_lossy().as_bytes())),
                            (_, None) => Ok(()),
                        };
                        addon::set_chosen((!usual).then(|| job.folder.clone()));
                        a.note = Some(match saved {
                            Ok(()) => (format!("Installed: {} add-on, {}", done.kind.name(), size(done.bytes())), false),
                            Err(e) => (format!("Installed; its folder not remembered: {e}"), true),
                        });
                    }
                    Err(e) if e == "Cancelled" => a.note = Some(("Cancelled: nothing was kept".into(), false)),
                    Err(e) => a.note = Some((e, true)),
                }
                a.state = None;
                a.bytes = None;
            }
        }

        let (installed, ready) = a.state();
        if let Some(job) = &a.install {
            let (done, total) = (job.pr.done.load(Ordering::Relaxed), job.pr.total.load(Ordering::Relaxed));
            let stage = job.pr.stage.lock().unwrap().clone();
            let Some(kind) = *job.kind.lock().unwrap() else {
                ui.label("Choose the package file");
                ctx.request_repaint_after(std::time::Duration::from_millis(200));
                return;
            };
            ui.label(format!("Installing the {} add-on into {}", kind.name(), job.folder.display()));
            let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
            ui.add(egui::ProgressBar::new(frac).desired_height(12.0).text(RichText::new(format!("{stage}  {} of {}", size(done), size(total))).size(10.5)));
            if ui.button("Cancel").clicked() {
                job.pr.cancel.store(true, Ordering::Relaxed);
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
            return;
        }
        match &installed {
            Some(i) => {
                let bytes = *a.bytes.get_or_insert_with(|| i.bytes());
                ui.label(format!("Installed: {} add-on (libtorch {})", i.kind.name(), i.libtorch));
                ui.label(small(format!("{} · {}", size(bytes), i.folder.display())));
                if let Some(Some(c)) = &a.card {
                    ui.label(small(format!("Graphics card: {c}")));
                }
                if a.confirm_remove {
                    ui.label(RichText::new(format!("Remove the add-on ({})?", size(bytes))).color(p.warn));
                    ui.horizontal(|ui| {
                        if ui.button("Remove").clicked() {
                            // A trainer still running holds the libraries open.
                            self.n2v.stop_trainers();
                            let (tx, rx) = channel();
                            let (i2, c) = (i.clone(), ctx.clone());
                            std::thread::spawn(move || {
                                // A trainer just ended can hold its libraries for a moment.
                                let mut r = addon::remove(&i2);
                                for _ in 0..20 {
                                    if r.is_ok() {
                                        break;
                                    }
                                    std::thread::sleep(std::time::Duration::from_millis(250));
                                    r = addon::remove(&i2);
                                }
                                let _ = tx.send(r);
                                c.request_repaint();
                            });
                            let a = &mut self.n2v.addon;
                            a.removing = Some(rx);
                            a.confirm_remove = false;
                        }
                        if ui.button("Keep").clicked() {
                            self.n2v.addon.confirm_remove = false;
                        }
                    });
                } else if ui.button("Remove…").clicked() {
                    a.confirm_remove = true;
                }
            }
            None if ready => {
                ui.label(small("Using the libtorch folder beside the trainer (a development copy)".into()));
            }
            None => self.n2v_offer(ui),
        }
        if let Some((m, bad)) = &self.n2v.addon.note {
            ui.label(RichText::new(m).size(11.5).color(if *bad { p.warn } else { p.text2 }));
        }
    }

    /// No add-on yet: what was found, what to download, and where to.
    fn n2v_offer(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let small = |s: String| RichText::new(s).size(11.5).color(p.text3);
        let a = &mut self.n2v.addon;
        if let Some(why) = addon::unsupported() {
            ui.label(RichText::new(why).color(p.warn));
            return;
        }
        let Some(card) = a.card.clone() else {
            ui.label(small("Looking for a graphics card…".into()));
            return;
        };
        let all = addon::packages();
        let Some(first) = addon::suggested(card.as_deref()) else { return };
        let kind = *a.kind.get_or_insert(first.kind);
        ui.label("Needs the Noise2Void add-on: PyTorch's libraries, from pytorch.org.");
        match (&card, cfg!(target_os = "macos")) {
            (Some(c), _) => ui.label(small(format!("Graphics card: {c}"))),
            (None, false) => ui.label(small("No NVIDIA graphics card: runs on the processor".into())),
            (None, true) => ui.label(small(String::new())),
        };
        if all.len() > 1 {
            for pk in &all {
                let text = format!("{}: {} download, about {} on disk", pk.kind.name(), size(pk.download), size(pk.kept));
                ui.radio_value(&mut a.kind, Some(pk.kind), text);
            }
        }
        let pkg: Package = all.iter().find(|p| p.kind == kind).cloned().unwrap_or(first);
        if all.len() == 1 {
            ui.label(small(format!("{} download, about {} on disk", size(pkg.download), size(pkg.kept))));
        }
        let usual = addon::default_folder();
        let usual_ok = usual.as_ref().is_some_and(|u| a.can_write(u));
        let folder = a.folder.clone().or_else(|| usual.clone().filter(|_| usual_ok));
        ui.horizontal(|ui| {
            ui.label("Into");
            if ui.add_enabled(a.folder_rx.is_none(), egui::Button::new("Choose…").small()).clicked() {
                let future = rfd::AsyncFileDialog::new().pick_folder();
                let (tx, rx) = channel();
                let c = ui.ctx().clone();
                std::thread::spawn(move || {
                    let _ = tx.send(pollster::block_on(future).map(|h| h.path().join("Noise2Void add-on")));
                    c.request_repaint();
                });
                a.folder_rx = Some(rx);
            }
        });
        match &folder {
            Some(f) => ui.label(small(f.display().to_string())),
            None => ui.label(RichText::new("The viewer's own folder can't be written to: choose a folder").size(11.5).color(p.warn)),
        };
        ui.label(small(format!("Needs {} free while installing", size(pkg.download + pkg.kept))));
        let can = folder.as_ref().is_some_and(|f| a.can_write(f));
        if ui.add_enabled(can, egui::Button::new(format!("Download and install ({})", size(pkg.download)))).clicked() {
            let folder = folder.unwrap();
            let pr = Arc::new(Progress::default());
            let (tx, rx) = channel();
            let (pr2, f2, pkg2, c) = (pr.clone(), folder.clone(), pkg.clone(), ui.ctx().clone());
            std::thread::spawn(move || {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| addon::install(&pkg2, &f2, &pr2))).unwrap_or_else(|_| Err("The install stopped unexpectedly".into()));
                let _ = tx.send(r);
                c.request_repaint();
            });
            a.note = None;
            a.install = Some(Install { kind: Arc::new(std::sync::Mutex::new(Some(pkg.kind))), folder, pr, rx });
            return;
        }
        // A computer without internet: the package fetched on another one.
        if ui.add_enabled(can, egui::Button::new("Install from a file…")).clicked() {
            let folder = folder.unwrap();
            let future = rfd::AsyncFileDialog::new().add_filter("libtorch package", &["zip"]).pick_file();
            let pr = Arc::new(Progress::default());
            let (tx, rx) = channel();
            let kind = Arc::new(std::sync::Mutex::new(None));
            let (pr2, f2, k2, c) = (pr.clone(), folder.clone(), kind.clone(), ui.ctx().clone());
            std::thread::spawn(move || {
                let r = match pollster::block_on(future).map(|h| h.path().to_path_buf()) {
                    Some(zip) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        *k2.lock().unwrap() = Some(addon::package_kind(&zip)?);
                        addon::install_from_file(&zip, &f2, &pr2)
                    }))
                    .unwrap_or_else(|_| Err("The install stopped unexpectedly".into())),
                    None => Err("No file chosen".into()),
                };
                let _ = tx.send(r);
                c.request_repaint();
            });
            a.note = None;
            a.install = Some(Install { kind, folder, pr, rx });
        }
    }
}
