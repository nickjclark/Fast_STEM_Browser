//! File › Batch: the image's filters run on every ticked file, each result saved beside the others
//! in a folder, named after its file. A file the filters can't run on is passed over and listed.
//! Each file's image is the one with the shown image's name (HAADF, say), else its first.
//! Noise2Void's Each on its own saves its results the same way (`save_file`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};

use eframe::egui::{self, RichText};
use fsb_engine::export::{self, Format, Look, Request, What};
use fsb_engine::layers::{ImageInfo, Layer};
use fsb_engine::loader::Loaded;
use fsb_save::IfExists;

use crate::App;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Hspy,
    Tiff,
    Png,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::Hspy => "HyperSpy (.hspy)",
            Kind::Tiff => "TIFF",
            Kind::Png => "PNG",
        }
    }
    fn ext(self) -> &'static str {
        match self {
            Kind::Hspy => "hspy",
            Kind::Tiff => "tif",
            Kind::Png => "png",
        }
    }
    fn format(self) -> Format {
        match self {
            Kind::Hspy => Format::Hspy,
            Kind::Tiff => Format::Tiff { ty: Default::default() },
            Kind::Png => Format::Png,
        }
    }
}

/// How a run is going: files done of all, the one being worked on, and each file's outcome.
#[derive(Default)]
struct Progress {
    done: usize,
    total: usize,
    now: String,
    failed: Vec<(String, String)>,
    finished: bool,
}

pub(crate) struct Batch {
    pub(crate) show: bool,
    kind: Kind,
    filtered: bool,
    folder: Option<PathBuf>,
    /// Added to each file's name: `name_suffix.ext`.
    suffix: String,
    picking: Option<Receiver<Option<PathBuf>>>,
    run: Option<(Arc<Mutex<Progress>>, Arc<AtomicBool>)>,
}

impl Default for Batch {
    fn default() -> Self {
        Batch { show: false, kind: Kind::Hspy, filtered: true, folder: None, suffix: "_filtered".into(), picking: None, run: None }
    }
}

/// Where and how results are saved: format, folder and the ending added to each file's name.
pub(crate) struct SaveTo {
    pub kind: Kind,
    pub folder: PathBuf,
    pub suffix: String,
    pub look: Look,
    pub threads: usize,
}

/// `dir/name<suffix>.ext` for `file`.
fn out_path(dir: &Path, file: &Path, suffix: &str, ext: &str) -> PathBuf {
    let stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    dir.join(format!("{stem}{suffix}.{ext}"))
}

fn info_of(l: &Loaded) -> ImageInfo {
    ImageInfo { w: l.meta.w, h: l.meta.h, scale: l.meta.scale, unit: l.meta.unit.clone(), channels: l.meta.channels.clone(), channel: l.channel, timing: l.meta.timing.clone() }
}

/// What one batch run is given, copied when Start is pressed.
struct Plan {
    files: Vec<PathBuf>,
    /// The filters, and the image they were set up on.
    layers: Vec<Layer>,
    from: ImageInfo,
    /// The name of the image they were set up on, to find the same one in each file.
    channel: Option<String>,
    to: SaveTo,
}

/// Save one file's image (channel `channel`) through the layers `layers` gives for it, as
/// `to` says. Frames given in `finished` are already done. Gives where it was saved.
pub(crate) fn save_file(file: &Path, channel: usize, layers: &dyn Fn(&ImageInfo) -> Result<Vec<Layer>, String>, finished: Vec<Option<Arc<Vec<f32>>>>, to: &SaveTo, cancel: Arc<AtomicBool>) -> Result<PathBuf, String> {
    export::guarded(|| {
        let l = fsb_engine::loader::read_file(file, channel)?;
        let info = info_of(&l);
        let layers = layers(&info)?;
        let status: export::Status = Arc::new(Mutex::new((0.0, String::new())));
        let r = Request {
            path: out_path(&to.folder, file, &to.suffix, to.kind.ext()),
            if_exists: IfExists::KeepBoth,
            format: to.kind.format(),
            what: if layers.is_empty() { What::Original } else { What::Processed },
            all_channels: false,
            file: file.to_path_buf(),
            file_key: 0,
            channel,
            frame: 0,
            nframes: l.nframes,
            info,
            data: l.data.clone(),
            layers,
            finished,
            look: to.look,
            threads: to.threads,
            made: None,
            pixel_size: None,
        };
        let out = export::run(&r, cancel.clone(), status)?;
        Ok(out.path.unwrap_or(r.path))
    })
}

fn run(plan: Plan, pr: Arc<Mutex<Progress>>, cancel: Arc<AtomicBool>) {
    for (i, file) in plan.files.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        {
            let mut p = pr.lock().unwrap();
            p.now = name.clone();
        }
        // Carried as Keep filters carries them: lengths in nm, Auto settings worked out again.
        let carry = |to: &ImageInfo| {
            let mut layers = Vec::new();
            for src in &plan.layers {
                let (layer, cant) = crate::layers_ui::follow::carried_layer(src, &plan.from, to, false);
                if cant && src.on {
                    return Err(format!("{} can't run on it", src.filter.name()));
                }
                layers.push(layer);
            }
            Ok(layers)
        };
        let channel = fsb_engine::loader::channel_named(file, plan.channel.as_deref());
        let outcome = save_file(file, channel, &carry, Vec::new(), &plan.to, cancel.clone());
        let mut p = pr.lock().unwrap();
        if let Err(e) = outcome {
            if !cancel.load(Ordering::Relaxed) {
                p.failed.push((name, e));
            }
        }
        p.done = i + 1;
    }
    pr.lock().unwrap().finished = true;
}

/// Format, folder and the name each result is given, as Batch shows them.
pub(crate) fn save_options(ui: &mut egui::Ui, p: &crate::style::Pal, kind: &mut Kind, folder: &Option<PathBuf>, picking: &mut Option<Receiver<Option<PathBuf>>>, suffix: &mut String) {
    egui::ComboBox::from_label("Format").selected_text(kind.label()).show_ui(ui, |ui| {
        for k in [Kind::Hspy, Kind::Tiff, Kind::Png] {
            ui.selectable_value(kind, k, k.label());
        }
    });
    ui.horizontal(|ui| {
        if ui.button("Folder…").clicked() && picking.is_none() {
            let (tx, rx) = channel();
            let future = rfd::AsyncFileDialog::new().pick_folder();
            std::thread::spawn(move || {
                let _ = tx.send(pollster::block_on(future).map(|h| h.path().to_path_buf()));
            });
            *picking = Some(rx);
        }
        let shown = folder.as_ref().map_or("none".into(), |f| f.to_string_lossy().into_owned());
        ui.label(RichText::new(shown).size(11.0).color(p.text2));
    });
    ui.horizontal(|ui| {
        ui.label("Name");
        ui.label(RichText::new("name").color(p.text3));
        ui.add(egui::TextEdit::singleline(suffix).desired_width(90.0));
        ui.label(RichText::new(format!(".{}", kind.ext())).color(p.text3));
    });
}

/// A folder picked in the dialog, once it is.
pub(crate) fn take_picked(picking: &mut Option<Receiver<Option<PathBuf>>>, folder: &mut Option<PathBuf>) {
    if let Some(rx) = picking {
        if let Ok(picked) = rx.try_recv() {
            *picking = None;
            if picked.is_some() {
                *folder = picked;
            }
        }
    }
}

impl App {
    /// The ticked files in the browser's order.
    pub(crate) fn ticked_files(&self) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = self.files.iter().map(|e| e.path.clone()).filter(|p| self.ticked.contains(p)).collect();
        v.dedup();
        v
    }

    pub(crate) fn open_batch(&mut self) {
        self.batch.show = true;
        if self.batch.folder.is_none() {
            self.batch.folder = self.folder.clone();
        }
    }

    pub(crate) fn batch_window(&mut self, ctx: &egui::Context) {
        take_picked(&mut self.batch.picking, &mut self.batch.folder);
        if !self.batch.show {
            return;
        }
        let p = self.pal;
        let files = self.ticked_files();
        let layers = self.shown.as_ref().map(|s| self.layers.current_layers(s.key, s.channel)).unwrap_or_default();
        let mut open = true;
        let mut start = false;
        egui::Window::new("Batch").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
            let b = &mut self.batch;
            let on = layers.iter().filter(|l| l.on).count();
            ui.label(format!("{} ticked file{}", files.len(), if files.len() == 1 { "" } else { "s" }));
            ui.horizontal(|ui| {
                ui.radio_value(&mut b.filtered, true, format!("With filters ({on})"));
                ui.radio_value(&mut b.filtered, false, "Original");
            });
            save_options(ui, &p, &mut b.kind, &b.folder, &mut b.picking, &mut b.suffix);
            ui.separator();
            match &b.run {
                Some((pr, cancel)) => {
                    let g = pr.lock().unwrap();
                    if g.finished {
                        let ok = g.done - g.failed.len();
                        ui.label(format!("Saved {ok} of {}", g.total));
                        for (n, e) in &g.failed {
                            ui.label(RichText::new(format!("{n}: {e}")).size(11.0).color(p.text3));
                        }
                    } else {
                        ui.add(egui::ProgressBar::new((g.done as f32) / (g.total.max(1) as f32)).text(format!("{} of {}  {}", g.done + 1, g.total, g.now)));
                        if ui.button("Cancel").clicked() {
                            cancel.store(true, Ordering::Relaxed);
                        }
                        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
                    }
                }
                None => {}
            }
            let running = b.run.as_ref().is_some_and(|(pr, _)| !pr.lock().unwrap().finished);
            let ready = !files.is_empty() && b.folder.is_some() && !running && (!b.filtered || on > 0);
            if ui.add_enabled(ready, egui::Button::new("Start")).clicked() {
                start = true;
            }
        });
        self.batch.show = open;
        if start {
            self.start_batch(files, if self.batch.filtered { layers } else { Vec::new() });
        }
    }

    /// How Batch saves pictures: the colour map and contrast on screen.
    pub(crate) fn batch_look(&self) -> Look {
        Look {
            colormap: self.disp.image.cmap,
            lo: 0.0,
            hi: 0.0,
            gamma: self.disp.image.gamma,
            scale_bar: true,
            percentiles: Some((self.disp.image.lo_pct as f64, self.disp.image.hi_pct as f64)),
        }
    }

    /// Threads for saving: half the processor's.
    pub(crate) fn batch_threads(&self) -> usize {
        let cores = self.args.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
        (cores / 2).max(1)
    }

    /// The name of the image shown, to find the same image in other files.
    pub(crate) fn shown_channel_name(&self) -> Option<String> {
        self.shown.as_ref().and_then(|s| s.meta.channels.get(s.channel).cloned())
    }

    fn start_batch(&mut self, files: Vec<PathBuf>, layers: Vec<Layer>) {
        let Some(folder) = self.batch.folder.clone() else { return };
        let from = self.shown.as_ref().map(|s| info_of(s)).unwrap_or_default();
        let pr = Arc::new(Mutex::new(Progress { total: files.len(), ..Default::default() }));
        let cancel = Arc::new(AtomicBool::new(false));
        let to = SaveTo { kind: self.batch.kind, folder, suffix: self.batch.suffix.clone(), look: self.batch_look(), threads: self.batch_threads() };
        let plan = Plan { files, layers, from, channel: self.shown_channel_name(), to };
        let (pr2, c2) = (pr.clone(), cancel.clone());
        let ctx = self.ctx.clone();
        let spawned = std::thread::Builder::new().name("batch".into()).spawn(move || {
            run(plan, pr2, c2);
            ctx.request_repaint();
        });
        if spawned.is_ok() {
            self.batch.run = Some((pr, cancel));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_ticked_file_is_filtered_and_saved_and_a_bad_one_listed() {
        use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
        let dir = std::env::temp_dir().join(format!("fsb_batch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let (h, w) = (32, 48);
        let mut files = Vec::new();
        for k in 0..2 {
            let img: Vec<f32> = (0..h * w).map(|i| ((i * (k + 3)) % 17) as f32).collect();
            let p = dir.join(format!("im{k}.tif"));
            let s = fsb_save::Signal::image("HAADF", h, w, &img).calibrated(0.1, "nm");
            export_tiff(&p, &s, &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &fsb_save::Job::new()).unwrap();
            files.push(p);
        }
        files.push(dir.join("missing.tif"));
        let from = info_of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
        let layers = vec![Layer::new(fsb_engine::layers::Registry::builtin().get("gaussian").unwrap(), &from)];
        let look = Look { colormap: fsb_engine::Colormap::TORCH, lo: 0.0, hi: 0.0, gamma: 1.0, scale_bar: true, percentiles: Some((0.5, 99.5)) };
        let plan = Plan { files, layers, from, channel: None, to: SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_g".into(), look, threads: 2 } };
        let pr = Arc::new(Mutex::new(Progress { total: 3, ..Default::default() }));
        run(plan, pr.clone(), Arc::new(AtomicBool::new(false)));
        let p = pr.lock().unwrap();
        assert!(p.finished && p.done == 3);
        assert_eq!(p.failed.len(), 1, "{:?}", p.failed);
        assert_eq!(p.failed[0].0, "missing.tif");
        for k in 0..2 {
            let saved = fsb_engine::reader::open(&out.join(format!("im{k}_g.tif")), 0).unwrap();
            assert_eq!((saved.w, saved.h), (w, h));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn each_result_is_named_after_its_file() {
        let p = out_path(Path::new("/out"), Path::new("/data/1350 HAADF.emd"), "_filtered", "tif");
        assert_eq!(p, Path::new("/out").join("1350 HAADF_filtered.tif"));
    }

    /// Train on one image, Use as filter, then Batch: the Noise2Void filter goes to every file
    /// with its model, which the trainer that applies it loads once, not once a file.
    #[test]
    fn a_noise2void_filter_carries_its_model_to_every_file() {
        use fsb_engine::n2v::filter::{Model, Noise2Void, set_starter};
        use fsb_engine::n2v::stand_in;
        use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
        let dir = std::env::temp_dir().join(format!("fsb_batch_n2v_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let (h, w) = (24, 40);
        let mut files = Vec::new();
        let mut inputs = Vec::new();
        for (k, n) in [1usize, 3].into_iter().enumerate() {
            let img: Vec<f32> = (0..n * h * w).map(|i| ((i * (k + 3)) % 17) as f32).collect();
            let p = dir.join(format!("im{k}.tif"));
            let s = if n == 1 { fsb_save::Signal::image("HAADF", h, w, &img) } else { fsb_save::Signal::series("HAADF", n, h, w, &img) };
            export_tiff(&p, &s.calibrated(0.1, "nm"), &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &fsb_save::Job::new()).unwrap();
            files.push(p);
            inputs.push((n, img));
        }
        let log: stand_in::Log = Default::default();
        let l2 = log.clone();
        set_starter(Some(Box::new(move || Ok(stand_in::logging(0, l2.clone())))));
        let meta = serde_json::json!({"settings": {"deco": false}, "steps_done": 10, "source": "im0.tif"});
        let model = Model::new("trained on im0.tif".into(), stand_in::model_file(&meta), meta);
        let from = info_of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
        let layers = vec![Layer::new(Arc::new(Noise2Void::with(model)), &from)];
        let look = Look { colormap: fsb_engine::Colormap::TORCH, lo: 0.0, hi: 0.0, gamma: 1.0, scale_bar: true, percentiles: Some((0.5, 99.5)) };
        let plan = Plan { files, layers, from, channel: Some("HAADF".into()), to: SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_n2v".into(), look, threads: 2 } };
        let pr = Arc::new(Mutex::new(Progress { total: 2, ..Default::default() }));
        run(plan, pr.clone(), Arc::new(AtomicBool::new(false)));
        let cmds = stand_in::commands(&log);
        set_starter(None);
        let p = pr.lock().unwrap();
        assert!(p.finished && p.failed.is_empty(), "{:?}", p.failed);
        // The stand-in halves each frame.
        for (k, (n, img)) in inputs.iter().enumerate() {
            let saved = fsb_engine::reader::open(&out.join(format!("im{k}_n2v.tif")), 0).unwrap();
            assert_eq!((saved.w, saved.h, saved.frames), (w, h, *n));
            let got = saved.frames_up_to(*n).unwrap();
            assert!(got.iter().zip(img).all(|(a, b)| *a == 0.5 * b));
        }
        assert_eq!(cmds, ["load", "denoise", "denoise", "denoise", "denoise"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
