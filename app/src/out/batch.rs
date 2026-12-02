//! File › Batch: the image's filters run on every ticked file, each result saved beside the others
//! in a folder, named after its file. A file the filters can't run on is passed over and listed.
//! Each file's image is the one with the shown image's name (HAADF, say), else its first.
//! Noise2Void's Each on its own saves its results the same way (`save_file`).

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use eframe::egui::{self, RichText};
use fsb_engine::export::{self, Look, Request, What};
use fsb_engine::graph::{FileId, FileSpec, Graph, OutRef, keys_for};
use fsb_engine::layers::{ImageInfo, Layer};
use fsb_engine::task::{Cx, Poll, Task};
use fsb_save::IfExists;

use crate::App;
use crate::out::save_ui::Kind;

/// How a run went: files tried of all, and those that failed, with why.
struct Ran {
    done: usize,
    total: usize,
    failed: Vec<(String, String)>,
}

pub(crate) struct Batch {
    pub(crate) show: bool,
    kind: Kind,
    filtered: bool,
    folder: Option<PathBuf>,
    /// Added to each file's name: `name_suffix.ext`.
    suffix: String,
    picking: Option<Task<Option<PathBuf>>>,
    run: Option<Task<Ran>>,
    /// How the last run went, or why it stopped.
    ran: Option<Result<Ran, String>>,
}

impl Default for Batch {
    fn default() -> Self {
        Batch { show: false, kind: Kind::Hspy, filtered: true, folder: None, suffix: "_filtered".into(), picking: None, run: None, ran: None }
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

/// What one batch run is given, copied when Start is pressed.
struct Plan {
    files: Vec<PathBuf>,
    /// The shown file's graph and the end of the channel's filters, and the image they were set
    /// up on.
    graph: Arc<Graph>,
    out: OutRef,
    from: ImageInfo,
    /// The name of the image they were set up on, to find the same one in each file.
    channel: Option<String>,
    to: SaveTo,
    /// Gives each file its turn among the heavy jobs; none in tests.
    queue: Option<Arc<fsb_engine::lanes::Queue>>,
}

/// Save one file's image (channel `channel`) through the graph `graph` gives for it, as `to`
/// says: the graph's file box follows the file, and the output given is saved (the original if
/// it is the file's channel itself). Frames given in `finished` are already done. Gives where it
/// was saved.
pub(crate) fn save_file(file: &Path, channel: usize, graph: &dyn Fn(&ImageInfo) -> Result<(Graph, OutRef), String>, finished: Vec<Option<Arc<Vec<f32>>>>, to: &SaveTo, cancel: Arc<AtomicBool>) -> Result<PathBuf, String> {
    export::guarded(|| {
        let l = fsb_engine::loader::read_file(file, channel)?;
        let info = ImageInfo::of(&l);
        let (g, out) = graph(&info)?;
        let keys = keys_for(&info.channels, channel + 1);
        let id = FileId { key: 0, path: file.to_path_buf(), version: 0 };
        let files = export::held_files(&id, &keys, &info, l.meta.frames.max(l.nframes), l.data.clone());
        let what = if g.route(&out).rows.is_empty() { What::Original } else { What::Processed };
        let status: export::Status = Arc::new(Mutex::new((0.0, String::new())));
        let r = Request {
            path: out_path(&to.folder, file, &to.suffix, to.kind.ext()),
            if_exists: IfExists::KeepBoth,
            format: to.kind.format(Default::default()),
            what,
            all_channels: false,
            file: file.to_path_buf(),
            file_key: 0,
            channel,
            frame: 0,
            nframes: l.nframes,
            info,
            data: l.data.clone(),
            graph: Arc::new(g),
            out,
            files,
            following: Some(id),
            finished,
            look: to.look,
            threads: to.threads,
            made: None,
            pixel_size: None,
            record: true,
        };
        let out = fsb_engine::lanes::install(fsb_engine::lanes::Lane::Heavy, || export::run(&r, cancel.clone(), status))?;
        Ok(out.path.unwrap_or(r.path))
    })
}

/// A graph for a file: its channel `info.channel`, with the filters of a list carried to it as
/// Keep filters carries them (lengths in nm, Auto settings worked out again). A filter switched
/// on that can't run on the file stops it.
fn carried_to(layers: &[Layer], from: &ImageInfo, to: &ImageInfo) -> Result<(Graph, OutRef), String> {
    let mut carried = Vec::with_capacity(layers.len());
    for src in layers {
        let (layer, cant) = crate::filters::follow::carried_layer(src, from, to, false);
        if cant && src.on {
            return Err(format!("{} can't run on it", src.filter.name()));
        }
        carried.push(layer);
    }
    Ok(line_on(to, &carried))
}

/// A graph of a file whose channel `info.channel` goes through `layers`, and the list's end.
pub(crate) fn line_on(info: &ImageInfo, layers: &[Layer]) -> (Graph, OutRef) {
    let keys = keys_for(&info.channels, info.channel + 1);
    Graph::of_list(FileSpec::Follow, &keys[info.channel], layers)
}

/// What Batch says for a file whose filters are a graph.
const CANT_RUN_A_GRAPH: &str = "Batch can't run a graph";

/// Save every file of the plan in turn, saying which one it is on, until done or stopped.
fn run(plan: Plan, cx: &Cx) -> Ran {
    let total = plan.files.len();
    let mut ran = Ran { done: 0, total, failed: Vec::new() };
    for (i, file) in plan.files.iter().enumerate() {
        if cx.stopped() {
            break;
        }
        let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        // One turn for each file: a Run pressed meanwhile starts between two files.
        let _turn = match &plan.queue {
            Some(q) => {
                if q.busy() {
                    cx.report(i as f32 / total.max(1) as f32, "Waiting");
                }
                let ticket = fsb_engine::lanes::Ticket { file: None, quick: false, bulk: true, beside: false, label: "Batch".into(), stop: fsb_engine::task::Stop::flag(cx.flag()) };
                match q.enter(ticket) {
                    Ok(t) => Some(t),
                    Err(_) => break,
                }
            }
            None => None,
        };
        cx.report(i as f32 / total.max(1) as f32, &format!("{} of {total}  {name}", i + 1));
        let layers = plan.graph.list(&plan.out);
        let carry = |to: &ImageInfo| carried_to(&layers, &plan.from, to);
        let channel = fsb_engine::loader::channel_named(file, plan.channel.as_deref());
        let outcome = save_file(file, channel, &carry, Vec::new(), &plan.to, cx.flag());
        if let Err(e) = outcome {
            if !cx.stopped() {
                ran.failed.push((name, e));
            }
        }
        ran.done = i + 1;
    }
    ran
}

/// Format, folder and the name each result is given, as Batch shows them.
pub(crate) fn save_options(ui: &mut egui::Ui, p: &crate::style::Pal, kind: &mut Kind, folder: &Option<PathBuf>, picking: &mut Option<Task<Option<PathBuf>>>, suffix: &mut String) {
    egui::ComboBox::from_label("Format").selected_text(kind.label()).show_ui(ui, |ui| {
        for k in Kind::ALL {
            ui.selectable_value(kind, k, k.label());
        }
    });
    ui.horizontal(|ui| {
        if ui.button("Folder…").clicked() && picking.is_none() {
            *picking = Some(crate::jobs::ask(ui.ctx(), rfd::AsyncFileDialog::new().pick_folder()));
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
pub(crate) fn take_picked(picking: &mut Option<Task<Option<PathBuf>>>, folder: &mut Option<PathBuf>) {
    let Some(t) = picking else { return };
    match t.poll() {
        Poll::Running => {}
        Poll::Done(picked) => {
            *picking = None;
            if picked.is_some() {
                *folder = picked;
            }
        }
        Poll::Lost => *picking = None,
    }
}

impl App {
    /// The ticked files in the browser's order.
    pub(crate) fn ticked_files(&self) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = self.browser.files.iter().map(|e| e.path.clone()).filter(|p| self.browser.ticked.contains(p)).collect();
        v.dedup();
        v
    }

    /// Batch runs a list of filters: the file on screen has a graph.
    fn batch_refused(&self) -> bool {
        self.shown.as_ref().is_some_and(|s| self.layers.is_graph(s.key))
    }

    pub(crate) fn open_batch(&mut self) {
        if self.batch_refused() {
            self.save.say(CANT_RUN_A_GRAPH.to_string());
            return;
        }
        self.batch.show = true;
        if self.batch.folder.is_none() {
            self.batch.folder = self.browser.folder.clone();
        }
    }

    pub(crate) fn batch_window(&mut self, ctx: &egui::Context) {
        take_picked(&mut self.batch.picking, &mut self.batch.folder);
        if let Some(t) = &mut self.batch.run {
            let ended = match t.poll() {
                Poll::Running => None,
                Poll::Done(r) => Some(Ok(r)),
                Poll::Lost => Some(Err("It stopped unexpectedly".to_string())),
            };
            if ended.is_some() {
                self.batch.run = None;
                self.batch.ran = ended;
            }
        }
        if !self.batch.show {
            return;
        }
        let p = self.pal;
        let files = self.ticked_files();
        let saving = self.shown.as_ref().map(|s| self.layers.for_saving((s.key, s.channel), &s.meta.channels));
        let layers = saving.as_ref().map(|(g, out, _)| g.list(out)).unwrap_or_default();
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
            match (&b.run, &b.ran) {
                (Some(t), _) => {
                    let (frac, what) = t.progress();
                    crate::jobs::progress_row(ui, t, frac, what);
                }
                (None, Some(Ok(r))) => {
                    ui.label(format!("Saved {} of {}", r.done - r.failed.len(), r.total));
                    for (n, e) in &r.failed {
                        ui.label(RichText::new(format!("{n}: {e}")).size(11.0).color(p.text3));
                    }
                }
                (None, Some(Err(e))) => {
                    ui.label(RichText::new(e).size(11.0).color(p.text3));
                }
                (None, None) => {}
            }
            let ready = !files.is_empty() && b.folder.is_some() && b.run.is_none() && (!b.filtered || on > 0);
            if ui.add_enabled(ready, egui::Button::new("Start")).clicked() {
                start = true;
            }
        });
        self.batch.show = open;
        if start && self.batch_refused() {
            self.batch.show = false;
            self.save.say(CANT_RUN_A_GRAPH.to_string());
        } else if start {
            // With no image shown, a file's own channel alone.
            let (graph, out, _) = saving.unwrap_or_else(|| {
                let (g, out) = Graph::of_list(FileSpec::Follow, "", &[]);
                (Arc::new(g), out, Vec::new())
            });
            // The original: the channel the filters start from.
            let out = if self.batch.filtered { out } else { graph.route(&out).start.unwrap_or(out) };
            self.start_batch(files, graph, out);
        }
    }

    /// How Batch saves pictures: the image's colour map, gamma and scale (plain or log), with
    /// each file's limits at the percentiles on screen.
    pub(crate) fn batch_look(&self) -> Look {
        Look { look: self.unseen_look(), scale_bar: true, percentiles: Some((self.pic.disp.image.lo_pct as f64, self.pic.disp.image.hi_pct as f64)) }
    }

    /// Threads for saving: half the processor's.
    pub(crate) fn batch_threads(&self) -> usize {
        let cores = fsb_engine::lanes::cores();
        (cores / 2).max(1)
    }

    /// The name of the image shown, to find the same image in other files.
    pub(crate) fn shown_channel_name(&self) -> Option<String> {
        self.shown.as_ref().and_then(|s| s.meta.channels.get(s.channel).cloned())
    }

    fn start_batch(&mut self, files: Vec<PathBuf>, graph: Arc<Graph>, out: OutRef) {
        let Some(folder) = self.batch.folder.clone() else { return };
        let from = self.shown.as_ref().map(|s| ImageInfo::of(s)).unwrap_or_default();
        let to = SaveTo { kind: self.batch.kind, folder, suffix: self.batch.suffix.clone(), look: self.batch_look(), threads: self.batch_threads() };
        let plan = Plan { files, graph, out, from, channel: self.shown_channel_name(), to, queue: Some(self.layers.queue.clone()) };
        match Task::spawn_named("batch", crate::repaint(&self.ctx), move |cx| run(plan, cx)) {
            Ok(t) => {
                self.batch.run = Some(t);
                self.batch.ran = None;
            }
            Err(e) => self.batch.ran = Some(Err(format!("Could not start: {e}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run, as Start runs it, waited for.
    fn run_to_end(plan: Plan) -> Ran {
        let mut t = Task::spawn(|| {}, move |cx| run(plan, cx));
        match t.wait(std::time::Duration::from_secs(60)) {
            Poll::Done(r) => r,
            _ => panic!("the run didn't end"),
        }
    }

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
        let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
        let layers = vec![Layer::new(fsb_engine::layers::Registry::builtin().get("gaussian").unwrap(), &from)];
        let look = Look::at_percentiles(fsb_engine::Colormap::TORCH, 1.0, 0.5, 99.5, true);
        let (graph, out_ref) = Graph::of_list(FileSpec::Follow, "HAADF", &layers);
        let plan = Plan { files, graph: Arc::new(graph), out: out_ref, from, channel: None, to: SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_g".into(), look, threads: 2 }, queue: None };
        let p = run_to_end(plan);
        assert_eq!((p.done, p.total), (3, 3));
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
        let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
        let layers = vec![Layer::new(Arc::new(Noise2Void::with(model)), &from)];
        let look = Look::at_percentiles(fsb_engine::Colormap::TORCH, 1.0, 0.5, 99.5, true);
        let (graph, out_ref) = Graph::of_list(FileSpec::Follow, "HAADF", &layers);
        let plan = Plan { files, graph: Arc::new(graph), out: out_ref, from, channel: Some("HAADF".into()), to: SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_n2v".into(), look, threads: 2 }, queue: None };
        let p = run_to_end(plan);
        let cmds = stand_in::commands(&log);
        set_starter(None);
        assert!(p.done == 2 && p.failed.is_empty(), "{:?}", p.failed);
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
