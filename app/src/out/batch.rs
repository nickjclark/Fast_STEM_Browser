//! File › Batch: the image's filters run on every ticked file, each result saved beside the others
//! in a folder, named after its file. A file the filters can't run on is passed over and listed.
//! Each file's image is the one with the shown image's name (HAADF, say), else its first.
//! Noise2Void's Each on its own saves its results the same way (`save_file`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use eframe::egui::{self, RichText};
use fsb_engine::export::{self, Look, Request};
use fsb_engine::graph::{FileId, FileSpec, Graph, OnDisk, OutRef, OutputDef, Recipe, SaveAs, Shape, What, keys_for};
use fsb_engine::filters::{ImageInfo, Layer};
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
    /// The shown file's recipe, with what the picture shows as what it shows, and what every
    /// output of it was on that file (the shapes the other files' are fitted from).
    recipe: Recipe,
    shapes: Arc<Vec<(OutRef, OutputDef, Shape)>>,
    /// The name of the image they were set up on, to find the same one in each file.
    channel: Option<String>,
    to: SaveTo,
    /// Gives each file its turn among the heavy jobs; none in tests.
    queue: Option<Arc<fsb_engine::lanes::Queue>>,
}

impl Plan {
    /// A plan for a graph on the file `from` was read from: what is saved is `out`, or what each
    /// Save box in the graph is wired to. `keys` are the file's channel keys.
    fn of(files: Vec<PathBuf>, graph: Graph, out: OutRef, from_file: &Path, keys: &[String], from: ImageInfo, channel: Option<String>, to: SaveTo, queue: Option<Arc<fsb_engine::lanes::Queue>>) -> Plan {
        let left = FileId { key: 0, path: from_file.to_path_buf(), version: 0 };
        let mut then = OnDisk::new();
        then.tell_like(&left, keys, &from, 1);
        then.tell_also(&left, &export::scans_of(&left));
        let shapes = Arc::new(graph.shapes(&then, Some(&left)));
        let mut recipe = Recipe::new(graph);
        recipe.show(Some(out));
        Plan { files, recipe, shapes, channel, to, queue }
    }
}

/// One file's image (channel `channel`) as a save works on it: read, with the files a graph on it
/// reads through.
struct Read {
    loaded: fsb_engine::loader::Loaded,
    info: ImageInfo,
    id: FileId,
    files: Arc<dyn fsb_engine::graph::Files>,
}

fn read_for(file: &Path, channel: usize) -> Result<Read, String> {
    let loaded = fsb_engine::loader::read_file(file, channel)?;
    let info = ImageInfo::of(&loaded);
    let keys = keys_for(&info.channels, channel + 1);
    let id = FileId { key: 0, path: file.to_path_buf(), version: 0 };
    let files = export::held_files_with(&id, &keys, &info, loaded.meta.frames.max(loaded.nframes), loaded.data.clone(), &export::scans_of(&id));
    Ok(Read { loaded, info, id, files })
}

/// The save of one output of `g` in the format and place `to` says, but for the name `path`.
#[allow(clippy::too_many_arguments)]
fn request_of(file: &Path, channel: usize, r: &Read, g: Arc<Graph>, out: OutRef, path: PathBuf, kind: Kind, finished: Vec<Option<Arc<Vec<f32>>>>, to: &SaveTo) -> Request {
    // The file's own channel as it is, or the result of the boxes behind the output.
    let keys = keys_for(&r.info.channels, channel + 1);
    let route = g.route(&out);
    let own = route.rows.is_empty() && out.output == keys[channel] && matches!(g.node(out.node).map(|n| &n.what), Some(What::File(_)));
    Request {
        path,
        if_exists: IfExists::KeepBoth,
        format: kind.format(Default::default()),
        what: if own { export::What::Original } else { export::What::Processed },
        all_channels: false,
        file: file.to_path_buf(),
        file_key: 0,
        channel,
        frame: 0,
        nframes: r.loaded.nframes,
        info: r.info.clone(),
        data: r.loaded.data.clone(),
        graph: g,
        out,
        files: r.files.clone(),
        following: Some(r.id.clone()),
        finished,
        look: to.look,
        threads: to.threads,
        made: None,
        pixel_size: None,
    }
}

/// Run a save and give where it was written.
fn write(r: &Request, cancel: Arc<AtomicBool>) -> Result<PathBuf, String> {
    let status: export::Status = Arc::new(Mutex::new((0.0, String::new())));
    let out = fsb_engine::lanes::install(fsb_engine::lanes::Lane::Heavy, || export::run(r, cancel, status))?;
    Ok(out.path.unwrap_or_else(|| r.path.clone()))
}

/// Save one file's image (channel `channel`) through the graph `graph` gives for it, as `to`
/// says: the graph's file box follows the file, and the output given is saved (the original if
/// it is the file's channel itself). Frames given in `finished` are already done. Gives where it
/// was saved.
pub(crate) fn save_file(file: &Path, channel: usize, graph: &dyn Fn(&ImageInfo) -> Result<(Graph, OutRef), String>, finished: Vec<Option<Arc<Vec<f32>>>>, to: &SaveTo, cancel: Arc<AtomicBool>) -> Result<PathBuf, String> {
    export::guarded(|| {
        let r = read_for(file, channel)?;
        let (g, out) = graph(&r.info)?;
        let request = request_of(file, channel, &r, Arc::new(g), out, out_path(&to.folder, file, &to.suffix, to.kind.ext()), to.kind, finished, to);
        write(&request, cancel)
    })
}

/// The format a Save box writes, as Batch and File > Save name them.
fn kind_of(how: SaveAs) -> Kind {
    match how {
        SaveAs::Hspy => Kind::Hspy,
        SaveAs::Tiff => Kind::Tiff,
        SaveAs::Png => Kind::Png,
    }
}

/// Save one file as the plan says: the plan's recipe carried to the file, then each Save box in it
/// writes its file; with none, what the picture showed is saved. A file the graph can't run on
/// gives why.
fn save_carried(file: &Path, channel: usize, plan: &Plan, cancel: Arc<AtomicBool>) -> Result<(), String> {
    export::guarded(|| {
        let r = read_for(file, channel)?;
        let carried = plan.recipe.carried(r.files.as_ref(), Some(&r.id), &plan.shapes, &HashSet::new());
        let g = carried.recipe.graph();
        // What is saved: each Save box's file, or the picture's.
        let savers = g.savers();
        let mut saves: Vec<(OutRef, Kind, PathBuf)> = savers.iter().map(|(id, how, from)| (from.clone(), kind_of(*how), out_path(&plan.to.folder, file, &g.ending_of(*id), kind_of(*how).ext()))).collect();
        if savers.is_empty() {
            let Some(out) = carried.recipe.shown().cloned() else { return Err(format!("No {}", plan.channel.as_deref().unwrap_or("image"))) };
            saves.push((out, plan.to.kind, out_path(&plan.to.folder, file, &plan.to.suffix, plan.to.kind.ext())));
        }
        // What the file can't give, or can't run, where it is behind what is saved.
        for (out, _, _) in &saves {
            let behind = g.behind(out);
            if let Some(w) = carried.broken.iter().find(|w| behind.node(w.to.node).is_some()) {
                return Err(format!("No {}", w.from.output));
            }
            if let Some(n) = carried.parked.iter().filter_map(|id| behind.node(*id)).next() {
                let name = match &n.what {
                    What::Box(def) => def.name(),
                    What::File(_) => "A box",
                };
                return Err(format!("{name} can't run on it"));
            }
        }
        // A scan is not a picture: a file whose picture is its scan is passed over.
        let shapes = g.shapes(r.files.as_ref(), Some(&r.id));
        if saves.iter().any(|(out, _, _)| shapes.iter().any(|s| s.0 == *out && s.1.kind == fsb_engine::graph::DataKind::FourD)) {
            return Err("4D file".into());
        }
        let graph = Arc::new(g.clone());
        for (out, kind, path) in saves {
            let request = request_of(file, channel, &r, graph.clone(), out, path, kind, Vec::new(), &plan.to);
            write(&request, cancel.clone())?;
        }
        Ok(())
    })
}

/// A graph of a file whose channel `info.channel` goes through `layers`, and the list's end.
pub(crate) fn line_on(info: &ImageInfo, layers: &[Layer]) -> (Graph, OutRef) {
    let keys = keys_for(&info.channels, info.channel + 1);
    Graph::of_list(FileSpec::Follow, &keys[info.channel], layers)
}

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
        let channel = fsb_engine::loader::channel_named(file, plan.channel.as_deref());
        let outcome = save_carried(file, channel, &plan, cx.flag());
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
/// `named`: the format and ending are Batch's own, where no Save box gives them.
pub(crate) fn save_options(ui: &mut egui::Ui, p: &crate::style::Pal, kind: &mut Kind, folder: &Option<PathBuf>, picking: &mut Option<Task<Option<PathBuf>>>, suffix: &mut String, named: bool) {
    if named {
        egui::ComboBox::from_label("Format").selected_text(kind.label()).show_ui(ui, |ui| {
            for k in Kind::ALL {
                ui.selectable_value(kind, k, k.label());
            }
        });
    }
    ui.horizontal(|ui| {
        if ui.button("Folder…").clicked() && picking.is_none() {
            *picking = Some(crate::jobs::ask(ui.ctx(), rfd::AsyncFileDialog::new().pick_folder()));
        }
        let shown = folder.as_ref().map_or("none".into(), |f| f.to_string_lossy().into_owned());
        ui.label(RichText::new(shown).size(11.0).color(p.text2));
    });
    if named {
        ui.horizontal(|ui| {
            ui.label("Name");
            ui.label(RichText::new("name").color(p.text3));
            ui.add(egui::TextEdit::singleline(suffix).desired_width(90.0));
            ui.label(RichText::new(format!(".{}", kind.ext())).color(p.text3));
        });
    }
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

    pub(crate) fn open_batch(&mut self) {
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
        let saving = self.shown.as_ref().map(|s| self.layers.save_choices((s.key, s.channel), &s.meta.channels, false));
        // What the picture shows, which is what is saved where no Save box says otherwise.
        let shows = saving.as_ref().and_then(|f| f.choices.get(f.shown).map(|c| c.1.clone()));
        let (on, savers) = match (&saving, &shows) {
            (Some(f), Some(out)) => (f.graph.behind(out).nodes().iter().filter(|n| n.on && matches!(n.what, What::Box(_))).count(), f.graph.savers().len()),
            _ => (0, 0),
        };
        let mut open = true;
        let mut start = false;
        egui::Window::new("Batch").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
            let b = &mut self.batch;
            ui.label(format!("{} ticked file{}", files.len(), if files.len() == 1 { "" } else { "s" }));
            if savers > 0 {
                ui.label(format!("{savers} Save box{}", if savers == 1 { "" } else { "es" }));
            } else {
                ui.horizontal(|ui| {
                    ui.radio_value(&mut b.filtered, true, format!("With filters ({on})"));
                    ui.radio_value(&mut b.filtered, false, "Original");
                });
            }
            save_options(ui, &p, &mut b.kind, &b.folder, &mut b.picking, &mut b.suffix, savers == 0);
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
            let ready = !files.is_empty() && b.folder.is_some() && b.run.is_none() && (!b.filtered || on > 0 || savers > 0);
            if ui.add_enabled(ready, egui::Button::new("Start")).clicked() {
                start = true;
            }
        });
        self.batch.show = open;
        if start {
            // With no image shown, a file's own channel alone.
            let (graph, out, keys) = match (saving, shows) {
                (Some(f), Some(out)) => (f.graph, out, f.keys),
                _ => {
                    let (g, out) = Graph::of_list(FileSpec::Follow, "", &[]);
                    (Arc::new(g), out, vec![String::new()])
                }
            };
            // The original: the channel the filters start from.
            let out = if self.batch.filtered { out } else { graph.route(&out).start.unwrap_or(out) };
            self.start_batch(files, graph, out, &keys);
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

    fn start_batch(&mut self, files: Vec<PathBuf>, graph: Arc<Graph>, out: OutRef, keys: &[String]) {
        let Some(folder) = self.batch.folder.clone() else { return };
        let from = self.shown.as_ref().map(|s| ImageInfo::of(s)).unwrap_or_default();
        let to = SaveTo { kind: self.batch.kind, folder, suffix: self.batch.suffix.clone(), look: self.batch_look(), threads: self.batch_threads() };
        let shown_file = self.shown.as_ref().map(|s| (s.key, s.path.clone()));
        // The file's own recipe, when it has one, so that the places and what is shown go with it.
        let mut plan = Plan::of(files, (*graph).clone(), out.clone(), shown_file.as_ref().map_or(Path::new(""), |s| &s.1), keys, from, self.shown_channel_name(), to, Some(self.layers.queue.clone()));
        if let Some(r) = shown_file.and_then(|s| self.layers.recipe(s.0)) {
            let mut r = r.clone();
            r.show(Some(out));
            plan.recipe = r;
        }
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
        let layers = vec![Layer::new(fsb_engine::filters::Registry::builtin().get("gaussian").unwrap(), &from)];
        let look = Look::at_percentiles(fsb_engine::Colormap::TORCH, 1.0, 0.5, 99.5, true);
        let (graph, out_ref) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &layers);
        let keys = keys_for(&from.channels, from.channel + 1);
        let first = files[0].clone();
        let plan = Plan::of(files, graph, out_ref, &first, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_g".into(), look, threads: 2 }, None);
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
        let model_path = dir.join("im0_n2v.safetensors");
        std::fs::write(&model_path, stand_in::model_file(&meta)).unwrap();
        let (bytes, meta) = crate::n2v::n2v_box::read_model_file(&model_path).unwrap();
        let model = Model::new("im0_n2v".into(), bytes, meta);
        let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
        let layers = vec![Layer::new(Arc::new(Noise2Void::with(model)), &from)];
        let look = Look::at_percentiles(fsb_engine::Colormap::TORCH, 1.0, 0.5, 99.5, true);
        let (graph, out_ref) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &layers);
        let keys = keys_for(&from.channels, from.channel + 1);
        let first = files[0].clone();
        let plan = Plan::of(files, graph, out_ref, &first, &keys, from, Some("HAADF".into()), SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_n2v".into(), look, threads: 2 }, None);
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

    /// Made-up TIFFs of one channel, "HAADF", 32 by 48 pixels, calibrated in nm.
    fn made_up_files(dir: &Path, n: usize) -> (Vec<PathBuf>, Vec<Vec<f32>>) {
        use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
        let (h, w) = (32, 48);
        let (mut files, mut images) = (Vec::new(), Vec::new());
        for k in 0..n {
            let img: Vec<f32> = (0..h * w).map(|i| ((i * (k + 3)) % 17) as f32).collect();
            let p = dir.join(format!("im{k}.tif"));
            let s = fsb_save::Signal::image("HAADF", h, w, &img).calibrated(0.1, "nm");
            export_tiff(&p, &s, &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &fsb_save::Job::new()).unwrap();
            files.push(p);
            images.push(img);
        }
        (files, images)
    }

    fn scratch(name: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("fsb_batch_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        (dir, out)
    }

    fn look() -> Look {
        Look::at_percentiles(fsb_engine::Colormap::TORCH, 1.0, 0.5, 99.5, true)
    }

    #[test]
    fn a_graph_with_a_save_box_on_a_branch_is_run_on_every_ticked_file_and_a_second_file_box_stays_on_its_file() {
        use fsb_engine::graph::{DataKind, InRef, Maths, Node, Save};
        use fsb_engine::filters::Value;
        let (dir, out) = scratch("graph");
        let (mut files, images) = made_up_files(&dir, 3);
        files.push(dir.join("missing.tif"));
        let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
        let keys = keys_for(&from.channels, 1);
        // Each file's image less the first file's, whatever file the browser is on.
        let (mut g, _) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &[]);
        let follow = g.nodes()[0].id;
        let other = Node::new(What::File(FileSpec::Fixed(FileId { key: 7, path: files[0].clone(), version: 0 })), Vec::new());
        let other_id = other.id;
        let maths = Node::new(What::Box(Arc::new(Maths)), vec![Value::Choice(1)]);
        let maths_id = maths.id;
        let mut save = Node::new(What::Box(Arc::new(Save)), vec![Value::Choice(1)]);
        save.label = "_diff".into();
        let save_id = save.id;
        for n in [other, maths, save] {
            g.add(n);
        }
        let image = DataKind::Image;
        g.connect(OutRef::new(follow, &keys[0]), image, InRef { node: maths_id, input: Maths::A }).unwrap();
        g.connect(OutRef::new(other_id, &keys[0]), image, InRef { node: maths_id, input: Maths::B }).unwrap();
        g.connect(OutRef::new(maths_id, Maths::RESULT), image, InRef { node: save_id, input: Save::IN }).unwrap();
        let first = files[0].clone();
        let plan = Plan::of(files, g, OutRef::new(maths_id, Maths::RESULT), &first, &keys, from, None, SaveTo { kind: Kind::Hspy, folder: out.clone(), suffix: "_unused".into(), look: look(), threads: 2 }, None);
        let p = run_to_end(plan);
        assert_eq!((p.done, p.total), (4, 4));
        assert_eq!(p.failed.len(), 1, "{:?}", p.failed);
        assert_eq!(p.failed[0].0, "missing.tif");
        // The Save box's file for each, by its ending and format, and nothing else.
        let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, ["im0_diff.tif", "im1_diff.tif", "im2_diff.tif"]);
        for (k, img) in images.iter().enumerate() {
            let saved = fsb_engine::reader::open(&out.join(format!("im{k}_diff.tif")), 0).unwrap();
            let got = saved.frames_up_to(1).unwrap();
            assert!(got.iter().zip(img.iter().zip(&images[0])).all(|(g, (a, b))| *g == a - b), "file {k}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Can run only on an image with a pixel size.
    struct NeedsPixelSize;

    impl fsb_engine::filters::Filter for NeedsPixelSize {
        fn id(&self) -> &'static str {
            "needs_pixel_size"
        }
        fn name(&self) -> &'static str {
            "Needs pixel size"
        }
        fn params(&self, _: &ImageInfo) -> Vec<fsb_engine::filters::ParamDef> {
            Vec::new()
        }
        fn summary(&self, _: &fsb_engine::filters::Params, _: &ImageInfo) -> String {
            String::new()
        }
        fn reach(&self, _: &fsb_engine::filters::Params, _: &ImageInfo) -> Option<usize> {
            Some(0)
        }
        fn available(&self, info: &ImageInfo) -> bool {
            info.nm_per_px().is_some()
        }
        fn apply(&self, p: &fsb_engine::filters::Plane, _: &fsb_engine::filters::Params, _: &fsb_engine::filters::Cx) -> Result<Vec<f32>, fsb_engine::filters::FilterError> {
            Ok(p.data.to_vec())
        }
    }

    #[test]
    fn a_file_a_box_in_the_graph_cannot_run_on_is_passed_over_and_listed() {
        use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
        let (dir, out) = scratch("cant");
        let (mut files, _) = made_up_files(&dir, 1);
        let bare = dir.join("bare.tif");
        let img: Vec<f32> = (0..32 * 48).map(|i| (i % 7) as f32).collect();
        export_tiff(&bare, &fsb_save::Signal::image("HAADF", 32, 48, &img), &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &fsb_save::Job::new()).unwrap();
        files.push(bare);
        let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
        let keys = keys_for(&from.channels, 1);
        let layers = vec![Layer::new(Arc::new(NeedsPixelSize), &from)];
        let (graph, out_ref) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &layers);
        let first = files[0].clone();
        let plan = Plan::of(files, graph, out_ref, &first, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_x".into(), look: look(), threads: 2 }, None);
        let p = run_to_end(plan);
        assert_eq!((p.done, p.failed.clone()), (2, vec![("bare.tif".to_string(), "Needs pixel size can't run on it".to_string())]));
        assert!(out.join("im0_x.tif").exists() && !out.join("bare_x.tif").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn with_no_save_box_what_the_picture_shows_is_saved_and_a_graph_is_no_reason_to_refuse() {
        use fsb_engine::graph::{DataKind, InRef, Mix, Node};
        use fsb_engine::filters::Value;
        let (dir, out) = scratch("shows");
        let (files, images) = made_up_files(&dir, 2);
        let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
        let keys = keys_for(&from.channels, 1);
        // A Mix of the channel with itself, twice over: the picture shows it.
        let (mut g, _) = Graph::of_list(FileSpec::Follow, &keys_for(&from.channels, 1)[0], &[]);
        let follow = g.nodes()[0].id;
        let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(0)]);
        let mix_id = mix.id;
        g.add(mix);
        for _ in 0..2 {
            g.connect(OutRef::new(follow, &keys[0]), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
        }
        let first = files[0].clone();
        let plan = Plan::of(files, g, OutRef::new(mix_id, Mix::RESULT), &first, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_mixed".into(), look: look(), threads: 2 }, None);
        let p = run_to_end(plan);
        assert_eq!((p.done, p.failed.len()), (2, 0), "{:?}", p.failed);
        for (k, img) in images.iter().enumerate() {
            let got = fsb_engine::reader::open(&out.join(format!("im{k}_mixed.tif")), 0).unwrap().frames_up_to(1).unwrap();
            // Two copies with weight 1, summed: twice the image.
            assert!(got.iter().zip(img).all(|(g, a)| *g == 2.0 * a), "file {k}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A Merlin file of an 8 x 8 scan of 16 x 16 patterns, each a bright disc at the middle.
    fn made_up_scan(path: &Path, k: u32) {
        let mut bytes = Vec::new();
        for f in 0..64u32 {
            let mut h = format!("MQ1,{:06},00064,01,0016,0016,U16,   1x1", f + 1).into_bytes();
            h.resize(64, b' ');
            bytes.extend(h);
            for p in 0..256u32 {
                let (x, y) = ((p % 16) as f64 + 0.5, (p / 16) as f64 + 0.5);
                let v: u16 = if (x - 8.0).hypot(y - 8.0) < 4.0 { 1000 + ((f + k) % 7) as u16 * 10 } else { 5 + ((p + f * k) % 3) as u16 };
                bytes.extend(v.to_be_bytes());
            }
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn two_scans_each_give_a_detector_image_through_a_save_box() {
        use fsb_engine::fourd::boxes::VirtualDetector;
        use fsb_engine::graph::{DataKind, InRef, Node, Save};
        use fsb_engine::filters::Value;
        let (dir, out) = scratch("scans");
        let files: Vec<PathBuf> = (0..2).map(|k| dir.join(format!("scan{k}.mib"))).collect();
        for (k, f) in files.iter().enumerate() {
            made_up_scan(f, k as u32 + 1);
        }
        let from = ImageInfo::of(&fsb_engine::loader::read_file(&files[0], 0).unwrap());
        let keys = keys_for(&from.channels, 1);
        let (mut g, _) = Graph::of_list(FileSpec::Follow, &keys[0], &[]);
        let follow = g.nodes()[0].id;
        let detector = Node::new(What::Box(Arc::new(VirtualDetector)), vec![Value::Choice(0), Value::Weights(Vec::new())]);
        let det_id = detector.id;
        let save = Node::new(What::Box(Arc::new(Save)), vec![Value::Choice(1)]);
        let save_id = save.id;
        g.add(detector);
        g.add(save);
        g.connect(OutRef::new(follow, "4D scan"), DataKind::FourD, InRef { node: det_id, input: VirtualDetector::SCAN.into() }).unwrap();
        g.connect(OutRef::new(det_id, VirtualDetector::IMAGE), DataKind::Image, InRef { node: save_id, input: Save::IN }).unwrap();
        let first = files[0].clone();
        let plan = Plan::of(files, g, OutRef::new(det_id, VirtualDetector::IMAGE), &first, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_unused".into(), look: look(), threads: 2 }, None);
        let p = run_to_end(plan);
        assert_eq!((p.done, p.total), (2, 2));
        assert!(p.failed.is_empty(), "{:?}", p.failed);
        let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names.len(), 2, "{names:?}");
        for n in &names {
            let saved = fsb_engine::reader::open(&out.join(n), 0).unwrap();
            assert_eq!((saved.w, saved.h), (8, 8));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_scan_or_a_spectrum_image_cannot_be_wired_into_a_save_box() {
        use fsb_engine::graph::{DataKind, InRef, Node, Save};
        use fsb_engine::filters::Value;
        let mut g = Graph::default();
        let file = Node::new(What::File(FileSpec::Follow), Vec::new());
        let file_id = file.id;
        let save = Node::new(What::Box(Arc::new(Save)), vec![Value::Choice(1)]);
        let save_id = save.id;
        g.add(file);
        g.add(save);
        for kind in [DataKind::FourD, DataKind::SpectrumImage] {
            assert!(g.connect(OutRef::new(file_id, "scan"), kind, InRef { node: save_id, input: Save::IN }).is_err());
        }
    }

    #[test]
    fn a_scan_that_is_what_the_picture_shows_is_passed_over_as_a_4d_file() {
        let (dir, out) = scratch("scanshown");
        let file = dir.join("scan.mib");
        made_up_scan(&file, 1);
        let from = ImageInfo::of(&fsb_engine::loader::read_file(&file, 0).unwrap());
        let keys = keys_for(&from.channels, 1);
        let (g, _) = Graph::of_list(FileSpec::Follow, &keys[0], &[]);
        let scan = OutRef::new(g.nodes()[0].id, "4D scan");
        let plan = Plan::of(vec![file.clone()], g, scan, &file, &keys, from, None, SaveTo { kind: Kind::Tiff, folder: out.clone(), suffix: "_x".into(), look: look(), threads: 2 }, None);
        let p = run_to_end(plan);
        assert_eq!(p.failed, vec![("scan.mib".to_string(), "4D file".to_string())]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
