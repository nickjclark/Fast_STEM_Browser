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

use crate::out::glue::ExportSource;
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

impl Batch {
    pub(crate) fn open(&mut self, src: &ExportSource) {
        self.show = true;
        if self.folder.is_none() {
            self.folder = src.browser.folder.clone();
        }
    }

    pub(crate) fn window(&mut self, src: &ExportSource) {
        let ctx = src.ctx;
        take_picked(&mut self.picking, &mut self.folder);
        if let Some(t) = &mut self.run {
            let ended = match t.poll() {
                Poll::Running => None,
                Poll::Done(r) => Some(Ok(r)),
                Poll::Lost => Some(Err("It stopped unexpectedly".to_string())),
            };
            if ended.is_some() {
                self.run = None;
                self.ran = ended;
            }
        }
        if !self.show {
            return;
        }
        let p = src.pal;
        let files = src.ticked_files();
        let saving = src.shown.map(|s| src.layers.save_choices((s.key, s.channel), &s.meta.channels, false));
        // What the picture shows, which is what is saved where no Save box says otherwise.
        let shows = saving.as_ref().and_then(|f| f.choices.get(f.shown).map(|c| c.1.clone()));
        let (on, savers) = match (&saving, &shows) {
            (Some(f), Some(out)) => (f.graph.behind(out).nodes().iter().filter(|n| n.on && matches!(n.what, What::Box(_))).count(), f.graph.savers().len()),
            _ => (0, 0),
        };
        let mut open = true;
        let mut start = false;
        egui::Window::new("Batch").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
            let b = &mut *self;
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
        self.show = open;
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
            let out = if self.filtered { out } else { graph.route(&out).start.unwrap_or(out) };
            self.start_batch(src, files, graph, out, &keys);
        }
    }

    fn start_batch(&mut self, src: &ExportSource, files: Vec<PathBuf>, graph: Arc<Graph>, out: OutRef, keys: &[String]) {
        let Some(folder) = self.folder.clone() else { return };
        let from = src.shown.map(|s| ImageInfo::of(s)).unwrap_or_default();
        let to = SaveTo { kind: self.kind, folder, suffix: self.suffix.clone(), look: src.batch_look(), threads: src.batch_threads() };
        let shown_file = src.shown.map(|s| (s.key, s.path.clone()));
        // The file's own recipe, when it has one, so that the places and what is shown go with it.
        let mut plan = Plan::of(files, (*graph).clone(), out.clone(), shown_file.as_ref().map_or(Path::new(""), |s| &s.1), keys, from, src.shown_channel_name(), to, Some(src.layers.queue.clone()));
        if let Some(r) = shown_file.and_then(|s| src.layers.recipe(s.0)) {
            let mut r = r.clone();
            r.show(Some(out));
            plan.recipe = r;
        }
        match Task::spawn_named("batch", crate::repaint(src.ctx), move |cx| run(plan, cx)) {
            Ok(t) => {
                self.run = Some(t);
                self.ran = None;
            }
            Err(e) => self.ran = Some(Err(format!("Could not start: {e}"))),
        }
    }
}

#[cfg(test)]
#[path = "batch_tests.rs"]
mod tests;
