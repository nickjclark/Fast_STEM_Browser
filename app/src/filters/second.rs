//! A second file in the graph: a file box that stays on its file whatever the browser does. A
//! file is added from a tile's menu, a tile dragged onto the canvas, or the canvas's menu; what it
//! holds is read on a thread of its own, before its box is added, and told to the engine's
//! requests, so that no file is opened on the window's thread.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use eframe::egui;
use fsb_engine::graph::{BoxId, DataKind, FileId, FileSpec, Files, Graph, Node, OnDisk, OutputDef, Shape, What};
use fsb_engine::task::{Poll, Task};

use super::LayerPanel;

/// What a file gives: its outputs, empty if it can't be read.
pub(super) type Outs = Vec<(OutputDef, Shape)>;

/// A file read: where it is and what it gives, or nothing if the dialog was cancelled.
type Read = Option<(PathBuf, Outs)>;

/// Message when a file asked for is not there.
const NOT_FOUND: &str = "File not found";
/// Message when a file asked for holds nothing the program shows.
const NOT_AN_IMAGE: &str = "Not an image file";

/// A file being added, and where its box goes on the canvas (None: a place of the window's choosing).
struct Adding {
    at: Option<[f32; 2]>,
    /// A second file's box that is to be given this file in place of the one it has.
    replacing: Option<BoxId>,
    task: Task<Read>,
}

/// The files of the graph's second file boxes.
#[derive(Default)]
pub(super) struct Seconds {
    /// What each file gave when it was read.
    known: HashMap<PathBuf, Outs>,
    /// Files being read for a box that was already there (a graph put back).
    reading: Vec<(PathBuf, Task<Read>)>,
    adding: Vec<Adding>,
    /// What each file the browser has been on gives besides its images: its 4D scan, its spectrum
    /// images. By the file's key. A file that gives none has an empty list at once.
    own: HashMap<u64, Outs>,
    /// The files being read for that, by key.
    own_reading: Vec<(u64, Task<Option<(u64, Outs)>>)>,
    /// Changes whenever `known` does: what was asked of the engine is asked again.
    pub(super) version: u64,
}

/// What a file gives, read from disk. Takes as long as opening the file does.
fn read_outputs(path: &Path) -> Outs {
    OnDisk::new().outputs(&FileId { key: 0, path: path.to_path_buf(), version: 0 })
}

/// A file that can hold a 4D scan or spectrum images, which the window's channels do not list.
fn may_have_extras(path: &Path) -> bool {
    fsb_engine::formats::of(path).is_some_and(|f| f.fourd() != fsb_engine::formats::FourD::No || f.spectra())
}

/// What a file gives besides its images, read from disk.
fn read_extras(path: &Path) -> Outs {
    read_outputs(path).into_iter().filter(|o| o.0.kind != DataKind::Image).collect()
}

impl Seconds {
    /// Each second file box's file with what it gives, for telling the engine's files. A file not
    /// read yet, or that can't be, gives nothing.
    pub(super) fn told(&self, graph: &Graph) -> Vec<(FileId, Outs)> {
        graph
            .nodes()
            .iter()
            .filter_map(|n| match &n.what {
                What::File(FileSpec::Fixed(f)) => Some((f.clone(), self.known.get(&f.path).cloned().unwrap_or_default())),
                _ => None,
            })
            .collect()
    }

    /// What the file with this key gives besides its images, once that is known.
    pub(super) fn extras(&self, file: u64) -> &[(OutputDef, Shape)] {
        self.own.get(&file).map_or(&[], |o| o.as_slice())
    }

    /// Whether what the file with this key gives besides its images is known.
    pub(super) fn knows_extras(&self, file: u64) -> bool {
        self.own.contains_key(&file)
    }

    /// Takes what the file with this key gives besides its images, as read.
    pub(super) fn know_extras(&mut self, file: u64, outs: Outs) {
        self.own.insert(file, outs);
        self.version += 1;
    }

    /// Whether the file's outputs are known (the file was read).
    #[cfg(test)]
    pub(super) fn knows(&self, path: &Path) -> bool {
        self.known.contains_key(path)
    }

    /// Takes what is known of a file as read.
    #[cfg(test)]
    pub(super) fn know(&mut self, path: &Path, outs: Outs) {
        self.known.insert(path.to_path_buf(), outs);
        self.version += 1;
    }
}

impl LayerPanel {
    /// Reads the file at `path` and, if it holds an image, adds a box for it to the graph of the
    /// file on screen, with its top left at `at` on the canvas.
    pub(crate) fn add_file(&mut self, ctx: &egui::Context, path: PathBuf, at: Option<[f32; 2]>) {
        let task = Task::spawn(crate::repaint(ctx), move |_| {
            let outs = read_outputs(&path);
            Some((path, outs))
        });
        self.seconds.adding.push(Adding { at, replacing: None, task });
    }

    /// Asks for a file in a dialog, then as [`LayerPanel::add_file`].
    pub(crate) fn add_file_from_dialog(&mut self, ctx: &egui::Context, at: Option<[f32; 2]>) {
        let dialog = rfd::AsyncFileDialog::new().add_filter("Microscope images", &fsb_engine::formats::extensions()).add_filter("All files", &["*"]).pick_file();
        let task = crate::jobs::ask_then(ctx, dialog, |path, _| path.map(|p| {
            let outs = read_outputs(&p);
            (p, outs)
        }));
        self.seconds.adding.push(Adding { at, replacing: None, task });
    }

    /// Find file…: asks for a file, which then takes the place of the one a second file's box has.
    pub(crate) fn find_file_from_dialog(&mut self, ctx: &egui::Context, file: u64, id: BoxId) {
        let old = self.recipes.get(&file).and_then(|r| r.graph().node(id)).and_then(|n| if let What::File(FileSpec::Fixed(f)) = &n.what { Some(f.path.clone()) } else { None });
        let mut dialog = rfd::AsyncFileDialog::new().add_filter("Microscope images", &fsb_engine::formats::extensions()).add_filter("All files", &["*"]);
        if let Some(dir) = old.as_deref().and_then(Path::parent).filter(|d| d.is_dir()).or_else(|| self.source.as_ref().and_then(|s| s.path.parent())) {
            dialog = dialog.set_directory(dir);
        }
        let task = crate::jobs::ask_then(ctx, dialog.pick_file(), |path, _| path.map(|p| {
            let outs = read_outputs(&p);
            (p, outs)
        }));
        self.seconds.adding.push(Adding { at: None, replacing: Some(id), task });
    }

    /// A tile from the browser is being dragged with the pointer here: if that is over the canvas,
    /// a mark shows where its box would go.
    pub(crate) fn tile_over(&mut self, ctx: &egui::Context, at: egui::Pos2) {
        if self.source.is_some() && self.canvas.is_over(ctx, at) {
            self.canvas.drop_over(ctx, at);
        }
    }

    /// A tile from the browser was let go here: over the canvas, its file is added as a box at that
    /// place; anywhere else, nothing happens.
    pub(crate) fn tile_dropped(&mut self, ctx: &egui::Context, path: PathBuf, at: egui::Pos2) {
        let Some(file) = self.source.as_ref().map(|s| s.id.0) else { return };
        if self.canvas.is_over(ctx, at) {
            let place = self.canvas.place_of(file, at);
            self.add_file(ctx, path, place);
        }
    }

    /// Once a frame: files that have been read are added, and the files of boxes that are there
    /// without having been read are read.
    pub(super) fn second_step(&mut self, ctx: &egui::Context) {
        let mut done = Vec::new();
        self.seconds.adding.retain_mut(|a| match a.task.poll() {
            Poll::Running => true,
            Poll::Done(read) => {
                done.push((read, a.at, a.replacing));
                false
            }
            Poll::Lost => false,
        });
        for (read, at, replacing) in done {
            if let Some((path, outs)) = read {
                self.finish_adding(ctx, path, outs, at, replacing);
            }
        }
        // The file on screen: what it gives besides its images, read on a thread of its own.
        if let Some((file, path)) = self.source.as_ref().map(|s| (s.id.0, s.path.clone())) {
            if !self.seconds.knows_extras(file) && !self.seconds.own_reading.iter().any(|r| r.0 == file) {
                if may_have_extras(&path) {
                    self.seconds.own_reading.push((file, Task::spawn(crate::repaint(ctx), move |_| Some((file, read_extras(&path))))));
                } else {
                    self.seconds.own.insert(file, Vec::new());
                }
            }
        }
        let mut read = Vec::new();
        self.seconds.own_reading.retain_mut(|(file, t)| match t.poll() {
            Poll::Running => true,
            Poll::Done(r) => {
                read.push((*file, r.map(|r| r.1).unwrap_or_default()));
                false
            }
            Poll::Lost => {
                read.push((*file, Vec::new()));
                false
            }
        });
        for (file, outs) in read {
            self.seconds.know_extras(file, outs);
            self.fit(file);
            self.dirty = true;
        }
        // The boxes of the graph on screen whose files nobody has read.
        let wanted: Vec<PathBuf> = self
            .source
            .as_ref()
            .and_then(|s| self.recipes.get(&s.id.0))
            .map(|r| r.graph().nodes().iter().filter_map(|n| if let What::File(FileSpec::Fixed(f)) = &n.what { Some(f.path.clone()) } else { None }).collect())
            .unwrap_or_default();
        for path in wanted {
            if !self.seconds.known.contains_key(&path) && !self.seconds.reading.iter().any(|r| r.0 == path) {
                let p = path.clone();
                self.seconds.reading.push((path, Task::spawn(crate::repaint(ctx), move |_| Some((p.clone(), read_outputs(&p))))));
            }
        }
        let mut arrived = Vec::new();
        self.seconds.reading.retain_mut(|(path, t)| match t.poll() {
            Poll::Running => true,
            Poll::Done(read) => {
                arrived.push((path.clone(), read.map(|r| r.1).unwrap_or_default()));
                false
            }
            Poll::Lost => {
                arrived.push((path.clone(), Vec::new()));
                false
            }
        });
        for (path, outs) in arrived {
            self.seconds.known.insert(path, outs);
            self.seconds.version += 1;
            self.dirty = true;
        }
    }

    /// A file that was asked for has been read: its box goes into the graph of the file on screen,
    /// unless it can't be read or holds no image, which the canvas says.
    fn finish_adding(&mut self, ctx: &egui::Context, path: PathBuf, outs: Outs, at: Option<[f32; 2]>, replacing: Option<BoxId>) {
        let Some(k) = self.source.as_ref().map(|s| (s.id.0, s.id.1)) else { return };
        if !path.exists() {
            return self.canvas.say(ctx, NOT_FOUND);
        }
        if outs.is_empty() {
            return self.canvas.say(ctx, NOT_AN_IMAGE);
        }
        self.seconds.known.insert(path.clone(), outs);
        self.seconds.version += 1;
        let key = fsb_engine::listing::key_of(&path).unwrap_or(0);
        if let Some(id) = replacing {
            // The box keeps its place and wires: one step of Undo puts the old file back.
            let Some(r) = self.recipes.get_mut(&k.0) else { return };
            r.edit(|g| g.set_file(id, FileId { key, path, version: 0 }));
            self.dirty = true;
            return;
        }
        let mut node = Node::new(What::File(FileSpec::Fixed(FileId { key, path, version: 0 })), Vec::new());
        if self.open_list(k).is_none() {
            return;
        }
        let Some(r) = self.recipes.get_mut(&k.0) else { return };
        node.pos = at.unwrap_or_else(|| {
            let g = r.graph();
            let x = g.nodes().iter().find(|n| matches!(n.what, What::File(FileSpec::Follow))).map_or(0.0, |n| n.pos[0]);
            [x, g.nodes().iter().map(|n| n.pos[1]).fold(0.0, f32::max) + 260.0]
        });
        r.edit(|g| g.add(node));
        if at.is_some() {
            r.keep_arranged();
        }
        self.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filters::asking::Source;
    use fsb_engine::filters::{ImageInfo, Layer, Plane};
    use std::sync::Arc;

    /// An uncompressed 8-bit TIFF of one page, `side` x `side` px.
    fn tiff(path: &Path, side: u32) {
        let entry = |tag: u16, kind: u16, value: u32| -> Vec<u8> { [tag.to_le_bytes().to_vec(), kind.to_le_bytes().to_vec(), 1u32.to_le_bytes().to_vec(), value.to_le_bytes().to_vec()].concat() };
        let (n, short, long) = (8u16, 3u16, 4u16);
        let ifd_len = 2 + 12 * n as u32 + 4;
        let mut b: Vec<u8> = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        b.extend(n.to_le_bytes());
        for e in [entry(256, long, side), entry(257, long, side), entry(258, short, 8), entry(259, short, 1), entry(262, short, 1), entry(273, long, 8 + ifd_len), entry(278, long, side), entry(279, long, side * side)] {
            b.extend(e);
        }
        b.extend(0u32.to_le_bytes());
        b.extend((0..side * side).map(|i| (i % 251) as u8));
        std::fs::write(path, b).unwrap();
    }

    fn panel() -> LayerPanel {
        let mut p = LayerPanel::new(&egui::Context::default(), &crate::Args::default());
        let info = ImageInfo { w: 8, h: 8, channels: vec!["HAADF".into()], ..Default::default() };
        p.source = Some(Arc::new(Source { id: (1, 0, 0), version: 0, info: info.clone(), plane: Plane::new(8, 8, vec![0.0; 64]), path: PathBuf::new(), frames: 1 }));
        p.know_channels(1, &["HAADF".to_string()]);
        p.add_row((1, 0), Layer::new(p.reg.get("gaussian").unwrap(), &info));
        p
    }

    fn seconds(p: &LayerPanel) -> Vec<(PathBuf, [f32; 2])> {
        p.recipes[&1].graph().nodes().iter().filter_map(|n| if let What::File(FileSpec::Fixed(f)) = &n.what { Some((f.path.clone(), n.pos)) } else { None }).collect()
    }

    #[test]
    fn a_file_that_was_read_is_a_second_file_box_at_the_place_asked_and_one_that_is_not_an_image_is_refused_with_its_message() {
        let ctx = egui::Context::default();
        let dir = std::env::temp_dir().join(format!("stem_second_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (image, text, gone) = (dir.join("b.tif"), dir.join("notes.txt"), dir.join("gone.tif"));
        tiff(&image, 16);
        std::fs::write(&text, "words").unwrap();
        let mut p = panel();
        // A file that isn't an image, and one that isn't there: said in the strip, nothing added.
        p.finish_adding(&ctx, text.clone(), read_outputs(&text), None, None);
        assert_eq!((p.canvas.said(), seconds(&p).len()), (Some("Not an image file"), 0));
        p.finish_adding(&ctx, gone.clone(), Vec::new(), None, None);
        assert_eq!((p.canvas.said(), seconds(&p).len()), (Some("File not found"), 0));
        // An image: its box, on its file, where it was dropped, and what it gives is known.
        p.finish_adding(&ctx, image.clone(), read_outputs(&image), Some([30.0, 40.0]), None);
        assert_eq!(seconds(&p), vec![(image.clone(), [30.0, 40.0])]);
        assert!(p.seconds.knows(&image));
        assert!(p.is_graph(1));
        // The followed file box stays the first box.
        assert!(matches!(p.recipes[&1].graph().nodes()[0].what, What::File(FileSpec::Follow)));
        // Taken out with its ×, the box goes and the file's own box stays.
        let id = p.recipes[&1].graph().nodes().iter().find(|n| matches!(n.what, What::File(FileSpec::Fixed(_)))).unwrap().id;
        p.remove_box(1, id.0);
        assert!(seconds(&p).is_empty());
        assert!(p.recipes[&1].graph().nodes().iter().any(|n| matches!(n.what, What::File(FileSpec::Follow))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_file_puts_another_file_in_a_second_file_box_keeping_its_place() {
        let ctx = egui::Context::default();
        let dir = std::env::temp_dir().join(format!("stem_second_find_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let image = dir.join("b.tif");
        tiff(&image, 16);
        let mut p = panel();
        let mut node = Node::new(What::File(FileSpec::Fixed(FileId { key: 5, path: dir.join("gone.tif"), version: 0 })), Vec::new());
        node.pos = [30.0, 40.0];
        let id = node.id;
        p.recipes.get_mut(&1).unwrap().edit(|g| g.add(node));
        let stamp = p.recipes[&1].stamp();
        p.finish_adding(&ctx, image.clone(), read_outputs(&image), None, Some(id));
        assert_eq!(seconds(&p), vec![(image.clone(), [30.0, 40.0])]);
        assert_ne!(p.recipes[&1].stamp(), stamp);
        assert!(p.seconds.knows(&image));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_with_a_4d_scan_and_no_image_is_a_second_file_box() {
        let ctx = egui::Context::default();
        let dir = std::env::temp_dir().join(format!("stem_second_4d_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scan.mib");
        let mut bytes = Vec::new();
        for f in 0..4u32 {
            let mut h = format!("MQ1,{:06},00064,01,0016,0016,U16,   1x1", f + 1).into_bytes();
            h.resize(64, b' ');
            bytes.extend(h);
            bytes.extend((0..256u32).flat_map(|p| ((5 + (p + f) % 3 + 900 * u32::from((p % 16).abs_diff(8) < 4 && (p / 16).abs_diff(8) < 4)) as u16).to_be_bytes()));
        }
        std::fs::write(&path, bytes).unwrap();
        let outs = read_outputs(&path);
        assert!(!outs.is_empty() && outs.iter().all(|o| o.0.kind == DataKind::FourD));
        let mut p = panel();
        p.finish_adding(&ctx, path.clone(), outs, Some([10.0, 20.0]), None);
        assert_eq!((p.canvas.said(), seconds(&p)), (None, vec![(path.clone(), [10.0, 20.0])]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_second_file_box_is_told_what_its_file_gives_and_a_file_not_read_yet_gives_nothing() {
        let mut p = panel();
        let src = p.source.clone().unwrap();
        let path = PathBuf::from("no_such_second_file.dm4");
        let f = FileId { key: 5, path: path.clone(), version: 0 };
        let node = Node::new(What::File(FileSpec::Fixed(f.clone())), Vec::new());
        let id = node.id;
        p.recipes.get_mut(&1).unwrap().edit(|g| g.add(node));
        let before = p.asking(&src).unwrap();
        assert!(before.files.outputs(&f).is_empty(), "not read, and not opened on the window's thread");
        assert!(!before.shapes().iter().any(|s| s.0.node == id));
        let info = ImageInfo { w: 4, h: 4, ..Default::default() };
        let out = fsb_engine::graph::OutputDef { key: "BF".into(), name: "BF".into(), kind: DataKind::Image };
        p.seconds.know(&path, vec![(out, Shape::Image { info, frames: 1, values: fsb_engine::graph::Values::counts() })]);
        let after = p.asking(&src).unwrap();
        assert!(!Arc::ptr_eq(&before, &after));
        assert_eq!(after.files.outputs(&f).len(), 1);
        assert!(after.shapes().iter().any(|s| s.0.node == id && s.1.key == "BF"));
    }
}
