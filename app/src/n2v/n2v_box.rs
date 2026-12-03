//! The buttons on a Noise2Void filter's row and opened box: Load model…, Save model… and Train….
//! Drawing only notes what was pressed; the window's step (`n2v_box_step`) acts on it, reading and
//! writing the model files off the window's thread.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, RichText};
use fsb_engine::graph::{BoxId, FilterBox};
use fsb_engine::n2v::filter::{Model, Noise2Void, file_of, set_file};
use fsb_engine::n2v;
use fsb_engine::task::{Poll, Task};
use serde_json::Value as Json;

use crate::App;
use crate::filters::rows::OpenLayer;

/// What was pressed, on the box of a file.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Ask {
    Load,
    Save,
    Train,
}

/// What a finished read or write brings back.
enum Out {
    Loaded(Result<(PathBuf, Vec<u8>, Json), String>),
    Saved(Result<(PathBuf, u64), String>),
}

struct Job {
    file: u64,
    id: u64,
    task: Task<Option<Out>>,
}

/// The buttons' state: what was pressed, the reads and writes under way, and what each box says.
#[derive(Default)]
pub(crate) struct Boxes {
    ask: Option<(Ask, u64, u64)>,
    jobs: Vec<Job>,
    says: HashMap<u64, String>,
}

impl Boxes {
    fn busy(&self, id: u64) -> bool {
        self.jobs.iter().any(|j| j.id == id)
    }
    /// Asks for a model file for the box `id` of `file`, as Load model… does (the canvas's Find file…).
    pub(crate) fn ask_for_file(&mut self, file: u64, id: u64) {
        self.ask = Some((Ask::Load, file, id));
    }
}

/// The model in a model file: its bytes and its header. `Not a Noise2Void model` for a file with no header.
pub(crate) fn read_model_file(path: &Path) -> Result<(Vec<u8>, Json), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let meta = n2v::model_meta(&bytes).ok_or("Not a Noise2Void model")?;
    Ok((bytes, meta))
}

/// Writes a model's own bytes to `path`, beside it first and then moved into place, so that a full
/// disk or a lost connection never leaves part of a model where a good one was.
pub(crate) fn write_model_file(path: &Path, model: &Model) -> Result<(), String> {
    fsb_save::safe::write_atomic(path, fsb_save::IfExists::Replace, |w| {
        w.write_all(&model.bytes)?;
        Ok(())
    })
    .map(|_| ())
    .map_err(|e| e.to_string())
}

/// What a model's file is called when the dialog asks: the file it has, else the image it was
/// trained on with `_n2v`.
pub(crate) fn file_name_for(model: &Model) -> String {
    let stem = match (file_of(model.uid), model.meta["source"].as_str()) {
        (Some(p), _) => p.file_stem().map(|s| s.to_string_lossy().into_owned()),
        (None, Some(source)) => Path::new(source).file_stem().map(|s| format!("{}_n2v", s.to_string_lossy())),
        (None, None) => None,
    };
    format!("{}.safetensors", stem.unwrap_or_else(|| model.shown_name()))
}

impl App {
    /// Under the settings of a Noise2Void row or box.
    pub(crate) fn n2v_rows(&mut self, ui: &mut egui::Ui, o: &OpenLayer) {
        let p = self.pal;
        let (has, busy) = (o.filter.model().is_some(), self.n2v.boxes.busy(o.id));
        let small = |t: &str| egui::Button::new(RichText::new(t).size(12.0));
        let mut ask = None;
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui.add_enabled(!busy, small("Load model…")).clicked() {
                ask = Some(Ask::Load);
            }
            if ui.add_enabled(has && !busy, small("Save model…")).clicked() {
                ask = Some(Ask::Save);
            }
            if ui.add(small("Train…")).clicked() {
                ask = Some(Ask::Train);
            }
        });
        if let Some(s) = self.n2v.boxes.says.get(&o.id) {
            ui.label(RichText::new(s.as_str()).size(11.5).color(p.warn));
        }
        if let Some(a) = ask {
            self.n2v.boxes.ask = Some((a, o.k.0, o.id));
        }
    }

    /// Once a frame: acts on a button pressed, and takes in the reads and writes that have ended.
    pub(crate) fn n2v_box_step(&mut self) {
        if let Some((ask, file, id)) = self.n2v.boxes.ask.take() {
            self.n2v_box_ask(ask, file, id);
        }
        let mut ended = Vec::new();
        self.n2v.boxes.jobs.retain_mut(|j| match j.task.poll() {
            Poll::Running => true,
            Poll::Done(out) => {
                ended.push((j.file, j.id, out));
                false
            }
            Poll::Lost => {
                ended.push((j.file, j.id, None));
                false
            }
        });
        for (file, id, out) in ended {
            self.n2v.boxes.says.remove(&id);
            match out {
                Some(Out::Loaded(Ok((path, bytes, meta)))) => {
                    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                    let model = Model::new(stem, bytes, meta);
                    set_file(model.uid, path);
                    if self.layers.box_row(file, id).is_some() {
                        self.layers.set_box_def(file, id, Arc::new(FilterBox(Arc::new(Noise2Void::with(model)))), &[]);
                    }
                }
                Some(Out::Loaded(Err(e))) => {
                    self.n2v.boxes.says.insert(id, e);
                }
                Some(Out::Saved(Ok((path, uid)))) => {
                    set_file(uid, path.clone());
                    self.undone = Some((format!("Saved {}", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()), Instant::now()));
                }
                Some(Out::Saved(Err(e))) => {
                    self.n2v.boxes.says.insert(id, e);
                }
                None => {}
            }
        }
    }

    fn n2v_box_ask(&mut self, ask: Ask, file: u64, id: u64) {
        let dir = self.shown.as_ref().and_then(|s| s.path.parent().map(Path::to_path_buf));
        let dialog = rfd::AsyncFileDialog::new().add_filter("Noise2Void model", &["safetensors"]);
        match ask {
            Ask::Load => {
                let dialog = match dir {
                    Some(d) => dialog.set_directory(d),
                    None => dialog,
                };
                let task = crate::jobs::ask_then(&self.ctx, dialog.pick_file(), |path, _| {
                    let path = path?;
                    Some(Out::Loaded(read_model_file(&path).map(|(bytes, meta)| (path, bytes, meta))))
                });
                self.n2v.boxes.says.insert(id, "Loading the model".into());
                self.n2v.boxes.jobs.push(Job { file, id, task });
            }
            Ask::Save => {
                let Some(model) = self.layers.box_row(file, id).and_then(|l| l.filter.model()) else { return };
                let mut dialog = dialog.set_file_name(file_name_for(&model));
                if let Some(d) = dir {
                    dialog = dialog.set_directory(d);
                }
                let task = crate::jobs::ask_then(&self.ctx, dialog.save_file(), move |path, _| {
                    let path = path?;
                    Some(Out::Saved(write_model_file(&path, &model).map(|()| (path, model.uid))))
                });
                self.n2v.boxes.jobs.push(Job { file, id, task });
            }
            Ask::Train => self.open_n2v_for(file, BoxId(id)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("stem_n2v_box_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_model_file_is_read_with_its_header_and_a_file_without_one_is_not_a_model() {
        let d = folder("read");
        let meta = json!({"steps_done": 7});
        std::fs::write(d.join("m.safetensors"), n2v::stand_in::model_file(&meta)).unwrap();
        std::fs::write(d.join("other.safetensors"), [0u8; 40]).unwrap();
        let (bytes, got) = read_model_file(&d.join("m.safetensors")).unwrap();
        assert_eq!((got["steps_done"].as_u64(), bytes.len() > 8), (Some(7), true));
        assert_eq!(read_model_file(&d.join("other.safetensors")).unwrap_err(), "Not a Noise2Void model");
        assert!(read_model_file(&d.join("none.safetensors")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn saving_writes_the_filter_s_own_model_and_names_the_file_after_it() {
        let d = folder("write");
        let meta = json!({"steps_done": 7, "source": "HAADF_0306.dm4"});
        let model = Model::new("trained on HAADF_0306.dm4".into(), n2v::stand_in::model_file(&meta), meta);
        assert_eq!(file_name_for(&model), "HAADF_0306_n2v.safetensors");
        let path = d.join(file_name_for(&model));
        write_model_file(&path, &model).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), *model.bytes);
        // Read back, it is the same model, and once the file is noted the filter names it.
        let (bytes, meta) = read_model_file(&path).unwrap();
        let back = Model::new("HAADF_0306_n2v".into(), bytes, meta);
        assert_eq!(back.uid, model.uid);
        set_file(model.uid, path.clone());
        assert_eq!(model.shown_name(), "HAADF_0306_n2v");
        assert_eq!(file_name_for(&model), "HAADF_0306_n2v.safetensors");
        let _ = std::fs::remove_dir_all(&d);
    }
}
