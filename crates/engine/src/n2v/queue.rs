//! Noise2Void over many images, in one trainer kept running from the first to the last (it is
//! never restarted between files):
//!
//! - **Each on its own** ([`run_each`]): every ticked file, or every frame of a series, is trained
//!   on and denoised by itself, one after another, and each result saved.
//! - **A set** ([`set_frames`]): frames from several files, for one run that learns from them all
//!   (the trainer's `train` takes several frames). The model is then applied through Batch.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use super::Settings;
use super::client::{Frame, From, Session};
use super::filter::{Model, Noise2Void};
use crate::task::Cx;

/// The most frames of one series a file's own run trains on, spread through it: all of a long
/// series would take a great deal of memory and add little.
pub const TRAIN_FRAMES: usize = 16;
/// The most frames of each series a set trains on.
pub const SET_FRAMES: usize = 4;
/// The most a set's frames may take in memory, as float32.
pub const SET_BYTES: usize = crate::loader::MAX_SERIES_BYTES;

/// Frames read for training: of one file, all the same size.
pub struct Frames {
    pub file: PathBuf,
    pub w: usize,
    pub h: usize,
    pub nm: Option<f64>,
    /// `n` frames, one after another.
    pub data: Vec<f32>,
    pub n: usize,
    /// Frames in the file.
    pub total: usize,
}

impl Frames {
    pub fn frames(&self) -> Vec<Frame<'_>> {
        let px = self.w * self.h;
        (0..self.n).map(|i| Frame { w: self.w, h: self.h, nm: self.nm, data: &self.data[i * px..(i + 1) * px] }).collect()
    }
}

/// Up to `most` frames of one channel of a file, spread evenly through a series.
pub fn read_frames(path: &Path, channel: usize, most: usize) -> Result<Frames, String> {
    let im = crate::reader::open(path, channel)?;
    let total = im.frames.max(1);
    let n = total.min(most.max(1));
    let px = im.w * im.h;
    let mut data = vec![0f32; n * px];
    for k in 0..n {
        let f = k * total / n;
        im.frames_into(f, 1, &mut data[k * px..(k + 1) * px])?;
    }
    let nm = crate::nm_per_unit(&im.unit).and_then(|u| im.scale.filter(|s| *s > 0.0 && s.is_finite()).map(|s| s * u));
    Ok(Frames { file: path.to_path_buf(), w: im.w, h: im.h, nm, data, n, total })
}

/// The file's name, for lists and messages.
pub fn name_of(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Frames from each of `files` for one run: a few of each series ([`SET_FRAMES`]). Files that
/// can't be read, or are too small for the settings, are left out and listed with the reason.
pub fn set_frames(files: &[PathBuf], channel: &dyn Fn(&Path) -> usize, settings: &Settings) -> Result<(Vec<Frames>, Vec<(String, String)>), String> {
    let mut out = Vec::new();
    let mut left_out = Vec::new();
    let mut bytes = 0;
    for f in files {
        match read_frames(f, channel(f), SET_FRAMES) {
            Ok(fr) => match settings.problem(fr.nm, fr.w, fr.h) {
                Some(why) => left_out.push((name_of(f), why)),
                None => {
                    bytes += fr.data.len() * 4;
                    if bytes > SET_BYTES {
                        return Err(format!("The ticked files are too large to train on together ({} GB at most): tick fewer", SET_BYTES >> 30));
                    }
                    out.push(fr);
                }
            },
            Err(e) => left_out.push((name_of(f), e)),
        }
    }
    if out.is_empty() {
        return Err(left_out.first().map(|(n, e)| format!("Nothing to train on: {n}: {e}")).unwrap_or_else(|| "Nothing to train on".into()));
    }
    Ok((out, left_out))
}

/// What a queue works through.
pub enum Work {
    /// Files, in this order: each trained on (up to [`TRAIN_FRAMES`] of its frames), then every
    /// frame denoised and saved. `channel` says which channel of a file.
    Files { files: Vec<PathBuf>, channel: Box<dyn Fn(&Path) -> usize + Send> },
    /// The frames of a series held in memory (all of them): each trained on and denoised by
    /// itself, then saved together.
    Frames { file: PathBuf, channel: usize, w: usize, h: usize, nm: Option<f64>, data: Arc<Vec<f32>>, n: usize },
}

impl Work {
    /// How many runs it takes.
    pub fn runs(&self) -> usize {
        match self {
            Work::Files { files, .. } => files.len(),
            Work::Frames { n, .. } => *n,
        }
    }
}

/// A result to save: one file's frames, through `filter`. Frames given in `finished` are already
/// denoised; the filter denoises the others, in the trainer that trained it.
pub struct Out {
    pub file: PathBuf,
    pub channel: usize,
    pub filter: Arc<Noise2Void>,
    pub finished: Vec<Option<Arc<Vec<f32>>>>,
}

/// How a queue ended.
#[derive(Debug, Default)]
pub struct Summary {
    /// Runs in the queue, and runs done.
    pub total: usize,
    pub done: usize,
    pub saved: Vec<PathBuf>,
    /// Each file (or the series) that failed, and why.
    pub failed: Vec<(String, String)>,
    pub cancelled: bool,
    pub seconds: f64,
}

/// Work through `work` with `session`: train, denoise, save, next. `save` writes a result and
/// says where. The progress is `i of n · name`; the trainer's own state says the step.
pub fn run_each(work: Work, settings: &Settings, session: &Arc<Session>, cx: &Cx, save: &dyn Fn(Out, &Cx) -> Result<PathBuf, String>) -> Summary {
    run_each_in(work, settings, session, cx, None, save)
}

/// The turn for one file of the work: with a queue, one heavy job at a time, bulk; the progress
/// says Waiting meanwhile. `Err` if it was stopped while it waited.
fn turn_for(queue: Option<&Arc<crate::lanes::Queue>>, cx: &Cx, i: usize, total: usize) -> Result<Option<crate::lanes::Turn>, crate::task::Cancelled> {
    let Some(q) = queue else { return Ok(None) };
    if q.busy() {
        cx.report(i as f32 / total.max(1) as f32, "Waiting");
    }
    q.enter(crate::lanes::Ticket { file: None, quick: false, bulk: true, beside: false, label: "Noise2Void".into(), stop: crate::task::Stop::flag(cx.flag()) }).map(Some)
}

/// As [`run_each`], taking one turn of `queue` for each file, in bulk.
pub fn run_each_in(work: Work, settings: &Settings, session: &Arc<Session>, cx: &Cx, queue: Option<&Arc<crate::lanes::Queue>>, save: &dyn Fn(Out, &Cx) -> Result<PathBuf, String>) -> Summary {
    let t0 = Instant::now();
    let total = work.runs();
    let mut sum = Summary { total, ..Default::default() };
    let stop = || cx.stopped();
    match work {
        Work::Files { files, channel } => {
            for (i, file) in files.iter().enumerate() {
                if cx.stopped() {
                    break;
                }
                let Ok(_turn) = turn_for(queue, cx, i, total) else { break };
                let name = name_of(file);
                cx.report(i as f32 / total.max(1) as f32, &format!("{} of {total} · {name}", i + 1));
                let ch = channel(file);
                let got = (|| -> Result<Option<PathBuf>, String> {
                    let fr = read_frames(file, ch, TRAIN_FRAMES)?;
                    if let Some(why) = settings.problem(fr.nm, fr.w, fr.h) {
                        return Err(why);
                    }
                    let (steps, stopped) = session.train_to_end(settings, &fr.frames(), 0, From::Scratch, &name, &stop)?;
                    drop(fr);
                    if cx.stopped() {
                        return Ok(None);
                    }
                    if steps == 0 || stopped {
                        return Err("The run ended before its first step".into());
                    }
                    let model = model_of(session, format!("trained on {name}"))?;
                    let filter = Arc::new(Noise2Void::via(model, session.clone()));
                    save(Out { file: file.clone(), channel: ch, filter, finished: Vec::new() }, cx).map(Some)
                })();
                match got {
                    Ok(Some(p)) => {
                        sum.saved.push(p);
                        sum.done += 1;
                    }
                    Ok(None) => {}
                    Err(_) if cx.stopped() => {}
                    Err(e) => {
                        sum.failed.push((name, e));
                        sum.done += 1;
                    }
                }
                // The trainer has gone (ended in Settings, or it crashed): the rest can't run.
                if session.with_state(|st| st.ended) && !cx.stopped() {
                    sum.failed.extend(files[i + 1..].iter().map(|f| (name_of(f), "The trainer has stopped".to_string())));
                    break;
                }
            }
        }
        Work::Frames { file, channel, w, h, nm, data, n } => {
            let Ok(_turn) = turn_for(queue, cx, 0, 1) else {
                sum.cancelled = true;
                return sum;
            };
            let name = name_of(&file);
            let px = w * h;
            let mut finished: Vec<Option<Arc<Vec<f32>>>> = vec![None; n];
            let mut model = None;
            let got = (|| -> Result<(), String> {
                if let Some(why) = settings.problem(nm, w, h) {
                    return Err(why);
                }
                for (f, slot) in finished.iter_mut().enumerate() {
                    if cx.stopped() {
                        return Ok(());
                    }
                    cx.report(f as f32 / n.max(1) as f32, &format!("Frame {} of {n} · {name}", f + 1));
                    let frame = Frame { w, h, nm, data: &data[f * px..(f + 1) * px] };
                    let (steps, stopped) = session.train_to_end(settings, std::slice::from_ref(&frame), 0, From::Scratch, &name, &stop)?;
                    if cx.stopped() {
                        return Ok(());
                    }
                    if steps == 0 || stopped {
                        return Err(format!("Frame {}: the run ended before its first step", f + 1));
                    }
                    let d = session.denoise(&frame, Some(&settings.output), Some(settings.average_flips), &stop).map_err(|e| format!("Frame {}: {e}", f + 1))?;
                    *slot = Some(Arc::new(d));
                    sum.done += 1;
                }
                model = Some(model_of(session, format!("trained on each frame of {name}"))?);
                Ok(())
            })();
            match got {
                Err(_) if cx.stopped() => {}
                Err(e) => sum.failed.push((name, e)),
                Ok(()) if cx.stopped() => {}
                Ok(()) => {
                    // Every frame is already denoised; the layer names what was done, for the
                    // file's record.
                    let filter = Arc::new(Noise2Void::via(model.expect("a model"), session.clone()));
                    match save(Out { file: file.clone(), channel, filter, finished }, cx) {
                        Ok(p) => sum.saved.push(p),
                        Err(_) if cx.stopped() => {}
                        Err(e) => sum.failed.push((name, e)),
                    }
                }
            }
        }
    }
    sum.cancelled = cx.stopped();
    sum.seconds = t0.elapsed().as_secs_f64();
    cx.report(1.0, "");
    sum
}

/// The trainer's current weights as a model, called `name`.
fn model_of(session: &Session, name: String) -> Result<Arc<Model>, String> {
    let b = session.save(None)?.ok_or("The trainer sent no model")?;
    let meta = super::model_meta(&b).ok_or("The trainer's model has no header")?;
    Ok(Model::new(name, b, meta))
}
