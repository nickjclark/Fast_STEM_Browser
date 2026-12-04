//! The Noise2Void filter: applies a trained model to its input. Each layer carries its model;
//! the menu's copy has none, and opens the Noise2Void view instead. The models are applied by
//! one trainer program kept running for the session, which holds one model at a time.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde_json::Value as Json;

use super::client::{Frame, Session};
use crate::filters::{Cx, Filter, FilterError, ImageInfo, Kind, OpensOn, Outputs, ParamDef, Params, Plane, Value};

/// A trained model, in memory: the bytes of its `.safetensors` file and its header.
pub struct Model {
    pub uid: u64,
    /// What it is called in the layer list: the file it was loaded from, or the image it was
    /// trained on.
    pub name: String,
    pub bytes: Arc<Vec<u8>>,
    pub meta: Json,
}

/// Where each model's file is, for the session, by the model's number: set by every load and save
/// of a model file.
static FILES: Mutex<Option<HashMap<u64, PathBuf>>> = Mutex::new(None);

/// The file the model `id` was loaded from or saved to this session.
pub fn file_of(id: u64) -> Option<PathBuf> {
    FILES.lock().unwrap().as_ref().and_then(|m| m.get(&id).cloned())
}

/// Records that the model `id` is in the file `path`.
pub fn set_file(id: u64, path: PathBuf) {
    FILES.lock().unwrap().get_or_insert_with(HashMap::new).insert(id, path);
}

/// How much of a model file's end is part of its number.
const TAIL: usize = 64 << 10;

/// A model's number: made from its header (the 8-byte length says where it ends) and the last 64 KB
/// of the file, so the same file is the same model however often it is read.
pub fn number_of(bytes: &[u8]) -> u64 {
    let n = bytes.get(..8).and_then(|b| b.try_into().ok()).map_or(0, |b| u64::from_le_bytes(b) as usize);
    let header = bytes.get(8..8usize.saturating_add(n)).unwrap_or(&[]);
    crate::thumb::fnv(&[header, &bytes[bytes.len().saturating_sub(TAIL)..]])
}

/// How a filter's model failed to come back from a record.
#[derive(Clone, Debug, PartialEq)]
pub enum Lost {
    /// It was never saved to a file.
    NotSaved { name: String },
    /// It was saved to a file that is not there now.
    NotFound { name: String, path: PathBuf },
}

/// `Trained at 0.020 nm/px` when `trained` is more than 10 % from `nm`.
pub fn scale_note(trained: f64, nm: f64) -> Option<String> {
    ((trained / nm - 1.0).abs() > 0.1).then(|| format!("Trained at {trained:.3} nm/px"))
}

impl Model {
    pub fn new(name: String, bytes: Vec<u8>, meta: Json) -> Arc<Model> {
        Arc::new(Model { uid: number_of(&bytes), name, bytes: Arc::new(bytes), meta })
    }
    /// What the filter calls it: the file's name when it has one this session, else its own name.
    pub fn shown_name(&self) -> String {
        file_of(self.uid).and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned())).unwrap_or_else(|| self.name.clone())
    }
    /// `Trained at 0.020 nm/px` when the pixel size it was trained at is more than 10 % from the
    /// image's (nm per pixel); nothing when either is not known.
    pub fn other_scale(&self, nm: Option<f64>) -> Option<String> {
        scale_note(self.nm()?, nm?)
    }
    pub fn deco(&self) -> bool {
        self.meta["settings"]["deco"].as_bool().unwrap_or(false)
    }
    pub fn steps_done(&self) -> u64 {
        self.meta["steps_done"].as_u64().unwrap_or(0)
    }
    /// The pixel size it was trained at, in nm.
    pub fn nm(&self) -> Option<f64> {
        self.meta["nm"].as_f64()
    }
}

pub const FLIPS: usize = 0;
/// Only with a DecoNoising model: without it both outputs are the same.
pub const OUTPUT: usize = 1;

#[derive(Clone, Default)]
pub struct Noise2Void {
    pub model: Option<Arc<Model>>,
    /// A trainer that holds this model as its current weights, to denoise with in place of the
    /// shared one: Noise2Void's queue saves each file's result through the trainer that has just
    /// trained on it. Never in the user's stacks.
    via: Option<Arc<Session>>,
    /// Why there is no model, for a filter read back from a record that named one.
    pub lost: Option<Lost>,
}

impl Noise2Void {
    pub fn with(model: Arc<Model>) -> Self {
        Noise2Void { model: Some(model), via: None, lost: None }
    }
    /// The filter for `model`, applied by `session`, which holds it as its current weights.
    pub fn via(model: Arc<Model>, session: Arc<Session>) -> Self {
        Noise2Void { model: Some(model), via: Some(session), lost: None }
    }
    /// The filter for a model that a record named and that could not be read back.
    pub fn without(lost: Lost) -> Self {
        Noise2Void { model: None, via: None, lost: Some(lost) }
    }
    /// What it says when it has no model: why, or `No model`.
    fn missing(&self) -> &'static str {
        match self.lost {
            Some(Lost::NotSaved { .. }) => "Model not saved",
            Some(Lost::NotFound { .. }) => "Model file not found",
            None => "No model",
        }
    }
    fn deco(&self) -> bool {
        self.model.as_ref().is_some_and(|m| m.deco())
    }
}

/// The trainer that applies models, and the model it holds.
static APPLY: Mutex<Option<(Session, Option<u64>)>> = Mutex::new(None);

type Starter = Box<dyn Fn() -> Result<Session, String> + Send>;

/// How the trainer that applies models is started, in place of the trainer program: for tests,
/// with a stand-in (`super::stand_in`). None goes back to the program.
static STARTER: Mutex<Option<Starter>> = Mutex::new(None);

/// Start the trainer that applies models with `start` from now on (None: the program). The one
/// running is ended.
pub fn set_starter(start: Option<Starter>) {
    *STARTER.lock().unwrap() = start;
    if let Some((s, _)) = APPLY.lock().unwrap().take() {
        s.kill();
    }
}

fn start_apply() -> Result<Session, String> {
    if let Some(f) = STARTER.lock().unwrap().as_ref() {
        return f();
    }
    let t = super::find_trainer()?;
    Session::start(&t, || {})
}

/// End the trainer that applies models, unless it is busy; the next use starts another.
pub fn end_apply() {
    if let Ok(mut g) = APPLY.try_lock() {
        if let Some((s, _)) = g.take() {
            s.kill();
        }
    }
}

impl Filter for Noise2Void {
    fn id(&self) -> &'static str {
        "noise2void"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    /// Trained in the Noise2Void view, which adds the filter: added from the menu it had no model.
    fn added_from_view(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "Noise2Void"
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    /// Applying a trained model is quick: it runs as soon as it is asked for, as other filters do,
    /// and joins the run over a series' frames. Never on a reduced preview (`full_only`).
    fn full_only(&self, _: &Params) -> bool {
        true
    }
    fn model(&self) -> Option<Arc<Model>> {
        self.model.clone()
    }
    fn note_warns(&self) -> bool {
        true
    }
    fn file_lost(&self) -> bool {
        matches!(self.lost, Some(Lost::NotFound { .. }))
    }
    fn model_ref(&self) -> Option<Json> {
        let path = |p: &std::path::Path| p.to_string_lossy().into_owned();
        match (&self.model, &self.lost) {
            (Some(m), _) => {
                let mut j = serde_json::json!({ "name": m.shown_name(), "id": m.uid });
                if let Some(p) = file_of(m.uid) {
                    j["path"] = Json::from(path(&p));
                }
                Some(j)
            }
            (None, Some(Lost::NotSaved { name })) => Some(serde_json::json!({ "name": name })),
            (None, Some(Lost::NotFound { name, path: p })) => Some(serde_json::json!({ "name": name, "path": path(p) })),
            (None, None) => None,
        }
    }
    fn about(&self) -> Option<String> {
        Some(match &self.model {
            Some(m) => format!("model {}, {} steps", m.shown_name(), m.steps_done()),
            None => self.missing().into(),
        })
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        let mut out = vec![ParamDef { label: "Average flips", kind: Kind::Choice(&["Off", "On"]), default: Value::Choice(0), show_if: None }];
        if self.deco() {
            out.push(ParamDef { label: "Output", kind: Kind::Choice(&["Denoised", "Deconvolved"]), default: Value::Choice(0), show_if: None });
        }
        out
    }
    /// With a model that deconvolves: the denoised image and the deconvolved one.
    fn outputs(&self, v: &Params) -> Option<Outputs> {
        if !self.deco() || v.len() <= OUTPUT {
            return None;
        }
        Some(Outputs { setting: OUTPUT, each: vec![(0, String::new(), "Denoised".to_string(), String::new()), (1, "_deconvolved".to_string(), "Deconvolved".to_string(), String::new())], save_each: false })
    }
    fn main_settings(&self) -> &'static [usize] {
        if self.deco() { &[FLIPS, OUTPUT] } else { &[FLIPS] }
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        match &self.model {
            Some(m) => format!("{} · {} steps", m.shown_name(), m.steps_done()),
            None => self.missing().into(),
        }
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, input: &Plane, v: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError> {
        let Some(model) = self.model.as_ref() else {
            return Err(FilterError::Msg(match &self.lost {
                Some(Lost::NotSaved { name }) => format!("Model not saved: {name}"),
                Some(Lost::NotFound { path, .. }) => format!("Model file not found: {}", path.file_name().map_or_else(|| path.display().to_string(), |f| f.to_string_lossy().into_owned())),
                None => "No model".into(),
            }));
        };
        if model.deco() && cx.info.nm_per_px().is_none() {
            return Err(FilterError::Msg("No pixel size".into()));
        }
        let nm = cx.info.nm_per_px().map(|n| n * cx.step);
        let output = if v.get(OUTPUT).map_or(0, Value::choice) == 1 { "deconvolved" } else { "denoised" };
        let flips = v.get(FLIPS).map_or(0, Value::choice) == 1;
        let frame = Frame { w: input.w, h: input.h, nm, data: &input.data };
        if let Some(s) = &self.via {
            let d = s.denoise(&frame, Some(output), Some(flips), &|| cx.stop.stale()).map_err(|e| if cx.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) })?;
            if let Some(n) = model.other_scale(nm) {
                cx.say(n);
            }
            return Ok(d);
        }
        cx.report(0.05);
        cx.say("Starting the trainer".into());
        let mut slot = APPLY.lock().unwrap();
        if slot.as_ref().is_none_or(|s| s.0.with_state(|st| st.ended)) {
            *slot = Some((start_apply().map_err(FilterError::Msg)?, None));
        }
        let (session, held) = slot.as_mut().unwrap();
        if *held != Some(model.uid) {
            cx.say("Loading the model".into());
            *held = None;
            session.load(Err(&model.bytes)).map_err(FilterError::Msg)?;
            *held = Some(model.uid);
        }
        if cx.stop.stale() {
            return Err(FilterError::Cancelled);
        }
        cx.report(0.2);
        cx.say("Denoising".into());
        let out = session.denoise(&frame, Some(output), Some(flips), &|| cx.stop.stale());
        match out {
            Ok(d) => {
                cx.report(1.0);
                if let Some(n) = model.other_scale(nm) {
                    cx.say(n);
                }
                Ok(d)
            }
            // The trainer has been told to stop that image and stays, holding its model.
            Err(_) if cx.stop.stale() => Err(FilterError::Cancelled),
            Err(e) => Err(FilterError::Msg(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;
    use std::time::{Duration, Instant};

    use serde_json::json;

    use super::*;
    use crate::filters::{NoChannels, Stop};
    use crate::n2v::stand_in;

    /// The starter is shared by the whole program: tests that set it take turns.
    static STARTER_TURN: Mutex<()> = Mutex::new(());

    fn model(meta: Json) -> Arc<Model> {
        Model::new("m".into(), stand_in::model_file(&meta), meta)
    }

    fn run(f: &Noise2Void, info: &ImageInfo, plane: &Plane) -> (Result<Vec<f32>, FilterError>, Option<String>) {
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let v: Params = f.params(info).into_iter().map(|d| d.default).collect();
        let r = f.apply(plane, &v, &cx);
        let said = note.lock().unwrap().clone();
        (r, said)
    }

    fn image(nm: Option<f64>) -> (ImageInfo, Plane) {
        (ImageInfo { w: 8, h: 6, scale: nm, unit: "nm".into(), ..Default::default() }, Plane::new(8, 6, (0..48).map(|i| i as f32).collect()))
    }

    #[test]
    fn a_model_is_the_same_model_however_often_it_is_read() {
        let a = model(json!({"steps_done": 10}));
        let b = model(json!({"steps_done": 10}));
        let c = model(json!({"steps_done": 11}));
        assert_eq!(a.uid, b.uid);
        assert_ne!(a.uid, c.uid);
        // The same header with other weights at the end is another model.
        let mut bytes = stand_in::model_file(&json!({"steps_done": 10}));
        bytes.extend_from_slice(&[1, 2, 3]);
        assert_ne!(Model::new("m".into(), bytes, json!({})).uid, a.uid);
    }

    #[test]
    fn a_model_is_named_by_its_file_once_it_has_one() {
        let m = model(json!({"steps_done": 123456}));
        assert_eq!(m.shown_name(), "m");
        set_file(m.uid, PathBuf::from("some/where/HAADF_n2v.safetensors"));
        assert_eq!(m.shown_name(), "HAADF_n2v");
        assert_eq!(Noise2Void::with(m).summary(&Vec::new(), &ImageInfo::default()), "HAADF_n2v · 123456 steps");
    }

    #[test]
    fn the_note_for_another_pixel_size() {
        let m = model(json!({"steps_done": 1, "nm": 0.02}));
        assert_eq!(m.other_scale(Some(0.0149)).as_deref(), Some("Trained at 0.020 nm/px"));
        assert_eq!(m.other_scale(Some(0.019)), None);
        assert_eq!(m.other_scale(None), None);
        assert_eq!(model(json!({"steps_done": 1})).other_scale(Some(0.0149)), None);
    }

    #[test]
    fn a_model_lost_or_missing_fails_with_its_message() {
        let (info, plane) = image(Some(0.1));
        let said = |f: Noise2Void| (f.summary(&Vec::new(), &info), run(&f, &info, &plane).0.err());
        let msg = |e: Option<FilterError>| match e {
            Some(FilterError::Msg(m)) => m,
            _ => panic!("no message"),
        };
        let (s, e) = said(Noise2Void::default());
        assert_eq!((s.as_str(), msg(e).as_str()), ("No model", "No model"));
        let (s, e) = said(Noise2Void::without(Lost::NotSaved { name: "run 3".into() }));
        assert_eq!((s.as_str(), msg(e).as_str()), ("Model not saved", "Model not saved: run 3"));
        let (s, e) = said(Noise2Void::without(Lost::NotFound { name: "run 3".into(), path: PathBuf::from("a/b/run3.safetensors") }));
        assert_eq!((s.as_str(), msg(e).as_str()), ("Model file not found", "Model file not found: run3.safetensors"));
    }

    #[test]
    fn a_deconvolving_model_needs_a_pixel_size() {
        let (info, plane) = image(None);
        let f = Noise2Void::with(model(json!({"settings": {"deco": true}, "steps_done": 5})));
        assert!(matches!(run(&f, &info, &plane).0, Err(FilterError::Msg(m)) if m == "No pixel size"));
    }

    /// The stand-in multiplies by the loaded model's gain, loads a model once however many
    /// filters hold it, and the far pixel size is left as the box's note.
    /// A setting dragged: each move gives the one before up. The trainer is started once, the
    /// one given up on is stopped, and the last move's picture is its own.
    #[test]
    fn a_dragged_setting_starts_the_trainer_once_and_ends_on_the_last_picture() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let _turn = STARTER_TURN.lock().unwrap_or_else(|e| e.into_inner());
        let starts = Arc::new(AtomicUsize::new(0));
        let log: stand_in::Log = Default::default();
        let (s2, l2) = (starts.clone(), log.clone());
        set_starter(Some(Box::new(move || {
            s2.fetch_add(1, Ordering::Relaxed);
            Ok(stand_in::logging(0, l2.clone()))
        })));
        let f = Arc::new(Noise2Void::with(model(json!({"steps_done": 5}))));
        let info = ImageInfo { w: 4, h: 4, scale: Some(0.0149), unit: "nm".into(), ..Default::default() };
        let t0 = Instant::now();
        let mut handles = Vec::new();
        let mut flags: Vec<Arc<AtomicBool>> = Vec::new();
        for m in 0..6 {
            if let Some(prev) = flags.last() {
                prev.store(true, Ordering::Relaxed);
            }
            let flag = Arc::new(AtomicBool::new(false));
            flags.push(flag.clone());
            let (f, info) = (f.clone(), info.clone());
            handles.push(std::thread::spawn(move || {
                let stop = Stop::flag(flag);
                // The moves before the last are the stand-in's slow image.
                let first = if m < 5 { -2.0 } else { 8.0 };
                let plane = Plane::new(4, 4, vec![first; 16]);
                let (progress, note) = (AtomicU32::new(0), Mutex::new(None));
                let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
                let v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
                f.apply(&plane, &v, &cx)
            }));
            if m == 0 {
                // The first move is with the trainer before it is given up on, so the trainer is told to stop it.
                let t = Instant::now();
                while !stand_in::commands(&log).iter().any(|c| c == "denoise") {
                    assert!(t.elapsed() < Duration::from_secs(120), "the first denoise never reached the trainer");
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let took = t0.elapsed();
        let cmds = stand_in::commands(&log);
        set_starter(None);
        assert_eq!(results.last().unwrap().as_ref().unwrap(), &vec![4.0f32; 16]);
        assert!(results[..5].iter().all(|r| matches!(r, Err(FilterError::Cancelled))));
        assert_eq!(starts.load(Ordering::Relaxed), 1);
        assert_eq!(cmds.iter().filter(|c| *c == "load").count(), 1);
        assert!(cmds.iter().any(|c| c == "cancel"));
        // Five slow images left to finish would each keep the trainer for a minute.
        assert!(took < Duration::from_secs(30), "{took:?}");
    }

    #[test]
    fn the_stand_in_result_depends_on_the_model_and_a_model_is_loaded_once() {
        let _turn = STARTER_TURN.lock().unwrap_or_else(|e| e.into_inner());
        let log: stand_in::Log = Default::default();
        let l2 = log.clone();
        set_starter(Some(Box::new(move || Ok(stand_in::logging(0, l2.clone())))));
        let (info, plane) = image(Some(0.0149));
        let half = Noise2Void::with(model(json!({"steps_done": 1, "nm": 0.02})));
        let quarter = Noise2Void::with(model(json!({"steps_done": 2, "stand_in_gain": 0.25})));
        let same_as_half = Noise2Void::with(model(json!({"steps_done": 1, "nm": 0.02})));
        let (a, note) = run(&half, &info, &plane);
        let (b, _) = run(&quarter, &info, &plane);
        let (c, _) = run(&same_as_half, &info, &plane);
        let cmds = stand_in::commands(&log);
        set_starter(None);
        let want = |g: f32| plane.data.iter().map(|v| g * v).collect::<Vec<_>>();
        assert_eq!(a.unwrap(), want(0.5));
        assert_eq!(b.unwrap(), want(0.25));
        assert_eq!(c.unwrap(), want(0.5));
        assert_eq!(note.as_deref(), Some("Trained at 0.020 nm/px"));
        // The first model, the second, and the first again (the trainer holds one at a time).
        assert_eq!(cmds.iter().filter(|c| *c == "load").count(), 3);
        let c2 = run_twice_one_model();
        assert_eq!(c2, ["load", "denoise", "denoise"]);
    }

    fn run_twice_one_model() -> Vec<String> {
        let log: stand_in::Log = Default::default();
        let l2 = log.clone();
        set_starter(Some(Box::new(move || Ok(stand_in::logging(0, l2.clone())))));
        let (info, plane) = image(Some(0.0149));
        let (a, b) = (Noise2Void::with(model(json!({"steps_done": 3}))), Noise2Void::with(model(json!({"steps_done": 3}))));
        run(&a, &info, &plane).0.unwrap();
        run(&b, &info, &plane).0.unwrap();
        let cmds = stand_in::commands(&log);
        set_starter(None);
        cmds
    }
}
