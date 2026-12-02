//! The Noise2Void filter: applies a trained model to its input. Each layer carries its model;
//! the menu's copy has none, and opens the Noise2Void view instead. The models are applied by
//! one trainer program kept running for the session, which holds one model at a time.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::Value as Json;

use super::client::{Frame, Session};
use crate::layers::{Cx, Filter, FilterError, ImageInfo, Kind, OpensOn, Outputs, ParamDef, Params, Plane, Value};

/// A trained model, in memory: the bytes of its `.safetensors` file and its header.
pub struct Model {
    pub uid: u64,
    /// What it is called in the layer list: the file it was loaded from, or the image it was
    /// trained on.
    pub name: String,
    pub bytes: Arc<Vec<u8>>,
    pub meta: Json,
}

static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);

impl Model {
    pub fn new(name: String, bytes: Vec<u8>, meta: Json) -> Arc<Model> {
        Arc::new(Model { uid: NEXT_MODEL.fetch_add(1, Ordering::Relaxed), name, bytes: Arc::new(bytes), meta })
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
}

impl Noise2Void {
    pub fn with(model: Arc<Model>) -> Self {
        Noise2Void { model: Some(model), via: None }
    }
    /// The filter for `model`, applied by `session`, which holds it as its current weights.
    pub fn via(model: Arc<Model>, session: Arc<Session>) -> Self {
        Noise2Void { model: Some(model), via: Some(session) }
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
    fn about(&self) -> Option<String> {
        Some(match &self.model {
            Some(m) => format!("model {}, {} steps", m.name, m.steps_done()),
            None => "no model".into(),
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
            Some(m) => format!("{} · {} steps", m.name, m.steps_done()),
            None => "no model".into(),
        }
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, input: &Plane, v: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError> {
        let model = self.model.as_ref().ok_or_else(|| FilterError::Msg("No model: train one or load one in the Noise2Void view".into()))?;
        let nm = cx.info.nm_per_px().map(|n| n * cx.step);
        let output = if v.get(OUTPUT).map_or(0, Value::choice) == 1 { "deconvolved" } else { "denoised" };
        let flips = v.get(FLIPS).map_or(0, Value::choice) == 1;
        let frame = Frame { w: input.w, h: input.h, nm, data: &input.data };
        if let Some(s) = &self.via {
            return s.denoise(&frame, Some(output), Some(flips), &|| cx.stop.stale()).map_err(|e| if cx.stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) });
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
                Ok(d)
            }
            Err(_) if cx.stop.stale() => {
                // The trainer goes on with a denoise given up on, and the next model load waited
                // behind it, failing after a minute: it is ended, and the next use starts another.
                if let Some((s, _)) = slot.take() {
                    s.kill();
                }
                Err(FilterError::Cancelled)
            }
            Err(e) => Err(FilterError::Msg(e)),
        }
    }
}
