//! The Noise2Void filter: applies a trained model to its input. Each layer carries its model;
//! the menu's copy has none, and opens the Noise2Void view instead. The models are applied by
//! one trainer program kept running for the session, which holds one model at a time.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::Value as Json;

use super::client::{Frame, Session};
use crate::layers::{Cx, Filter, FilterError, ImageInfo, Kind, OpensOn, ParamDef, Params, Plane, Value};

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
}

impl Noise2Void {
    pub fn with(model: Arc<Model>) -> Self {
        Noise2Void { model: Some(model) }
    }
    fn deco(&self) -> bool {
        self.model.as_ref().is_some_and(|m| m.deco())
    }
}

/// The trainer that applies models, and the model it holds.
static APPLY: Mutex<Option<(Session, Option<u64>)>> = Mutex::new(None);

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
    fn slow(&self) -> bool {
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
    /// A slow layer doesn't run here: see [`Filter::iterate`].
    fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Ok(p.data.to_vec())
    }
    fn iterate(&self, input: &Plane, v: &Params, cx: &Cx, emit: &mut dyn FnMut(Vec<f32>)) -> Result<(), FilterError> {
        let model = self.model.as_ref().ok_or_else(|| FilterError::Msg("No model: train one or load one in the Noise2Void view".into()))?;
        cx.report(0.05);
        cx.say("Starting the trainer".into());
        let mut slot = APPLY.lock().unwrap();
        if slot.as_ref().is_none_or(|s| s.0.with_state(|st| st.ended)) {
            let t = super::find_trainer().map_err(FilterError::Msg)?;
            *slot = Some((Session::start(&t, || {}).map_err(FilterError::Msg)?, None));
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
        let nm = cx.info.nm_per_px().map(|n| n * cx.step);
        let output = if v.get(OUTPUT).map_or(0, Value::choice) == 1 { "deconvolved" } else { "denoised" };
        let flips = v.get(FLIPS).map_or(0, Value::choice) == 1;
        let frame = Frame { w: input.w, h: input.h, nm, data: &input.data };
        let out = session.denoise(&frame, Some(output), Some(flips), &|| cx.stop.stale());
        match out {
            Ok(d) => {
                cx.report(1.0);
                emit(d);
                Ok(())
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
