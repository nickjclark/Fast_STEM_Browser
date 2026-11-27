//! Settings, the model (network, DecoNoising widths, history) and its .safetensors file.
//!
//! The file: 8 bytes (little-endian length of the header), the header (JSON: each tensor's dtype "F32", shape
//! and data_offsets, and "__metadata__": {"n2v": "<JSON string>"}), then the tensors' bytes, channels-first.
//! Python's safetensors package reads it.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tch::{Device, Kind, Tensor};

use crate::mask::Masking;
use crate::net::Net;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub depth: usize,
    pub first_channels: i64,
    pub first_kernel: i64,
    pub spacing: usize,
    pub jitter: usize,
    pub void: usize,
    pub struct_length: usize,
    pub steps: usize,
    pub batch: usize,
    pub crop: usize,
    pub lr: f64,
    pub lr_final: f64,
    pub flips: bool,
    pub holdout: f64,
    pub eval_every: usize,
    pub seed: u64,
    pub deco: bool,
    pub base_nm: f64,
    pub target_nm: f64,
    pub learn_widths: bool,
    pub widths_lr: f64,
    pub output: String,
    pub average_flips: bool,
    pub update_seconds: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self { depth: 3, first_channels: 32, first_kernel: 5, spacing: 24, jitter: 8, void: 16, struct_length: 1,
               steps: 1000, batch: 16, crop: 256, lr: 1e-4, lr_final: 0.0, flips: true, holdout: 0.1,
               eval_every: 100, seed: 0, deco: false, base_nm: 0.08, target_nm: 0.025, learn_widths: true,
               widths_lr: 0.01, output: "denoised".into(), average_flips: false, update_seconds: 1.0 }
    }
}

impl Settings {
    pub fn check(&self) -> Result<(), String> {
        let mut e = Vec::new();
        if !(1..=6).contains(&self.depth) { e.push("depth must be 1 to 6"); }
        if self.first_channels < 1 { e.push("first_channels must be at least 1"); }
        if self.first_kernel < 1 || self.first_kernel % 2 == 0 { e.push("first_kernel must be odd"); }
        if self.void < 2 { e.push("void must be at least 2"); }
        if self.struct_length < 1 || self.struct_length % 2 == 0 || self.struct_length >= self.void * self.void {
            e.push("struct_length must be odd and smaller than void squared");
        }
        if self.spacing < 1 { e.push("spacing must be at least 1"); }
        if 2 * (self.spacing + self.jitter) < self.void { e.push("spacing + jitter must be at least void / 2"); }
        if self.steps < 1 { e.push("steps must be at least 1"); }
        if self.batch < 1 { e.push("batch must be at least 1"); }
        let mult = 1usize << self.depth.min(6);
        if self.crop % mult != 0 || self.crop < self.masking().minimum() {
            e.push("crop must be a multiple of 2^depth and hold one blind pixel with its margin");
        }
        if !(self.lr > 0.0) || !(self.lr_final >= 0.0) { e.push("lr must be above 0 and lr_final at least 0"); }
        if !(0.0..1.0).contains(&self.holdout) { e.push("holdout must be from 0 to below 1"); }
        if self.deco && !(self.target_nm > 0.0 && self.target_nm < self.base_nm) {
            e.push("target_nm must be above 0 and below base_nm");
        }
        if self.deco && !(self.widths_lr >= 0.0) { e.push("widths_lr must be at least 0"); }
        if self.output != "denoised" && self.output != "deconvolved" { e.push("output must be \"denoised\" or \"deconvolved\""); }
        if e.is_empty() { Ok(()) } else { Err(format!("settings: {}", e.join("; "))) }
    }

    pub fn masking(&self) -> Masking {
        Masking { spacing: self.spacing, jitter: self.jitter, void: self.void, struct_length: self.struct_length }
    }

    pub fn same_network(&self, o: &Settings) -> bool {
        (self.depth, self.first_channels, self.first_kernel) == (o.depth, o.first_channels, o.first_kernel)
    }
}

pub struct Model {
    pub net: Net,
    pub settings: Settings,
    /// DecoNoising widths [fast scan, across] in nm; None for a model trained without DecoNoising.
    pub widths: Option<[f64; 2]>,
    pub steps_done: usize,
    /// Training loss each step and held-out loss, by step (counted over all runs of this model).
    pub loss: Vec<(usize, f32)>,
    pub heldout: Vec<(usize, f64)>,
    pub nm: Option<f64>,
    pub mean: f64,
    pub scale: f64,
    pub source: Value,
    pub version: Value,
    pub precision: String,
    pub device: String,
}

impl Model {
    pub fn new(settings: Settings, dev: Device, cl: bool) -> Self {
        let net = Net::new(dev, settings.depth, settings.first_channels, settings.first_kernel, cl);
        Self { net, settings, widths: None, steps_done: 0, loss: Vec::new(), heldout: Vec::new(), nm: None,
               mean: 0.0, scale: 1.0, source: Value::Null, version: Value::Null, precision: String::new(),
               device: String::new() }
    }

    /// A copy with its own weights.
    pub fn duplicate(&self, dev: Device, cl: bool) -> Self {
        let mut m = Model::new(self.settings.clone(), dev, cl);
        m.net.copy_from(&self.net);
        m.widths = self.widths;
        m.steps_done = self.steps_done;
        m.loss = self.loss.clone();
        m.heldout = self.heldout.clone();
        m.nm = self.nm;
        m.mean = self.mean;
        m.scale = self.scale;
        m.source = self.source.clone();
        m.version = self.version.clone();
        m.precision = self.precision.clone();
        m.device = self.device.clone();
        m
    }

    /// The header's n2v JSON. Step losses are thinned to every 10th step (and the last).
    pub fn meta(&self) -> Value {
        let last = self.loss.last().map(|l| l.0);
        let loss: Vec<Value> = self.loss.iter().filter(|(s, _)| s % 10 == 0 || Some(*s) == last)
            .map(|&(s, l)| json!([s, l])).collect();
        let heldout: Vec<Value> = self.heldout.iter().map(|&(s, l)| json!([s, l])).collect();
        json!({
            "trainer": format!("n2v_train {}", env!("CARGO_PKG_VERSION")),
            "settings": self.settings,
            "steps_done": self.steps_done,
            "loss": loss,
            "heldout": heldout,
            "widths": self.widths,
            "nm": self.nm,
            "mean": self.mean,
            "scale": self.scale,
            "source": self.source,
            "version": self.version,
            "precision": self.precision,
            "device": self.device,
            "parameters": self.net.parameters(),
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let tensors = self.net.tensors();
        let mut header = Map::new();
        let mut off = 0usize;
        for (n, t) in &tensors {
            let len = t.numel() * 4;
            header.insert(n.clone(), json!({"dtype": "F32", "shape": t.size(), "data_offsets": [off, off + len]}));
            off += len;
        }
        header.insert("__metadata__".into(), json!({"n2v": self.meta().to_string()}));
        let mut h = Value::Object(header).to_string().into_bytes();
        while h.len() % 8 != 0 { h.push(b' '); }
        let mut out = Vec::with_capacity(8 + h.len() + off);
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        for (_, t) in &tensors {
            let mut v = vec![0f32; t.numel()];
            t.view([-1]).copy_data(&mut v, t.numel());
            for x in v { out.extend_from_slice(&x.to_le_bytes()); }
        }
        out
    }

    /// Reads a file written by to_bytes: the network built from its settings, every tensor checked against it.
    /// Returns the model and the header's n2v JSON.
    pub fn from_bytes(b: &[u8], dev: Device, cl: bool) -> Result<(Model, Value), String> {
        let bad = |s: &str| format!("not a Noise2Void model file: {s}");
        if b.len() < 8 { return Err(bad("too short")); }
        let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
        if n > b.len() - 8 { return Err(bad("header longer than the file")); }
        let header: Map<String, Value> = serde_json::from_slice(&b[8..8 + n]).map_err(|e| bad(&e.to_string()))?;
        let data = &b[8 + n..];
        let meta_s = header.get("__metadata__").and_then(|m| m.get("n2v")).and_then(|v| v.as_str())
            .ok_or_else(|| bad("no n2v metadata"))?;
        let meta: Value = serde_json::from_str(meta_s).map_err(|e| bad(&e.to_string()))?;
        let settings: Settings = serde_json::from_value(meta.get("settings").cloned().unwrap_or(Value::Null))
            .map_err(|e| bad(&format!("settings: {e}")))?;
        settings.check()?;
        let mut m = Model::new(settings, dev, cl);
        let vars = m.net.vs.variables();
        let names: usize = header.keys().filter(|k| *k != "__metadata__").count();
        if names != vars.len() {
            return Err(format!("the model's network doesn't match its settings ({names} tensors, {} expected)", vars.len()));
        }
        for (name, mut t) in vars {
            let e = header.get(&name).ok_or_else(|| format!("the model's network doesn't match its settings (no {name})"))?;
            if e.get("dtype").and_then(|d| d.as_str()) != Some("F32") { return Err(format!("{name}: not float32")); }
            let shape: Vec<i64> = serde_json::from_value(e["shape"].clone()).map_err(|_| bad("shape"))?;
            if shape != t.size() { return Err(format!("{name}: shape {shape:?}, the network needs {:?}", t.size())); }
            let o: Vec<usize> = serde_json::from_value(e["data_offsets"].clone()).map_err(|_| bad("data_offsets"))?;
            if o.len() != 2 || o[1] < o[0] || o[1] > data.len() || o[1] - o[0] != t.numel() * 4 {
                return Err(bad(&format!("{name}: data_offsets")));
            }
            let v: Vec<f32> = data[o[0]..o[1]].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let src = Tensor::from_slice(&v).view(shape.as_slice()).to_kind(Kind::Float).to(dev);
            tch::no_grad(|| t.copy_(&src));
        }
        m.widths = serde_json::from_value(meta.get("widths").cloned().unwrap_or(Value::Null)).ok().flatten();
        m.steps_done = meta.get("steps_done").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let pairs = |k: &str| -> Vec<(usize, f64)> {
            meta.get(k).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|p| {
                Some((p.get(0)?.as_u64()? as usize, p.get(1)?.as_f64()?))
            }).collect()).unwrap_or_default()
        };
        m.loss = pairs("loss").into_iter().map(|(s, l)| (s, l as f32)).collect();
        m.heldout = pairs("heldout");
        m.nm = meta.get("nm").and_then(|v| v.as_f64());
        m.mean = meta.get("mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
        m.scale = meta.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0);
        m.source = meta.get("source").cloned().unwrap_or(Value::Null);
        m.version = meta.get("version").cloned().unwrap_or(Value::Null);
        m.precision = meta.get("precision").and_then(|v| v.as_str()).unwrap_or("").into();
        m.device = meta.get("device").and_then(|v| v.as_str()).unwrap_or("").into();
        Ok((m, meta))
    }
}
