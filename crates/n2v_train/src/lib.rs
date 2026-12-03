//! n2v_train: Noise2Void training, denoising, saving and loading models for the Fast STEM Browser, driven over
//! standard input and output. The messages are in README.md ("Messages"); standard error is the log.

pub mod deco;
pub mod denoise;
pub mod gpu;
pub mod mask;
pub mod model;
pub mod net;
pub mod proto;
pub mod train;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use serde_json::{Value, json};
use tch::{Device, Kind, Tensor};

use model::{Model, Settings};
use proto::{Cmd, Input, Out, f32s};

pub struct State {
    pub dev: Device,
    /// Forward passes in bfloat16 (autocast), training and denoising: on NVIDIA cards that do it at
    /// speed (`gpu::fast_bf16`) and processors with bfloat16 arithmetic (`gpu::cpu_bf16`). Older
    /// cards, a Mac's GPU, other processors, or `N2V_FLOAT32=1`: float32.
    pub half: bool,
    /// Weights and activations channels-last: with bfloat16 on a card (in float32 it is slower there),
    /// and always on the processor (a quarter faster in float32 too).
    pub cl: bool,
    pub precision: String,
    pub device_name: String,
    /// The weights train "current" continues from, that denoise and save use.
    pub current: Option<Model>,
    /// The last model loaded, for train "model".
    pub loaded: Option<Model>,
    /// Commands that came in during training other than stop and region, run after it.
    pub pending: VecDeque<Input>,
    pub quit: bool,
    /// Numbers of denoise requests the viewer has withdrawn that haven't been seen to yet.
    pub cancelled: HashSet<u64>,
    /// `started` was sent for the run going on.
    pub started: bool,
    bpp: HashMap<(usize, i64, i64), f64>,
}

impl State {
    pub fn bpp(&self, s: &Settings) -> Option<f64> {
        self.bpp.get(&(s.depth, s.first_channels, s.first_kernel)).copied()
    }
    pub fn set_bpp(&mut self, s: &Settings, b: Option<f64>) {
        if let Some(b) = b { self.bpp.insert((s.depth, s.first_channels, s.first_kernel), b); }
    }
}

/// The version of the messages (README.md, "Messages"), sent in `ready`; the viewer refuses a trainer
/// with another. 2: each denoise reply carries its request's number. 3: `cancel` stops a denoise. Kept in step with the viewer's own
/// (`fsb_engine::n2v::client`).
pub const PROTOCOL: u64 = 3;

/// Time with no command after which denoising's GPU memory is given back.
const IDLE: Duration = Duration::from_secs(2);

fn denoise_cmd(st: &mut State, out: &mut Out, cmd: &Cmd, rx: &Receiver<Input>) -> Result<(), String> {
    let v = &cmd.v;
    let h = v.get("h").and_then(|x| x.as_u64()).ok_or("denoise: no h")? as usize;
    let w = v.get("w").and_then(|x| x.as_u64()).ok_or("denoise: no w")? as usize;
    let nm = v.get("nm").and_then(|x| x.as_f64());
    let img = f32s(&cmd.data);
    if h == 0 || w == 0 || img.len() != h * w { return Err(format!("denoise: {} pixels sent for {h} x {w}", img.len())); }
    if img.iter().any(|x| !x.is_finite()) { return Err("denoise: the image has pixels that are not numbers".into()); }
    let m = st.current.as_ref().ok_or("denoise: no model: train or load one first")?;
    let output = v.get("output").and_then(|x| x.as_str()).unwrap_or(&m.settings.output).to_string();
    if output != "denoised" && output != "deconvolved" { return Err("denoise: output must be \"denoised\" or \"deconvolved\"".into()); }
    let flips = v.get("average_flips").and_then(|x| x.as_bool()).unwrap_or(m.settings.average_flips);
    let how = train::render_for(m, &output, flips, nm)?;
    // each image normalised by its own mean and standard deviation
    let (mean, scale) = train::stats(&img);
    let z: Vec<f32> = img.iter().map(|&x| ((x as f64 - mean) / scale) as f32).collect();
    let mut bpp = st.bpp(&m.settings);
    let p = denoise::pass_pixels(&m.net, st.dev, h * w, &mut bpp);
    // While the network works, what the viewer sends is read between passes: a `cancel` for this request
    // stops it, anything else waits its turn.
    let id = v.get("id").and_then(|x| x.as_u64());
    let cancelled = RefCell::new(std::mem::take(&mut st.cancelled));
    let later = RefCell::new(Vec::new());
    let stop = || {
        while let Ok(i) = rx.try_recv() {
            match i {
                Input::Cmd(c) if c.name() == "cancel" => { if let Some(n) = c.v.get("id").and_then(|x| x.as_u64()) { cancelled.borrow_mut().insert(n); } }
                i => later.borrow_mut().push(i),
            }
        }
        id.is_some_and(|n| cancelled.borrow().contains(&n))
    };
    let o = denoise::render_stoppable(&m.net, &z, h, w, st.dev, p, &how, &stop);
    let (steps, settings) = (m.steps_done, m.settings.clone());
    st.cancelled = cancelled.into_inner();
    if let Some(n) = id { st.cancelled.retain(|c| *c > n); }
    st.pending.extend(later.into_inner());
    st.set_bpp(&settings, bpp);
    let Some(o) = o else {
        out.send(json!({"msg": "stopped", "id": id}));
        return Ok(());
    };
    let y: Vec<f32> = o.iter().map(|&x| (x as f64 * scale + mean) as f32).collect();
    let mut reply = json!({"msg": "image", "step": steps, "final": true, "region": [0, 0, w, h]});
    // the request's number, so the viewer never takes a late reply for the next request
    if let Some(id) = v.get("id") { reply["id"] = id.clone(); }
    out.send_f32(reply, &y);
    Ok(())
}

fn save_cmd(st: &mut State, out: &mut Out, cmd: &Cmd) -> Result<(), String> {
    let m = st.current.as_ref().ok_or("save: no model: train or load one first")?;
    let b = m.to_bytes();
    match cmd.v.get("path").and_then(|p| p.as_str()) {
        Some(path) => {
            std::fs::write(path, &b).map_err(|e| format!("save: {path}: {e}"))?;
            out.send(json!({"msg": "saved", "path": path}));
        }
        None => out.send_bytes(json!({"msg": "saved", "path": Value::Null}), &b),
    }
    Ok(())
}

/// The model read becomes the loaded model (for train "model") and the current weights (for denoise, save and
/// train "current").
fn load_cmd(st: &mut State, out: &mut Out, cmd: &Cmd) -> Result<(), String> {
    let (m, meta) = match cmd.v.get("path").and_then(|p| p.as_str()) {
        Some(path) => {
            let b = std::fs::read(path).map_err(|e| format!("load: {path}: {e}"))?;
            Model::from_bytes(&b, st.dev, st.cl).map_err(|e| format!("load: {path}: {e}"))?
        }
        None => Model::from_bytes(&cmd.data, st.dev, st.cl).map_err(|e| format!("load: {e}"))?,
    };
    st.current = Some(m.duplicate(st.dev, st.cl));
    st.loaded = Some(m);
    out.send(json!({"msg": "model", "meta": meta}));
    Ok(())
}

fn handle(st: &mut State, out: &mut Out, cmd: &Cmd, rx: &Receiver<Input>) -> Result<(), String> {
    match cmd.name() {
        "train" => train::train(st, out, cmd, rx),
        "denoise" => denoise_cmd(st, out, cmd, rx),
        // Nothing is being denoised: the request has been answered, or its cancel came ahead of it.
        "cancel" => { if let Some(n) = cmd.v.get("id").and_then(|x| x.as_u64()) { st.cancelled.insert(n); } Ok(()) }
        "save" => save_cmd(st, out, cmd),
        "load" => load_cmd(st, out, cmd),
        "stop" | "region" => { eprintln!("{}: not training, nothing to do", cmd.name()); Ok(()) }
        "" => Err("a command needs \"cmd\"".into()),
        c => Err(format!("unknown command {c:?}")),
    }
}

pub fn run() {
    let cuda_lib = gpu::load_cuda();
    gpu::warn_once();
    let rx = proto::spawn_reader();
    let mut out = Out::new();
    let dev = gpu::pick_device();
    let cuda = gpu::cuda_index(dev).is_some();
    match &cuda_lib {
        Ok(()) if !cuda => eprintln!("CUDA library loaded, but no NVIDIA card found"),
        Err(e) if !cfg!(target_os = "macos") => eprintln!("CUDA library not loaded ({e}): no NVIDIA card"),
        _ => {}
    }
    let _ = Tensor::zeros([1], (Kind::Float, dev));
    let float32 = std::env::var("N2V_FLOAT32").is_ok_and(|v| v == "1");
    let half = !float32 && match dev {
        Device::Cuda(_) => gpu::fast_bf16(dev),
        Device::Cpu => gpu::cpu_bf16(),
        _ => false,
    };
    gpu::set_half(half);
    if half && cuda { gpu::autocast_bf16(); }
    let mac_low = !float32 && dev == Device::Mps;
    gpu::set_mac_low(mac_low);
    let mut st = State {
        dev, half, cl: half || dev == Device::Cpu, precision: if mac_low { "bfloat16, denoising float16" } else if half { "bfloat16" } else { "float32" }.into(),
        device_name: gpu::device_name(dev), current: None, loaded: None, pending: VecDeque::new(), quit: false, cancelled: HashSet::new(),
        started: false, bpp: HashMap::new(),
    };
    let free_gb = gpu::free_memory(dev).map(|f| (f / gpu::GIB * 100.0).round() / 100.0);
    eprintln!("n2v_train {}: {}, {}", env!("CARGO_PKG_VERSION"), st.device_name, st.precision);
    out.send(json!({"msg": "ready", "device": st.device_name, "gpu": gpu::gpu_kind(dev), "precision": st.precision,
                    "free_gb": free_gb, "version": env!("CARGO_PKG_VERSION"), "protocol": PROTOCOL}));
    loop {
        let input = match st.pending.pop_front() {
            Some(i) => i,
            // The GPU memory denoising keeps goes back to the driver once nothing has come for a moment, so a
            // run of frames reuses it and the viewer gets it back between them.
            None => match rx.recv_timeout(IDLE) {
                Ok(i) => i,
                Err(RecvTimeoutError::Timeout) => {
                    gpu::release_cache(st.dev);
                    rx.recv().unwrap_or(Input::End)
                }
                Err(RecvTimeoutError::Disconnected) => Input::End,
            },
        };
        match input {
            Input::End => break,
            Input::Bad(e) => out.error(e),
            Input::Cmd(c) => {
                if c.name() == "quit" { break; }
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle(&mut st, &mut out, &c, &rx)));
                let id = c.v.get("id").filter(|_| c.name() == "denoise");
                match r {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => out.error_for(id, e),
                    Err(e) => out.error_for(id, format!("{}: {}", c.name(), gpu::panic_text(&*e))),
                }
            }
        }
        if st.quit { break; }
    }
    eprintln!("n2v_train: quit");
}
