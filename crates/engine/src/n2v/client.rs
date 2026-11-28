//! One running trainer: starts the `n2v_train` program, sends it commands, and keeps what it
//! reports in a [`State`] that the window reads each frame. A thread reads the program's
//! messages; the waits below (`denoise`, `save`, `load`) block only the thread that calls them.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value as Json, json};

use super::{Settings, Trainer};

/// An image sent to the trainer.
pub struct Frame<'a> {
    pub w: usize,
    pub h: usize,
    /// Pixel size in nm.
    pub nm: Option<f64>,
    pub data: &'a [f32],
}

/// A denoised image, or part of one, from the trainer.
#[derive(Clone, Debug)]
pub struct Image {
    pub step: u32,
    /// The last image of a run, or a reply to `denoise`.
    pub done: bool,
    /// Where it sits in the frame: [x0, y0, w, h].
    pub region: [usize; 4],
    pub data: Arc<Vec<f32>>,
    /// The number of the `denoise` request it answers.
    pub id: Option<u64>,
}

/// What a training run starts from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum From {
    Scratch,
    /// The weights the trainer has now: Continue.
    Current,
    /// The model last loaded.
    Model,
}

/// What the trainer has said.
#[derive(Clone, Debug, Default)]
pub struct State {
    pub device: Option<String>,
    pub precision: Option<String>,
    pub free_gb: Option<f64>,
    pub training: bool,
    /// Steps of this run, and how far it is.
    pub steps: u32,
    pub step: u32,
    /// Steps from earlier runs this one continues, so the plot carries on.
    pub offset: u32,
    pub ms: Option<f64>,
    /// (step, loss), the steps counted across continued runs.
    pub losses: Vec<(u32, f32)>,
    pub heldout: Vec<(u32, f32)>,
    /// DecoNoising widths in nm: along the scan line and across it.
    pub widths: Option<[f64; 2]>,
    pub image: Option<Image>,
    /// Goes up with every image.
    pub images: u64,
    pub notes: Vec<String>,
    pub error: Option<String>,
    /// The last error that answered a `denoise` request: its number and the text.
    denoise_error: Option<(u64, String)>,
    /// The last run ended: (steps done, stopped by the user).
    pub finished: Option<(u32, bool)>,
    /// The header of the model last loaded.
    pub model: Option<Json>,
    saved: Option<Result<Option<Vec<u8>>, String>>,
    loaded: Option<Result<Json, String>>,
    /// The program has gone.
    pub ended: bool,
    started_at: Option<Instant>,
}

impl State {
    /// Seconds left, from the time per step so far.
    pub fn seconds_left(&self) -> Option<f64> {
        let t = self.started_at?.elapsed().as_secs_f64();
        (self.training && self.step >= 5).then(|| t / self.step as f64 * (self.steps - self.step.min(self.steps)) as f64)
    }
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

pub struct Session {
    shared: Arc<Shared>,
    /// Numbers `denoise` requests, so a reply that comes late, after its request was given up, is never
    /// taken as the answer to the next one.
    next_id: std::sync::atomic::AtomicU64,
    out: Mutex<Box<dyn Write + Send>>,
    child: Option<Mutex<Child>>,
    _reader: std::thread::JoinHandle<()>,
}

/// The longest the window waits for a reply to `save` or `load`.
const REPLY: Duration = Duration::from_secs(60);

impl Session {
    /// Start the trainer, with no console window. `wake` is called after each message.
    pub fn start(t: &Trainer, wake: impl Fn() + Send + 'static) -> Result<Session, String> {
        let mut cmd = Command::new(&t.program);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        // The trainer finds libtorch's libraries through the system's library path, which
        // differs by system.
        if let Some(libs) = &t.libs {
            let var = if cfg!(windows) { "PATH" } else if cfg!(target_os = "macos") { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
            let mut paths = vec![libs.clone()];
            if let Some(p) = std::env::var_os(var) {
                paths.extend(std::env::split_paths(&p));
            }
            if let Ok(p) = std::env::join_paths(paths) {
                cmd.env(var, p);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| format!("Can't start the trainer: {e}"))?;
        let input = child.stdin.take().ok_or("no input to the trainer")?;
        let output = child.stdout.take().ok_or("no output from the trainer")?;
        let mut s = Session::connect(Box::new(output), Box::new(input), wake);
        s.child = Some(Mutex::new(child));
        Ok(s)
    }

    /// A session on any pair of streams: the tests use a stand-in trainer.
    pub fn connect(input: Box<dyn Read + Send>, output: Box<dyn Write + Send>, wake: impl Fn() + Send + 'static) -> Session {
        let shared = Arc::new(Shared { state: Mutex::new(State::default()), changed: Condvar::new() });
        let sh = shared.clone();
        let reader = std::thread::Builder::new()
            .name("n2v reader".into())
            .spawn(move || {
                let mut r = BufReader::new(input);
                loop {
                    let msg = read_message(&mut r);
                    let mut st = sh.state.lock().unwrap();
                    match msg {
                        Ok(Some((m, bytes))) => take(&mut st, &m, bytes),
                        Ok(None) | Err(_) => {
                            if let Err(e) = msg {
                                st.error = Some(e);
                            } else if st.training {
                                st.error = Some("The trainer stopped unexpectedly".into());
                            }
                            st.ended = true;
                            st.training = false;
                        }
                    }
                    let ended = st.ended;
                    drop(st);
                    sh.changed.notify_all();
                    wake();
                    if ended {
                        break;
                    }
                }
            })
            .expect("thread");
        Session { shared, next_id: std::sync::atomic::AtomicU64::new(1), out: Mutex::new(output), child: None, _reader: reader }
    }

    /// A copy of what the trainer has said.
    pub fn state(&self) -> State {
        self.shared.state.lock().unwrap().clone()
    }
    /// Look at the state without copying it.
    pub fn with_state<T>(&self, f: impl FnOnce(&State) -> T) -> T {
        f(&self.shared.state.lock().unwrap())
    }

    fn send(&self, msg: Json, data: &[&[u8]]) -> Result<(), String> {
        let mut out = self.out.lock().unwrap();
        let mut line = msg.to_string();
        line.push('\n');
        let r = out.write_all(line.as_bytes()).and_then(|_| data.iter().try_for_each(|d| out.write_all(d))).and_then(|_| out.flush());
        r.map_err(|e| {
            let e = format!("The trainer isn't answering: {e}");
            self.shared.state.lock().unwrap().error = Some(e.clone());
            e
        })
    }

    /// Start training. `show` is the frame the live image is of, `region` the part of it to
    /// update ([x0, y0, w, h]), or None for all of it.
    pub fn train(&self, settings: &Settings, frames: &[Frame], show: usize, region: Option<[usize; 4]>, from: From, source: &str) -> Result<(), String> {
        {
            let mut st = self.shared.state.lock().unwrap();
            if from == From::Current {
                st.offset += st.finished.map_or(st.step, |f| f.0);
            } else {
                st.offset = 0;
                st.losses.clear();
                st.heldout.clear();
                st.widths = None;
            }
            st.training = true;
            st.step = 0;
            st.steps = settings.steps;
            st.finished = None;
            st.error = None;
            st.notes.clear();
            st.started_at = None;
        }
        let total: usize = frames.iter().map(|f| f.w * f.h * 4).sum();
        let msg = json!({
            "cmd": "train",
            "settings": settings,
            "frames": frames.iter().map(|f| json!({"h": f.h, "w": f.w, "nm": f.nm})).collect::<Vec<_>>(),
            "show": show,
            "region": region,
            "from": match from { From::Scratch => "none", From::Current => "current", From::Model => "model" },
            "source": source,
            "version": env!("CARGO_PKG_VERSION"),
            "bytes": total,
        });
        let data: Vec<&[u8]> = frames.iter().map(|f| bytemuck::cast_slice(f.data)).collect();
        self.send(msg, &data)
    }

    pub fn stop(&self) -> Result<(), String> {
        self.send(json!({"cmd": "stop"}), &[])
    }

    /// The part of the live image to update from now on.
    pub fn set_region(&self, region: Option<[usize; 4]>) -> Result<(), String> {
        self.send(json!({"cmd": "region", "region": region}), &[])
    }

    /// Denoise one image with the trainer's current weights, waiting for the result. `stop` is
    /// asked every 20 ms; when it says so the wait ends (the trainer finishes on its own).
    pub fn denoise(&self, f: &Frame, output: Option<&str>, average_flips: Option<bool>, stop: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        let id = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.shared.state.lock().unwrap().error = None;
        let mut msg = json!({"cmd": "denoise", "id": id, "h": f.h, "w": f.w, "nm": f.nm, "bytes": f.w * f.h * 4});
        if let Some(o) = output {
            msg["output"] = json!(o);
        }
        if let Some(a) = average_flips {
            msg["average_flips"] = json!(a);
        }
        self.send(msg, &[bytemuck::cast_slice(f.data)])?;
        let mut st = self.shared.state.lock().unwrap();
        loop {
            if let Some(im) = st.image.as_ref().filter(|im| im.done && im.id == Some(id)) {
                if im.region == [0, 0, f.w, f.h] {
                    return Ok(im.data.to_vec());
                }
            }
            if let Some((_, e)) = st.denoise_error.as_ref().filter(|(i, _)| *i == id) {
                return Err(e.clone());
            }
            if let Some(e) = st.error.clone() {
                return Err(e);
            }
            if st.ended {
                return Err("The trainer has stopped".into());
            }
            if stop() {
                return Err("Stopped".into());
            }
            st = self.shared.changed.wait_timeout(st, Duration::from_millis(20)).unwrap().0;
        }
    }

    /// Save the model to `path`, or with None return the file's bytes.
    pub fn save(&self, path: Option<&Path>) -> Result<Option<Vec<u8>>, String> {
        self.shared.state.lock().unwrap().saved = None;
        self.send(json!({"cmd": "save", "path": path.map(|p| p.to_string_lossy().into_owned())}), &[])?;
        self.wait(|st| st.saved.take())
    }

    /// Load a model from a file or from its bytes; returns its header.
    pub fn load(&self, from: Result<&Path, &[u8]>) -> Result<Json, String> {
        self.shared.state.lock().unwrap().loaded = None;
        match from {
            Ok(path) => self.send(json!({"cmd": "load", "path": path.to_string_lossy()}), &[])?,
            Err(bytes) => self.send(json!({"cmd": "load", "path": null, "bytes": bytes.len()}), &[bytes])?,
        }
        self.wait(|st| st.loaded.take())
    }

    fn wait<T>(&self, mut got: impl FnMut(&mut State) -> Option<Result<T, String>>) -> Result<T, String> {
        let t0 = Instant::now();
        let mut st = self.shared.state.lock().unwrap();
        loop {
            if let Some(r) = got(&mut st) {
                return r;
            }
            if st.ended {
                return Err(st.error.clone().unwrap_or_else(|| "The trainer has stopped".into()));
            }
            if t0.elapsed() > REPLY {
                return Err("The trainer didn't answer".into());
            }
            st = self.shared.changed.wait_timeout(st, Duration::from_millis(50)).unwrap().0;
        }
    }

    /// End the program at once, freeing the card's memory.
    pub fn kill(&self) {
        if let Some(c) = &self.child {
            let _ = c.lock().unwrap().kill();
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.send(json!({"cmd": "quit"}), &[]);
        if let Some(c) = &self.child {
            let mut c = c.lock().unwrap();
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_millis(500) {
                if c.try_wait().ok().flatten().is_some() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            let _ = c.kill();
        }
    }
}

/// One message: its JSON line and the bytes after it. None at the end of the stream.
fn read_message(r: &mut impl BufRead) -> Result<Option<(Json, Vec<u8>)>, String> {
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line).map_err(|e| format!("Reading the trainer: {e}"))? == 0 {
            return Ok(None);
        }
        if !line.trim().is_empty() {
            break;
        }
    }
    let m: Json = serde_json::from_str(line.trim()).map_err(|e| format!("The trainer said something unreadable: {e}"))?;
    let n = m["bytes"].as_u64().unwrap_or(0) as usize;
    let mut bytes = vec![0u8; n];
    r.read_exact(&mut bytes).map_err(|e| format!("Reading the trainer: {e}"))?;
    Ok(Some((m, bytes)))
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn num(m: &Json, k: &str) -> u32 {
    m[k].as_u64().unwrap_or(0) as u32
}

/// Fold one message into the state.
fn take(st: &mut State, m: &Json, bytes: Vec<u8>) {
    let text = |k: &str| m[k].as_str().unwrap_or("").to_string();
    match m["msg"].as_str().unwrap_or("") {
        "ready" => {
            st.device = Some(text("device"));
            st.precision = m["precision"].as_str().map(str::to_string);
            st.free_gb = m["free_gb"].as_f64();
        }
        "started" => {
            st.steps = num(m, "steps");
            st.started_at = Some(Instant::now());
        }
        "step" => {
            st.step = num(m, "step");
            st.ms = m["ms"].as_f64();
            if let Some(l) = m["loss"].as_f64() {
                st.losses.push((st.offset + st.step, l as f32));
            }
        }
        "heldout" => {
            if let Some(l) = m["loss"].as_f64() {
                st.heldout.push((st.offset + num(m, "step"), l as f32));
            }
            st.widths = m["widths"].as_array().filter(|a| a.len() == 2).and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?]));
        }
        "image" => {
            let r: Vec<usize> = m["region"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect()).unwrap_or_default();
            let data = floats(&bytes);
            if r.len() == 4 && r[2] * r[3] == data.len() {
                st.image = Some(Image { step: num(m, "step"), done: m["final"].as_bool().unwrap_or(false), region: [r[0], r[1], r[2], r[3]], data: Arc::new(data), id: m["id"].as_u64() });
                st.images += 1;
            } else {
                st.error = Some("The trainer sent an image of the wrong size".into());
            }
        }
        "done" => {
            st.training = false;
            st.finished = Some((num(m, "steps"), m["stopped"].as_bool().unwrap_or(false)));
        }
        "saved" => st.saved = Some(Ok(m["path"].is_null().then_some(bytes))),
        "model" => {
            st.model = Some(m["meta"].clone());
            st.loaded = Some(Ok(m["meta"].clone()));
        }
        "note" => st.notes.push(text("text")),
        // A denoise request's error answers that request only.
        "error" if m["id"].is_u64() => st.denoise_error = Some((m["id"].as_u64().unwrap_or(0), text("text"))),
        "error" => {
            let e = text("text");
            if st.saved.is_none() {
                st.saved = Some(Err(e.clone()));
            }
            if st.loaded.is_none() {
                st.loaded = Some(Err(e.clone()));
            }
            st.error = Some(e);
            st.training = false;
        }
        _ => {}
    }
}
