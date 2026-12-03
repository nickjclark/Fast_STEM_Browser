//! One running trainer: starts the `n2v_train` program, sends it commands, and keeps what it
//! reports in a [`State`] that the window reads each frame. A thread reads the program's
//! messages; the waits below (`denoise`, `save`, `load`) block only the thread that calls them.

use std::collections::VecDeque;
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
    /// While training: which of the frames trained on it is of.
    pub show: Option<usize>,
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
    /// Seconds a step has taken on average in this run, from its first step: not the setting up
    /// before it, which counted for so much in a short run that its figure replaced a long one's.
    pub per_step: Option<f64>,
    /// The settings this run was started with: the user can change them while it runs.
    pub ran_with: Option<Settings>,
    /// When the run's first step was reported, and its number.
    first_step: Option<(Instant, u32)>,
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
    /// Goes up as each run ends.
    pub runs: u32,
    /// The header of the model last loaded.
    pub model: Option<Json>,
    saved: Option<Result<Option<Vec<u8>>, String>>,
    loaded: Option<Result<Json, String>>,
    /// The program has gone.
    pub ended: bool,
    started_at: Option<Instant>,
    /// The last lines the program wrote to its error output, and how it ended: shown when it stops
    /// unexpectedly.
    log: VecDeque<String>,
    exit: Option<String>,
}

/// The version of the messages this viewer speaks, which the trainer sends in `ready`: kept in step
/// with the trainer's `PROTOCOL`. A trainer from before (none sent) or after is refused, as its
/// replies would never be taken.
const PROTOCOL: u64 = 3;
const OTHER_TRAINER: &str = "The Noise2Void trainer (n2v_train) is from another version of the viewer: use the one that came with this one";

/// Lines of the trainer's error output kept.
const LOG_LINES: usize = 40;
const UNEXPECTED: &str = "The trainer stopped unexpectedly";

impl State {
    /// Seconds left, from the time per step so far.
    pub fn seconds_left(&self) -> Option<f64> {
        let t = self.started_at?.elapsed().as_secs_f64();
        (self.training && self.step >= 5).then(|| t / self.step as f64 * (self.steps - self.step.min(self.steps)) as f64)
    }

    /// Why the program stopped, from its error output since the last command and its exit code: a
    /// crash's message (on the line after "panicked"), else the last error, else the last line.
    fn unexpected(&self) -> String {
        let lines: Vec<&str> = self.log.iter().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
        let said = match lines.iter().rposition(|l| l.contains("panicked")) {
            Some(i) => Some(lines[i..].iter().take(2).copied().collect::<Vec<_>>().join(" ")),
            None => lines.iter().rev().find(|l| l.to_lowercase().contains("error")).or(lines.last()).map(|l| l.to_string()),
        };
        match (said, &self.exit) {
            (Some(l), Some(x)) => format!("{UNEXPECTED} ({x}): {l}"),
            (Some(l), None) => format!("{UNEXPECTED}: {l}"),
            (None, Some(x)) => format!("{UNEXPECTED} ({x})"),
            (None, None) => UNEXPECTED.into(),
        }
    }
}

/// What an exit code means, for the ones that say more than a number.
fn exit_text(code: i32) -> String {
    match code as u32 {
        0xC000_0135 => "a library it needs is missing".into(),
        0xC000_0139 | 0xC000_007B => "a library it needs is the wrong version".into(),
        0xC000_0005 => "it crashed".into(),
        0xC000_0409 => "it crashed (stack overrun)".into(),
        _ if code < 0 || code > 255 => format!("exit code {:#X}", code as u32),
        _ => format!("exit code {code}"),
    }
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    /// The program, to end at once if it is refused (another version).
    child: Mutex<Option<Arc<Mutex<Child>>>>,
}

pub struct Session {
    shared: Arc<Shared>,
    /// Numbers `denoise` requests, so a reply that comes late, after its request was given up, is never
    /// taken as the answer to the next one.
    next_id: std::sync::atomic::AtomicU64,
    out: Mutex<Box<dyn Write + Send>>,
    child: Option<Arc<Mutex<Child>>>,
    _reader: std::thread::JoinHandle<()>,
}

/// The longest the window waits for a reply to `save` or `load`.
const REPLY: Duration = Duration::from_secs(60);

impl Session {
    /// Start the trainer, with no console window. `wake` is called after each message.
    pub fn start(t: &Trainer, wake: impl Fn() + Send + Sync + 'static) -> Result<Session, String> {
        let mut cmd = Command::new(&t.program);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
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
        // With the threads limited, libtorch is told the same number and the trainer runs below normal priority.
        let limited = crate::lanes::limited();
        if let Some(n) = limited {
            cmd.env("OMP_NUM_THREADS", n.to_string());
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
            cmd.creation_flags(CREATE_NO_WINDOW | if limited.is_some() { BELOW_NORMAL_PRIORITY_CLASS } else { 0 });
        }
        let mut child = cmd.spawn().map_err(|e| format!("Can't start the trainer: {e}"))?;
        let input = child.stdin.take().ok_or("no input to the trainer")?;
        let output = child.stdout.take().ok_or("no output from the trainer")?;
        let errors = child.stderr.take();
        let wake = Arc::new(wake);
        let w = wake.clone();
        let mut s = Session::connect(Box::new(output), Box::new(input), move || w());
        let child = Arc::new(Mutex::new(child));
        s.child = Some(child.clone());
        *s.shared.child.lock().unwrap() = Some(child.clone());
        // Its error output: the last lines are kept, then how it ended.
        if let Some(e) = errors {
            let sh = s.shared.clone();
            let _ = std::thread::Builder::new().name("n2v log".into()).spawn(move || {
                for line in BufReader::new(e).lines().map_while(Result::ok) {
                    let mut st = sh.state.lock().unwrap();
                    if st.log.len() == LOG_LINES {
                        st.log.pop_front();
                    }
                    st.log.push_back(line);
                }
                // Its error output closes as it ends: wait a moment for the exit code.
                let mut code = None;
                for _ in 0..50 {
                    if let Ok(Some(x)) = child.lock().unwrap().try_wait() {
                        code = x.code();
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                let mut st = sh.state.lock().unwrap();
                st.exit = code.filter(|&c| c != 0).map(exit_text);
                if st.error.as_deref().is_some_and(|e| e.starts_with(UNEXPECTED)) {
                    st.error = Some(st.unexpected());
                }
                drop(st);
                sh.changed.notify_all();
                wake();
            });
        }
        Ok(s)
    }

    /// A session on any pair of streams: the tests use a stand-in trainer.
    pub fn connect(input: Box<dyn Read + Send>, output: Box<dyn Write + Send>, wake: impl Fn() + Send + 'static) -> Session {
        let shared = Arc::new(Shared { state: Mutex::new(State::default()), changed: Condvar::new(), child: Mutex::new(None) });
        let sh = shared.clone();
        let reader = std::thread::Builder::new()
            .name("n2v reader".into())
            .spawn(move || {
                let mut r = BufReader::new(input);
                loop {
                    let mut pixels = None;
                    // An image's pixels are read straight into numbers, before the state is
                    // locked: turned into numbers inside, a 16k picture held the window up.
                    let msg = read_message(&mut r, &mut pixels);
                    let mut st = sh.state.lock().unwrap();
                    match msg {
                        Ok(Some((m, bytes))) => take(&mut st, &m, bytes, pixels),
                        Ok(None) | Err(_) => {
                            st.error = Some(match msg {
                                Err(e) => e,
                                _ => st.unexpected(),
                            });
                            st.ended = true;
                            st.training = false;
                        }
                    }
                    let ended = st.ended;
                    drop(st);
                    if ended {
                        // Refused, or gone: it does nothing more (a refused one would carry on
                        // with what was sent before it said its version, with nobody reading).
                        if let Some(c) = sh.child.lock().unwrap().as_ref() {
                            let _ = c.lock().unwrap().kill();
                        }
                    }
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
            st.log.clear();
            st.notes.clear();
            st.started_at = None;
            st.first_step = None;
            st.per_step = None;
            st.ran_with = Some(settings.clone());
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

    /// Train and wait for the run to end, for work done in the background (Noise2Void's queue).
    /// `stop` is asked every 50 ms; once it says so the run is stopped, keeping what it learnt.
    /// Gives the steps done and whether it was stopped, or why it couldn't run.
    #[allow(clippy::too_many_arguments)]
    pub fn train_to_end(&self, settings: &Settings, frames: &[Frame], show: usize, from: From, source: &str, stop: &dyn Fn() -> bool) -> Result<(u32, bool), String> {
        let runs = self.with_state(|st| st.runs);
        self.train(settings, frames, show, None, from, source)?;
        let mut asked: Option<Instant> = None;
        let mut st = self.shared.state.lock().unwrap();
        loop {
            if st.runs != runs {
                if let Some(f) = st.finished {
                    return Ok(f);
                }
            }
            if st.ended {
                return Err(st.error.clone().unwrap_or_else(|| "The trainer has stopped".into()));
            }
            // Refused before it started: no run ends.
            if !st.training && st.runs == runs {
                return Err(st.error.clone().unwrap_or_else(|| "The run didn't start".into()));
            }
            if stop() {
                match asked {
                    None => {
                        drop(st);
                        let _ = self.stop();
                        asked = Some(Instant::now());
                        st = self.shared.state.lock().unwrap();
                        continue;
                    }
                    // A trainer that doesn't answer Stop is ended.
                    Some(t) if t.elapsed() > REPLY => {
                        drop(st);
                        self.kill();
                        return Err("The trainer didn't stop".into());
                    }
                    _ => {}
                }
            }
            st = self.shared.changed.wait_timeout(st, Duration::from_millis(50)).unwrap().0;
        }
    }

    pub fn stop(&self) -> Result<(), String> {
        self.send(json!({"cmd": "stop"}), &[])
    }

    /// The part of the live image to update from now on, and with `show` the frame it is of (by
    /// its place among the frames being trained on).
    pub fn set_region(&self, region: Option<[usize; 4]>, show: Option<usize>) -> Result<(), String> {
        let mut m = json!({"cmd": "region", "region": region});
        if let Some(n) = show {
            m["show"] = json!(n);
        }
        self.send(m, &[])
    }

    /// Denoise one image with the trainer's current weights, waiting for the result. `stop` is
    /// asked every 20 ms; when it says so the wait ends and the trainer is told to stop that image.
    pub fn denoise(&self, f: &Frame, output: Option<&str>, average_flips: Option<bool>, stop: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        let id = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut st = self.shared.state.lock().unwrap();
            st.error = None;
            st.log.clear();
        }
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
                    // Copied after the state is let go.
                    let data = im.data.clone();
                    drop(st);
                    return Ok(Arc::try_unwrap(data).unwrap_or_else(|a| a.as_ref().clone()));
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
                drop(st);
                // Best effort: the trainer drops what it was doing and stays, holding its model.
                let _ = self.send(json!({"cmd": "cancel", "id": id}), &[]);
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

/// One message: its JSON line and the bytes after it. None at the end of the stream. An image's
/// pixels go into `pixels` as numbers instead, read straight into them (they were read as bytes
/// and then copied, 64 MB at 4096 px).
fn read_message(r: &mut impl BufRead, pixels: &mut Option<Vec<f32>>) -> Result<Option<(Json, Vec<u8>)>, String> {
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
    if cfg!(target_endian = "little") && m["msg"].as_str() == Some("image") && n % 4 == 0 {
        // The trainer writes little-endian floats, as these are held.
        let mut v = vec![0f32; n / 4];
        r.read_exact(bytemuck::cast_slice_mut(&mut v)).map_err(|e| format!("Reading the trainer: {e}"))?;
        *pixels = Some(v);
        return Ok(Some((m, Vec::new())));
    }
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

/// The time a step takes, from the steps reported since the first (at `now`, the latest).
fn step_time(st: &mut State, now: Instant) {
    match st.first_step {
        None if st.step > 0 => st.first_step = Some((now, st.step)),
        Some((t1, s1)) if st.step > s1 => st.per_step = Some(now.duration_since(t1).as_secs_f64() / (st.step - s1) as f64),
        _ => {}
    }
}

/// Fold one message into the state.
fn take(st: &mut State, m: &Json, bytes: Vec<u8>, pixels: Option<Vec<f32>>) {
    let text = |k: &str| m[k].as_str().unwrap_or("").to_string();
    match m["msg"].as_str().unwrap_or("") {
        "ready" if m["protocol"].as_u64() != Some(PROTOCOL) => {
            st.error = Some(OTHER_TRAINER.into());
            st.ended = true;
            st.training = false;
        }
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
            step_time(st, Instant::now());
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
            let data = pixels.unwrap_or_else(|| floats(&bytes));
            if r.len() == 4 && r[2] * r[3] == data.len() {
                st.image = Some(Image { step: num(m, "step"), done: m["final"].as_bool().unwrap_or(false), region: [r[0], r[1], r[2], r[3]], data: Arc::new(data), id: m["id"].as_u64(), show: m["show"].as_u64().map(|n| n as usize) });
                st.images += 1;
            } else {
                st.error = Some("The trainer sent an image of the wrong size".into());
            }
        }
        "done" => {
            st.training = false;
            st.runs += 1;
            st.finished = Some((num(m, "steps"), m["stopped"].as_bool().unwrap_or(false)));
        }
        "saved" => st.saved = Some(Ok(m["path"].is_null().then_some(bytes))),
        "model" => {
            st.model = Some(m["meta"].clone());
            st.loaded = Some(Ok(m["meta"].clone()));
        }
        "note" => st.notes.push(text("text")),
        // A denoise request's error answers that request only.
        // A denoise stopped on request: nobody waits for it by then.
        "stopped" if m["id"].is_u64() => st.denoise_error = Some((m["id"].as_u64().unwrap_or(0), "Stopped".into())),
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
            // A run that has started ends with `done`; errors during it (a bad region) don't end it.
            if st.started_at.is_none() {
                st.training = false;
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn the_time_a_step_takes_leaves_out_the_setting_up_before_the_first() {
        let mut st = State::default();
        let t0 = Instant::now();
        // The first step reported after a long set-up: no figure yet.
        st.step = 1;
        step_time(&mut st, t0 + Duration::from_secs(30));
        assert_eq!(st.per_step, None);
        // Ten more steps in 5 s: half a second each, the 30 s set-up left out.
        st.step = 11;
        step_time(&mut st, t0 + Duration::from_secs(35));
        assert!((st.per_step.unwrap() - 0.5).abs() < 1e-9);
    }
}