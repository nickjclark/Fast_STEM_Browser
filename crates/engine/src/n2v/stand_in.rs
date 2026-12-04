//! A stand-in trainer that speaks the trainer's messages (`crates/n2v_train/README.md`,
//! "Messages") on a thread, so tests of the viewer's Noise2Void parts need neither libtorch nor a
//! graphics card. It "denoises" by halving the image (or multiplying it by the loaded model's `stand_in_gain`), and keeps a log of the commands it was sent.

use std::io::{BufRead, BufReader, Read, Write};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use serde_json::{Value as Json, json};

use super::client::Session;

/// The commands a stand-in was sent, in order: each command's line, without its pixels.
pub type Log = Arc<Mutex<Vec<Json>>>;

fn send(out: &mut impl Write, m: Json, data: &[f32]) {
    let mut m = m;
    if !data.is_empty() {
        m["bytes"] = json!(data.len() * 4);
    }
    let mut line = m.to_string();
    line.push('\n');
    let _ = out.write_all(line.as_bytes());
    for v in data {
        let _ = out.write_all(&v.to_le_bytes());
    }
    let _ = out.flush();
}

fn read(r: &mut impl BufRead) -> Option<(Json, Vec<u8>)> {
    let mut line = String::new();
    if r.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let m: Json = serde_json::from_str(line.trim()).ok()?;
    let mut b = vec![0u8; m["bytes"].as_u64().unwrap_or(0) as usize];
    r.read_exact(&mut b).ok()?;
    Some((m, b))
}

fn scaled(b: &[u8], gain: f32) -> Vec<f32> {
    b.chunks_exact(4).map(|c| gain * f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn halve(b: &[u8]) -> Vec<f32> {
    scaled(b, 0.5)
}

/// A model file as the trainer writes one, with only its header: `__metadata__`, key `n2v`.
pub fn model_file(meta: &Json) -> Vec<u8> {
    let head = json!({"__metadata__": {"n2v": meta.to_string()}}).to_string();
    let mut b = (head.len() as u64).to_le_bytes().to_vec();
    b.extend_from_slice(head.as_bytes());
    b
}

/// The stand-in on threads: commands come in on `input`, messages go out on `out`. Each step
/// takes `step_ms`.
pub fn run(input: impl Read + Send + 'static, mut out: impl Write + Send + 'static, step_ms: u64, log: Log) {
    let (tx, rx) = mpsc::channel::<(Json, Vec<u8>)>();
    std::thread::spawn(move || {
        let mut r = BufReader::new(input);
        while let Some(m) = read(&mut r) {
            if tx.send(m).is_err() {
                break;
            }
        }
    });
    std::thread::spawn(move || {
        send(&mut out, json!({"msg": "ready", "device": "Stand-in", "precision": "f32", "free_gb": 1.0, "protocol": 3}), &[]);
        let mut model: Option<Vec<u8>> = None;
        // What the loaded model multiplies by: its header's `stand_in_gain`, 0.5 without one.
        let mut gain = 0.5f32;
        let mut cancelled: HashSet<u64> = HashSet::new();
        let mut pending: VecDeque<(Json, Vec<u8>)> = VecDeque::new();
        loop {
            let Some((m, b)) = pending.pop_front().or_else(|| rx.recv().ok()) else { return };
            log.lock().unwrap().push(m.clone());
            match m["cmd"].as_str().unwrap_or("") {
                "train" => {
                    let steps = m["settings"]["steps"].as_u64().unwrap_or(0) as u32;
                    // Refused before it starts, as the real trainer refuses bad settings.
                    if steps == 0 {
                        send(&mut out, json!({"msg": "error", "text": "settings: steps must be at least 1"}), &[]);
                        continue;
                    }
                    let show = m["show"].as_u64().unwrap_or(0) as usize;
                    let size = |i: usize| m["frames"][i]["w"].as_u64().unwrap_or(0) as usize * m["frames"][i]["h"].as_u64().unwrap_or(0) as usize;
                    let (w, h) = (m["frames"][show]["w"].as_u64().unwrap_or(0) as usize, m["frames"][show]["h"].as_u64().unwrap_or(0) as usize);
                    let start = (0..show).map(|i| size(i) * 4).sum::<usize>();
                    let shown = halve(&b[start..start + w * h * 4]);
                    send(&mut out, json!({"msg": "started", "steps": steps, "part": 16, "held_out": true}), &[]);
                    let mut stopped = false;
                    let mut done = 0;
                    for s in 1..=steps {
                        std::thread::sleep(Duration::from_millis(step_ms));
                        send(&mut out, json!({"msg": "step", "step": s, "loss": 1.0 / s as f64, "lr": 1e-4, "ms": step_ms}), &[]);
                        done = s;
                        if s % 5 == 0 {
                            send(&mut out, json!({"msg": "heldout", "step": s, "loss": 2.0 / s as f64, "widths": null}), &[]);
                            send(&mut out, json!({"msg": "image", "step": s, "final": false, "region": [0, 0, w, h]}), &shown);
                        }
                        if let Ok(c) = rx.try_recv() {
                            if c.0["cmd"] == "stop" {
                                log.lock().unwrap().push(c.0.clone());
                                stopped = true;
                                break;
                            }
                            // The run carries on after an error, as the real trainer does for a bad region.
                            if c.0["cmd"] == "region" {
                                send(&mut out, json!({"msg": "error", "text": "region: outside the image"}), &[]);
                                continue;
                            }
                            pending.push_back(c);
                        }
                    }
                    send(&mut out, json!({"msg": "image", "step": done, "final": true, "region": [0, 0, w, h]}), &shown);
                    send(&mut out, json!({"msg": "done", "steps": done, "stopped": stopped}), &[]);
                    let meta = json!({"settings": m["settings"], "steps_done": done, "source": m["source"], "nm": m["frames"][0]["nm"]});
                    model = Some(model_file(&meta));
                    gain = 0.5;
                }
                "denoise" => {
                    let (w, h) = (m["w"].as_u64().unwrap_or(0), m["h"].as_u64().unwrap_or(0));
                    if model.is_none() {
                        send(&mut out, json!({"msg": "error", "text": "no model", "id": m["id"]}), &[]);
                    } else {
                        let img = scaled(&b, gain);
                        let id = m["id"].as_u64();
                        // A slow image: one the viewer gives up on before its reply comes (it waits to be cancelled, for a minute at most). The wait is
                        // in slices, between which a `cancel` for it is looked for as the trainer does between passes.
                        let slices = if img.first().is_some_and(|v| *v < 0.0) { 6000 } else { 1 };
                        let mut stopped = false;
                        for _ in 0..slices {
                            while let Ok(c) = rx.try_recv() {
                                if c.0["cmd"] == "cancel" {
                                    log.lock().unwrap().push(c.0.clone());
                                    if let Some(n) = c.0["id"].as_u64() { cancelled.insert(n); }
                                } else {
                                    pending.push_back(c);
                                }
                            }
                            if id.is_some_and(|n| cancelled.contains(&n)) {
                                stopped = true;
                                break;
                            }
                            if slices > 1 { std::thread::sleep(Duration::from_millis(10)); }
                        }
                        if let Some(n) = id { cancelled.retain(|c| *c > n); }
                        if stopped {
                            send(&mut out, json!({"msg": "stopped", "id": m["id"]}), &[]);
                            continue;
                        }
                        send(&mut out, json!({"msg": "image", "step": 0, "final": true, "region": [0, 0, w, h], "id": m["id"]}), &img);
                    }
                }
                "save" => {
                    let bytes = model.clone().unwrap_or_default();
                    let mut line = json!({"msg": "saved", "path": null, "bytes": bytes.len()}).to_string();
                    line.push('\n');
                    let _ = out.write_all(line.as_bytes());
                    let _ = out.write_all(&bytes);
                    let _ = out.flush();
                }
                "load" => {
                    if b.is_empty() {
                        send(&mut out, json!({"msg": "error", "text": "empty model"}), &[]);
                    } else {
                        let meta = super::model_meta(&b).unwrap_or_else(|| json!({"settings": {"deco": false}, "steps_done": 7}));
                        gain = meta["stand_in_gain"].as_f64().map_or(0.5, |g| g as f32);
                        model = Some(b);
                        send(&mut out, json!({"msg": "model", "meta": meta}), &[]);
                    }
                }
                // Before its denoise is begun: noted, and the denoise is stopped at once.
                "cancel" => { if let Some(n) = m["id"].as_u64() { cancelled.insert(n); } }
                "quit" => return,
                _ => {}
            }
        }
    });
}

/// A session with a new stand-in, and its log.
pub fn session(step_ms: u64) -> (Session, Log) {
    let log: Log = Default::default();
    (logging(step_ms, log.clone()), log)
}

/// A session with a new stand-in that adds the commands it is sent to `log`.
pub fn logging(step_ms: u64, log: Log) -> Session {
    let (to_trainer_r, to_trainer_w) = std::io::pipe().expect("a pipe");
    let (from_trainer_r, from_trainer_w) = std::io::pipe().expect("a pipe");
    run(to_trainer_r, from_trainer_w, step_ms, log);
    Session::connect(Box::new(from_trainer_r), Box::new(to_trainer_w), || {})
}

/// The commands in a log, by name.
pub fn commands(log: &Log) -> Vec<String> {
    log.lock().unwrap().iter().map(|m| m["cmd"].as_str().unwrap_or("").to_string()).collect()
}
