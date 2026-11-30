//! The Noise2Void client against a stand-in trainer that speaks the same messages
//! (`crates/n2v_train/README.md` ("Messages")), so these tests need neither libtorch nor a graphics card. The stand-in
//! "denoises" by halving the image.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use browse_core::n2v::client::{Frame, From, Session};
use browse_core::n2v::{Preset, Settings, read_presets, write_presets};
use serde_json::{Value as Json, json};

fn send(out: &mut impl Write, m: Json, data: &[f32]) {
    let mut m = m;
    if !data.is_empty() {
        m["bytes"] = json!(data.len() * 4);
    }
    let mut line = m.to_string();
    line.push('\n');
    out.write_all(line.as_bytes()).unwrap();
    for v in data {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
    out.flush().unwrap();
}

fn read(r: &mut impl BufRead) -> Option<(Json, Vec<u8>)> {
    let mut line = String::new();
    if r.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let m: Json = serde_json::from_str(line.trim()).unwrap();
    let mut b = vec![0u8; m["bytes"].as_u64().unwrap_or(0) as usize];
    r.read_exact(&mut b).ok()?;
    Some((m, b))
}

fn halve(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| 0.5 * f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The stand-in trainer, on a thread: commands come in on `input`, messages go out on `output`.
/// Each step takes `step_ms`.
fn stand_in(input: impl Read + Send + 'static, mut out: impl Write + Send + 'static, step_ms: u64) {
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
        send(&mut out, json!({"msg": "ready", "device": "Stand-in", "precision": "f32", "free_gb": 1.0, "protocol": 2}), &[]);
        let mut model: Option<Vec<u8>> = None;
        let mut pending: Option<(Json, Vec<u8>)> = None;
        loop {
            let Some((m, b)) = pending.take().or_else(|| rx.recv().ok()) else { return };
            match m["cmd"].as_str().unwrap() {
                "train" => {
                    let steps = m["settings"]["steps"].as_u64().unwrap() as u32;
                    // Refused before it starts, as the real trainer refuses bad settings.
                    if steps == 0 {
                        send(&mut out, json!({"msg": "error", "text": "settings: steps must be at least 1"}), &[]);
                        continue;
                    }
                    let f = &m["frames"][m["show"].as_u64().unwrap() as usize];
                    let (w, h) = (f["w"].as_u64().unwrap() as usize, f["h"].as_u64().unwrap() as usize);
                    let start = (0..m["show"].as_u64().unwrap() as usize).map(|i| m["frames"][i]["w"].as_u64().unwrap() as usize * m["frames"][i]["h"].as_u64().unwrap() as usize * 4).sum::<usize>();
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
                                stopped = true;
                                break;
                            }
                            // The run carries on after an error, as the real trainer does for a bad region.
                            if c.0["cmd"] == "region" {
                                send(&mut out, json!({"msg": "error", "text": "region: outside the image"}), &[]);
                                continue;
                            }
                            pending = Some(c);
                        }
                    }
                    send(&mut out, json!({"msg": "image", "step": done, "final": true, "region": [0, 0, w, h]}), &shown);
                    send(&mut out, json!({"msg": "done", "steps": done, "stopped": stopped}), &[]);
                    model = Some(b"weights".to_vec());
                }
                "denoise" => {
                    let (w, h) = (m["w"].as_u64().unwrap(), m["h"].as_u64().unwrap());
                    if model.is_none() {
                        send(&mut out, json!({"msg": "error", "text": "no model", "id": m["id"]}), &[]);
                    } else {
                        let img = halve(&b);
                        // A slow image: one the viewer gives up on before its reply comes.
                        if img.first().is_some_and(|v| *v < 0.0) {
                            std::thread::sleep(Duration::from_millis(300));
                        }
                        send(&mut out, json!({"msg": "image", "step": 0, "final": true, "region": [0, 0, w, h], "id": m["id"]}), &img);
                    }
                }
                "save" => {
                    let bytes = model.clone().unwrap_or_default();
                    let mut line = json!({"msg": "saved", "path": null, "bytes": bytes.len()}).to_string();
                    line.push('\n');
                    out.write_all(line.as_bytes()).unwrap();
                    out.write_all(&bytes).unwrap();
                    out.flush().unwrap();
                }
                "load" => {
                    if b.is_empty() {
                        send(&mut out, json!({"msg": "error", "text": "empty model"}), &[]);
                    } else {
                        model = Some(b);
                        send(&mut out, json!({"msg": "model", "meta": {"settings": {"deco": false}, "steps_done": 7}}), &[]);
                    }
                }
                "quit" => return,
                _ => {}
            }
        }
    });
}

fn session(step_ms: u64) -> Session {
    let (to_trainer_r, to_trainer_w) = std::io::pipe().unwrap();
    let (from_trainer_r, from_trainer_w) = std::io::pipe().unwrap();
    stand_in(to_trainer_r, from_trainer_w, step_ms);
    Session::connect(Box::new(from_trainer_r), Box::new(to_trainer_w), || {})
}

fn wait_until(s: &Session, what: impl Fn(&browse_core::n2v::client::State) -> bool) {
    let t0 = std::time::Instant::now();
    while !s.with_state(&what) {
        assert!(t0.elapsed() < Duration::from_secs(10), "timed out: {:?}", s.state());
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn image(w: usize, h: usize) -> Vec<f32> {
    (0..w * h).map(|i| i as f32).collect()
}

#[test]
fn a_run_reports_progress_images_and_its_end() {
    let s = session(0);
    wait_until(&s, |st| st.device.is_some());
    assert_eq!(s.state().device.as_deref(), Some("Stand-in"));
    let (a, b) = (image(8, 6), vec![3.0f32; 8 * 6]);
    let frames = [Frame { w: 8, h: 6, nm: Some(0.02), data: &a }, Frame { w: 8, h: 6, nm: Some(0.02), data: &b }];
    let set = Settings { steps: 20, ..Default::default() };
    s.train(&set, &frames, 1, None, From::Scratch, "test").unwrap();
    wait_until(&s, |st| st.finished.is_some());
    let st = s.state();
    assert_eq!(st.finished, Some((20, false)));
    assert!(!st.training);
    assert_eq!(st.losses.len(), 20);
    assert_eq!(st.heldout.len(), 4);
    let im = st.image.unwrap();
    assert!(im.done);
    assert_eq!(im.region, [0, 0, 8, 6]);
    // The second frame, the one shown, halved.
    assert!(im.data.iter().all(|&v| v == 1.5));
}

#[test]
fn stop_ends_a_run_early_and_continue_carries_the_plot_on() {
    let s = session(2);
    let a = image(8, 8);
    let frames = [Frame { w: 8, h: 8, nm: None, data: &a }];
    let set = Settings { steps: 5000, ..Default::default() };
    s.train(&set, &frames, 0, None, From::Scratch, "test").unwrap();
    wait_until(&s, |st| st.step >= 12);
    s.stop().unwrap();
    wait_until(&s, |st| st.finished.is_some());
    let (done, stopped) = s.state().finished.unwrap();
    assert!(stopped && done < 5000);
    let set = Settings { steps: 10, ..Default::default() };
    s.train(&set, &frames, 0, None, From::Current, "test").unwrap();
    wait_until(&s, |st| st.finished.is_some());
    let st = s.state();
    assert_eq!(st.offset, done);
    assert_eq!(st.losses.last().unwrap().0, done + 10);
    assert_eq!(st.losses.len() as u32, done + 10);
}

#[test]
fn only_its_end_ends_a_run_and_an_error_before_it_starts() {
    let s = session(2);
    let a = image(8, 8);
    let frames = [Frame { w: 8, h: 8, nm: None, data: &a }];
    s.train(&Settings { steps: 5000, ..Default::default() }, &frames, 0, None, From::Scratch, "test").unwrap();
    wait_until(&s, |st| st.step >= 3);
    // An error in the middle of the run (a bad region) is shown, and the run goes on.
    s.set_region(Some([100, 100, 4, 4])).unwrap();
    wait_until(&s, |st| st.error.is_some());
    let at = s.state().step;
    wait_until(&s, |st| st.step > at + 3);
    assert!(s.state().training);
    s.stop().unwrap();
    wait_until(&s, |st| st.finished.is_some());
    assert_eq!(s.state().runs, 1);
    // Refused before it starts: no longer training, and no run ended.
    s.train(&Settings { steps: 0, ..Default::default() }, &frames, 0, None, From::Scratch, "test").unwrap();
    wait_until(&s, |st| !st.training);
    let st = s.state();
    assert_eq!(st.error.as_deref(), Some("settings: steps must be at least 1"));
    assert_eq!(st.runs, 1);
}

#[test]
fn denoise_save_and_load_wait_for_their_replies() {
    let s = session(0);
    let a = image(4, 4);
    let f = Frame { w: 4, h: 4, nm: None, data: &a };
    // No model yet: the trainer's error comes back.
    assert_eq!(s.denoise(&f, None, None, &|| false).unwrap_err(), "no model");
    assert!(s.load(Err(&[])).is_err());
    let meta = s.load(Err(b"model bytes")).unwrap();
    assert_eq!(meta["steps_done"], 7);
    let out = s.denoise(&f, Some("denoised"), Some(true), &|| false).unwrap();
    assert_eq!(out, a.iter().map(|v| v * 0.5).collect::<Vec<_>>());
    assert_eq!(s.save(None).unwrap().unwrap(), b"model bytes");
}

#[test]
fn a_late_reply_is_never_taken_for_the_next_image() {
    let s = session(0);
    s.load(Err(b"model bytes")).unwrap();
    // The first image is slow and given up on (the viewer moved to the next frame); the next, of the
    // same size, must come back as itself, not as the first one's late reply.
    let slow = vec![-2.0f32; 16];
    let t0 = std::time::Instant::now();
    let gave_up = s.denoise(&Frame { w: 4, h: 4, nm: None, data: &slow }, None, None, &|| t0.elapsed() > Duration::from_millis(30));
    assert!(gave_up.is_err());
    let next = image(4, 4);
    let out = s.denoise(&Frame { w: 4, h: 4, nm: None, data: &next }, None, None, &|| false).unwrap();
    assert_eq!(out, next.iter().map(|v| v * 0.5).collect::<Vec<_>>());
    // And the one after that is still in step.
    let third = vec![8.0f32; 16];
    assert_eq!(s.denoise(&Frame { w: 4, h: 4, nm: None, data: &third }, None, None, &|| false).unwrap(), vec![4.0f32; 16]);
}

#[test]
fn a_trainer_that_goes_away_is_noticed() {
    let (to_r, to_w) = std::io::pipe().unwrap();
    let (from_r, from_w) = std::io::pipe().unwrap();
    drop(from_w);
    let s = Session::connect(Box::new(from_r), Box::new(to_w), || {});
    wait_until(&s, |st| st.ended);
    let a = image(4, 4);
    assert!(s.denoise(&Frame { w: 4, h: 4, nm: None, data: &a }, None, None, &|| false).is_err());
    drop(to_r);
}

#[test]
fn a_trainer_from_another_version_is_refused_not_waited_for() {
    // A trainer from before request numbers says nothing of its messages' version, and would never
    // answer a numbered denoise as the viewer waits for.
    let (to_r, to_w) = std::io::pipe().unwrap();
    let (from_r, mut from_w) = std::io::pipe().unwrap();
    send(&mut from_w, json!({"msg": "ready", "device": "Old", "precision": "f32", "free_gb": 1.0, "version": "0.0.0"}), &[]);
    let s = Session::connect(Box::new(from_r), Box::new(to_w), || {});
    let a = image(4, 4);
    let t0 = std::time::Instant::now();
    let e = s.denoise(&Frame { w: 4, h: 4, nm: None, data: &a }, None, None, &|| false).unwrap_err();
    assert!(e.contains("another version"), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(5));
    assert!(s.state().ended);
    drop((to_r, from_w));
}

#[test]
fn user_presets_save_and_load() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("n2v_presets");
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("n2v_presets.json");
    assert!(read_presets(&path).unwrap().is_empty());
    let mine = vec![Preset { name: "Mine".into(), settings: Settings { steps: 300, ..Default::default() } }];
    write_presets(&path, &mine).unwrap();
    assert_eq!(read_presets(&path).unwrap(), mine);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The real trainer, end to end: `STEM_N2V_TRAINER` names it (on this PC
/// `C:\STEM Viewer\n2v_train.exe`, with libtorch beside it). About 15 s with a graphics card.
#[test]
#[ignore = "needs the n2v_train program and libtorch; run with STEM_N2V_TRAINER set and --ignored"]
fn the_real_trainer_trains_saves_and_applies() {
    let t = browse_core::n2v::find_trainer().expect("set STEM_N2V_TRAINER");
    let s = Session::start(&t, || {}).unwrap();
    wait_until(&s, |st| st.device.is_some() || st.ended);
    eprintln!("trainer on {:?} {:?}", s.state().device, s.state().precision);
    // A lattice of spots with noise.
    let (w, h) = (320usize, 320usize);
    let mut seed = 1u64;
    let mut noise = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0
    };
    let clean: Vec<f32> = (0..w * h).map(|i| ((i % w) as f32 * 0.7).sin() * ((i / w) as f32 * 0.7).sin() * 10.0 + 50.0).collect();
    let noisy: Vec<f32> = clean.iter().map(|c| c + 20.0 * noise()).collect();
    let set = Settings { steps: 80, crop: 128, batch: 4, lr: 1e-3, ..Default::default() };
    assert!(set.problem(None, w, h).is_none());
    s.train(&set, &[Frame { w, h, nm: None, data: &noisy }], 0, None, From::Scratch, "synthetic").unwrap();
    let t0 = std::time::Instant::now();
    while !s.with_state(|st| st.finished.is_some() || st.ended) {
        assert!(t0.elapsed() < Duration::from_secs(60), "{:?}", s.state().error);
        std::thread::sleep(Duration::from_millis(20));
    }
    let st = s.state();
    assert_eq!(st.error, None);
    assert_eq!(st.finished, Some((80, false)));
    assert_eq!(st.losses.len(), 80);
    let out = st.image.unwrap();
    assert!(out.done && out.region == [0, 0, w, h]);
    let rms = |a: &[f32]| (a.iter().zip(&clean).map(|(x, c)| (x - c).powi(2)).sum::<f32>() / a.len() as f32).sqrt();
    eprintln!("error against the clean image: noisy {:.2}, denoised {:.2}", rms(&noisy), rms(&out.data));
    assert!(rms(&out.data) < rms(&noisy));
    // Hand the model over as bytes, as Use as filter does, and apply it in a second trainer.
    let bytes = s.save(None).unwrap().unwrap();
    let meta = browse_core::n2v::model_meta(&bytes).unwrap();
    assert_eq!(meta["steps_done"], 80);
    assert_eq!(meta["source"], "synthetic");
    let other = Session::start(&t, || {}).unwrap();
    other.load(Err(&bytes)).unwrap();
    let again = other.denoise(&Frame { w, h, nm: None, data: &noisy }, None, None, &|| false).unwrap();
    let most = again.iter().zip(out.data.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("applied in a second trainer: largest difference {most:.2e}");
    assert!(most < 1e-3);
    // A run refused before its first step (crops larger than the image) keeps the trained weights.
    let big = Settings { crop: 512, ..set.clone() };
    s.train(&big, &[Frame { w, h, nm: None, data: &noisy }], 0, None, From::Scratch, "synthetic").unwrap();
    while s.with_state(|st| st.training) {
        assert!(t0.elapsed() < Duration::from_secs(90));
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(s.state().error.is_some());
    let kept = browse_core::n2v::model_meta(&s.save(None).unwrap().unwrap()).unwrap();
    assert_eq!(kept["steps_done"], 80);
    // Something for it to have written since the last command.
    s.train(&set, &[Frame { w, h, nm: None, data: &noisy }], 0, None, From::Current, "synthetic").unwrap();
    wait_until(&s, |st| st.step > 0);
    // When it stops unexpectedly, the message says what it last wrote.
    s.kill();
    wait_until(&s, |st| st.ended);
    let t1 = std::time::Instant::now();
    while !s.with_state(|st| st.error.as_deref().is_some_and(|e| e.contains("exit code"))) && t1.elapsed() < Duration::from_secs(3) {
        std::thread::sleep(Duration::from_millis(20));
    }
    let e = s.state().error.unwrap();
    eprintln!("after a kill: {e}");
    assert!(e.starts_with("The trainer stopped unexpectedly"), "{e}");
    assert!(e.contains(':'), "{e}");
}
