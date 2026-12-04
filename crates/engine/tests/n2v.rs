//! The Noise2Void client against a stand-in trainer that speaks the same messages
//! (`fsb_engine::n2v::stand_in`), so these tests need neither libtorch nor a graphics card. The
//! stand-in "denoises" by halving the image.

use std::path::Path;
use std::time::Duration;

use fsb_engine::n2v::client::{Frame, From, Session};
use fsb_engine::n2v::{Preset, Settings, read_presets, write_presets};
use serde_json::json;

fn send(out: &mut impl std::io::Write, m: serde_json::Value) {
    let mut line = m.to_string();
    line.push('\n');
    out.write_all(line.as_bytes()).unwrap();
    out.flush().unwrap();
}

fn session(step_ms: u64) -> Session {
    fsb_engine::n2v::stand_in::session(step_ms).0
}

fn wait_until(s: &Session, what: impl Fn(&fsb_engine::n2v::client::State) -> bool) {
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
    s.set_region(Some([100, 100, 4, 4]), None).unwrap();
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
fn a_denoise_given_up_on_is_stopped_and_the_trainer_goes_on() {
    let (s, log) = fsb_engine::n2v::stand_in::session(0);
    s.load(Err(b"model bytes")).unwrap();
    // The slow image keeps the stand-in busy for a minute if left alone.
    let slow = vec![-2.0f32; 16];
    let t0 = std::time::Instant::now();
    assert!(s.denoise(&Frame { w: 4, h: 4, nm: None, data: &slow }, None, None, &|| t0.elapsed() > Duration::from_millis(30)).is_err());
    let next = image(4, 4);
    let t1 = std::time::Instant::now();
    let out = s.denoise(&Frame { w: 4, h: 4, nm: None, data: &next }, None, None, &|| false).unwrap();
    assert_eq!(out, next.iter().map(|v| v * 0.5).collect::<Vec<_>>());
    assert!(t1.elapsed() < Duration::from_secs(30), "the next image waited {:?} behind the one given up on", t1.elapsed());
    assert_eq!(fsb_engine::n2v::stand_in::commands(&log), ["load", "denoise", "cancel", "denoise"]);
}

#[test]
fn a_trainer_without_cancel_is_refused_not_waited_for() {
    let (to_r, to_w) = std::io::pipe().unwrap();
    let (from_r, mut from_w) = std::io::pipe().unwrap();
    send(&mut from_w, json!({"msg": "ready", "device": "Old", "precision": "f32", "free_gb": 1.0, "version": "0.0.0", "protocol": 2}));
    let s = Session::connect(Box::new(from_r), Box::new(to_w), || {});
    let a = image(4, 4);
    let e = s.denoise(&Frame { w: 4, h: 4, nm: None, data: &a }, None, None, &|| false).unwrap_err();
    assert!(e.contains("another version"), "{e}");
    drop((to_r, from_w));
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
    send(&mut from_w, json!({"msg": "ready", "device": "Old", "precision": "f32", "free_gb": 1.0, "version": "0.0.0"}));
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
    let t = fsb_engine::n2v::find_trainer().expect("set STEM_N2V_TRAINER");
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
    let meta = fsb_engine::n2v::model_meta(&bytes).unwrap();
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
    let kept = fsb_engine::n2v::model_meta(&s.save(None).unwrap().unwrap()).unwrap();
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

/// TIFF files of noise-free test images in a new folder: one per entry of `frames` (its number of
/// frames), 128 x 96.
fn tiffs(tag: &str, frames: &[usize]) -> (std::path::PathBuf, Vec<std::path::PathBuf>) {
    use fsb_save::tiff::{TiffDepth, TiffOptions, export_tiff};
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("n2v_queue_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (h, w) = (96, 128);
    let mut files = Vec::new();
    for (k, &n) in frames.iter().enumerate() {
        let img: Vec<f32> = (0..n * h * w).map(|i| ((i * (k + 3)) % 17) as f32).collect();
        let p = dir.join(format!("im{k}.tif"));
        let s = if n == 1 { fsb_save::Signal::image("HAADF", h, w, &img) } else { fsb_save::Signal::series("HAADF", n, h, w, &img) };
        export_tiff(&p, &s.calibrated(0.1, "nm"), &TiffOptions { depth: TiffDepth::Float32, if_exists: fsb_save::IfExists::Replace }, &fsb_save::Job::new()).unwrap();
        files.push(p);
    }
    (dir, files)
}

/// Settings the 128 x 96 test images can take.
fn small() -> Settings {
    Settings { steps: 10, crop: 80, holdout: 0.0, ..Default::default() }
}

fn finish<T>(t: &mut fsb_engine::task::Task<T>) -> T {
    match t.wait(Duration::from_secs(20)) {
        fsb_engine::task::Poll::Done(r) => r,
        other => panic!("the queue didn't end: {}", matches!(other, fsb_engine::task::Poll::Running)),
    }
}

#[test]
fn the_queue_trains_and_saves_each_file_in_order_in_one_trainer() {
    use fsb_engine::n2v::queue::{Work, run_each};
    use fsb_engine::n2v::stand_in;
    use std::sync::{Arc, Mutex};
    let (dir, mut files) = tiffs("order", &[1, 3, 1]);
    // An unreadable file in the middle is listed, and the rest go on.
    files.insert(1, dir.join("missing.tif"));
    let (s, log) = stand_in::session(0);
    let s = Arc::new(s);
    let saved: Arc<Mutex<Vec<(String, u64, usize)>>> = Default::default();
    let (s2, sv) = (s.clone(), saved.clone());
    let work = Work::Files { files: files.clone(), channel: Box::new(|_: &Path| 0) };
    let mut t = fsb_engine::task::Task::spawn(|| {}, move |cx| {
        run_each(work, &small(), &s2, cx, &|out, _| {
            let m = fsb_engine::filters::Filter::model(&*out.filter).unwrap();
            sv.lock().unwrap().push((fsb_engine::n2v::queue::name_of(&out.file), m.steps_done(), out.finished.len()));
            Ok(out.file.with_extension("out"))
        })
    });
    let sum = finish(&mut t);
    assert!(!sum.cancelled);
    assert_eq!((sum.total, sum.done, sum.saved.len()), (4, 4, 3));
    assert_eq!(sum.failed.len(), 1);
    assert_eq!(sum.failed[0].0, "missing.tif");
    let names: Vec<String> = saved.lock().unwrap().iter().map(|x| x.0.clone()).collect();
    assert_eq!(names, ["im0.tif", "im1.tif", "im2.tif"]);
    // Each model is the one just trained (10 steps), and the filter denoises every frame.
    assert!(saved.lock().unwrap().iter().all(|x| x.1 == 10 && x.2 == 0));
    // One trainer for all: train then save for each file, in turn. The series sent all 3 frames.
    let cmds = stand_in::commands(&log);
    assert_eq!(cmds, ["train", "save", "train", "save", "train", "save"]);
    let frames: Vec<usize> = log.lock().unwrap().iter().filter(|m| m["cmd"] == "train").map(|m| m["frames"].as_array().unwrap().len()).collect();
    assert_eq!(frames, [1, 3, 1]);
    assert!(log.lock().unwrap().iter().filter(|m| m["cmd"] == "train").all(|m| m["from"] == "none"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cancel_stops_the_run_and_saves_nothing_more() {
    use fsb_engine::n2v::queue::{Work, run_each};
    use fsb_engine::n2v::stand_in;
    use std::sync::Arc;
    let (dir, files) = tiffs("cancel", &[1, 1, 1]);
    let (s, log) = stand_in::session(2);
    let s = Arc::new(s);
    let s2 = s.clone();
    let work = Work::Files { files, channel: Box::new(|_: &Path| 0) };
    let set = Settings { steps: 100_000, ..small() };
    let mut t = fsb_engine::task::Task::spawn(|| {}, move |cx| run_each(work, &set, &s2, cx, &|out, _| Ok(out.file)));
    wait_until(&s, |st| st.step >= 3);
    t.stop();
    let sum = finish(&mut t);
    assert!(sum.cancelled);
    assert!(sum.saved.is_empty() && sum.failed.is_empty());
    // The run was stopped, not left going, and no other file was started.
    assert_eq!(stand_in::commands(&log), ["train", "stop"]);
    assert!(!s.state().training);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn each_frame_of_a_series_is_trained_and_denoised_by_itself() {
    use fsb_engine::n2v::queue::{Work, run_each};
    use fsb_engine::n2v::stand_in;
    use std::sync::{Arc, Mutex};
    let (w, h, n) = (128, 96, 3);
    let data: Arc<Vec<f32>> = Arc::new((0..n * w * h).map(|i| (i % 23) as f32).collect());
    let (s, log) = stand_in::session(0);
    let s = Arc::new(s);
    let got: Arc<Mutex<Vec<Option<Arc<Vec<f32>>>>>> = Default::default();
    let (s2, g2, d2) = (s.clone(), got.clone(), data.clone());
    let work = Work::Frames { file: "series.emd".into(), channel: 0, w, h, nm: Some(0.1), data: d2, n };
    let mut t = fsb_engine::task::Task::spawn(|| {}, move |cx| {
        run_each(work, &small(), &s2, cx, &|out, _| {
            *g2.lock().unwrap() = out.finished;
            Ok("series_n2v.hspy".into())
        })
    });
    let sum = finish(&mut t);
    assert_eq!((sum.done, sum.saved.len()), (3, 1));
    assert_eq!(stand_in::commands(&log), ["train", "denoise", "train", "denoise", "train", "denoise", "save"]);
    let got = got.lock().unwrap();
    for f in 0..n {
        let d = got[f].as_ref().unwrap();
        assert!(d.iter().zip(&data[f * w * h..]).all(|(a, b)| *a == 0.5 * b));
    }
}

#[test]
fn a_set_of_files_is_sent_in_one_train() {
    use fsb_engine::n2v::queue::set_frames;
    use fsb_engine::n2v::stand_in;
    let (dir, mut files) = tiffs("set", &[1, 10, 1]);
    files.push(dir.join("missing.tif"));
    let set = small();
    let (frames, left_out) = set_frames(&files, &|_| 0, &set).unwrap();
    assert_eq!(left_out.len(), 1);
    // A few frames of the series, spread through it.
    assert_eq!(frames.iter().map(|f| (f.n, f.total)).collect::<Vec<_>>(), [(1, 1), (4, 10), (1, 1)]);
    assert_eq!(frames[0].nm, Some(0.1));
    let (s, log) = stand_in::session(0);
    let all: Vec<Frame> = frames.iter().flat_map(|f| f.frames()).collect();
    let (steps, stopped) = s.train_to_end(&set, &all, 0, From::Scratch, "set", &|| false).unwrap();
    assert_eq!((steps, stopped), (10, false));
    let l = log.lock().unwrap();
    assert_eq!(l.len(), 1);
    assert_eq!(l[0]["frames"].as_array().unwrap().len(), 6);
    assert_eq!(l[0]["bytes"].as_u64().unwrap() as usize, 6 * 128 * 96 * 4);
    // Too small for the settings: left out, with the reason.
    let (_, left) = set_frames(&files[..1], &|_| 0, &set).unwrap();
    assert!(left.is_empty());
    let big = Settings { crop: 256, ..set };
    assert!(set_frames(&files[..1], &|_| 0, &big).err().unwrap().contains("too small"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The real trainer works through a queue of three files in one run of the program, each trained
/// on and denoised by itself, and a set of them in one run: `STEM_N2V_TRAINER` names it. About
/// 5 s with a graphics card. Also times applying a model frame by frame.
#[test]
#[ignore = "needs the n2v_train program and libtorch; run with STEM_N2V_TRAINER set and --ignored"]
fn the_real_trainer_runs_a_queue_and_a_set() {
    use fsb_engine::n2v::queue::{Work, run_each, set_frames};
    use std::sync::{Arc, Mutex};
    let (dir, files) = tiffs("real", &[1, 1, 1]);
    let t = fsb_engine::n2v::find_trainer().expect("set STEM_N2V_TRAINER");
    let t0 = std::time::Instant::now();
    let s = Arc::new(Session::start(&t, || {}).unwrap());
    wait_until(&s, |st| st.device.is_some() || st.ended);
    eprintln!("trainer ready on {:?} {:?} in {:.2} s", s.state().device, s.state().precision, t0.elapsed().as_secs_f64());
    let set = Settings { steps: 50, crop: 80, batch: 4, holdout: 0.0, lr: 1e-3, ..Default::default() };
    let times: Arc<Mutex<Vec<f64>>> = Default::default();
    let (s2, tm, set2) = (s.clone(), times.clone(), set.clone());
    let started = std::time::Instant::now();
    let work = Work::Files { files: files.clone(), channel: Box::new(|_: &Path| 0) };
    let mut task = fsb_engine::task::Task::spawn(|| {}, move |cx| {
        run_each(work, &set2, &s2, cx, &|out, _| {
            // Denoised in the trainer that trained it, as the save does.
            let fr = fsb_engine::n2v::queue::read_frames(&out.file, 0, 1)?;
            let d = s2.denoise(&fr.frames()[0], None, None, &|| false)?;
            assert!(d.iter().all(|v| v.is_finite()));
            tm.lock().unwrap().push(started.elapsed().as_secs_f64());
            Ok(out.file)
        })
    });
    let sum = finish_within(&mut task, 120);
    assert!(sum.failed.is_empty(), "{:?}", sum.failed);
    assert_eq!(sum.saved.len(), 3);
    eprintln!("queue of 3 x 50 steps: each done at {:?} s; {:.1} s in all", times.lock().unwrap(), sum.seconds);
    // The same trainer, never restarted.
    assert!(!s.state().ended);
    let (frames, left) = set_frames(&files, &|_| 0, &set).unwrap();
    assert!(left.is_empty());
    let all: Vec<Frame> = frames.iter().flat_map(|f| f.frames()).collect();
    let t1 = std::time::Instant::now();
    let (steps, _) = s.train_to_end(&set, &all, 0, From::Scratch, "set", &|| false).unwrap();
    assert_eq!(steps, 50);
    eprintln!("a set of 3 files, 50 steps: {:.1} s", t1.elapsed().as_secs_f64());
    // Applying a model to a long series goes a frame at a time through one trainer.
    let px: Vec<f32> = (0..512 * 512).map(|i| (i % 97) as f32).collect();
    let t2 = std::time::Instant::now();
    for _ in 0..100 {
        s.denoise(&Frame { w: 512, h: 512, nm: None, data: &px }, None, None, &|| false).unwrap();
    }
    eprintln!("100 frames of 512 x 512 denoised one at a time: {:.1} ms a frame", t2.elapsed().as_secs_f64() * 10.0);
    let _ = std::fs::remove_dir_all(&dir);
}

fn finish_within<T>(t: &mut fsb_engine::task::Task<T>, secs: u64) -> T {
    match t.wait(Duration::from_secs(secs)) {
        fsb_engine::task::Poll::Done(r) => r,
        _ => panic!("the queue didn't end"),
    }
}

/// Trains the Quick, structN2V 5 and DecoNoising presets for 500 steps on the Velox image
/// `velox/STEM HAADF 3.30 Mx 1430.emd` and saves each model into `n2v/` of the test data folder,
/// as `1430 quick.safetensors`, `1430 struct5.safetensors` and `1430 deco.safetensors`. Three models
/// for one image, to compare. `STEM_TEST_DATA` names the test data folder; `STEM_N2V_TRAINER` the
/// trainer. A minute or two with a graphics card.
#[test]
#[ignore = "needs the n2v_train program, libtorch and the test data; run with STEM_N2V_TRAINER and STEM_TEST_DATA set and --ignored"]
fn make_three_models() {
    let data = std::path::PathBuf::from(std::env::var_os("STEM_TEST_DATA").expect("set STEM_TEST_DATA to the test data folder"));
    let file = data.join("velox").join("STEM HAADF 3.30 Mx 1430.emd");
    let out = data.join("n2v");
    std::fs::create_dir_all(&out).unwrap();
    let t = fsb_engine::n2v::find_trainer().expect("set STEM_N2V_TRAINER");
    let frames = fsb_engine::n2v::queue::read_frames(&file, 0, 1).unwrap();
    let presets = fsb_engine::n2v::builtin_presets();
    for (preset, name) in [("Quick", "1430 quick"), ("structN2V 5", "1430 struct5"), ("DecoNoising", "1430 deco")] {
        let p = presets.iter().find(|p| p.name == preset).unwrap();
        let set = Settings { steps: 500, ..p.settings.clone() };
        assert!(set.problem(frames.nm, frames.w, frames.h).is_none(), "{preset}");
        let s = Session::start(&t, || {}).unwrap();
        wait_until(&s, |st| st.device.is_some() || st.ended);
        let (steps, _) = s.train_to_end(&set, &frames.frames(), 0, From::Scratch, "STEM HAADF 3.30 Mx 1430.emd", &|| false).unwrap();
        assert_eq!(steps, 500, "{preset}");
        let bytes = s.save(None).unwrap().unwrap();
        let path = out.join(format!("{name}.safetensors"));
        std::fs::write(&path, &bytes).unwrap();
        let meta = fsb_engine::n2v::model_meta(&bytes).unwrap();
        eprintln!("{preset}: {} ({} bytes), {} steps, deco {}", path.display(), bytes.len(), meta["steps_done"], meta["settings"]["deco"]);
        s.kill();
    }
}

/// Two saved models loaded into the real trainer turn and turn about, and a Gaussian's Sigma
/// dragged over three Noise2Void filters: how long a load takes, and how many times the trainer
/// is started. `STEM_N2V_TRAINER` names the trainer, `STEM_N2V_MODELS` a folder with `1430
/// quick.safetensors`, `1430 struct5.safetensors` and `1430 deco.safetensors`, and
/// `STEM_N2V_SIZE` (default 1024) the side of the image the drag works on.
#[test]
#[ignore = "needs the n2v_train program, libtorch and the three models; run with STEM_N2V_TRAINER and STEM_N2V_MODELS set and --ignored --nocapture"]
fn swapping_models_loads_and_a_dragged_setting() {
    use fsb_engine::filters::{Cx, Filter, ImageInfo, NoChannels, Plane, Stop};
    use fsb_engine::n2v::filter::{Model, Noise2Void, set_starter};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    let dir = std::path::PathBuf::from(std::env::var_os("STEM_N2V_MODELS").expect("set STEM_N2V_MODELS"));
    let bytes = |n: &str| std::fs::read(dir.join(format!("{n}.safetensors"))).unwrap();
    let (quick, struct5, deco) = (bytes("1430 quick"), bytes("1430 struct5"), bytes("1430 deco"));
    let trainer = fsb_engine::n2v::find_trainer().expect("set STEM_N2V_TRAINER");

    // 1. Two models turn and turn about, twenty loads each.
    let s = Session::start(&trainer, || {}).unwrap();
    wait_until(&s, |st| st.device.is_some() || st.ended);
    eprintln!("trainer on {:?} {:?}", s.state().device, s.state().precision);
    s.load(Err(&quick)).unwrap();
    s.load(Err(&deco)).unwrap();
    let mut ms = Vec::new();
    for i in 0..40 {
        let b = if i % 2 == 0 { &quick } else { &deco };
        let t = std::time::Instant::now();
        s.load(Err(b)).unwrap();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(f64::total_cmp);
    eprintln!("load of a model ({} bytes): median {:.1} ms, fastest {:.1}, slowest {:.1}", quick.len(), ms[ms.len() / 2], ms[0], ms[ms.len() - 1]);
    s.kill();

    // 2. Three Noise2Void filters under a Gaussian whose Sigma is dragged: each move works the
    // three out in turn on the new image, and the next move gives the one before up.
    let side: usize = std::env::var("STEM_N2V_SIZE").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    let starts = Arc::new(AtomicUsize::new(0));
    let model = |name: &str, b: &Vec<u8>| Model::new(name.into(), b.clone(), fsb_engine::n2v::model_meta(b).unwrap());
    let filters = [Noise2Void::with(model("quick", &quick)), Noise2Void::with(model("struct5", &struct5)), Noise2Void::with(model("deco", &deco))];
    let filters = Arc::new(filters);
    let info = ImageInfo { w: side, h: side, scale: Some(0.0149), unit: "nm".into(), ..Default::default() };
    let moves = 20;
    for gap_ms in [0u64, 16, 60, 150, 400] {
        starts.store(0, Ordering::Relaxed);
        set_starter(Some({
            let (st, tr) = (starts.clone(), trainer.clone());
            Box::new(move || {
                st.fetch_add(1, Ordering::Relaxed);
                Session::start(&tr, || {})
            })
        }));
        let t0 = std::time::Instant::now();
        let mut handles = Vec::new();
        let mut flags: Vec<Arc<AtomicBool>> = Vec::new();
        for m in 0..moves {
            if let Some(prev) = flags.last() {
                prev.store(true, Ordering::Relaxed);
            }
            let flag = Arc::new(AtomicBool::new(false));
            flags.push(flag.clone());
            let (filters, info) = (filters.clone(), info.clone());
            handles.push(std::thread::spawn(move || {
                let stop = Stop::flag(flag);
                let mut px: Vec<f32> = (0..side * side).map(|i| ((i % side) as f32 * 0.3).sin() * ((i / side) as f32 * 0.3).sin() * 10.0 + 50.0 + m as f32 * 0.01).collect();
                for f in filters.iter() {
                    let (progress, note) = (AtomicU32::new(0), Mutex::new(None));
                    let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
                    let v: Vec<_> = f.params(&info).into_iter().map(|d| d.default).collect();
                    match f.apply(&Plane::new(side, side, px.clone()), &v, &cx) {
                        Ok(d) => px = d,
                        Err(_) => return false,
                    }
                }
                true
            }));
            std::thread::sleep(Duration::from_millis(gap_ms));
        }
        let done = handles.into_iter().map(|h| h.join().unwrap()).filter(|d| *d).count();
        eprintln!("{moves} moves {gap_ms} ms apart on {side} x {side}: trainer started {} times, {done} moves finished, {:.1} s", starts.load(Ordering::Relaxed), t0.elapsed().as_secs_f64());
        set_starter(None);
    }
}
