//! The dev build's timing of "a setting moved → its result on screen", for `--bench-layers`
//! (CONTRIBUTING.md, "Timing"). Six moments are noted for each result:
//! - T0, the setting moved (or the slider was let go);
//! - T1, the request sent to the engine;
//! - T2, the engine published the result;
//! - T3, the window took it;
//! - T4, it was drawn: a preview when its texture is written, a full result when a place on
//!   screen first draws it (after its copy to the graphics card, noted on its own);
//! - T5, the FFT pane showed the FFT of it.
//!
//! Nothing is noted unless the check turned it on, and each hook first reads one flag.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fsb_engine::layers::engine::Published;

static ON: AtomicBool = AtomicBool::new(false);
static LOG: Mutex<Log> = Mutex::new(Log::new());

/// A request sent to the engine: its content, T0 and T1, and whether the slider was let go.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sent {
    pub content: u64,
    pub t0: Instant,
    pub t1: Instant,
    pub settled: bool,
}

/// A result the window took.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Got {
    pub content: u64,
    pub key: u64,
    pub full: bool,
    pub cached: bool,
    pub passed_through: bool,
    pub errors: bool,
    pub work_ms: f64,
    /// The preview's version, which its texture is written under.
    pub version: u64,
    pub t2: Instant,
    pub t3: Instant,
}

#[derive(Debug)]
pub(crate) struct Log {
    /// The first move not yet sent.
    pub moved: Option<Instant>,
    pub sent: Vec<Sent>,
    pub got: Vec<Got>,
    /// T4 of previews: (version, when its texture was written).
    pub preview_drawn: Vec<(u64, Instant)>,
    /// A full result's copy on the graphics card complete: (image key, when).
    pub on_card: Vec<(u64, Instant)>,
    /// T4 of full results: (image key, when a place on screen first drew it).
    pub image_drawn: Vec<(u64, Instant)>,
    /// Each FFT asked for: (its key, the image key it is of).
    pub fft_of: Vec<(u64, u64)>,
    /// T5: (image key, when the FFT pane showed its FFT).
    pub fft_shown: Vec<(u64, Instant)>,
}

impl Log {
    const fn new() -> Self {
        Log { moved: None, sent: Vec::new(), got: Vec::new(), preview_drawn: Vec::new(), on_card: Vec::new(), image_drawn: Vec::new(), fft_of: Vec::new(), fft_shown: Vec::new() }
    }
}

fn with(f: impl FnOnce(&mut Log)) {
    if ON.load(Ordering::Relaxed) {
        f(&mut LOG.lock().unwrap());
    }
}

/// Start noting, from an empty log.
pub(crate) fn start() {
    *LOG.lock().unwrap() = Log::new();
    ON.store(true, Ordering::Relaxed);
}

/// The log so far, which is then emptied.
pub(crate) fn take() -> Log {
    std::mem::replace(&mut LOG.lock().unwrap(), Log::new())
}

/// A look at the log without emptying it.
pub(crate) fn peek<R>(f: impl FnOnce(&Log) -> R) -> R {
    f(&LOG.lock().unwrap())
}

/// T0: a setting moved, or the slider was let go.
pub(crate) fn moved() {
    with(|l| {
        l.moved.get_or_insert(Instant::now());
    });
}

/// T0 of letting the slider go: replaces a move not yet sent.
pub(crate) fn released() {
    with(|l| l.moved = Some(Instant::now()));
}

/// T1: a request went to the engine.
pub(crate) fn sent(content: impl FnOnce() -> u64, settled: bool) {
    with(|l| {
        let t1 = Instant::now();
        let t0 = l.moved.take().unwrap_or(t1);
        l.sent.push(Sent { content: content(), t0, t1, settled });
    });
}

/// T2 and T3: the window took a result.
pub(crate) fn got(p: &Published, version: u64) {
    with(|l| {
        let g = Got { content: p.content, key: p.key, full: p.full, cached: p.cached, passed_through: p.passed_through, errors: !p.errors.is_empty(), work_ms: p.work_ms, version, t2: p.at, t3: Instant::now() };
        l.got.push(g);
    });
}

/// T4 of a preview.
pub(crate) fn preview_drawn(version: u64) {
    with(|l| l.preview_drawn.push((version, Instant::now())));
}

/// A full result's copy on the graphics card is complete.
pub(crate) fn on_card(key: u64) {
    with(|l| l.on_card.push((key, Instant::now())));
}

/// T4 of a full result: a place on screen drew this image for the first time.
pub(crate) fn image_drawn(key: u64) {
    with(|l| {
        if !l.image_drawn.iter().any(|d| d.0 == key) {
            l.image_drawn.push((key, Instant::now()));
        }
    });
}

/// The FFT pane asked for the FFT `fft` of the image `of`.
pub(crate) fn fft_asked(fft: u64, of: u64) {
    with(|l| {
        if !l.fft_of.iter().any(|d| d.0 == fft) {
            l.fft_of.push((fft, of));
        }
    });
}

/// T5: the FFT pane showed the FFT `fft`.
pub(crate) fn fft_shown(fft: u64) {
    with(|l| {
        if let Some(&(_, of)) = l.fft_of.iter().find(|d| d.0 == fft) {
            if !l.fft_shown.iter().any(|d| d.0 == of) {
                l.fft_shown.push((of, Instant::now()));
            }
        }
    });
}

fn ms(a: Instant, b: Instant) -> f64 {
    b.saturating_duration_since(a).as_secs_f64() * 1e3
}

/// Whether `b` is not before `a` (allowing for the clock's resolution).
fn in_order(a: Instant, b: Instant) -> bool {
    b + std::time::Duration::from_micros(50) >= a
}

/// The final result in the log for `content` that counts: worked out (not from the cache), with
/// no slow layer passing its input, and drawn. With `key` (a slow layer's finished result), only
/// that key counts, and it may come from the cache, where the slow layer's run puts it.
pub(crate) fn final_of(l: &Log, content: u64, image_key: impl Fn(u64) -> u64, key: Option<u64>) -> Option<(Got, Instant)> {
    l.got.iter().filter(|g| g.full && g.content == content && (!g.cached || key.is_some()) && !g.passed_through && key.is_none_or(|k| k == g.key)).find_map(|g| {
        let k = image_key(g.key);
        l.image_drawn.iter().find(|d| d.0 == k).map(|d| (*g, d.1))
    })
}

/// What one drag and release measured, and anything impossible in it. `release` is T0 of the
/// release; `content` the stack's content after it; `image_key` turns an engine key into the key
/// its image is drawn under; `fft` whether the FFT pane was open.
pub(crate) fn report(l: &Log, release: Instant, content: u64, image_key: impl Fn(u64) -> u64, fft: bool, key: Option<u64>) -> (serde_json::Value, Vec<String>) {
    let mut problems = Vec::new();
    // Previews: from the move that asked for each to it being drawn.
    let (mut to_drawn, mut engine, mut frame_wait) = (Vec::new(), Vec::new(), Vec::new());
    for g in l.got.iter().filter(|g| !g.full) {
        let Some(s) = l.sent.iter().rev().find(|s| s.content == g.content && s.t1 <= g.t2) else { continue };
        let Some(&(_, t4)) = l.preview_drawn.iter().find(|d| d.0 == g.version) else { continue };
        if !(in_order(s.t0, s.t1) && in_order(s.t1, g.t2) && in_order(g.t2, g.t3) && in_order(g.t3, t4)) {
            problems.push(format!("a preview's moments are out of order: T0..T4 at {:.2}, {:.2}, {:.2}, {:.2} ms", ms(s.t0, s.t1), ms(s.t0, g.t2), ms(s.t0, g.t3), ms(s.t0, t4)));
        }
        to_drawn.push(ms(s.t0, t4));
        engine.push(ms(s.t1, g.t2));
        frame_wait.push(ms(g.t2, g.t3));
    }
    let moves = l.sent.iter().filter(|s| !s.settled).count();
    let mut out = serde_json::json!({
        "moves_sent": moves,
        "previews_drawn": to_drawn.len(),
        "move_to_preview_drawn_ms": crate::dev::stats_json(&to_drawn),
        "preview_engine_ms": crate::dev::stats_json(&engine),
        "preview_wait_for_frame_ms": crate::dev::stats_json(&frame_wait),
        "cache_hits": l.got.iter().filter(|g| g.cached).count(),
        "passed_through": l.got.iter().filter(|g| g.passed_through).count(),
    });
    let Some((g, t4)) = final_of(l, content, &image_key, key) else {
        let why = if l.got.iter().any(|g| g.full && g.content == content && g.cached) {
            "only from the cache"
        } else if l.got.iter().any(|g| g.content == content && g.passed_through) {
            "a slow layer only passed its input through"
        } else if l.got.iter().any(|g| g.full && g.content == content) {
            "published but never drawn"
        } else {
            "never published"
        };
        problems.push(format!("no final result counted: {why}"));
        out["final"] = serde_json::Value::Null;
        return (out, problems);
    };
    let first_sent = l.sent.iter().find(|s| s.content == content).map_or(release, |s| s.t1);
    let card = l.on_card.iter().find(|d| d.0 == image_key(g.key)).map(|d| d.1);
    let t5 = l.fft_shown.iter().find(|d| d.0 == image_key(g.key)).map(|d| d.1);
    if !(in_order(release, g.t3) && in_order(g.t2, g.t3) && in_order(g.t3, t4) && card.is_none_or(|c| in_order(g.t3, c) && in_order(c, t4)) && t5.is_none_or(|t| in_order(g.t3, t))) {
        problems.push(format!("the final result's moments are out of order: published {:.2}, taken {:.2}, drawn {:.2} ms after release", ms(release, g.t2), ms(release, g.t3), ms(release, t4)));
    }
    // A result can't be on screen sooner after it was first asked for than it took to work out.
    if ms(first_sent, t4) + 0.5 < g.work_ms {
        problems.push(format!("the final result was drawn {:.2} ms after it was first asked for, but took {:.2} ms to work out", ms(first_sent, t4), g.work_ms));
    }
    // A full result goes through the engine, a frame and a copy to the card: never under 1 ms.
    if ms(release, t4) < 1.0 && ms(first_sent, t4) < 1.0 {
        problems.push(format!("the final result was drawn {:.3} ms after release: impossible", ms(release, t4)));
    }
    if fft && t5.is_none() {
        problems.push("the FFT pane never showed the final result's FFT".into());
    }
    out["final"] = serde_json::json!({
        "work_ms": g.work_ms,
        "release_to_published_ms": ms(release, g.t2),
        "release_to_taken_ms": ms(release, g.t3),
        "release_to_on_card_ms": card.map(|c| ms(release, c)),
        "release_to_drawn_ms": ms(release, t4),
        "release_to_fft_shown_ms": t5.map(|t| ms(release, t)),
    });
    (out, problems)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn log(t: Instant, at: &[u64]) -> (Log, Got) {
        let d = |m: u64| t + Duration::from_millis(m);
        let g = Got { content: 7, key: 70, full: true, cached: false, passed_through: false, errors: false, work_ms: 20.0, version: 3, t2: d(at[1]), t3: d(at[2]) };
        let mut l = Log::new();
        l.sent.push(Sent { content: 7, t0: t, t1: d(at[0]), settled: true });
        l.got.push(g);
        l.on_card.push((70, d(at[3])));
        l.image_drawn.push((70, d(at[4])));
        l.fft_of.push((5, 70));
        l.fft_shown.push((70, d(at[5])));
        (l, g)
    }

    #[test]
    fn a_real_final_result_is_timed_from_the_release() {
        let t = Instant::now();
        let (l, _) = log(t, &[1, 25, 30, 40, 45, 90]);
        let (v, problems) = report(&l, t, 7, |k| k, true, None);
        assert!(problems.is_empty(), "{problems:?}");
        let f = &v["final"];
        assert!((f["release_to_drawn_ms"].as_f64().unwrap() - 45.0).abs() < 1.0);
        assert!((f["release_to_fft_shown_ms"].as_f64().unwrap() - 90.0).abs() < 1.0);
    }

    #[test]
    fn impossible_numbers_fail() {
        let t = Instant::now();
        // Drawn 5 ms after it was asked for, but it took 20 ms to work out.
        let (l, _) = log(t, &[0, 2, 3, 4, 5, 6]);
        let (_, problems) = report(&l, t, 7, |k| k, true, None);
        assert!(problems.iter().any(|p| p.contains("to work out")), "{problems:?}");
        // From the cache or passed through: no final result counts.
        for (cached, passed) in [(true, false), (false, true)] {
            let (mut l, _) = log(t, &[1, 25, 30, 40, 45, 90]);
            l.got[0].cached = cached;
            l.got[0].passed_through = passed;
            let (v, problems) = report(&l, t, 7, |k| k, false, None);
            assert!(v["final"].is_null() && problems.len() == 1, "{problems:?}");
        }
        // The FFT pane was open but never showed it.
        let (mut l, _) = log(t, &[1, 25, 30, 40, 45, 90]);
        l.fft_shown.clear();
        let (_, problems) = report(&l, t, 7, |k| k, true, None);
        assert_eq!(problems.len(), 1);
    }
}
