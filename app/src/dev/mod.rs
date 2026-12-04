//! The dev build only (the `dev` feature): its command-line options, screenshots, the browsing
//! benchmark, and the hooks the window calls for the scripted checks (`--screenshot`, `--bench`,
//! `--bench-layers`, ...). Nothing here runs unless one of those options is given.
//!
//! The window reaches the dev code only through these hooks: the `dev` field of `App`, the
//! `dev_input`, `dev_frame_start` and `dev_frame_end` calls, `window_options`, `note_rect` and
//! `trace`. The checks that read a part of the window's own state are kept beside that part, each
//! behind one `cfg` line: `graph/scripts.rs`, `tools/measure_ui/scripts.rs`,
//! `out/save_ui/scripts.rs` and `fourd/bench.rs`, and the readers `spectrum_settled`, `fourd_settled`,
//! `video_settled` and `Gpu::forget`. Without the
//! feature, `off.rs` stands in for this module: the same hooks, doing nothing.

use super::*;
use std::fmt::Display;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use fsb_engine::sched::Stage;

pub(crate) mod args;
pub(crate) mod busy;
pub(crate) mod places;
pub(crate) mod trace;

use crate::fourd::bench::FourDBench;
use crate::fourd::script::FourDCheck;
use crate::spectrum::script::SpectrumCheck;
use crate::graph::graph_script::GraphBench;
use crate::graph::scripts::{PcaBench, Script, VideoBench};
use crate::out::save_ui::scripts::SaveTest;

/// What the test and timing runs keep between frames: each is there only if its option was given.
pub(crate) struct Dev {
    /// `--bench`.
    pub(crate) bench: Option<Bench>,
    /// `--screenshot`.
    pub(crate) shot: Option<Shot>,
    /// Every image switch timed, for `--bench`.
    pub(crate) switches: Vec<Switch>,
    /// `--bench-layers`, `--bench-video` and `--bench-pca`.
    pub(crate) script: Option<Script>,
    pub(crate) video: Option<VideoBench>,
    /// `--bench-graph`.
    pub(crate) graph: Option<GraphBench>,
    pub(crate) pca: Option<PcaBench>,
    /// `--bench-4d`.
    pub(crate) fourd: Option<FourDBench>,
    /// `--bench-busy`.
    pub(crate) busy: Option<busy::Busy>,
    /// `--check-4d`.
    pub(crate) fourd_check: Option<FourDCheck>,
    /// `--check-spectrum`.
    pub(crate) spectrum_check: Option<SpectrumCheck>,
    /// `--save-to`.
    pub(crate) save: Option<SaveTest>,
}

impl Dev {
    pub(crate) fn new(a: &args::DevArgs) -> Dev {
        Dev {
            bench: a.bench.clone().map(Bench::new),
            shot: a.shot.clone().map(Shot::new),
            switches: vec![],
            script: a.bench_layers.clone().map(Script::new),
            video: a.bench_video.clone().map(VideoBench::new),
            graph: a.bench_graph.clone().map(GraphBench::new),
            pca: a.bench_pca.clone().map(PcaBench::new),
            fourd: a.bench_4d.clone().map(FourDBench::new),
            busy: a.bench_busy.clone().map(|o| busy::Busy::new(o, a.busy_case.as_deref().unwrap_or(busy::CASES[0]))),
            fourd_check: a.check_4d.clone().map(FourDCheck::new),
            spectrum_check: a.check_spectrum.clone().map(SpectrumCheck::new),
            save: SaveTest::new(a),
        }
    }

    /// The folder was listed, in `ms`.
    pub(crate) fn listed(&mut self, ms: f64) {
        if let Some(b) = &mut self.bench {
            b.listed(ms);
        }
    }

    /// Where the benchmark wants the browser scrolled to, if anywhere.
    pub(crate) fn scroll_to(&self) -> Option<f32> {
        self.bench.as_ref().and_then(|b| b.scroll_y)
    }

    /// How far the browser can scroll, and where it is.
    pub(crate) fn scrolled(&mut self, max: f32, now: f32) {
        if let Some(b) = &mut self.bench {
            b.scroll_max = max;
            b.scroll_now = now;
        }
    }

    /// An image switch was timed.
    pub(crate) fn switched(&mut self, sw: Switch) {
        self.switches.push(sw);
    }
}

impl App {
    /// Before the frame sees its input: the scripted checks' pointer and key events.
    pub(crate) fn dev_input(&mut self, raw: &mut egui::RawInput) {
        self.script_events(raw);
        self.graph_script_events(raw);
        self.busy_events(raw);
        self.check_4d_events(raw);
        self.check_spectrum_events(raw);
    }

    /// At the start of each frame: the browsing benchmark, which moves the selection, the scrolling
    /// and the contrast before the frame is worked out.
    pub(crate) fn dev_frame_start(&mut self, ctx: &egui::Context) {
        self.bench_step(ctx);
    }

    /// At the start: the canvas window (`--graph-window`), drawn inside the main window when a
    /// picture of the screen is to be saved.
    pub(crate) fn dev_start_layout(&mut self) {
        if self.args.dev.shot.is_some() {
            self.ctx.set_embed_viewports(true);
        }
        if self.args.dev.graph_window {
            self.apply_layout(crate::layout::Layout::GraphWindow);
        }
    }

    /// At the end of each frame, once everything is drawn: the screenshot and the other checks.
    pub(crate) fn dev_frame_end(&mut self, ctx: &egui::Context) {
        self.shot_step(ctx);
        self.measure_demo_step();
        self.save_test_step(ctx);
        self.bench_layers_step(ctx);
        self.bench_graph_step(ctx);
        self.bench_video_step(ctx);
        self.bench_pca_step(ctx);
        self.bench_4d_step(ctx);
        self.bench_busy_step(ctx);
        self.check_4d_step(ctx);
        self.check_spectrum_step(ctx);
        if self.dev.bench.is_some() {
            ctx.request_repaint();
        }
    }
}

/// The window's options: a timing run measures real frame times, not the monitor's refresh.
pub(crate) fn window_options(a: &args::DevArgs, opts: &mut eframe::NativeOptions) {
    if a.timed() || a.unpaced {
        opts.wgpu_options.surface.present_mode = wgpu::PresentMode::AutoNoVsync;
    }
}

/// Where a control is, for the scripted checks (`places`).
pub(crate) fn note_rect(name: impl Display, r: egui::Rect) {
    places::note(name, r);
}

// ---------------------------------------------------------------- screenshots

pub(crate) struct Shot {
    pub(crate) path: PathBuf,
    /// Frames drawn in a row with everything ready, and when the first of them was.
    pub(crate) frames_ready: u32,
    pub(crate) ready_since: Option<Instant>,
    /// When the wait began, for its limit.
    pub(crate) started: Instant,
    pub(crate) asked: bool,
    pub(crate) done: Arc<AtomicBool>,
}

impl Shot {
    pub(crate) fn new(path: PathBuf) -> Self {
        Shot { path, frames_ready: 0, ready_since: None, started: Instant::now(), asked: false, done: Arc::new(AtomicBool::new(false)) }
    }
}

/// With everything ready, the screenshot waits this many frames more, and at least this long:
/// with no screen connected the frames aren't held to its rate and pass in moments, while a panel
/// sliding shut takes the time it takes.
const SHOT_FRAMES: u32 = 15;
const SHOT_STILL: Duration = Duration::from_millis(300);
/// The screenshot is taken after this long whatever is still going on, with a line saying what.
const SHOT_LIMIT: Duration = Duration::from_secs(60);

/// What the screenshot does this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ShotNow {
    Wait,
    Take,
    /// Take it although something never became ready.
    GiveUp,
}

/// `frames` drawn in a row with everything ready, the first of them `still` ago (none: something
/// isn't ready), `waited` since the start.
fn shot_now(frames: u32, still: Option<Duration>, waited: Duration) -> ShotNow {
    if still.is_some_and(|t| frames > SHOT_FRAMES && t >= SHOT_STILL) {
        ShotNow::Take
    } else if waited >= SHOT_LIMIT {
        ShotNow::GiveUp
    } else {
        ShotNow::Wait
    }
}

pub(crate) fn save_png(path: &Path, img: &egui::ColorImage) {
    let [w, h] = img.size;
    let mut rgb = Vec::with_capacity(w * h * 3);
    for c in &img.pixels {
        rgb.extend_from_slice(&[c.r(), c.g(), c.b()]);
    }
    if let Ok(f) = std::fs::File::create(path) {
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
        enc.set_color(png::ColorType::Rgb);
        if let Ok(mut wr) = enc.write_header() {
            let _ = wr.write_image_data(&rgb);
        }
    }
}

impl App {
    /// What the screenshot is still waiting for, in the words of its message: nothing once the
    /// picture is final.
    fn shot_waiting(&self) -> Vec<&'static str> {
        // Nothing to wait for: no folder open, or one with no images.
        if self.browser.sel.is_none() && !self.browser.loading && self.browser.order.is_empty() {
            return Vec::new();
        }
        let vis_ready = !self.browser.view_rows.is_empty()
            && self.browser.visible.clone().all(|q| {
                self.browser.order.get(q).map(|&i| &self.browser.files[i]).is_some_and(|e| e.online || self.browser.tiles.get(&e.key).is_some_and(|t| t.err.is_some() || (t.tex.is_some() && t.tex_stage == Stage::Final)))
            });
        // The selected file's image on screen: a series with every frame read and on the
        // graphics card, and its filters run on all of them.
        let shown = self.shown.as_ref().filter(|s| self.sel_entry().is_some_and(|e| e.key == s.key) && s.channel == self.channel);
        let on_card = |s: &Arc<Loaded>| !self.pic.gpu.busy.load(Ordering::Relaxed) && self.pic.gpu.cache.lock().unwrap().get(&picture::view::gpu_id(s)).is_some_and(|g| g.nframes == s.nframes);
        // The profiles under an FFT in the main area are made after it, in the background.
        let profiles = self.pic.drawn.iter().all(|(part, rect, in_main)| match part {
            picture::compare::Part::Fft(w) if picture::fft_pane::picture_and_strip(*rect, *in_main).1.is_some() => self.fft.shown_of(*w).is_none_or(|m| m.polar().is_some() || m.polar_impossible()),
            _ => true,
        });
        [
            (vis_ready, "the thumbnails"),
            (self.pending.is_none() && !self.browser.order.is_empty(), "the image"),
            (shown.is_none_or(|s| s.complete), "the series' frames to be read"),
            (shown.is_none_or(on_card), "the copy to the graphics card"),
            (self.layers.settled(&self.pic.cmp) && !self.layers.tool_busy(), "the filters"),
            (shown.is_none_or(|s| self.layers.video_settled(s)), "the filters on the series' frames"),
            (self.fft.settled() && !self.fft.worker.busy(), "the FFT"),
            (profiles, "the profiles under the FFT"),
            (self.spectrum_settled(), "the spectrum view"),
            (self.fourd_settled(), "the 4D view"),
        ]
        .into_iter()
        .filter_map(|(ready, what)| (!ready).then_some(what))
        .collect()
    }

    /// Take the screenshot once the visible thumbnails are final, the image is drawn and nothing
    /// for it is still being read or made (`shot_waiting`), and that has held for a moment.
    pub(crate) fn shot_step(&mut self, ctx: &egui::Context) {
        if self.dev.shot.is_none() {
            return;
        }
        let waiting = self.shot_waiting();
        let Some(s) = &mut self.dev.shot else { return };
        if s.done.load(Ordering::Relaxed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        let now = Instant::now();
        if waiting.is_empty() {
            s.frames_ready += 1;
            s.ready_since.get_or_insert(now);
        } else {
            s.frames_ready = 0;
            s.ready_since = None;
        }
        let what = shot_now(s.frames_ready, s.ready_since.map(|t| now - t), now - s.started);
        if what != ShotNow::Wait && !s.asked {
            if what == ShotNow::GiveUp {
                let still = if waiting.is_empty() { "the picture to stay as it is".to_string() } else { waiting.join(", ") };
                eprintln!("Screenshot taken after {} s without waiting any longer for: {still}", SHOT_LIMIT.as_secs());
            }
            s.asked = true;
            let (p, d) = (s.path.clone(), s.done.clone());
            ctx.request_screenshot(move |img| {
                save_png(&p, &img);
                d.store(true, Ordering::Relaxed);
            });
        }
        // Frames keep coming while it waits, whether or not anything else asks for them.
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_screenshot_waits_for_frames_and_for_time_but_not_for_ever() {
        let ms = Duration::from_millis;
        // Ready for long enough in frames and in time.
        assert_eq!(shot_now(SHOT_FRAMES + 1, Some(SHOT_STILL), ms(900)), ShotNow::Take);
        // The frames passed in moments (no screen connected): the time is waited for too.
        assert_eq!(shot_now(5000, Some(ms(20)), ms(900)), ShotNow::Wait);
        // Slow frames: the time alone isn't enough.
        assert_eq!(shot_now(3, Some(ms(800)), ms(900)), ShotNow::Wait);
        // Something not ready: waited for, up to the limit.
        assert_eq!(shot_now(0, None, ms(900)), ShotNow::Wait);
        assert_eq!(shot_now(0, None, SHOT_LIMIT), ShotNow::GiveUp);
        assert_eq!(shot_now(2, Some(ms(10)), SHOT_LIMIT), ShotNow::GiveUp);
    }
}

// ---------------------------------------------------------------- benchmark

#[derive(PartialEq, Clone, Copy, Debug)]
pub(crate) enum Step {
    WaitList,
    Cold,
    Warm,
    Minis,
    Scroll,
    Settle,
    FlickPaced,
    FlickHeld,
    Contrast,
    Play,
    Done,
}

pub(crate) struct Bench {
    pub(crate) out: PathBuf,
    pub(crate) step: Step,
    pub(crate) t_step: Instant,
    pub(crate) t_any: Option<f64>,
    pub(crate) step_frames: u32,
    pub(crate) i: usize,
    pub(crate) next_at: Instant,
    pub(crate) scroll_y: Option<f32>,
    pub(crate) scroll_max: f32,
    pub(crate) scroll_now: f32,
    pub(crate) frame_log: Vec<(f64, f64, usize, usize, usize)>,
    pub(crate) parts_log: Vec<[f64; 5]>,
    pub(crate) slow: Vec<serde_json::Value>,
    pub(crate) res: serde_json::Map<String, serde_json::Value>,
    pub(crate) switch_base: usize,
    /// Which way the stepping goes: towards whichever end has more files (+1 forward, -1 back),
    /// so a short folder still gets its presses.
    pub(crate) dir: isize,
}

impl Bench {
    pub(crate) fn new(out: PathBuf) -> Self {
        Bench {
            out,
            step: Step::WaitList,
            t_step: Instant::now(),
            t_any: None,
            step_frames: 0,
            i: 0,
            next_at: Instant::now(),
            scroll_y: None,
            scroll_max: 0.0,
            scroll_now: 0.0,
            frame_log: vec![],
            parts_log: vec![],
            slow: vec![],
            res: Default::default(),
            switch_base: 0,
            dir: 1,
        }
    }
    pub(crate) fn listed(&mut self, ms: f64) {
        self.res.insert("list_ms".into(), ms.into());
    }
}

pub(crate) fn stats_json(v: &[f64]) -> serde_json::Value {
    if v.is_empty() {
        return serde_json::Value::Null;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let q = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
    serde_json::json!({"n": s.len(), "median": q(0.5), "p95": q(0.95), "max": q(1.0), "mean": s.iter().sum::<f64>() / s.len() as f64})
}

impl App {
    /// Tiles on screen: (count, with any picture, with the final full-size picture,
    /// with a full-size picture of any stage).
    pub(crate) fn vis_counts(&self) -> (usize, usize, usize, usize) {
        let mut any = 0;
        let mut fin = 0;
        let mut full = 0;
        let mut n = 0;
        for q in self.browser.visible.clone() {
            let Some(e) = self.browser.entry_at(q) else { continue };
            n += 1;
            if e.online {
                any += 1;
                fin += 1;
                full += 1;
                continue;
            }
            let t = self.browser.tiles.get(&e.key);
            let err = t.is_some_and(|t| t.err.is_some());
            let tex = t.is_some_and(|t| t.tex.is_some());
            if err || tex || self.browser.atlas.uv(e.key).is_some() {
                any += 1;
            }
            if err || tex {
                full += 1;
            }
            if err || t.is_some_and(|t| t.tex.is_some() && t.tex_stage == Stage::Final) {
                fin += 1;
            }
        }
        (n, any, fin, full)
    }

    pub(crate) fn bench_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.dev.bench.take() else { return };
        let now = Instant::now();
        let el = now.duration_since(b.t_step).as_secs_f64() * 1e3;
        b.step_frames += 1;
        let (n, any, fin, full) = self.vis_counts();
        let frame_ms = self.timing.frame_ms.back().copied().unwrap_or(0.0);
        let ui_ms = self.timing.ui_ms.back().copied().unwrap_or(0.0);
        let next = |b: &mut Bench, s: Step| {
            b.step = s;
            b.t_step = Instant::now();
            b.t_any = None;
            b.step_frames = 0;
            b.i = 0;
            b.frame_log.clear();
        };
        match b.step {
            Step::WaitList => {
                if let (Some(a), Some(f)) = (self.timing.first_ui_ms, self.timing.first_frame_ms) {
                    b.res.insert("startup_first_ui_ms".into(), a.into());
                    b.res.insert("startup_first_frame_ms".into(), f.into());
                    b.res.insert("startup_window_and_gpu_ready_ms".into(), self.timing.t_window_gpu_ms.into());
                }
                if !self.browser.order.is_empty() && !self.browser.visible.is_empty() {
                    b.res.insert("files".into(), self.browser.order.len().into());
                    b.res.insert("open_to_listed_ms".into(), self.browser.open_at.map_or(0.0, |t| (now - t).as_secs_f64() * 1e3).into());
                    let t_open = self.browser.open_at.map_or(0.0, |t| (now - t).as_secs_f64() * 1e3);
                    next(&mut b, Step::Cold);
                    b.res.insert("cold_open_offset_ms".into(), t_open.into());
                }
            }
            Step::Cold | Step::Warm => {
                if any == n && b.t_any.is_none() {
                    b.t_any = Some(el);
                }
                if fin == n && n > 0 {
                    let name = if b.step == Step::Cold { "thumbs_empty_cache" } else { "thumbs_warm_cache" };
                    b.res.insert(name.into(), serde_json::json!({"visible": n, "all_shown_ms": b.t_any, "all_final_ms": el}));
                    if b.step == Step::Cold {
                        // Second pass: forget every picture in memory; the disk cache stays.
                        // Forget the on-screen pictures only, so the background pass is not redone.
                        for q in self.browser.visible.clone() {
                            if let Some(k) = self.browser.entry_at(q).map(|e| e.key) {
                                self.browser.tiles.remove(&k);
                                self.browser.sched.forget(k);
                            }
                        }
                        self.browser.want_sig = (usize::MAX, 0, 0);
                        next(&mut b, Step::Warm);
                    } else {
                        next(&mut b, Step::Minis);
                    }
                } else if el > 60_000.0 {
                    b.res.insert("thumbs_timeout".into(), true.into());
                    next(&mut b, Step::Scroll);
                }
            }
            Step::Minis => {
                // Wait until every readable file has a small picture (ready for flinging).
                let missing = self.browser.order.iter().filter(|&&i| {
                    let e = &self.browser.files[i];
                    !e.online && self.browser.atlas.uv(e.key).is_none() && !self.browser.tiles.get(&e.key).is_some_and(|t| t.err.is_some())
                }).count();
                if missing == 0 || el > 20_000.0 {
                    let since_open = self.browser.open_at.map_or(0.0, |t| (now - t).as_secs_f64() * 1e3);
                    b.res.insert("all_small_pictures_ready_ms_after_open".into(), serde_json::json!({"ms": since_open, "missing": missing}));
                    next(&mut b, Step::Scroll);
                    b.scroll_y = Some(0.0);
                }
            }
            Step::Scroll => {
                // Scroll at 3000 points per second, timed by the clock, to the end or for 4 s.
                b.frame_log.push((frame_ms, ui_ms, n, any, full));
                b.parts_log.push(self.timing.parts);
                let speed = self.args.dev.scroll_speed.unwrap_or(3000.0);
                let y = (el / 1000.0 * speed) as f32;
                b.scroll_y = Some(y);
                if (y > b.scroll_max + 10.0 && b.step_frames > 5) || el > 4000.0 {
                    let fr: Vec<f64> = b.frame_log.iter().skip(2).map(|f| f.0).collect();
                    let um: Vec<f64> = b.frame_log.iter().skip(2).map(|f| f.1).collect();
                    let tiles: usize = b.frame_log.iter().map(|f| f.2).sum();
                    let shown: usize = b.frame_log.iter().map(|f| f.3).sum();
                    let full_n: usize = b.frame_log.iter().map(|f| f.4).sum();
                    b.res.insert("scroll".into(), serde_json::json!({
                        "speed_points_per_s": self.args.dev.scroll_speed.unwrap_or(3000.0), "duration_ms": el, "distance_points": b.scroll_now,
                        "frame_ms": stats_json(&fr), "ui_ms": stats_json(&um),
                        "tiles_with_picture_fraction": if tiles > 0 { shown as f64 / tiles as f64 } else { 0.0 },
                        "tiles_with_full_size_picture_fraction": if tiles > 0 { full_n as f64 / tiles as f64 } else { 0.0 },
                        "ui_parts_ms": (["results", "menu_status", "side_bar", "inspector_image", "scheduling"].iter().enumerate().map(|(i, n)| (n.to_string(), stats_json(&b.parts_log.iter().map(|p| p[i]).collect::<Vec<_>>()))).collect::<serde_json::Map<_, _>>()),
                        "mode": if self.browser.grid { "grid" } else { "list" }, "tile_points": self.browser.tile_px,
                    }));
                    b.scroll_y = Some(0.0);
                    next(&mut b, Step::Settle);
                    // Jump to the middle of the folder, first forgetting it: in a short folder the
                    // read-ahead holds it already, and the jump would not be cold.
                    let n_before = self.dev.switches.len();
                    let to = self.browser.order.len() / 2;
                    if Some(to) != self.browser.sel {
                        if let Some(k) = self.browser.entry_at(to).map(|e| e.key) {
                            self.loader.forget(k);
                            self.pic.gpu.forget(k);
                        }
                    }
                    self.select(to);
                    b.i = n_before;
                }
            }
            Step::Settle => {
                b.scroll_y = None;
                if (self.pending.is_none() && self.shown.is_some() && el > 1500.0) || el > 10_000.0 {
                    if let Some(sw) = self.dev.switches.get(b.i) {
                        b.res.insert("jump_to_image_not_read_ahead".into(), serde_json::json!({"key_to_drawn_ms": sw.ms, "read_ms": sw.read_ms, "upload_ms": sw.upload_ms, "size": format!("{}x{}", sw.w, sw.h)}));
                    }
                    b.switch_base = self.dev.switches.len();
                    next(&mut b, Step::FlickPaced);
                    b.next_at = Instant::now();
                }
            }
            Step::FlickPaced | Step::FlickHeld => {
                let paced = b.step == Step::FlickPaced;
                let (gap, count) = if paced { (400, 20usize) } else { (33, 40usize) };
                if now >= b.next_at {
                    let len = self.browser.order.len();
                    if b.i == 0 {
                        let s = self.browser.sel.unwrap_or(0);
                        b.dir = if len.saturating_sub(1).saturating_sub(s) >= s { 1 } else { -1 };
                    }
                    let to = self.browser.sel.and_then(|s| s.checked_add_signed(b.dir)).filter(|t| *t < len);
                    if b.i < count && to.is_some() {
                        self.select(to.unwrap());
                        b.i += 1;
                        b.next_at = now + Duration::from_millis(gap);
                    } else if self.pending.is_none() || el > 30_000.0 {
                        let sw: Vec<Switch> = self.dev.switches[b.switch_base..].to_vec();
                        let ms: Vec<f64> = sw.iter().map(|s| s.ms).collect();
                        let pre: Vec<f64> = sw.iter().filter(|s| s.preloaded).map(|s| s.ms).collect();
                        let cold: Vec<f64> = sw.iter().filter(|s| !s.preloaded).map(|s| s.ms).collect();
                        let up: Vec<f64> = sw.iter().map(|s| s.upload_ms).collect();
                        let rd: Vec<f64> = sw.iter().map(|s| s.read_ms).collect();
                        let mut sizes: Vec<String> = sw.iter().map(|s| format!("{}x{}", s.w, s.h)).collect();
                        sizes.sort();
                        sizes.dedup();
                        b.res.insert(if paced { "flick_every_400ms" } else { "flick_held_key_30_per_s" }.into(), serde_json::json!({
                            "presses": b.i, "shown": sw.len(), "image_sizes": sizes, "folder_too_short": b.i < count, "backwards": b.dir < 0,
                            "key_to_drawn_ms": stats_json(&ms), "read_ahead_hits_ms": stats_json(&pre), "not_read_ahead_ms": stats_json(&cold),
                            "upload_ms": stats_json(&up), "read_ms": stats_json(&rd),
                        }));
                        if paced {
                            b.switch_base = self.dev.switches.len();
                            next(&mut b, Step::FlickHeld);
                            b.next_at = Instant::now();
                        } else {
                            next(&mut b, Step::Contrast);
                        }
                    }
                }
            }
            Step::Contrast => {
                // Drag the contrast limits and gamma every frame for 3 s.
                b.frame_log.push((frame_ms, ui_ms, 0, 0, 0));
                if frame_ms > 20.0 {
                    b.slow.push(serde_json::json!({"at_ms": el, "frame_ms": frame_ms, "ui_ms": ui_ms, "parts": self.timing.parts}));
                }
                let t = el / 1000.0;
                self.pic.disp.image.lo_pct = (2.0 + 2.0 * (t * 3.0).sin()) as f32;
                self.pic.disp.image.hi_pct = (98.0 + 1.5 * (t * 2.0).cos()) as f32;
                self.pic.disp.image.gamma = (1.0 + 0.5 * (t * 1.3).sin()) as f32;
                if el > 3000.0 {
                    let fr: Vec<f64> = b.frame_log.iter().skip(2).map(|f| f.0).collect();
                    let um: Vec<f64> = b.frame_log.iter().skip(2).map(|f| f.1).collect();
                    let sz = self.shown.as_ref().map(|s| format!("{}x{}", s.meta.w, s.meta.h));
                    b.res.insert("contrast_drag".into(), serde_json::json!({"image": sz, "slow_frames": b.slow.clone(), "frame_ms": stats_json(&fr), "ui_ms": stats_json(&um)}));
                    let series = self.shown.as_ref().is_some_and(|s| s.meta.frames > 1);
                    next(&mut b, if series { Step::Play } else { Step::Done });
                }
            }
            Step::Play => {
                // Wait for the whole series (read and on the GPU), then play it as fast as the
                // screen allows for 3 s.
                let s = self.shown.clone().unwrap();
                if b.i == 0 {
                    if s.complete && self.pending.is_none() && el > 300.0 {
                        b.i = 1;
                        b.t_step = Instant::now();
                        b.frame_log.clear();
                        self.pic.fps = 0.0;
                        self.pic.playing = true;
                        b.res.insert("series_read".into(), serde_json::json!({"frames": s.nframes, "size": format!("{}x{}", s.meta.w, s.meta.h), "read_ms": s.read_ms, "wait_ms": el}));
                        b.switch_base = self.frames_played as usize;
                    } else if el > 60_000.0 {
                        b.res.insert("series_timeout".into(), true.into());
                        next(&mut b, Step::Done);
                    }
                } else {
                    b.frame_log.push((frame_ms, ui_ms, 0, 0, 0));
                    if el > 3000.0 {
                        self.pic.playing = false;
                        let fr: Vec<f64> = b.frame_log.iter().skip(2).map(|f| f.0).collect();
                        let played = self.frames_played as usize - b.switch_base;
                        b.res.insert("play_every_refresh".into(), serde_json::json!({"frames_shown_per_s": played as f64 / (el / 1000.0), "frame_ms": stats_json(&fr)}));
                        next(&mut b, Step::Done);
                    }
                }
            }
            Step::Done => {
                let st = self.browser.stats;
                b.res.insert("thumb_jobs".into(), serde_json::json!({
                    "cache_hits": st.cache_hits, "rough": st.rough, "full": st.full, "failed": st.failed,
                    "ms_per_cache_hit": st.ms_cache / st.cache_hits.max(1) as f64,
                    "ms_per_rough": st.ms_rough / st.rough.max(1) as f64, "ms_per_full": st.ms_full / st.full.max(1) as f64,
                }));
                b.res.insert("folder".into(), self.browser.folder.as_ref().map(|f| f.to_string_lossy().into_owned()).into());
                b.res.insert("recursive".into(), self.browser.recursive.into());
                let ws = ctx.content_rect();
                b.res.insert("window_points".into(), format!("{:.0}x{:.0} at {:.2} px/pt", ws.width(), ws.height(), ctx.pixels_per_point()).into());
                let s = serde_json::to_string_pretty(&serde_json::Value::Object(b.res.clone())).unwrap();
                let _ = std::fs::write(&b.out, &s);
                println!("{s}");
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        self.dev.bench = Some(b);
    }
}
