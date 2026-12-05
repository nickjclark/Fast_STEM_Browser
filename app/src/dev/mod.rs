//! The dev build only (the `dev` feature): its command-line options and the screenshot
//! (`--screenshot`). Nothing here runs unless one of those options is given. Without the feature,
//! `off.rs` stands in for this module: the same hooks, doing nothing.

use super::*;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use fsb_engine::sched::Stage;

pub(crate) mod args;

/// What the dev build keeps between frames.
pub(crate) struct Dev {
    /// `--screenshot`.
    pub(crate) shot: Option<Shot>,
}

impl Dev {
    pub(crate) fn new(a: &args::DevArgs) -> Dev {
        Dev { shot: a.shot.clone().map(Shot::new) }
    }
}

impl App {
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

    /// At the end of each frame, once everything is drawn: the screenshot.
    pub(crate) fn dev_frame_end(&mut self, ctx: &egui::Context) {
        self.shot_step(ctx);
    }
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
