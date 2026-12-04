//! The picture as a panel of its own: how it is viewed (pan and zoom, colour, the panes and what
//! each drew), which frame of a series is on screen, and what it shows: one output of the file's
//! graph, or two being compared with their difference, and what has arrived for them.
//!
//! The Filters panel tells it what to show (`Compare::set_probe`, `Picture::shows`); the picture
//! draws what came.

use std::time::{Duration, Instant};

use eframe::egui::{self, Key};
use fsb_engine::loader::Loaded;

use super::compare::{Compare, Shows};
use super::{cmap_picker, display, pane, view};

/// Holding Up or Down: which way, when it started and when the last frame was stepped.
#[derive(Clone, Copy)]
pub struct FrameHold {
    dir: isize,
    start: Instant,
    last: Instant,
}

/// Frames per second while Up or Down is held, after a short delay.
const HOLD_FPS: f64 = 30.0;
const HOLD_DELAY: Duration = Duration::from_millis(250);

pub struct Picture {
    pub uploaded: view::Uploaded,
    pub gpu: view::Gpu,
    /// Pan and zoom of the main image, and of the image when it is in the small pane.
    pub im: pane::PanZoom,
    pub im_small: pane::PanZoom,
    /// The FFT is in the main area and the image in the small pane.
    pub swapped: bool,
    /// Where the divider between the FFT and the image sits (Bragg), as a share of the width.
    pub beside_split: f32,
    /// Where the Divider's line sits, as a share of the picture's width.
    pub divide: f32,
    /// The picture was clicked while no tool took the click: Blink swaps on it.
    pub clicked: bool,
    /// The picture that also moves read-ahead along has been drawn this frame.
    pub primary_drawn: bool,
    /// A frame past what the graphics card holds, drawn on its own from where it lies in its series.
    pub past_frame: Option<((u64, usize, usize), fsb_engine::filters::PlaneData)>,
    /// Colour map, limits and gamma of images and of FFTs, and which is being edited.
    pub disp: display::Display,
    pub picker: cmap_picker::Picker,
    pub hover: Option<(usize, usize, f32)>,
    /// The three bytes under the pointer when the picture is in colour.
    pub hover_rgb: Option<[u8; 3]>,
    /// Which GPU drawing place each image pane has.
    pub slots: pane::PaneSlots,
    /// What each pane drew this frame, and where, for pictures of the panes.
    pub drawn: Vec<(super::compare::Part, egui::Rect, bool)>,
    /// Series: frame shown, playing, frames per second (0 = one per screen refresh), clock.
    pub frame: usize,
    pub playing: bool,
    pub fps: f32,
    pub play_clock: f64,
    /// An Up or Down key being held on a video.
    pub hold: Option<FrameHold>,
    /// The two outputs compared, the view chosen on the bar, and what has come for them.
    pub cmp: Compare,
    /// The outputs of the file's graph it shows, as the Filters panel last told it, with what
    /// they will be. None when the image's channel has no list.
    pub shows: Option<Shows>,
}

impl Picture {
    pub fn new(uploaded: view::Uploaded, gpu: view::Gpu, disp: display::Display) -> Picture {
        Picture {
            uploaded,
            gpu,
            im: pane::PanZoom::default(),
            im_small: pane::PanZoom::default(),
            swapped: false,
            beside_split: 0.5,
            divide: 0.5,
            clicked: false,
            primary_drawn: false,
            past_frame: None,
            disp,
            picker: Default::default(),
            hover: None,
            hover_rgb: None,
            slots: Default::default(),
            drawn: Vec::new(),
            frame: 0,
            playing: false,
            fps: 30.0,
            play_clock: 0.0,
            hold: None,
            cmp: Compare::default(),
            shows: None,
        }
    }

    /// Fit: the image, or the FFT when it is in the main area (`on_fft`).
    pub fn zoom_fit(&mut self, fft: &mut super::fft_pane::FftPane, on_fft: bool) {
        if on_fft {
            fft.zoom_to = Some(super::fft_pane::FftZoom::Fit);
        } else {
            self.im.fit = true;
        }
    }

    /// 1:1: one image pixel, or one FFT sample, to a pixel of the screen.
    pub fn zoom_actual(&mut self, fft: &mut super::fft_pane::FftPane, on_fft: bool, ppp: f32) {
        if on_fft {
            fft.zoom_to = Some(super::fft_pane::FftZoom::Actual);
        } else {
            self.im.actual_pixels(ppp);
        }
    }

    /// Exchange the image and the FFT. A split exchanges with the other split: the view to show
    /// in its place is given back.
    pub fn swap_views(&mut self) -> Option<super::compare::ViewMode> {
        use super::compare::ViewMode;
        match self.cmp.mode {
            ViewMode::SplitImage if self.cmp.probe.is_some() => Some(ViewMode::SplitFft),
            ViewMode::SplitFft if self.cmp.probe.is_some() => Some(ViewMode::SplitImage),
            _ => {
                self.swapped = !self.swapped;
                None
            }
        }
    }

    /// The whole image a pane of version `w` of `raw` shows, at full size: its size and pixel
    /// size, which a crop, bin or rotate changes. The pane is fitted, measured and labelled in
    /// these pixels.
    pub fn frame_info(&self, w: super::compare::Which, raw: &Loaded) -> fsb_engine::filters::ImageInfo {
        match &self.shows {
            Some(s) => s.frame_info(w, self.cmp.probe.as_ref(), raw),
            None => fsb_engine::filters::ImageInfo::of(raw),
        }
    }

    /// The view of the second half of a split, when Before and After are of different sizes or
    /// pixel sizes: `first`, the first half's, moved to the same place and zoomed to the same
    /// scale on screen. `None` when both are in the same pixels.
    pub fn split_view(&self, first: pane::PanZoom, raw: &Loaded) -> Option<pane::PanZoom> {
        self.shows.as_ref()?.split_view(first, self.cmp.probe.as_ref()?, raw)
    }

    /// The view of version `w` beside Before when it is of other pixels: `first`, Before's, moved to
    /// the same place and zoomed to the same scale on screen. `None` when both are in the same pixels.
    pub fn follow_view(&self, first: pane::PanZoom, raw: &Loaded, w: super::compare::Which) -> Option<pane::PanZoom> {
        self.shows.as_ref()?.follow_view(first, self.cmp.probe.as_ref()?, raw, w)
    }

    /// A point of version `from` at the same place of version `to`, through the crops, bins and
    /// rotations between them.
    pub fn map_between(&self, from: super::compare::Which, to: super::compare::Which, p: [f64; 2], raw: &Loaded) -> Option<[f64; 2]> {
        let probe = self.cmp.probe.as_ref()?;
        let s = self.shows.as_ref().filter(|s| s.is_of(raw))?;
        s.map(probe.out_of(from)?, probe.out_of(to)?, p)
    }

    /// A point of Before at the same place of After, or with `back` the other way.
    pub fn map_split(&self, p: [f64; 2], raw: &Loaded, back: bool) -> Option<[f64; 2]> {
        let probe = self.cmp.probe.as_ref()?;
        let s = self.shows.as_ref().filter(|s| s.is_of(raw))?;
        if back { s.map(&probe.after, &probe.before, p) } else { s.map(&probe.before, &probe.after, p) }
    }

    /// How many times larger the pixels of the result on screen are than the file's (a bin).
    pub fn result_growth(&self, raw: &Loaded) -> f64 {
        self.shows.as_ref().filter(|s| s.is_of(raw)).map_or(1.0, |s| s.end.as_ref().map_or(1.0, |e| s.growth(&s.own, e)))
    }

    /// False while frame `f` of the series `shown` is still on its way to the GPU.
    pub fn frame_on_gpu(&self, shown: Option<&Loaded>, f: usize) -> bool {
        shown.is_none_or(|s| self.gpu.drawn_frame(view::gpu_id(s), f) == f)
    }

    /// Step a playing series of `shown` on by `ms`, the time since the last frame (or one frame
    /// per refresh). `ready` says whether a frame's result is there to show. True if it moved.
    pub fn advance_play(&mut self, ctx: &egui::Context, shown: &Loaded, ms: f64, ready: &dyn Fn(usize) -> bool) -> bool {
        if !self.playing || shown.nframes < 2 {
            return false;
        }
        let nf = shown.nframes;
        let steps = if self.fps == 0.0 {
            1
        } else {
            self.play_clock += ms / 1000.0 * self.fps as f64;
            let steps = self.play_clock.floor();
            self.play_clock -= steps;
            steps as usize
        };
        // With layers on, play only through finished frames and wait at the edge.
        for _ in 0..steps {
            let next = (self.frame + 1) % nf;
            let on_gpu = self.frame_on_gpu(Some(shown), next);
            if !ready(next) || !on_gpu {
                self.play_clock = 0.0;
                ctx.request_repaint_after(play_retry(on_gpu));
                return false;
            }
            self.frame = next;
        }
        ctx.request_repaint();
        true
    }

    /// Up and Down on a video of `nf` frames: one frame per press; holding scrolls at a steady
    /// rate, waiting at the edge of what is ready (`ready`, and on the GPU).
    pub fn frame_keys(&mut self, ctx: &egui::Context, shown: Option<&Loaded>, nf: usize, ready: &dyn Fn(usize) -> bool) {
        let first = |k: Key| ctx.input(|i| i.events.iter().any(|e| matches!(e, egui::Event::Key { key, pressed: true, repeat: false, .. } if *key == k)));
        let (fd, fu) = (first(Key::ArrowDown), first(Key::ArrowUp));
        let now = Instant::now();
        if fd || fu {
            let dir = if fd { 1 } else { -1 };
            self.playing = false;
            let next = self.frame as isize + dir;
            if next >= 0 && (next as usize) < nf {
                self.frame = next as usize;
            }
            self.hold = Some(FrameHold { dir, start: now, last: now });
            ctx.request_repaint();
            return;
        }
        let Some(mut h) = self.hold else { return };
        if !ctx.input(|i| i.key_down(if h.dir > 0 { Key::ArrowDown } else { Key::ArrowUp })) {
            self.hold = None;
            return;
        }
        ctx.request_repaint_after(Duration::from_millis(8));
        if now - h.start < HOLD_DELAY {
            h.last = now;
            self.hold = Some(h);
            return;
        }
        let due = ((now - h.last).as_secs_f64() * HOLD_FPS).floor() as usize;
        if due == 0 {
            return;
        }
        h.last += Duration::from_secs_f64(due as f64 / HOLD_FPS);
        for _ in 0..due {
            let next = self.frame as isize + h.dir;
            if next < 0 || next as usize >= nf {
                break;
            }
            if !ready(next as usize) || !self.frame_on_gpu(shown, next as usize) {
                h.last = now;
                break;
            }
            self.frame = next as usize;
        }
        self.hold = Some(h);
    }
}

/// How soon playback looks again when the next frame isn't ready. A frame still being copied to
/// the GPU is moments away. A frame being processed wakes the window when it is done, and one
/// from a stopped or failed run may never come, so that case only needs a slow check.
pub fn play_retry(on_gpu: bool) -> Duration {
    Duration::from_millis(if on_gpu { 250 } else { 8 })
}
