//! The one place where the out panel meets the rest of the window. What the panel's structs read
//! comes in as an [`ExportSource`], built from the window's fields each time; what they need the
//! window to make (what is selected, a picture of a pane) comes out as an event, answered here.

use std::sync::Arc;

use eframe::egui::{self, Rect};
use fsb_engine::export::Capture;
use fsb_engine::filters::ImageInfo;
use fsb_engine::loader::Loaded;
use fsb_engine::{Look, Mode};

use crate::App;
use crate::browse::Browser;
use crate::graph::LayerPanel;
use crate::out::figure::FigureEvent;
use crate::out::pane_export::{FftPanel, ImagePanel, Limits, Panel, Picture, PolarPanel, STILL_WORKING, Wanted, order_panels, panel_label};
use crate::out::save_ui::SaveEvent;
use crate::out::video_out::VideoEvent;
use crate::picture::compare::{self, Part, Which};
use crate::picture::display::Slot;
use crate::picture::fft_pane::unit_of;
use crate::picture::panel::Picture as Pic;
use crate::picture::polar_view::picture_size;
use crate::style::Pal;

/// The colour picture on screen, if what is shown is one.
pub(crate) enum Colour {
    /// What is shown is not a colour picture.
    Off,
    /// A colour picture that is not yet finished.
    Pending,
    Ready(Arc<fsb_engine::graph::Rgba>),
}

/// What the out panel reads from the window, for one frame.
pub(crate) struct ExportSource<'a> {
    pub ctx: &'a egui::Context,
    pub pal: Pal,
    pub layers: &'a LayerPanel,
    pub pic: &'a Pic,
    pub browser: &'a Browser,
    /// The image on screen, whole or not yet.
    pub shown: Option<&'a Arc<Loaded>>,
    pub channel: usize,
    pub colour: Colour,
    /// A 4D or spectrum view is on, and the picture beside it is not yet the finished result.
    pub scan_on: bool,
    pub scan_pending: bool,
}

/// Builds an [`ExportSource`] from the window's fields, which leaves the out panel's own fields
/// free to be changed meanwhile.
macro_rules! export_source {
    ($s:expr) => {
        export_source!($s, &$s.ctx)
    };
    ($s:expr, $ctx:expr) => {{
        let scan_on = $s.fourd_on() || $s.spectrum_on();
        let scan_pending = scan_on && $s.layers.scan_now().is_some_and(|n| !n.full);
        let colour = if $s.layers.colour_picture() { $s.layers.colour.finished().cloned().map_or(Colour::Pending, Colour::Ready) } else { Colour::Off };
        ExportSource { ctx: $ctx, pal: $s.pal, layers: &$s.layers, pic: &$s.pic, browser: &$s.browser, shown: $s.shown.as_ref(), channel: $s.channel, colour, scan_on, scan_pending }
    }};
}

impl ExportSource<'_> {
    fn selected_key(&self) -> Option<u64> {
        self.browser.sel_entry().map(|e| e.key)
    }

    /// The image on screen when it is whole and is the selected file's, which is what Save takes.
    pub(crate) fn shown_for_save(&self) -> Option<Arc<Loaded>> {
        let selected = self.selected_key();
        self.shown.cloned().filter(|s| s.complete && s.channel == self.channel && selected == Some(s.key))
    }

    /// The selected file's image is on screen but not yet whole.
    pub(crate) fn still_reading(&self) -> bool {
        let selected = self.selected_key();
        self.shown.is_some_and(|s| Some(s.key) == selected && s.channel == self.channel && !s.complete)
    }

    /// The picture is of a 4D scan or a spectrum image and is not yet the finished result.
    pub(crate) fn scan_result_pending(&self) -> bool {
        self.scan_pending
    }

    /// How an image that isn't on screen is coloured when saved: the image's own map, gamma and
    /// scale, plain or log. Its limits come from the data saved.
    pub(crate) fn unseen_look(&self) -> Look {
        let l = self.pic.disp.image;
        Look { map: l.cmap, lo: 0.0, hi: 0.0, gamma: l.gamma, mode: if l.log { Mode::Log } else { Mode::Plain } }
    }

    /// How Batch saves pictures: the image's colour map, gamma and scale (plain or log), with
    /// each file's limits at the percentiles on screen.
    pub(crate) fn batch_look(&self) -> fsb_engine::export::Look {
        fsb_engine::export::Look { look: self.unseen_look(), scale_bar: true, percentiles: Some((self.pic.disp.image.lo_pct as f64, self.pic.disp.image.hi_pct as f64)) }
    }

    /// Threads for saving: half the processor's.
    pub(crate) fn batch_threads(&self) -> usize {
        let cores = fsb_engine::lanes::cores();
        (cores / 2).max(1)
    }

    /// The name of the image shown, to find the same image in other files.
    pub(crate) fn shown_channel_name(&self) -> Option<String> {
        self.shown.and_then(|s| s.meta.channels.get(s.channel).cloned())
    }

    /// The ticked files in the browser's order.
    pub(crate) fn ticked_files(&self) -> Vec<std::path::PathBuf> {
        let mut v: Vec<std::path::PathBuf> = self.browser.files.iter().map(|e| e.path.clone()).filter(|p| self.browser.ticked.contains(p)).collect();
        v.dedup();
        v
    }
}

impl App {
    pub(crate) fn ticked_files(&self) -> Vec<std::path::PathBuf> {
        export_source!(self).ticked_files()
    }

    pub(crate) fn batch_look(&self) -> fsb_engine::export::Look {
        export_source!(self).batch_look()
    }

    pub(crate) fn batch_threads(&self) -> usize {
        export_source!(self).batch_threads()
    }

    pub(crate) fn shown_channel_name(&self) -> Option<String> {
        export_source!(self).shown_channel_name()
    }

    pub(crate) fn shown_for_save(&self) -> Option<Arc<Loaded>> {
        export_source!(self).shown_for_save()
    }

    pub(crate) fn open_batch(&mut self) {
        let src = export_source!(self);
        self.out.batch.open(&src);
    }

    pub(crate) fn batch_window(&mut self, ctx: &egui::Context) {
        let src = export_source!(self, ctx);
        self.out.batch.window(&src);
    }

    /// Open the save options window for `kind`.
    pub(crate) fn open_save(&mut self, kind: crate::out::save_ui::Kind) {
        let event = {
            let src = export_source!(self);
            self.out.save.open_save(kind, &src)
        };
        if let Some(e) = event {
            self.save_event(e);
        }
    }

    /// Once a frame: follow the dialog and the save, and draw their windows.
    pub(crate) fn save_step(&mut self, ctx: &egui::Context) {
        let events = {
            let src = export_source!(self, ctx);
            self.out.save.step(&src)
        };
        for e in events {
            self.save_event(e);
        }
        let src = export_source!(self, ctx);
        self.out.save.windows(&src);
    }

    fn save_event(&mut self, event: SaveEvent) {
        match event {
            SaveEvent::Capture(kind) => {
                let capture = self.capture();
                let src = export_source!(self);
                self.out.save.captured(kind, capture, &src);
            }
            SaveEvent::Carry(wanted) => self.carry_out(wanted),
        }
    }

    pub(crate) fn figure_window(&mut self, ctx: &egui::Context) {
        let event = {
            let src = export_source!(self, ctx);
            self.out.figure.window(&src)
        };
        if let Some(FigureEvent::Draw(to)) = event {
            match self.figure_panel() {
                Err(e) => self.out.figure.say(e),
                Ok(panel) => {
                    let src = export_source!(self, ctx);
                    self.out.figure.start(panel, to, &src);
                }
            }
        }
    }

    pub(crate) fn video_out_window(&mut self, ctx: &egui::Context) {
        let event = {
            let src = export_source!(self, ctx);
            self.out.video.window(&src)
        };
        if let Some(VideoEvent::Pick) = event {
            let capture = self.capture();
            let src = export_source!(self, ctx);
            self.out.video.pick(capture, &src);
        }
    }

    /// Ask where to save `text`, offering `<image name>_<what>.csv` beside the image.
    pub(crate) fn save_csv(&mut self, what: &str, text: String) {
        let src = export_source!(self);
        self.out.csv.save(what, text, &src);
    }

    /// Once a frame: say how each CSV save went, a failure as an error.
    pub(crate) fn csv_step(&mut self) {
        for (text, failed) in self.out.csv.finished() {
            self.out.save.message = Some((text, failed, std::time::Instant::now()));
        }
    }

    /// The main area's image as it is on screen now, ready to draw at any size.
    fn figure_panel(&mut self) -> Result<Panel, String> {
        let part = self.pic.drawn.iter().find(|d| matches!(d.0, Part::Image(_)) && d.2).map(|d| d.0).ok_or("No image on screen")?;
        let mut p = self.panel_of(part)?;
        p.label = None;
        Ok(p)
    }

    /// Copy what is selected now: the image, frame, channel, layers and how it looks.
    pub(crate) fn capture(&mut self) -> Option<Capture> {
        let s = self.shown_for_save()?;
        let frame = self.pic.frame.min(s.nframes.saturating_sub(1));
        let info = ImageInfo::of(&s);
        let base = self.layers.base_image(&s);
        let d = self.layers.display_stats(&base);
        // As the main view colours it: on a log scale if that is on, about zero in its own map
        // for a signed result.
        let look = self.colours(self.image_limits(&d, crate::picture::compare::Which::Final));
        let cores = fsb_engine::lanes::cores();
        // What the picture shows, and the other outputs that can be saved from it.
        let residual = self.pic.cmp.probe.is_some() && self.pic.cmp.mode == crate::picture::compare::ViewMode::Residual;
        let for_saving = self.layers.save_choices((s.key, s.channel), &info.channels, residual);
        let (graph, keys, line_end) = (for_saving.graph, for_saving.keys, for_saving.line_end);
        let out = for_saving.choices.get(for_saving.shown).map_or_else(|| line_end.clone(), |c| c.1.clone());
        let total_frames = s.meta.frames.max(s.nframes);
        let file = fsb_engine::graph::FileId { key: s.key, path: s.path.clone(), version: s.version };
        let files = fsb_engine::export::held_files_with(&file, &keys, &info, total_frames, s.data.clone(), &self.layers.scan_outputs());
        let outs: Vec<fsb_engine::graph::OutRef> = for_saving.choices.iter().map(|c| c.1.clone()).collect();
        let held = self.layers.held_outputs(&graph, &outs);
        let unseen = export_source!(self).unseen_look();
        Some(Capture {
            file: s.path.clone(),
            file_key: s.key,
            channel: s.channel,
            frame,
            nframes: s.nframes,
            info,
            data: s.data.clone(),
            graph,
            out,
            line_end,
            choices: for_saving.choices,
            files,
            following: Some(file),
            finished: self.layers.finished_frames(s.nframes),
            held,
            total_frames,
            shows_processed: self.layers.showing_processed(),
            look,
            unseen,
            removed: fsb_engine::Look { map: self.pic.disp.image.residual.cmap, lo: 0.0, hi: 0.0, gamma: self.pic.disp.image.residual.gamma, mode: fsb_engine::Mode::Diverging },
            percentiles: (self.pic.disp.image.lo_pct as f64, self.pic.disp.image.hi_pct as f64),
            threads: (cores / 2).max(1),
            // A 4D file's image is made from its patterns: saved from memory, under its name.
            made: if self.fourd_on() { self.fourd_image_name() } else if self.spectrum_on() { self.spectrum_image_name() } else { None },
            pixel_size: self.loader.get(s.key, s.channel).and_then(|r| r.ok()).and_then(|own| self.hand_scales.of(&own)),
            own_type: s.meta.dtype.clone(),
        })
    }

    /// The FFT's limits, for the FFT pane, the log-polar view and export.
    pub(crate) fn fft_limits(&self, levels: fsb_engine::filters::fft_view::Levels, signed: bool) -> Limits {
        let look = self.pic.disp.fft;
        let l = look.limits();
        if signed {
            let limit = levels.limit * look.residual.limit;
            Limits { lo: -limit, hi: limit, gamma: look.residual.gamma, mode: Mode::Diverging, slot: Slot::FftResidual, map: None }
        } else if look.log {
            let s = levels.log_max - levels.log_min;
            Limits { lo: levels.log_min + l.lo * s, hi: levels.log_min + l.hi * s, gamma: l.gamma, mode: Mode::Log, slot: Slot::Fft, map: None }
        } else {
            let s = levels.max - levels.min;
            Limits { lo: levels.min + l.lo * s, hi: levels.min + l.hi * s, gamma: l.gamma, mode: Mode::Plain, slot: Slot::Fft, map: None }
        }
    }

    /// The image's limits from its statistics, for the main area and export.
    pub(crate) fn image_limits(&self, d: &crate::graph::Stats, which: Which) -> Limits {
        let look = self.pic.disp.image;
        if which == Which::Residual {
            let limit = compare::residual_limit(&d.sorted) * look.residual.limit;
            Limits { lo: -limit, hi: limit, gamma: look.residual.gamma, mode: Mode::Diverging, slot: Slot::ImageResidual, map: None }
        } else if let fsb_engine::filters::Shading::Signed(map) = self.layers.shading_for(which) {
            // A signed result (Strain's strains and rotation): centred on zero in its own map, with
            // the residual's limit and gamma.
            let limit = compare::residual_limit(&d.sorted) * look.residual.limit;
            Limits { lo: -limit, hi: limit, gamma: look.residual.gamma, mode: Mode::Diverging, slot: Slot::ImageResidual, map: Some(map) }
        } else {
            let (lo, hi) = (d.percentile(look.lo_pct as f64), d.percentile(look.hi_pct as f64));
            if look.log {
                // log10 of the values; anything at or below a ten-thousandth of the brighter end
                // is black.
                let (lo, hi) = Look::log_limits(lo, hi);
                Limits { lo, hi, gamma: look.gamma, mode: Mode::Log, slot: Slot::Image, map: None }
            } else {
                Limits { lo, hi, gamma: look.gamma, mode: Mode::Plain, slot: Slot::Image, map: None }
            }
        }
    }

    /// The colouring export draws with.
    pub(crate) fn colours(&self, l: Limits) -> Look {
        Look { lo: l.lo, hi: l.hi, gamma: l.gamma, map: l.map.unwrap_or_else(|| self.pic.disp.map(l.slot)), mode: l.mode }
    }

    /// The FFT's colouring, as `draw_fft` and `draw_polar` work it out.
    fn fft_colours(&self, levels: fsb_engine::filters::fft_view::Levels, signed: bool) -> Look {
        self.colours(self.fft_limits(levels, signed))
    }

    fn fft_panel(&mut self, which: Which, rect: Rect, in_main: bool) -> Result<Panel, String> {
        let waiting = which != Which::Final && !self.fft.has_target(which);
        let m = self.fft.shown_of(which).filter(|_| !waiting && self.fft.is_current(which)).ok_or(STILL_WORKING)?;
        let shared = which.follows_before() && self.pic.cmp.shared;
        let label = panel_label(which);
        if self.fft.polar.on {
            let (m, polar) = self.fft.polar_shown(which).ok_or(STILL_WORKING)?;
            let before = if shared { self.fft.current_before().and_then(|b| b.polar()) } else { None };
            let levels = before.map_or(polar.levels, |b| b.levels);
            let colours = self.fft_colours(levels, polar.signed);
            let view = self.fft.polar.view_of(&polar, unit_of(&m));
            let overlay = self.spot_marks_polar(m.nm_per_px, true).kept();
            return Ok(Panel { picture: Picture::Polar(PolarPanel { m, polar, view, pane: picture_size(rect, in_main), colours, overlay }), label });
        }
        let levels = if shared { self.fft.current_before().map_or(m.levels, |b| b.levels) } else { m.levels };
        let colours = self.fft_colours(levels, m.signed);
        let view = self.fft.view_of(&m);
        // The selected layer's mask, Bragg's apertures and Strain's spots, which every FFT on
        // screen has.
        let mut overlay = self.fft_mask_marks().map_or_else(Vec::new, |k| k.kept());
        overlay.extend(self.filter_fft_marks(rect, &m, &view, None).map_or_else(Vec::new, |k| k.kept()));
        overlay.extend(self.spot_marks(m.nm_per_px).kept());
        Ok(Panel { picture: Picture::Fft(FftPanel { m, view, pane: [rect.width(), rect.height()], colours, overlay }), label })
    }

    fn image_panel(&mut self, which: Which, rect: Rect, in_main: bool) -> Result<Panel, String> {
        let e = self.sel_entry().cloned().ok_or(STILL_WORKING)?;
        let raw = self.shown.clone().filter(|s| s.key == e.key && s.channel == self.channel).ok_or(STILL_WORKING)?;
        if !self.layers.settled(&self.pic.cmp) {
            return Err(STILL_WORKING.to_string());
        }
        let frame = self.pic.frame.min(raw.nframes.saturating_sub(1));
        let nm = crate::graph::nm_of(&raw);
        let (image, pixels) = match self.pic.cmp.side(which) {
            // The file's own image, or a video's frame from the background run: on the frame the
            // comparison shows.
            Some(_) if self.pic.cmp.is_source(which) || self.pic.cmp.from_pair(which) => (raw.clone(), self.pic.cmp.pixels_of(which, &raw, frame, nm).ok_or(STILL_WORKING)?.1),
            Some(q) => {
                let image = q.full.clone().ok_or(STILL_WORKING)?;
                (image, self.pic.cmp.pixels_of(which, &raw, frame, nm).ok_or(STILL_WORKING)?.1)
            }
            None => (self.layers.base_image(&raw), self.layers.final_pixels(&raw, frame).1),
        };
        // A colour result is drawn from its own bytes, as on screen.
        let colour = if self.pic.cmp.side(which).is_none() && self.layers.colour_picture() { Some(self.layers.colour.finished().cloned().ok_or(STILL_WORKING)?) } else { None };
        let d = self.layers.stats_for(which, &image, &self.pic.cmp);
        let colours = self.colours(self.image_limits(&d, which));
        // This version's own size and pixel size, which a crop, bin or rotate changes.
        let at = self.pic.frame_info(which, &raw);
        let (iw, ih) = (at.w, at.h);
        // The second half of a split across a size change follows the first, as on screen.
        let second = in_main && which.follows_before() && self.parts().0.contains(&Part::Image(Which::Before));
        let view = match self.pic.follow_view(self.pic.im, &raw, which).filter(|_| second) {
            Some(mut v) => {
                v.apply_fit(rect, iw as f32, ih as f32);
                v
            }
            None if in_main => self.pic.im,
            None => self.pic.im_small,
        };
        let (a, b) = (view.to_image(rect, rect.min), view.to_image(rect, rect.max));
        let crop = [(a.x as f64).max(0.0), (a.y as f64).max(0.0), (b.x as f64).min(iw as f64), (b.y as f64).min(ih as f64)];
        if crop[2] <= crop[0] || crop[3] <= crop[1] {
            return Err("Image out of view".to_string());
        }
        // Measuring and rulers are in the result's pixels: not on a version of another size.
        let tools = crate::picture::main_view::same_frame(&at, &self.pic.frame_info(Which::Final, &raw));
        let scale = at.scale.map(|s| (s, at.unit.clone()));
        let measures = if tools { self.measure_shots(&pixels, pixels.nm_per_px) } else { Default::default() };
        // What the tools draw, in the screen's order: the FFT region, Strain's reference area,
        // which is in the main area only, then the rulers.
        let mut overlay = self.region_marks(iw, ih, pixels.nm_per_px).map_or_else(Vec::new, |k| k.kept());
        overlay.extend(self.gpa_reference_marks(iw, ih).filter(|_| in_main).map_or_else(Vec::new, |k| k.kept()));
        if tools {
            overlay.extend(self.ruler_marks(rect, &view, &pixels, pixels.nm_per_px, None).kept());
        }
        let picture = ImagePanel { data: pixels.data, offset: pixels.offset, w: pixels.w, h: pixels.h, step: pixels.step, crop, colours, colour, scale, measures, overlay };
        Ok(Panel { picture: Picture::Image(picture), label: panel_label(which) })
    }

    pub(crate) fn panel_of(&mut self, part: Part) -> Result<Panel, String> {
        let &(_, rect, in_main) = self.pic.drawn.iter().find(|d| d.0 == part).ok_or(STILL_WORKING)?;
        match part {
            Part::Image(w) => self.image_panel(w, rect, in_main),
            Part::Fft(w) => self.fft_panel(w, rect, in_main),
        }
    }

    /// The panes on screen in reading order: the two halves of a split, otherwise the image and
    /// then the FFT. Only those drawn this frame: with the right column or its FFT section folded
    /// (as it always is for a 4D file) the small pane isn't there, and asking for it made every
    /// copy fail with "Still working".
    fn panels_on_screen(&mut self) -> Result<Vec<Panel>, String> {
        let (parts, small) = self.parts();
        let list: Vec<Part> = order_panels(&parts, small).into_iter().filter(|p| self.pic.drawn.iter().any(|d| d.0 == *p)).collect();
        if list.is_empty() {
            return Err("Nothing on screen to copy".to_string());
        }
        list.into_iter().map(|p| self.panel_of(p)).collect()
    }

    /// Carry out what was chosen in a right-click menu, now that the frame has been drawn.
    fn carry_out(&mut self, wanted: Wanted) {
        if !self.fft.settled() {
            self.out.save.say(STILL_WORKING.to_string());
            return;
        }
        // A colour picture is copied as it is, not drawn again from its brightness.
        if matches!(wanted, Wanted::CopyImage) && self.layers.colour_picture() {
            self.out.save.copy_colour(self.layers.colour.finished().cloned());
            return;
        }
        let source = self.shown.as_ref().map(|s| s.path.clone()).unwrap_or_default();
        let result = match wanted {
            Wanted::CopyFft(w) | Wanted::ExportFft(w) => self.panel_of(Part::Fft(w)).map(|mut p| {
                p.label = None;
                vec![p]
            }),
            Wanted::CopyAll => self.panels_on_screen(),
            Wanted::CopyImage => match self.pic.drawn.iter().find(|d| matches!(d.0, Part::Image(_)) && d.2).map(|d| d.0) {
                None => Err("Nothing on screen to copy".to_string()),
                Some(part) => self.panel_of(part).map(|mut p| {
                    p.label = None;
                    vec![p]
                }),
            },
        };
        let src = export_source!(self);
        self.out.save.carried(src.ctx, wanted, result, source);
    }
}

/// `--save-to` (dev build): once the image is ready, save it through the real path and quit.
#[cfg(feature = "dev")]
impl App {
    /// Once a frame, while the test waits: save once the image is ready, or after 40 s anyway.
    pub(crate) fn save_test_step(&mut self, ctx: &egui::Context) {
        if self.dev.save.is_some() && !self.out.save.running() {
            let (ready, colour) = {
                let src = export_source!(self, ctx);
                let colour_ready = !matches!(src.colour, Colour::Pending);
                let ready = src.shown_for_save().is_some() && src.layers.settled(&src.pic.cmp) && colour_ready;
                (ready, match src.colour {
                    Colour::Ready(c) => Some(c),
                    _ => None,
                })
            };
            let late = self.dev.save.as_ref().is_some_and(|t| t.waited() > std::time::Duration::from_secs(40));
            if ready || late {
                let t = self.dev.save.take().unwrap();
                self.out.save.quit_after();
                match colour {
                    Some(pic) => self.out.save.start_colour(ctx, pic, t.kind, t.path, fsb_save::IfExists::Refuse),
                    None => {
                        if let Some(c) = self.capture() {
                            self.out.save.begin_at(ctx, &c, t.kind, t.what, t.all_channels, fsb_engine::export::TiffType::Own, true, false, t.path, fsb_save::IfExists::Refuse);
                        }
                    }
                }
                if !self.out.save.running() {
                    eprintln!("save test: nothing to save");
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(30));
            }
        }
    }
}
