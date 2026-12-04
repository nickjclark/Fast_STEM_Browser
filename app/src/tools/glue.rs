//! The tools in the window: what they are given of it (`Around`), what they ask of it done (`Event`),
//! where they plug into the picture and the FFT, and the bar above the image. The only
//! `impl App` of this folder.
//!
//! The bar and the overlay lists stay here: they reach the graph panel's own tools (Strain's
//! reference area, the layers' marks on the FFT), the picture and the channel, which are other
//! parts of the window.

use std::sync::Arc;

use fsb_engine::filters::fft_view::{FftImage, Pixels, angle_deg};
use fsb_engine::filters::{Filter, ViewKind};
use fsb_engine::loader::Loaded;
use fsb_engine::measure::Scale;
use eframe::egui::{self, Align, Layout, Pos2, Rect, RichText, UiBuilder};

use super::around::{Around, Event, PanelIn};
use super::measure_ui::{Item, Lists, MeasureShot, Start, Where};
use super::overlays::scene::{self, Marks, OnScreen};
use super::overlays::{ImagePane, Shown};
use crate::App;
use crate::picture::compare::{Part, ViewMode};
use crate::picture::display::Slot;
use crate::picture::fft_pane::{FftView, unit_of};
use crate::picture::pane::PanZoom;
use crate::picture::polar_view::PolarView;
use crate::routing::ArrowsOn;

impl App {
    /// The window as the tools read it: read only, built before each use.
    pub(crate) fn tools_around(&self) -> Around {
        let image = self.sel_entry().map(|e| (e.key, self.channel));
        let line = image.and_then(|k| {
            let (w, h, scale) = self.layers.picture_size(k)?;
            let start = self.layers.line_start(k).map_or(Start::Channel(self.channel), Start::Box);
            Some((k.0, Where { start, size: (w, h, scale.map(f64::to_bits)) }))
        });
        let first = self.parts().0.first().copied();
        let on_fft = self.on_fft_with(first);
        // The main area's colour map, which is the residual's when that is first.
        let residual = matches!(first, Some(Part::Image(crate::picture::compare::Which::Residual)));
        let signed = self.fft.current().is_some_and(|m| m.signed);
        Around {
            pal: self.pal,
            image,
            line,
            on_fft,
            on_pattern: self.fourd_on() && self.fourd.on_pattern,
            shown_map: self.pic.disp.shown(Slot::Image),
            image_map: self.pic.disp.shown(if residual { Slot::ImageResidual } else { Slot::Image }),
            fft_map: self.pic.disp.shown(if signed { Slot::FftResidual } else { Slot::Fft }),
            pattern_map: self.pic.disp.shown(Slot::Pattern),
        }
    }

    /// What the measurements panel reads besides that.
    fn tools_panel_in(&self, a: &Around) -> PanelIn {
        let own = self.sel_entry().map(|e| e.key).and_then(|k| self.loader.get(k, self.channel)).and_then(|r| r.ok());
        PanelIn {
            growth: own.as_ref().map_or(1.0, |o| self.pic.result_growth(o)),
            lattices: own.as_ref().map_or_else(Vec::new, |o| self.lattices(o.key)),
            own,
            last_spot: a.image.and_then(|im| self.marks.of(im).last().map(|m| m.f[0].hypot(m.f[1]))),
            split: self.pic.cmp.probe.is_some() && self.pic.cmp.mode == ViewMode::SplitImage,
            pattern_scale: if a.on_pattern { self.fourd_pattern_scale() } else { Scale::pixels() },
        }
    }

    /// Does what the tools asked.
    fn tools_events(&mut self, events: Vec<Event>) {
        for e in events {
            match e {
                Event::FindSpot { id, fft, click, reach } => self.fft.find_spot(id, fft, click, reach),
                Event::TookRight => self.measure.took_right = true,
                Event::SaveCsv { what, text } => self.save_csv(what, text),
                Event::Rescaled(own) => self.rescaled(own),
            }
        }
    }

    // ---------------------------------------------------------------- measuring

    /// The FFT is in the main area (not log-polar), so measuring there is on the FFT.
    pub(crate) fn measure_on_fft(&self) -> bool {
        self.on_fft_with(self.parts().0.first().copied())
    }

    fn on_fft_with(&self, first: Option<Part>) -> bool {
        !self.fft.polar.on && matches!(first, Some(Part::Fft(_)))
    }

    /// An angle or polygon is being placed: one point follows the pointer.
    pub(crate) fn measure_placing(&self) -> bool {
        self.measure.placing()
    }

    /// A press or drag on a 4D file's pattern pane, measuring there: points in pattern pixels.
    /// True if it was used, so that the pane doesn't take it.
    pub(crate) fn measure_input_pattern(&mut self, ui: &egui::Ui, resp: &egui::Response, to_pt: &dyn Fn(Pos2) -> [f64; 2], to_scr: &dyn Fn([f64; 2]) -> Pos2) -> bool {
        let a = self.tools_around();
        self.measure.input_pattern(&a, ui, resp, to_pt, to_scr)
    }

    /// A 4D file's measurements on its patterns, over the pattern pane.
    pub(crate) fn measure_draw_pattern(&self, ui: &egui::Ui, rect: Rect, zoom: f32, to_scr: &dyn Fn([f64; 2]) -> Pos2) {
        let a = self.tools_around();
        self.measure.draw_pattern(&a, ui, rect, zoom, &self.fourd_pattern_scale(), to_scr);
    }

    /// A press or drag on the FFT in the main area. True if it was used, so that it doesn't pan.
    pub(crate) fn measure_input_fft(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, v: &FftView, unit: f64) -> bool {
        let a = self.tools_around();
        self.measure.input_fft(&a, ui, resp, rect, v, unit)
    }

    /// The FFT's measurements, over the FFT in the main area.
    pub(crate) fn measure_draw_fft(&self, ui: &egui::Ui, rect: Rect, v: &FftView, unit: f64) {
        let a = self.tools_around();
        self.measure.draw_fft(&a, ui, rect, v, unit);
    }

    /// The measurements of the image on screen, for a picture of one pane.
    pub(crate) fn measure_shots(&self, pixels: &Pixels, nm_per_px: Option<f64>) -> Vec<MeasureShot> {
        let a = self.tools_around();
        self.measure.shots(&a, pixels, nm_per_px)
    }

    /// There are measurements on this image, or a tool is out: the panel shows.
    pub(crate) fn measure_panel_wanted(&self) -> bool {
        let a = self.tools_around();
        self.measure.panel_wanted(&a)
    }

    /// The measurements panel under the image.
    pub(crate) fn measure_panel(&mut self, ui: &mut egui::Ui) {
        let a = self.tools_around();
        let inn = self.tools_panel_in(&a);
        let events = self.measure.panel(&a, &inn, &mut self.hand_scales, ui);
        self.tools_events(events);
    }

    /// The lattices of the layers on this image (FFT peak masks, Bragg), switched on, in stack
    /// order, each as its reciprocal basis.
    fn lattices(&self, key: u64) -> Vec<[[f64; 2]; 2]> {
        self.layers.rows((key, self.channel)).iter().filter(|l| l.on).flat_map(|l| l.filter.lattices(&l.params)).collect()
    }

    /// Every measurement list of a file, by line, size and image or FFT, for the undo history.
    pub(crate) fn measure_snapshot_file(&self, file: u64) -> Lists<Vec<Item>> {
        self.measure.snapshot_file(file)
    }

    /// The same, without copying them, for its fingerprint.
    pub(crate) fn measure_refs_file(&self, file: u64) -> Lists<&[Item]> {
        self.measure.refs_file(file)
    }

    /// Put back a file's measurements from the undo history.
    pub(crate) fn measure_restore_file(&mut self, file: u64, sets: Lists<Vec<Item>>) {
        self.measure.restore_file(file, sets);
    }

    /// The image shown, its pixel size set by hand if there is one.
    pub(crate) fn with_hand_scale(&self, l: Arc<Loaded>) -> Arc<Loaded> {
        self.hand_scales.apply(l)
    }

    // ---------------------------------------------------------------- spot marks

    /// Answers to clicks on the FFT.
    pub(crate) fn marks_step(&mut self) {
        let answers = self.fft.take_spots();
        let tolerance = self.fft.current().map_or(1e-4, |m| 1.5 * m.df);
        self.marks.step(answers, tolerance);
    }

    /// The image the marks currently belong to.
    pub(crate) fn marks_image(&self) -> Option<(u64, usize)> {
        self.sel_entry().map(|e| (e.key, self.channel))
    }

    /// The menu of a right-clicked mark: Colour and Delete.
    pub(crate) fn marks_menu(&mut self, ctx: &egui::Context) {
        let a = self.tools_around();
        self.marks.show_menu(&a, ctx);
    }

    /// Remove the first mark that `hit` says is under the click. Returns whether there was one.
    pub(crate) fn remove_mark_where(&mut self, image: (u64, usize), hit: impl Fn([f64; 2]) -> bool) -> bool {
        self.marks.remove_mark_where(image, hit)
    }

    /// Look for a spot within `reach` FFT pixels of a click, in cycles per image pixel.
    pub(crate) fn ask_spot(&mut self, image: (u64, usize), m: &Arc<FftImage>, click: [f64; 2], reach: f64) {
        let e = self.marks.ask_spot(image, m, click, reach);
        self.tools_events(vec![e]);
    }

    /// The marked spots over the FFT, in cycles per image pixel, with the list of what they are.
    pub(crate) fn spot_marks(&self, nm_per_px: Option<f64>) -> Marks {
        let a = self.tools_around();
        self.marks.spot_marks(&a, nm_per_px)
    }

    /// The marked spots over the log-polar FFT, in cycles per image pixel. `list` adds the list
    /// of what they are, which a picture has and the screen has not.
    pub(crate) fn spot_marks_polar(&self, nm_per_px: Option<f64>, list: bool) -> Marks {
        let a = self.tools_around();
        self.marks.spot_marks_polar(&a, nm_per_px, list)
    }

    /// A right-click on the FFT: if it is on a mark, open the mark's menu and keep the pane's own
    /// shut. Call before the pane's menu.
    pub(crate) fn marks_right_fft(&mut self, resp: &egui::Response, v: &FftView, rect: Rect, unit: f64) {
        let a = self.tools_around();
        let e = self.marks.right_fft(&a, self.measure.took_right, resp, v, rect, unit);
        self.tools_events(e.into_iter().collect());
    }

    /// The same on the log-polar FFT.
    pub(crate) fn marks_right_polar(&mut self, resp: &egui::Response, v: &PolarView, pic: Rect, unit: f64) {
        let a = self.tools_around();
        let e = self.marks.right_polar(&a, self.measure.took_right, resp, v, pic, unit);
        self.tools_events(e.into_iter().collect());
    }

    /// Each spot's ruler over the image in the pane `rect`, in image pixels. `seen` is the half of
    /// a split and what identifies its pixels; a picture gives `None`.
    pub(crate) fn ruler_marks(&mut self, rect: Rect, view: &PanZoom, pixels: &Pixels, nm_per_px: Option<f64>, seen: Option<(usize, u64)>) -> Marks {
        let a = self.tools_around();
        self.marks.ruler_marks(&a, rect, view, pixels, nm_per_px, seen)
    }

    /// The FFT region's square or disc over an image `w` by `h` pixels, in image pixels. `None`
    /// while the region is off.
    pub(crate) fn region_marks(&self, w: usize, h: usize, nm_per_px: Option<f64>) -> Option<Marks> {
        let a = self.tools_around();
        self.region.marks(&a, w, h, nm_per_px)
    }

    // ---------------------------------------------------------------- where the tools plug in

    /// A press or drag on the image. True if a tool took it, so that the image doesn't pan.
    pub(crate) fn image_tools_input(&mut self, ui: &egui::Ui, resp: &egui::Response, pane: &ImagePane) -> bool {
        let a = self.tools_around();
        // The reference area being drawn first (only once Area is chosen), then a measurement,
        // then a ruler on top of the region.
        let used = self.gpa_reference_input(ui, resp, pane)
            || self.measure.input(&a, ui, resp, pane)
            || self.marks.drag_rulers(&a, resp, pane.view, pane.rect, pane.w as f32, pane.h as f32)
            || self.region.drag(ui, resp, pane.view, pane.rect, pane.w, pane.h, pane.nm_per_px);
        // A right-click on a ruler, unless a measurement took it.
        let e = self.marks.right_image(&a, self.measure.took_right, resp, pane.view, pane.rect);
        self.tools_events(e.into_iter().collect());
        used
    }

    /// Drawn over the image, in this order. `shown` is `None` while the pane's version has no
    /// picture yet.
    pub(crate) fn image_tools_draw(&mut self, ui: &egui::Ui, pane: &ImagePane, shown: Option<Shown>) {
        let a = self.tools_around();
        let painter = ui.painter_at(pane.rect);
        let mut marks = Marks::default();
        marks.append(self.region.marks(&a, pane.w, pane.h, pane.nm_per_px).unwrap_or_default());
        // Strain's reference area is in the main area only.
        marks.append(self.gpa_reference_marks(pane.w, pane.h).filter(|_| pane.main).unwrap_or_default());
        // Rulers read the pixels under them, so they need this version's own.
        if let Some(s) = &shown {
            marks.append(self.marks.ruler_marks(&a, pane.rect, pane.view, s.pixels, pane.nm_per_px, Some((s.side, s.plane))));
        }
        let to = OnScreen { point: &|p| pane.view.to_screen(pane.rect, egui::vec2(p[0] as f32, p[1] as f32)), length: &|u| (u * pane.view.zoom as f64) as f32, pane: pane.rect };
        scene::paint_on_screen(&painter, &to, marks.all());
        // Measuring gives its marks in screen points.
        scene::paint_on_screen(&painter, &OnScreen::points(pane.rect), self.measure.marks(&a, ui.ctx(), pane, shown.as_ref()).all());
    }

    /// A click on the FFT at `q`. `find_in` is the FFT that spots are looked for in. Bragg's
    /// clicks are taken before this, in `bragg_input_fft`.
    pub(crate) fn fft_tools_click(&mut self, find_in: &Arc<FftImage>, v: &FftView, rect: Rect, q: Pos2) {
        let a = self.tools_around();
        let e = self.marks.fft_click(&a, find_in, v, rect, q);
        self.tools_events(e.into_iter().collect());
    }

    /// Drawn over the FFT.
    pub(crate) fn fft_tools_draw(&self, ui: &egui::Ui, rect: Rect, m: &FftImage, v: &FftView) {
        self.layer_tools_fft_draw(ui, rect, m, v);
        let unit = unit_of(m);
        let to = OnScreen { point: &|p| v.to_screen(rect, [p[0] * unit, p[1] * unit]), length: &|u| (u * unit / v.per_point(rect)) as f32, pane: rect };
        scene::paint_on_screen(&ui.painter_at(rect), &to, self.spot_marks(m.nm_per_px).all());
    }

    /// A click on the log-polar FFT.
    pub(crate) fn polar_tools_click(&mut self, find_in: &Arc<FftImage>, v: &PolarView, pic: Rect, q: Pos2) {
        self.polar_click(find_in, v, pic, q);
    }

    /// Drawn over the log-polar FFT.
    pub(crate) fn polar_tools_draw(&self, ui: &egui::Ui, pic: Rect, m: &FftImage, v: &PolarView) {
        let unit = unit_of(m);
        let to = OnScreen { point: &|f| Pos2::new(v.x_of(pic, angle_deg(f)), v.y_of(pic, (f[0].hypot(f[1]) * unit).ln())), length: &|_| 0.0, pane: pic };
        scene::paint_on_screen(&ui.painter_at(pic), &to, self.spot_marks_polar(m.nm_per_px, false).all());
    }
}

// The dev build's checks: `--measure-demo` and what the scripted check of the layers reads.
#[cfg(feature = "dev")]
impl App {
    /// Test switch `--measure-demo` (dev build): one of each measurement on the first image shown.
    pub(crate) fn measure_demo_step(&mut self) {
        if !(self.args.dev.measure_demo || self.args.dev.colour_demo) {
            return;
        }
        let Some(s) = self.shown.clone() else { return };
        let a = self.tools_around();
        let colours = self.args.dev.colour_demo;
        if !self.measure.demo(&a, &s, colours) {
            return;
        }
        self.args.dev.measure_demo = false;
        self.args.dev.colour_demo = false;
        if colours {
            self.marks.add((s.key, s.channel), [0.081, 0.012]);
            self.marks.add((s.key, s.channel), [0.036, -0.074]);
        }
    }

    /// For the scripted check (dev build): each measurement of the image on screen, and its points.
    pub(crate) fn measure_list(&self) -> Vec<(super::measure_ui::Tool, Vec<[f64; 2]>)> {
        let a = self.tools_around();
        self.measure.list(&a)
    }

    /// For the scripted check (dev build): each region's shape and how many pixels its statistics counted.
    pub(crate) fn measure_region_counts(&self) -> Vec<(super::overlays::shapes::ShapeKind, Vec<[f64; 2]>, Option<u64>)> {
        let a = self.tools_around();
        self.measure.region_counts(&a)
    }

    /// For the scripted check (dev build): start from no measurements on this image.
    pub(crate) fn measure_clear_for_script(&mut self) {
        let a = self.tools_around();
        self.measure.clear(&a);
    }
}

/// A shorter name for a filter group, for the bar.
/// The channel the picker was given: `ch` is the one it shows (none, `usize::MAX`, while what is
/// shown comes from a box that joins channels) or the one clicked in its menu. None when nothing
/// was picked.
fn picked_channel(lit: Option<usize>, ch: usize) -> Option<usize> {
    (ch != usize::MAX && Some(ch) != lit).then_some(ch)
}

fn short_group(group: &str) -> &str {
    match group {
        "Background and scan" => "Background",
        "Contrast and edges" => "Contrast",
        g => g,
    }
}

/// Room the bar keeps in the middle for the comparison views, whether or not they show, so that
/// nothing moves when a layer is selected: the five views and a layer's own three (Patch-PCA's).
const VIEW_BAR_WIDTH: f32 = 560.0;
/// Below this width the filter groups fold into one menu.
const ROOM_FOR_GROUPS: f32 = 420.0;

impl App {
    pub(crate) fn tools_bar(&mut self, ui: &mut egui::Ui) {
        let bar = ui.max_rect();
        let row = |layout: Layout| UiBuilder::new().max_rect(bar).layout(layout);
        // Left: how the image is shown.
        let left = ui
            .scope_builder(row(Layout::left_to_right(Align::Center)), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                // With the FFT in the main area these zoom the FFT, and Reset gives its opening view.
                let fft = self.measure_on_fft();
                // A 4D file's panes each have their own Fit and 1:1.
                if !self.fourd_on() {
                    if ui.small_button("Fit").clicked() {
                        self.zoom_fit();
                    }
                    if ui.small_button("1:1").clicked() {
                        self.zoom_actual(ui.ctx().pixels_per_point());
                    }
                }
                if fft {
                    let r = ui.small_button("Reset");
                    self.layers.note_rect("fft_reset", r.rect);
                    if r.clicked() {
                        self.fft.zoom_to = Some(crate::picture::fft_pane::FftZoom::Open);
                    }
                }
                if fft {
                    let on = self.region.on;
                    let toggle = ui.selectable_label(on, "Region");
                    self.layers.note_rect("region_button", toggle.rect);
                    if toggle.clicked() {
                        self.region.on = !on;
                    }
                }
                self.measure.button(ui, self.pal);
                self.channel_choice(ui);
                ui.min_rect().right()
            })
            .inner;
        // Right: the filters to add, laid out from the right-hand edge.
        let room = bar.right() - left - VIEW_BAR_WIDTH;
        let right = ui
            .scope_builder(row(Layout::right_to_left(Align::Center)), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if room >= ROOM_FOR_GROUPS {
                    self.filter_menus(ui);
                } else {
                    let menu = ui.menu_button("Filters", |ui| self.filter_list(ui));
                    self.layers.note_rect("add", menu.response.rect);
                }
                ui.min_rect().left()
            })
            .inner;
        // Middle: the views, centred in the space between.
        self.view_bar(ui, Rect::from_min_max(Pos2::new(left + 12.0, bar.top()), Pos2::new(right - 12.0, bar.bottom())));
    }

    /// After, Before, Residual and the splits, centred in `space`. Shown only while a layer is
    /// selected.
    fn view_bar(&mut self, ui: &mut egui::Ui, space: Rect) {
        if !self.layers.has_selection() || (self.layers.original_selected() && !self.layers.comparing_pair()) || space.width() <= 0.0 {
            return;
        }
        // Centred using the width it took last frame.
        let width_id = ui.make_persistent_id("view bar width");
        let width: f32 = ui.data(|d| d.get_temp(width_id)).unwrap_or(VIEW_BAR_WIDTH);
        let x0 = (space.center().x - width / 2.0).max(space.left());
        let at = Rect::from_min_max(Pos2::new(x0, space.top()), space.max);
        let r = ui
            .scope_builder(UiBuilder::new().max_rect(at).layout(Layout::left_to_right(Align::Center)), |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                let mut all = Rect::NOTHING;
                let own = self.layers.layer_views();
                for m in self.layers.view_modes() {
                    let name = match m {
                        ViewMode::Layer(k) => own.iter().find(|v| v.kind == k).map_or("", |v| v.name).to_string(),
                        _ => self.layers.view_name(m),
                    };
                    if m == ViewMode::Layer(own.first().map_or(ViewKind::Marks, |v| v.kind)) {
                        // The layer's own views, after a gap.
                        ui.add_space(10.0);
                    }
                    let b = ui.selectable_label(self.pic.cmp.mode == m, RichText::new(&name).size(12.0));
                    let key = match m {
                        ViewMode::Layer(_) => name.replace(' ', "_"),
                        _ => m.name().replace(' ', "_"),
                    };
                    self.layers.note_rect(format_args!("view_{key}"), b.rect);
                    all = all.union(b.rect);
                    if b.clicked() {
                        self.show_view(m);
                    }
                }
                all
            })
            .inner;
        ui.data_mut(|d| d.insert_temp(width_id, r.width()));
        // A click on the views gives Left and Right to them; a line under them shows they have it.
        self.arrow_area(r, ArrowsOn::Views);
        if self.arrows_now() == ArrowsOn::Views {
            ui.painter().line_segment([r.left_bottom() + egui::vec2(0.0, 2.0), r.right_bottom() + egui::vec2(0.0, 2.0)], egui::Stroke::new(2.0, self.pal.accent));
        }
    }

    /// Fit: the image, or the FFT when it is in the main area.
    pub(crate) fn zoom_fit(&mut self) {
        if self.measure_on_fft() {
            self.fft.zoom_to = Some(crate::picture::fft_pane::FftZoom::Fit);
        } else {
            self.pic.im.fit = true;
        }
    }

    /// 1:1: one image pixel, or one FFT sample, to a pixel of the screen.
    pub(crate) fn zoom_actual(&mut self, ppp: f32) {
        if self.measure_on_fft() {
            self.fft.zoom_to = Some(crate::picture::fft_pane::FftZoom::Actual);
        } else {
            self.pic.im.actual_pixels(ppp);
        }
    }

    /// Exchange the image and the FFT. A split exchanges with the other split.
    pub(crate) fn swap_views(&mut self) {
        match self.pic.cmp.mode {
            ViewMode::SplitImage if self.pic.cmp.probe.is_some() => self.show_view(ViewMode::SplitFft),
            ViewMode::SplitFft if self.pic.cmp.probe.is_some() => self.show_view(ViewMode::SplitImage),
            _ => self.pic.swapped = !self.pic.swapped,
        }
    }

    /// Which output of the file is shown, when it has several: its image channels, then its 4D
    /// scan and its spectrum images.
    fn channel_choice(&mut self, ui: &mut egui::Ui) {
        let sel = self.sel_entry().map(|e| e.key);
        let Some(s) = self.shown.clone().filter(|s| Some(s.key) == sel) else { return };
        let extras = self.layers.extra_outputs(s.key);
        let total = s.meta.channels.len() + extras.len();
        if total <= 1 {
            return;
        }
        // No channel is lit while what is shown comes from a box that joins channels.
        let k = (s.key, self.channel);
        let lit = self.layers.lit_channel(k);
        let lit_extra = self.layers.lit_output(k);
        let mut ch = lit.unwrap_or(usize::MAX);
        let text = match (s.meta.channels.get(ch), extras.iter().position(|e| Some(&e.0) == lit_extra.as_ref())) {
            (Some(cur), _) => format!("{cur}  ({}/{total})", ch + 1),
            (None, Some(at)) => format!("{}  ({}/{total})", extras[at].1, s.meta.channels.len() + at + 1),
            _ => "Channels".to_string(),
        };
        let mut picked = None;
        ui.separator();
        egui::ComboBox::from_id_salt("channel").selected_text(text).show_ui(ui, |ui| {
            for (k, n) in s.meta.channels.iter().enumerate() {
                ui.selectable_value(&mut ch, k, n);
            }
            for (key, name) in &extras {
                if ui.selectable_label(lit_extra.as_ref() == Some(key), name).clicked() {
                    picked = Some(key.clone());
                }
            }
        });
        if let Some(key) = picked {
            self.layers.pick_output(k, &key, &s.meta.channels);
        } else if let Some(ch) = picked_channel(lit, ch) {
            self.set_channel(ch);
        }
    }

    /// One menu per filter group, in a right-to-left row. A group with nothing to offer this image
    /// isn't shown.
    fn filter_menus(&mut self, ui: &mut egui::Ui) {
        let info = self.layers.source_info();
        for (group, filters) in self.layers.reg.grouped().into_iter().rev() {
            let usable = info.as_ref().is_none_or(|i| filters.iter().any(|f| f.available(i)));
            if !usable {
                continue;
            }
            let menu = ui.add_enabled_ui(info.is_some(), |ui| ui.menu_button(short_group(group), |ui| self.filter_group(ui, group, &filters))).inner;
            self.layers.note_rect(format_args!("menu_{group}"), menu.response.rect);
        }
    }

    fn filter_group(&mut self, ui: &mut egui::Ui, group: &str, filters: &[Arc<dyn Filter>]) {
        ui.set_min_width(190.0);
        ui.label(RichText::new(group).size(11.0).color(self.pal.text3));
        let Some(info) = self.layers.source_info() else { return };
        for f in filters {
            if !f.available(&info) {
                continue;
            }
            // A filter added from a view of its own opens that view (Noise2Void, trained there).
            let item = ui.button(crate::graph::add_label(f.as_ref()));
            self.layers.note_rect(format_args!("add_{}", f.id()), item.rect);
            if item.clicked() {
                match crate::graph::filter_ui::of(f.as_ref()).and_then(|x| x.open_view).filter(|_| f.added_from_view()) {
                    Some(open) => open(self),
                    None => {
                        self.add_layer(f.clone());
                    }
                }
                ui.close();
            }
        }
    }

    /// The FFT, or the image when swapped, in the small pane.
    pub(crate) fn small_pane(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        let (_, small) = self.parts();
        let slot = self.pic.slots.slot("small pane");
        self.draw_part(ui, rect, small, false, slot, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::picked_channel;

    #[test]
    fn the_channel_picker_changes_the_channel_only_when_one_is_picked() {
        // A channel lit and no other picked: nothing.
        assert_eq!(picked_channel(Some(2), 2), None);
        // Another picked.
        assert_eq!(picked_channel(Some(2), 4), Some(4));
        // No channel lit (a box that joins channels is shown) and none picked: nothing, and the
        // image stays on its channel.
        assert_eq!(picked_channel(None, usize::MAX), None);
        // No channel lit and one picked, even the one the image is on: go to its end.
        assert_eq!(picked_channel(None, 0), Some(0));
    }
}
