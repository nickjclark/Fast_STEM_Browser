//! What a selected layer adds outside its own settings. Bragg filtering: apertures placed on the
//! FFT (`bragg_ui.rs`). A filter that works on the FFT: its mask and cut-off rings are drawn over
//! the FFT. A tool that measures something: what it measured
//! (charts, tables, small images) is shown in the settings bar. All of it follows the selected
//! layer.

use std::sync::Arc;

use fsb_engine::graph::BoxId;
use fsb_engine::filters::fft_view::FftImage;
use fsb_engine::filters::{Filter, FilterError, ImageInfo, Params, Plane, Stop, ToolData, ViewKind, WeakData, pca_layer};
use fsb_engine::task::{Poll, Task};
use eframe::egui::{self, Color32, Rect, RichText};

use crate::graph::filter_ui;
use crate::graph::rows::OpenLayer;
use super::tool_plots;
use crate::graph::Touched;
use crate::App;
use crate::picture::compare::ViewMode;
use crate::picture::fft_pane::{FftView, unit_of};
use crate::tools::overlays::scene::{self, Mark, Marks, OnScreen, Pen, Pic, Radius};

/// The colour of an FFT filter's cut-off rings.
const SPOT_COLOUR: Color32 = Color32::from_rgb(255, 170, 40);

/// The filter's extras are worked out from its pixels: a mask on the FFT, what it shows while its
/// settings move, a details tab, or a view of small pictures (Bragg's Outputs, Strain's Maps).
fn wants_data(f: &dyn Filter) -> bool {
    f.fft_overlay() || f.live_tool_data() || f.details_tab().is_some() || f.views().iter().any(|v| v.kind == ViewKind::Tiles)
}

/// Identifies what a tool's data was worked out from. The weak links keep each image's address
/// from being reused while the key is held, so a new image can't be taken for an old one.
#[derive(Clone)]
struct DataKey {
    source: (u64, usize, usize),
    layer: u64,
    input: WeakData,
    output: Option<WeakData>,
    settings: String,
    /// A slow layer stores what it found just after its last result, so look again when it stops.
    running: bool,
}

impl PartialEq for DataKey {
    fn eq(&self, o: &Self) -> bool {
        let same_output = match (&self.output, &o.output) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        };
        self.source == o.source && self.layer == o.layer && self.running == o.running && self.settings == o.settings && same_output && self.input == o.input
    }
}

/// A tool's data with its small images ready to upload.
struct MadeData {
    data: ToolData,
    tiles: Vec<Vec<([usize; 2], Vec<u8>)>>,
    mask: Option<Vec<u8>>,
}

pub(crate) struct ShownData {
    key: DataKey,
    pub(crate) data: ToolData,
    pub(crate) tiles: Vec<Vec<egui::TextureHandle>>,
    /// The FFT mask as a texture, and its pixels for pictures of the FFT.
    mask: Option<(egui::TextureHandle, Arc<Vec<u8>>)>,
}

pub(crate) struct DataJob {
    key: DataKey,
    /// Stopped when what it depends on changes.
    work: Task<Option<MadeData>>,
}

/// Turn the small images and the mask into pixels, off the window's thread.
fn prepare(mut data: ToolData) -> MadeData {
    let tiles = data.tiles.iter().map(|g| g.tiles.iter().map(|t| ([t.w, t.h], tool_plots::tile_rgba(t))).collect()).collect();
    for t in data.tiles.iter_mut().flat_map(|g| g.tiles.iter_mut()) {
        t.data = Vec::new();
    }
    let mask = data.fft_mask.as_ref().map(tool_plots::mask_rgba);
    MadeData { data, tiles, mask }
}

/// Ask a tool for its data, with anything that goes wrong turned into a note.
fn ask(filter: &dyn Filter, input: &Plane, vals: &Params, info: &ImageInfo, stop: &Stop) -> Option<ToolData> {
    let asked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| filter.tool_data(input, vals, info, stop)));
    match asked {
        Ok(Ok(d)) => Some(d),
        Ok(Err(FilterError::Cancelled)) => None,
        Ok(Err(FilterError::Msg(m))) => Some(ToolData::with_note(m)),
        Err(_) => Some(ToolData::with_note("Details unavailable")),
    }
}

/// What the selected layer's extras need, kept between frames.
#[derive(Default)]
pub(crate) struct LayerTools {
    /// Bragg filtering on the FFT.
    pub(crate) bragg: super::bragg_ui::BraggUi,
    /// Strain (GPA)'s reference area being drawn.
    pub(crate) gpa: super::gpa_ui::GpaUi,
    data: Option<Arc<ShownData>>,
    pub(crate) data_job: Option<DataJob>,
    /// `data` is for the layer as it is now.
    data_current: bool,
    /// The FFT filter's mask is hidden on the FFT.
    pub(crate) hide_mask: bool,
    /// The component shown in the component maps, from 0.
    pub(crate) map_component: usize,
    /// Peaks or a component map zoomed out, painted as one picture, and what it shows
    /// (`layer_views::dots_picture`).
    pub(crate) dots: Option<(u64, egui::TextureHandle)>,
}

impl LayerTools {
    /// What the tool of layer `id` handed over last, if it is of this layer and of the frame
    /// `source` on screen.
    pub(crate) fn shown_for(&self, id: u64, source: Option<(u64, usize, usize)>) -> Option<Arc<ShownData>> {
        self.data.clone().filter(|d| d.key.layer == id && Some(d.key.source) == source)
    }
}

impl App {
    /// The selected layer has extras that need its input or output pixels.
    pub(crate) fn layer_tools_active(&self) -> bool {
        self.open_layer().is_some_and(|o| filter_ui::of(o.filter.as_ref()).is_some_and(|x| x.step.is_some()) || wants_data(o.filter.as_ref()))
    }

    /// Each frame: keep what the selected layer's extras need up to date.
    pub(crate) fn layer_tools_step(&mut self, ctx: &egui::Context) {
        for every_frame in filter_ui::all().iter().filter_map(|x| x.every_frame) {
            every_frame(self);
        }
        let Some(o) = self.open_layer() else {
            if let Some(j) = &self.layers.extras.data_job {
                j.work.stop();
            }
            return;
        };
        let Some(src) = self.layers.source.clone() else { return };
        // During playback the frame's pixels aren't copied: nothing here may use the old ones.
        let planes = if self.layers.source_stale {
            None
        } else {
            self.layers.layer_planes(&src, o.id)
        };
        if let Some(step) = filter_ui::of(o.filter.as_ref()).and_then(|x| x.step) {
            step(self, ctx, planes.as_ref().map(|x| &x.0));
        }
        self.update_data(ctx, &o, src.id, planes.as_ref());
    }

    /// Collect the tool's data, and ask for it again if what it depends on has changed. It is
    /// worked out on a thread of its own.
    fn update_data(&mut self, ctx: &egui::Context, o: &OpenLayer, source: (u64, usize, usize), planes: Option<&(Plane, Option<Plane>)>) {
        let running = o.filter.slow() && self.layers.engine.run_status(BoxId(o.id)).is_some_and(|s| s.running);
        let tool = &mut self.layers.extras;
        if let Some(j) = &mut tool.data_job {
            let ended = match j.work.poll() {
                Poll::Done(made) => Some(made),
                Poll::Lost => Some(None),
                Poll::Running => None,
            };
            if let Some(made) = ended {
                let j = tool.data_job.take().unwrap();
                match made {
                    Some(m) => {
                        let options = egui::TextureOptions { magnification: egui::TextureFilter::Nearest, minification: egui::TextureFilter::Linear, ..Default::default() };
                        let tiles = m.tiles.iter().map(|g| g.iter().map(|(size, rgba)| ctx.load_texture("tool tile", egui::ColorImage::from_rgba_unmultiplied(*size, rgba), options)).collect()).collect();
                        let side = tool_plots::MASK_SIDE;
                        let mask = m.mask.map(|rgba| (ctx.load_texture("tool mask", egui::ColorImage::from_rgba_unmultiplied([side, side], &rgba), egui::TextureOptions::LINEAR), Arc::new(rgba)));
                        tool.data = Some(Arc::new(ShownData { key: j.key, data: m.data, tiles, mask }));
                    }
                    // Stopped by something else. Asking again for the same thing won't help, so
                    // say so until a setting changes.
                    None if !j.work.stopping() => {
                        let data = ToolData::with_note("Details unavailable");
                        tool.data = Some(Arc::new(ShownData { key: j.key, data, tiles: vec![], mask: None }));
                    }
                    None => {}
                }
            }
        }
        tool.data_current = false;
        let overlay = o.filter.fft_overlay();
        let live = o.filter.live_tool_data();
        if !wants_data(o.filter.as_ref()) {
            return;
        }
        let Some((input, output)) = planes else { return };
        // Only once the layer's result exists can the tool hand over what it measured for it.
        // A mask needs no measuring, so it follows the settings at once, and so does what a
        // tool shows to guide its settings (it asks again when the result arrives).
        if !overlay && !live && output.is_none() {
            return;
        }
        let key = DataKey {
            source,
            layer: o.id,
            input: input.data.downgrade(),
            output: if overlay { None } else { output.as_ref().map(|x| x.data.downgrade()) },
            settings: format!("{:?}", o.vals),
            running,
        };
        tool.data_current = tool.data.as_ref().is_some_and(|d| d.key == key);
        if let Some(j) = &tool.data_job {
            if j.key != key {
                j.work.stop();
            }
            return;
        }
        if tool.data_current {
            return;
        }
        let (f, plane, v, inf) = (o.filter.clone(), input.clone(), o.vals.clone(), o.info.clone());
        let spawned = Task::spawn_named("tool data", crate::repaint(ctx), move |cx| {
            fsb_engine::background_priority(1);
            ask(f.as_ref(), &plane, &v, &inf, &cx.stop()).map(prepare)
        });
        match spawned {
            Ok(work) => tool.data_job = Some(DataJob { key, work }),
            Err(_) => tool.data = Some(Arc::new(ShownData { key, data: ToolData::with_note("Details unavailable"), tiles: vec![], mask: None })),
        }
    }

    /// In the settings bar, under the settings: Bragg's spot list, the mask switch, and what the
    /// tool measured. Returns true if a setting changed.
    /// Returns whether the settings changed, are being dragged, or were let go.
    pub(crate) fn layer_tool_extras(&mut self, ui: &mut egui::Ui, o: &mut OpenLayer) -> Touched {
        let p = self.pal;
        let mut edited = false;
        if let Some(rows) = filter_ui::of(o.filter.as_ref()).and_then(|x| x.rows) {
            edited |= rows(self, ui, o);
        }
        if o.filter.fft_overlay() {
            ui.add_space(6.0);
            let mut show = !self.layers.extras.hide_mask;
            if ui.checkbox(&mut show, RichText::new("Show on FFT").size(12.0)).changed() {
                self.layers.extras.hide_mask = !show;
            }
        }
        if let Some(label) = o.filter.repeat() {
            ui.add_space(6.0);
            if ui.button(RichText::new(label).size(12.0)).clicked() {
                self.add_layer_above(o.id);
                return Touched::default();
            }
        }
        let mut t = Touched { changed: edited, dragging: false, released: edited };
        if let Some(name) = o.filter.details_tab() {
            ui.add_space(8.0);
            ui.label(RichText::new(name).size(12.0).color(p.text2).strong());
            t |= self.tool_details(ui, o);
        }
        t
    }

    /// A variance plot from the last run, and the components as the first group of the tool's
    /// pictures: they go together in the component bar.
    fn has_component_bar(&self, id: u64, shown: &ShownData) -> bool {
        let scree = self.layers.engine.run_detail(BoxId(id)).is_some_and(|d| !d.0.scree.is_empty());
        scree && shown.data.tiles.first().is_some_and(|g| g.tiles.first().is_some_and(|t| t.keep.is_some()))
    }

    /// The component bar, at the top of the settings bar: the variance plot with its handle and
    /// the components beside it. Returns whether the settings changed, are being dragged, or were
    /// let go; nothing if there is no run to show.
    pub(crate) fn component_row(&mut self, ui: &mut egui::Ui, o: &mut OpenLayer) -> Option<Touched> {
        let p = self.pal;
        let source = self.layers.source.as_ref().map(|s| s.id);
        let shown = self.layers.extras.data.clone().filter(|d| d.key.layer == o.id && Some(d.key.source) == source)?;
        if !self.has_component_bar(o.id, &shown) {
            return None;
        }
        let (report, _, _) = self.layers.engine.run_detail(BoxId(o.id))?;
        let chosen = o.vals.get(pca_layer::COMPONENTS_PARAM).map_or(f64::NAN, |v| v.num());
        let kept = if chosen.is_nan() { report.used } else { chosen as usize };
        let g = shown.data.tiles.first();
        if let Some(g) = g {
            ui.label(RichText::new(&g.title).size(12.5).color(p.text));
            ui.add_space(3.0);
        }
        let mut rects = Vec::new();
        let bar = tool_plots::component_bar(ui, &p, &report.scree, kept, report.suggested, g, shown.tiles.first().map_or(&[], |t| t.as_slice()), &mut rects);
        for (name, r) in rects {
            self.layers.note_rect(&name, r);
        }
        ui.add_space(8.0);
        let mut changed = false;
        match bar.pick {
            Some(tool_plots::BarPick::Tile(t)) => {
                t.apply(&mut o.vals);
                changed = true;
            }
            Some(tool_plots::BarPick::Show(c)) => {
                // That component, large, with where it is in the image.
                self.layers.extras.map_component = c;
                if o.filter.views().iter().any(|v| v.kind == ViewKind::Maps) {
                    self.show_view(ViewMode::Layer(ViewKind::Maps));
                }
            }
            None => {}
        }
        // A click is let go at once; the handle only when its drag ends.
        Some(Touched { changed, dragging: bar.dragging, released: bar.released || (changed && !bar.dragging) })
    }

    /// What the tool measured. Returns whether the settings changed, are being dragged (the
    /// component handle), or were let go.
    fn tool_details(&mut self, ui: &mut egui::Ui, o: &mut OpenLayer) -> Touched {
        let p = self.pal;
        let source = self.layers.source.as_ref().map(|s| s.id);
        let shown = self.layers.extras.data.clone().filter(|d| d.key.layer == o.id && Some(d.key.source) == source);
        let Some(shown) = shown else {
            let text = if self.layers.source_stale {
                "Playing"
            } else {
                "Working…"
            };
            ui.label(RichText::new(text).size(11.5).color(p.text3));
            return Touched::default();
        };
        if !self.layers.extras.data_current {
            ui.label(RichText::new("Updating…").size(10.5).color(p.text3));
        }
        // A click on a component works as a click on the plot.
        let kept = {
            let chosen = o.vals.get(pca_layer::COMPONENTS_PARAM).map_or(f64::NAN, |v| v.num());
            if chosen.is_nan() { self.layers.engine.run_detail(BoxId(o.id)).map_or(0, |d| d.0.used) } else { chosen as usize }
        };
        let mut picked = None;
        if let Some(m) = &shown.data.marks {
            ui.label(RichText::new(&m.text).size(12.0).color(p.text2));
            ui.add_space(4.0);
        }
        if let Some(n) = &shown.data.note {
            ui.label(RichText::new(n).size(12.0).color(p.text2));
        }
        // The components are in the component bar at the top, once there is a variance plot.
        let skip = usize::from(self.has_component_bar(o.id, &shown));
        let (dragging, released) = (false, false);
        for (g, tex) in shown.data.tiles.iter().zip(&shown.tiles).skip(skip) {
            if let Some(n) = tool_plots::tile_group(ui, &p, g, tex, kept) {
                picked = Some(n);
            }
            ui.add_space(10.0);
        }
        if let Some(t) = &shown.data.table {
            tool_plots::table(ui, &p, t);
            ui.add_space(8.0);
        }
        for c in &shown.data.charts {
            tool_plots::chart(ui, &p, c);
            ui.add_space(8.0);
        }
        match picked {
            Some(pick) => {
                pick.apply(&mut o.vals);
                // A click is let go at once; the handle only when the drag ends.
                Touched { changed: true, dragging, released: released || !dragging }
            }
            None => Touched { changed: false, dragging, released },
        }
    }

    /// Over an FFT: the selected layer's mask and cut-offs, or what it places on the FFT (Bragg's
    /// apertures, Strain's spots).
    pub(crate) fn layer_tools_fft_draw(&self, ui: &egui::Ui, rect: Rect, m: &FftImage, v: &FftView) {
        let unit = unit_of(m);
        let to = OnScreen { point: &|p| v.to_screen(rect, [p[0] * unit, p[1] * unit]), length: &|u| (u * unit / v.per_point(rect)) as f32, pane: rect };
        if let Some(marks) = self.fft_mask_marks() {
            scene::paint_on_screen(&ui.painter_at(rect), &to, marks.all());
        }
        let pointer = ui.input(|i| i.pointer.hover_pos()).filter(|q| rect.contains(*q));
        if let Some(marks) = self.filter_fft_marks(rect, m, v, pointer) {
            scene::paint_on_screen(&ui.painter_at(rect), &to, marks.all());
        }
    }

    /// The selected layer's mask over an FFT and its cut-offs as rings, in cycles per image
    /// pixel, unless the mask is hidden. All of it is kept for pictures.
    pub(crate) fn fft_mask_marks(&self) -> Option<Marks> {
        let o = self.open_layer()?;
        if !o.filter.fft_overlay() || self.layers.extras.hide_mask {
            return None;
        }
        let shown = self.layers.extras.data.as_ref().filter(|d| d.key.layer == o.id)?;
        let ((texture, rgba), mask) = (shown.mask.as_ref()?, shown.data.fft_mask.as_ref()?);
        let mut out = Marks::default();
        // The mask covers half a cycle per pixel either side of zero.
        let image = Pic { texture: texture.id(), size: [tool_plots::MASK_SIDE; 2], rgba: rgba.clone() };
        out.keep(Mark::Picture { a: [-0.5, -0.5], b: [0.5, 0.5], image });
        for f in &mask.rings {
            out.keep(Mark::Circle { centre: [0.0, 0.0], radius: Radius::Units(*f), pen: Pen::plain(1.2, SPOT_COLOUR) });
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_of_small_pictures_has_them_worked_out() {
        let reg = fsb_engine::filters::Registry::builtin();
        // Bragg's Outputs and Strain's Maps were never asked for once.
        for id in ["bragg", "gpa", "patch_pca", "fft"] {
            assert!(wants_data(reg.get(id).unwrap().as_ref()), "{id}");
        }
        assert!(!wants_data(reg.get("gaussian").unwrap().as_ref()));
    }
    use fsb_engine::filters::{PlaneData, Value};

    #[test]
    fn data_is_asked_for_again_only_when_something_changed() {
        let (a, b) = (PlaneData::from(vec![0f32; 4]), PlaneData::from(vec![0f32; 4]));
        let key = DataKey { source: (1, 0, 0), layer: 7, input: a.downgrade(), output: Some(b.downgrade()), settings: format!("{:?}", vec![Value::Num(f64::NAN)]), running: false };
        // Auto is stored as NaN, which must still count as the same setting.
        let same = DataKey { settings: format!("{:?}", vec![Value::Num(f64::NAN)]), ..key.clone() };
        assert!(key == same);
        assert!(key != DataKey { running: true, ..key.clone() }, "a slow layer finishing counts");
        assert!(key != DataKey { input: b.downgrade(), ..key.clone() });
        assert!(key != DataKey { output: None, ..key.clone() });
        assert!(key != DataKey { settings: "other".into(), ..key.clone() });
        // A key holds its image's address, so a new image can't be mistaken for a freed one.
        let (kept, old) = (key.clone(), a.as_ptr());
        drop(a);
        let fresh = PlaneData::from(vec![0f32; 4]);
        assert!(kept != DataKey { input: fresh.downgrade(), ..kept.clone() });
        let _ = old;
        // Two frames of one series are two images.
        let series = Arc::new(vec![0f32; 8]);
        let (f0, f1) = (PlaneData::frame(series.clone(), 0, 4), PlaneData::frame(series, 4, 4));
        assert!(DataKey { input: f0.downgrade(), ..kept.clone() } != DataKey { input: f1.downgrade(), ..kept.clone() });
    }
}
