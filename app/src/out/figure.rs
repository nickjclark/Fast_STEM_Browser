//! File › Export figure: the image in the main area at a chosen width, with a scale bar of a chosen
//! length and corner, larger or smaller text, a colour bar and a panel letter; PNG, TIFF or a copy.

use std::path::PathBuf;

use eframe::egui::{self, RichText};
use fsb_engine::task::{Poll, Task};
use fsb_save::IfExists;

use crate::App;
use crate::picture::compare::Part;
use crate::out::pane_export::{self, BarChoice, FigureLook, Panel};

#[derive(Clone, Copy, PartialEq)]
enum Out {
    Png,
    Tiff,
}

pub(crate) struct Figure {
    pub(crate) show: bool,
    width: usize,
    look: FigureLook,
    /// The length typed for the scale bar, kept while Auto or None is chosen.
    length: f64,
    out: Out,
    /// A drawing or a file being written, and what to say when it ends.
    busy: Option<Task<Result<String, String>>>,
    note: Option<String>,
}

impl Default for Figure {
    fn default() -> Self {
        Figure { show: false, width: 2048, look: FigureLook::default(), length: 5.0, out: Out::Png, busy: None, note: None }
    }
}

impl App {
    /// The main area's image as it is on screen now, ready to draw at any size.
    fn figure_panel(&mut self) -> Result<Panel, String> {
        let part = self.pic.drawn.iter().find(|d| matches!(d.0, Part::Image(_)) && d.2).map(|d| d.0).ok_or("No image on screen")?;
        let mut p = self.panel_of(part)?;
        p.label = None;
        Ok(p)
    }

    pub(crate) fn figure_window(&mut self, ctx: &egui::Context) {
        if let Some(t) = &mut self.figure.busy {
            let said = match t.poll() {
                Poll::Running => None,
                Poll::Done(r) => Some(r.unwrap_or_else(|e| e)),
                Poll::Lost => Some("It stopped unexpectedly".to_string()),
            };
            if said.is_some() {
                self.figure.busy = None;
                self.figure.note = said;
            }
        }
        if !self.figure.show {
            return;
        }
        let p = self.pal;
        let unit = self.shown.as_ref().filter(|s| s.meta.scale.is_some()).map(|s| s.meta.unit.clone());
        let mut open = true;
        let mut go: Option<Option<Out>> = None;
        egui::Window::new("Figure").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
            let f = &mut self.figure;
            egui::Grid::new("figure").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Width");
                ui.add(egui::DragValue::new(&mut f.width).range(256..=8192).speed(16).suffix(" px"));
                ui.end_row();
                ui.label("Scale bar");
                ui.horizontal(|ui| {
                    let mut kind = match f.look.bar {
                        BarChoice::Auto => 0,
                        BarChoice::Length(_) => 1,
                        BarChoice::Off => 2,
                    };
                    ui.selectable_value(&mut kind, 0, "Auto");
                    ui.add_enabled_ui(unit.is_some(), |ui| ui.selectable_value(&mut kind, 1, "Length"));
                    ui.selectable_value(&mut kind, 2, "None");
                    if kind == 1 {
                        ui.add(egui::DragValue::new(&mut f.length).range(0.001..=1e6).speed(0.1).suffix(format!(" {}", unit.as_deref().unwrap_or(""))));
                    }
                    f.look.bar = match kind {
                        1 => BarChoice::Length(f.length),
                        2 => BarChoice::Off,
                        _ => BarChoice::Auto,
                    };
                });
                ui.end_row();
                ui.label("Corner");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut f.look.bar_right, false, "Left");
                    ui.selectable_value(&mut f.look.bar_right, true, "Right");
                });
                ui.end_row();
                ui.label("Text");
                ui.add(egui::Slider::new(&mut f.look.text, 0.5..=3.0).max_decimals(1).suffix("×"));
                ui.end_row();
                ui.label("Colour bar");
                ui.checkbox(&mut f.look.colour_bar, "");
                ui.end_row();
                ui.label("Letter");
                ui.add(egui::TextEdit::singleline(&mut f.look.letter).desired_width(40.0).hint_text("a"));
                ui.end_row();
                ui.label("Format");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut f.out, Out::Png, "PNG");
                    ui.selectable_value(&mut f.out, Out::Tiff, "TIFF");
                });
                ui.end_row();
            });
            ui.separator();
            ui.horizontal(|ui| {
                let idle = f.busy.is_none();
                if ui.add_enabled(idle, egui::Button::new("Save…")).clicked() {
                    go = Some(Some(f.out));
                }
                if ui.add_enabled(idle, egui::Button::new("Copy")).clicked() {
                    go = Some(None);
                }
                if let Some(n) = &f.note {
                    ui.label(RichText::new(n).size(11.0).color(p.text3));
                }
            });
        });
        self.figure.show = open;
        if let Some(to) = go {
            match self.figure_panel() {
                Err(e) => self.figure.note = Some(e),
                Ok(panel) => self.start_figure(panel, to),
            }
        }
    }

    fn start_figure(&mut self, panel: Panel, to: Option<Out>) {
        let (look, width) = (self.figure.look.clone(), self.figure.width);
        // Drawn, then written to `target` or copied.
        let draw = move |target: Option<(PathBuf, Out)>| {
            fsb_engine::export::guarded(|| {
                let im = pane_export::draw_figure(&panel, width, &look)?;
                match target {
                    // The system's dialog has already asked about replacing.
                    Some((path, Out::Png)) => pane_export::write_png(&path, IfExists::Replace, &im).map(|(p, _)| format!("Saved {}", p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())),
                    Some((path, Out::Tiff)) => pane_export::write_rgb_tiff(&path, IfExists::Replace, &im).map(|(p, _)| format!("Saved {}", p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())),
                    None => crate::out::save_ui::set_clipboard(im.width, im.height, im.rgba).map(|_| "Copied".into()),
                }
            })
        };
        self.figure.note = Some(if to.is_some() { "Saving…" } else { "Copying…" }.into());
        let task = match to {
            // A path asked for first, on the same thread.
            Some(out) => {
                let stem = self.shown.as_ref().and_then(|s| s.path.file_stem()).map_or("figure".into(), |n| n.to_string_lossy().into_owned());
                let (ext, kind) = match out {
                    Out::Png => ("png", "PNG"),
                    Out::Tiff => ("tif", "TIFF"),
                };
                let mut d = rfd::AsyncFileDialog::new().set_file_name(format!("{stem}_figure.{ext}")).add_filter(kind, &[ext]);
                if let Some(dir) = self.shown.as_ref().and_then(|s| s.path.parent()) {
                    d = d.set_directory(dir);
                }
                Ok(crate::jobs::ask_then(&self.ctx, d.save_file(), move |path, _| match path {
                    Some(path) => draw(Some((path, out))),
                    None => Ok(String::new()),
                }))
            }
            None => Task::spawn_named("figure", crate::repaint(&self.ctx), move |_| draw(None)),
        };
        match task {
            Ok(t) => self.figure.busy = Some(t),
            Err(e) => self.figure.note = Some(format!("Could not start: {e}")),
        }
    }
}
