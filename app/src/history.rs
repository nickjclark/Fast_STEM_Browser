//! Undo and Redo (Nick, 28 Nov). Each image (file and channel) has its own history for as long as
//! the viewer is open: its filters with their settings (so Bragg's spots and lattices too), its
//! measurements on the image and its FFT, and a pixel size set by hand. A change is recorded once
//! it is finished: not while a slider or anything else is being dragged.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use browse_core::layers::{Layer, Value};
use eframe::egui;

use crate::App;
use crate::measure_ui::Item;

/// The most steps kept for one image.
const MOST: usize = 200;

/// One image's state, and a fingerprint of it.
#[derive(Clone)]
pub(crate) struct Snap {
    layers: Vec<Layer>,
    measures: Vec<(u8, Vec<Item>)>,
    scale: Option<f64>,
    print: u64,
}

#[derive(Default)]
struct Line {
    undo: Vec<Snap>,
    redo: Vec<Snap>,
    now: Option<Snap>,
}

#[derive(Default)]
pub(crate) struct History {
    lines: HashMap<(u64, usize), Line>,
}

fn print_of(layers: &[Layer], measures: &[(u8, &[Item])], scale: Option<f64>) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for l in layers {
        (l.id, l.filter.id(), l.on).hash(&mut h);
        for v in &l.params {
            match v {
                Value::Num(x) => (0u8, x.to_bits()).hash(&mut h),
                Value::Choice(c) => (1u8, *c).hash(&mut h),
                Value::Weights(w) => (2u8, w.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).hash(&mut h),
            }
        }
    }
    for (on, items) in measures {
        on.hash(&mut h);
        for it in items.iter() {
            crate::measure_ui::item_print(it, &mut h);
        }
    }
    scale.map(f64::to_bits).hash(&mut h);
    h.finish()
}

impl App {
    /// The image whose history the keys act on: the one selected, once it is on screen.
    fn history_image(&self) -> Option<(u64, usize)> {
        let e = self.sel_entry()?;
        self.shown.as_ref().filter(|s| s.key == e.key && s.channel == self.channel).map(|s| (s.key, s.channel))
    }

    /// The image's state now, and its fingerprint, taken without copying the measurements.
    fn print_now(&self, image: (u64, usize)) -> (Vec<Layer>, Option<f64>, u64) {
        let layers = self.layers.current_layers(image.0, image.1);
        let scale = self.loader.get(image.0, image.1).and_then(|r| r.ok()).and_then(|own| self.hand_scales.of(&own));
        let print = print_of(&layers, &self.measure_refs(image), scale);
        (layers, scale, print)
    }

    /// Once a frame: a finished change to the image on screen becomes a step back.
    pub(crate) fn history_step(&mut self, ctx: &egui::Context) {
        let Some(image) = self.history_image() else { return };
        // Mid-drag nothing is recorded: the step is the whole drag.
        if self.layers.is_dragging() || ctx.input(|i| i.pointer.any_down()) {
            return;
        }
        let (layers, scale, print) = self.print_now(image);
        if self.history.lines.get(&image).and_then(|l| l.now.as_ref()).is_some_and(|n| n.print == print) {
            return;
        }
        let snap = Snap { layers, measures: self.measure_snapshot(image), scale, print };
        let line = self.history.lines.entry(image).or_default();
        match &line.now {
            Some(_) => {
                let before = line.now.replace(snap).unwrap();
                line.undo.push(before);
                if line.undo.len() > MOST {
                    line.undo.remove(0);
                }
                line.redo.clear();
            }
            None => line.now = Some(snap),
        }
    }

    pub(crate) fn can_undo(&self, redo: bool) -> bool {
        self.history_image().and_then(|i| self.history.lines.get(&i)).is_some_and(|l| if redo { !l.redo.is_empty() } else { !l.undo.is_empty() })
    }

    /// Undo (or Redo) one step on the image on screen.
    pub(crate) fn undo(&mut self, redo: bool) {
        let Some(image) = self.history_image() else { return };
        let Some(line) = self.history.lines.get_mut(&image) else { return };
        let (from, to) = if redo { (&mut line.redo, &mut line.undo) } else { (&mut line.undo, &mut line.redo) };
        let Some(snap) = from.pop() else { return };
        if let Some(now) = line.now.replace(snap.clone()) {
            to.push(now);
        }
        self.restore(image, snap);
    }

    fn restore(&mut self, image: (u64, usize), snap: Snap) {
        self.layers.set_layers(image, snap.layers);
        self.measure_restore(image, snap.measures);
        if let Some(Ok(own)) = self.loader.get(image.0, image.1) {
            if self.hand_scales.of(&own) != snap.scale {
                self.hand_scales.put(&own, snap.scale);
                self.replace_shown(own);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browse_core::layers::{ImageInfo, Registry};

    #[test]
    fn a_change_to_any_setting_changes_the_fingerprint() {
        let info = ImageInfo { w: 16, h: 16, ..Default::default() };
        let reg = Registry::builtin();
        let mut a = vec![Layer::new(reg.get("gaussian").unwrap(), &info)];
        let p0 = print_of(&a, &[], None);
        assert_eq!(p0, print_of(&a, &[], None));
        a[0].params[0] = Value::Num(2.5);
        let p1 = print_of(&a, &[], None);
        assert_ne!(p0, p1);
        a[0].on = false;
        assert_ne!(p1, print_of(&a, &[], None));
        assert_ne!(print_of(&a, &[], None), print_of(&a, &[], Some(0.02)));
        assert_ne!(print_of(&[], &[], None), print_of(&a, &[], None));
    }
}
