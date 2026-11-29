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
    /// A pixel size set by hand, and whether by a rule for images alike (`HandScales::source`).
    scale: Option<(f64, bool)>,
    print: u64,
}

impl Snap {
    fn reprint(&mut self) {
        let refs: Vec<(u8, &[Item])> = self.measures.iter().map(|(o, v)| (*o, v.as_slice())).collect();
        self.print = print_of(&self.layers, &refs, self.scale);
    }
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

/// Changes the window makes by itself are no steps of their own: the state a step goes back to
/// takes them in. They were steps, so Undo brought back a left-out list numbered for an earlier
/// Patch-PCA fit, and the window then made its change again, which cleared Redo.
impl History {
    /// The window set a layer's setting (a refit's renumbered left-out list, a lattice handed from
    /// Bragg to Patch-PCA or Strain).
    pub(crate) fn window_set(&mut self, image: (u64, usize), layer: u64, index: usize, v: &Value) {
        let Some(now) = self.lines.get_mut(&image).and_then(|l| l.now.as_mut()) else { return };
        if let Some(p) = now.layers.iter_mut().find(|l| l.id == layer).and_then(|l| l.params.get_mut(index)) {
            *p = v.clone();
            now.reprint();
        }
    }

    /// The window gave the image the filters it carried from the last one.
    pub(crate) fn window_layers(&mut self, image: (u64, usize), layers: Vec<Layer>) {
        let Some(now) = self.lines.get_mut(&image).and_then(|l| l.now.as_mut()) else { return };
        now.layers = layers;
        now.reprint();
    }

    /// A pixel size reached the image from a rule set on another one (or left with it): every
    /// state of its history that had the size before has this one, so Undo here doesn't take the
    /// rule away from every image alike.
    fn window_scale(&mut self, image: (u64, usize), scale: Option<(f64, bool)>) {
        let Some(line) = self.lines.get_mut(&image) else { return };
        let Some(old) = line.now.as_ref().map(|n| n.scale).filter(|old| *old != scale) else { return };
        for s in line.undo.iter_mut().chain(line.redo.iter_mut()).chain(line.now.iter_mut()) {
            if s.scale == old {
                s.scale = scale;
                s.reprint();
            }
        }
    }
}

/// Nothing is recorded mid-drag, or while an angle or polygon is being placed: the step is the
/// whole of it. The point following the pointer changed the state every frame, and a few seconds
/// of placing made 180 steps, pushing earlier ones out.
fn waits(dragging: bool, pointer_down: bool, placing: bool) -> bool {
    dragging || pointer_down || placing
}

fn print_of(layers: &[Layer], measures: &[(u8, &[Item])], scale: Option<(f64, bool)>) -> u64 {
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
    scale.map(|(nm, rule)| (nm.to_bits(), rule)).hash(&mut h);
    h.finish()
}

impl App {
    /// The image whose history the keys act on: the one selected, once it is on screen.
    fn history_image(&self) -> Option<(u64, usize)> {
        let e = self.sel_entry()?;
        self.shown.as_ref().filter(|s| s.key == e.key && s.channel == self.channel).map(|s| (s.key, s.channel))
    }

    /// The image's state now, and its fingerprint, taken without copying the measurements.
    fn print_now(&self, image: (u64, usize)) -> (Vec<Layer>, Option<(f64, bool)>, u64) {
        let layers = self.layers.current_layers(image.0, image.1);
        let scale = self.loader.get(image.0, image.1).and_then(|r| r.ok()).and_then(|own| self.hand_scales.source(&own));
        let print = print_of(&layers, &self.measure_refs(image), scale);
        (layers, scale, print)
    }

    /// Once a frame: a finished change to the image on screen becomes a step back.
    pub(crate) fn history_step(&mut self, ctx: &egui::Context) {
        let Some(image) = self.history_image() else { return };
        if waits(self.layers.is_dragging(), ctx.input(|i| i.pointer.any_down()), self.measure_placing()) {
            return;
        }
        let by_hand = self.hand_scales.set_on.take() == Some(image.0);
        let (layers, scale, print) = self.print_now(image);
        if !by_hand {
            self.history.window_scale(image, scale);
        }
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
            if self.hand_scales.source(&own) != snap.scale {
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
        assert_ne!(print_of(&a, &[], None), print_of(&a, &[], Some((0.02, false))));
        assert_ne!(print_of(&a, &[], Some((0.02, true))), print_of(&a, &[], Some((0.02, false))));
        assert_ne!(print_of(&[], &[], None), print_of(&a, &[], None));
    }

    #[test]
    fn nothing_is_recorded_while_a_shape_is_being_placed_or_dragged() {
        assert!(waits(false, false, true));
        assert!(waits(true, false, false) && waits(false, true, false));
        assert!(!waits(false, false, false));
    }

    fn snap(layers: Vec<Layer>, scale: Option<(f64, bool)>) -> Snap {
        let print = print_of(&layers, &[], scale);
        Snap { layers, measures: Vec::new(), scale, print }
    }

    #[test]
    fn a_change_the_window_makes_by_itself_is_no_step_of_its_own() {
        let info = ImageInfo { w: 16, h: 16, ..Default::default() };
        let reg = Registry::builtin();
        let a = vec![Layer::new(reg.get("gaussian").unwrap(), &info)];
        let mut h = History::default();
        let image = (1, 0);
        // A step made by the user, then the window's own change to the setting.
        h.lines.insert(image, Line { undo: vec![snap(Vec::new(), None)], redo: Vec::new(), now: Some(snap(a.clone(), None)) });
        h.window_set(image, a[0].id, 0, &Value::Num(3.0));
        let mut b = a.clone();
        b[0].params[0] = Value::Num(3.0);
        // The state now is the step's: nothing new to record.
        assert_eq!(h.lines[&image].now.as_ref().unwrap().print, print_of(&b, &[], None));
        assert_eq!(h.lines[&image].undo.len(), 1);
        // A rule's pixel size: every state that had none has it.
        h.window_scale(image, Some((0.02, true)));
        let l = &h.lines[&image];
        assert!(l.undo.iter().chain(l.now.iter()).all(|s| s.scale == Some((0.02, true))));
        assert_eq!(l.undo[0].print, print_of(&[], &[], Some((0.02, true))));
    }
}
