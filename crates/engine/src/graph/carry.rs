//! A recipe carried to another file: Keep filters and Batch fit the boxes, wires and settings of
//! one file to the next as well as they can be fitted.

use std::collections::{HashMap, HashSet};

use super::data::{Feed, Shape};
use super::def::{OutputDef, info_of};
use super::graph::{BoxId, FileId, Files, OutRef, Recipe, What, Wire};
use crate::layers::{ImageInfo, Kind, ParamDef, Params, Unit, Value};

/// A recipe fitted to another file.
pub struct Carried {
    pub recipe: Recipe,
    /// The boxes (by their numbers in `recipe`) switched off because this file can't run them.
    pub parked: Vec<BoxId>,
    /// The wires left without their channel, as [`Recipe::refit`] gave them.
    pub broken: Vec<Wire>,
}

/// The same setting, with an unset (NaN) value equal to itself.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Num(x), Value::Num(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

/// A length on the first image, as a value on the second: the same physical length if both are
/// calibrated in a unit of length, otherwise the same number of pixels.
fn carried_length(v: f64, from: &ImageInfo, to: &ImageInfo) -> f64 {
    let pixels = v / from.px_len();
    match (from.nm_per_px(), to.nm_per_px()) {
        (Some(a), Some(b)) => pixels * a / b * to.px_len(),
        _ => pixels * to.px_len(),
    }
}

/// Within a setting's range, whole if it has to be.
fn in_range(v: f64, min: f64, max: f64, int: bool) -> f64 {
    let v = v.max(min).min(max.max(min));
    if int { v.round().max(min.ceil()).min(max.max(min).floor().max(min.ceil())) } else { v }
}

/// One setting on the new image.
fn carried_value(i: usize, from_def: &ParamDef, to_def: &ParamDef, v: &Value, from: &ImageInfo, to: &ImageInfo) -> Value {
    // Spots picked by hand belong to the image they were picked on.
    if matches!(to_def.kind, Kind::Points) {
        return to_def.default.clone();
    }
    // A setting this image never offers, such as "all channels" on a single channel.
    if to_def.show_if.is_some_and(|(c, allowed)| c == i && allowed.is_empty()) {
        return to_def.default.clone();
    }
    // Left at the automatic value for its image: use the automatic value for this one.
    if same(v, &from_def.default) {
        return to_def.default.clone();
    }
    match (&to_def.kind, v) {
        (Kind::Num { min, max, int, unit, .. } | Kind::Auto { min, max, int, unit, .. }, Value::Num(x)) => {
            if x.is_nan() {
                return Value::Num(*x);
            }
            let x = if matches!(unit, Unit::Length | Unit::Period) { carried_length(*x, from, to) } else { *x };
            Value::Num(in_range(x, *min, *max, *int))
        }
        (Kind::Typed { min, max, .. }, Value::Num(x)) => Value::Num(x.max(*min).min(*max)),
        (Kind::Choice(names), Value::Choice(c)) => Value::Choice((*c).min(names.len().saturating_sub(1))),
        (Kind::Flags(names), Value::Choice(c)) => Value::Choice(*c & ((1usize << names.len()) - 1)),
        // Weights go with the channels they were set for.
        (Kind::Weights, Value::Weights(w)) if from.channels == to.channels && w.len() == to.channels.len().max(1) => v.clone(),
        _ => to_def.default.clone(),
    }
}

/// A box's settings on another image: a length stays that length in nm, a number is brought into
/// the new range, one left at its automatic value is worked out again. `from_defs` and `to_defs`
/// are its settings for the image it was on and for this one. None if the two images give it
/// different settings, which then start from their defaults.
pub fn carried_params(from_defs: &[ParamDef], to_defs: &[ParamDef], v: &Params, from: &ImageInfo, to: &ImageInfo) -> Option<Params> {
    if from_defs.len() != to_defs.len() || v.len() != to_defs.len() {
        return None;
    }
    Some((0..to_defs.len()).map(|i| carried_value(i, &from_defs[i], &to_defs[i], &v[i], from, to)).collect())
}

/// Whether a box's main input brings an image whose size and pixel size are known.
fn image_known(feeds: &[Vec<Feed>]) -> bool {
    matches!(feeds.first().and_then(|f| f.first()).map(|f| &f.shape), Some(Shape::Image { .. }))
}

impl Recipe {
    /// This recipe for another file. `files` and `following` are the new file; `old` is what
    /// [`super::Graph::shapes`] gave for this recipe on the file it was on; `parked` are the boxes
    /// that were only switched off because that file couldn't run them.
    ///
    /// The copy has new numbers for its boxes. Each wire is fitted to the new file's channels by
    /// name, then by place ([`Recipe::refit`]); one left without a channel stays, broken. Then,
    /// from the file's boxes on, each box's settings are converted from what they were for what it
    /// was fed to what it is fed now, and the box's own say is taken ([`super::BoxDef::carry`]);
    /// one the new file can't run is switched off and listed. A box with a wire to a file of its
    /// own is left reading it. A box whose input isn't known on either file keeps its settings.
    pub fn carried(&self, files: &dyn Files, following: Option<&FileId>, old: &[(OutRef, OutputDef, Shape)], parked: &HashSet<BoxId>) -> Carried {
        let (mut recipe, ids) = self.copied_by();
        let broken = recipe.refit(files, following);
        let was: HashMap<BoxId, BoxId> = ids.iter().map(|(old, new)| (*new, *old)).collect();
        let mut done = HashMap::new();
        let mut off = Vec::new();
        for id in recipe.graph.in_order() {
            let Some(before) = was.get(&id).and_then(|b| self.graph.node(*b)) else { continue };
            let What::Box(def) = &before.what else {
                recipe.graph.shapes_into(id, files, following, &mut done);
                continue;
            };
            let old_feeds = self.graph.feeds(before.id, def, &|o| old.iter().find(|s| s.0 == *o).map(|s| s.2.clone()));
            let new_feeds = recipe.graph.feeds(id, def, &|o| done.get(&o.node)?.iter().find(|d: &&(OutputDef, Shape)| d.0.key == o.output).map(|d| d.1.clone()));
            if image_known(&old_feeds) && image_known(&new_feeds) {
                let (from, to) = (info_of(&old_feeds), info_of(&new_feeds));
                let to_defs = def.params(&new_feeds);
                let src = def.recalibrated(&before.v, &from, &to);
                let mut v = carried_params(&def.params(&old_feeds), &to_defs, &src, &from, &to).unwrap_or_else(|| to_defs.iter().map(|d| d.default.clone()).collect());
                let unfitted = def.carry(&src, &mut v, &new_feeds);
                let was_on = before.on || parked.contains(&before.id);
                let can_run = def.available(&new_feeds);
                let switchable = def.main_input().is_some();
                if let Some(n) = recipe.graph.nodes.iter_mut().find(|n| n.id == id) {
                    n.v = v;
                    if switchable {
                        n.on = was_on && can_run && !unfitted;
                    }
                }
                if switchable && was_on && !can_run {
                    off.push(id);
                }
            }
            recipe.graph.shapes_into(id, files, following, &mut done);
        }
        recipe.touch();
        Carried { recipe, parked: off, broken }
    }
}
