//! A filter as a box: the one wrapper that makes every [`Filter`] a [`BoxDef`] in the graph.

use std::sync::Arc;

use crate::graph::{BoxDef, Data, DataKind, Feed, Image, In, InputDef, Job, Made, OutputDef, Part, REMOVED, Rgba, Runs, Shape, Values, Wired};
use super::{Cx, Filter, FilterError, ImageInfo, Kind, LayerView, OpensOn, ParamDef, Params, Plane, Quality, Shading, Value};

/// A filter as a box. Its image goes in by the input [`FilterBox::IMAGE`]. A filter that also
/// reads another level of its list ("With", "Apply to", "Patches from") has a second input,
/// [`FilterBox::SECOND`], which may be left without a wire: the filter then uses its own image,
/// as it does for a level that is not below it. That setting keeps its place among the filter's
/// settings, so the others don't move, but the wire is what counts. A filter with a choice of
/// outputs ([`Filter::outputs`]) has an output for each, and is run once for each one wanted,
/// with the choice set to it; any other filter has one output, "Result".
pub struct FilterBox(pub Arc<dyn Filter>);

impl FilterBox {
    /// The key of the image input every filter has.
    pub const IMAGE: &'static str = "image";
    /// The key of the second input of a filter that reads another level of its list.
    pub const SECOND: &'static str = "second";
    /// The key of a filter's only output, and of the first of its choice of outputs.
    pub const RESULT: &'static str = "result";

    /// The filter's setting that names another level of its list: its place and its label.
    fn level_setting(&self) -> Option<(usize, &'static str)> {
        self.0.params(&ImageInfo::default()).iter().enumerate().find(|(_, d)| matches!(d.kind, Kind::Level)).map(|(i, d)| (i, d.label))
    }

    /// Its outputs with these settings, each with the settings the filter is run with to make
    /// it. The first of a choice keeps the key "result", so a wire from a filter's result stays
    /// when the filter gains outputs (a lattice drawn in Bragg); the others are keyed by what a
    /// saved file's name gains for them.
    fn outs(&self, v: &Params) -> Vec<(OutputDef, Params)> {
        let mut v = v.clone();
        self.0.as_box_settings(&mut v);
        let v = &v;
        let image = |key: &str, name: &str, with: &Params| OutputDef { key: key.to_string(), name: name.to_string(), kind: if self.0.colour_output(with) { DataKind::Colour } else { DataKind::Image } };
        let Some(o) = self.0.outputs(v).filter(|o| o.setting < v.len() && !o.each.is_empty()) else {
            return vec![(image(Self::RESULT, "Result", v), v.clone())];
        };
        let mut out = Vec::new();
        for (choice, added, name, given) in &o.each {
            let key = if given.is_empty() { added.trim_start_matches('_') } else { given.as_str() };
            let mut with = v.clone();
            with[o.setting] = Value::Choice(*choice);
            out.push((image(if key.is_empty() { Self::RESULT } else { key }, name, &with), with));
        }
        out
    }

    /// What the result's numbers are: the filter's own where it makes another quantity or has
    /// a colouring of its own, otherwise the input's.
    fn values(&self, v: &Params, input: &Values) -> Values {
        let look = self.0.shading(v);
        if self.0.output_is_other_quantity(v) || look != Shading::Image { Values { unit: String::new(), look } } else { input.clone() }
    }

    /// A result of the filter as the image on its output.
    fn image_of(&self, p: Plane, input: &Image, v: &Params) -> Image {
        // After a filter that changes the size, a reduced copy is of the whole new image.
        let (info, part) = match self.0.output_info(v, &input.info) {
            Some(i) => {
                let part = Part::whole(i.w, i.h, input.part.step);
                (Arc::new(i), part)
            }
            None => (input.info.clone(), input.part),
        };
        Image { w: p.w, h: p.h, data: p.data, frames: 1, part, info, values: self.values(v, &input.values) }
    }
}

/// What is known of the image wired into a filter's box: its size and pixel size, how many frames,
/// and what its numbers are. None if nothing is wired in, or what is isn't known yet.
fn fed(inputs: &[Vec<Feed>]) -> Option<(&ImageInfo, usize, &Values)> {
    match inputs.first()?.first()?.shape {
        Shape::Image { ref info, frames, ref values } => Some((info, frames, values)),
        _ => None,
    }
}

/// The image's size and pixel size for a filter: nothing known is an image of no size.
pub(crate) fn info_of(inputs: &[Vec<Feed>]) -> ImageInfo {
    fed(inputs).map_or_else(ImageInfo::default, |f| f.0.clone())
}

/// The image one wire brings, as the frame a filter works on.
fn frame_of<'a>(wires: Option<&'a Vec<Wired<'a>>>) -> Option<&'a Image> {
    match wires?.first()?.data {
        In::One(Data::Image(ref i)) => Some(i),
        _ => None,
    }
}

impl BoxDef for FilterBox {
    fn id(&self) -> &'static str {
        self.0.id()
    }
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn group(&self) -> &'static str {
        self.0.group()
    }
    fn inputs(&self) -> Vec<InputDef> {
        let mut out = vec![InputDef { key: Self::IMAGE, name: self.0.input_name(), kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() }];
        if let Some((_, label)) = self.level_setting() {
            out.push(InputDef { key: Self::SECOND, name: label, kind: DataKind::Image, optional: true, many: false, per_wire: Vec::new() });
        }
        out
    }
    fn outputs(&self, v: &Params, _inputs: &[Vec<Feed>]) -> Vec<OutputDef> {
        self.outs(v).into_iter().map(|o| o.0).collect()
    }
    fn params(&self, inputs: &[Vec<Feed>]) -> Vec<ParamDef> {
        self.0.params(&info_of(inputs))
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        let outs = self.outs(v);
        let Some((info, frames, values)) = fed(inputs) else { return outs.iter().map(|(o, _)| Shape::Unknown(o.kind)).collect() };
        outs.iter()
            .map(|(_, with)| {
                let info = self.0.output_info(with, info).unwrap_or_else(|| info.clone());
                if self.0.colour_output(with) { Shape::Colour { info } } else { Shape::Image { info, frames, values: self.values(with, values) } }
            })
            .collect()
    }

    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(image) = frame_of(job.inputs.first()) else { return Err(FilterError::Msg("no image".into())) };
        let input = image.frame(0);
        let second = frame_of(job.inputs.get(1)).map(|i| i.frame(0));
        let cx = Cx { info: &image.info, step: image.part.step as f64, stop: job.stop, channels: job.channels, progress: job.progress, note: job.note, slow: job.slow, second: second.as_ref() };
        let outs = self.outs(job.v);
        let mut made: Made = vec![None; outs.len()];
        for (i, (_, with)) in outs.iter().enumerate() {
            if !job.wanted.get(i).copied().unwrap_or(false) {
                continue;
            }
            if self.0.colour_output(with) {
                let c = self.0.colour_picture(&input, with, &cx)?;
                let key = c.key.map(Arc::new);
                let plain = c.plain.map(|d| Arc::new(Image { w: input.w, h: input.h, data: d.into(), frames: 1, part: image.part, info: image.info.clone(), values: self.values(with, &image.values) }));
                made[i] = Some(Data::Colour(Arc::new(Rgba::new(input.w, input.h, c.px, image.part, image.info.clone()).with(key, c.ending).with_plain(plain))));
                continue;
            }
            if !self.0.slow() {
                made[i] = Some(Data::Image(self.image_of(self.0.apply_plane(&input, with, &cx)?, image, with)));
                continue;
            }
            // A slow filter hands over each result as it has it; the last is its result.
            let mut last = None;
            let mut wrong = None;
            self.0.iterate_marked(&input, with, &cx, &mut |d, quality| {
                let d = match crate::filters::whole(d, input.w, input.h) {
                    Ok(d) => d,
                    Err(e) => return wrong = Some(e),
                };
                let result = Data::Image(self.image_of(Plane::new(input.w, input.h, d), image, with));
                let mut now: Made = vec![None; outs.len()];
                now[i] = Some(result.clone());
                emit(now, quality);
                last = Some(result);
            })?;
            match last {
                Some(result) => made[i] = Some(result),
                // Only results that weren't a value for each pixel: the last one's fault is the reason.
                None => return Err(wrong.unwrap_or_else(|| FilterError::Msg("it gave no result".into()))),
            }
        }
        Ok(made)
    }

    fn summary(&self, v: &Params, inputs: &[Vec<Feed>]) -> String {
        self.0.summary(v, &info_of(inputs))
    }
    fn available(&self, inputs: &[Vec<Feed>]) -> bool {
        self.0.available(&info_of(inputs))
    }
    fn main_input(&self) -> Option<usize> {
        Some(0)
    }
    fn removed_from(&self, v: &Params, inputs: &[Vec<Feed>]) -> Option<usize> {
        if self.0.no_removed() {
            return None;
        }
        let outs = self.outs(v);
        let first = &outs[0].1;
        if self.0.output_is_other_quantity(first) || self.0.output_info(first, &info_of(inputs)).is_some() {
            return None;
        }
        // Patch-PCA's Before is the image its patches are cut from.
        let second = self.0.before_level(v).is_some() && inputs.get(1).is_some_and(|w| !w.is_empty());
        Some(second as usize)
    }
    fn runs(&self, _v: &Params) -> Runs {
        if self.0.slow() { Runs::OnRun } else { Runs::WithRequest }
    }
    fn full_only(&self, v: &Params) -> bool {
        self.0.full_only(v)
    }
    fn default_output(&self, v: &Params) -> usize {
        let Some(o) = self.0.outputs(v) else { return 0 };
        let now = v.get(o.setting).map_or(0, |c| c.choice());
        o.each.iter().position(|e| e.0 == now).unwrap_or(0)
    }
    fn leaves_by(&self, v: &Params) -> String {
        if self.0.leaves_by_removed(v) {
            return REMOVED.to_string();
        }
        let outs = self.outputs(v, &[]);
        outs.get(self.default_output(v)).or(outs.first()).map_or_else(|| Self::RESULT.to_string(), |o| o.key.clone())
    }
    fn removed_name(&self) -> &'static str {
        self.0.removed_name()
    }
    fn reach(&self, v: &Params, inputs: &[Vec<Feed>]) -> Option<usize> {
        self.0.reach(v, &info_of(inputs))
    }
    fn map_point(&self, v: &Params, inputs: &[Vec<Feed>], _input: usize, _output: &str, p: [f64; 2], back: bool) -> [f64; 2] {
        self.0.map_point(v, &info_of(inputs), p, back)
    }
    fn state_key(&self) -> u64 {
        self.0.model().map_or(0, |m| m.uid)
    }
    fn recalibrated(&self, v: &Params, from: &ImageInfo, to: &ImageInfo) -> Params {
        self.0.recalibrated(v, from, to)
    }
    fn carry(&self, from: &Params, to: &mut Params, inputs: &[Vec<Feed>]) -> bool {
        self.0.carry(from, to, &info_of(inputs))
    }
    fn opens_on(&self) -> OpensOn {
        self.0.opens_on()
    }
    fn views(&self) -> &'static [LayerView] {
        self.0.views()
    }
    fn as_filter(&self) -> Option<&Arc<dyn Filter>> {
        Some(&self.0)
    }
}
