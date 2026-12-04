//! Boxes that are not filters: they join or compare what is wired into them.

use std::sync::Arc;

use rayon::prelude::*;

use super::data::{Data, DataKind, Feed, Image, Rgba, Shape, Values};
use super::def::{BoxDef, Frames, In, InputDef, Job, Made, OutputDef, SaveAs};
use crate::contrast::{display_stats, flat_top, percentile};
use crate::filters::{FilterError, Kind, ParamDef, Params, Quality, Unit, Value};

/// The sum, difference, product or quotient of two images, pixel by pixel.
pub struct Maths;

impl Maths {
    pub const A: &'static str = "a";
    pub const B: &'static str = "b";
    pub const RESULT: &'static str = "result";
    /// What the Operation setting offers, in order.
    pub const OPERATIONS: &'static [&'static str] = &["Add", "Subtract", "Multiply", "Divide"];

    fn operation(v: &Params) -> usize {
        v.first().map_or(0, |v| v.choice()).min(Self::OPERATIONS.len() - 1)
    }
}

/// Two images to look at together: the picture shows A and B as it does for two boxes selected
/// at once, and its one output is A minus B.
pub struct Compare;

impl Compare {
    pub const A: &'static str = "a";
    pub const B: &'static str = "b";
    pub const DIFFERENCE: &'static str = "difference";
}

impl BoxDef for Compare {
    fn id(&self) -> &'static str {
        "compare"
    }
    fn name(&self) -> &'static str {
        "Compare"
    }
    fn group(&self) -> &'static str {
        "Combine"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![
            InputDef { key: Self::A, name: "A", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() },
            InputDef { key: Self::B, name: "B", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() },
        ]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::DIFFERENCE.to_string(), name: "Difference".to_string(), kind: DataKind::Image }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::Image { info, frames, values }) => Shape::Image { info: info.clone(), frames: *frames, values: values.clone() },
            _ => Shape::Unknown(DataKind::Image),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let (Some(a), Some(b)) = (job.inputs.first().and_then(|w| w.first()), job.inputs.get(1).and_then(|w| w.first())) else { return Err(FilterError::Msg("no image".into())) };
        let (In::One(a), In::One(b)) = (&a.data, &b.data) else { return Err(FilterError::Msg("no image".into())) };
        let made = super::eval::difference(a, b).map_err(FilterError::Msg)?;
        Ok(job.wanted.iter().map(|wanted| wanted.then(|| made.clone())).collect())
    }
    fn summary(&self, _: &Params, _: &[Vec<Feed>]) -> String {
        "A \u{2212} B".to_string()
    }
    fn compares(&self) -> Option<(usize, usize)> {
        Some((0, 1))
    }
    fn reach(&self, _: &Params, _: &[Vec<Feed>]) -> Option<usize> {
        Some(0)
    }
}

/// Any number of images brought to one range each and added with weights.
///
/// With Normalise on, each image's values are first set against a Low and a High (Auto: the 0.5
/// and 99.5 per cent points of the image) so that Low is 0 and High is 1, and Invert turns that
/// round (1 less it). With it off the values are used as they are, and Invert means minus. The
/// result is the sum of weight times that, not held to any range.
pub struct Mix;

impl Mix {
    pub const IN: &'static str = "in";
    pub const RESULT: &'static str = "result";
    /// The places of a wire's settings (`InputDef::per_wire`).
    pub const WEIGHT: usize = 0;
    pub const INVERT: usize = 1;
    pub const LOW: usize = 2;
    pub const HIGH: usize = 3;
    /// Which points of an image Auto stands for, in per cent.
    const AUTO_LOW: f64 = 0.5;
    const AUTO_HIGH: f64 = 99.5;

    /// Whether the box's Normalise tick is on.
    fn normalised(v: &Params) -> bool {
        v.first().is_some_and(|v| v.choice() & 1 == 1)
    }
    /// Whether any wire leaves a range for the image to give.
    fn has_auto(wires: &[Feed]) -> bool {
        wires.iter().any(|f| f.v.get(Self::LOW).is_none_or(|v| v.num().is_nan()) || f.v.get(Self::HIGH).is_none_or(|v| v.num().is_nan()))
    }
}

impl BoxDef for Mix {
    fn id(&self) -> &'static str {
        "mix"
    }
    fn name(&self) -> &'static str {
        "Mix"
    }
    fn group(&self) -> &'static str {
        "Combine"
    }
    fn inputs(&self) -> Vec<InputDef> {
        let any = Kind::Auto { min: -1e12, max: 1e12, log: false, int: false, unit: Unit::None };
        let per_wire = vec![
            ParamDef { label: "Weight", kind: Kind::Num { min: 0.0, max: 100.0, log: true, int: false, unit: Unit::None }, default: Value::Num(1.0), show_if: None },
            ParamDef { label: "Invert", kind: Kind::Choice(&["Off", "On"]), default: Value::Choice(0), show_if: None },
            ParamDef { label: "Low", kind: any.clone(), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "High", kind: any, default: Value::Num(f64::NAN), show_if: None },
        ];
        vec![InputDef { key: Self::IN, name: "Images", kind: DataKind::Image, optional: false, many: true, per_wire }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::RESULT.to_string(), name: "Mixed".to_string(), kind: DataKind::Image }]
    }
    fn wire_ranges_used(&self, v: &Params) -> bool {
        Self::normalised(v)
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![ParamDef { label: "Normalise", kind: Kind::Flags(&["Normalise"]), default: Value::Choice(1), show_if: None }]
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::Image { info, frames, .. }) => Shape::Image { info: info.clone(), frames: *frames, values: Values::counts() },
            _ => Shape::Unknown(DataKind::Image),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let images: Vec<(&Image, &Params)> = job.inputs.first().into_iter().flatten().filter_map(|w| if let In::One(Data::Image(i)) = &w.data { Some((i, w.v)) } else { None }).collect();
        let Some(&(first, _)) = images.first() else { return Err(FilterError::Msg("no image".into())) };
        if images.iter().any(|(i, _)| (i.info.w, i.info.h, i.w, i.h, i.part) != (first.info.w, first.info.h, first.w, first.h, first.part)) {
            return Err(FilterError::Msg("sizes differ".into()));
        }
        let normalise = Self::normalised(job.v);
        let mut sum = vec![0f32; first.w * first.h];
        for (image, v) in images {
            job.stop.check()?;
            let setting = |at: usize, default: f64| v.get(at).map_or(default, |v| v.num());
            let weight = setting(Self::WEIGHT, 1.0) as f32;
            let invert = v.get(Self::INVERT).is_some_and(|v| v.choice() == 1);
            if weight == 0.0 {
                continue;
            }
            if normalise {
                let (mut low, mut high) = (setting(Self::LOW, f64::NAN) as f32, setting(Self::HIGH, f64::NAN) as f32);
                if low.is_nan() || high.is_nan() {
                    let (sorted, ..) = display_stats(&image.data, 1 << 18);
                    if low.is_nan() {
                        low = percentile(&sorted, Self::AUTO_LOW);
                    }
                    if high.is_nan() {
                        high = percentile(&sorted, Self::AUTO_HIGH);
                    }
                }
                let high = if high > low { high } else { flat_top(low) };
                sum.par_iter_mut().zip(image.data.par_iter()).for_each(|(s, x)| {
                    let t = (x - low) / (high - low);
                    *s += weight * if invert { 1.0 - t } else { t };
                });
            } else {
                let weight = if invert { -weight } else { weight };
                sum.par_iter_mut().zip(image.data.par_iter()).for_each(|(s, x)| *s += weight * x);
            }
        }
        let made = Image { data: sum.into(), w: first.w, h: first.h, frames: 1, part: first.part, info: first.info.clone(), values: Values::counts() };
        Ok(job.wanted.iter().map(|wanted| wanted.then(|| Data::Image(made.clone()))).collect())
    }
    fn summary(&self, _: &Params, inputs: &[Vec<Feed>]) -> String {
        match inputs.first().map_or(0, |w| w.len()) {
            1 => "1 image".to_string(),
            n => format!("{n} images"),
        }
    }
    /// Zero while the images are used as they are or every range is set by hand. Otherwise the
    /// range comes from the whole of an image, so a reduced copy of all of it is made, not the
    /// part on screen.
    fn reach(&self, v: &Params, inputs: &[Vec<Feed>]) -> Option<usize> {
        let auto = Self::normalised(v) && inputs.first().is_some_and(|w| Self::has_auto(w));
        (!auto).then_some(0)
    }
}

/// Any number of images laid over each other in colour: each is brought to one range, tinted with
/// its colour, multiplied by its weight, and the tints are added and cut at full brightness.
///
/// With Normalise on, each image's values are first set against a Low and a High (Auto: the 0.5
/// and 99.5 per cent points of the image) so that Low is 0 and High is 1. With it off they are
/// divided by the largest value of any of the images.
pub struct Overlay;

impl Overlay {
    pub const IN: &'static str = "in";
    pub const PICTURE: &'static str = "picture";
    /// The places of a wire's settings (`InputDef::per_wire`).
    pub const WEIGHT: usize = 0;
    pub const COLOUR: usize = 1;
    pub const LOW: usize = 2;
    pub const HIGH: usize = 3;
    /// What the Colour setting offers, in order, and the red, green and blue of each.
    pub const COLOURS: &'static [&'static str] = &["Red", "Green", "Blue", "Cyan", "Magenta", "Yellow", "White"];
    pub const TINTS: [[f32; 3]; 7] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]];
    /// Which points of an image Auto stands for, in per cent.
    const AUTO_LOW: f64 = 0.5;
    const AUTO_HIGH: f64 = 99.5;

    fn normalised(v: &Params) -> bool {
        v.first().is_some_and(|v| v.choice() & 1 == 1)
    }
    fn has_auto(wires: &[Feed]) -> bool {
        wires.iter().any(|f| f.v.get(Self::LOW).is_none_or(|v| v.num().is_nan()) || f.v.get(Self::HIGH).is_none_or(|v| v.num().is_nan()))
    }
}

impl BoxDef for Overlay {
    fn id(&self) -> &'static str {
        "overlay"
    }
    fn name(&self) -> &'static str {
        "Overlay"
    }
    fn group(&self) -> &'static str {
        "Combine"
    }
    fn inputs(&self) -> Vec<InputDef> {
        let any = Kind::Auto { min: -1e12, max: 1e12, log: false, int: false, unit: Unit::None };
        let per_wire = vec![
            ParamDef { label: "Weight", kind: Kind::Num { min: 0.0, max: 100.0, log: true, int: false, unit: Unit::None }, default: Value::Num(1.0), show_if: None },
            ParamDef { label: "Colour", kind: Kind::Choice(Self::COLOURS), default: Value::Choice(6), show_if: None },
            ParamDef { label: "Low", kind: any.clone(), default: Value::Num(f64::NAN), show_if: None },
            ParamDef { label: "High", kind: any, default: Value::Num(f64::NAN), show_if: None },
        ];
        vec![InputDef { key: Self::IN, name: "Images", kind: DataKind::Image, optional: false, many: true, per_wire }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::PICTURE.to_string(), name: "Overlay".to_string(), kind: DataKind::Colour }]
    }
    fn wire_ranges_used(&self, v: &Params) -> bool {
        Self::normalised(v)
    }
    /// The first picture is white, then red, green, blue, cyan, magenta and yellow, and round again.
    fn wire_start(&self, input: &str, have: usize) -> Option<Params> {
        (input == Self::IN).then(|| vec![Value::Num(1.0), Value::Choice(if have == 0 { 6 } else { (have - 1) % 7 }), Value::Num(f64::NAN), Value::Num(f64::NAN)])
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![ParamDef { label: "Normalise", kind: Kind::Flags(&["Normalise"]), default: Value::Choice(1), show_if: None }]
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::Image { info, .. }) => Shape::Colour { info: info.clone() },
            _ => Shape::Unknown(DataKind::Colour),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let images: Vec<(&Image, &Params)> = job.inputs.first().into_iter().flatten().filter_map(|w| if let In::One(Data::Image(i)) = &w.data { Some((i, w.v)) } else { None }).collect();
        let Some(&(first, _)) = images.first() else { return Err(FilterError::Msg("no image".into())) };
        if images.iter().any(|(i, _)| (i.info.w, i.info.h, i.w, i.h, i.part) != (first.info.w, first.info.h, first.w, first.h, first.part)) {
            return Err(FilterError::Msg("sizes differ".into()));
        }
        let normalise = Self::normalised(job.v);
        let largest = if normalise { 1.0 } else { images.iter().flat_map(|(i, _)| i.data.iter().copied().filter(|x| x.is_finite())).fold(f32::MIN, f32::max).max(f32::MIN_POSITIVE) };
        let n = first.w * first.h;
        let mut sum = vec![[0f32; 3]; n];
        for (image, v) in images {
            job.stop.check()?;
            let setting = |at: usize, default: f64| v.get(at).map_or(default, |v| v.num());
            let weight = setting(Self::WEIGHT, 1.0) as f32;
            if weight == 0.0 {
                continue;
            }
            let tint = Self::TINTS[v.get(Self::COLOUR).map_or(6, |v| v.choice()).min(Self::TINTS.len() - 1)].map(|c| c * weight);
            let (low, scale) = if normalise {
                let (mut low, mut high) = (setting(Self::LOW, f64::NAN) as f32, setting(Self::HIGH, f64::NAN) as f32);
                if low.is_nan() || high.is_nan() {
                    let (sorted, ..) = display_stats(&image.data, 1 << 18);
                    if low.is_nan() {
                        low = percentile(&sorted, Self::AUTO_LOW);
                    }
                    if high.is_nan() {
                        high = percentile(&sorted, Self::AUTO_HIGH);
                    }
                }
                let high = if high > low { high } else { flat_top(low) };
                (low, 1.0 / (high - low))
            } else {
                (0.0, 1.0 / largest)
            };
            sum.par_iter_mut().zip(image.data.par_iter()).for_each(|(s, x)| {
                let t = (x - low) * scale;
                let t = if t.is_nan() { 0.0 } else { t };
                for c in 0..3 {
                    s[c] += t * tint[c];
                }
            });
        }
        let mut px = vec![255u8; n * 4];
        px.par_chunks_mut(4).zip(sum.par_iter()).for_each(|(o, s)| {
            for c in 0..3 {
                o[c] = (s[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        });
        let made = Arc::new(Rgba::new(first.w, first.h, px, first.part, first.info.clone()));
        Ok(job.wanted.iter().map(|wanted| wanted.then(|| Data::Colour(made.clone()))).collect())
    }
    fn summary(&self, _: &Params, inputs: &[Vec<Feed>]) -> String {
        match inputs.first().map_or(0, |w| w.len()) {
            1 => "1 image".to_string(),
            n => format!("{n} images"),
        }
    }
    /// As Mix: zero while the images are used as they are or every range is set by hand.
    fn reach(&self, v: &Params, inputs: &[Vec<Feed>]) -> Option<usize> {
        let auto = Self::normalised(v) && inputs.first().is_some_and(|w| Self::has_auto(w));
        (!auto).then_some(0)
    }
}

/// Writes the image wired into it to a file when the file is saved or a batch is run, in the
/// format its setting chooses, with its label as the ending of the file's name. It has no output,
/// so nothing asks the engine for it.
pub struct Save;

impl Save {
    pub const IN: &'static str = "in";
    /// What the Format setting offers, in order.
    pub const FORMATS: &'static [&'static str] = &["HyperSpy", "TIFF", "PNG"];
}

impl BoxDef for Save {
    fn id(&self) -> &'static str {
        "save"
    }
    fn name(&self) -> &'static str {
        "Save"
    }
    fn group(&self) -> &'static str {
        "Output"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::IN, name: "Image", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        Vec::new()
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![ParamDef { label: "Format", kind: Kind::Choice(Self::FORMATS), default: Value::Choice(0), show_if: None }]
    }
    fn shapes(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<Shape> {
        Vec::new()
    }
    fn run(&self, _: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        Ok(Vec::new())
    }
    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        Self::FORMATS[v.first().map_or(0, |v| v.choice()).min(Self::FORMATS.len() - 1)].to_string()
    }
    fn saves_as(&self, v: &Params) -> Option<SaveAs> {
        Some([SaveAs::Hspy, SaveAs::Tiff, SaveAs::Png][v.first().map_or(0, |v| v.choice()).min(Self::FORMATS.len() - 1)])
    }
}

/// The image one input brings.
fn image_in<'a>(job: &'a Job, input: usize) -> Option<&'a Image> {
    match &job.inputs.get(input)?.first()?.data {
        In::One(Data::Image(i)) => Some(i),
        _ => None,
    }
}

impl BoxDef for Maths {
    fn id(&self) -> &'static str {
        "maths"
    }
    fn name(&self) -> &'static str {
        "Maths"
    }
    fn group(&self) -> &'static str {
        "Combine"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![
            InputDef { key: Self::A, name: "A", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() },
            InputDef { key: Self::B, name: "B", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() },
        ]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::RESULT.to_string(), name: "Result".to_string(), kind: DataKind::Image }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        vec![ParamDef { label: "Operation", kind: Kind::Choice(Self::OPERATIONS), default: Value::Choice(0), show_if: None }]
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        // What the first one is, with its numbers kept only while they are still what they were.
        let kept = Self::operation(v) < 2;
        vec![match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::Image { info, frames, values }) => Shape::Image { info: info.clone(), frames: *frames, values: if kept { values.clone() } else { Values::counts() } },
            _ => Shape::Unknown(DataKind::Image),
        }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let (Some(a), Some(b)) = (image_in(job, 0), image_in(job, 1)) else { return Err(FilterError::Msg("no image".into())) };
        if (a.info.w, a.info.h, a.w, a.h, a.part) != (b.info.w, b.info.h, b.w, b.h, b.part) {
            return Err(FilterError::Msg("sizes differ".into()));
        }
        let op = Self::operation(job.v);
        let sum = |(x, y): (&f32, &f32)| match op {
            0 => x + y,
            1 => x - y,
            2 => x * y,
            _ if *y == 0.0 => 0.0,
            _ => x / y,
        };
        let data: Vec<f32> = a.data.par_iter().zip(b.data.par_iter()).map(sum).collect();
        let values = if op < 2 { a.values.clone() } else { Values::counts() };
        let made = Image { data: data.into(), w: a.w, h: a.h, frames: 1, part: a.part, info: a.info.clone(), values };
        Ok(job.wanted.iter().map(|wanted| wanted.then(|| Data::Image(made.clone()))).collect())
    }
    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        ["A + B", "A \u{2212} B", "A \u{d7} B", "A \u{f7} B"][Self::operation(v)].to_string()
    }
    fn reach(&self, _: &Params, _: &[Vec<Feed>]) -> Option<usize> {
        Some(0)
    }
}

/// Some of the frames of a series, from First to Last counted from 1. The same number gives that
/// one frame as an image; a single image gives itself. It is never run: its output is the frames
/// of its input.
pub struct FramesBox;

impl FramesBox {
    pub const IMAGE: &'static str = "image";
    pub const RESULT: &'static str = "result";
    /// The places of its settings.
    pub const FIRST: usize = 0;
    pub const LAST: usize = 1;

    /// How many frames the image wired in has, if one is.
    fn in_frames(inputs: &[Vec<Feed>]) -> Option<usize> {
        match inputs.first()?.first().map(|f| &f.shape)? {
            Shape::Image { frames, .. } => Some(*frames),
            _ => None,
        }
    }
    /// First and Last, counted from 1.
    fn range(v: &Params) -> (usize, usize) {
        let at = |i: usize| v.get(i).map_or(1.0, |v| v.num());
        let first = at(Self::FIRST).max(1.0) as usize;
        (first, (at(Self::LAST).max(1.0) as usize).max(first))
    }
}

impl BoxDef for FramesBox {
    fn id(&self) -> &'static str {
        "frames"
    }
    fn name(&self) -> &'static str {
        "Frames"
    }
    fn group(&self) -> &'static str {
        "Series"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::IMAGE, name: "Image", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: Self::RESULT.to_string(), name: "Frames".to_string(), kind: DataKind::Image }]
    }
    fn params(&self, inputs: &[Vec<Feed>]) -> Vec<ParamDef> {
        let n = Self::in_frames(inputs).unwrap_or(1).max(1);
        let kind = Kind::Num { min: 1.0, max: n as f64, log: false, int: true, unit: Unit::None };
        vec![
            ParamDef { label: "First", kind: kind.clone(), default: Value::Num(1.0), show_if: None },
            ParamDef { label: "Last", kind, default: Value::Num(n as f64), show_if: None },
        ]
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![inputs.first().and_then(|w| w.first()).map_or(Shape::Unknown(DataKind::Image), |f| f.shape.clone())]
    }
    fn run(&self, _: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        Err(FilterError::Msg("a box that picks frames is not run".into()))
    }
    fn summary(&self, v: &Params, _: &[Vec<Feed>]) -> String {
        match Self::range(v) {
            (first, last) if first == last => format!("{first}"),
            (first, last) => format!("{first} to {last}"),
        }
    }
    fn available(&self, inputs: &[Vec<Feed>]) -> bool {
        Self::in_frames(inputs).is_some_and(|n| n > 1)
    }
    fn main_input(&self) -> Option<usize> {
        Some(0)
    }
    fn frames(&self, v: &Params, inputs: &[Vec<Feed>]) -> Frames {
        let (first, last) = Self::range(v);
        // Held to the frames the input has, the last of them when both are past its end.
        let (first, last) = match Self::in_frames(inputs) {
            Some(n) => (first.min(n.max(1)), last.min(n.max(1))),
            None => (first, last),
        };
        Frames::Picked { first: first - 1, count: last - first + 1 }
    }
    /// Last never goes below First: the one not moved follows.
    fn tidy_settings(&self, old: &Params, new: &Params) -> Params {
        let mut v = new.clone();
        let at = |p: &Params, i: usize| p.get(i).map(|v| v.num());
        if let (Some(first), Some(last)) = (at(&v, Self::FIRST), at(&v, Self::LAST)) {
            if last < first {
                let moved_first = at(old, Self::FIRST) != Some(first);
                v[if moved_first { Self::LAST } else { Self::FIRST }] = Value::Num(if moved_first { first } else { last });
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;
    use std::sync::{Arc, Mutex};

    use super::super::def::{Pass, Wired};
    use super::*;
    use crate::filters::{ImageInfo, NoChannels, Plane, Shading, Stop};

    fn on_wire(w: usize, h: usize, data: Vec<f32>, values: Values) -> Image {
        let info = ImageInfo { w, h, ..Default::default() };
        Image { data: Plane::new(w, h, data).data, w, h, frames: 1, part: super::super::data::Part::whole(w, h, 1), info: Arc::new(info), values }
    }

    /// What Maths makes of two images with an operation.
    fn run(op: usize, a: &Image, b: &Image) -> Result<Image, FilterError> {
        let none = Vec::new();
        let wire = |i: &Image| vec![Wired { data: In::One(Data::Image(i.clone())), v: &none }];
        let inputs = [wire(a), wire(b)];
        let v = vec![Value::Choice(op)];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let made = Maths.run(&Job { inputs: &inputs, v: &v, wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &crate::graph::Slot::default(), room: &|_| true }, &mut |_, _| {})?;
        match made.into_iter().next().flatten() {
            Some(Data::Image(i)) => Ok(i),
            _ => panic!("no image"),
        }
    }

    #[test]
    fn maths_adds_subtracts_multiplies_and_divides_made_up_planes() {
        let a = on_wire(3, 2, vec![6.0, -2.0, 0.5, 8.0, 0.0, 9.0], Values::counts());
        let b = on_wire(3, 2, vec![3.0, 4.0, 0.0, -2.0, 0.0, 0.5], Values::counts());
        let by = |op: usize| run(op, &a, &b).unwrap().data.to_vec();
        assert_eq!(by(0), vec![9.0, 2.0, 0.5, 6.0, 0.0, 9.5]);
        assert_eq!(by(1), vec![3.0, -6.0, 0.5, 10.0, 0.0, 8.5]);
        assert_eq!(by(2), vec![18.0, -8.0, 0.0, -16.0, 0.0, 4.5]);
        // A division by zero gives 0.
        assert_eq!(by(3), vec![2.0, -0.5, 0.0, -4.0, 0.0, 18.0]);
        // The result is A's size and place.
        let r = run(0, &a, &b).unwrap();
        assert_eq!((r.w, r.h, r.frames, r.part, r.info.w), (3, 2, 1, a.part, 3));
    }

    #[test]
    fn maths_passes_a_bad_pixel_on_as_one_and_refuses_two_sizes() {
        let a = on_wire(2, 1, vec![f32::NAN, f32::INFINITY], Values::counts());
        let b = on_wire(2, 1, vec![1.0, 1.0], Values::counts());
        let r = run(0, &a, &b).unwrap().data.to_vec();
        assert!(r[0].is_nan() && r[1] == f32::INFINITY);
        let wide = on_wire(3, 1, vec![1.0; 3], Values::counts());
        assert!(matches!(run(0, &a, &wide), Err(FilterError::Msg(m)) if m == "sizes differ"));
        // The same size as another part of it: also different.
        let mut part = b.clone();
        part.part = super::super::data::Part::whole(2, 1, 2);
        assert!(matches!(run(0, &a, &part), Err(FilterError::Msg(m)) if m == "sizes differ"));
    }

    #[test]
    fn maths_keeps_a_unit_through_add_and_subtract_and_not_through_multiply_and_divide() {
        let volts = Values { unit: "V".into(), look: Shading::Image };
        let feed = |values: &Values| vec![vec![Feed { shape: Shape::Image { info: ImageInfo::default(), frames: 3, values: values.clone() }, v: Vec::new() }]];
        let shape = |op: usize| match &Maths.shapes(&vec![Value::Choice(op)], &feed(&volts))[0] {
            Shape::Image { values, frames, .. } => (values.unit.clone(), *frames),
            _ => panic!("not an image"),
        };
        assert_eq!([shape(0), shape(1), shape(2), shape(3)], [("V".to_string(), 3), ("V".to_string(), 3), (String::new(), 3), (String::new(), 3)]);
        assert!(matches!(Maths.shapes(&vec![Value::Choice(0)], &[])[0], Shape::Unknown(DataKind::Image)));
        let a = on_wire(1, 1, vec![4.0], volts.clone());
        assert_eq!(run(0, &a, &a).unwrap().values, volts);
        assert_eq!(run(2, &a, &a).unwrap().values, Values::counts());
    }

    #[test]
    fn maths_has_two_inputs_one_setting_and_says_what_it_does() {
        let inputs = Maths.inputs();
        assert_eq!(inputs.iter().map(|i| (i.key, i.name, i.kind, i.optional, i.many)).collect::<Vec<_>>(), vec![("a", "A", DataKind::Image, false, false), ("b", "B", DataKind::Image, false, false)]);
        assert_eq!(Maths.main_input(), None);
        let params = Maths.params(&[]);
        assert_eq!((params.len(), params[0].label, params[0].default.clone()), (1, "Operation", Value::Choice(0)));
        assert!(matches!(params[0].kind, Kind::Choice(names) if names == ["Add", "Subtract", "Multiply", "Divide"]));
        assert_eq!((Maths.id(), Maths.name(), Maths.group()), ("maths", "Maths", "Combine"));
        let outs = Maths.outputs(&vec![Value::Choice(0)], &[]);
        assert_eq!(outs.iter().map(|o| (o.key.as_str(), o.name.as_str())).collect::<Vec<_>>(), vec![("result", "Result")]);
        let summary = |op: usize| Maths.summary(&vec![Value::Choice(op)], &[]);
        assert_eq!((summary(0), summary(1), summary(2), summary(3)), ("A + B".into(), "A \u{2212} B".into(), "A \u{d7} B".into(), "A \u{f7} B".into()));
        assert_eq!(Maths.reach(&vec![Value::Choice(0)], &[]), Some(0));
    }

    // ---------------------------------------------------------------- Mix

    const AUTO: f64 = f64::NAN;

    /// A wire's settings: weight, Invert (0 off, 1 on), Low, High.
    fn wire(weight: f64, invert: usize, low: f64, high: f64) -> Params {
        vec![Value::Num(weight), Value::Choice(invert), Value::Num(low), Value::Num(high)]
    }

    /// What Mix makes of the images, each with its wire's settings.
    fn mixed(normalise: bool, wires: &[(&Image, Params)]) -> Result<Image, FilterError> {
        let inputs = [wires.iter().map(|(i, v)| Wired { data: In::One(Data::Image((*i).clone())), v }).collect::<Vec<_>>()];
        let v = vec![Value::Choice(normalise as usize)];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let made = Mix.run(&Job { inputs: &inputs, v: &v, wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &crate::graph::Slot::default(), room: &|_| true }, &mut |_, _| {})?;
        match made.into_iter().next().flatten() {
            Some(Data::Image(i)) => Ok(i),
            _ => panic!("no image"),
        }
    }

    /// A made-up plane from a function of the pixel's place.
    fn made_up(w: usize, h: usize, mut f: impl FnMut(f32, f32) -> f32) -> Image {
        on_wire(w, h, (0..w * h).map(|at| f((at % w) as f32, (at / w) as f32)).collect(), Values::counts())
    }

    /// How alike two images' patterns are: 1 the same but for scale and offset, 0 unrelated.
    fn likeness(a: &[f32], b: &[f32]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().map(|x| *x as f64).sum::<f64>() / n, b.iter().map(|x| *x as f64).sum::<f64>() / n);
        let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            let (p, q) = (*x as f64 - ma, *y as f64 - mb);
            ab += p * q;
            aa += p * p;
            bb += q * q;
        }
        ab / (aa * bb).sqrt()
    }

    /// Two images that have nothing in common but their size, one about 2,000 times the other.
    fn far_apart() -> (Image, Image) {
        let mut seed = 7u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let a = made_up(64, 64, |x, y| (x * 0.31).sin() * (y * 0.23).cos() + 0.2 * noise());
        let b = made_up(64, 64, |x, y| 2000.0 * ((x * 0.11 + y * 0.17).sin() + 0.2 * noise()) + 40000.0);
        (a, b)
    }

    #[test]
    fn mix_with_normalise_on_is_like_both_inputs_and_with_it_off_is_the_weighted_sum() {
        let (a, b) = far_apart();
        let one = || wire(1.0, 0, AUTO, AUTO);
        let on = mixed(true, &[(&a, one()), (&b, one())]).unwrap();
        assert!(likeness(&on.data, &a.data) > 0.5 && likeness(&on.data, &b.data) > 0.5, "{} {}", likeness(&on.data, &a.data), likeness(&on.data, &b.data));
        // As they are, the larger drowns the other, and the sum is exact.
        let off = mixed(false, &[(&a, wire(0.5, 0, AUTO, AUTO)), (&b, wire(3.0, 0, AUTO, AUTO))]).unwrap();
        assert!(likeness(&off.data, &a.data) < 0.1 && likeness(&off.data, &b.data) > 0.999);
        for k in 0..64 * 64 {
            assert_eq!(off.data[k], 0.5 * a.data[k] + 3.0 * b.data[k], "pixel {k}");
        }
        assert_eq!((off.w, off.h, off.frames, off.part, off.values.clone()), (64, 64, 1, a.part, Values::counts()));
    }

    #[test]
    fn mix_weights_ranges_and_invert_mean_what_they_say() {
        let a = on_wire(2, 2, vec![0.0, 5.0, 10.0, 20.0], Values::counts());
        let b = on_wire(2, 2, vec![1.0, 1.0, 3.0, -1.0], Values::counts());
        let by = |normalise: bool, wires: &[(&Image, Params)]| mixed(normalise, wires).unwrap().data.to_vec();
        // A range set by hand: Low is 0 and High is 1, and nothing is held to it.
        assert_eq!(by(true, &[(&a, wire(1.0, 0, 0.0, 10.0))]), vec![0.0, 0.5, 1.0, 2.0]);
        assert_eq!(by(true, &[(&a, wire(2.0, 0, 0.0, 10.0))]), vec![0.0, 1.0, 2.0, 4.0]);
        // Invert turns it round, or with Normalise off makes it minus.
        assert_eq!(by(true, &[(&a, wire(1.0, 1, 0.0, 10.0))]), vec![1.0, 0.5, 0.0, -1.0]);
        assert_eq!(by(false, &[(&a, wire(1.0, 1, 0.0, 10.0))]), vec![0.0, -5.0, -10.0, -20.0]);
        // A weight of 0 leaves the image out, with Auto or not.
        assert_eq!(by(true, &[(&a, wire(0.0, 0, AUTO, AUTO)), (&b, wire(1.0, 0, 0.0, 1.0))]), vec![1.0, 1.0, 3.0, -1.0]);
        assert_eq!(by(false, &[(&a, wire(0.0, 0, AUTO, AUTO)), (&b, wire(1.0, 0, AUTO, AUTO))]), vec![1.0, 1.0, 3.0, -1.0]);
        // Three inputs.
        assert_eq!(by(false, &[(&a, wire(1.0, 0, AUTO, AUTO)), (&b, wire(10.0, 0, AUTO, AUTO)), (&a, wire(1.0, 1, AUTO, AUTO))]), vec![10.0, 10.0, 30.0, -10.0]);
        // One end by hand, the other Auto: the 0.5 and 99.5 per cent points of an image of 0 to 99.
        let ramp = on_wire(10, 10, (0..100).map(|k| k as f32).collect(), Values::counts());
        let t = by(true, &[(&ramp, wire(1.0, 0, AUTO, AUTO))]);
        assert_eq!((t[0], t[99]), (0.0, 1.0));
        assert!((t[50] - 50.0 / 99.0).abs() < 1e-6);
        let t = by(true, &[(&ramp, wire(1.0, 0, 10.0, AUTO))]);
        assert_eq!((t[10], t[99]), (0.0, 1.0));
        let t = by(true, &[(&ramp, wire(1.0, 0, AUTO, 198.0))]);
        assert_eq!((t[0], t[99]), (0.0, 0.5));
        // An image of one value has no range: it is 0 away from its own value.
        let flat = on_wire(2, 2, vec![7.0; 4], Values::counts());
        assert_eq!(by(true, &[(&flat, wire(1.0, 0, AUTO, AUTO))]), vec![0.0; 4]);
    }

    #[test]
    fn mix_refuses_two_sizes_has_no_image_for_none_and_passes_a_bad_pixel_on_as_one() {
        let a = on_wire(2, 1, vec![f32::NAN, 3.0], Values::counts());
        let wide = on_wire(3, 1, vec![1.0; 3], Values::counts());
        let one = || wire(1.0, 0, AUTO, AUTO);
        assert!(matches!(mixed(false, &[(&a, one()), (&wide, one())]), Err(FilterError::Msg(m)) if m == "sizes differ"));
        assert!(matches!(mixed(true, &[]), Err(FilterError::Msg(m)) if m == "no image"));
        let r = mixed(false, &[(&a, one()), (&a, one())]).unwrap().data.to_vec();
        assert!(r[0].is_nan() && r[1] == 6.0);
    }

    #[test]
    fn mix_has_one_input_for_many_images_with_four_settings_for_each_and_a_tick() {
        let inputs = Mix.inputs();
        assert_eq!(inputs.len(), 1);
        let i = &inputs[0];
        assert_eq!((i.key, i.name, i.kind, i.optional, i.many), ("in", "Images", DataKind::Image, false, true));
        assert_eq!(i.per_wire.iter().map(|d| d.label).collect::<Vec<_>>(), ["Weight", "Invert", "Low", "High"]);
        assert_eq!(i.per_wire[0].default, Value::Num(1.0));
        assert!(matches!(i.per_wire[0].kind, Kind::Num { min, max, .. } if min == 0.0 && max == 100.0));
        assert_eq!(i.per_wire[1].default, Value::Choice(0));
        assert!(matches!(i.per_wire[1].kind, Kind::Choice(names) if names == ["Off", "On"]));
        assert!(i.per_wire[2..].iter().all(|d| matches!(d.kind, Kind::Auto { .. }) && d.default.num().is_nan()));
        let params = Mix.params(&[]);
        assert_eq!((params.len(), params[0].label, params[0].default.clone()), (1, "Normalise", Value::Choice(1)));
        assert!(matches!(params[0].kind, Kind::Flags(names) if names == ["Normalise"]));
        assert_eq!((Mix.id(), Mix.name(), Mix.group(), Mix.main_input()), ("mix", "Mix", "Combine", None));
        let outs = Mix.outputs(&vec![Value::Choice(1)], &[]);
        assert_eq!(outs.iter().map(|o| (o.key.as_str(), o.name.as_str(), o.kind)).collect::<Vec<_>>(), vec![("result", "Mixed", DataKind::Image)]);
        // What it is is the first image's size and frames, in counts.
        let feed = |v: Params| Feed { shape: Shape::Image { info: ImageInfo { w: 8, h: 8, ..Default::default() }, frames: 3, values: Values { unit: "V".into(), look: Shading::Image } }, v };
        let shapes = Mix.shapes(&vec![Value::Choice(1)], &[vec![feed(wire(1.0, 0, AUTO, AUTO)), feed(wire(1.0, 0, AUTO, AUTO))]]);
        assert!(matches!(&shapes[0], Shape::Image { info, frames: 3, values } if info.w == 8 && *values == Values::counts()));
        assert!(matches!(Mix.shapes(&vec![Value::Choice(1)], &[Vec::new()])[0], Shape::Unknown(DataKind::Image)));
        let summary = |n: usize| Mix.summary(&vec![Value::Choice(1)], &[(0..n).map(|_| feed(wire(1.0, 0, AUTO, AUTO))).collect()]);
        assert_eq!((summary(1), summary(2)), ("1 image".to_string(), "2 images".to_string()));
    }

    #[test]
    fn mix_needs_the_whole_image_only_while_a_range_comes_from_it() {
        let feed = |v: Params| Feed { shape: Shape::Unknown(DataKind::Image), v };
        let on = vec![Value::Choice(1)];
        let off = vec![Value::Choice(0)];
        let auto = vec![feed(wire(1.0, 0, AUTO, AUTO)), feed(wire(1.0, 0, 0.0, 1.0))];
        let by_hand = vec![feed(wire(1.0, 0, 0.0, 1.0)), feed(wire(2.0, 1, -5.0, 5.0))];
        let half = vec![feed(wire(1.0, 0, 0.0, 1.0)), feed(wire(1.0, 0, 0.0, AUTO))];
        assert_eq!((Mix.reach(&on, &[auto.clone()]), Mix.reach(&on, &[half]), Mix.reach(&on, &[by_hand.clone()])), (None, None, Some(0)));
        assert_eq!((Mix.reach(&off, &[auto]), Mix.reach(&off, &[by_hand])), (Some(0), Some(0)));
    }

    // ---------------------------------------------------------------- Overlay

    /// A wire of an Overlay: weight, colour (an index of `Overlay::COLOURS`), Low and High.
    fn tinted(weight: f64, colour: usize, low: f64, high: f64) -> Params {
        vec![Value::Num(weight), Value::Choice(colour), Value::Num(low), Value::Num(high)]
    }

    /// What an Overlay makes of the images, each with its wire's settings.
    fn overlaid(normalise: bool, wires: &[(&Image, Params)]) -> Result<Arc<Rgba>, FilterError> {
        let inputs = [wires.iter().map(|(i, v)| Wired { data: In::One(Data::Image((*i).clone())), v }).collect::<Vec<_>>()];
        let v = vec![Value::Choice(normalise as usize)];
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let made = Overlay.run(&Job { inputs: &inputs, v: &v, wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &crate::graph::Slot::default(), room: &|_| true }, &mut |_, _| {})?;
        match made.into_iter().next().flatten() {
            Some(Data::Colour(c)) => Ok(c),
            _ => panic!("no colour picture"),
        }
    }

    #[test]
    fn one_white_input_gives_grey_equal_to_its_normalised_values() {
        let a = on_wire(4, 1, vec![0.0, 25.0, 50.0, 100.0], Values::counts());
        let c = overlaid(true, &[(&a, tinted(1.0, 6, 0.0, 100.0))]).unwrap();
        let got: Vec<[u8; 3]> = (0..4).map(|x| c.rgb_at(x, 0).unwrap()).collect();
        assert_eq!(got, vec![[0, 0, 0], [64, 64, 64], [128, 128, 128], [255, 255, 255]]);
        assert_eq!((c.w, c.h, c.px.len(), c.part, c.px[3]), (4, 1, 16, a.part, 255));
        // Its brightness is that grey.
        assert_eq!(c.bright.to_vec(), vec![0.0, 64.0, 128.0, 255.0].iter().map(|v: &f32| v * 0.2126 + v * 0.7152 + v * 0.0722).collect::<Vec<_>>());
    }

    #[test]
    fn red_and_green_make_yellow_where_both_are_full_and_the_sum_is_cut_at_full_brightness() {
        let red = on_wire(3, 1, vec![100.0, 0.0, 100.0], Values::counts());
        let green = on_wire(3, 1, vec![100.0, 100.0, 0.0], Values::counts());
        let c = overlaid(true, &[(&red, tinted(1.0, 0, 0.0, 100.0)), (&green, tinted(1.0, 1, 0.0, 100.0))]).unwrap();
        assert_eq!((c.rgb_at(0, 0), c.rgb_at(1, 0), c.rgb_at(2, 0)), (Some([255, 255, 0]), Some([0, 255, 0]), Some([255, 0, 0])));
        // Two white inputs of 0.75 add to more than full: held at 255. Weight scales each.
        let a = on_wire(1, 1, vec![75.0], Values::counts());
        let c = overlaid(true, &[(&a, tinted(1.0, 6, 0.0, 100.0)), (&a, tinted(1.0, 6, 0.0, 100.0))]).unwrap();
        assert_eq!(c.rgb_at(0, 0), Some([255, 255, 255]));
        let c = overlaid(true, &[(&a, tinted(0.5, 6, 0.0, 100.0)), (&a, tinted(0.0, 0, 0.0, 100.0))]).unwrap();
        assert_eq!(c.rgb_at(0, 0), Some([96, 96, 96]));
        // Below Low is black, above High full.
        let wide = on_wire(2, 1, vec![-50.0, 500.0], Values::counts());
        let c = overlaid(true, &[(&wide, tinted(1.0, 2, 0.0, 100.0))]).unwrap();
        assert_eq!((c.rgb_at(0, 0), c.rgb_at(1, 0)), (Some([0, 0, 0]), Some([0, 0, 255])));
    }

    #[test]
    fn without_normalise_every_input_is_divided_by_the_largest_value_of_all() {
        let small = on_wire(2, 1, vec![0.0, 50.0], Values::counts());
        let big = on_wire(2, 1, vec![0.0, 200.0], Values::counts());
        let c = overlaid(false, &[(&small, tinted(1.0, 0, f64::NAN, f64::NAN)), (&big, tinted(1.0, 2, f64::NAN, f64::NAN))]).unwrap();
        assert_eq!(c.rgb_at(1, 0), Some([64, 0, 255]));
    }

    #[test]
    fn an_overlay_refuses_two_sizes_has_no_image_for_none_and_ignores_a_bad_pixel() {
        let a = on_wire(2, 1, vec![f32::NAN, 100.0], Values::counts());
        let wide = on_wire(3, 1, vec![1.0; 3], Values::counts());
        let one = || tinted(1.0, 6, 0.0, 100.0);
        assert!(matches!(overlaid(true, &[(&a, one()), (&wide, one())]), Err(FilterError::Msg(m)) if m == "sizes differ"));
        assert!(matches!(overlaid(true, &[]), Err(FilterError::Msg(m)) if m == "no image"));
        let c = overlaid(true, &[(&a, one())]).unwrap();
        assert_eq!((c.rgb_at(0, 0), c.rgb_at(1, 0)), (Some([0, 0, 0]), Some([255, 255, 255])));
    }

    #[test]
    fn an_overlay_has_one_input_for_many_images_and_starts_each_wire_in_the_next_colour() {
        let inputs = Overlay.inputs();
        let i = &inputs[0];
        assert_eq!((i.key, i.name, i.kind, i.optional, i.many), ("in", "Images", DataKind::Image, false, true));
        assert_eq!(i.per_wire.iter().map(|d| d.label).collect::<Vec<_>>(), ["Weight", "Colour", "Low", "High"]);
        assert!(matches!(i.per_wire[1].kind, Kind::Choice(names) if names == ["Red", "Green", "Blue", "Cyan", "Magenta", "Yellow", "White"]));
        assert_eq!(Overlay.params(&[])[0].label, "Normalise");
        assert_eq!((Overlay.id(), Overlay.name(), Overlay.group(), Overlay.main_input()), ("overlay", "Overlay", "Combine", None));
        let outs = Overlay.outputs(&vec![Value::Choice(1)], &[]);
        assert_eq!(outs.iter().map(|o| (o.key.as_str(), o.name.as_str(), o.kind)).collect::<Vec<_>>(), vec![("picture", "Overlay", DataKind::Colour)]);
        let colours: Vec<usize> = (0..9).map(|n| Overlay.wire_start("in", n).unwrap()[1].choice()).collect();
        assert_eq!(colours, vec![6, 0, 1, 2, 3, 4, 5, 6, 0]);
        assert!(Overlay.wire_start("other", 0).is_none());
        let feed = Feed { shape: Shape::Image { info: ImageInfo { w: 8, h: 6, ..Default::default() }, frames: 1, values: Values::counts() }, v: tinted(1.0, 6, f64::NAN, f64::NAN) };
        assert!(matches!(&Overlay.shapes(&vec![Value::Choice(1)], &[vec![feed]])[0], Shape::Colour { info } if (info.w, info.h) == (8, 6)));
        assert!(matches!(Overlay.shapes(&vec![Value::Choice(1)], &[Vec::new()])[0], Shape::Unknown(DataKind::Colour)));
        assert_eq!(Overlay.summary(&vec![Value::Choice(1)], &[vec![Feed { shape: Shape::Unknown(DataKind::Image), v: Vec::new() }; 3]]), "3 images");
    }

    #[test]
    fn an_overlay_needs_the_whole_image_only_while_a_range_comes_from_it() {
        let feed = |v: Params| Feed { shape: Shape::Unknown(DataKind::Image), v };
        let on = vec![Value::Choice(1)];
        let auto = vec![feed(tinted(1.0, 6, f64::NAN, f64::NAN))];
        let by_hand = vec![feed(tinted(1.0, 6, 0.0, 1.0))];
        assert_eq!((Overlay.reach(&on, &[auto.clone()]), Overlay.reach(&on, &[by_hand.clone()]), Overlay.reach(&vec![Value::Choice(0)], &[auto])), (None, Some(0), Some(0)));
    }

    #[test]
    fn a_colour_picture_shrunk_or_cut_keeps_its_place_and_means() {
        let px: Vec<u8> = (0..16u8).flat_map(|i| [i * 10, 255 - i, 7, 255]).collect();
        let c = Rgba::new(4, 4, px, super::super::data::Part::whole(4, 4, 1), Arc::new(ImageInfo { w: 4, h: 4, ..Default::default() }));
        let r = c.reduced(2);
        assert_eq!((r.w, r.h, r.part.step, r.part.rect), (2, 2, 2, [0, 0, 4, 4]));
        // The first block: pixels 0, 1, 4, 5 of the red channel (0, 10, 40, 50).
        assert_eq!(r.rgb_at(0, 0).map(|p| p[0]), Some(25));
        let cut = c.cropped(1, 2, 2, 1);
        assert_eq!((cut.w, cut.h, cut.part.rect, cut.part.step), (2, 1, [1, 2, 3, 3], 1));
        assert_eq!(cut.rgb_at(0, 0), c.rgb_at(1, 2));
        assert_eq!(cut.rgb_at(2, 0), None);
    }

    // ---------------------------------------------------------------- Frames

    #[test]
    fn the_frames_box_keeps_last_from_going_below_first_by_moving_the_one_not_moved() {
        let v = |a: f64, b: f64| vec![Value::Num(a), Value::Num(b)];
        // First moved up past Last: Last follows.
        assert_eq!(FramesBox.tidy_settings(&v(2.0, 5.0), &v(7.0, 5.0)), v(7.0, 7.0));
        // Last moved down past First: First follows.
        assert_eq!(FramesBox.tidy_settings(&v(4.0, 5.0), &v(4.0, 2.0)), v(2.0, 2.0));
        // In order: as it is.
        assert_eq!(FramesBox.tidy_settings(&v(2.0, 5.0), &v(3.0, 5.0)), v(3.0, 5.0));
        assert_eq!(FramesBox.tidy_settings(&v(2.0, 5.0), &v(5.0, 5.0)), v(5.0, 5.0));
    }

    #[test]
    fn the_frames_box_counts_from_1_is_offered_for_a_series_and_picks_what_it_says() {
        let feed = |frames: usize| vec![vec![Feed { shape: Shape::Image { info: ImageInfo::default(), frames, values: Values::counts() }, v: Vec::new() }]];
        assert_eq!((FramesBox.id(), FramesBox.name(), FramesBox.group(), FramesBox.main_input()), ("frames", "Frames", "Series", Some(0)));
        assert_eq!((FramesBox.available(&feed(1)), FramesBox.available(&feed(9)), FramesBox.available(&[Vec::new()])), (false, true, false));
        let params = FramesBox.params(&feed(9));
        assert_eq!(params.iter().map(|p| (p.label, p.default.num())).collect::<Vec<_>>(), vec![("First", 1.0), ("Last", 9.0)]);
        assert!(matches!(params[1].kind, Kind::Num { min, max, int: true, .. } if min == 1.0 && max == 9.0));
        let picks = |a: f64, b: f64, n: usize| FramesBox.frames(&vec![Value::Num(a), Value::Num(b)], &feed(n));
        assert_eq!(picks(3.0, 6.0, 9), Frames::Picked { first: 2, count: 4 });
        assert_eq!(picks(5.0, 5.0, 9), Frames::Picked { first: 4, count: 1 });
        assert_eq!(picks(1.0, 1.0, 1), Frames::Picked { first: 0, count: 1 });
        assert_eq!(picks(8.0, 12.0, 9), Frames::Picked { first: 7, count: 2 });
        assert_eq!(picks(20.0, 30.0, 9), Frames::Picked { first: 8, count: 1 });
        assert_eq!(FramesBox.summary(&vec![Value::Num(3.0), Value::Num(6.0)], &feed(9)), "3 to 6");
        assert_eq!(FramesBox.summary(&vec![Value::Num(5.0), Value::Num(5.0)], &feed(9)), "5");
    }
}
