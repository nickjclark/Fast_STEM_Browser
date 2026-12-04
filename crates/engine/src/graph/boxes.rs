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

