//! Boxes that are not filters: they join or compare what is wired into them.

use rayon::prelude::*;

use super::data::{Data, DataKind, Feed, Image, Shape, Values};
use super::def::{BoxDef, In, InputDef, Job, Made, OutputDef};
use crate::layers::{FilterError, Kind, ParamDef, Params, Quality, Value};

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

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;
    use std::sync::{Arc, Mutex};

    use super::super::def::{Pass, Wired};
    use super::*;
    use crate::layers::{ImageInfo, NoChannels, Plane, Shading, Stop};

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
        let made = Maths.run(&Job { inputs: &inputs, v: &v, wanted: &[true], pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels }, &mut |_, _| {})?;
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
}
