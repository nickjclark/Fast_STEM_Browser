//! The pattern profile box: a diffraction pattern's radial and angular profiles about the bright
//! disc's centre.

use std::sync::Arc;

use crate::fourd::profile::{self, PatternPolar};
use crate::fourd::bright_disc;
use crate::graph::{BoxDef, Curves, Data, DataKind, Feed, In, InputDef, Job, Made, OutputDef, Shape};
use crate::filters::{FilterError, ParamDef, Params, Quality};

/// The mean of a pattern in each ring about the bright disc (Radial) and in each degree round it
/// (Angular). Radial is against mrad when the pattern's pixel size is, else pattern pixels.
pub struct PatternProfile;

impl PatternProfile {
    pub const IMAGE: &'static str = "image";
    pub const RADIAL: &'static str = "radial";
    pub const ANGLE: &'static str = "angle";
}

impl BoxDef for PatternProfile {
    fn id(&self) -> &'static str {
        "pattern_profile"
    }
    fn name(&self) -> &'static str {
        "Pattern profile"
    }
    fn group(&self) -> &'static str {
        "4D"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: Self::IMAGE, name: "Pattern", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![
            OutputDef { key: Self::RADIAL.to_string(), name: "Radial".to_string(), kind: DataKind::Spectrum },
            OutputDef { key: Self::ANGLE.to_string(), name: "Angular".to_string(), kind: DataKind::Spectrum },
        ]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        match inputs.first().and_then(|w| w.first()).map(|f| &f.shape) {
            Some(Shape::Image { info, .. }) => {
                let (unit, k) = Self::axis(info.scale, &info.unit);
                let far = (info.w as f64).hypot(info.h as f64) * k;
                vec![Shape::Spectrum { n: far.ceil() as usize + 1, curves: 1, unit: unit.to_string() }, Shape::Spectrum { n: profile::ANGLES, curves: 1, unit: "degrees".to_string() }]
            }
            _ => vec![Shape::Unknown(DataKind::Spectrum), Shape::Unknown(DataKind::Spectrum)],
        }
    }

    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let Some(In::One(Data::Image(img))) = job.inputs.first().and_then(|w| w.first()).map(|w| &w.data) else { return Err(FilterError::Msg("Not wired".into())) };
        if !job.wanted.iter().any(|w| *w) {
            return Ok(vec![None, None]);
        }
        job.stop.check()?;
        let pat = img.frame(0).data;
        let det = [img.h, img.w];
        let (centre, _) = bright_disc(&pat, det).ok_or_else(|| FilterError::Msg("No bright disc".into()))?;
        // Each pixel of this pattern stands for `step` of the whole pattern's; the centre is in
        // those, as the profile is.
        let step = img.part.step.max(1) as f64;
        let polar = profile::polar(&pat, det, step, [centre[0] * step, centre[1] * step], None);
        job.stop.check()?;
        let (unit, k) = Self::axis(img.info.scale, &img.info.unit);
        let nan = |v: Vec<Option<f64>>| -> Vec<f64> { v.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect() };
        let radial = Arc::new(Curves { start: 0.5 * polar.ring * k, step: polar.ring * k, unit: unit.to_string(), value_unit: String::new(), each: vec![("Radial".to_string(), nan(polar.radial_profile(None)))] });
        let angle = Arc::new(Curves { start: PatternPolar::angle_of(0), step: 1.0, unit: "degrees".to_string(), value_unit: String::new(), each: vec![("Angular".to_string(), nan(polar.angle_profile(None)))] });
        Ok(vec![job.wanted.first().copied().unwrap_or(false).then(|| Data::Spectrum(radial)), job.wanted.get(1).copied().unwrap_or(false).then(|| Data::Spectrum(angle))])
    }

    fn summary(&self, _: &Params, _: &[Vec<Feed>]) -> String {
        String::new()
    }
}

impl PatternProfile {
    /// The radial axis's unit and how many of it one full pattern pixel is: mrad when the pattern's
    /// pixel size is in mrad, else pixels.
    fn axis(scale: Option<f64>, unit: &str) -> (&'static str, f64) {
        match scale {
            Some(s) if unit == "mrad" && s > 0.0 => ("mrad", s),
            _ => ("px", 1.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU32;

    use super::*;
    use crate::graph::{Boxes, Image, Pass, Part, Slot, Values, Wired};
    use crate::filters::{ImageInfo, NoChannels, Stop};

    fn pattern(step: usize, scale: Option<f64>, unit: &str) -> Image {
        let n = 32 / step;
        let data: Vec<f32> = (0..n * n)
            .map(|i| {
                let (x, y) = (((i % n) as f64 + 0.5) * step as f64 - 15.0, ((i / n) as f64 + 0.5) * step as f64 - 17.0);
                if x.hypot(y) < 6.0 { 100.0 } else if (10.0..13.0).contains(&x.hypot(y)) && x > 0.0 { 20.0 } else { 2.0 }
            })
            .collect();
        let info = ImageInfo { w: 32, h: 32, scale, unit: unit.to_string(), channels: vec!["Mean pattern".to_string()], channel: 0, timing: Default::default() };
        Image { data: data.into(), w: n, h: n, frames: 1, part: Part::whole(32, 32, step), info: Arc::new(info), values: Values::counts() }
    }

    fn run_on(img: &Image, wanted: &[bool]) -> Result<Made, FilterError> {
        let none = Vec::new();
        let wired = vec![vec![Wired { data: In::One(Data::Image(img.clone())), v: &none }]];
        let (stop, progress, note, kept) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Slot::default());
        PatternProfile.run(&Job { inputs: &wired, v: &Vec::new(), wanted, pass: Pass::Full, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept: &kept, room: &|_| true }, &mut |_, _| {})
    }

    fn curves(made: Made, k: usize) -> Arc<Curves> {
        match made.into_iter().nth(k).flatten() {
            Some(Data::Spectrum(c)) => c,
            _ => panic!("no curves"),
        }
    }

    #[test]
    fn the_profiles_are_those_of_polar_about_the_bright_disc() {
        let img = pattern(1, Some(0.5), "mrad");
        let made = run_on(&img, &[true, true]).unwrap();
        let (radial, angle) = (curves(made, 0), curves(run_on(&img, &[true, true]).unwrap(), 1));
        let (centre, _) = bright_disc(&img.frame(0).data, [32, 32]).unwrap();
        let want = profile::polar(&img.frame(0).data, [32, 32], 1.0, centre, None);
        let (wr, wa) = (want.radial_profile(None), want.angle_profile(None));
        assert_eq!((radial.unit.as_str(), radial.start, radial.step), ("mrad", 0.25, 0.5));
        assert_eq!((angle.unit.as_str(), angle.start, angle.step, angle.each[0].1.len()), ("degrees", 0.5, 1.0, 360));
        for (got, w) in radial.each[0].1.iter().zip(&wr).chain(angle.each[0].1.iter().zip(&wa)) {
            match w {
                Some(w) => assert_eq!(got.to_bits(), w.to_bits()),
                None => assert!(got.is_nan()),
            }
        }
        // The disc is bright at the middle and dimmer outside.
        assert!(radial.each[0].1[0] > 50.0 && radial.each[0].1[20] < 10.0);
    }

    #[test]
    fn pixels_without_a_unit_and_binned_patterns() {
        let plain = run_on(&pattern(1, None, ""), &[true, false]).unwrap();
        assert!(plain[1].is_none());
        let c = curves(plain, 0);
        assert_eq!((c.unit.as_str(), c.start, c.step), ("px", 0.5, 1.0));
        // A pattern binned by 2: each ring is two full pixels wide.
        let binned = curves(run_on(&pattern(2, Some(0.1), "mrad"), &[true, false]).unwrap(), 0);
        assert_eq!((binned.unit.as_str(), binned.step), ("mrad", 0.2));
    }

    #[test]
    fn a_pattern_with_no_disc_is_refused() {
        let mut flat = pattern(1, None, "");
        flat.data = vec![1.0f32; 32 * 32].into();
        assert!(matches!(run_on(&flat, &[true, true]), Err(FilterError::Msg(m)) if m == "No bright disc"));
    }

    #[test]
    fn its_names() {
        let b = Boxes::builtin().get("pattern_profile").expect("registered");
        assert_eq!((b.name(), b.group()), ("Pattern profile", "4D"));
        let outs = b.outputs(&Vec::new(), &[]);
        assert_eq!((outs[0].name.as_str(), outs[1].name.as_str(), outs[0].kind), ("Radial", "Angular", DataKind::Spectrum));
    }
}
