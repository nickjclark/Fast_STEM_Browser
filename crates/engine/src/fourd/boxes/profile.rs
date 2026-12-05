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
#[path = "profile_tests.rs"]
mod tests;
