//! Flatten, CLAHE, Sobel and Entropy.

use super::*;

impl Filter for Flatten {
    /// What it takes away is the background.
    fn removed_name(&self) -> &'static str {
        "Background"
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1, 2, 3]
    }
    fn group(&self) -> &'static str {
        "Background and scan"
    }
    fn id(&self) -> &'static str {
        "flatten"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Removed
    }
    fn name(&self) -> &'static str {
        "Background flatten"
    }
    // Averaged previews hide the dark noise pixels the ball rests on, and the full image is quick.
    fn full_only(&self, v: &Params) -> bool {
        v[0].choice() == 3
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let side = info.w.min(info.h).max(16) as f64;
        let px = info.px_len();
        vec![
            choice("Method", FLATTEN_METHODS, 0),
            when(num("Order", 2.0, 5.0, false, true, Unit::None, 2.0), 0, &[1]),
            when(num("Sigma", 2.0, side, true, false, Unit::Px, (side / 8.0).max(2.0)), 0, &[2]),
            when(num("Ball radius", 2.0 * px, side / 2.0 * px, true, false, Unit::Length, (side / 16.0).max(4.0) * px), 0, &[3]),
        ]
    }
    fn summary(&self, v: &Params, info: &ImageInfo) -> String {
        match v[0].choice() {
            0 => "fitted plane".into(),
            1 => format!("polynomial, order {}", v[1].num() as usize),
            2 => format!("large Gaussian, σ {:.0} px", v[2].num()),
            _ => format!("rolling ball, {}", show_len(v[3].num(), info)),
        }
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        if v[0].choice() >= 2 {
            require_finite_for(p, "this background method")?;
        }
        Ok(match v[0].choice() {
            0 => dsp::flatten_poly(&p.data, p.w, p.h, 1, cx.stop)?,
            1 => dsp::flatten_poly(&p.data, p.w, p.h, v[1].num() as usize, cx.stop)?,
            2 => {
                let bg = dsp::gaussian(&p.data, p.w, p.h, v[2].num() / cx.step, cx.stop)?;
                cx.stop.check()?;
                dsp::subtract_keep_mean(&p.data, &bg)
            }
            _ => {
                // One grey level is 1/255 of the image's range, as for an 8-bit image in ImageJ.
                // The ball's depth is in pixels, so in a reduced preview each counts `step` times.
                let (l, u) = dsp::robust_range(&p.data);
                let z = ((u - l) as f64 / 255.0 * cx.step).max(1e-30);
                let radius = (v[3].num() / (cx.info.px_len() * cx.step)).max(1.0);
                let bg = restore::rolling_ball(&p.data, p.w, p.h, radius, z, cx.stop)?;
                cx.stop.check()?;
                dsp::subtract_keep_mean(&p.data, &bg)
            }
        })
    }
}

impl Filter for Clahe {
    fn no_removed(&self) -> bool {
        true
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1]
    }
    fn group(&self) -> &'static str {
        "Contrast and edges"
    }
    fn id(&self) -> &'static str {
        "clahe"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "CLAHE (local contrast)"
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let side = info.w.min(info.h).max(16) as f64;
        vec![
            num("Tile size", 8.0, side, true, true, Unit::Px, (side / 8.0).floor().max(8.0)),
            num("Clip limit", 0.001, 0.2, true, false, Unit::None, 0.01),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        format!("tiles {} px, clip {:.3}", v[0].num() as usize, v[1].num())
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let k = ((v[0].num() / cx.step).round() as usize).clamp(2, p.w.min(p.h).max(2));
        let (l, u) = dsp::robust_range(&p.data);
        let eq = restore::clahe(&p.data, p.w, p.h, l, u, k, k, v[1].num(), 256, cx.stop)?;
        // Back to the image's own value range.
        Ok(eq.par_iter().map(|t| l + t * (u - l)).collect())
    }
}

impl Filter for Sobel {
    fn output_is_other_quantity(&self, _: &Params) -> bool {
        true
    }
    fn group(&self) -> &'static str {
        "Contrast and edges"
    }
    fn id(&self) -> &'static str {
        "sobel"
    }
    fn name(&self) -> &'static str {
        "Sobel edges"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![]
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        "edge strength".into()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(1)
    }
    fn apply(&self, p: &Plane, _: &Params, cx: &Cx) -> Out {
        // A reduced preview has steeper steps per pixel: keep values comparable.
        Ok(dsp::sobel(&p.data, p.w, p.h, 1.0 / cx.step as f32, cx.stop)?)
    }
}

impl Filter for Entropy {
    fn output_is_other_quantity(&self, _: &Params) -> bool {
        true
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn group(&self) -> &'static str {
        "Contrast and edges"
    }
    fn id(&self) -> &'static str {
        "entropy"
    }
    fn name(&self) -> &'static str {
        "Local entropy"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            num("Window", 3.0, 51.0, false, true, Unit::Px, 9.0),
            choice("Shape", SHAPES_3, 0),
            choice("Grey levels", &["32", "64", "128", "256"], 3),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let s = odd(v[0].num()).max(3);
        format!("{} {s} px, {} levels", SHAPES_3[v[1].choice()].to_lowercase(), 32usize << v[2].choice())
    }
    /// None: the grey levels are set by the range of the whole input, so a region worked out by
    /// itself would be binned differently.
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let r = (odd(v[0].num()).max(3) / 2) as f64;
        let r = ((r / cx.step).round() as usize).max(1);
        Ok(dsp::entropy_shaped(&p.data, p.w, p.h, r, Shape::from_choice(v[1].choice()), 32usize << v[2].choice(), cx.stop)?)
    }
}
