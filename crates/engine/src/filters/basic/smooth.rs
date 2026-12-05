//! Smoothing filters: Gaussian, Median, Local Wiener, Non-local means and Despike.

use super::*;

impl Filter for Gaussian {
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "gaussian"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Gaussian blur"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![num("Sigma", 0.3, 128.0, true, false, Unit::Px, 2.0)]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        format!("σ {:.1} px", v[0].num())
    }
    fn reach(&self, v: &Params, _: &ImageInfo) -> Option<usize> {
        Some((4.0 * v[0].num() + 0.5) as usize)
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        // Decided on the full-size width, so a reduced preview and the full image agree.
        if dsp::gaussian_is_global(v[0].num()) {
            require_finite_for(p, "a Gaussian blur this wide")?;
        }
        Ok(dsp::gaussian(&p.data, p.w, p.h, v[0].num() / cx.step, cx.stop)?)
    }
}

impl Filter for Median {
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "median"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Median"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            num("Radius", 1.0, 25.0, false, true, Unit::Px, 1.0),
            choice("Window", SHAPES_2, 0),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let s = 2 * v[0].num() as usize + 1;
        if v[1].choice() == 1 { format!("circle, {s} px across") } else { format!("{s} × {s} px") }
    }
    fn reach(&self, v: &Params, _: &ImageInfo) -> Option<usize> {
        Some(v[0].num() as usize)
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        Ok(dsp::median_shaped(&p.data, p.w, p.h, scaled_radius(v[0].num(), cx.step), Shape::from_choice(v[1].choice()), cx.stop)?)
    }
}

impl Filter for LocalWiener {
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "local_wiener"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Wiener (local)"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![num("Radius", 1.0, 25.0, false, true, Unit::Px, 2.0), num("Strength", 0.0, 3.0, false, false, Unit::None, 1.0)]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let s = 2 * v[0].num() as usize + 1;
        format!("{s} × {s} px, strength {:.2}", v[1].num())
    }
    /// None: the noise level is the mean over the whole image, so a region alone gives another.
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        // The noise is the mean over the whole image: one bad pixel would reach everywhere.
        require_finite_for(p, "Wiener (local)")?;
        let r = scaled_radius(v[0].num(), cx.step);
        Ok(match self.moments.get_for(p, r as u64, 8 * p.data.len() as u64, || Ok(dsp::local_moments(&p.data, p.w, p.h, r, cx.stop)?))? {
            Some(m) => dsp::local_wiener_with(&m, &p.data, v[1].num()),
            None => dsp::local_wiener(&p.data, p.w, p.h, r, v[1].num(), cx.stop)?,
        })
    }
}

impl Filter for NonLocalMeans {
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1, 2]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "nlm"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Non-local means"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            num("Strength", 0.1, 3.0, false, false, Unit::None, 0.8),
            num("Patch", 3.0, 11.0, false, true, Unit::Px, 5.0),
            num("Search", 5.0, 31.0, false, true, Unit::Px, 11.0),
            choice("Patch weighting", &["Even", "Gaussian"], 0),
            choice("Search area", SHAPES_2, 0),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        format!("strength {:.2}, patch {}, search {}", v[0].num(), odd(v[1].num()), odd(v[2].num()))
    }
    /// None: the strength follows the noise measured over the whole input, so a region worked
    /// out by itself would measure different noise and come out at a different strength.
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite_for(p, "Non-local means")?;
        let sigma = restore::estimate_noise(&p.data, p.w, p.h);
        let report = |f: f64| cx.report(f);
        Ok(restore::nlm_shaped(&p.data, p.w, p.h, odd(v[1].num()) / 2, odd(v[2].num()) / 2, v[0].num() * sigma, sigma, v[3].choice() == 1, v[4].choice() == 1, cx.stop, &report)?)
    }
}

impl Filter for Despike {
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "despike"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Despike"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            num("Threshold", 2.0, 30.0, false, false, Unit::None, 8.0),
            num("Radius", 1.0, 5.0, false, true, Unit::Px, 1.0),
            choice("Window", SHAPES_2, 0),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let s = 2 * v[1].num() as usize + 1;
        format!("threshold {:.1}, {}{s} px", v[0].num(), if v[2].choice() == 1 { "circle " } else { "" })
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        // The threshold comes from the whole image (its median deviation and count levels), so a
        // part of it alone would be despiked with another threshold.
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let (r, shape) = (v[1].num() as usize, Shape::from_choice(v[2].choice()));
        let key = (r as u64) << 8 | v[2].choice() as u64;
        // A preview's preparation is short (about 20 ms at a megapixel) and every later move of
        // Threshold reuses it. A slider move comes every 16 ms, so one that a newer move could
        // stop never finished during a drag. Up to this size it runs to its end and is kept,
        // even when its own result is no longer wanted.
        let never = Stop::never();
        let stop = if p.data.len() <= PREPARE_THROUGH { &never } else { cx.stop };
        Ok(match self.prepared.get_for(p, key, 8 * p.data.len() as u64, || Ok(dsp::despike_prepare(&p.data, p.w, p.h, r, shape, stop)?))? {
            Some(d) => dsp::despike_with(&d, &p.data, v[0].num()),
            None => dsp::despike_shaped(&p.data, p.w, p.h, v[0].num(), r, shape, cx.stop)?,
        })
    }
}
