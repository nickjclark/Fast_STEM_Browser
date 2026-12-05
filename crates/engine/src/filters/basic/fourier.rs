//! The FFT filter and Fourier noise removal.

use super::*;

impl FftFilter {
    /// Cut-off periods in pixels of the full image, and the response shape: Butterworth, whose
    /// order is the Sharpness. A band given the wrong way round is taken in order.
    pub(super) fn cut(v: &Params, info: &ImageInfo) -> (Option<f64>, Option<f64>, BandShape) {
        let px = info.px_len();
        let mode = v[FFT_KEEP].choice();
        let mut fine = (mode != 1).then(|| v[FFT_FINE].num() / px);
        let mut coarse = (mode != 0).then(|| v[FFT_COARSE].num() / px);
        if let (Some(f), Some(c)) = (fine, coarse) {
            (fine, coarse) = (Some(f.min(c)), Some(f.max(c)));
        }
        let order = v[FFT_SHARPNESS].num().round().clamp(1.0, 8.0) as u32;
        (fine, coarse, BandShape::Butterworth(order))
    }

    /// Which part the settings ask for: 0 the result, or Low, Band or High.
    pub(super) fn part(v: &Params) -> usize {
        v.get(FFT_OUTPUT).map_or(0, |c| c.choice())
    }

    /// The cut-offs the parts are made at, from the cut-offs of the result: Low is the low-pass at
    /// the first, High is what the low-pass at the second leaves, and Band is the low-pass at
    /// `fine` less the low-pass at `coarse`. With two cut-offs Low is at the coarse one and High
    /// from the fine one; with one, both are at it.
    pub(super) fn split(fine: Option<f64>, coarse: Option<f64>) -> (Option<f64>, Option<f64>) {
        match (fine, coarse) {
            (Some(_), Some(c)) => (Some(c), fine),
            (d, e) => (d.or(e), d.or(e)),
        }
    }

    /// The gain of a part at a spatial frequency, and which of the settings are its cut-offs.
    /// The result's own gain for the result.
    pub(super) fn gain(v: &Params, info: &ImageInfo) -> (Arc<dyn Fn(f64) -> f64 + Send + Sync>, Vec<usize>) {
        let (fine, coarse, shape) = Self::cut(v, info);
        // The setting a cut-off is, where there is one cut-off or two.
        let setting = |is_fine: bool| if fine.is_some() && coarse.is_some() { if is_fine { FFT_FINE } else { FFT_COARSE } } else if fine.is_some() { FFT_FINE } else { FFT_COARSE };
        let low = |d: Option<f64>| move |f: f64| dsp::band_gain(f, d, None, shape);
        let (low_at, high_at) = Self::split(fine, coarse);
        let two = fine.is_some() && coarse.is_some();
        match Self::part(v) {
            FFT_LOW => {
                let lp = low(low_at);
                (Arc::new(move |f| lp(f).clamp(0.0, 1.0)), vec![setting(false)])
            }
            FFT_BAND if two => {
                let (a, b) = (low(fine), low(coarse));
                (Arc::new(move |f| (a(f) - b(f)).clamp(0.0, 1.0)), vec![FFT_FINE, FFT_COARSE])
            }
            FFT_HIGH => {
                let lp = low(high_at);
                (Arc::new(move |f| (1.0 - lp(f)).clamp(0.0, 1.0)), vec![setting(true)])
            }
            _ => (Arc::new(move |f| dsp::band_gain(f, fine, coarse, shape).clamp(0.0, 1.0)), [fine.map(|_| FFT_FINE), coarse.map(|_| FFT_COARSE)].into_iter().flatten().collect()),
        }
    }
}

impl Filter for FftFilter {
    fn main_settings(&self) -> &'static [usize] {
        &[FFT_KEEP, FFT_FINE, FFT_COARSE, FFT_SHARPNESS]
    }
    fn range_pairs(&self) -> &'static [(usize, usize)] {
        &[(FFT_FINE, FFT_COARSE)]
    }
    fn plot_in_row(&self) -> bool {
        true
    }
    fn fft_overlay(&self) -> bool {
        true
    }
    /// The filter's gain, for drawing over the FFT. Worked out from the settings alone.
    fn tool_data(&self, _: &Plane, v: &Params, info: &ImageInfo, _: &Stop) -> Result<ToolData, FilterError> {
        let (fine, coarse, _) = Self::cut(v, info);
        let (gain, cutoffs) = Self::gain(v, info);
        // The rings are at the cut-offs of the part shown.
        let rings = cutoffs.iter().filter_map(|s| if *s == FFT_FINE { fine } else { coarse }).filter(|d| *d >= 2.0).map(|d| 1.0 / d).collect();
        Ok(ToolData { fft_mask: Some(FftMask { gain, rings }), ..Default::default() })
    }
    fn id(&self) -> &'static str {
        "fft"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::BesideFft
    }
    fn name(&self) -> &'static str {
        "FFT filter"
    }
    fn group(&self) -> &'static str {
        "FFT"
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let px = info.px_len();
        let side = info.w.max(info.h).max(4) as f64;
        let (min, max) = (2.0 * px, side * px);
        vec![
            choice("Keep", FFT_MODES, 2),
            num("Sharpness", 1.0, 8.0, false, true, Unit::None, 2.0),
            when(num("Smallest feature kept", min, max, true, false, Unit::Period, 4.0 * px), FFT_KEEP, &[0, 2]),
            when(num("Largest feature kept", min, max, true, false, Unit::Period, side / 8.0 * px), FFT_KEEP, &[1, 2]),
            // Never shown: set by the graph's outputs and Save's Each output.
            ParamDef { label: "Output", kind: Kind::Choice(FFT_OUTPUTS), default: Value::Choice(0), show_if: Some((FFT_OUTPUT, &[])) },
        ]
    }
    /// The result, and the parts it is made from: Low and High, and between them Band when
    /// there are two cut-offs.
    fn outputs(&self, v: &Params) -> Option<Outputs> {
        if v.len() <= FFT_OUTPUT {
            return None;
        }
        let mut each = vec![(0, String::new(), "Result".to_string(), String::new()), (FFT_LOW, "_low".to_string(), "Low".to_string(), String::new())];
        if v[FFT_KEEP].choice() == 2 {
            each.push((FFT_BAND, "_band".to_string(), "Band".to_string(), String::new()));
        }
        each.push((FFT_HIGH, "_high".to_string(), "High".to_string(), String::new()));
        Some(Outputs { setting: FFT_OUTPUT, each, save_each: false })
    }
    fn added_settings(&self) -> usize {
        1
    }
    fn summary(&self, v: &Params, info: &ImageInfo) -> String {
        let sharp = v[FFT_SHARPNESS].num().round();
        let d = |x: f64| show_period(x, info).split(" · ").next().unwrap_or("").to_string();
        let (a, b) = (v[FFT_FINE].num(), v[FFT_COARSE].num());
        let two = v[FFT_KEEP].choice() == 2;
        // The cut-off a single one is: the smallest feature for Low-pass, the largest for High-pass.
        let one = if v[FFT_KEEP].choice() == 0 { a } else { b };
        match Self::part(v) {
            FFT_LOW => return format!("Low, above {}", d(if two { a.max(b) } else { one })),
            FFT_BAND if two => return format!("Band, {} to {}", d(a.min(b)), d(a.max(b))),
            FFT_HIGH => return format!("High, below {}", d(if two { a.min(b) } else { one })),
            _ => {}
        }
        match v[FFT_KEEP].choice() {
            0 => format!("keeps above {}, sharpness {sharp}", d(a)),
            1 => format!("keeps below {}, sharpness {sharp}", d(b)),
            _ => format!("keeps {} to {}, sharpness {sharp}", d(a.min(b)), d(a.max(b))),
        }
    }
    fn plot(&self, v: &Params, info: &ImageInfo) -> Option<Plot> {
        let (response, cutoffs) = Self::gain(v, info);
        Some(Plot { cutoffs, response })
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite(p)?;
        let (fine, coarse, shape) = Self::cut(v, cx.info);
        let (fine, coarse) = (fine.map(|d| d / cx.step), coarse.map(|d| d / cx.step));
        let part = Self::part(v);
        let kept = self.coefficients.get(p, 4 * p.data.len() as u64, || Ok(dsp::dct2(&p.data, p.w, p.h, cx.stop)?))?;
        if part == 0 {
            return Ok(match kept {
                Some(c) => dsp::bandpass_from(&c, p.w, p.h, fine, coarse, shape, cx.stop)?,
                None => dsp::bandpass(&p.data, p.w, p.h, fine, coarse, shape, cx.stop)?,
            });
        }
        // The parts are taken from one transform, and the subtractions made on the pixels, so
        // that they add back to the image.
        let c = match kept {
            Some(c) => c,
            None => Arc::new(dsp::dct2(&p.data, p.w, p.h, cx.stop)?),
        };
        let lowpass = |d: f64| dsp::bandpass_from(&c, p.w, p.h, Some(d), None, shape, cx.stop);
        let (low_at, high_at) = Self::split(fine, coarse);
        let (Some(low_at), Some(high_at)) = (low_at, high_at) else { return Err(FilterError::Msg("No cut-off".into())) };
        let minus = |a: &[f32], b: &[f32]| -> Vec<f32> { a.par_iter().zip(b.par_iter()).map(|(x, y)| x - y).collect() };
        Ok(match (part, fine, coarse) {
            (FFT_LOW, ..) => lowpass(low_at)?,
            (FFT_BAND, Some(fine), Some(coarse)) => minus(&lowpass(fine)?, &lowpass(coarse)?),
            (FFT_HIGH, ..) => minus(&p.data, &lowpass(high_at)?),
            _ => return Err(FilterError::Msg("No such part".into())),
        })
    }
}

/// What Wiener / ABSF shows in the settings bar: the radial FFT, the measured noise, and the level the
/// filter takes off at this strength, which is `factor` times the noise power.
pub(super) fn noise_data(p: &Plane, info: &ImageInfo, factor: f64, stop: &Stop) -> Result<ToolData, FilterError> {
    require_finite(p)?;
    let n = spectral::noise_profile(&p.data, p.w, p.h, stop)?;
    let (per_cycle, unit) = info.nm_per_px().map_or((1.0, "cycles per pixel"), |nm| (1.0 / nm, "1/nm"));
    let line = |y: &[f32], add: f32| n.freq.iter().zip(y).map(|(f, v)| [(*f as f64 * per_cycle) as f32, *v + add]).collect::<Vec<_>>();
    // At a factor of 1 the two levels are one line, and the second would hide the first.
    let same = (factor - 1.0).abs() < 1e-6;
    let noise_name = if same { "Measured noise, taken off" } else { "Measured noise" };
    let mut series = vec![Series { name: "FFT".into(), points: line(&n.power, 0.0) }, Series { name: noise_name.into(), points: line(&n.noise, 0.0) }];
    if factor > 0.0 && !same {
        series.push(Series { name: "Level taken off".into(), points: line(&n.noise, factor.log10() as f32) });
    }
    let chart = Chart { title: "FFT by spatial frequency".into(), x_label: format!("Spatial frequency ({unit})"), y_label: "Power (log10)".into(), series };
    Ok(ToolData { charts: vec![chart], ..Default::default() })
}

impl FourierNoise {
    /// The part of the filter that doesn't depend on Strength, for `p`: kept from an earlier call
    /// on the same image, or made and kept. `None` for an image too large to keep.
    pub(super) fn prepared(&self, p: &Plane, stop: &Stop) -> Result<Option<Arc<spectral::FourierPrep>>, FilterError> {
        if p.w * p.h > FOURIER_KEEP_PIXELS {
            return Ok(None);
        }
        let bytes = spectral::FourierPrep::bytes_for(p.w, p.h) as u64;
        self.kept.get(p, bytes, || Ok(spectral::fourier_prepare(&p.data, p.w, p.h, stop)?))
    }
}

impl Filter for FourierNoise {
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn details_tab(&self) -> Option<&'static str> {
        Some("Noise")
    }
    /// The level taken off, as a multiple of the noise power: the strength for Wiener; for ABSF,
    /// whose amplitude subtracted squared is this power, `strength^2 x pi / 4`.
    fn tool_data(&self, p: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let s = v[0].num();
        noise_data(p, info, if v[FOURIER_METHOD].choice() == 1 { s * s * std::f64::consts::FRAC_PI_4 } else { s }, stop)
    }
    fn group(&self) -> &'static str {
        "FFT"
    }
    fn id(&self) -> &'static str {
        "fourier_noise"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::BesideFft
    }
    fn name(&self) -> &'static str {
        "Wiener / ABSF"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![num("Strength", 0.0, 3.0, false, false, Unit::None, 1.0), choice("Method", FOURIER_METHODS, 0)]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let m = if v[FOURIER_METHOD].choice() == 1 { "amplitude" } else { "power" };
        format!("{m}, strength {:.2}", v[0].num())
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite(p)?;
        let s = v[0].num();
        let absf = v[FOURIER_METHOD].choice() == 1;
        Ok(match self.prepared(p, cx.stop)? {
            Some(prep) if absf => spectral::absf_with(&prep, &p.data, s, cx.stop)?,
            Some(prep) => spectral::wiener_with(&prep, &p.data, s, cx.stop)?,
            None if absf => spectral::absf(&p.data, p.w, p.h, s, cx.stop)?,
            None => spectral::wiener(&p.data, p.w, p.h, s, cx.stop)?,
        })
    }
}
