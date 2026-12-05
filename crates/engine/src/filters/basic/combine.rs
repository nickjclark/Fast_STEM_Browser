//! Channel mix, Mask and Blend.

use super::*;

impl Filter for ChannelMix {
    fn output_is_other_quantity(&self, _: &Params) -> bool {
        true
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn group(&self) -> &'static str {
        "Channels"
    }
    fn id(&self) -> &'static str {
        "channel_mix"
    }
    fn name(&self) -> &'static str {
        "Channel mix"
    }
    fn available(&self, info: &ImageInfo) -> bool {
        info.channels.len() > 1
    }
    fn offered(&self) -> bool {
        false
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let mut w = vec![0.0; info.channels.len().max(1)];
        w[info.channel.min(info.channels.len().saturating_sub(1))] = 1.0;
        vec![ParamDef { label: "Weights", kind: Kind::Weights, default: Value::Weights(w), show_if: None }]
    }
    fn summary(&self, v: &Params, info: &ImageInfo) -> String {
        let Value::Weights(w) = &v[0] else { return String::new() };
        let parts: Vec<String> = w
            .iter()
            .enumerate()
            .filter(|(_, x)| **x != 0.0)
            .map(|(k, x)| format!("{x:.2} {}", info.channels.get(k).map_or("?", |s| s.as_str())))
            .collect();
        if parts.is_empty() { "nothing".into() } else { parts.join(" + ") }
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(0)
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let Value::Weights(ws) = &v[0] else { return Err(FilterError::Msg("bad settings".into())) };
        let mut out = vec![0f32; p.w * p.h];
        for (k, &g) in ws.iter().enumerate() {
            if g == 0.0 {
                continue;
            }
            cx.stop.check()?;
            let g = g as f32;
            // This image's own channel is the layer's input, so earlier layers count.
            let other;
            let src: &[f32] = if k == cx.info.channel {
                &p.data
            } else {
                other = cx.channels.get(k).map_err(FilterError::Msg)?;
                if (other.w, other.h) != (p.w, p.h) {
                    let name = cx.info.channels.get(k).map_or("That channel", |s| s.as_str());
                    return Err(FilterError::Msg(format!("{name} is {} × {} px, this image is {} × {}", other.w, other.h, p.w, p.h)));
                }
                &other.data
            };
            out.par_chunks_mut(p.w.max(1)).zip(src.par_chunks(p.w.max(1))).for_each(|(o, s)| {
                for (a, b) in o.iter_mut().zip(s) {
                    *a += g * *b;
                }
            });
        }
        Ok(out)
    }
}

/// The finite range of `v`, and the threshold that best splits it in two (Otsu's), on 256 levels.
pub(super) fn split_level(v: &[f32]) -> Option<(f32, f32, f32)> {
    let none = || (f32::INFINITY, f32::NEG_INFINITY);
    let (lo, hi) = v.par_iter().filter(|x| x.is_finite()).fold(none, |(a, b), x| (a.min(*x), b.max(*x))).reduce(none, |p, q| (p.0.min(q.0), p.1.max(q.1)));
    if !(hi > lo) {
        return None;
    }
    let scale = 255.0 / (hi - lo);
    let hist = v
        .par_chunks(1 << 16)
        .map(|c| {
            let mut h = [0u64; 256];
            for x in c.iter().filter(|x| x.is_finite()) {
                h[(((x - lo) * scale) as usize).min(255)] += 1;
            }
            h
        })
        .reduce(|| [0u64; 256], |mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        });
    let total = hist.iter().sum::<u64>() as f64;
    let all: f64 = hist.iter().enumerate().map(|(i, c)| i as f64 * *c as f64).sum();
    let (mut below, mut below_sum, mut best, mut at) = (0f64, 0f64, -1f64, 0usize);
    for (i, c) in hist.iter().enumerate().take(255) {
        below += *c as f64;
        below_sum += i as f64 * *c as f64;
        let above = total - below;
        if below == 0.0 || above == 0.0 {
            continue;
        }
        let d = below_sum / below - (all - below_sum) / above;
        let between = below * above * d * d;
        if between > best {
            (best, at) = (between, i);
        }
    }
    Some((lo, hi, lo + (at as f32 + 1.0) / scale))
}

impl Mask {
    pub(super) fn threshold(p: &Plane, v: &Params) -> Option<(f32, f32, f32)> {
        let (lo, hi, auto) = split_level(&p.data)?;
        let t = v[MASK_THRESHOLD].num();
        Some((lo, hi, if t.is_nan() { auto } else { lo + (t / 100.0) as f32 * (hi - lo) }))
    }
}

impl Filter for Mask {
    fn no_removed(&self) -> bool {
        true
    }
    fn input_name(&self) -> &'static str {
        "Mask from"
    }
    /// The image with the mask applied, and the mask itself: how much of each pixel is kept, 0 to 1.
    fn outputs(&self, v: &Params) -> Option<Outputs> {
        if v.len() <= MASK_OUTPUT {
            return None;
        }
        Some(Outputs { setting: MASK_OUTPUT, each: vec![(0, String::new(), "Masked".to_string(), String::new()), (1, "_mask".to_string(), "Mask".to_string(), String::new())], save_each: false })
    }
    fn added_settings(&self) -> usize {
        1
    }
    fn output_is_other_quantity(&self, v: &Params) -> bool {
        v.get(MASK_OUTPUT).is_some_and(|c| c.choice() == 1)
    }
    fn group(&self) -> &'static str {
        "Combine"
    }
    fn id(&self) -> &'static str {
        "mask"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Mask"
    }
    fn main_settings(&self) -> &'static [usize] {
        &[MASK_THRESHOLD, 4]
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Apply to", kind: Kind::Level, default: Value::Choice(0), show_if: None },
            ParamDef { label: "Threshold", kind: Kind::Auto { min: 0.0, max: 100.0, log: false, int: false, unit: Unit::None }, default: Value::Num(f64::NAN), show_if: None },
            num("Softness", 0.0, 50.0, false, false, Unit::None, 5.0),
            choice("Keep", MASK_KEEP, 0),
            num("Strength", 0.0, 1.0, false, false, Unit::None, 1.0),
            // Never shown: set by the graph's outputs.
            ParamDef { label: "Output", kind: Kind::Choice(MASK_OUTPUTS), default: Value::Choice(0), show_if: Some((MASK_OUTPUT, &[])) },
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let t = v[MASK_THRESHOLD].num();
        let at = if t.is_nan() { "Auto".to_string() } else { format!("{t:.0} %") };
        let keep = if v[3].choice() == 0 { "above" } else { "below" };
        format!("keeps {keep} {at}, strength {:.2}", v[4].num())
    }
    fn second_input(&self, v: &Params) -> Option<usize> {
        Some(v[MASK_APPLY].choice())
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        // Auto's threshold comes from the whole input.
        None
    }
    fn live_tool_data(&self) -> bool {
        true
    }
    fn tool_data(&self, input: &Plane, v: &Params, _: &ImageInfo, _: &Stop) -> Result<ToolData, FilterError> {
        let values = Mask::threshold(input, v).map(|(lo, hi, t)| vec![(MASK_THRESHOLD, (100.0 * (t - lo) / (hi - lo)) as f64)]).unwrap_or_default();
        Ok(ToolData { values, ..Default::default() })
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite_for(p, "Mask")?;
        let target = cx.second.unwrap_or(p);
        if (target.w, target.h) != (p.w, p.h) {
            return Err(FilterError::Msg("The level it applies to is another size: a crop, bin or rotate lies between".into()));
        }
        let mask_only = v.get(MASK_OUTPUT).is_some_and(|c| c.choice() == 1);
        let Some((lo, hi, t)) = Mask::threshold(p, v) else { return Ok(if mask_only { vec![1.0; p.data.len()] } else { target.data.to_vec() }) };
        let soft = (v[2].num() / 100.0) as f32 * (hi - lo);
        let (bright, s) = (v[3].choice() == 0, v[4].num() as f32);
        if mask_only {
            return Ok(p
                .data
                .par_iter()
                .map(|m| {
                    let x = if bright { m - t } else { t - m };
                    if soft > 0.0 { (0.5 + x / soft).clamp(0.0, 1.0) } else if x >= 0.0 { 1.0 } else { 0.0 }
                })
                .collect());
        }
        Ok(target
            .data
            .par_iter()
            .zip(p.data.par_iter())
            .map(|(a, m)| {
                let x = if bright { m - t } else { t - m };
                let keep = if soft > 0.0 { (0.5 + x / soft).clamp(0.0, 1.0) } else if x >= 0.0 { 1.0 } else { 0.0 };
                a * (1.0 - s * (1.0 - keep))
            })
            .collect())
    }
}

impl Filter for Blend {
    fn no_removed(&self) -> bool {
        true
    }
    fn group(&self) -> &'static str {
        "Combine"
    }
    fn id(&self) -> &'static str {
        "blend"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Blend"
    }
    fn main_settings(&self) -> &'static [usize] {
        &[1]
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![ParamDef { label: "With", kind: Kind::Level, default: Value::Choice(0), show_if: None }, num("Amount", 0.0, 1.0, false, false, Unit::None, 0.5)]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        // What it is mixed with is the wire into its second input, which the settings don't know.
        format!("{:.0} % mixed in", 100.0 * v[1].num())
    }
    fn second_input(&self, v: &Params) -> Option<usize> {
        Some(v[BLEND_WITH].choice())
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(0)
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let other = cx.second.unwrap_or(p);
        if (other.w, other.h) != (p.w, p.h) {
            return Err(FilterError::Msg("That level is another size: a crop, bin or rotate lies between".into()));
        }
        let t = v[1].num() as f32;
        Ok(p.data.par_iter().zip(other.data.par_iter()).map(|(a, b)| a + t * (b - a)).collect())
    }
}
