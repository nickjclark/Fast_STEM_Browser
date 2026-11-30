//! `--bench-4d` (dev build).

use std::path::PathBuf;
use std::time::Instant;

use eframe::egui;
use fsb_engine::fourd::reduce::Method;
use fsb_engine::fourd::session::{ComKind, Source};

use super::full::{FullKey, FullOut};
use crate::App;

/// `--bench-4d`: the 4D tools on the file opened, each timed from asking to the binned result
/// shown and to the full-size one (with `STEM_4D_BIN` to hold a small file binned). With no
/// full-size copy (the scan held whole, or no room for one), the first result is the last: each
/// tool's time is then noted once, as `<tool>_s`.
pub(crate) struct FourDBench {
    out: PathBuf,
    step: usize,
    t: Instant,
    res: serde_json::Map<String, serde_json::Value>,
    /// No full-size copy beside the held data, as found once the data is held.
    whole: bool,
}

impl FourDBench {
    pub(crate) fn new(out: PathBuf) -> FourDBench {
        FourDBench { out, step: 0, t: Instant::now(), res: Default::default(), whole: false }
    }
}

impl App {
    pub(crate) fn bench_4d_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.fourd_bench.take() else { return };
        ctx.request_repaint();
        let el = b.t.elapsed().as_secs_f64();
        let note = |b: &mut FourDBench, k: &str, v: serde_json::Value| {
            b.res.insert(k.into(), v);
        };
        let f = &mut self.fourd;
        let next = |b: &mut FourDBench| {
            b.step += 1;
            b.t = Instant::now();
        };
        let mut done = false;
        let full_det = f.s.full.as_ref().map(|h| h.det);
        let whole = b.whole;
        match b.step {
            0 if f.s.held.is_some() && f.s.reading.is_none() => {
                let h = f.s.held.as_ref().unwrap();
                note(&mut b, "held", serde_json::json!({"s": el, "bin": h.bin, "det": h.det}));
                let full = f.s.full.as_ref().map(|h| serde_json::json!({"det": h.det, "packed_bytes": h.bytes(), "from_file": h.full_from_file()}));
                b.whole = full.is_none();
                note(&mut b, "full_copy", full.unwrap_or(serde_json::Value::Null));
                next(&mut b);
            }
            1 if b.whole || f.full_shown.is_some() => {
                if !b.whole {
                    note(&mut b, "sum_image_full_s", el.into());
                }
                (f.active, f.s.source, f.pat_pick) = (0, Source::Detector, None);
                next(&mut b);
            }
            2 => {
                let shown = f.made.as_ref().is_some_and(|(i, _)| *i == 0);
                if shown && !b.whole && !b.res.contains_key("bright_field_binned_s") {
                    note(&mut b, "bright_field_binned_s", el.into());
                }
                if b.whole && shown || matches!(f.full_shown, Some(FullKey::Image { active: 0, .. })) {
                    note(&mut b, if whole { "bright_field_s" } else { "bright_field_full_s" }, el.into());
                    let [sh, sw] = f.s.held.as_ref().unwrap().scan;
                    f.pick = Some([sh / 4, sw / 4, sh / 2, sw / 2]);
                    next(&mut b);
                }
            }
            3 => {
                if f.pick_sum.is_some() && !b.whole && !b.res.contains_key("rectangle_sum_binned_s") {
                    note(&mut b, "rectangle_sum_binned_s", el.into());
                }
                if b.whole && f.pick_sum.is_some() || f.full_done[1].as_ref().is_some_and(|(k, o)| matches!(k, FullKey::Sum { .. }) && matches!(**o, FullOut::Sum(_))) {
                    note(&mut b, if whole { "rectangle_sum_s" } else { "rectangle_sum_full_s" }, el.into());
                    f.pick = Some([3, 3, 4, 4]);
                    f.s.source = Source::Com(ComKind::X);
                    next(&mut b);
                }
            }
            4 => {
                if f.com_shown.is_some() && !b.whole && !b.res.contains_key("com_binned_s") {
                    note(&mut b, "com_binned_s", el.into());
                }
                if b.whole && f.com_shown.is_some() || f.com_shown.is_some_and(|k| k.2 >> 40 == 1) {
                    note(&mut b, if whole { "com_s" } else { "com_full_s" }, el.into());
                    f.s.source = Source::Detector;
                    next(&mut b);
                    self.fourd.s.reduce(Method::Pca);
                }
            }
            5 | 6 => {
                let m = if b.step == 5 { "pca" } else { "nmf" };
                let f = &self.fourd;
                if !b.whole && f.s.comps.as_ref().is_some_and(|r| Some(r.det) != full_det) && !b.res.contains_key(&format!("{m}_binned_s")) {
                    let r = f.s.comps.as_ref().unwrap();
                    note(&mut b, &format!("{m}_binned_s"), serde_json::json!({"s": el, "det": r.det, "weights": r.weight}));
                }
                if f.s.comp_job.is_none() && f.s.comps.as_ref().is_some_and(|r| b.whole || Some(r.det) == full_det) {
                    let r = f.s.comps.as_ref().unwrap();
                    let key = if b.whole { format!("{m}_s") } else { format!("{m}_full_s") };
                    note(&mut b, &key, serde_json::json!({"s": el, "det": r.det, "on": r.on, "weights": r.weight, "misfit": r.misfit}));
                    next(&mut b);
                    if b.step == 6 {
                        self.fourd.s.reduce(Method::Nmf);
                    } else {
                        self.fourd.s.ssb();
                    }
                }
            }
            7 => {
                let f = &self.fourd;
                if f.s.ssb.is_some() && !b.whole && !b.res.contains_key("ssb_binned_s") {
                    note(&mut b, "ssb_binned_s", el.into());
                }
                if let Some(e) = &f.s.ssb_note {
                    note(&mut b, "ssb_error", e.clone().into());
                    next(&mut b);
                } else if f.s.ssb_job.is_none() && (f.s.ssb_full || b.whole && f.s.ssb.is_some()) {
                    note(&mut b, if whole { "ssb_s" } else { "ssb_full_s" }, el.into());
                    next(&mut b);
                }
                if b.step == 8 {
                    // The 4D filters: centred and binned 2 x 2, then the bright field again.
                    let f = &mut self.fourd;
                    (f.s.source, f.active, f.pick) = (Source::Detector, 0, None);
                    (f.s.centre, f.s.bin) = (true, 2);
                }
            }
            8 => {
                let f = &self.fourd;
                if f.s.applied == (true, 2) && !b.res.contains_key("centred_binned_s") {
                    let fd = f.s.full.as_ref().map(|h| (h.det, h.bin));
                    note(&mut b, "centred_binned_s", serde_json::json!({"s": el, "held": f.s.held.as_ref().map(|h| (h.det, h.bin)), "full": fd}));
                }
                if let Some(e) = &f.s.prep_note {
                    note(&mut b, "prep_error", e.clone().into());
                    done = true;
                } else if f.s.applied == (true, 2) && (b.whole && f.made.as_ref().is_some_and(|(i, _)| *i == 0) || matches!(f.full_shown, Some(FullKey::Image { active: 0, .. }))) {
                    note(&mut b, if whole { "centred_bright_field_s" } else { "centred_bright_field_full_s" }, el.into());
                    done = true;
                }
            }
            _ => {}
        }
        if b.t.elapsed().as_secs_f64() > 300.0 {
            let msg = format!("step {} did not finish", b.step);
            note(&mut b, "error", msg.into());
            done = true;
        }
        if done {
            let text = serde_json::to_string_pretty(&serde_json::Value::Object(b.res.clone())).unwrap();
            let _ = std::fs::write(&b.out, &text);
            println!("{text}");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.fourd_bench = Some(b);
    }
}
