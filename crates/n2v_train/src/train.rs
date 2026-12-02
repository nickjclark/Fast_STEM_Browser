//! The train command: n2v_stem's training (train.py) on one or more frames, with live images, Stop and the
//! held-out loss.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};
use tch::nn::{self, OptimizerConfig};
use tch::{Device, Kind, Tensor};

use crate::deco;
use crate::denoise::{self, MEMORY_FRACTION, Render};
use crate::gpu::{self, channels_last};
use crate::mask::{self, Frame, Sampler};
use crate::model::{Model, Settings};
use crate::net::Net;
use crate::proto::{Cmd, Input, Out, f32s};
use crate::State;

const EVAL_SEED: u64 = 12345;
const EVAL_CROPS: usize = 64;
const EVAL_FRAMES: usize = 4;
const SPILL: f64 = 1.25; // time per crop above this multiple of a smaller part's: memory moved to system memory

/// [x0, y0, w, h] from a message, or None.
pub fn parse_region(v: Option<&Value>) -> Result<Option<[usize; 4]>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let a: Vec<u64> = serde_json::from_value(v.clone()).map_err(|_| "region must be [x0, y0, w, h] or null")?;
            if a.len() != 4 { return Err("region must be [x0, y0, w, h] or null".into()); }
            Ok(Some([a[0] as usize, a[1] as usize, a[2] as usize, a[3] as usize]))
        }
    }
}

/// Mean and standard deviation (float64 sums), the standard deviation at least 1e-12.
pub fn stats(v: &[f32]) -> (f64, f64) {
    let n = v.len().max(1) as f64;
    let m = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let ss = v.iter().map(|&x| { let d = x as f64 - m; d * d }).sum::<f64>() / n;
    (m, ss.sqrt().max(1e-12))
}

fn spread(n: usize, k: usize) -> Vec<usize> {
    if n == 0 { return Vec::new(); }
    let k = n.min(k);
    let mut v: Vec<usize> = (0..k).map(|i| if k == 1 { 0.0 } else { i as f64 * (n - 1) as f64 / (k - 1) as f64 })
        .map(|x| x.round_ties_even() as usize).collect();
    v.dedup();
    v
}

/// Fixed masked crops for the held-out loss (n2v_stem's fixed_masks): in the held-out rows of up to 4
/// frames, crops of side min(crop, rows, width) rounded down to a multiple of 2^depth along the middle of
/// those rows, at most 64 of each size, 4 fixed masks each.
struct EvalSet {
    xm: Tensor,
    idx: Tensor,
    tgt: Tensor,
    p: Tensor,
    n: i64,
}

fn fixed_masks(frames: &[Frame], s: &Settings, dev: Device) -> Vec<EvalSet> {
    let m = s.masking();
    let mult = 1usize << s.depth;
    let mut groups: BTreeMap<usize, Vec<(Vec<f32>, f32)>> = BTreeMap::new();
    for fi in spread(frames.len(), EVAL_FRAMES) {
        let f = &frames[fi];
        let hh = f.h - f.ntrain;
        let c = s.crop.min(hh / mult * mult).min(f.w / mult * mult);
        if c < m.minimum() || c > hh.min(f.w) { continue; }
        let y0 = f.ntrain + (hh - c) / 2;
        for x0 in (0..=f.w - c).step_by(c) {
            let crop: Vec<f32> = (0..c).flat_map(|r| f.v[(y0 + r) * f.w + x0..(y0 + r) * f.w + x0 + c].iter().copied()).collect();
            groups.entry(c).or_default().push((crop, f.p));
        }
    }
    let mut rng = ChaCha8Rng::seed_from_u64(EVAL_SEED);
    let mut out = Vec::new();
    for (c, crops) in groups {
        let keep: Vec<&(Vec<f32>, f32)> = spread(crops.len(), EVAL_CROPS).into_iter().map(|i| &crops[i]).collect();
        let n = keep.len();
        for _ in 0..4 {
            let (mut xm, mut idx, mut tgt) = (Vec::with_capacity(n * c * c), Vec::new(), Vec::new());
            for (i, (crop, _)) in keep.iter().enumerate() {
                let pts = mask::blind_pixels(c, c, &m, &mut rng);
                xm.extend(mask::mask_points(crop, c, c, &pts, &m));
                for &(r, cc) in &pts {
                    idx.push((i * c * c + r * c + cc) as i64);
                    tgt.push(crop[r * c + cc]);
                }
            }
            let p: Vec<f32> = keep.iter().map(|k| k.1).collect();
            out.push(EvalSet {
                xm: Tensor::from_slice(&xm).view([n as i64, 1, c as i64, c as i64]).to(dev),
                idx: Tensor::from_slice(&idx).to(dev),
                tgt: Tensor::from_slice(&tgt).to(dev),
                p: Tensor::from_slice(&p).to(dev),
                n: n as i64,
            });
        }
    }
    out
}

/// Squared error at the blind pixels over the fixed mask sets, in eval mode and full float32.
fn heldout_loss(net: &Net, sets: &[EvalSet], blur: Option<(&Tensor, i64)>) -> f64 {
    let (mut tot, mut n) = (0f64, 0f64);
    gpu::full_float32(|| tch::no_grad(|| gpu::autocast(false, || {
        for set in sets {
            let outs: Vec<Tensor> = (0..set.n).step_by(4).map(|i| {
                let x = set.xm.narrow(0, i, 4.min(set.n - i));
                let x = if net.cl { channels_last(&x) } else { x };
                net.forward_f32(&x, false).to_kind(Kind::Float)
            }).collect();
            let mut out = Tensor::cat(&outs, 0);
            if let Some((w, r)) = blur { out = deco::apply_deco(&out, w, &set.p, r); }
            let l = (out.contiguous().view([-1]).index_select(0, &set.idx) - &set.tgt).square().mean(Kind::Float)
                .double_value(&[]);
            tot += set.n as f64 * l;
            n += set.n as f64;
        }
    })));
    if n > 0.0 { tot / n } else { f64::NAN }
}

/// Forward and backward passes on random crops, for measuring memory and time.
fn probe_pass(net: &Net, opt: &mut nn::Optimizer, dev: Device, b: usize, crop: usize, repeat: usize, half: bool) {
    let x = Tensor::randn([b as i64, 1, crop as i64, crop as i64], (Kind::Float, dev));
    let x = if net.cl { channels_last(&x) } else { x };
    for _ in 0..repeat {
        let l = gpu::autocast(half, || net.forward(&x, true)).to_kind(Kind::Float).square().mean(Kind::Float);
        l.backward();
        opt.zero_grad();
    }
}

/// Crops per forward and backward pass: the batch or, where it doesn't fit, the size of equal parts of it
/// (n2v_stem's _part). A part fits when its peak memory, measured at 1 and 2 crops and extrapolated, plus
/// Adam's two moments, is within MEMORY_FRACTION of the free memory, and its time per crop is at most SPILL x
/// that of half the part (which detects memory moved to system memory). Weights and BatchNorm restored.
fn part_size(net: &Net, opt: &mut nn::Optimizer, dev: Device, batch: usize, crop: usize, half: bool) -> Result<usize, String> {
    if gpu::cuda_index(dev).is_none() { return Ok(batch); }
    if gpu::free_memory(dev).is_none() { eprintln!("free GPU memory not readable: batch not split"); return Ok(batch); }
    let saved: Vec<(String, Tensor)> = net.vs.variables().into_iter().map(|(n, t)| (n, t.to(Device::Cpu))).collect();
    let restore = || tch::no_grad(|| {
        let vars = net.vs.variables();
        for (n, t) in &saved {
            let mut v = vars[n].shallow_clone();
            v.copy_(t);
        }
    });
    let peak = |b: usize, opt: &mut nn::Optimizer| -> Option<i64> {
        gpu::free_memory(dev);
        gpu::reset_peak(dev);
        let base = gpu::allocated(dev).0;
        if !gpu::no_oom(|| probe_pass(net, opt, dev, b, crop, 1, half)) { return None; }
        Some(gpu::allocated(dev).1 - base)
    };
    let (Some(p1), Some(p2)) = (peak(1, opt), peak(2, opt)) else {
        restore();
        return Err("training: one crop doesn't fit in the free GPU memory".into());
    };
    let per = (p2 - p1).max(1);
    let fixed = p1 - per + 2 * net.parameters() * 4;
    let budget = MEMORY_FRACTION * gpu::free_memory(dev).unwrap_or(0.0);
    let mut part = batch.min(((budget - fixed as f64) / per as f64).floor().max(0.0) as usize);
    if part < 1 {
        restore();
        return Err(format!("training: one crop needs {:.1} GB of GPU memory; {:.1} GB free",
                           (fixed + per) as f64 / gpu::GIB, budget / gpu::GIB));
    }
    let per_crop = |b: usize, opt: &mut nn::Optimizer| -> f64 {
        let mut t = f64::INFINITY;
        let ok = gpu::no_oom(|| {
            probe_pass(net, opt, dev, b, crop, 2, half);
            gpu::sync(dev);
            let t0 = Instant::now();
            probe_pass(net, opt, dev, b, crop, 3, half);
            gpu::sync(dev);
            t = t0.elapsed().as_secs_f64() / (3 * b) as f64;
        });
        if !ok { gpu::free_memory(dev); return f64::INFINITY; }
        t
    };
    while part > 1 {
        let t = per_crop(part, opt);
        if t.is_finite() && t <= SPILL * per_crop(part / 2, opt) { break; }
        part /= 2;
    }
    restore();
    gpu::free_memory(dev);
    Ok(batch.div_ceil(batch.div_ceil(part)))
}

/// What to render for a model: DecoNoising blur for "denoised" output when the model has widths.
pub fn render_for(model: &Model, output: &str, average_flips: bool, nm: Option<f64>) -> Result<Render, String> {
    let blur = match (model.widths, output) {
        (Some(w), "denoised") => {
            let nm = nm.filter(|&p| p > 0.0).ok_or("DecoNoising needs a pixel size (nm)")?;
            Some((w, nm))
        }
        _ => None,
    };
    Ok(Render { blur, average_flips })
}

/// The region [x0, y0, w, h] (clamped to the frame) of the denoised frame, in normalised units. The network sees
/// the region with its context (and the DecoNoising kernel radius) around it, from a corner on the network's
/// grid.
fn region_image(net: &Net, f: &Frame, region: [usize; 4], dev: Device, p: f64, how: &Render) -> (Vec<f32>, [usize; 4]) {
    let x0 = region[0].min(f.w - 1);
    let y0 = region[1].min(f.h - 1);
    let rw = region[2].clamp(1, f.w - x0);
    let rh = region[3].clamp(1, f.h - y0);
    let mult = net.mult();
    let margin = net.context() + how.blur.map(|(w, nm)| deco::radius(w, nm) as usize).unwrap_or(0);
    let sx0 = x0.saturating_sub(margin) / mult * mult;
    let sy0 = y0.saturating_sub(margin) / mult * mult;
    let sx1 = (x0 + rw + margin).min(f.w);
    let sy1 = (y0 + rh + margin).min(f.h);
    let (sw, sh) = (sx1 - sx0, sy1 - sy0);
    if (sx0, sy0, sw, sh) == (0, 0, f.w, f.h) && (x0, y0, rw, rh) == (0, 0, f.w, f.h) {
        return (denoise::render(net, &f.v, f.h, f.w, dev, p, how), [0, 0, f.w, f.h]);
    }
    let sub: Vec<f32> = (sy0..sy1).flat_map(|r| f.v[r * f.w + sx0..r * f.w + sx1].iter().copied()).collect();
    let o = denoise::render(net, &sub, sh, sw, dev, p, how);
    let out: Vec<f32> = (y0 - sy0..y0 - sy0 + rh)
        .flat_map(|r| o[r * sw + x0 - sx0..r * sw + x0 - sx0 + rw].iter().copied()).collect();
    (out, [x0, y0, rw, rh])
}

#[allow(clippy::too_many_arguments)]
fn send_image(out: &mut Out, step: usize, fin: bool, show: usize, region: [usize; 4], v: &[f32], mean: f64, scale: f64) {
    let y: Vec<f32> = v.iter().map(|&x| (x as f64 * scale + mean) as f32).collect();
    out.send_f32(json!({"msg": "image", "step": step, "final": fin, "show": show, "region": region}), &y);
}

struct Frames {
    frames: Vec<Frame>,
    nm: Vec<Option<f64>>,
    mean: f64,
    scale: f64,
}

/// The frames of a train command, normalised together, with their training rows.
fn read_frames(cmd: &Cmd, s: &Settings) -> Result<Frames, String> {
    let infos = cmd.v.get("frames").and_then(|f| f.as_array()).filter(|a| !a.is_empty())
        .ok_or("train: no frames")?;
    let mut dims = Vec::new();
    for (i, f) in infos.iter().enumerate() {
        let h = f.get("h").and_then(|v| v.as_u64()).ok_or(format!("train: frame {i}: no h"))? as usize;
        let w = f.get("w").and_then(|v| v.as_u64()).ok_or(format!("train: frame {i}: no w"))? as usize;
        let nm = f.get("nm").and_then(|v| v.as_f64()).filter(|&p| p > 0.0);
        dims.push((h, w, nm));
    }
    let all = f32s(&cmd.data);
    let total: usize = dims.iter().map(|d| d.0 * d.1).sum();
    if all.len() != total { return Err(format!("train: {} pixels sent, the frames have {total}", all.len())); }
    if all.iter().any(|x| !x.is_finite()) { return Err("train: the image has pixels that are not numbers".into()); }
    if s.deco && dims.iter().any(|d| d.2.is_none()) {
        return Err("DecoNoising needs a pixel size (nm) on every frame".into());
    }
    let (mean, scale) = stats(&all);
    let mult = 1usize << s.depth;
    let min_held = s.masking().minimum().div_ceil(mult) * mult; // one held-out crop
    let mut frames = Vec::new();
    let mut off = 0;
    for (i, &(h, w, nm)) in dims.iter().enumerate() {
        let held = if s.holdout > 0.0 { ((s.holdout * h as f64).round() as usize).max(min_held) } else { 0 };
        let ntrain = h.saturating_sub(held);
        if ntrain < s.crop || w < s.crop {
            return Err(format!("train: frame {i}: training area {ntrain} x {w} px is smaller than the crop ({} px)", s.crop));
        }
        let v: Vec<f32> = all[off..off + h * w].iter().map(|&x| ((x as f64 - mean) / scale) as f32).collect();
        off += h * w;
        frames.push(Frame { h, w, v, ntrain, p: nm.unwrap_or(1.0) as f32 });
    }
    Ok(Frames { nm: dims.iter().map(|d| d.2).collect(), frames, mean, scale })
}

pub fn train(st: &mut State, out: &mut Out, cmd: &Cmd, rx: &Receiver<Input>) -> Result<(), String> {
    let v = &cmd.v;
    let s: Settings = serde_json::from_value(v.get("settings").cloned().unwrap_or(json!({})))
        .map_err(|e| format!("train: settings: {e}"))?;
    s.check()?;
    let fr = read_frames(cmd, &s)?;
    let show = v.get("show").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    if show >= fr.frames.len() { return Err(format!("train: show {show}, but {} frames", fr.frames.len())); }
    let region = parse_region(v.get("region"))?;
    let from = v.get("from").and_then(|x| x.as_str()).unwrap_or("none");
    let (dev, cl) = (st.dev, st.cl);
    let model = match from {
        "none" => {
            tch::manual_seed(s.seed as i64);
            Model::new(s.clone(), dev, cl)
        }
        "current" | "model" => {
            let m = if from == "current" { st.current.as_ref() } else { st.loaded.as_ref() }
                .ok_or(if from == "current" { "train: no current weights to continue from" } else { "train: no model loaded" })?;
            if !m.settings.same_network(&s) {
                return Err(format!("train: the {} network (depth {}, {} channels, first kernel {}) differs from the settings",
                                   if from == "current" { "current" } else { "loaded" },
                                   m.settings.depth, m.settings.first_channels, m.settings.first_kernel));
            }
            if from == "current" { st.current.take().unwrap() } else { m.duplicate(dev, cl) }
        }
        _ => return Err(format!("train: from must be \"none\", \"current\" or \"model\", not {from:?}")),
    };
    // a run that did any step leaves its weights usable, even if it failed; one that did none leaves the earlier ones
    // A failure after `started` is reported as an error followed by `done`, so the viewer's run always ends.
    let mut model = model;
    let before = model.steps_done;
    st.started = false;
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(st, out, cmd, &s, fr, show, region, &mut model, rx)));
    let r = match r {
        Ok(r) => r,
        Err(e) => Err(format!("train: {}", gpu::panic_text(&*e))),
    };
    let steps = model.loss.last().map(|l| l.0.saturating_sub(before)).unwrap_or(0);
    if steps > 0 || from == "current" {
        st.current = Some(model);
    }
    match r {
        Err(e) if st.started => {
            out.error(e);
            out.send(json!({"msg": "done", "steps": steps, "stopped": true}));
            st.started = false;
            gpu::free_memory(st.dev);
            Ok(())
        }
        r => { st.started = false; r }
    }
}

#[allow(clippy::too_many_arguments)]
fn run(st: &mut State, out: &mut Out, cmd: &Cmd, s: &Settings, fr: Frames, mut show: usize, mut region: Option<[usize; 4]>,
       model: &mut Model, rx: &Receiver<Input>) -> Result<(), String> {
    let (dev, half) = (st.dev, st.half);
    let Frames { frames, nm, mean, scale } = fr;
    let frames = Arc::new(frames);
    let offset = model.steps_done;

    // DecoNoising widths: from the model trained on, else sqrt(base^2 - target^2) for both
    let start = (s.base_nm * s.base_nm - s.target_nm * s.target_nm).sqrt();
    let w0 = if s.deco { Some(model.widths.unwrap_or([start, start])) } else { None };
    let vs_w = nn::VarStore::new(dev);
    let log_w = w0.map(|w| {
        let mut t = vs_w.root().var("log_w", &[1, 2], nn::Init::Const(0.0));
        let init = Tensor::from_slice(&[w[0].ln() as f32, w[1].ln() as f32]).view([1, 2]).to(dev);
        tch::no_grad(|| t.copy_(&init));
        t
    });
    let mut opt_w = match (&log_w, s.learn_widths && s.widths_lr > 0.0) {
        (Some(_), true) => Some(nn::Adam { beta1: 0.9, beta2: 0.999, wd: 0.0, eps: 1e-8, amsgrad: false }
            .build(&vs_w, s.widths_lr).map_err(|e| e.to_string())?),
        _ => None,
    };
    let mut widths = w0;
    let pmin = frames.iter().map(|f| f.p as f64).fold(f64::INFINITY, f64::min);

    let sets = if s.holdout > 0.0 { fixed_masks(&frames, s, dev) } else { Vec::new() };
    let mut opt = nn::Adam { beta1: 0.9, beta2: 0.999, wd: 0.0, eps: 1e-8, amsgrad: false }
        .build(&model.net.vs, s.lr).map_err(|e| e.to_string())?;
    let part = part_size(&model.net, &mut opt, dev, s.batch, s.crop, half)?;
    if part < s.batch { out.note(format!("GPU memory short: training in parts of {part}")); }
    eprintln!("training: {} frames, {} parameters, batch {} in parts of {part}, crop {}, {} steps, {} held-out sets, {}",
              frames.len(), model.net.parameters(), s.batch, s.crop, s.steps, sets.len(), st.precision);
    out.send(json!({"msg": "started", "steps": s.steps, "part": part, "held_out": !sets.is_empty()}));
    st.started = true;

    // batches built on a second thread, two ahead
    let (btx, brx) = std::sync::mpsc::sync_channel::<mask::Batch>(2);
    {
        let sampler = Sampler::new(frames.clone(), s.crop, s.flips, s.masking());
        let mut rng = ChaCha8Rng::seed_from_u64(s.seed ^ (offset as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let b = s.batch;
        std::thread::spawn(move || loop {
            if btx.send(sampler.batch(b, &mut rng)).is_err() { break; }
        });
    }

    let live = |net: &Net, widths: Option<[f64; 2]>, region: Option<[usize; 4]>, p: f64, show: usize| {
        let how = Render { blur: if s.output == "denoised" { widths.zip(nm[show]) } else { None }, average_flips: false };
        let f = &frames[show];
        region_image(net, f, region.unwrap_or([0, 0, f.w, f.h]), dev, p, &how)
    };

    let measure = |net: &Net, log_w: &Option<Tensor>, widths: Option<[f64; 2]>| -> f64 {
        let w = log_w.as_ref().map(|t| t.detach().exp());
        heldout_loss(net, &sets, w.as_ref().zip(widths.map(|w| deco::radius(w, pmin))))
    };
    if !sets.is_empty() {
        let l = measure(&model.net, &log_w, widths);
        model.heldout.push((offset, l));
        out.send(json!({"msg": "heldout", "step": 0, "loss": l, "widths": widths}));
    }

    let shape = [s.batch as i64, 1, s.crop as i64, s.crop as i64];
    let crop_px = (s.crop * s.crop) as i64;
    let mut p_live: Option<f64> = None;
    // How long the last live image took.
    let mut live_cost = 0.0f64;
    let (mut stopped, mut done) = (false, 0usize);
    let mut last_image = Instant::now();
    // The viewer moved to another frame: its live image is due at once.
    let mut new_frame = false;
    let mut failure: Option<String> = None;
    gpu::allow_tf32(half);
    for step in 1..=s.steps {
        loop {
            match rx.try_recv() {
                Ok(Input::Cmd(c)) => match c.name() {
                    "stop" => stopped = true,
                    "region" => {
                        match parse_region(c.v.get("region")) {
                            Ok(r) => region = r,
                            Err(e) => out.error(e),
                        }
                        // The frame the live image is of, when the viewer moves to another.
                        if let Some(n) = c.v.get("show").and_then(|x| x.as_u64()).map(|n| n as usize) {
                            if n < frames.len() {
                                show = n;
                                new_frame = true;
                            } else {
                                out.error(format!("region: show {n}, but {} frames", frames.len()));
                            }
                        }
                    }
                    "quit" => { stopped = true; st.quit = true; }
                    _ => st.pending.push_back(Input::Cmd(c)),
                },
                Ok(Input::Bad(e)) => out.error(e),
                Ok(Input::End) | Err(TryRecvError::Disconnected) => { stopped = true; st.quit = true; break; }
                Err(TryRecvError::Empty) => break,
            }
        }
        if stopped { break; }
        let t0 = Instant::now();
        let frac = (step - 1) as f64 / (s.steps.max(2) - 1) as f64;
        let lr = s.lr_final + (s.lr - s.lr_final) * 0.5 * (1.0 + (PI * frac).cos());
        opt.set_lr(lr);
        if step == 1 { gpu::reset_peak(dev); }
        let b = brx.recv().map_err(|_| "training: the batch thread stopped")?;
        let up = |t: Tensor| if gpu::cuda_index(dev).is_some() { t.pin_memory(dev).to_device_(dev, t.kind(), true, false) } else { t.to(dev) };
        let x = up(Tensor::from_slice(&b.xm).view(shape));
        let idx = up(Tensor::from_slice(&b.idx));
        let tgt = up(Tensor::from_slice(&b.tgt));
        let pc = up(Tensor::from_slice(&b.p));
        let x = if model.net.cl { channels_last(&x) } else { x };
        opt.zero_grad();
        if let Some(o) = opt_w.as_mut() { o.zero_grad(); }
        let w = log_w.as_ref().map(|t| t.exp());
        let r = widths.map(|w| deco::radius(w, pmin)).unwrap_or(1);
        // the batch in parts; every crop has the same number of blind pixels, so the losses of the parts
        // weighted by their share of the batch add up to the loss of the whole batch
        let npts = idx.size()[0] / s.batch as i64;
        let mut total: Option<Tensor> = None;
        for i0 in (0..s.batch).step_by(part) {
            let (i, len) = (i0 as i64, part.min(s.batch - i0) as i64);
            let o = gpu::autocast(half, || model.net.forward(&x.narrow(0, i, len), true)).to_kind(Kind::Float);
            let pred = match &w {
                Some(w) => gpu::autocast(false, || deco::apply_deco(&o, w, &pc.narrow(0, i, len), r)),
                None => o,
            };
            let ids = idx.narrow(0, i * npts, len * npts) - i * crop_px;
            let t = tgt.narrow(0, i * npts, len * npts);
            let loss = (pred.contiguous().view([-1]).index_select(0, &ids) - t).square().mean(Kind::Float)
                * (len as f64 / s.batch as f64);
            loss.backward();
            let l = loss.detach();
            total = Some(match total { Some(a) => a + l, None => l });
        }
        let loss = total.unwrap().double_value(&[]) as f32;
        if !loss.is_finite() {
            failure = Some(format!("training: the loss is not a number at step {step}; the weights from the step before are kept"));
            break;
        }
        opt.step();
        if let Some(o) = opt_w.as_mut() { o.step(); }
        if let Some(t) = &log_w {
            let e = t.detach().exp().to(Device::Cpu);
            widths = Some([e.double_value(&[0, 0]), e.double_value(&[0, 1])]);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        out.send(json!({"msg": "step", "step": step, "loss": loss, "lr": lr, "ms": ms}));
        model.loss.push((offset + step, loss));
        done = step;
        if !sets.is_empty() && ((s.eval_every > 0 && step % s.eval_every == 0) || step == s.steps) {
            let l = measure(&model.net, &log_w, widths);
            model.heldout.push((offset + step, l));
            out.send(json!({"msg": "heldout", "step": step, "loss": l, "widths": widths}));
        }
        if step == 1 {
            // live images use what training leaves free
            let peak = gpu::allocated(dev).1 as f64;
            let f = &frames[show];
            let mut bpp = st.bpp(&model.settings);
            let pp = denoise::pass_pixels(&model.net, dev, f.h * f.w, &mut bpp);
            st.set_bpp(&model.settings, bpp);
            let b = bpp.unwrap_or(1024.0);
            let ctx = model.net.context() + model.net.mult();
            let p = if gpu::cuda_index(dev).is_some() { (pp - peak / b).max(0.0) } else { pp };
            p_live = (p >= ((2 * ctx) * (2 * ctx)) as f64).then_some(p);
            if p_live.is_none() { out.note("GPU memory short: no live image until training ends"); }
        }
        if let Some(p) = p_live {
            // At most a quarter of the time on live images: a 4096 px one on a Mac's GPU took 1.2 s,
            // which every second left training under half the time.
            let wait = s.update_seconds.max(3.0 * live_cost);
            if s.update_seconds > 0.0 && step < s.steps && (last_image.elapsed().as_secs_f64() >= wait || new_frame) {
                new_frame = false;
                let t = Instant::now();
                let (img, reg) = live(&model.net, widths, region, p, show);
                send_image(out, step, false, show, reg, &img, mean, scale);
                live_cost = t.elapsed().as_secs_f64();
                last_image = Instant::now();
            }
        }
    }
    gpu::sync(dev);
    drop(brx);
    drop(opt);
    drop(opt_w);

    model.settings = s.clone();
    model.steps_done = offset + done;
    model.widths = widths;
    model.nm = nm[show];
    model.mean = mean;
    model.scale = scale;
    // the source file and viewer version: as given, else kept from the model trained on
    if let Some(v) = cmd.v.get("source").filter(|v| !v.is_null()) { model.source = v.clone(); }
    if let Some(v) = cmd.v.get("version").filter(|v| !v.is_null()) { model.version = v.clone(); }
    model.precision = st.precision.clone();
    model.device = st.device_name.clone();
    if let Some(e) = &failure { out.error(e.clone()); }

    // the whole frame at the end
    let f = &frames[show];
    let mut bpp = st.bpp(&model.settings);
    let p = denoise::pass_pixels(&model.net, dev, f.h * f.w, &mut bpp);
    st.set_bpp(&model.settings, bpp);
    let how = render_for(model, &s.output, s.average_flips, nm[show])?;
    let img = denoise::render(&model.net, &f.v, f.h, f.w, dev, p, &how);
    send_image(out, done, true, show, [0, 0, f.w, f.h], &img, mean, scale);
    out.send(json!({"msg": "done", "steps": done, "stopped": stopped || failure.is_some()}));
    gpu::free_memory(dev);
    Ok(())
}
