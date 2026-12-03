//! Denoising an image with the network, in eval mode, as n2v_stem's network_output: the image reflect-padded
//! to a multiple of 2^depth plus the context, passed whole if it fits in a share of the free GPU memory,
//! otherwise in tiles on the network's downsampling grid with that context. Both give the same output.
//! On a card that trains in bfloat16 it denoises in bfloat16 too (Nick, 28 Nov: speed over an exact match):
//! On an RTX 5090 it is twice as fast as float32 (1024 x 1024: 38 to 18 ms; 4096 x 4096: 487 to 277 ms), and
//! changes values by 0.37 at most and 0.02 typically on an image of mean 109.

use tch::{Device, Kind, Tensor};

use crate::deco;
use crate::gpu::{self, channels_last};
use crate::net::Net;

/// Runs network passes as denoising does: in bfloat16 where training runs in it, otherwise in full float32
/// (TF32 off).
fn passes<T>(f: impl FnOnce() -> T) -> T {
    if gpu::half() {
        tch::no_grad(|| gpu::autocast(true, f))
    } else {
        gpu::full_float32(|| tch::no_grad(|| gpu::autocast(false, f)))
    }
}

pub const MEMORY_FRACTION: f64 = 0.75; // of the free GPU memory, for one training or denoising pass
const PASS_BYTES: f64 = 4.0 * (1u64 << 30) as f64; // one denoising pass at most: larger ones are not faster
const BATCH_PIXELS: f64 = (1u64 << 20) as f64; // input pixels of several windows passed together at most

/// Input pixels of one denoising pass: within PASS_BYTES and MEMORY_FRACTION of the free GPU memory less the
/// padded frame and its output, from the bytes per pixel measured once on a 512 x 512 input (kept in bpp).
/// CPU: PASS_BYTES at 1 kB per pixel.
pub fn pass_pixels(net: &Net, dev: Device, frame_px: usize, bpp: &mut Option<f64>) -> f64 {
    let Some(free) = gpu::free_memory_kept(dev) else { return PASS_BYTES / 1024.0 };
    let b = match *bpp {
        Some(b) => b,
        None => {
            gpu::reset_peak(dev);
            let base = gpu::allocated(dev).0;
            let probe = Tensor::zeros([1, 1, 512, 512], (Kind::Float, dev));
            let probe = if net.cl { channels_last(&probe) } else { probe };
            passes(|| { let _ = net.forward(&probe, false); });
            drop(probe);
            let b = ((gpu::allocated(dev).1 - base) as f64 / (512.0 * 512.0)).max(1.0);
            *bpp = Some(b);
            b
        }
    };
    let free = gpu::free_memory_kept(dev).unwrap_or(free);
    (PASS_BYTES.min(MEMORY_FRACTION * free - 2.0 * (frame_px * 4) as f64) / b).max(0.0)
}

/// Tile sides (Ty, Tx), multiples of mult, whose windows (tile + 2 ctx) have at most p pixels, chosen for
/// the fewest window pixels per frame; (hp, wp) when the whole frame fits; None when no tile fits.
fn tiles(hp: usize, wp: usize, ctx: usize, mult: usize, p: f64) -> Option<(usize, usize)> {
    if ((hp + 2 * ctx) * (wp + 2 * ctx)) as f64 <= p { return Some((hp, wp)); }
    let mut best: Option<(usize, usize, usize)> = None;
    for ny in 1..=hp / mult {
        let ty = hp.div_ceil(ny * mult) * mult;
        let tx_max = (p / (ty + 2 * ctx) as f64).floor() as i64 - 2 * ctx as i64;
        if tx_max < mult as i64 { continue; }
        let tx = wp.div_ceil(wp.div_ceil(tx_max as usize) * mult) * mult;
        let cost = hp.div_ceil(ty) * wp.div_ceil(tx) * (ty + 2 * ctx) * (tx + 2 * ctx);
        if best.is_none_or(|b| cost < b.0) { best = Some((cost, ty, tx)); }
    }
    best.map(|b| (b.1, b.2))
}

fn grid(n: usize, t: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).step_by(t).map(|a| a.min(n - t)).collect();
    v.dedup();
    v
}

fn reflect(i: i64, n: i64) -> usize {
    if n == 1 { return 0; }
    let p = 2 * (n - 1);
    let mut j = i.rem_euclid(p);
    if j >= n { j = p - j; }
    j as usize
}

/// The network output for a whole h x w image (normalised units in and out). p: input pixels of one pass,
/// from pass_pixels.
pub fn network_output(net: &Net, v: &[f32], h: usize, w: usize, dev: Device, p: f64) -> Vec<f32> {
    network_output_stoppable(net, v, h, w, dev, p, &|| false).expect("never stopped")
}

/// As `network_output`, asking `stop` before each pass: when it says so, None.
pub fn network_output_stoppable(net: &Net, v: &[f32], h: usize, w: usize, dev: Device, p: f64, stop: &dyn Fn() -> bool) -> Option<Vec<f32>> {
    let (ctx, mult) = (net.context(), net.mult());
    let (hp, wp) = (h.div_ceil(mult) * mult, w.div_ceil(mult) * mult);
    let (fh, fw) = (hp + 2 * ctx, wp + 2 * ctx);
    let (ty, tx) = tiles(hp, wp, ctx, mult, p)
        .unwrap_or_else(|| panic!("denoise: not enough GPU memory for the smallest tile"));
    let k = ((p.min(BATCH_PIXELS) / ((ty + 2 * ctx) * (tx + 2 * ctx)) as f64) as usize).max(1);
    let (ys, xs) = (grid(hp, ty), grid(wp, tx));
    let wins: Vec<(usize, usize)> = ys.iter().flat_map(|&y| xs.iter().map(move |&x| (y, x))).collect();

    // reflect (replicate where the pad is not smaller than the image), as n2v_stem's pad
    let refl = ctx + hp - h < h && ctx + wp - w < w;
    let at = |i: i64, n: usize| if refl { reflect(i, n as i64) } else { i.clamp(0, n as i64 - 1) as usize };
    let ry: Vec<usize> = (0..fh).map(|r| at(r as i64 - ctx as i64, h)).collect();
    let rx: Vec<usize> = (0..fw).map(|c| at(c as i64 - ctx as i64, w)).collect();
    let mut padded = vec![0f32; fh * fw];
    for (r, row) in padded.chunks_exact_mut(fw).enumerate() {
        let src = &v[ry[r] * w..ry[r] * w + w];
        for (d, &c) in row.iter_mut().zip(&rx) { *d = src[c]; }
    }
    let mut out = vec![0f32; h * w];
    let mut stopped = false;
    passes(|| {
        let zp = Tensor::from_slice(&padded).view([1, 1, fh as i64, fw as i64]).to(dev);
        let o = Tensor::empty([1, 1, hp as i64, wp as i64], (Kind::Float, dev));
        let (wy, wx, c) = ((ty + 2 * ctx) as i64, (tx + 2 * ctx) as i64, ctx as i64);
        let ew = net.eval_weights();
        for chunk in wins.chunks(k) {
            if stop() { stopped = true; return; }
            let parts: Vec<Tensor> = chunk.iter()
                .map(|&(y, x)| zp.narrow(2, y as i64, wy).narrow(3, x as i64, wx)).collect();
            let x = Tensor::cat(&parts, 0);
            let x = if net.cl { channels_last(&x) } else { x };
            let y = net.forward_eval(&x, ew.as_ref()).to_kind(Kind::Float);
            for (i, &(y0, x0)) in chunk.iter().enumerate() {
                let oi = y.narrow(0, i as i64, 1).narrow(2, c, ty as i64).narrow(3, c, tx as i64);
                let mut d = o.narrow(2, y0 as i64, ty as i64).narrow(3, x0 as i64, tx as i64);
                d.copy_(&oi);
            }
        }
        let y = o.narrow(2, 0, h as i64).narrow(3, 0, w as i64).to(Device::Cpu).contiguous();
        y.view([-1]).copy_data(&mut out, h * w);
    });
    if stopped { None } else { Some(out) }
}

fn flipped(v: &[f32], h: usize, w: usize, fy: bool, fx: bool) -> Vec<f32> {
    let mut o = vec![0f32; h * w];
    for r in 0..h {
        let sr = if fy { h - 1 - r } else { r };
        let src = &v[sr * w..(sr + 1) * w];
        let dst = &mut o[r * w..(r + 1) * w];
        if fx { for (d, s) in dst.iter_mut().zip(src.iter().rev()) { *d = *s; } } else { dst.copy_from_slice(src); }
    }
    o
}

/// What to make of an image.
pub struct Render {
    /// DecoNoising widths [fast scan, across] in nm and the pixel size in nm: the output is blurred back
    /// (n2v_stem's "denoised"). None: the raw network output ("deconvolved", or a model without DecoNoising).
    pub blur: Option<([f64; 2], f64)>,
    /// The average of the outputs for the image and its three flips.
    pub average_flips: bool,
}

/// The denoised h x w image in normalised units.
pub fn render(net: &Net, v: &[f32], h: usize, w: usize, dev: Device, p: f64, how: &Render) -> Vec<f32> {
    render_stoppable(net, v, h, w, dev, p, how, &|| false).expect("never stopped")
}

/// As `render`, asking `stop` before each pass of the network: when it says so, None.
pub fn render_stoppable(net: &Net, v: &[f32], h: usize, w: usize, dev: Device, p: f64, how: &Render, stop: &dyn Fn() -> bool) -> Option<Vec<f32>> {
    let mut out = if how.average_flips {
        let mut acc = vec![0f32; h * w];
        for (fy, fx) in [(false, false), (false, true), (true, false), (true, true)] {
            let o = network_output_stoppable(net, &flipped(v, h, w, fy, fx), h, w, dev, p, stop)?;
            for (a, b) in acc.iter_mut().zip(flipped(&o, h, w, fy, fx)) { *a += 0.25 * b; }
        }
        acc
    } else {
        network_output_stoppable(net, v, h, w, dev, p, stop)?
    };
    if let Some((widths, nm)) = how.blur {
        gpu::full_float32(|| tch::no_grad(|| gpu::autocast(false, || {
            let t = Tensor::from_slice(&out).view([1, 1, h as i64, w as i64]).to(dev);
            let wt = Tensor::from_slice(&[widths[0] as f32, widths[1] as f32]).view([1, 2]).to(dev);
            let pt = Tensor::from_slice(&[nm as f32]).to(dev);
            let b = deco::apply_deco(&t, &wt, &pt, deco::radius(widths, nm)).to(Device::Cpu).contiguous();
            b.view([-1]).copy_data(&mut out, h * w);
        })));
    }
    Some(out)
}
