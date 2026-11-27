//! DecoNoising: the network output blurred by a Gaussian before it is compared with the data, as n2v_stem's
//! util.gaussian_blur and train.apply_deco. The widths are [fast scan (along rows), across] in nm.

use tch::{Kind, Tensor};

/// Reflect padding of (N, C, H, W); replicate where the pad is not smaller than the image (n2v_stem's pad).
pub fn pad(t: &Tensor, top: i64, bottom: i64, left: i64, right: i64) -> Tensor {
    let s = t.size();
    let (h, w) = (s[2], s[3]);
    if top.max(bottom) < h && left.max(right) < w {
        t.reflection_pad2d([left, right, top, bottom])
    } else {
        t.replication_pad2d([left, right, top, bottom])
    }
}

/// t (B, C, H, W) blurred by normalised Gaussians of widths sx along rows and sy down columns, in px, each
/// (B, C) (gradients flow into them); kernel radius r px; reflect padding.
pub fn gaussian_blur(t: &Tensor, sx: &Tensor, sy: &Tensor, r: i64) -> Tensor {
    let s = t.size();
    let (b, c, h, w) = (s[0], s[1], s[2], s[3]);
    let x = Tensor::arange_start(-r, r + 1, (t.kind(), t.device()));
    let x2 = x.square().neg();
    let kern = |s: &Tensor| {
        let k = (&x2 / (s.reshape([-1, 1]).square() * 2.0)).exp();
        let sum = k.sum_dim_intlist([1i64].as_slice(), true, k.kind());
        k / sum
    };
    let (kx, ky) = (kern(sx), kern(sy));
    let u = pad(&t.reshape([1, b * c, h, w]), 0, 0, r, r);
    let u = u.conv2d(&kx.reshape([b * c, 1, 1, -1]), None::<Tensor>, [1, 1], [0, 0], [1, 1], b * c);
    let u = pad(&u, r, r, 0, 0);
    let u = u.conv2d(&ky.reshape([b * c, 1, -1, 1]), None::<Tensor>, [1, 1], [0, 0], [1, 1], b * c);
    u.reshape([b, c, h, w])
}

/// out (B, 1, H, W) blurred: w (1, 2) widths in nm (fast scan, across), p (B,) pixel sizes in nm, r the
/// kernel radius in px (from `radius`; passed in so that the widths need not be read back from the card).
pub fn apply_deco(out: &Tensor, w: &Tensor, p: &Tensor, r: i64) -> Tensor {
    let p = p.to_kind(Kind::Float).reshape([-1, 1]);
    let sx = w.narrow(1, 0, 1) / &p;
    let sy = w.narrow(1, 1, 1) / &p;
    gaussian_blur(out, &sx, &sy, r)
}

/// The kernel radius for apply_deco, px: 4 x the widest blur (widths in nm, p the smallest pixel size in nm).
pub fn radius(widths: [f64; 2], p: f64) -> i64 {
    (4.0 * widths[0].max(widths[1]) / p).ceil().max(1.0) as i64
}
