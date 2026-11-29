//! The U-Net of n2v_stem (networks.py): depth levels, first_channels doubled at every level and in the
//! bottleneck, BatchNorm and LeakyReLU after every convolution, halving by 2 x 2 averages (n2v_stem's bilinear
//! halving gives the same), bilinear doubling.

use tch::nn::{self, ModuleT};
use tch::{Device, Kind, Tensor};

use crate::gpu::{self, channels_last};

/// PyTorch's default Conv2d initialisation: weights and biases uniform in +-1/sqrt(fan in).
/// (tch-rs's default is ReLU-gain Kaiming weights and zero biases, which trains differently.)
fn conv(p: nn::Path, cin: i64, cout: i64, k: i64) -> nn::Conv2D {
    let b = 1.0 / ((cin * k * k) as f64).sqrt();
    let init = nn::Init::Uniform { lo: -b, up: b };
    nn::conv2d(p, cin, cout, k, nn::ConvConfig { padding: k / 2, ws_init: init, bs_init: init, ..Default::default() })
}

#[derive(Debug)]
struct Block {
    k: i64,
    c1: nn::Conv2D,
    c2: nn::Conv2D,
    b1: nn::BatchNorm,
    b2: nn::BatchNorm,
    pool: bool,
}

impl Block {
    fn new(p: &nn::Path, cin: i64, cout: i64, k: i64, pool: bool) -> Self {
        Self {
            k,
            c1: conv(p / "conv1", cin, cout, k),
            c2: conv(p / "conv2", cout, cout, k),
            b1: nn::batch_norm2d(p / "bn1", cout, Default::default()),
            b2: nn::batch_norm2d(p / "bn2", cout, Default::default()),
            pool,
        }
    }
    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let x = if self.pool { x.avg_pool2d([2, 2], [2, 2], [0, 0], false, true, None) } else { x.shallow_clone() };
        let x = self.b1.forward_t(&x.apply(&self.c1), train).leaky_relu();
        self.b2.forward_t(&x.apply(&self.c2), train).leaky_relu()
    }
}

pub struct UNet {
    enc: Vec<Block>,
    bottleneck: Block,
    dec: Vec<Block>,
    head: nn::Conv2D,
}

impl UNet {
    pub fn new(p: &nn::Path, depth: usize, first_channels: i64, first_kernel: i64) -> Self {
        let inner: Vec<i64> = (0..depth).map(|i| first_channels << i).collect();
        let mut enc = vec![Block::new(&(p / "enc0"), 1, inner[0], first_kernel, false)];
        for (i, w) in inner.windows(2).enumerate() {
            enc.push(Block::new(&(p / format!("enc{}", i + 1)), w[0], w[1], 3, true));
        }
        let bottleneck = Block::new(&(p / "bottleneck"), inner[depth - 1], 2 * inner[depth - 1], 3, true);
        let rev: Vec<i64> = inner.iter().rev().copied().collect();
        let mut dec_in = vec![2 * inner[depth - 1]];
        dec_in.extend(&rev[..depth - 1]);
        let dec = dec_in.iter().zip(&rev).enumerate()
            .map(|(i, (&a, &b))| Block::new(&(p / format!("dec{i}")), a + a / 2, b, 3, false)).collect();
        let head = conv(p / "head", inner[0], 1, 1);
        Self { enc, bottleneck, dec, head }
    }

    pub fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let mut x = x.shallow_clone();
        let mut skips = Vec::new();
        for b in &self.enc {
            x = b.forward(&x, train);
            skips.push(x.shallow_clone());
        }
        x = self.bottleneck.forward(&x, train);
        for (b, s) in self.dec.iter().zip(skips.iter().rev()) {
            let (h, w) = (x.size()[2], x.size()[3]);
            let up = x.upsample_bilinear2d([2 * h, 2 * w], false, None, None);
            x = b.forward(&Tensor::cat(&[s.shallow_clone(), up.to_kind(s.kind())], 1), train);
        }
        x.apply(&self.head)
    }

    fn blocks(&self) -> Vec<&Block> {
        self.enc.iter().chain(std::iter::once(&self.bottleneck)).chain(self.dec.iter()).collect()
    }

    /// The network's shape with block `blk` (its index in `blocks`, its input) in each place: the
    /// encoder's skips, the bottleneck, the decoder's doublings, as `forward`.
    fn run(&self, x: Tensor, blk: &dyn Fn(usize, &Block, &Tensor) -> Tensor) -> Tensor {
        let (mut x, mut skips, ne) = (x, Vec::new(), self.enc.len());
        for (i, b) in self.enc.iter().enumerate() {
            x = blk(i, b, &x);
            skips.push(x.shallow_clone());
        }
        x = blk(ne, &self.bottleneck, &x);
        for (j, (b, s)) in self.dec.iter().zip(skips.iter().rev()).enumerate() {
            let (h, w) = (x.size()[2], x.size()[3]);
            let up = x.upsample_bilinear2d([2 * h, 2 * w], false, None, None);
            x = blk(ne + 1 + j, b, &Tensor::cat(&[s.shallow_clone(), up], 1));
        }
        x
    }

    /// Every weight and bias cast to `kd` in one cast (each small cast on the Mac's graphics waits
    /// about 0.3 ms); gradients flow back to the float32 weights. Per block c1's weight and bias,
    /// b1's, c2's, b2's; then the head's.
    pub fn low_weights(&self, kd: Kind) -> Vec<Tensor> {
        let mut src: Vec<&Tensor> = Vec::new();
        for b in self.blocks() {
            src.extend([&b.c1.ws, b.c1.bs.as_ref().unwrap(), b.b1.ws.as_ref().unwrap(), b.b1.bs.as_ref().unwrap(), &b.c2.ws, b.c2.bs.as_ref().unwrap(), b.b2.ws.as_ref().unwrap(), b.b2.bs.as_ref().unwrap()]);
        }
        src.extend([&self.head.ws, self.head.bs.as_ref().unwrap()]);
        cast_all(&src, kd)
    }

    /// A training pass with `low_weights`, BatchNorm's running statistics kept in float32.
    pub fn forward_low(&self, x: &Tensor, w: &[Tensor]) -> Tensor {
        let x = self.run(x.to_kind(w[0].kind()), &|i, b, x| {
            let x = if b.pool { x.avg_pool2d([2, 2], [2, 2], [0, 0], false, true, None) } else { x.shallow_clone() };
            let (p, q) = ([b.k / 2, b.k / 2], &w[8 * i..8 * i + 8]);
            let x = bn_train_low(&b.b1, &x.conv2d(&q[0], Some(&q[1]), [1, 1], p, [1, 1], 1), &q[2], &q[3]).leaky_relu();
            bn_train_low(&b.b2, &x.conv2d(&q[4], Some(&q[5]), [1, 1], p, [1, 1], 1), &q[6], &q[7]).leaky_relu()
        });
        let n = w.len();
        x.conv2d(&w[n - 2], Some(&w[n - 1]), [1, 1], [0, 0], [1, 1], 1)
    }

    /// Eval weights with BatchNorm folded into each convolution (worked out in float32, then cast
    /// once to `kd`), the head last.
    pub fn folded(&self, kd: Kind) -> Folded {
        let mut v = Vec::new();
        for b in self.blocks() {
            v.push(fold_bn(&b.c1, &b.b1));
            v.push(fold_bn(&b.c2, &b.b2));
        }
        v.push((self.head.ws.shallow_clone(), self.head.bs.as_ref().unwrap().shallow_clone()));
        let src: Vec<&Tensor> = v.iter().flat_map(|(w, b)| [w, b]).collect();
        let mut it = cast_all(&src, kd).into_iter();
        let mut out = Vec::new();
        while let (Some(w), Some(b)) = (it.next(), it.next()) {
            out.push((w, b));
        }
        Folded(out, kd)
    }

    /// An eval pass with `folded` weights: one convolution and LeakyReLU where BatchNorm was.
    pub fn forward_folded(&self, x: &Tensor, f: &Folded) -> Tensor {
        let x = self.run(x.to_kind(f.1), &|i, b, x| {
            let x = if b.pool { x.avg_pool2d([2, 2], [2, 2], [0, 0], false, true, None) } else { x.shallow_clone() };
            let p = [b.k / 2, b.k / 2];
            let ((w1, b1), (w2, b2)) = (&f.0[2 * i], &f.0[2 * i + 1]);
            x.conv2d(w1, Some(b1), [1, 1], p, [1, 1], 1).leaky_relu_().conv2d(w2, Some(b2), [1, 1], p, [1, 1], 1).leaky_relu_()
        });
        let (hw, hb) = f.0.last().unwrap();
        x.conv2d(hw, Some(hb), [1, 1], [0, 0], [1, 1], 1)
    }
}

/// Eval weights with BatchNorm folded in: (weight, bias) for each convolution in order, and their kind.
pub struct Folded(pub Vec<(Tensor, Tensor)>, pub Kind);

/// Tensors cast to `kd` as one flat tensor, then cut apart again.
fn cast_all(src: &[&Tensor], kd: Kind) -> Vec<Tensor> {
    if src.iter().all(|t| t.kind() == kd) {
        return src.iter().map(|t| t.shallow_clone()).collect();
    }
    let flat = Tensor::cat(&src.iter().map(|t| t.reshape([-1])).collect::<Vec<_>>(), 0).to_kind(kd);
    let sizes: Vec<i64> = src.iter().map(|t| t.numel() as i64).collect();
    flat.split_with_sizes(&sizes, 0).into_iter().zip(src).map(|(p, t)| p.view(t.size().as_slice())).collect()
}

/// A convolution followed by eval-mode BatchNorm as one convolution: w x g / sqrt(var + eps), bias
/// (b - mean) x g / sqrt(var + eps) + beta. In float32; the output differs from the two by less
/// than 5e-5.
fn fold_bn(c: &nn::Conv2D, b: &nn::BatchNorm) -> (Tensor, Tensor) {
    let s = b.ws.as_ref().unwrap() / (&b.running_var + 1e-5).sqrt();
    let w = &c.ws * s.view([-1, 1, 1, 1]);
    let bias = (c.bs.as_ref().unwrap() - &b.running_mean) * &s + b.bs.as_ref().unwrap();
    (w, bias)
}

/// Training-mode BatchNorm of a 16-bit input with float32 running statistics, updated as PyTorch
/// does (momentum 0.1, the variance unbiased): libtorch 2.9's batch_norm on the Mac's graphics fails
/// when the two kinds differ. Checked against batch_norm in float32: the same output, the
/// statistics within 1.2e-7.
fn bn_train_low(b: &nn::BatchNorm, x: &Tensor, w: &Tensor, bias: &Tensor) -> Tensor {
    let (y, mean, invstd) = x.internal_native_batch_norm_legit_no_stats(Some(w), Some(bias), true, 0.1, 1e-5);
    let s = x.size();
    let n = (s[0] * s[2] * s[3]) as f64;
    tch::no_grad(|| {
        let var = (invstd.to_kind(Kind::Float).square().reciprocal() - 1e-5) * (n / (n - 1.0).max(1.0));
        let (mut rm, mut rv) = (b.running_mean.shallow_clone(), b.running_var.shallow_clone());
        let _ = rm.g_mul_scalar_(0.9).g_add_(&(mean.to_kind(Kind::Float) * 0.1));
        let _ = rv.g_mul_scalar_(0.9).g_add_(&(var * 0.1));
    });
    y
}

/// The network with its variables. On the card the 4-d weights are stored channels-last (the layout bfloat16
/// tensor cores want); saved files hold them channels-first.
pub struct Net {
    pub vs: nn::VarStore,
    pub unet: UNet,
    pub depth: usize,
    pub first_channels: i64,
    pub first_kernel: i64,
    pub cl: bool,
}

impl Net {
    pub fn new(dev: Device, depth: usize, first_channels: i64, first_kernel: i64, cl: bool) -> Self {
        let vs = nn::VarStore::new(dev);
        let unet = UNet::new(&vs.root(), depth, first_channels, first_kernel);
        if cl {
            for (_, mut t) in vs.variables() {
                if t.dim() == 4 {
                    let c = channels_last(&t);
                    tch::no_grad(|| t.set_data(&c));
                }
            }
        }
        Self { vs, unet, depth, first_channels, first_kernel, cl }
    }

    pub fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        if gpu::mac_low() {
            return if train { self.unet.forward_low(x, &self.unet.low_weights(Kind::BFloat16)) } else { self.forward_eval(x, self.eval_weights().as_ref()) };
        }
        self.unet.forward(x, train)
    }

    /// In full float32, as the network is stored: the held-out loss, the same on every computer.
    pub fn forward_f32(&self, x: &Tensor, train: bool) -> Tensor {
        self.unet.forward(x, train)
    }

    /// The weights for many eval passes: on the Mac's graphics BatchNorm folded in, in float16.
    pub fn eval_weights(&self) -> Option<Folded> {
        gpu::mac_low().then(|| tch::no_grad(|| self.unet.folded(Kind::Half)))
    }

    /// An eval pass with `eval_weights`. float16 stops at 65504: a pass that overflows is done again
    /// in float32.
    pub fn forward_eval(&self, x: &Tensor, w: Option<&Folded>) -> Tensor {
        let Some(f) = w else { return self.unet.forward(x, false) };
        tch::no_grad(|| {
            let y = self.unet.forward_folded(x, f);
            if bool::try_from(y.isfinite().all()).unwrap_or(false) { y } else { self.unet.forward(x, false) }
        })
    }

    /// Input sides must be multiples of this.
    pub fn mult(&self) -> usize {
        1 << self.depth
    }

    /// Context in px added around each window when denoising: the receptive radius plus one, rounded up to a
    /// multiple of 2^depth (64 px at depth 3), as n2v_stem's network_output.
    pub fn context(&self) -> usize {
        let r = receptive_radius(self.depth, self.first_kernel);
        (r + 1).div_ceil(self.mult()) * self.mult()
    }

    /// Copies the weights and BatchNorm statistics of another network of the same shape.
    pub fn copy_from(&mut self, other: &Net) {
        let src = other.vs.variables();
        tch::no_grad(|| {
            for (n, mut t) in self.vs.variables() {
                t.copy_(&src[&n]);
            }
        });
    }

    /// Every variable, name and float32 CPU copy, channels-first and contiguous, sorted by name.
    pub fn tensors(&self) -> Vec<(String, Tensor)> {
        let mut v: Vec<(String, Tensor)> = self.vs.variables().into_iter()
            .map(|(n, t)| (n, t.detach().to_kind(Kind::Float).to(Device::Cpu).contiguous())).collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    pub fn parameters(&self) -> i64 {
        self.vs.trainable_variables().iter().map(|t| t.numel() as i64).sum()
    }
}

/// Largest distance (px) from an output pixel to an input pixel that changes it. n2v_stem measures it:
/// depth 2: 28 px, depth 3: 60 px, depth 4: 124 px, all with first kernel 5. Each level of the first kernel's
/// radius above 2 adds 2 px (its two convolutions at full resolution).
pub fn receptive_radius(depth: usize, first_kernel: i64) -> usize {
    let r = (1i64 << (depth + 3)) - 4 + 2 * (first_kernel / 2 - 2);
    r.max(1) as usize
}
