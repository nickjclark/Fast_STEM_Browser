//! The U-Net of n2v_stem (networks.py): depth levels, first_channels doubled at every level and in the
//! bottleneck, BatchNorm and LeakyReLU after every convolution, halving by 2 x 2 averages (n2v_stem's bilinear
//! halving gives the same), bilinear doubling.

use tch::nn::{self, ModuleT};
use tch::{Device, Kind, Tensor};

use crate::gpu::channels_last;

/// PyTorch's default Conv2d initialisation: weights and biases uniform in +-1/sqrt(fan in).
/// (tch-rs's default is ReLU-gain Kaiming weights and zero biases, which trains differently.)
fn conv(p: nn::Path, cin: i64, cout: i64, k: i64) -> nn::Conv2D {
    let b = 1.0 / ((cin * k * k) as f64).sqrt();
    let init = nn::Init::Uniform { lo: -b, up: b };
    nn::conv2d(p, cin, cout, k, nn::ConvConfig { padding: k / 2, ws_init: init, bs_init: init, ..Default::default() })
}

#[derive(Debug)]
struct Block {
    c1: nn::Conv2D,
    c2: nn::Conv2D,
    b1: nn::BatchNorm,
    b2: nn::BatchNorm,
    pool: bool,
}

impl Block {
    fn new(p: &nn::Path, cin: i64, cout: i64, k: i64, pool: bool) -> Self {
        Self {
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
        self.unet.forward(x, train)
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
