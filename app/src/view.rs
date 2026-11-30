//! The main image view, drawn on the GPU: the raw float32 pixels are uploaded once as a
//! texture, and the colour map, contrast and gamma are applied per screen pixel in a shader.
//! Changing contrast or colour map only changes a few numbers sent to the GPU, so it costs
//! nothing however big the image is. When zoomed out, each screen pixel averages the image
//! pixels under it (up to 6 x 6 samples) so the lattice does not alias.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fsb_engine::loader::Loaded;
use eframe::egui_wgpu::{self, wgpu};

pub const SHADER: &str = r#"
struct U {
    origin: vec2<f32>,   // framebuffer position (physical px) of image pixel (0,0)'s corner
    pps: f32,            // image pixels per physical screen pixel
    lo: f32,
    hi: f32,
    gamma: f32,
    cmap: u32,
    w: u32,
    h: u32,
    ts: u32,             // tile size: images over the GPU limit are split into ts x ts tiles
    ntx: u32,            // tiles across
    frame: u32,          // frame of a series to show
    ntiles: u32,         // tiles per frame
    sf: u32,             // the shrunk copy's factor (4, more above 32k px) when one exists, else 0
    sw: u32,
    sh: u32,
    interp: u32,         // 1: interpolate when magnified (reduced previews)
    kmax: u32,           // most samples across a screen pixel when zoomed out
    ppsy: f32,           // image pixels per physical screen pixel, down
    mode: u32,           // 0: plain, 1: diverging about zero (hi is the limit), 2: log10 first
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var img: texture_2d_array<f32>;   // one layer per tile per frame
@group(0) @binding(2) var lut: texture_2d<f32>;
@group(0) @binding(3) var small: texture_2d_array<f32>;  // 4x shrunk copy, one layer per frame

// Pixel (x, y) of the current frame: find its tile (layer) and position in the tile.
fn px(q: vec2<i32>) -> f32 {
    let t = q / i32(u.ts);
    let layer = u.frame * u.ntiles + u32(t.y) * u.ntx + u32(t.x);
    return textureLoad(img, q - t * i32(u.ts), layer, 0).x;
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    // One triangle covering the whole viewport (egui sets the viewport to our rectangle).
    let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let pp = vec2<f32>(u.pps, u.ppsy);
    let p0 = (pos.xy - vec2<f32>(0.5, 0.5) - u.origin) * pp;   // footprint corner, image px
    let wh = vec2<f32>(f32(u.w), f32(u.h));
    var v = 0.0;
    if (u.sf > 0u && u.pps > 4.0) {
        // Far out: average over the shrunk copy instead (each of its pixels is 4 x 4 already).
        let pps = u.pps / f32(u.sf);
        let ps = p0 / f32(u.sf);
        let swh = vec2<f32>(f32(u.sw), f32(u.sh));
        let k = i32(clamp(ceil(pps), 1.0, 12.0));
        var acc = 0.0;
        var n = 0.0;
        for (var j = 0; j < k; j++) {
            for (var i = 0; i < k; i++) {
                let q = ps + (vec2<f32>(f32(i), f32(j)) + 0.5) / f32(k) * pps;
                if (q.x >= 0.0 && q.y >= 0.0 && q.x < swh.x && q.y < swh.y) {
                    acc += textureLoad(small, vec2<i32>(floor(q)), u.frame, 0).x;
                    n += 1.0;
                }
            }
        }
        if (n == 0.0) { discard; }
        v = acc / n;
    } else if (max(u.pps, u.ppsy) <= 1.0) {
        let q = (pos.xy - u.origin) * pp;
        if (q.x < 0.0 || q.y < 0.0 || q.x >= wh.x || q.y >= wh.y) { discard; }
        if (u.interp == 1u) {
            let c = clamp(q - vec2<f32>(0.5, 0.5), vec2<f32>(0.0, 0.0), wh - vec2<f32>(1.0, 1.0));
            let a = vec2<i32>(floor(c));
            let b = min(a + vec2<i32>(1, 1), vec2<i32>(wh) - vec2<i32>(1, 1));
            let f = c - floor(c);
            let top = mix(px(a), px(vec2<i32>(b.x, a.y)), f.x);
            let bot = mix(px(vec2<i32>(a.x, b.y)), px(b), f.x);
            v = mix(top, bot, f.y);
        } else {
            v = px(vec2<i32>(floor(q)));
        }
    } else {
        let kx = i32(clamp(ceil(u.pps), 1.0, f32(u.kmax)));
        let ky = i32(clamp(ceil(u.ppsy), 1.0, f32(u.kmax)));
        var acc = 0.0;
        var n = 0.0;
        for (var j = 0; j < ky; j++) {
            for (var i = 0; i < kx; i++) {
                let q = p0 + (vec2<f32>(f32(i), f32(j)) + 0.5) / vec2<f32>(f32(kx), f32(ky)) * pp;
                if (q.x >= 0.0 && q.y >= 0.0 && q.x < wh.x && q.y < wh.y) {
                    acc += px(vec2<i32>(floor(q)));
                    n += 1.0;
                }
            }
        }
        if (n == 0.0) { discard; }
        v = acc / n;
    }
    if (u.mode == 1u) {
        // Diverging: zero is always the middle entry of the map. See `diverging_index`.
        let s = clamp(v / max(u.hi, 1e-30), -1.0, 1.0);
        let m = sign(s) * pow(abs(s), u.gamma);
        let d = textureLoad(lut, vec2<i32>(i32(round((m + 1.0) * 255.0)), i32(u.cmap)), 0);
        return vec4<f32>(d.rgb, 1.0);
    }
    if (u.mode == 2u) {
        v = log(max(v, 1e-30)) / 2.302585093;
    }
    // `hi` below `lo` inverts the map.
    let span = u.hi - u.lo;
    let d = select(min(span, -1e-30), max(span, 1e-30), span >= 0.0);
    var t = clamp((v - u.lo) / d, 0.0, 1.0);
    t = pow(t, u.gamma);
    let c = textureLoad(lut, vec2<i32>(i32(t * 255.0 + 0.5), i32(u.cmap)), 0);
    return vec4<f32>(c.rgb, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms {
    pub origin: [f32; 2],
    pub pps: f32,
    pub lo: f32,
    pub hi: f32,
    pub gamma: f32,
    pub cmap: u32,
    pub w: u32,
    pub h: u32,
    pub ts: u32,
    pub ntx: u32,
    pub frame: u32,
    pub ntiles: u32,
    pub sf: u32,
    pub sw: u32,
    pub sh: u32,
    pub smooth: u32,
    /// Most samples across a screen pixel when zoomed out.
    pub kmax: u32,
    /// Image pixels per physical screen pixel, down. Differs from `pps` only on stretched plots.
    pub ppsy: f32,
    pub mode: u32,
}

/// Plain colour mapping between `lo` and `hi`.
pub const MODE_PLAIN: u32 = 0;
/// Diverging about zero, with `hi` as the limit either side.
pub const MODE_DIVERGING: u32 = 1;
/// As plain, on log10 of the value.
pub const MODE_LOG: u32 = 2;

/// Places for pictures drawn in one frame, each with its own drawing numbers.
pub const SLOTS: usize = 6;

/// An image's name on the GPU: its file and channel, and for a 4D-STEM file's image the version
/// of its detector, so a new one is copied instead of the old one being drawn. The same as
/// (key, channel) for every ordinary image.
pub fn gpu_id(l: &Loaded) -> (u64, usize) {
    (l.key ^ l.version.wrapping_mul(0x9E37_79B9_7F4A_7C15), l.channel)
}

/// Which entry of the 511-entry diverging map a value gets. The shader does the same sum. Zero is
/// always entry 255, the exact middle.
#[cfg(test)]
pub fn diverging_index(v: f32, limit: f32, gamma: f32) -> usize {
    let s = (v / limit.max(1e-30)).clamp(-1.0, 1.0);
    let m = s.signum() * s.abs().powf(gamma);
    let m = if s == 0.0 { 0.0 } else { m };
    ((m + 1.0) * 255.0).round() as usize
}

/// When an image was first drawn: (key, channel, time, ms its GPU copy took).
pub type Uploaded = Arc<Mutex<Option<(u64, usize, Instant, f64)>>>;

/// An image on the GPU, ready to draw.
pub struct GpuImage {
    bind: wgpu::BindGroup,
    _tex: wgpu::Texture,
    _small: Option<wgpu::Texture>,
    /// How long its copy has taken, in ms (the bits of an f64).
    upload_ms: AtomicU64,
    /// Frames of the image when it was copied (a series grows from 1 to all frames).
    pub nframes: usize,
    /// How many of them the texture holds.
    held: u32,
    /// All of it has been copied. A long series is drawn while its later frames still arrive.
    complete: AtomicBool,
}

impl GpuImage {
    fn upload_ms(&self) -> f64 {
        f64::from_bits(self.upload_ms.load(Ordering::Relaxed))
    }
}

/// Images on the GPU, keyed by (file key, channel).
pub type GpuCache = Arc<Mutex<HashMap<(u64, usize), Arc<GpuImage>>>>;

/// One band of rows of one texture layer still to copy.
struct Band {
    small: bool,
    layer: u32,
    /// Byte offset of the band's first pixel in the source, and the source's row length.
    src: usize,
    stride: usize,
    y: u32,
    w: u32,
    rows: u32,
}

/// An image being copied to the GPU a few MB per frame.
struct Build {
    l: Arc<Loaded>,
    /// What gets drawn: usable as soon as the first frame has been copied.
    g: Arc<GpuImage>,
    tex: wgpu::Texture,
    small: Option<wgpu::Texture>,
    bands: std::collections::VecDeque<Band>,
    ms: f64,
    /// Texture layers per frame, frames going to the GPU, and the bytes of one frame.
    ntiles: u32,
    nf: u32,
    frame_bytes: usize,
}

impl Build {
    fn total_bytes(&self) -> usize {
        self.frame_bytes * self.nf as usize
    }

    fn frames_done(&self) -> u32 {
        frames_copied(self.bands.front().map(|b| (b.small, b.layer)), self.ntiles, self.nf)
    }

    fn shows(&self, id: (u64, usize), nframes: usize) -> bool {
        gpu_id(&self.l) == id && self.l.nframes == nframes
    }
}

/// Frames completely copied, from the next band still to do. Frames are copied in order, and any
/// shrunk copies come after all of them.
fn frames_copied(next: Option<(bool, u32)>, ntiles: u32, nf: u32) -> u32 {
    match next {
        Some((false, layer)) => layer / ntiles.max(1),
        _ => nf,
    }
}

/// An image waited for is copied in one go if it is small, or a single frame with no shrunk
/// copy. A longer series gets its first frame now and the rest a slice per screen refresh; a very
/// large single image (`shrunk`) its shrunk copy now, which is what shows while it fits the
/// window, and the rest in slices: copied whole, a 16k image held the window for 0.15-0.4 s.
fn copy_at_once(nframes: usize, bytes: usize, shrunk: bool) -> bool {
    bytes <= AT_ONCE_BYTES || (nframes <= 1 && !shrunk)
}

/// The frame that can be drawn when `f` is wanted, while a series is still being copied.
fn drawable_frame(copying: Option<((u64, usize), u32)>, id: (u64, usize), f: usize) -> usize {
    match copying {
        Some((c, done)) if c == id => f.min((done as usize).saturating_sub(1)),
        _ => f,
    }
}

/// All GPU work happens on the window's own thread, inside its frame: copies made from other
/// threads were measured to stall drawing (up to 140 ms). The loading threads only offer
/// images; each frame copies at most a few MB of them, and the image someone is waiting for
/// is copied at once.
#[derive(Clone)]
pub struct Gpu {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    ubuf: wgpu::Buffer,
    lut_view: wgpu::TextureView,
    /// 1 x 1 stand-in for images without a shrunk copy.
    no_small: wgpu::TextureView,
    pub max_side: u32,
    pub max_layers: u32,
    pub cache: GpuCache,
    /// Images read ahead, waiting to be copied.
    ready: Arc<Mutex<std::collections::VecDeque<Arc<Loaded>>>>,
    /// Copies still waiting: the window should keep drawing frames until they are done.
    pub busy: Arc<std::sync::atomic::AtomicBool>,
    /// Images still wanted; a part-way copy of anything else is abandoned.
    wanted: Arc<Mutex<HashSet<(u64, usize)>>>,
    /// Distance between the drawing numbers of one place and the next.
    uniform_step: u32,
    /// The series on screen while it is still being copied, and how many frames have arrived.
    copying: Arc<Mutex<Option<((u64, usize), u32)>>>,
    /// Most bytes of one image on the GPU. Lowered if the card runs out of memory.
    max_bytes: Arc<AtomicU64>,
    /// The card has refused something since the last change of image.
    pub refused: Arc<AtomicBool>,
}

/// Width of the colour-map texture: room for the 511-entry diverging map.
const LUT_WIDTH: u32 = fsb_engine::GPU_WIDTH;
/// Bytes of read-ahead copied per frame.
const FRAME_BUDGET: usize = 16 << 20;
/// Most bytes per frame for a series on screen, and the time they may take.
const SHOWN_BUDGET: usize = 512 << 20;
const SHOWN_SECONDS: f64 = 0.006;
const READ_AHEAD_SECONDS: f64 = 0.002;
/// Bytes copied between checks of the clock.
const COPY_STEP: usize = 4 << 20;
/// A series up to this size is copied in one go.
const AT_ONCE_BYTES: usize = 64 << 20;
/// Most bytes of one image on the GPU, unless the card runs out sooner.
const MAX_IMAGE_BYTES: u64 = 2 << 30;

/// How an image is laid out on the GPU: tile size, tiles across and down, and how many of its
/// frames fit (array layers and the limit on bytes).
fn layout(w: u32, h: u32, nframes: usize, max_side: u32, max_layers: u32, max_bytes: u64) -> (u32, u32, u32, u32) {
    let ts = if w <= max_side && h <= max_side { w.max(h).max(1) } else { 4096.min(max_side) };
    let (ntx, nty) = (w.div_ceil(ts).max(1), h.div_ceil(ts).max(1));
    let layer_bytes = (w.min(ts) as u64) * (h.min(ts) as u64) * 4;
    let by_layers = max_layers / (ntx * nty);
    let by_bytes = (max_bytes / (layer_bytes * (ntx * nty) as u64).max(1)).min(u32::MAX as u64) as u32;
    let nf = (nframes.min(u32::MAX as usize) as u32).min(by_layers).min(by_bytes).max(1);
    (ts, ntx, nty, nf)
}

impl Gpu {
    /// How an image is laid out on the GPU: tile size, tiles across and down, and how many of
    /// its frames fit.
    pub fn tiling(&self, w: usize, h: usize, nframes: usize) -> (u32, u32, u32, u32) {
        layout(w as u32, h as u32, nframes, self.max_side, self.max_layers, self.max_bytes.load(Ordering::Relaxed))
    }

    /// How many frames of this image the GPU holds.
    pub fn frames_held(&self, l: &Loaded) -> usize {
        self.tiling(l.meta.w, l.meta.h, l.nframes).3 as usize
    }

    /// A single texture of this size is within the card's limit.
    pub fn fits(&self, w: usize, h: usize) -> bool {
        w as u64 <= self.max_side as u64 && h as u64 <= self.max_side as u64
    }

    /// Whether the shrunk copy of this image goes to the GPU (and so can be drawn from).
    pub fn small_ok(&self, l: &Loaded) -> bool {
        let (sw, sh) = l.small_wh;
        sw > 0 && (sw as u32) <= self.max_side && (sh as u32) <= self.max_side && (l.nframes as u32) <= self.max_layers
    }

    /// Called on a loading thread when an image has been read.
    pub fn offer(&self, l: &Arc<Loaded>) {
        self.wanted.lock().unwrap().insert(gpu_id(&l));
        self.ready.lock().unwrap().push_back(l.clone());
        self.busy.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// As [`Gpu::offer`], ahead of images read in advance.
    pub fn offer_first(&self, l: &Arc<Loaded>) {
        self.wanted.lock().unwrap().insert(gpu_id(&l));
        self.ready.lock().unwrap().push_front(l.clone());
        self.busy.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Keep only these images on the GPU (and waiting to go there).
    pub fn retain(&self, keep: &HashSet<(u64, usize)>) {
        *self.wanted.lock().unwrap() = keep.clone();
        self.cache.lock().unwrap().retain(|k, _| keep.contains(k));
        self.ready.lock().unwrap().retain(|l| keep.contains(&gpu_id(&l)));
    }

    /// Drop every channel of this file from the GPU and from the copies waiting to go there.
    #[cfg(feature = "dev")]
    pub fn forget(&self, key: u64) {
        self.wanted.lock().unwrap().retain(|k| k.0 != key);
        self.cache.lock().unwrap().retain(|k, _| k.0 != key);
        self.ready.lock().unwrap().retain(|l| l.key != key);
    }

    /// Whether this image has finished copying to the GPU.
    pub fn on_gpu(&self, id: (u64, usize)) -> bool {
        self.cache.lock().unwrap().contains_key(&id)
    }

    pub fn has_ready(&self) -> bool {
        !self.ready.lock().unwrap().is_empty()
    }

    /// The frame on screen when `f` is wanted: an earlier one if `f` hasn't reached the GPU yet.
    pub fn drawn_frame(&self, id: (u64, usize), f: usize) -> usize {
        drawable_frame(*self.copying.lock().unwrap(), id, f)
    }

    fn texture(&self, label: &str, w: u32, h: u32, layers: u32) -> wgpu::Texture {
        self.dev.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    /// One set of drawing numbers, at an offset chosen when drawing.
    fn uniform_binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.ubuf, offset: 0, size: wgpu::BufferSize::new(std::mem::size_of::<Uniforms>() as u64) })
    }

    /// Where the drawing numbers of a place are: images first, then the previews over them.
    fn uniform_offset(&self, slot: usize, preview: bool) -> u32 {
        (slot + if preview { SLOTS } else { 0 }) as u32 * self.uniform_step
    }

    /// Make the textures for an image and list the copies to do. Images bigger than the GPU's
    /// texture limit are split into tiles; each tile of each frame is one texture layer.
    fn start(&self, l: Arc<Loaded>) -> Build {
        let (w, h) = (l.meta.w.max(1), l.meta.h.max(1));
        let (ts, ntx, nty, mut nf) = self.tiling(w, h, l.nframes);
        let (sw, sh) = (l.small_wh.0 as u32, l.small_wh.1 as u32);
        let with_small = self.small_ok(&l);
        // If the card hasn't the memory, keep fewer frames on it. The rest are drawn one at a time.
        let (tex, small) = loop {
            let scope = self.dev.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let tex = self.texture("image", (w as u32).min(ts), (h as u32).min(ts), nf * ntx * nty);
            let small = with_small.then(|| self.texture("image, shrunk", sw, sh, nf));
            let failed = pollster::block_on(scope.pop()).is_some();
            if failed {
                self.refused.store(true, Ordering::Relaxed);
            }
            if !failed || nf <= 1 {
                break (tex, small);
            }
            nf = (nf / 2).max(1);
            let frame = (w.min(ts as usize) * h.min(ts as usize) * 4) as u64 * (ntx * nty) as u64;
            self.max_bytes.store(nf as u64 * frame, Ordering::Relaxed);
        };
        let mut bands = std::collections::VecDeque::new();
        let mut add = |small: bool, layer: u32, src: usize, stride: usize, rw: u32, rh: u32| {
            let band = ((4u32 << 20) / (rw * 4)).max(1);
            let mut y = 0;
            while y < rh {
                let rows = band.min(rh - y);
                bands.push_back(Band { small, layer, src: src + y as usize * stride, stride, y, w: rw, rows });
                y += rows;
            }
        };
        // A single very large image: its shrunk copy first (`copy_at_once`).
        let small_first = nf == 1 && small.is_some();
        if small_first {
            add(true, 0, 0, sw as usize * 4, sw, sh);
        }
        for f in 0..nf as usize {
            for ty in 0..nty as usize {
                for tx in 0..ntx as usize {
                    let layer = (f * (ntx * nty) as usize + ty * ntx as usize + tx) as u32;
                    let (x0, y0) = (tx * ts as usize, ty * ts as usize);
                    let rw = (w - x0).min(ts as usize) as u32;
                    let rh = (h - y0).min(ts as usize) as u32;
                    add(false, layer, (f * w * h + y0 * w + x0) * 4, w * 4, rw, rh);
                }
            }
        }
        // The shrunk copy of a very large series, one layer per frame.
        if small.is_some() && !small_first {
            for f in 0..nf as usize {
                add(true, f as u32, f * (sw * sh) as usize * 4, sw as usize * 4, sw, sh);
            }
        }
        let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let small_view = small.as_ref().map(|s| s.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }));
        let bind = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("image"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.lut_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(small_view.as_ref().unwrap_or(&self.no_small)) },
            ],
        });
        let g = Arc::new(GpuImage { bind, _tex: tex.clone(), _small: small.clone(), upload_ms: AtomicU64::new(0), nframes: l.nframes, held: nf, complete: AtomicBool::new(false) });
        Build { l, g, tex, small, bands, ms: 0.0, ntiles: ntx * nty, nf, frame_bytes: w * h * 4 }
    }

    /// Copy up to `budget` bytes of a build; returns the bytes copied.
    fn advance(&self, b: &mut Build, budget: usize) -> usize {
        let t = Instant::now();
        let mut done = 0;
        while done < budget {
            let Some(s) = b.bands.pop_front() else { break };
            let (src, tex): (&[u8], &wgpu::Texture) =
                if s.small { (bytemuck::cast_slice(b.l.small.as_slice()), b.small.as_ref().unwrap()) } else { (bytemuck::cast_slice(b.l.data.as_slice()), &b.tex) };
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: s.y, z: s.layer }, aspect: wgpu::TextureAspect::All },
                &src[s.src..],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(s.stride as u32), rows_per_image: None },
                wgpu::Extent3d { width: s.w, height: s.rows, depth_or_array_layers: 1 },
            );
            done += (s.w * s.rows * 4) as usize;
        }
        b.ms += t.elapsed().as_secs_f64() * 1e3;
        done
    }

    /// All copies done: make it drawable and keep it.
    fn finish(&self, b: Build) -> Arc<GpuImage> {
        b.g.upload_ms.store(b.ms.to_bits(), Ordering::Relaxed);
        b.g.complete.store(true, Ordering::Relaxed);
        self.cache.lock().unwrap().insert(gpu_id(&b.l), b.g.clone());
        b.g
    }
}

pub struct Resources {
    pipeline: wgpu::RenderPipeline,
    gpu: Gpu,
    /// What each place on screen is drawing.
    current: [Option<((u64, usize), Arc<GpuImage>)>; SLOTS],
    uploaded: Uploaded,
    building: Option<Build>,
    preview: [Option<PreviewTex>; SLOTS],
}

/// The texture holding the latest preview; reused while its size stays the same.
struct PreviewTex {
    tex: wgpu::Texture,
    bind: wgpu::BindGroup,
    w: u32,
    h: u32,
    version: u64,
}

/// Set up the GPU side once, at start.
pub fn init(rs: &egui_wgpu::RenderState, uploaded: Uploaded) -> Gpu {
    let dev = &rs.device;
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("image"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let tex_entry = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension, multisampled: false },
        count: None,
    };
    let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("image"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Uniforms>() as u64) },
                count: None,
            },
            tex_entry(1, wgpu::TextureViewDimension::D2Array),
            tex_entry(2, wgpu::TextureViewDimension::D2),
            tex_entry(3, wgpu::TextureViewDimension::D2Array),
        ],
    });
    let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("image"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
    let pipeline = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("image"),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: rs.target_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    });
    // Drawing numbers for every place, images and their previews.
    let uniform_step = (std::mem::size_of::<Uniforms>() as u32).next_multiple_of(dev.limits().min_uniform_buffer_offset_alignment);
    let ubuf = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("image uniforms"),
        size: uniform_step as u64 * 2 * SLOTS as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Colour maps: each map forwards and reversed, one row each.
    let lut = fsb_engine::Colormap::gpu_table();
    let size = wgpu::Extent3d { width: LUT_WIDTH, height: fsb_engine::Colormap::gpu_rows(), depth_or_array_layers: 1 };
    let lut_tex = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("colour maps"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    rs.queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &lut_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &lut,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(LUT_WIDTH * 4), rows_per_image: None },
        size,
    );
    let no_small = dev
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("no shrunk copy"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    // Without a handler, anything the card refuses ends the program.
    let refused = Arc::new(AtomicBool::new(false));
    let flag = refused.clone();
    dev.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
        eprintln!("Graphics card error: {e}");
        flag.store(true, Ordering::Relaxed);
    }));
    let gpu = Gpu {
        max_bytes: Arc::new(AtomicU64::new(MAX_IMAGE_BYTES)),
        refused,
        wanted: Arc::new(Mutex::new(HashSet::new())),
        copying: Arc::new(Mutex::new(None)),
        uniform_step,
        dev: rs.device.clone(),
        no_small,
        queue: rs.queue.clone(),
        bgl,
        ubuf,
        lut_view: lut_tex.create_view(&Default::default()),
        max_side: dev.limits().max_texture_dimension_2d,
        max_layers: dev.limits().max_texture_array_layers,
        cache: Arc::new(Mutex::new(HashMap::new())),
        ready: Arc::new(Mutex::new(std::collections::VecDeque::new())),
        busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    rs.renderer.write().callback_resources.insert(Resources { pipeline, gpu: gpu.clone(), current: Default::default(), uploaded, building: None, preview: Default::default() });
    gpu
}

/// A quick result drawn over the image until the full-resolution one is ready.
pub struct Overlay {
    pub w: usize,
    pub h: usize,
    pub data: fsb_engine::layers::PlaneData,
    /// Changes whenever the pixels do.
    pub version: u64,
    pub u: Uniforms,
}

/// One picture to draw in a rectangle of the window.
pub struct Paint {
    /// Which place on screen this is. Each picture drawn in a frame has its own.
    pub slot: usize,
    pub image: Arc<Loaded>,
    pub u: Uniforms,
    pub overlay: Option<Overlay>,
    /// The file's image, the one being waited for: this picture's draw also times the switch and
    /// moves read-ahead copies along.
    pub primary: bool,
    /// `image` is not what this pane should show: draw only the overlay, if there is one.
    pub hide_base: bool,
}

impl Paint {
    /// The GPU copy of this image, made now if it isn't there yet.
    fn on_gpu(&self, r: &mut Resources, id: (u64, usize), nframes: usize) -> Arc<GpuImage> {
        if let Some(g) = r.gpu.cache.lock().unwrap().get(&id).filter(|g| g.nframes == nframes) {
            return g.clone();
        }
        // Someone is waiting for this one (it may already be part-way through).
        let (mut b, other) = match r.building.take() {
            Some(b) if b.shows(id, nframes) => (b, None),
            other => (r.gpu.start(self.image.clone()), other),
        };
        let shrunk = b.small.is_some();
        let now = match (copy_at_once(nframes, b.total_bytes(), shrunk), nframes <= 1) {
            (true, _) => usize::MAX,
            (false, true) => b.l.small.len() * 4,
            (false, false) => b.frame_bytes,
        };
        r.gpu.advance(&mut b, now);
        if b.bands.is_empty() {
            // An older copy of this same image must not replace it when it finishes.
            r.building = other.filter(|o| gpu_id(&o.l) != id);
            r.gpu.finish(b)
        } else {
            // The rest follows below, a slice per refresh. Read-ahead that was under way goes
            // back in the queue.
            if let Some(o) = other.filter(|o| gpu_id(&o.l) != id) {
                r.gpu.ready.lock().unwrap().push_front(o.l);
            }
            b.g.upload_ms.store(b.ms.to_bits(), Ordering::Relaxed);
            let g = b.g.clone();
            r.building = Some(b);
            g
        }
    }

}

/// Read-ahead: a few MB per frame, never more than about 2 ms. A series on screen (`id`) gets
/// more, so that it arrives quickly while the window keeps responding.
fn read_ahead(r: &mut Resources, id: (u64, usize), nframes: usize) {
    // A part-way copy of an image no longer wanted is abandoned.
    if r.building.as_ref().is_some_and(|b| gpu_id(&b.l) != id && !r.gpu.wanted.lock().unwrap().contains(&gpu_id(&b.l))) {
        r.building = None;
    }
    let t = Instant::now();
    let mut budget = if r.building.as_ref().is_some_and(|b| b.shows(id, nframes)) { SHOWN_BUDGET } else { FRAME_BUDGET };
    loop {
        let limit = if r.building.as_ref().is_some_and(|b| b.shows(id, nframes)) { SHOWN_SECONDS } else { READ_AHEAD_SECONDS };
        if budget == 0 || t.elapsed().as_secs_f64() >= limit {
            break;
        }
        if r.building.is_none() {
            let next = r.gpu.ready.lock().unwrap().pop_front();
            let Some(l) = next else { break };
            let have = r.gpu.cache.lock().unwrap().get(&gpu_id(&l)).is_some_and(|g| g.nframes >= l.nframes);
            if !have {
                r.building = Some(r.gpu.start(l));
            }
            continue;
        }
        let b = r.building.as_mut().unwrap();
        budget = budget.saturating_sub(r.gpu.advance(b, budget.min(COPY_STEP)));
        if b.bands.is_empty() {
            let b = r.building.take().unwrap();
            r.gpu.finish(b);
        }
    }
    r.gpu.busy.store(r.building.is_some() || r.gpu.has_ready(), Ordering::Relaxed);
}

/// Moves the copies waiting for the GPU along in a frame that draws no main image: the FFT or
/// Bragg's view in the main area, or an unreadable file selected. Otherwise only the main image's
/// drawing moves them, and a new FFT or filter result shown elsewhere would wait for ever, with
/// the window redrawing all the while. Draws nothing.
pub struct Pump;

impl egui_wgpu::CallbackTrait for Pump {
    fn prepare(&self, _dev: &wgpu::Device, _queue: &wgpu::Queue, _sd: &egui_wgpu::ScreenDescriptor, _enc: &mut wgpu::CommandEncoder, res: &mut egui_wgpu::CallbackResources) -> Vec<wgpu::CommandBuffer> {
        let r: &mut Resources = res.get_mut().unwrap();
        read_ahead(r, (u64::MAX, usize::MAX), 0);
        Vec::new()
    }

    fn paint(&self, _info: eframe::egui::PaintCallbackInfo, _rp: &mut wgpu::RenderPass<'static>, _res: &egui_wgpu::CallbackResources) {}
}

impl egui_wgpu::CallbackTrait for Paint {
    fn prepare(
        &self,
        _dev: &wgpu::Device,
        queue: &wgpu::Queue,
        _sd: &egui_wgpu::ScreenDescriptor,
        _enc: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let r: &mut Resources = res.get_mut().unwrap();
        let id = gpu_id(&self.image);
        let nframes = self.image.nframes;
        let being_copied = r.building.as_ref().is_some_and(|b| b.shows(id, nframes));
        let stale = r.current[self.slot].as_ref().is_none_or(|c| c.0 != id || c.1.nframes != nframes || !(being_copied || c.1.complete.load(Ordering::Relaxed)));
        if stale {
            let g = self.on_gpu(r, id, nframes);
            #[cfg(feature = "dev")]
            if g.complete.load(Ordering::Relaxed) {
                crate::dev::trace::image_drawn(id.0);
            }
            if self.primary {
                *r.uploaded.lock().unwrap() = Some((id.0, id.1, Instant::now(), g.upload_ms()));
            }
            r.current[self.slot] = Some((id, g));
        }
        if let Some(o) = &self.overlay {
            let (w, h) = (o.w as u32, o.h as u32);
            if r.preview[self.slot].as_ref().is_none_or(|p| p.w != w || p.h != h) {
                let tex = r.gpu.texture("preview", w, h, 1);
                let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
                let bind = r.gpu.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("preview"),
                    layout: &r.gpu.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: r.gpu.uniform_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&r.gpu.lut_view) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&r.gpu.no_small) },
                    ],
                });
                r.preview[self.slot] = Some(PreviewTex { tex, bind, w, h, version: u64::MAX });
            }
            let p = r.preview[self.slot].as_mut().unwrap();
            if p.version != o.version {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &p.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    bytemuck::cast_slice(&o.data[..]),
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
                p.version = o.version;
                #[cfg(feature = "dev")]
                crate::dev::trace::preview_drawn(o.version);
            }
            queue.write_buffer(&r.gpu.ubuf, r.gpu.uniform_offset(self.slot, true) as u64, bytemuck::bytes_of(&o.u));
        }
        let mut u = self.u;
        if let Some(c) = &r.current[self.slot] {
            u.frame = u.frame.min(c.1.held.saturating_sub(1));
        }
        if self.primary {
            read_ahead(r, id, nframes);
            // While a series is arriving, draw the nearest frame that is there. Its shrunk copy,
            // if it has one, comes last.
            let shown = r.current[self.slot].as_ref();
            let building = r.building.as_ref().filter(|b| b.shows(id, nframes) && shown.is_some_and(|c| Arc::ptr_eq(&c.1, &b.g)));
            let copying = building.map(|b| (id, b.frames_done()));
            // A single very large image's shrunk copy goes first: drawn from while the rest comes.
            let small_there = building.is_some_and(|b| b.small.is_some() && !b.bands.iter().any(|x| x.small));
            *r.gpu.copying.lock().unwrap() = copying;
            if copying.is_some() {
                u.frame = drawable_frame(copying, id, u.frame as usize) as u32;
                if !small_there {
                    u.sf = 0;
                }
            }
        }
        queue.write_buffer(&r.gpu.ubuf, r.gpu.uniform_offset(self.slot, false) as u64, bytemuck::bytes_of(&u));
        Vec::new()
    }

    fn paint(&self, _info: eframe::egui::PaintCallbackInfo, rp: &mut wgpu::RenderPass<'static>, res: &egui_wgpu::CallbackResources) {
        let r: &Resources = res.get().unwrap();
        if let Some((id, g)) = &r.current[self.slot] {
            if *id == gpu_id(&self.image) {
                rp.set_pipeline(&r.pipeline);
                if !self.hide_base {
                    rp.set_bind_group(0, &g.bind, &[r.gpu.uniform_offset(self.slot, false)]);
                    rp.draw(0..3, 0..1);
                }
                if let (Some(_), Some(p)) = (&self.overlay, &r.preview[self.slot]) {
                    rp.set_bind_group(0, &p.bind, &[r.gpu.uniform_offset(self.slot, true)]);
                    rp.draw(0..3, 0..1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_is_the_exact_middle_of_the_diverging_map() {
        assert_eq!(fsb_engine::Colormap::ICEBURN.len(), 511);
        for gamma in [0.3, 0.5, 1.0, 2.0] {
            assert_eq!(diverging_index(0.0, 3.0, gamma), 255);
            // Equal and opposite values land equally far either side.
            for v in [0.01, 0.4, 1.7, 3.0, 9.0] {
                assert_eq!(255 - diverging_index(-v, 3.0, gamma) as i32, diverging_index(v, 3.0, gamma) as i32 - 255);
            }
            assert_eq!(diverging_index(3.0, 3.0, gamma), 510);
            assert_eq!(diverging_index(-3.0, 3.0, gamma), 0);
        }
    }

    #[test]
    fn frames_that_fit_follow_the_card_s_limits() {
        let gb2 = MAX_IMAGE_BYTES;
        // The real layer limit holds a series the default of 256 would have cut off.
        assert_eq!(layout(256, 256, 300, 8192, 2048, gb2).3, 300);
        assert_eq!(layout(256, 256, 300, 8192, 256, gb2).3, 256);
        // 2 GB is 512 frames of 1024 x 1024.
        assert_eq!(layout(1024, 1024, 600, 8192, 2048, gb2).3, 512);
        // Tiles share the layers: 9000 px is 3 x 3 tiles.
        let (ts, ntx, nty, nf) = layout(9000, 9000, 100, 8192, 256, u64::MAX);
        assert_eq!((ts, ntx, nty, nf), (4096, 3, 3, 28));
        // Always at least one frame.
        assert_eq!(layout(4096, 4096, 10, 8192, 2048, 1).3, 1);
    }

    #[test]
    fn long_series_are_copied_in_slices() {
        // A single frame is always copied at once, however large.
        assert!(copy_at_once(1, 4 << 30, false));
        assert!(copy_at_once(8, AT_ONCE_BYTES, false));
        assert!(!copy_at_once(8, AT_ONCE_BYTES + 1, false));
        // A single very large image with a shrunk copy: that first, the rest in slices.
        assert!(!copy_at_once(1, 1 << 30, true));
        assert!(copy_at_once(1, AT_ONCE_BYTES, true));
    }

    #[test]
    fn frames_count_as_copied_only_when_whole() {
        // 4 tiles per frame, 10 frames.
        assert_eq!(frames_copied(Some((false, 0)), 4, 10), 0);
        assert_eq!(frames_copied(Some((false, 3)), 4, 10), 0);
        assert_eq!(frames_copied(Some((false, 4)), 4, 10), 1);
        assert_eq!(frames_copied(Some((false, 39)), 4, 10), 9);
        // Only the shrunk copies are left, or nothing.
        assert_eq!(frames_copied(Some((true, 0)), 4, 10), 10);
        assert_eq!(frames_copied(None, 4, 10), 10);
    }

    #[test]
    fn a_frame_not_there_yet_shows_the_latest_that_is() {
        let (a, b) = ((1, 0), (2, 0));
        assert_eq!(drawable_frame(None, a, 50), 50);
        assert_eq!(drawable_frame(Some((a, 10)), a, 5), 5);
        assert_eq!(drawable_frame(Some((a, 10)), a, 10), 9);
        assert_eq!(drawable_frame(Some((a, 10)), a, 50), 9);
        // Another image being copied changes nothing here.
        assert_eq!(drawable_frame(Some((b, 10)), a, 50), 50);
    }
}
