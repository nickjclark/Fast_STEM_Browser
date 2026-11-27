//! Is a filter faster on the GPU or the CPU? Runs a Gaussian blur and an FFT forward + inverse
//! on a 4096 x 4096 image both ways, including the copies to and from the GPU that a result
//! needs in order to feed the next layer, the contrast statistics and the pixel readout.
//!   cargo run --release -p browse_app --example gpu_compare -- out.json

use std::time::Instant;

use browse_core::layers::{Stop, dsp, spectral};
use eframe::egui_wgpu::wgpu;
use wgpu::util::DeviceExt;

const N: u32 = 4096;

const GAUSS: &str = r#"
struct P { w: u32, h: u32, r: u32, axis: u32, k: array<vec4<f32>, 8> };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
fn mirror(i: i32, n: i32) -> i32 {
    var m = i % (2 * n);
    if (m < 0) { m += 2 * n; }
    if (m < n) { return m; }
    return 2 * n - 1 - m;
}
fn at(x: i32, y: i32) -> f32 { return src[u32(mirror(y, i32(p.h))) * p.w + u32(mirror(x, i32(p.w)))]; }
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    if (id.x >= p.w || id.y >= p.h) { return; }
    var s = p.k[0].x * at(x, y);
    for (var j = 1; j <= i32(p.r); j++) {
        let c = p.k[j / 4][j % 4];
        if (p.axis == 0u) { s += c * (at(x - j, y) + at(x + j, y)); }
        else { s += c * (at(x, y - j) + at(x, y + j)); }
    }
    dst[id.y * p.w + id.x] = s;
}
"#;

const FFT: &str = r#"
struct P { n: u32, ns: u32, axis: u32, sign: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;
fn idx(line: u32, i: u32) -> u32 { if (p.axis == 0u) { return line * p.n + i; } return i * p.n + line; }
// One radix-2 Stockham pass over every line.
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    let line = id.y;
    if (j >= p.n / 2u || line >= p.n) { return; }
    let ang = p.sign * 3.14159265358979 * f32(j % p.ns) / f32(p.ns);
    let w = vec2<f32>(cos(ang), sin(ang));
    let a = src[idx(line, j)];
    let t = src[idx(line, j + p.n / 2u)];
    let b = vec2<f32>(w.x * t.x - w.y * t.y, w.x * t.y + w.y * t.x);
    let d = (j / p.ns) * p.ns * 2u + (j % p.ns);
    dst[idx(line, d)] = a + b;
    dst[idx(line, d + p.ns)] = a - b;
}
"#;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct G {
    dev: wgpu::Device,
    q: wgpu::Queue,
}

impl G {
    fn wait(&self) {
        let _ = self.dev.poll(wgpu::PollType::wait_indefinitely());
    }
    fn storage(&self, bytes: u64) -> wgpu::Buffer {
        self.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })
    }
    fn pipeline(&self, code: &str) -> wgpu::ComputePipeline {
        let m = self.dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(code.into()) });
        self.dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &m, entry_point: Some("main"), compilation_options: Default::default(), cache: None })
    }
    fn bind(&self, pl: &wgpu::ComputePipeline, u: &wgpu::Buffer, a: &wgpu::Buffer, b: &wgpu::Buffer) -> wgpu::BindGroup {
        self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pl.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
            ],
        })
    }
    /// Copy a buffer back to the CPU.
    fn read(&self, b: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
        let r = self.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = self.dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(b, 0, &r, 0, bytes);
        self.q.submit([e.finish()]);
        r.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.wait();
        let v = r.slice(..).get_mapped_range().expect("mapped").to_vec();
        r.unmap();
        v
    }
}

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "gpu_compare.json".into());
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("adapter");
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
    limits.max_buffer_size = adapter.limits().max_buffer_size;
    let (dev, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: limits, ..Default::default() })).expect("device");
    println!("GPU: {:?}", adapter.get_info().name);
    let g = G { dev, q };
    let n = N as usize;
    // A noisy lattice, so that nothing is trivially compressible or constant.
    let img: Vec<f32> = (0..n * n).map(|i| { let (x, y) = ((i % n) as f32, (i / n) as f32); 1000.0 + 300.0 * (x * 0.31).sin() * (y * 0.27).cos() + ((i as u32).wrapping_mul(2654435761) >> 22) as f32 * 0.1 }).collect();
    let bytes = (n * n * 4) as u64;
    let (a, b) = (g.storage(bytes), g.storage(bytes));

    // Transfers alone: what any GPU filter pays before doing any work.
    let (mut up, mut down) = (vec![], vec![]);
    for _ in 0..5 {
        let t = Instant::now();
        g.q.write_buffer(&a, 0, bytemuck::cast_slice(&img));
        g.q.submit([]);
        g.wait();
        up.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        std::hint::black_box(g.read(&a, bytes));
        down.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let (up, down) = (median(up), median(down));
    println!("copy to GPU {up:.1} ms, copy back {down:.1} ms, together {:.1} ms", up + down);

    // Gaussian, sigma 2 and 8.
    let pl = g.pipeline(GAUSS);
    let mut res = serde_json::Map::new();
    let st = Stop::never();
    for sigma in [2.0f64, 7.0] {
        let half = dsp::gaussian_half(sigma);
        let r = half.len() - 1;
        let mut k = [[0f32; 4]; 8];
        for (j, v) in half.iter().enumerate().take(32) {
            k[j / 4][j % 4] = *v as f32;
        }
        let params = |axis: u32| -> Vec<u8> {
            let mut u: Vec<u8> = Vec::new();
            for v in [N, N, r as u32, axis] {
                u.extend_from_slice(&v.to_le_bytes());
            }
            u.extend_from_slice(bytemuck::cast_slice(&k));
            u
        };
        let u0 = g.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &params(0), usage: wgpu::BufferUsages::UNIFORM });
        let u1 = g.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &params(1), usage: wgpu::BufferUsages::UNIFORM });
        let (b0, b1) = (g.bind(&pl, &u0, &a, &b), g.bind(&pl, &u1, &b, &a));
        let mut gpu = vec![];
        for _ in 0..5 {
            g.q.write_buffer(&a, 0, bytemuck::cast_slice(&img));
            g.q.submit([]);
            g.wait();
            let t = Instant::now();
            let mut e = g.dev.create_command_encoder(&Default::default());
            for bg in [&b0, &b1] {
                let mut c = e.begin_compute_pass(&Default::default());
                c.set_pipeline(&pl);
                c.set_bind_group(0, bg, &[]);
                c.dispatch_workgroups(N.div_ceil(64), N, 1);
            }
            g.q.submit([e.finish()]);
            g.wait();
            gpu.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let gpu = median(gpu);
        let cpu = median((0..5).map(|_| { let t = Instant::now(); std::hint::black_box(dsp::gaussian(&img, n, n, sigma, &st).unwrap()); t.elapsed().as_secs_f64() * 1e3 }).collect());
        println!("Gaussian sigma {sigma}: GPU work {gpu:.1} ms, with copies {:.1} ms; CPU {cpu:.1} ms", gpu + up + down);
        res.insert(format!("gaussian_sigma_{sigma}"), serde_json::json!({"gpu_work_ms": gpu, "gpu_with_copies_ms": gpu + up + down, "cpu_ms": cpu}));
    }

    // FFT forward + inverse of a complex image.
    let pl = g.pipeline(FFT);
    let cbytes = bytes * 2;
    let (ca, cb) = (g.storage(cbytes), g.storage(cbytes));
    let complex: Vec<[f32; 2]> = img.iter().map(|v| [*v, 0.0]).collect();
    let logn = N.trailing_zeros();
    let mut groups = vec![];
    let mut buffers = vec![];
    let mut pass = 0;
    for sign in [-1.0f32, 1.0] {
        for axis in 0..2u32 {
            for p in 0..logn {
                let mut u: Vec<u8> = Vec::new();
                for v in [N, 1u32 << p, axis] {
                    u.extend_from_slice(&v.to_le_bytes());
                }
                u.extend_from_slice(&sign.to_le_bytes());
                let ub = g.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &u, usage: wgpu::BufferUsages::UNIFORM });
                let bg = if pass % 2 == 0 { g.bind(&pl, &ub, &ca, &cb) } else { g.bind(&pl, &ub, &cb, &ca) };
                buffers.push(ub);
                groups.push(bg);
                pass += 1;
            }
        }
    }
    // `--load SECONDS`: keep the GPU busy with full-size FFTs, to see what that does to a window
    // being drawn at the same time.
    if let Some(secs) = std::env::args().position(|x| x == "--load").and_then(|i| std::env::args().nth(i + 1)).and_then(|v| v.parse::<f64>().ok()) {
        g.q.write_buffer(&ca, 0, bytemuck::cast_slice(&complex));
        let t = Instant::now();
        let mut jobs = 0;
        while t.elapsed().as_secs_f64() < secs {
            let mut e = g.dev.create_command_encoder(&Default::default());
            for bg in &groups {
                let mut c = e.begin_compute_pass(&Default::default());
                c.set_pipeline(&pl);
                c.set_bind_group(0, bg, &[]);
                c.dispatch_workgroups((N / 2).div_ceil(64), N, 1);
            }
            g.q.submit([e.finish()]);
            g.wait();
            jobs += 1;
        }
        println!("{jobs} full-size FFT jobs in {secs} s");
        return;
    }
    let mut gpu = vec![];
    for _ in 0..5 {
        g.q.write_buffer(&ca, 0, bytemuck::cast_slice(&complex));
        g.q.submit([]);
        g.wait();
        let t = Instant::now();
        let mut e = g.dev.create_command_encoder(&Default::default());
        for bg in &groups {
            let mut c = e.begin_compute_pass(&Default::default());
            c.set_pipeline(&pl);
            c.set_bind_group(0, bg, &[]);
            c.dispatch_workgroups((N / 2).div_ceil(64), N, 1);
        }
        g.q.submit([e.finish()]);
        g.wait();
        gpu.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let gpu = median(gpu);
    // The result is an even number of passes away, so it is back in the first buffer.
    let back = g.read(&ca, cbytes);
    let got: &[[f32; 2]] = bytemuck::cast_slice(&back);
    let scale = (n * n) as f32;
    let err = got.iter().zip(&img).map(|(c, v)| (c[0] / scale - v).abs()).fold(0f32, f32::max);
    println!("(GPU FFT there and back: largest error {err:.3} on values around 1000)");
    let cpu = median((0..5).map(|_| {
        let t = Instant::now();
        let s = spectral::rfft2(&img, n, n, &st).unwrap();
        std::hint::black_box(spectral::irfft2(s, n, n, &st).unwrap());
        t.elapsed().as_secs_f64() * 1e3
    }).collect());
    println!("FFT forward + inverse: GPU work {gpu:.1} ms, with copies {:.1} ms; CPU {cpu:.1} ms", gpu + up + down);
    res.insert("fft_forward_inverse".into(), serde_json::json!({"gpu_work_ms": gpu, "gpu_with_copies_ms": gpu + up + down, "cpu_ms": cpu, "gpu_roundtrip_max_error": err}));
    res.insert("copy_to_gpu_ms".into(), up.into());
    res.insert("copy_back_ms".into(), down.into());
    res.insert("gpu".into(), adapter.get_info().name.into());
    std::fs::write(out, serde_json::to_string_pretty(&serde_json::Value::Object(res)).unwrap()).unwrap();
}
