//! Large matrix products on the graphics card, for PCA and NMF of 4D-STEM data.
//!
//! The matrix is tall (scan positions) and wide (pattern pixels), column-major, of 8-bit,
//! 16-bit or 32-bit float values packed into 32-bit words, a column padded to whole words. The
//! buffers every product needs are made first; then the matrix goes on the card in pieces of
//! whole columns until the card says it is full (or a budget, if one is given), and pieces
//! come off again to leave the card room to work. So a large card holds the whole matrix and a
//! small one holds what it can. The rest waits in transfer buffers in main memory, which the
//! card copies across itself for each product, at the full speed of its link, as far as a
//! second budget for main memory allows (they are a second copy of the data); beyond that,
//! pieces are made again from the data for each product, which is slower but takes no memory.
//! A card that shares main memory (Apple silicon, built-in graphics) counts what it holds
//! against that budget too. Errors from the card are caught and returned,
//! never left to stop the program. The two products, A x (positions x l) and
//! A^T y (pixels x l) with l up to `MOST_L`, are compute shaders:
//!
//! - A x: each thread takes one scan position and one group of columns and adds them up; a
//!   second shader sums the groups. Reads down each column are next to each other across
//!   threads; x comes through workgroup memory a tile at a time.
//! - A^T y: a workgroup takes 64 columns and one stretch of their rows. It reads a tile of
//!   each column's words into workgroup memory, a run of each column read together, with y's
//!   rows for them, so the 64 columns share each read of y; then each thread goes down its own
//!   column there. A second shader sums the stretches. The same shader gives (A o A)^T y, every
//!   value squared.
//!
//! Each shader is compiled for 8, 16, 24 and 32 columns of x or y (the next up is used, padded
//! with zeros), so its running sums stay in registers.
//!
//! Data that comes a row at a time (a 4D scan's frames) is sent a block of rows at a time
//! instead (`Matrix::from_rows`), each column's values then kept in blocks of `BLOCK_WORDS`; only
//! the columns that fit are kept, and the caller does the rest.
//!
//! Everything else (QR, eigen-solves, the NMF updates on compressed data) is small and stays
//! on the processor.

use std::sync::Arc;

use wgpu::util::DeviceExt;

/// The most columns of x or y a product takes.
pub const MOST_L: usize = 32;
/// The largest piece of the matrix in one buffer.
const PIECE_BYTES: u64 = 1 << 30;
/// Test switch: smaller pieces for [`Matrix::from_rows`], so a small matrix is split as a large
/// one is on a small card.
static ROW_PIECE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(PIECE_BYTES);

pub fn set_piece_bytes(bytes: u64) {
    ROW_PIECE_BYTES.store(bytes.clamp(4, PIECE_BYTES), std::sync::atomic::Ordering::Relaxed);
}
/// Columns summed by one thread in A x, before the groups are added.
const GROUP_COLS: u32 = 1024;
/// Rows each thread takes in A x, sharing each value of x it reads; and columns in A^T y.
const RUN: usize = 4;
const RUN_T: usize = 1;
/// The widths of x and y the shaders are compiled for.
const WIDTHS: [usize; 4] = [8, 16, 24, 32];
/// Workgroups wanted at least for A^T y, to keep the card busy; its rows are split until there
/// are this many.
const BUSY: usize = 2048;
/// A matrix sent a block of rows at a time ([`Matrix::from_rows`]) keeps this many words of each
/// column together (128 bytes, what a group of the card's threads reads at once), a block of
/// every column of a piece before the next.
const BLOCK_WORDS: usize = 32;

/// A value type of the matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    U8,
    U16,
    F32,
}

impl Elem {
    fn per_word(self) -> usize {
        match self {
            Elem::U8 => 4,
            Elem::U16 => 2,
            Elem::F32 => 1,
        }
    }
    /// Bytes a value.
    pub fn bytes(self) -> usize {
        4 / self.per_word()
    }
    fn code(self) -> u32 {
        match self {
            Elem::U8 => 0,
            Elem::U16 => 1,
            Elem::F32 => 2,
        }
    }
}

/// The graphics card, ready for products.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// The shaders for each of `WIDTHS`.
    kernels: Vec<Kernels>,
    layout: wgpu::BindGroupLayout,
    /// The adapter's name, for showing.
    pub name: String,
    /// The card shares main memory, so what it holds takes main memory too.
    pub shared_memory: bool,
    /// An error from the card not caught where it happened, kept for the next check.
    error: Arc<std::sync::Mutex<Option<String>>>,
}

/// The shaders for one width of x and y.
struct Kernels {
    mul: wgpu::ComputePipeline,
    sum: wgpu::ComputePipeline,
    mul_t: wgpu::ComputePipeline,
    sum_t: wgpu::ComputePipeline,
}

/// The shaders, for `Q` x 4 columns of x and y: `__DECL__`, `__ADD__` and `__OUT__` stand for
/// the running sums' declarations, the sums, and writing them out (made by `shader`).
const SHADER: &str = r#"
const Q: u32 = __Q__u;
// Rows each thread takes in A x (one word of 8-bit values).
const R: u32 = __R__u;
// x's columns in workgroup memory at once (A x): 16 KB.
const TILE: u32 = 256u / Q;

struct Params {
    n: u32,         // rows (scan positions)
    wpc: u32,       // words per column
    ncols: u32,     // columns in this piece
    bw: u32,        // words of a column kept together: wpc (all of it), or BW (in blocks)
    elem: u32,      // 0 u8, 1 u16, 2 f32
    group: u32,     // columns per group (A x); rows per stretch (A^T y)
    groups: u32,    // groups in this piece (A x); stretches (A^T y)
    col0: u32,      // this piece's first column
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> a: array<u32>;
@group(0) @binding(2) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> total: array<vec4<f32>>;

var<workgroup> tile: array<vec4<f32>, 256>;

// Word rw of column col: each column whole, one after another; or in blocks of rows, a block of
// every column of the piece (BW words each) before the next block.
const BW: u32 = __BW__u;
fn word(col: u32, rw: u32) -> u32 {
    if (P.bw == P.wpc) { return col * P.wpc + rw; }
    return (rw / BW) * (P.ncols * BW) + col * BW + rw % BW;
}

// A x for one piece: thread (row, group) sums the group's columns. v is x's rows for this
// piece, row-major (column j, c) at j * Q + c. o is groups x n x Q.
@compute @workgroup_size(64)
fn mul(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let r = id.x * R;
    let g = wg.y;
    let live = r < P.n;
    __DECL__
    let j0 = g * P.group;
    let j1 = min(j0 + P.group, P.ncols);
    for (var t0 = j0; t0 < j1; t0 += TILE) {
        let cols = min(TILE, j1 - t0);
        for (var k = t; k < cols * Q; k += 64u) { tile[k] = v[(P.col0 + t0) * Q + k]; }
        workgroupBarrier();
        if (live) {
            for (var jj = 0u; jj < cols; jj++) {
                let col = t0 + jj;
                var x0 = 0.0;
                var x1 = 0.0;
                var x2 = 0.0;
                var x3 = 0.0;
                if (P.elem == 0u) {
                    let w = a[word(col, r / 4u)];
                    if (w == 0u) { continue; }
                    x0 = f32(w & 0xffu);
                    x1 = f32((w >> 8u) & 0xffu);
                    x2 = f32((w >> 16u) & 0xffu);
                    x3 = f32(w >> 24u);
                } else if (P.elem == 1u) {
                    let w = a[word(col, r / 2u)];
                    let w2 = a[word(col, r / 2u + 1u)];
                    x0 = f32(w & 0xffffu);
                    x1 = f32(w >> 16u);
                    x2 = f32(w2 & 0xffffu);
                    x3 = f32(w2 >> 16u);
                } else {
                    x0 = bitcast<f32>(a[word(col, r)]);
                    x1 = bitcast<f32>(a[word(col, r + 1u)]);
                    x2 = bitcast<f32>(a[word(col, r + 2u)]);
                    x3 = bitcast<f32>(a[word(col, r + 3u)]);
                }
                if (__ANY__) {
                    let b = jj * Q;
                    __ADD__
                }
            }
        }
        workgroupBarrier();
    }
    __OUT_MUL__
}

// The groups of A x added into the running total (n x Q).
@compute @workgroup_size(64)
fn sum(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x + id.y * 65535u * 64u;
    let size = P.n * Q;
    if (k >= size) { return; }
    var s = vec4<f32>();
    for (var g = 0u; g < P.groups; g++) { s += o[g * size + k]; }
    total[k] += s;
}

// A^T y for one piece: thread t of workgroup (g, s) takes column g * 64 + t over stretch s of
// the column's words (P.group words each). The workgroup reads its 64 columns' words a tile of TW
// words at a time into workgroup memory, each run of a column's words read together, and y's
// rows for them; then each thread goes down its own column there. Elem codes from 8 up are the
// same values squared: (A o A)^T y. v is y, row-major (row i, c) at i * Q + c. o is stretches x
// columns x Q.
const TW: u32 = 16u;
var<workgroup> atile: array<u32, 1088>;
var<workgroup> ytile: array<vec4<f32>, 512>;

@compute @workgroup_size(64)
fn mul_t(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let j = wg.x * 64u + t;
    let s = wg.y;
    let e = P.elem & 7u;
    let sq = P.elem >= 8u;
    let ppw = select(select(1u, 2u, e == 1u), 4u, e == 0u);
    let words = (P.n + ppw - 1u) / ppw;
    __DECL_T__
    let w0 = s * P.group;
    let w1 = min(w0 + P.group, words);
    for (var t0 = w0; t0 < w1; t0 += TW) {
        for (var k = t; k < 64u * TW; k += 64u) {
            let c = k / TW;
            let w = k % TW;
            let col = wg.x * 64u + c;
            var wd = 0u;
            if (col < P.ncols && t0 + w < w1) { wd = a[word(col, t0 + w)]; }
            atile[c * (TW + 1u) + w] = wd;
        }
        for (var k = t; k < TW * ppw * Q; k += 64u) {
            let r = t0 * ppw + k / Q;
            var yv = vec4<f32>();
            if (r < P.n) { yv = v[r * Q + k % Q]; }
            ytile[k] = yv;
        }
        workgroupBarrier();
        if (j < P.ncols) {
            let nw = min(TW, w1 - t0);
            for (var w = 0u; w < nw; w++) {
                let wd = atile[t * (TW + 1u) + w];
                if (wd == 0u) { continue; }
                if (e == 0u) {
                    for (var q = 0u; q < 4u; q++) {
                        var x0 = f32((wd >> (8u * q)) & 0xffu);
                        if (sq) { x0 = x0 * x0; }
                        let b = (w * 4u + q) * Q;
                        __ADD_T__
                    }
                } else if (e == 1u) {
                    for (var q = 0u; q < 2u; q++) {
                        var x0 = f32((wd >> (16u * q)) & 0xffffu);
                        if (sq) { x0 = x0 * x0; }
                        let b = (w * 2u + q) * Q;
                        __ADD_T__
                    }
                } else {
                    var x0 = bitcast<f32>(wd);
                    if (sq) { x0 = x0 * x0; }
                    let b = w * Q;
                    __ADD_T__
                }
            }
        }
        workgroupBarrier();
    }
    __OUT_MUL_T__
}

// The stretches of A^T y added up into the result (pixels x Q), the piece's columns from col0.
@compute @workgroup_size(64)
fn sum_t(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x + id.y * 65535u * 64u;
    let size = P.ncols * Q;
    if (k >= size) { return; }
    var s = vec4<f32>();
    for (var g = 0u; g < P.groups; g++) { s += o[g * size + k]; }
    total[P.col0 * Q + k] = s;
}
"#;

/// The shaders' text for `width` columns of x and y, the running sums written out one by one so
/// they stay in registers.
fn shader(width: usize) -> String {
    let q = width / 4;
    let lines = |v: Vec<String>| v.join("\n    ");
    let decl = |run: usize| lines((0..run).flat_map(|k| (0..q).map(move |i| format!("var acc{k}_{i} = vec4<f32>();"))).collect());
    let add = |run: usize| lines((0..q).map(|i| format!("let y{i} = tile[b + {i}u];")).chain((0..run).flat_map(|k| (0..q).map(move |i| format!("acc{k}_{i} += x{k} * y{i};")))).collect());
    let any = |run: usize| (0..run).map(|k| format!("x{k} != 0.0")).collect::<Vec<_>>().join(" || ");
    let per = |run: usize, f: &dyn Fn(usize) -> String| lines((0..run).map(f).collect());
    let out = |k: usize| (0..q).map(|i| format!("o[b + {i}u] = acc{k}_{i};")).collect::<String>();
    SHADER
        .replace("__BW__", &BLOCK_WORDS.to_string())
        .replace("__Q__", &q.to_string())
        .replace("__R__", &RUN.to_string())
        .replace("__DECL_T__", &decl(RUN_T))
        .replace("__DECL__", &decl(RUN))
        .replace("__ADD_T__", &lines((0..q).map(|i| format!("let y{i} = ytile[b + {i}u];")).chain((0..q).map(|i| format!("acc0_{i} += x0 * y{i};"))).collect()))
        .replace("__ADD__", &add(RUN))
        .replace("__ANY__", &any(RUN))
        .replace("__OUT_MUL_T__", &per(RUN_T, &|k| format!("if (j + {k}u < P.ncols) {{ let b = (s * P.ncols + j + {k}u) * Q; {} }}", out(k))))
        .replace("__OUT_MUL__", &per(RUN, &|k| format!("if (r + {k}u < P.n) {{ let b = (g * P.n + r + {k}u) * Q; {} }}", out(k))))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    wpc: u32,
    ncols: u32,
    bw: u32,
    elem: u32,
    group: u32,
    groups: u32,
    col0: u32,
}

impl Gpu {
    /// The fastest graphics card there is, or why there is none.
    pub fn new() -> Result<Arc<Gpu>, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).map_err(|e| format!("no graphics card for computing: {e}"))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err("only a software graphics device".into());
        }
        let al = adapter.limits();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: al.max_storage_buffer_binding_size.min(PIECE_BYTES * 2),
            max_buffer_size: al.max_buffer_size,
            max_compute_workgroups_per_dimension: al.max_compute_workgroups_per_dimension,
            ..wgpu::Limits::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("4D compute"), required_limits: limits, ..Default::default() })).map_err(|e| format!("can't use the graphics card: {e}"))?;
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("products"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("products"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let kernels = WIDTHS
            .iter()
            .map(|w| {
                let source = shader(*w);
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("products"), source: wgpu::ShaderSource::Wgsl(source.into()) });
                let pipe = |name: &str| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(name),
                        layout: Some(&pl),
                        module: &module,
                        entry_point: Some(name),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                };
                Kernels { mul: pipe("mul"), sum: pipe("sum"), mul_t: pipe("mul_t"), sum_t: pipe("sum_t") }
            })
            .collect();
        // The card's errors are kept and returned by `check`, instead of stopping the program.
        let error = Arc::new(std::sync::Mutex::new(None));
        let e2 = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            if let Ok(mut slot) = e2.lock() {
                slot.get_or_insert_with(|| e.to_string());
            }
        }));
        let shared_memory = info.device_type == wgpu::DeviceType::IntegratedGpu;
        Ok(Arc::new(Gpu { device, queue, kernels, layout, name: info.name, shared_memory, error }))
    }

    /// An error the card has had since the last check.
    fn check(&self) -> Result<(), String> {
        match self.error.lock().ok().and_then(|mut e| e.take()) {
            Some(e) => Err(format!("graphics card: {e}")),
            None => Ok(()),
        }
    }

    /// A buffer of `size` bytes, or `None` if the card hasn't room.
    fn try_storage(&self, label: &str, size: u64) -> Option<wgpu::Buffer> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let b = self.storage(label, size);
        pollster::block_on(scope.pop()).is_none().then_some(b)
    }

    fn storage(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })
    }

    /// Speeds of sending `bytes` to the card, in bytes a second, for timing runs: the queue's
    /// own write of data already made; writing into a mapped transfer buffer and copying it
    /// across; and the copy across alone (the link's speed).
    pub fn send_speed(&self, bytes: usize) -> Result<Vec<(&'static str, f64)>, String> {
        let size = bytes as u64;
        let dst = self.try_storage("speed", size).ok_or("no room on the card")?;
        let src: Vec<u8> = (0..bytes).map(|i| i as u8).collect();
        let wait = || self.device.poll(wgpu::PollType::wait_indefinitely()).map(|_| ()).map_err(|e| format!("graphics card: {e}"));
        let mut out = Vec::new();
        let t = std::time::Instant::now();
        self.queue.write_buffer(&dst, 0, &src);
        self.queue.submit([]);
        wait()?;
        out.push(("queue write", size as f64 / t.elapsed().as_secs_f64()));
        let st = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("speed"), size, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true });
        st.get_mapped_range_mut(..).map_err(|e| format!("{e:?}"))?.slice(..).copy_from_slice(&src);
        st.unmap();
        for _ in 0..2 {
            let t = std::time::Instant::now();
            let (tx, rx) = std::sync::mpsc::channel();
            st.map_async(wgpu::MapMode::Write, .., move |r| {
                let _ = tx.send(r);
            });
            wait()?;
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e}"))?;
            st.get_mapped_range_mut(..).map_err(|e| format!("{e:?}"))?.slice(..).copy_from_slice(&src);
            st.unmap();
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&st, 0, &dst, 0, size);
            self.queue.submit([enc.finish()]);
            wait()?;
            out.push(("mapped buffer written, then copied", size as f64 / t.elapsed().as_secs_f64()));
        }
        for _ in 0..2 {
            let t = std::time::Instant::now();
            let (tx, rx) = std::sync::mpsc::channel();
            st.map_async(wgpu::MapMode::Write, .., move |r| {
                let _ = tx.send(r);
            });
            wait()?;
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e}"))?;
            let t1 = std::time::Instant::now();
            {
                let mut view = st.get_mapped_range_mut(..).map_err(|e| format!("{e:?}"))?;
                write_on_every_core(view.slice(..), &src);
            }
            let w = t1.elapsed().as_secs_f64();
            st.unmap();
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&st, 0, &dst, 0, size);
            self.queue.submit([enc.finish()]);
            wait()?;
            out.push(("mapped buffer written on every core, then copied", size as f64 / t.elapsed().as_secs_f64()));
            out.push(("  of which the writing", size as f64 / w));
        }
        for _ in 0..2 {
            let t = std::time::Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&st, 0, &dst, 0, size);
            self.queue.submit([enc.finish()]);
            wait()?;
            out.push(("copy across alone", size as f64 / t.elapsed().as_secs_f64()));
        }
        self.check()?;
        Ok(out)
    }

    /// A buffer's contents read back.
    fn read(&self, buf: &wgpu::Buffer, len: usize) -> Result<Vec<f32>, String> {
        let size = (len * 4).max(4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("read back"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("graphics card: {e}"))?;
        self.check()?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("graphics card: {e}"))?;
        let view = staging.get_mapped_range(..).map_err(|e| format!("graphics card: {e:?}"))?;
        let out = bytemuck::cast_slice::<u8, f32>(&view)[..len].to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }
}

/// A piece of the matrix: whole columns, on the card, kept here to send across, or (neither)
/// made again from the data for each product.
struct Piece {
    col0: usize,
    ncols: usize,
    on_card: Option<wgpu::Buffer>,
    /// In main memory, in a transfer buffer the card copies from.
    here: Option<wgpu::Buffer>,
}

/// The type of the function that writes a column's values: `fill(j, bytes)`.
pub type Fill<'a> = &'a (dyn Fn(usize, &mut [u8]) + Sync);

/// Columns `col0` to `col0 + ncols`, each `wpc` words, written by `fill` straight into `to`
/// (memory the card copies from), on every core. Each column is made in a buffer of its own and
/// copied in whole: that memory is for writing only.
fn fill_into(to: wgpu::WriteOnly<'_, [u8]>, fill: Fill, col0: usize, ncols: usize, wpc: usize) {
    /// One core's share of `to`. A write-only view of bytes is as safe to send to another thread
    /// as `&mut [u8]`; wgpu doesn't say so only because the view's type is unsized.
    struct Share<'a>(wgpu::WriteOnly<'a, [u8]>);
    // SAFETY: as for `&mut [u8]`, which is `Send`: the view is the only way to its bytes.
    unsafe impl Send for Share<'_> {}
    let col_bytes = wpc * 4;
    let chunk = ncols.div_ceil(rayon::current_num_threads()).max(1);
    let mut shares = Vec::new();
    let mut rest = to;
    for c0 in (0..ncols).step_by(chunk) {
        let k = chunk.min(ncols - c0);
        let (a, b) = rest.split_at(k * col_bytes);
        shares.push((c0, k, Share(a)));
        rest = b;
    }
    std::thread::scope(|s| {
        for (c0, k, share) in shares {
            s.spawn(move || {
                let mut share = share;
                let mut col = vec![0u8; col_bytes];
                for c in 0..k {
                    col.fill(0);
                    fill(col0 + c0 + c, &mut col);
                    share.0.slice(c * col_bytes..(c + 1) * col_bytes).copy_from_slice(&col);
                }
            });
        }
    });
}

/// `src` copied into `to` (memory the card copies from), a stretch on each core.
fn write_on_every_core(to: wgpu::WriteOnly<'_, [u8]>, src: &[u8]) {
    struct Share<'a>(wgpu::WriteOnly<'a, [u8]>);
    // SAFETY: as for `&mut [u8]`, which is `Send`: the view is the only way to its bytes.
    unsafe impl Send for Share<'_> {}
    let chunk = src.len().div_ceil(rayon::current_num_threads()).max(1);
    let mut rest = to;
    std::thread::scope(|s| {
        for c in src.chunks(chunk) {
            let (a, b) = rest.split_at(c.len());
            rest = b;
            let a = Share(a);
            s.spawn(move || {
                let mut a = a;
                a.0.copy_from_slice(c);
            });
        }
    });
}

/// A matrix ready for products on the card.
pub struct Matrix {
    gpu: Arc<Gpu>,
    n: usize,
    p: usize,
    elem: Elem,
    wpc: usize,
    /// Words of a column kept together: `wpc` (columns whole) or `BLOCK_WORDS` (in blocks).
    bw: usize,
    pieces: Vec<Piece>,
    /// A buffer the size of the largest piece, for pieces sent across.
    spare: Option<wgpu::Buffer>,
    /// The products' buffers, made before the matrix so they always have room on the card (made
    /// later, the card may keep them in main memory, read across its link): A x's groups and
    /// running total, A^T y's result, and x and y.
    partial: wgpu::Buffer,
    total: wgpu::Buffer,
    out: wgpu::Buffer,
    x: wgpu::Buffer,
    y: wgpu::Buffer,
}

impl Matrix {
    /// A matrix of `n` rows and `p` columns of `elem` values; `fill(j, bytes)` writes column j's
    /// values (little-endian) into `bytes`, which is already zero. As many pieces as fit in
    /// `budget` bytes go on the card, and as many of the rest as fit in `host` bytes are kept in
    /// main memory; the products need `fill` again for any left over. `done` hears the fraction
    /// written so far.
    #[allow(clippy::too_many_arguments)]
    pub fn new(gpu: &Arc<Gpu>, n: usize, p: usize, elem: Elem, budget: u64, host: u64, fill: Fill, done: &dyn Fn(f64)) -> Result<Matrix, String> {
        gpu.check()?;
        let wpc = n.div_ceil(elem.per_word());
        let col_bytes = (wpc * 4) as u64;
        let per_piece = ((PIECE_BYTES / col_bytes.max(1)) as usize).max(1).min(p.max(1));
        let whole = col_bytes * p as u64;
        // The working buffers first.
        let groups = per_piece.div_ceil(GROUP_COLS as usize);
        let want = |label: &str, size: u64| gpu.try_storage(label, size).ok_or_else(|| "the graphics card hasn't room for the products".to_string());
        let stretches = stretches(per_piece, n.div_ceil(elem.per_word())).0;
        let partial = want("groups", (groups * n).max(stretches * per_piece) as u64 * (MOST_L * 4) as u64)?;
        let total = want("total", (n * MOST_L * 4) as u64)?;
        let out = want("out", (p * MOST_L * 4) as u64)?;
        let x = want("x", (p * MOST_L * 4) as u64)?;
        let y = want("y", (n * MOST_L * 4) as u64)?;
        let spare = if whole > budget.min(PIECE_BYTES * 4) { Some(want("spare piece", (per_piece * wpc * 4) as u64)?) } else { None };
        let spans: Vec<(usize, usize)> = (0..p).step_by(per_piece).map(|c0| (c0, per_piece.min(p - c0))).collect();
        let size_of = |ncols: usize| (ncols * wpc * 4) as u64;
        let (on_card, _, mut host_used) = card_pieces(gpu, &spans, &size_of, budget, host);
        // Then every piece written: the card's a stretch of columns at a time into one of two
        // sending buffers, which the card copies from while the next stretch goes into the other;
        // the next ones into transfer buffers while main memory allows; the rest are made again
        // for each product. The queue's own writes (a new sending buffer for each piece, its
        // memory touched for the first time) went at 4 GB/s, against 30 GB/s this way (RTX 5090).
        let mut pieces = Vec::new();
        let stage_cols = ((STAGE_SEND / col_bytes.max(1)) as usize).clamp(1, per_piece);
        let stages: Vec<wgpu::Buffer> = if on_card.is_empty() {
            Vec::new()
        } else {
            let k = if p > stage_cols { 2 } else { 1 };
            (0..k).map(|_| gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("columns to send"), size: stage_cols as u64 * col_bytes, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true })).collect()
        };
        let mut in_flight: Vec<Option<wgpu::SubmissionIndex>> = vec![None; stages.len()];
        let mut turn = 0usize;
        let mut card = on_card.into_iter();
        let whole_size: u64 = spans.iter().map(|s| size_of(s.1)).sum();
        let mut written = 0u64;
        for &(col0, ncols) in &spans {
            let size = size_of(ncols);
            let mut piece = Piece { col0, ncols, on_card: None, here: None };
            if let Some(b) = card.next() {
                for c0 in (col0..col0 + ncols).step_by(stage_cols) {
                    let k = stage_cols.min(col0 + ncols - c0);
                    let si = turn % stages.len();
                    turn += 1;
                    let st = &stages[si];
                    // A sending buffer used before is mapped again once the card has copied from it.
                    if let Some(i) = in_flight[si].take() {
                        map_for_writing(gpu, st, i)?;
                    }
                    let mut view = st.get_mapped_range_mut(..).map_err(|e| format!("graphics card: {e:?}"))?;
                    fill_into(view.slice(..k * wpc * 4), fill, c0, k, wpc);
                    drop(view);
                    st.unmap();
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    enc.copy_buffer_to_buffer(st, 0, &b, ((c0 - col0) * wpc * 4) as u64, (k * wpc * 4) as u64);
                    in_flight[si] = Some(gpu.queue.submit([enc.finish()]));
                    done((written + ((c0 + k - col0) * wpc * 4) as u64) as f64 / whole_size.max(1) as f64);
                }
                piece.on_card = Some(b);
            } else if host_used + size <= host {
                let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                let b = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("piece to send"), size, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true });
                if pollster::block_on(scope.pop()).is_some() {
                    return Err("not enough memory for the matrix".into());
                }
                let mut view = b.get_mapped_range_mut(..).map_err(|e| format!("graphics card: {e:?}"))?;
                fill_into(view.slice(..), fill, col0, ncols, wpc);
                drop(view);
                b.unmap();
                host_used += size;
                piece.here = Some(b);
            }
            pieces.push(piece);
            written += size;
            done(written as f64 / whole_size.max(1) as f64);
        }
        // Pieces kept here need the spare buffer to be sent across in.
        let spare = match spare {
            Some(s) => Some(s),
            None if pieces.iter().any(|pc| pc.on_card.is_none()) => Some(want("spare piece", (per_piece * wpc * 4) as u64)?),
            None => None,
        };
        gpu.queue.submit([]);
        for i in in_flight.into_iter().flatten() {
            gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).map_err(|e| format!("graphics card: {e}"))?;
        }
        gpu.check()?;
        Ok(Matrix { gpu: gpu.clone(), n, p, elem, wpc, bw: wpc, pieces, spare, partial, total, out, x, y })
    }

    /// A matrix of `n` rows and up to `p` columns sent a block of rows at a time, for data that
    /// comes a row at a time (a 4D scan's frames, unpacked as they are read): only as many
    /// columns as fit on the card (`budget`) and in main memory to send across (`host`), from the
    /// first; see [`Matrix::cols`]. `rows(i0, i1, c, bytes)` writes rows i0..i1 of the first `c`
    /// columns into `bytes`, row after row, each value little-endian; an error ends it. Every core
    /// takes blocks of rows, and each block is written into every piece as it is made, so the
    /// data is read once. `done` hears the fraction written so far.
    #[allow(clippy::too_many_arguments)]
    pub fn from_rows(gpu: &Arc<Gpu>, n: usize, p: usize, elem: Elem, budget: u64, host: u64, rows: Rows, done: &dyn Fn(f64)) -> Result<Matrix, String> {
        gpu.check()?;
        let (es, bw) = (elem.bytes(), BLOCK_WORDS);
        let brows = bw * elem.per_word();
        let blocks = n.div_ceil(brows).max(1);
        let wpc = blocks * bw;
        let col_bytes = (wpc * 4) as u64;
        let piece = ROW_PIECE_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        let per_piece = ((piece / col_bytes.max(1)) as usize).max(1).min(p.max(1));
        let groups = per_piece.div_ceil(GROUP_COLS as usize);
        let want = |label: &str, size: u64| gpu.try_storage(label, size).ok_or_else(|| "the graphics card hasn't room for the products".to_string());
        let stretches = stretches(per_piece, n.div_ceil(elem.per_word())).0;
        let partial = want("groups", (groups * n).max(stretches * per_piece) as u64 * (MOST_L * 4) as u64)?;
        let total = want("total", (n * MOST_L * 4) as u64)?;
        let out = want("out", (p * MOST_L * 4) as u64)?;
        let x = want("x", (p * MOST_L * 4) as u64)?;
        let y = want("y", (n * MOST_L * 4) as u64)?;
        let spans: Vec<(usize, usize)> = (0..p).step_by(per_piece).map(|c0| (c0, per_piece.min(p - c0))).collect();
        let size_of = |ncols: usize| (ncols * wpc * 4) as u64;
        let (on_card, _, mut host_used) = card_pieces(gpu, &spans, &size_of, budget, host);
        // Then pieces in main memory to send across, while it allows; the rest are left out.
        let mut here = Vec::new();
        for &(_, ncols) in &spans[on_card.len()..] {
            let size = size_of(ncols);
            if host_used + size > host {
                break;
            }
            let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let b = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("piece to send"), size, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true });
            if pollster::block_on(scope.pop()).is_some() {
                break;
            }
            host_used += size;
            here.push(b);
        }
        let kept = on_card.len() + here.len();
        if kept == 0 {
            return Err("no room for the matrix on the graphics card".into());
        }
        let held = &spans[..kept];
        let c: usize = held.iter().map(|s| s.1).sum();
        // The pieces kept here, each split into its blocks, for the cores to write into.
        struct Share<'a>(wgpu::WriteOnly<'a, [u8]>);
        // SAFETY: as for `&mut [u8]`, which is `Send`: the view is the only way to its bytes.
        unsafe impl Send for Share<'_> {}
        let mut views = Vec::with_capacity(here.len());
        for b in &here {
            views.push(b.get_mapped_range_mut(..).map_err(|e| format!("graphics card: {e:?}"))?);
        }
        let mut per_block: Vec<std::sync::Mutex<Vec<Share>>> = (0..blocks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        for (v, &(_, ncols)) in views.iter_mut().zip(&held[on_card.len()..]) {
            let mut rest = v.slice(..);
            for slot in per_block.iter_mut() {
                let (a, r) = rest.split_at(ncols * bw * 4);
                slot.get_mut().unwrap().push(Share(a));
                rest = r;
            }
        }
        let threads = rayon::current_num_threads().min(blocks).max(1);
        let failed: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let wait = |i: wgpu::SubmissionIndex| gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).map(|_| ()).map_err(|e| format!("graphics card: {e}"));
        // Blocks in waves. The card's part of a wave is written by the cores into one of two
        // sending buffers in main memory, which the card copies from while the next wave goes
        // into the other: the queue's own writes (a copy of each block's pieces made and handed
        // over, one at a time) took most of the time.
        let n_card = on_card.len();
        let block_card: usize = held[..n_card].iter().map(|s| s.1 * bw * 4).sum();
        // Two blocks a core in a wave, so no core waits long for the last ones; fewer when the
        // two sending buffers would take more than a quarter of the main memory allowed (at least
        // `STAGE_BYTES`). Smaller with the test switch's pieces, so a small matrix goes in several.
        let room = (host / 4).max(STAGE_BYTES).min(piece * 2);
        let wave = if block_card > 0 { ((room / 2 / block_card as u64) as usize).clamp(1, threads * 2) } else { threads * 2 };
        let stages: Vec<wgpu::Buffer> = if block_card > 0 {
            (0..blocks.div_ceil(wave).min(2)).map(|_| gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("blocks to send"), size: (wave * block_card) as u64, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true })).collect()
        } else {
            Vec::new()
        };
        let mut in_flight: Vec<Option<wgpu::SubmissionIndex>> = vec![None; stages.len()];
        for (wi, w0) in (0..blocks).step_by(wave).enumerate() {
            let w1 = (w0 + wave).min(blocks);
            let si = wi % stages.len().max(1);
            let stage = stages.get(si);
            // A sending buffer used before is mapped again once the card has copied from it.
            if let (Some(st), Some(i)) = (stage, in_flight.get_mut(si).and_then(|f| f.take())) {
                map_for_writing(gpu, st, i)?;
            }
            let mut sview = match stage {
                Some(st) => Some(st.get_mapped_range_mut(..).map_err(|e| format!("graphics card: {e:?}"))?),
                None => None,
            };
            let mut card_shares: Vec<std::sync::Mutex<Option<Share>>> = Vec::new();
            if let Some(v) = sview.as_mut() {
                let mut rest = v.slice(..);
                for _ in w0..w1 {
                    let (a, r) = rest.split_at(block_card);
                    card_shares.push(std::sync::Mutex::new(Some(Share(a))));
                    rest = r;
                }
            }
            let next = std::sync::atomic::AtomicUsize::new(w0);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let mut buf = vec![0u8; brows * c * es];
                        let mut tile = vec![0u8; per_piece * bw * 4];
                        loop {
                            let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if b >= w1 || failed.lock().unwrap().is_some() {
                                return;
                            }
                            let (i0, i1) = (b * brows, ((b + 1) * brows).min(n));
                            if let Err(e) = rows(i0, i1, c, &mut buf[..(i1 - i0) * c * es]) {
                                failed.lock().unwrap().get_or_insert(e);
                                return;
                            }
                            let mut to_send = card_shares.get(b - w0).and_then(|m| m.lock().unwrap().take());
                            let mut shares = per_block[b].lock().unwrap();
                            let mut shares = shares.iter_mut();
                            let mut at = 0;
                            for (k, &(c0, ncols)) in held.iter().enumerate() {
                                let len = ncols * bw * 4;
                                let t = &mut tile[..len];
                                transpose(&buf, i1 - i0, c, c0, ncols, es, bw * 4, t);
                                if k < n_card {
                                    if let Some(sh) = to_send.as_mut() {
                                        sh.0.slice(at..at + len).copy_from_slice(t);
                                    }
                                    at += len;
                                } else if let Some(sh) = shares.next() {
                                    sh.0.copy_from_slice(t);
                                }
                            }
                        }
                    });
                }
            });
            drop(card_shares);
            drop(sview);
            if let Some(e) = failed.lock().unwrap().take() {
                return Err(e);
            }
            if let Some(st) = stage {
                st.unmap();
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                for b in w0..w1 {
                    let mut at = ((b - w0) * block_card) as u64;
                    for (k, dst) in on_card.iter().enumerate() {
                        let len = (held[k].1 * bw * 4) as u64;
                        enc.copy_buffer_to_buffer(st, at, dst, b as u64 * len, len);
                        at += len;
                    }
                }
                in_flight[si] = Some(gpu.queue.submit([enc.finish()]));
            }
            done(w1 as f64 / blocks as f64);
        }
        for i in in_flight.into_iter().flatten() {
            wait(i)?;
        }
        drop(per_block);
        drop(views);
        let mut card = on_card.into_iter();
        let mut kept_here = here.into_iter();
        let mut pieces = Vec::with_capacity(kept);
        for &(col0, ncols) in held {
            let mut piece = Piece { col0, ncols, on_card: card.next(), here: None };
            if piece.on_card.is_none() {
                let b = kept_here.next().ok_or("a piece of the matrix is missing")?;
                b.unmap();
                piece.here = Some(b);
            }
            pieces.push(piece);
        }
        let spare = if pieces.iter().any(|pc| pc.on_card.is_none()) { Some(want("spare piece", (per_piece * wpc * 4) as u64)?) } else { None };
        gpu.queue.submit([]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("graphics card: {e}"))?;
        gpu.check()?;
        Ok(Matrix { gpu: gpu.clone(), n, p: c, elem, wpc, bw, pieces, spare, partial, total, out, x, y })
    }

    /// The columns the matrix has: all of them, or for [`Matrix::from_rows`] those that fitted.
    pub fn cols(&self) -> usize {
        self.p
    }

    /// Bytes of the matrix on the card, kept here to send across, and made again for each
    /// product.
    pub fn sizes(&self) -> (u64, u64, u64) {
        let size = |pc: &Piece| (pc.ncols * self.wpc * 4) as u64;
        let sum = |f: &dyn Fn(&Piece) -> bool| self.pieces.iter().filter(|pc| f(pc)).map(size).sum();
        (sum(&|pc| pc.on_card.is_some()), sum(&|pc| pc.here.is_some()), sum(&|pc| pc.on_card.is_none() && pc.here.is_none()))
    }

    /// The shaders' parameters for a piece; `squares` for (A o A)^T y.
    fn params(&self, pc: &Piece, group: u32, groups: u32, squares: bool) -> wgpu::Buffer {
        let prm = Params { n: self.n as u32, wpc: self.wpc as u32, ncols: pc.ncols as u32, bw: self.bw as u32, elem: self.elem.code() + if squares { 8 } else { 0 }, group, groups, col0: pc.col0 as u32 };
        self.gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("params"), contents: bytemuck::bytes_of(&prm), usage: wgpu::BufferUsages::UNIFORM })
    }

    /// The piece's buffer on the card: its own, or the spare one, the piece copied into it by
    /// `enc` first (from main memory, or made again by `fill`).
    fn piece_buffer<'a>(&'a self, pc: &'a Piece, enc: &mut wgpu::CommandEncoder, fill: Option<Fill>) -> Result<&'a wgpu::Buffer, String> {
        match (&pc.on_card, &pc.here, &self.spare) {
            (Some(b), _, _) => Ok(b),
            (None, Some(src), Some(spare)) => {
                enc.copy_buffer_to_buffer(src, 0, spare, 0, src.size());
                Ok(spare)
            }
            (None, None, Some(spare)) => {
                let fill = fill.ok_or("the matrix's data is needed again for this product")?;
                // Queued writes happen before the next commands sent, after those sent already.
                let len = wgpu::BufferSize::new((pc.ncols * self.wpc * 4) as u64).ok_or("an empty piece of the matrix")?;
                let mut view = self.gpu.queue.write_buffer_with(spare, 0, len).ok_or("graphics card: no room to send the matrix")?;
                fill_into(view.slice(..), fill, pc.col0, pc.ncols, self.wpc);
                Ok(spare)
            }
            _ => Err("a piece of the matrix is missing".into()),
        }
    }

    /// A x, `x` pixels x l column-major; the result positions x l column-major. `fill` is the
    /// matrix's, for pieces made again for each product.
    pub fn mul(&self, x: &[f32], l: usize, fill: Option<Fill>) -> Result<Vec<f32>, String> {
        if l == 0 || l > MOST_L || x.len() != self.p * l {
            return Err(format!("{l} columns of {} values for a product", x.len()));
        }
        let g = &self.gpu;
        let n = self.n;
        let (ll, k) = width(g, l);
        // x row-major, so a column's values sit together, padded to the shader's width.
        let xr = by_rows(x, self.p, l, ll);
        let (partial, total) = (&self.partial, &self.total);
        g.queue.write_buffer(&self.x, 0, bytemuck::cast_slice(&xr));
        let mut enc = g.device.create_command_encoder(&Default::default());
        enc.clear_buffer(total, 0, None);
        g.queue.submit([enc.finish()]);
        for pc in &self.pieces {
            let groups = pc.ncols.div_ceil(GROUP_COLS as usize) as u32;
            let pb = self.params(pc, GROUP_COLS, groups, false);
            let mut enc = g.device.create_command_encoder(&Default::default());
            let a = self.piece_buffer(pc, &mut enc, fill)?;
            let bind = self.bind(&pb, a, &self.x, partial, total);
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_bind_group(0, &bind, &[]);
                cp.set_pipeline(&k.mul);
                cp.dispatch_workgroups((n as u32).div_ceil(64 * RUN as u32), groups, 1);
                cp.set_pipeline(&k.sum);
                let words = ((n * ll) as u32).div_ceil(64);
                cp.dispatch_workgroups(words.min(65535), words.div_ceil(65535), 1);
            }
            g.queue.submit([enc.finish()]);
        }
        let yr = g.read(total, n * ll)?;
        Ok(by_columns(&yr, n, l, ll))
    }

    /// A^T y, `y` positions x l column-major; the result pixels x l column-major. `fill` as for
    /// [`Matrix::mul`].
    pub fn mul_t(&self, y: &[f32], l: usize, fill: Option<Fill>) -> Result<Vec<f32>, String> {
        self.mul_t_of(y, l, fill, false)
    }

    /// (A o A)^T y: as [`Matrix::mul_t`], every value of the matrix squared.
    pub fn mul_t_squares(&self, y: &[f32], l: usize, fill: Option<Fill>) -> Result<Vec<f32>, String> {
        self.mul_t_of(y, l, fill, true)
    }

    fn mul_t_of(&self, y: &[f32], l: usize, fill: Option<Fill>, squares: bool) -> Result<Vec<f32>, String> {
        if l == 0 || l > MOST_L || y.len() != self.n * l {
            return Err(format!("{l} columns of {} values for a product", y.len()));
        }
        let g = &self.gpu;
        let n = self.n;
        let (ll, k) = width(g, l);
        let yr = by_rows(y, n, l, ll);
        g.queue.write_buffer(&self.y, 0, bytemuck::cast_slice(&yr));
        let (partial, out) = (&self.partial, &self.out);
        for pc in &self.pieces {
            let (count, words) = stretches(pc.ncols, n.div_ceil(self.elem.per_word()));
            let pb = self.params(pc, words as u32, count as u32, squares);
            let mut enc = g.device.create_command_encoder(&Default::default());
            let a = self.piece_buffer(pc, &mut enc, fill)?;
            let bind = self.bind(&pb, a, &self.y, partial, out);
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_bind_group(0, &bind, &[]);
                cp.set_pipeline(&k.mul_t);
                cp.dispatch_workgroups((pc.ncols as u32).div_ceil(64), count as u32, 1);
                cp.set_pipeline(&k.sum_t);
                let words = ((pc.ncols * ll) as u32).div_ceil(64);
                cp.dispatch_workgroups(words.min(65535), words.div_ceil(65535), 1);
            }
            g.queue.submit([enc.finish()]);
        }
        let zr = g.read(out, self.p * ll)?;
        Ok(by_columns(&zr, self.p, l, ll))
    }

    fn bind(&self, prm: &wgpu::Buffer, a: &wgpu::Buffer, v: &wgpu::Buffer, o: &wgpu::Buffer, total: &wgpu::Buffer) -> wgpu::BindGroup {
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("product"),
            layout: &self.gpu.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: prm.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: v.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: o.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: total.as_entire_binding() },
            ],
        })
    }
}

/// The card's pieces for `spans` (first column, columns), made empty first while it has room
/// (and the budgets last), so finding how much fits costs nothing: the buffers, the bytes on the
/// card, and the main memory they take (only on a card that shares it).
fn card_pieces(gpu: &Gpu, spans: &[(usize, usize)], size_of: &dyn Fn(usize) -> u64, budget: u64, host: u64) -> (Vec<wgpu::Buffer>, u64, u64) {
    let shared = gpu.shared_memory;
    let mut on_card: Vec<wgpu::Buffer> = Vec::new();
    let (mut used, mut host_used) = (0u64, 0u64);
    for &(_, ncols) in spans {
        let size = size_of(ncols);
        if used + size > budget || shared && host_used + size > host {
            break;
        }
        let Some(b) = gpu.try_storage("matrix piece", size) else {
            // The card is full: pieces come off again until a quarter of it is free (at least
            // one piece). Filled to the brim, Windows moves some of it out to main memory, and
            // the products slow fourfold.
            let keep = used / 4 * 3;
            while used > keep {
                let Some(b) = on_card.pop() else { break };
                used -= b.size();
                if shared {
                    host_used -= b.size();
                }
            }
            break;
        };
        used += size;
        if shared {
            host_used += size;
        }
        on_card.push(b);
    }
    (on_card, used, host_used)
}

/// Main memory the two sending buffers of [`Matrix::from_rows`] may take at least.
const STAGE_BYTES: u64 = 1 << 30;
/// Each of the two sending buffers of [`Matrix::new`], at most (at least one column).
const STAGE_SEND: u64 = 256 << 20;

/// A sending buffer mapped for writing again, once the card has done submission `i` (its copy
/// from it).
fn map_for_writing(gpu: &Gpu, st: &wgpu::Buffer, i: wgpu::SubmissionIndex) -> Result<(), String> {
    gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).map_err(|e| format!("graphics card: {e}"))?;
    let (tx, rx) = std::sync::mpsc::channel();
    st.map_async(wgpu::MapMode::Write, .., move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("graphics card: {e}"))?;
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("graphics card: {e}"))
}

/// The type of the function that writes rows of the matrix: `rows(i0, i1, columns, bytes)`.
pub type Rows<'a> = &'a (dyn Fn(usize, usize, usize, &mut [u8]) -> Result<(), String> + Sync);

/// One block of `nr` rows (`buf`, row after row of `c` values of `es` bytes) into a piece's tile:
/// columns `c0..c0 + ncols`, each `stride` bytes, its rows one after another (the rest 0).
#[allow(clippy::too_many_arguments)]
fn transpose(buf: &[u8], nr: usize, c: usize, c0: usize, ncols: usize, es: usize, stride: usize, tile: &mut [u8]) {
    if nr * es < stride {
        tile.fill(0);
    }
    fn go<const ES: usize>(buf: &[u8], nr: usize, c: usize, c0: usize, ncols: usize, stride: usize, tile: &mut [u8]) {
        // 64 columns at a time: every row's stretch of them read (one line each), and the 64
        // columns written (128 bytes each) stay in the core's first cache.
        const CB: usize = 64;
        assert!(buf.len() >= nr * c * ES && c0 + ncols <= c && tile.len() >= ncols * stride && nr * ES <= stride);
        for j0 in (0..ncols).step_by(CB) {
            let j1 = (j0 + CB).min(ncols);
            for r in 0..nr {
                let src = (r * c + c0) * ES;
                for j in j0..j1 {
                    // SAFETY: inside both, by the assert above.
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr().add(src + j * ES), tile.as_mut_ptr().add(j * stride + r * ES), ES);
                    }
                }
            }
        }
    }
    match es {
        1 => go::<1>(buf, nr, c, c0, ncols, stride, tile),
        2 => go::<2>(buf, nr, c, c0, ncols, stride, tile),
        _ => go::<4>(buf, nr, c, c0, ncols, stride, tile),
    }
}

/// `v` (`rows` x `l`, column-major) by rows, each row padded to `ll` values, on every core.
fn by_rows(v: &[f32], rows: usize, l: usize, ll: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut out = vec![0f32; rows * ll];
    out.par_chunks_mut(4096 * ll).enumerate().for_each(|(b, part)| {
        let i0 = b * 4096;
        for (r, row) in part.chunks_mut(ll).enumerate() {
            for (c, o) in row[..l].iter_mut().enumerate() {
                *o = v[c * rows + i0 + r];
            }
        }
    });
    out
}

/// [`by_rows`] undone: `rows` x `l` column-major, from rows of `ll` values.
fn by_columns(v: &[f32], rows: usize, l: usize, ll: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut out = vec![0f32; rows * l];
    out.par_chunks_mut(rows.max(1)).enumerate().for_each(|(c, col)| {
        for (i, o) in col.iter_mut().enumerate() {
            *o = v[i * ll + c];
        }
    });
    out
}

/// The shaders' width for `l` columns (the next of `WIDTHS` up), and those shaders.
fn width(g: &Gpu, l: usize) -> (usize, &Kernels) {
    let i = WIDTHS.iter().position(|w| *w >= l).unwrap_or(WIDTHS.len() - 1);
    (WIDTHS[i], &g.kernels[i])
}

/// How A^T y splits a column's `words` (those holding rows) for `ncols` columns: the number of
/// stretches, enough for `BUSY` workgroups but none under 128 words, and the words in each (whole
/// tiles of the shader's 16).
fn stretches(ncols: usize, words: usize) -> (usize, usize) {
    let wgs = ncols.div_ceil(64).max(1);
    let count = BUSY.div_ceil(wgs).clamp(1, words.div_ceil(128).max(1));
    let each = words.div_ceil(count).next_multiple_of(16).max(16);
    (words.div_ceil(each).max(1), each)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matrix_sent_by_rows_gives_the_same_products() {
        let Ok(gpu) = Gpu::new() else {
            eprintln!("no graphics card: skipped");
            return;
        };
        // Rows not a whole number of blocks; pieces of a few columns (PIECE_BYTES is 1 GB, so a
        // small budget is what makes several).
        let (n, p, l) = (1003usize, 517usize, 5usize);
        let val = |i: usize, j: usize| ((i * 7 + j * 13) % 61) as u8;
        let x: Vec<f32> = (0..p * l).map(|t| ((t % 17) as f32 - 8.0) * 0.1).collect();
        let y: Vec<f32> = (0..n * l).map(|t| ((t % 11) as f32 - 5.0) * 0.1).collect();
        for (elem, budget, host) in [(Elem::U8, u64::MAX, u64::MAX), (Elem::U16, 0, u64::MAX), (Elem::F32, u64::MAX, 0)] {
            let scale = match elem {
                Elem::U8 => 1.0,
                Elem::U16 => 300.0,
                Elem::F32 => 0.5,
            };
            let rows = |i0: usize, i1: usize, c: usize, out: &mut [u8]| -> Result<(), String> {
                let es = elem.bytes();
                for i in i0..i1 {
                    for j in 0..c {
                        let at = ((i - i0) * c + j) * es;
                        match elem {
                            Elem::U8 => out[at] = val(i, j),
                            Elem::U16 => out[at..at + 2].copy_from_slice(&(val(i, j) as u16 * 300).to_le_bytes()),
                            Elem::F32 => out[at..at + 4].copy_from_slice(&(val(i, j) as f32 * 0.5).to_le_bytes()),
                        }
                    }
                }
                Ok(())
            };
            let m = Matrix::from_rows(&gpu, n, p, elem, budget, host, &rows, &|_| {}).unwrap();
            let c = m.cols();
            assert_eq!(c, p, "{elem:?}: every column fits");
            let a = |i: usize, j: usize| val(i, j) as f32 * scale;
            let ax = m.mul(&x[..c * l], l, None).unwrap();
            let aty = m.mul_t(&y, l, None).unwrap();
            for cc in 0..l {
                for i in (0..n).step_by(97) {
                    let want: f32 = (0..c).map(|j| a(i, j) * x[cc * p + j]).sum();
                    assert!((ax[cc * n + i] - want).abs() < 1e-3 * want.abs().max(scale * 10.0), "{elem:?} A x ({i}, {cc}): {} vs {want}", ax[cc * n + i]);
                }
                for j in (0..c).step_by(31) {
                    let want: f32 = (0..n).map(|i| a(i, j) * y[cc * n + i]).sum();
                    assert!((aty[cc * c + j] - want).abs() < 1e-3 * want.abs().max(scale * 10.0), "{elem:?} A^T y ({j}, {cc}): {} vs {want}", aty[cc * c + j]);
                }
            }
        }
        // Pieces of 100 columns (1024 bytes each: 8 blocks of 128 rows): two on the card, one more
        // in main memory, the rest left out.
        set_piece_bytes(100 * 1024);
        let rows = |i0: usize, i1: usize, c: usize, out: &mut [u8]| -> Result<(), String> {
            for i in i0..i1 {
                for j in 0..c {
                    out[(i - i0) * c + j] = val(i, j);
                }
            }
            Ok(())
        };
        let m = Matrix::from_rows(&gpu, n, p, Elem::U8, 2 * 100 * 1024, 100 * 1024, &rows, &|_| {}).unwrap();
        set_piece_bytes(PIECE_BYTES);
        let c = m.cols();
        assert_eq!((c, m.sizes()), (300, (2 * 100 * 1024, 100 * 1024, 0)));
        let ax = m.mul(&x[..c * l], l, None).unwrap();
        let aty = m.mul_t(&y, l, None).unwrap();
        for cc in 0..l {
            for i in (0..n).step_by(97) {
                let want: f32 = (0..c).map(|j| val(i, j) as f32 * x[cc * c + j]).sum();
                assert!((ax[cc * n + i] - want).abs() < 1e-3 * want.abs().max(10.0), "part: A x ({i}, {cc}): {} vs {want}", ax[cc * n + i]);
            }
            for j in (0..c).step_by(31) {
                let want: f32 = (0..n).map(|i| val(i, j) as f32 * y[cc * n + i]).sum();
                assert!((aty[cc * c + j] - want).abs() < 1e-3 * want.abs().max(10.0), "part: A^T y ({j}, {cc}): {} vs {want}", aty[cc * c + j]);
            }
        }
        // Room for none: an error, not an empty matrix.
        let rows = |_: usize, _: usize, _: usize, _: &mut [u8]| Ok(());
        assert!(Matrix::from_rows(&gpu, n, p, Elem::U8, 0, 0, &rows, &|_| {}).is_err());
        // A failing row ends it with that error.
        let rows = |i0: usize, _: usize, _: usize, _: &mut [u8]| if i0 > 0 { Err("stopped".to_string()) } else { Ok(()) };
        assert_eq!(Matrix::from_rows(&gpu, n, p, Elem::U8, u64::MAX, u64::MAX, &rows, &|_| {}).err().as_deref(), Some("stopped"));
    }

    #[test]
    fn products_on_the_card_match_the_processor() {
        let Ok(gpu) = Gpu::new() else {
            eprintln!("no graphics card: skipped");
            return;
        };
        let (n, p, l) = (1003usize, 517usize, 5usize);
        let val = |i: usize, j: usize| ((i * 7 + j * 13) % 61) as u8;
        let x: Vec<f32> = (0..p * l).map(|t| ((t % 17) as f32 - 8.0) * 0.1).collect();
        let y: Vec<f32> = (0..n * l).map(|t| ((t % 11) as f32 - 5.0) * 0.1).collect();
        // All on the card; kept here to send across; made again for each product.
        for (elem, budget, host) in [(Elem::U8, u64::MAX, u64::MAX), (Elem::U16, 0, u64::MAX), (Elem::F32, 0, 0)] {
            let fill = |j: usize, bytes: &mut [u8]| {
                for i in 0..n {
                    match elem {
                        Elem::U8 => bytes[i] = val(i, j),
                        Elem::U16 => bytes[2 * i..2 * i + 2].copy_from_slice(&(val(i, j) as u16 * 300).to_le_bytes()),
                        Elem::F32 => bytes[4 * i..4 * i + 4].copy_from_slice(&(val(i, j) as f32 * 0.5).to_le_bytes()),
                    }
                }
            };
            let m = Matrix::new(&gpu, n, p, elem, budget, host, &fill, &|_| {}).unwrap();
            let (on, here, again) = m.sizes();
            assert!(if budget > 0 { on > 0 && here + again == 0 } else if host > 0 { here > 0 && on + again == 0 } else { again > 0 && on + here == 0 }, "{elem:?}: {on} {here} {again}");
            let scale = match elem {
                Elem::U8 => 1.0,
                Elem::U16 => 300.0,
                Elem::F32 => 0.5,
            };
            let a = |i: usize, j: usize| val(i, j) as f32 * scale;
            let ax = m.mul(&x, l, Some(&fill)).unwrap();
            let aty = m.mul_t(&y, l, Some(&fill)).unwrap();
            let sq = m.mul_t_squares(&y, l, Some(&fill)).unwrap();
            for c in 0..l {
                for j in (0..p).step_by(29) {
                    let want: f64 = (0..n).map(|i| (a(i, j) as f64).powi(2) * y[c * n + i] as f64).sum();
                    let size: f64 = (0..n).map(|i| (a(i, j) as f64).powi(2) * (y[c * n + i] as f64).abs()).sum();
                    assert!((sq[c * p + j] as f64 - want).abs() < 1e-5 * size.max(1.0), "{elem:?} (A o A)^T y ({j}, {c}): {} vs {want}", sq[c * p + j]);
                }
                for i in (0..n).step_by(97) {
                    let want: f32 = (0..p).map(|j| a(i, j) * x[c * p + j]).sum();
                    assert!((ax[c * n + i] - want).abs() < 1e-3 * want.abs().max(scale * 10.0), "{elem:?} A x ({i}, {c}): {} vs {want}", ax[c * n + i]);
                }
                for j in (0..p).step_by(31) {
                    let want: f32 = (0..n).map(|i| a(i, j) * y[c * n + i]).sum();
                    assert!((aty[c * p + j] - want).abs() < 1e-3 * want.abs().max(scale * 10.0), "{elem:?} A^T y ({j}, {c}): {} vs {want}", aty[c * p + j]);
                }
            }
        }
    }

    /// Speed of the products on 1 GB of sparse 8-bit counts: cargo test --release -p fsb_gpu
    /// speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn speed() {
        let Ok(gpu) = Gpu::new() else { return };
        let (n, p) = (64770usize, 16384usize);
        let fill = |j: usize, bytes: &mut [u8]| {
            let mut s = (j as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
            for b in bytes[..n].iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = (s >> 40) % 100;
                *b = if r < 70 { 0 } else { (r % 3 + 1) as u8 };
            }
        };
        let m = Matrix::new(&gpu, n, p, Elem::U8, u64::MAX, u64::MAX, &fill, &|_| {}).unwrap();
        for l in [1usize, 8, 24, 32] {
            let x = vec![0.5f32; p * l];
            let y = vec![0.5f32; n * l];
            let ax = || {
                m.mul(&x, l, None).unwrap();
            };
            let aty = || {
                m.mul_t(&y, l, None).unwrap();
            };
            let both: [(&str, &dyn Fn()); 2] = [("A x", &ax), ("A^T y", &aty)];
            for (name, f) in both {
                f();
                let t = std::time::Instant::now();
                for _ in 0..5 {
                    f();
                }
                let s = t.elapsed().as_secs_f64() / 5.0;
                eprintln!("{name} l {l}: {:.2} ms for 1 GB, {:.0} GB/s", s * 1e3, (n * p) as f64 / s / 1e9);
            }
        }
    }
}