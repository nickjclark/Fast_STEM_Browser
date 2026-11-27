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
//! - A^T y: each thread takes one column and one stretch of its rows, y coming through
//!   workgroup memory a tile of rows at a time, so the 64 columns of a workgroup share each
//!   read of y; a second shader sums the stretches.
//!
//! Each shader is compiled for 8, 16, 24 and 32 columns of x or y (the next up is used, padded
//! with zeros), so its running sums stay in registers.
//!
//! Everything else (QR, eigen-solves, the NMF updates on compressed data) is small and stays
//! on the processor.

use std::sync::Arc;

use wgpu::util::DeviceExt;

/// The most columns of x or y a product takes.
pub const MOST_L: usize = 32;
/// The largest piece of the matrix in one buffer.
const PIECE_BYTES: u64 = 1 << 30;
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
// Rows each thread takes in A x, columns in A^T y.
const R: u32 = __R__u;
const RT: u32 = __RT__u;
// x's columns (A x) or y's rows (A^T y) in workgroup memory at once: 16 KB.
const TILE: u32 = 1024u / Q;

struct Params {
    n: u32,         // rows (scan positions)
    wpc: u32,       // words per column
    ncols: u32,     // columns in this piece
    l: u32,         // unused: the width is 4 Q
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

var<workgroup> tile: array<vec4<f32>, 1024>;

fn at(col: u32, r: u32) -> f32 {
    switch P.elem {
        case 0u: {
            let w = a[col * P.wpc + r / 4u];
            return f32((w >> (8u * (r % 4u))) & 0xffu);
        }
        case 1u: {
            let w = a[col * P.wpc + r / 2u];
            return f32((w >> (16u * (r % 2u))) & 0xffffu);
        }
        default: {
            return bitcast<f32>(a[col * P.wpc + r]);
        }
    }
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
                __XS_MUL__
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

// A^T y for one piece: thread (column j, stretch s) goes down the stretch's rows of column j.
// v is y, row-major (row i, c) at i * Q + c. o is stretches x columns x Q.
@compute @workgroup_size(64)
fn mul_t(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let j = (wg.x * 64u + t) * RT;
    let s = wg.y;
    let live = j < P.ncols;
    __DECL_T__
    let r0 = s * P.group;
    let r1 = min(r0 + P.group, P.n);
    for (var t0 = r0; t0 < r1; t0 += TILE) {
        let rows = min(TILE, r1 - t0);
        for (var k = t; k < rows * Q; k += 64u) { tile[k] = v[t0 * Q + k]; }
        workgroupBarrier();
        if (live) {
            for (var rr = 0u; rr < rows; rr++) {
                __XS_MUL_T__
                if (__ANY_T__) {
                    let b = rr * Q;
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
        .replace("__Q__", &q.to_string())
        .replace("__RT__", &RUN_T.to_string())
        .replace("__R__", &RUN.to_string())
        .replace("__DECL_T__", &decl(RUN_T))
        .replace("__DECL__", &decl(RUN))
        .replace("__ADD_T__", &add(RUN_T))
        .replace("__ADD__", &add(RUN))
        .replace("__ANY_T__", &any(RUN_T))
        .replace("__ANY__", &any(RUN))
        .replace("__XS_MUL_T__", &per(RUN_T, &|k| format!("let x{k} = at(j + {k}u, t0 + rr);")))
        .replace("__XS_MUL__", &per(RUN, &|k| format!("let x{k} = at(t0 + jj, r + {k}u);")))
        .replace("__OUT_MUL_T__", &per(RUN_T, &|k| format!("if (j + {k}u < P.ncols) {{ let b = (s * P.ncols + j + {k}u) * Q; {} }}", out(k))))
        .replace("__OUT_MUL__", &per(RUN, &|k| format!("if (r + {k}u < P.n) {{ let b = (g * P.n + r + {k}u) * Q; {} }}", out(k))))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    wpc: u32,
    ncols: u32,
    l: u32,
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
    let chunk = ncols.div_ceil(std::thread::available_parallelism().map_or(8, |v| v.get())).max(1);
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

/// A matrix ready for products on the card.
pub struct Matrix {
    gpu: Arc<Gpu>,
    n: usize,
    p: usize,
    elem: Elem,
    wpc: usize,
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
        let stretches = stretches(per_piece, n).0;
        let partial = want("groups", (groups * n).max(stretches * per_piece) as u64 * (MOST_L * 4) as u64)?;
        let total = want("total", (n * MOST_L * 4) as u64)?;
        let out = want("out", (p * MOST_L * 4) as u64)?;
        let x = want("x", (p * MOST_L * 4) as u64)?;
        let y = want("y", (n * MOST_L * 4) as u64)?;
        let spare = if whole > budget.min(PIECE_BYTES * 4) { Some(want("spare piece", (per_piece * wpc * 4) as u64)?) } else { None };
        let shared = gpu.shared_memory;
        let spans: Vec<(usize, usize)> = (0..p).step_by(per_piece).map(|c0| (c0, per_piece.min(p - c0))).collect();
        let size_of = |ncols: usize| (ncols * wpc * 4) as u64;
        // The card's pieces made empty first, while it has room (and the budgets last), so
        // finding how much fits costs nothing. Main memory taken counts the card's pieces too
        // when the card shares it.
        let mut on_card: Vec<wgpu::Buffer> = Vec::new();
        let (mut used, mut host_used) = (0u64, 0u64);
        for &(_, ncols) in &spans {
            let size = size_of(ncols);
            if used + size > budget || shared && host_used + size > host {
                break;
            }
            let Some(b) = gpu.try_storage("matrix piece", size) else {
                // The card is full: pieces come off again until a quarter of it is free (at
                // least one piece). Filled to the brim, Windows moves some of it out to main
                // memory, and the products slow fourfold.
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
        // Then every piece written: the card's straight into the memory it copies from, the next
        // ones into transfer buffers while main memory allows; the rest are made again for each
        // product. One piece is copied across while the next is written.
        let mut pieces = Vec::new();
        let mut card = on_card.into_iter();
        let mut last_sent = None;
        let whole_size: u64 = spans.iter().map(|s| size_of(s.1)).sum();
        let mut written = 0u64;
        for &(col0, ncols) in &spans {
            let size = size_of(ncols);
            let mut piece = Piece { col0, ncols, on_card: None, here: None };
            if let Some(b) = card.next() {
                let len = wgpu::BufferSize::new(size).ok_or("an empty piece of the matrix")?;
                let mut view = gpu.queue.write_buffer_with(&b, 0, len).ok_or("graphics card: no room to send the matrix")?;
                fill_into(view.slice(..), fill, col0, ncols, wpc);
                drop(view);
                let sent = gpu.queue.submit([]);
                // Wait for the piece before, so no more than two are waiting in main memory.
                if let Some(i) = last_sent.replace(sent) {
                    gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).map_err(|e| format!("graphics card: {e}"))?;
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
        gpu.check()?;
        Ok(Matrix { gpu: gpu.clone(), n, p, elem, wpc, pieces, spare, partial, total, out, x, y })
    }

    /// Bytes of the matrix on the card, kept here to send across, and made again for each
    /// product.
    pub fn sizes(&self) -> (u64, u64, u64) {
        let size = |pc: &Piece| (pc.ncols * self.wpc * 4) as u64;
        let sum = |f: &dyn Fn(&Piece) -> bool| self.pieces.iter().filter(|pc| f(pc)).map(size).sum();
        (sum(&|pc| pc.on_card.is_some()), sum(&|pc| pc.here.is_some()), sum(&|pc| pc.on_card.is_none() && pc.here.is_none()))
    }

    fn params(&self, pc: &Piece, l: usize, group: u32, groups: u32) -> wgpu::Buffer {
        let prm = Params { n: self.n as u32, wpc: self.wpc as u32, ncols: pc.ncols as u32, l: l as u32, elem: self.elem.code(), group, groups, col0: pc.col0 as u32 };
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
        let mut xr = vec![0f32; self.p * ll];
        for c in 0..l {
            for j in 0..self.p {
                xr[j * ll + c] = x[c * self.p + j];
            }
        }
        let (partial, total) = (&self.partial, &self.total);
        g.queue.write_buffer(&self.x, 0, bytemuck::cast_slice(&xr));
        let mut enc = g.device.create_command_encoder(&Default::default());
        enc.clear_buffer(total, 0, None);
        g.queue.submit([enc.finish()]);
        for pc in &self.pieces {
            let groups = pc.ncols.div_ceil(GROUP_COLS as usize) as u32;
            let pb = self.params(pc, l, GROUP_COLS, groups);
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
        Ok((0..n * l).map(|t| yr[(t % n) * ll + t / n]).collect())
    }

    /// A^T y, `y` positions x l column-major; the result pixels x l column-major. `fill` as for
    /// [`Matrix::mul`].
    pub fn mul_t(&self, y: &[f32], l: usize, fill: Option<Fill>) -> Result<Vec<f32>, String> {
        if l == 0 || l > MOST_L || y.len() != self.n * l {
            return Err(format!("{l} columns of {} values for a product", y.len()));
        }
        let g = &self.gpu;
        let n = self.n;
        let (ll, k) = width(g, l);
        let mut yr = vec![0f32; n * ll];
        for c in 0..l {
            for i in 0..n {
                yr[i * ll + c] = y[c * n + i];
            }
        }
        g.queue.write_buffer(&self.y, 0, bytemuck::cast_slice(&yr));
        let (partial, out) = (&self.partial, &self.out);
        for pc in &self.pieces {
            let (count, rows) = stretches(pc.ncols, n);
            let pb = self.params(pc, l, rows as u32, count as u32);
            let mut enc = g.device.create_command_encoder(&Default::default());
            let a = self.piece_buffer(pc, &mut enc, fill)?;
            let bind = self.bind(&pb, a, &self.y, partial, out);
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_bind_group(0, &bind, &[]);
                cp.set_pipeline(&k.mul_t);
                cp.dispatch_workgroups((pc.ncols as u32).div_ceil(64 * RUN_T as u32), count as u32, 1);
                cp.set_pipeline(&k.sum_t);
                let words = ((pc.ncols * ll) as u32).div_ceil(64);
                cp.dispatch_workgroups(words.min(65535), words.div_ceil(65535), 1);
            }
            g.queue.submit([enc.finish()]);
        }
        let zr = g.read(out, self.p * ll)?;
        Ok((0..self.p * l).map(|t| zr[(t % self.p) * ll + t / self.p]).collect())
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

/// The shaders' width for `l` columns (the next of `WIDTHS` up), and those shaders.
fn width(g: &Gpu, l: usize) -> (usize, &Kernels) {
    let i = WIDTHS.iter().position(|w| *w >= l).unwrap_or(WIDTHS.len() - 1);
    (WIDTHS[i], &g.kernels[i])
}

/// How A^T y splits `n` rows for `ncols` columns: the number of stretches, enough for `BUSY`
/// workgroups but none under 512 rows, and the rows in each.
fn stretches(ncols: usize, n: usize) -> (usize, usize) {
    let wgs = ncols.div_ceil(64 * RUN_T).max(1);
    let count = BUSY.div_ceil(wgs).clamp(1, n.div_ceil(512).max(1));
    (count, n.div_ceil(count))
}

#[cfg(test)]
mod tests {
    use super::*;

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
            for c in 0..l {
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
}
