//! The graphics card: which one to use (an NVIDIA card through CUDA, a Mac's GPU, or none), libtorch
//! settings tch-rs doesn't expose (src/shim.cpp), free memory, the card's name.

use tch::{Device, Tensor};

unsafe extern "C" {
    fn shim_autocast_bf16(on: i32);
    fn shim_allow_tf32(on: i32);
    fn shim_tf32_allowed() -> i32;
    fn shim_empty_cache();
    fn shim_free_memory(free: *mut u64, total: *mut u64) -> i32;
    fn shim_compute_capability(device: i32) -> i32;
    fn shim_free_nvml(index: u32, free: *mut u64) -> i32;
    fn shim_mem_stats(device: i32, allocated: *mut i64, reserved: *mut i64, peak: *mut i64);
    fn shim_reset_peak(device: i32);
    fn shim_device_name(index: u32, name: *mut u8, length: u32) -> i32;
    fn shim_autocast_cuda(on: i32) -> i32;
    fn shim_autocast_cpu(on: i32) -> i32;
    fn shim_autocast_nesting(up: i32) -> i32;
    fn shim_autocast_clear_cache();
    fn shim_warn_once();
    fn shim_load_cuda(why: *mut u8, length: u32) -> i32;
    fn shim_synchronize(device: i32);
}

/// Loads libtorch's CUDA library if it is on the library path (PATH on Windows, LD_LIBRARY_PATH on Linux).
/// The program links only libtorch's CPU part, so it runs with the CUDA or the CPU-only libraries; loading
/// the CUDA one registers CUDA with libtorch. Call first, before anything asks libtorch about the card.
pub fn load_cuda() -> Result<(), String> {
    let mut b = [0u8; 512];
    if unsafe { shim_load_cuda(b.as_mut_ptr(), b.len() as u32) } != 0 { return Ok(()); }
    let n = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    Err(String::from_utf8_lossy(&b[..n]).into_owned())
}

/// The device to work on: an NVIDIA card (CUDA), else a Mac's GPU (MPS), else the processor.
pub fn pick_device() -> Device {
    let d = Device::cuda_if_available();
    if cuda_index(d).is_some() { return d; }
    if tch::utils::has_mps() { return Device::Mps; }
    Device::Cpu
}

/// Whether the card works in bfloat16 at speed: NVIDIA cards from the RTX 30 series and A100 on
/// (compute capability 8.0). Older ones have no bfloat16 arithmetic, so it would run slower than
/// float32. Unknown counts as yes, as before this check.
pub fn fast_bf16(dev: Device) -> bool {
    let Some(i) = cuda_index(dev) else { return false };
    let cc = unsafe { shim_compute_capability(i) };
    cc < 0 || cc >= 80
}

/// "cuda", "mps" or "none", for the ready message.
pub fn gpu_kind(dev: Device) -> &'static str {
    match dev {
        Device::Cuda(_) => "cuda",
        Device::Mps => "mps",
        _ => "none",
    }
}

/// Each distinct libtorch warning written to standard error once.
pub fn warn_once() {
    unsafe { shim_warn_once() }
}

/// Restores the autocast state when dropped, also when the closure panics.
struct AutocastGuard(i32, bool);

impl Drop for AutocastGuard {
    fn drop(&mut self) {
        unsafe {
            if shim_autocast_nesting(0) == 0 { shim_autocast_clear_cache(); }
            if self.1 { shim_autocast_cpu(self.0); } else { shim_autocast_cuda(self.0); }
        }
    }
}

static HALF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether forward passes run in bfloat16 (autocast) in this run: set once at start-up. On the
/// processor autocast only acts when it is set.
pub fn set_half(on: bool) {
    HALF.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn half() -> bool {
    HALF.load(std::sync::atomic::Ordering::Relaxed)
}

static MAC_LOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The Mac's graphics (MPS) in 16 bits: training in bfloat16 with float32 weights, denoising with
/// BatchNorm folded into the convolutions in float16 (`net.rs`). Autocast does nothing there, and
/// libtorch 2.9's 16-bit BatchNorm on MPS fails, so the network does it itself. Set once at
/// start-up.
pub fn set_mac_low(on: bool) {
    MAC_LOW.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn mac_low() -> bool {
    MAC_LOW.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the processor has bfloat16 arithmetic (AVX-512 BF16 on x86: Zen 4 and later, Intel's
/// Sapphire Rapids and later; BF16 on ARM: Apple M2 and later). There, training and denoising in
/// bfloat16 ran 2.3 and 2.2 times faster than float32 (Ryzen 9 9950X, 32 threads). Without it,
/// bfloat16 is emulated and slower, so float32 is used.
pub fn cpu_bf16() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx512bf16");
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("bf16");
    #[allow(unreachable_code)]
    false
}

/// Runs f with autocast on the card on or off (16-bit forward passes; see autocast_bf16). Without CUDA, on the
/// processor in bfloat16 when `half()` is set, otherwise no effect.
pub fn autocast<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let cpu = !tch::Cuda::is_available();
    if cpu && !half() { return f(); }
    let _g = unsafe {
        let prev = if cpu { shim_autocast_cpu(on as i32) } else { shim_autocast_cuda(on as i32) };
        shim_autocast_nesting(1);
        AutocastGuard(prev, cpu)
    };
    f()
}

pub const GIB: f64 = (1u64 << 30) as f64;

pub fn cuda_index(dev: Device) -> Option<i32> {
    if let Device::Cuda(i) = dev { Some(i as i32) } else { None }
}

/// 16-bit autocast in bfloat16 rather than float16.
pub fn autocast_bf16() {
    unsafe { shim_autocast_bf16(1) }
}

pub fn allow_tf32(on: bool) {
    unsafe { shim_allow_tf32(on as i32) }
}

pub fn tf32_allowed() -> bool {
    unsafe { shim_tf32_allowed() != 0 }
}

/// Runs f with convolutions in full float32 (TF32 off), then puts the setting back.
pub fn full_float32<T>(f: impl FnOnce() -> T) -> T {
    let was = tf32_allowed();
    allow_tf32(false);
    let r = f();
    allow_tf32(was);
    r
}

/// Free GPU memory in bytes after releasing libtorch's cache, counting other programs: the driver's figure
/// (NVML), or the smaller of it and CUDA's. On Windows CUDA's alone misses other programs. None off CUDA.
pub fn free_memory(dev: Device) -> Option<f64> {
    cuda_index(dev)?;
    release_cache(dev);
    driver_free(dev)
}

/// Free GPU memory as free_memory gives it, without releasing libtorch's cache: what the cache holds unused
/// counts as free. Emptying the cache and allocating again cost a third of a 1024 x 1024 denoise on Windows
/// (64 to 42 ms on an RTX 5090); the cache is released when the trainer has had nothing to do for a moment.
pub fn free_memory_kept(dev: Device) -> Option<f64> {
    let i = cuda_index(dev)?;
    let (mut a, mut r, mut p) = (0, 0, 0);
    unsafe { shim_mem_stats(i, &mut a, &mut r, &mut p) }
    driver_free(dev).map(|f| f + (r - a).max(0) as f64)
}

/// Gives libtorch's cached GPU memory back to the driver, for other programs (the viewer draws on the same
/// card). No effect off CUDA.
pub fn release_cache(dev: Device) {
    if cuda_index(dev).is_some() {
        unsafe { shim_empty_cache() }
    }
}

fn driver_free(dev: Device) -> Option<f64> {
    let i = cuda_index(dev)?;
    let (mut c, mut t, mut n) = (0u64, 0u64, 0u64);
    unsafe {
        let cuda = shim_free_memory(&mut c, &mut t) == 0;
        let nvml = shim_free_nvml(i as u32, &mut n) == 0;
        match (cuda, nvml) {
            (true, true) => Some(c.min(n) as f64),
            (false, true) => Some(n as f64),
            (true, false) => Some(c as f64),
            _ => None,
        }
    }
}

/// Bytes allocated now and the peak since the last reset.
pub fn allocated(dev: Device) -> (i64, i64) {
    let (mut a, mut r, mut p) = (0, 0, 0);
    if let Some(i) = cuda_index(dev) {
        unsafe { shim_mem_stats(i, &mut a, &mut r, &mut p) }
    }
    (a, p)
}

pub fn reset_peak(dev: Device) {
    if let Some(i) = cuda_index(dev) {
        unsafe { shim_reset_peak(i) }
    }
}

/// The card's name ("NVIDIA GeForce RTX 4080 SUPER"), "CUDA 0" when the driver doesn't say; on a Mac the
/// chip's ("Apple M2 Pro GPU"); else "CPU".
pub fn device_name(dev: Device) -> String {
    if dev == Device::Mps { return mac_gpu_name(); }
    let Some(i) = cuda_index(dev) else { return "CPU".into() };
    let mut b = [0u8; 256];
    if unsafe { shim_device_name(i as u32, b.as_mut_ptr(), b.len() as u32) } == 0 {
        let n = b.iter().position(|&c| c == 0).unwrap_or(b.len());
        if let Ok(s) = std::str::from_utf8(&b[..n]) {
            if !s.trim().is_empty() {
                return s.trim().to_string();
            }
        }
    }
    format!("CUDA {i}")
}

fn mac_gpu_name() -> String {
    let chip = std::process::Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output().ok()
        .and_then(|o| String::from_utf8(o.stdout).ok()).map(|s| s.trim().to_string()).unwrap_or_default();
    if chip.is_empty() { "Apple GPU".into() } else { format!("{chip} GPU") }
}

pub fn sync(dev: Device) {
    match dev {
        Device::Cuda(i) => tch::Cuda::synchronize(i as i64),
        Device::Mps => unsafe { shim_synchronize(0) },
        _ => {}
    }
}

/// NCHW tensor stored channels-last (NHWC strides); shape and values unchanged.
pub fn channels_last(t: &Tensor) -> Tensor {
    if t.dim() == 4 { t.permute([0, 2, 3, 1]).contiguous().permute([0, 3, 1, 2]) } else { t.shallow_clone() }
}

/// The text of a caught panic.
pub fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "unknown error".into())
}

/// Runs f, catching a GPU out-of-memory panic (any other panic carries on). The panic hook is silenced while
/// it runs, so an expected out-of-memory doesn't fill the log.
pub fn no_oom(f: impl FnOnce()) -> bool {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(hook);
    match r {
        Ok(()) => true,
        Err(e) => {
            if !panic_text(&*e).to_lowercase().contains("out of memory") {
                std::panic::resume_unwind(e);
            }
            false
        }
    }
}
