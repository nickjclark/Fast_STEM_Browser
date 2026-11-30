//! Toolkit-independent core of the browser prototype.

/// The viewer and the timing programs get their memory from mimalloc on Windows (each names it
/// its allocator: the tests keep the system's, one has its own). Windows' own allocator gives
/// each block over about 512 KB straight from the system, and threads asking at once take turns:
/// most filters were 10 to 45 % slower with it, 4D patterns at full size half again.
///
/// Memory handed back to the system is only marked as not needed, not given up: given up 10 ms
/// after it was freed (mimalloc's way), it was asked for again at once in a long run of work,
/// and non-local means at its largest settings at 4096 px took 1.8 s instead of 1.2 (1.5 like
/// this). Called first thing by the viewer and the timing programs.
pub fn tune_memory() {
    #[cfg(windows)]
    {
        /// mimalloc's `mi_option_purge_decommits` (its `mimalloc.h`, version 2.3).
        const PURGE_DECOMMITS: libmimalloc_sys::mi_option_t = 5;
        // SAFETY: setting an option is allowed at any time.
        unsafe { libmimalloc_sys::mi_option_set(PURGE_DECOMMITS, 0) };
    }
}

pub mod columns;
pub mod export;
pub mod formats;
pub mod fourd;
pub mod lattice;
pub mod layers;
pub mod listing;
pub mod loader;
pub mod measure;
pub mod metadata;
pub mod n2v;
pub mod reader;
pub mod sched;
pub mod spectrum;
pub mod task;
pub mod thumb;

pub use fsb_colormaps::{Colormap, Family, GPU_WIDTH};

/// A number given to a result when it is made, and never again while the program runs. Pictures
/// and results made from a result are kept under its number, never under where it sits in memory:
/// a new result can be put where a freed one was, and would be taken for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResultId(u64);

impl ResultId {
    /// A number no result has had before.
    pub fn fresh() -> ResultId {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        ResultId(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }

    /// The number, for keys made of numbers.
    pub fn get(self) -> u64 {
        self.0
    }
}

/// A new number, so that a result made with `Default` is never taken for another.
impl Default for ResultId {
    fn default() -> Self {
        ResultId::fresh()
    }
}

#[cfg(test)]
mod result_id_tests {
    use super::ResultId;
    use std::sync::Arc;

    #[test]
    fn a_new_result_never_has_a_freed_one_s_number() {
        // Freed and made again, a result often lands where the old one was (most allocators hand
        // the same block straight back): its address can't tell them apart, its number can.
        let (mut old, mut reused) = ((Arc::new([0u64; 64]), ResultId::fresh()), 0);
        for _ in 0..1000 {
            let (addr, id) = (Arc::as_ptr(&old.0) as usize, old.1);
            drop(old);
            old = (Arc::new([0u64; 64]), ResultId::fresh());
            // Where the address is the same, a key made of it would take the new for the old.
            reused += (Arc::as_ptr(&old.0) as usize == addr) as usize;
            assert_ne!(old.1, id);
        }
        eprintln!("the same address came back {reused} times in 1000");
        let ids: std::collections::HashSet<ResultId> = (0..1000).map(|_| ResultId::default()).collect();
        assert_eq!(ids.len(), 1000);
    }
}

/// A round scale-bar length about a fifth of `field` (in `unit`), and its label, switching
/// to a smaller unit when the number would be below 1.
pub fn nice_scalebar(field: f64, unit: &str) -> (f64, String) {
    let target = field / 5.0;
    if !(target > 0.0) || !target.is_finite() {
        return (0.0, String::new());
    }
    let mag = 10f64.powf(target.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].into_iter().map(|m| m * mag).filter(|&s| s <= target).last().unwrap_or(mag);
    let (v, u) = match unit {
        "nm" if step < 1.0 => (step * 1000.0, "pm"),
        "nm" if step >= 1000.0 => (step / 1000.0, "µm"),
        "µm" | "um" if step < 1.0 => (step * 1000.0, "nm"),
        "m" => {
            // Velox stores metres: show nm or µm.
            if step < 1e-6 { (step * 1e9, "nm") } else { (step * 1e6, "µm") }
        }
        _ => (step, unit),
    };
    let label = if v >= 1.0 { format!("{} {u}", (v * 1000.0).round() / 1000.0) } else { format!("{v:.3} {u}") };
    (step, label)
}

/// Nanometres in one of a length unit, in any of its usual spellings (`fsb_save::units`).
pub fn nm_per_unit(unit: &str) -> Option<f64> {
    fsb_save::units::metres_per(unit).map(|m| m * 1e9)
}

/// Convert a length in the file's unit to a readable string, in pm, nm, µm or mm, whichever
/// suits its size. A unit that isn't a length is kept as it is.
pub fn fmt_len(v: f64, unit: &str) -> String {
    let Some(in_nm) = nm_per_unit(unit) else { return format!("{v:.3} {unit}") };
    let nm = v * in_nm;
    let (v, u) = match nm.abs() {
        a if a < 0.1 => (nm * 1e3, "pm"),
        a if a < 1e3 => (nm, "nm"),
        a if a < 1e6 => (nm * 1e-3, "µm"),
        _ => (nm * 1e-6, "mm"),
    };
    format!("{v:.3} {u}")
}

#[cfg(test)]
mod fmt_len_tests {
    use super::fmt_len;

    #[test]
    fn lengths_read_in_a_unit_that_suits_them() {
        assert_eq!(fmt_len(0.003, "µm"), "3.000 nm");
        assert_eq!(fmt_len(0.05, "nm"), "50.000 pm");
        assert_eq!(fmt_len(2.5e-9, "m"), "2.500 nm");
        assert_eq!(fmt_len(1.5, "Å"), "0.150 nm");
        assert_eq!(fmt_len(1.5, "\u{212B}"), "0.150 nm");
        // The filters take such an image as calibrated, as measuring does.
        let info = crate::layers::ImageInfo { scale: Some(2.0), unit: "\u{212B}".into(), ..Default::default() };
        assert!((info.nm_per_px().unwrap() - 0.2).abs() < 1e-12);
        let info = crate::layers::ImageInfo { scale: Some(2.0), unit: "angstrom".into(), ..Default::default() };
        assert!((info.nm_per_px().unwrap() - 0.2).abs() < 1e-12);
        assert_eq!(fmt_len(4.0, "µm"), "4.000 µm");
        assert_eq!(fmt_len(3.0, "px"), "3.000 px");
    }
}

/// Physical memory of this computer, in bytes.
pub fn system_ram() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        return (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullTotalPhys);
    }
    #[cfg(target_os = "macos")]
    {
        // It doesn't change while the viewer runs, and asking starts a process: asked once, not
        // at every memory check (one for every image read).
        static RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        return *RAM.get_or_init(|| {
            let o = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().ok()?;
            String::from_utf8_lossy(&o.stdout).trim().parse().ok()
        });
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = t.lines().find(|l| l.starts_with("MemTotal:"))?.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    }
}

/// Memory that could still be taken for a job already holding `held` bytes, or `None` if the
/// system doesn't say. Windows and Linux report what is free now, which already counts `held`.
/// A Mac has no simple figure, so it uses the physical memory less `held`.
pub fn memory_room(held: u64) -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let _ = held;
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        return (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPageFile);
    }
    #[cfg(target_os = "macos")]
    {
        return system_ram().map(|r| r.saturating_sub(held));
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = held;
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = t.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    }
}

/// Main memory free now without anything moving to disk, or `None` if the system doesn't say.
/// `held`: bytes the caller knows are taken, for a system that can't say.
pub fn memory_free(held: u64) -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let _ = held;
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        return (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPhys);
    }
    #[cfg(target_os = "macos")]
    {
        // What vm_stat counts as free or can be given back at once. The physical memory was
        // used, so a 4D file was held as if nothing else were running. Asked at most once a
        // second: each ask starts a process.
        static LAST: std::sync::Mutex<Option<(std::time::Instant, Option<u64>)>> = std::sync::Mutex::new(None);
        let mut g = LAST.lock().unwrap();
        if let Some((t, v)) = *g {
            if t.elapsed() < std::time::Duration::from_secs(1) {
                return v.or_else(|| memory_room(held));
            }
        }
        let v = std::process::Command::new("/usr/bin/vm_stat").output().ok().and_then(|o| vm_stat_free(&String::from_utf8_lossy(&o.stdout)));
        *g = Some((std::time::Instant::now(), v));
        return v.or_else(|| memory_room(held));
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        memory_room(held)
    }
}

/// Bytes free or freeable at once from `vm_stat`'s report: its free, inactive, speculative and
/// purgeable pages, at the page size in its first line.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn vm_stat_free(text: &str) -> Option<u64> {
    let page: u64 = text.lines().next()?.split("page size of").nth(1)?.split_whitespace().next()?.parse().ok()?;
    let count = |name: &str| -> u64 {
        text.lines().find(|l| l.starts_with(name)).and_then(|l| l.rsplit(':').next()).and_then(|v| v.trim().trim_end_matches('.').parse().ok()).unwrap_or(0)
    };
    let pages = count("Pages free") + count("Pages inactive") + count("Pages speculative") + count("Pages purgeable");
    (pages > 0).then_some(pages * page)
}

#[cfg(test)]
mod memory_tests {
    #[test]
    fn a_mac_s_free_memory_is_read_from_vm_stat() {
        let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                               10000.\nPages active:                             500000.\nPages inactive:                           20000.\nPages speculative:                         3000.\nPages throttled:                              0.\nPages wired down:                          90000.\nPages purgeable:                           1000.\n";
        assert_eq!(super::vm_stat_free(text), Some((10000 + 20000 + 3000 + 1000) * 16384));
        assert_eq!(super::vm_stat_free("nothing here"), None);
    }
}

thread_local! {
    static LEVEL: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

/// The level the calling thread was lowered to by [`background_priority`], 0 if never.
pub fn priority_level() -> i32 {
    LEVEL.with(|l| l.get())
}

/// Lower the calling thread's priority, so background work never delays the window.
/// `level`: 1 = slightly below normal (image loading), 2 = lowest (thumbnails).
pub fn background_priority(level: i32) {
    LEVEL.with(|l| l.set(level));
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        SetThreadPriority(GetCurrentThread(), -level);
    }
    #[cfg(not(windows))]
    let _ = level;
}
