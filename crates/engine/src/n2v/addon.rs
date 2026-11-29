//! The Noise2Void add-on: libtorch's libraries, which the trainer needs to run. The viewer
//! downloads the official package for this computer from pytorch.org the first time it is
//! wanted, and keeps only the libraries. The trainer itself comes with the viewer.
//!
//! An add-on folder holds `lib/` (the libraries) and `addon.json` (which package it is).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

/// The libtorch the trainer is built against.
pub const LIBTORCH: &str = "2.9.0";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    /// For NVIDIA graphics cards (CUDA 12.8). Also runs on the processor.
    Nvidia,
    /// The processor only.
    Cpu,
    /// A Mac with Apple silicon: its graphics chip, or the processor.
    Mac,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Nvidia => "NVIDIA",
            Kind::Cpu => "processor-only",
            Kind::Mac => "Mac",
        }
    }
}

/// One package on pytorch.org.
#[derive(Clone, Debug, PartialEq)]
pub struct Package {
    pub kind: Kind,
    pub url: &'static str,
    /// Bytes to download.
    pub download: u64,
    /// About this much is kept once unpacked.
    pub kept: u64,
}

/// The packages for this computer, the one to suggest first.
pub fn packages() -> Vec<Package> {
    if cfg!(target_os = "windows") {
        vec![
            Package { kind: Kind::Nvidia, url: "https://download-r2.pytorch.org/libtorch/cu128/libtorch-win-shared-with-deps-2.9.0%2Bcu128.zip", download: 2_913_799_572, kept: 4_400_000_000 },
            Package { kind: Kind::Cpu, url: "https://download-r2.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.9.0%2Bcpu.zip", download: 195_825_313, kept: 261_000_000 },
        ]
    } else if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
        vec![Package { kind: Kind::Mac, url: "https://download-r2.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.9.0.zip", download: 72_294_188, kept: 200_000_000 }]
    } else if cfg!(target_os = "linux") && cfg!(target_arch = "x86_64") {
        vec![
            Package { kind: Kind::Nvidia, url: "https://download-r2.pytorch.org/libtorch/cu128/libtorch-shared-with-deps-2.9.0%2Bcu128.zip", download: 3_888_597_232, kept: 5_500_000_000 },
            Package { kind: Kind::Cpu, url: "https://download-r2.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.9.0%2Bcpu.zip", download: 180_683_346, kept: 450_000_000 },
        ]
    } else {
        Vec::new()
    }
}

/// Why there is no package for this computer, if there isn't one.
pub fn unsupported() -> Option<&'static str> {
    if !packages().is_empty() {
        None
    } else if cfg!(target_os = "macos") {
        Some("Noise2Void needs a Mac with Apple silicon")
    } else {
        Some("Noise2Void isn't available for this computer")
    }
}

/// The graphics card the trainer could use, by name: an NVIDIA card (asked of its driver), or a
/// Mac's graphics chip. None when there is none. Takes up to a second the first time.
pub fn graphics_card() -> Option<String> {
    static CARD: OnceLock<Option<String>> = OnceLock::new();
    CARD.get_or_init(|| {
        if cfg!(target_os = "macos") {
            return cfg!(target_arch = "aarch64").then(|| "Apple silicon graphics".to_string());
        }
        let mut cmd = Command::new("nvidia-smi");
        cmd.args(["--query-gpu=name", "--format=csv,noheader"]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let out = cmd.output().ok().filter(|o| o.status.success())?;
        let s = String::from_utf8_lossy(&out.stdout);
        s.lines().map(str::trim).find(|l| !l.is_empty()).map(str::to_string)
    })
    .clone()
}

/// The package to offer: NVIDIA when an NVIDIA card is found, otherwise the processor-only one.
pub fn suggested(card: Option<&str>) -> Option<Package> {
    let all = packages();
    let want = if cfg!(target_os = "macos") {
        Kind::Mac
    } else if card.is_some() {
        Kind::Nvidia
    } else {
        Kind::Cpu
    };
    all.iter().find(|p| p.kind == want).or(all.first()).cloned()
}

/// What `addon.json` says.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Addon {
    pub kind: Kind,
    pub libtorch: String,
    #[serde(skip)]
    pub folder: PathBuf,
}

impl Addon {
    pub fn lib(&self) -> PathBuf {
        self.folder.join("lib")
    }
    /// Bytes it takes on disk.
    pub fn bytes(&self) -> u64 {
        std::fs::read_dir(self.lib()).map(|d| d.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()).unwrap_or(0)
    }
}

/// The folder an add-on goes in unless the user chooses another: beside the viewer (on a Mac,
/// beside the app, not inside it).
pub fn default_folder() -> Option<PathBuf> {
    let dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let app = dir.ancestors().find(|a| a.extension().is_some_and(|e| e == "app")).and_then(|a| a.parent());
    Some(app.unwrap_or(&dir).join("Noise2Void add-on"))
}

/// Where the add-on was put, when not in the default folder. The window sets this from its
/// settings folder at start-up and after installing.
static CHOSEN: Mutex<Option<PathBuf>> = Mutex::new(None);

pub fn set_chosen(folder: Option<PathBuf>) {
    *CHOSEN.lock().unwrap() = folder;
}

/// The add-on in `folder`, if a complete one is there.
pub fn read(folder: &Path) -> Option<Addon> {
    let s = std::fs::read_to_string(folder.join("addon.json")).ok()?;
    let mut a: Addon = serde_json::from_str(&s).ok()?;
    a.folder = folder.to_path_buf();
    (a.libtorch == LIBTORCH && a.lib().is_dir()).then_some(a)
}

/// The installed add-on: in the chosen folder, or beside the viewer.
pub fn installed() -> Option<Addon> {
    let chosen = CHOSEN.lock().unwrap().clone();
    chosen.iter().chain(default_folder().iter()).find_map(|f| read(f))
}

/// Whether the viewer may write in `folder` (or make it).
pub fn writable(folder: &Path) -> bool {
    let probe = folder.join(".stem_viewer_probe");
    let made = !folder.exists();
    let ok = std::fs::create_dir_all(folder).is_ok() && std::fs::write(&probe, b"").is_ok();
    let _ = std::fs::remove_file(&probe);
    // Leave no empty folder behind from asking.
    if made {
        let _ = std::fs::remove_dir(folder);
    }
    ok
}

/// How an install is going, shared with the window.
#[derive(Default)]
pub struct Progress {
    pub done: AtomicU64,
    pub total: AtomicU64,
    pub stage: Mutex<String>,
    pub cancel: AtomicBool,
}

/// Is this file in the package one the trainer needs? Its libraries in `lib/`, not the files
/// for building (headers, `.lib`, `.a`, debug symbols).
fn wanted(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("libtorch/lib/")?;
    // A plain file name only: nothing that could reach another folder (`..`, a backslash, a
    // drive's colon) when joined to the add-on's.
    if rest.is_empty() || rest.contains(['/', '\\', ':']) || rest.starts_with('.') {
        return None;
    }
    let keep = if cfg!(windows) {
        rest.to_ascii_lowercase().ends_with(".dll")
    } else if cfg!(target_os = "macos") {
        rest.ends_with(".dylib")
    } else {
        rest.contains(".so")
    };
    keep.then_some(rest)
}

/// Download `p` and unpack its libraries into `folder`. Runs until done, failed or cancelled;
/// call it on a background thread. Nothing is left behind on failure but what was there.
pub fn install(p: &Package, folder: &Path, pr: &Progress) -> Result<Addon, String> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let zip_path = folder.join("download.zip.part");
    let result = download(p, &zip_path, pr).and_then(|()| unpack(&zip_path, folder, pr));
    let _ = std::fs::remove_file(&zip_path);
    finish(result, p.kind, folder)
}

/// Install from the same package downloaded on another computer, for one without internet
/// (Nick, 28 Nov): checked as a download is, its kind read from what is in it.
pub fn install_from_file(zip: &Path, folder: &Path, pr: &Progress) -> Result<Addon, String> {
    let kind = package_kind(zip)?;
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let result = unpack(zip, folder, pr);
    finish(result, kind, folder)
}

/// A package's kind, from its files, once its version is the one the trainer was built for and
/// it is for this system (another's said only that it had no libraries).
pub fn package_kind(zip: &Path) -> Result<Kind, String> {
    let file = std::fs::File::open(zip).map_err(|e| format!("{}: {e}", zip.display()))?;
    let mut z = zip::ZipArchive::new(std::io::BufReader::new(file)).map_err(|e| format!("Not a libtorch package: {e}"))?;
    let mut version = String::new();
    if let Ok(mut f) = z.by_name("libtorch/build-version") {
        let _ = f.read_to_string(&mut version);
    }
    let version = version.trim();
    if !version.starts_with(LIBTORCH) {
        return Err(if version.is_empty() { "Not a libtorch package".into() } else { format!("This is libtorch {version}; the trainer needs {LIBTORCH}") });
    }
    let names: Vec<String> = (0..z.len()).filter_map(|i| z.by_index_raw(i).ok().map(|e| e.name().to_string())).collect();
    if !names.iter().any(|n| wanted(n).is_some()) {
        let has = |f: &dyn Fn(&str) -> bool| names.iter().any(|n| n.strip_prefix("libtorch/lib/").is_some_and(|r| f(r)));
        let other = if has(&|r| r.to_ascii_lowercase().ends_with(".dll")) {
            Some("Windows")
        } else if has(&|r| r.ends_with(".dylib")) {
            Some("a Mac")
        } else if has(&|r| r.contains(".so")) {
            Some("Linux")
        } else {
            None
        };
        let here = if cfg!(windows) { "Windows" } else if cfg!(target_os = "macos") { "a Mac" } else { "Linux" };
        return Err(match other {
            Some(o) => format!("This package is for {o}: this computer needs the one for {here}"),
            None => "The package has no libraries in it".into(),
        });
    }
    let cuda = names.iter().any(|n| n.contains("torch_cuda"));
    Ok(if cuda { Kind::Nvidia } else if cfg!(target_os = "macos") { Kind::Mac } else { Kind::Cpu })
}

/// After unpacking: `addon.json` written, or what was left half done cleared away.
fn finish(result: Result<(), String>, kind: Kind, folder: &Path) -> Result<Addon, String> {
    match result {
        Ok(()) => {
            let a = Addon { kind, libtorch: LIBTORCH.into(), folder: folder.to_path_buf() };
            let json = serde_json::to_string_pretty(&a).map_err(|e| e.to_string())?;
            std::fs::write(folder.join("addon.json"), json).map_err(|e| format!("{}: {e}", folder.display()))?;
            Ok(a)
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(folder.join("lib.part"));
            Err(e)
        }
    }
}

fn download(p: &Package, to: &Path, pr: &Progress) -> Result<(), String> {
    *pr.stage.lock().unwrap() = "Downloading".into();
    pr.total.store(p.download, Ordering::Relaxed);
    pr.done.store(0, Ordering::Relaxed);
    // Without these a stalled connection waits for ever, and Cancel (checked between reads) with
    // it. Each read may take this long: a slow line still finishes, a dead one ends with a message.
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_resolve(Some(std::time::Duration::from_secs(30)))
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .timeout_per_read(Some(std::time::Duration::from_secs(30)))
        .build()
        .into();
    let resp = agent.get(p.url).call().map_err(|e| format!("Can't download from pytorch.org: {e}"))?;
    if let Some(n) = resp.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|v| v.parse::<u64>().ok()) {
        pr.total.store(n, Ordering::Relaxed);
    }
    let mut body = resp.into_body();
    let mut r = body.as_reader();
    let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(to).map_err(|e| format!("{}: {e}", to.display()))?);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if pr.cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let n = r.read(&mut buf).map_err(|e| format!("The download broke off: {e}"))?;
        if n == 0 {
            break;
        }
        f.write_all(&buf[..n]).map_err(|e| format!("Can't write the download (is the disk full?): {e}"))?;
        pr.done.fetch_add(n as u64, Ordering::Relaxed);
    }
    f.flush().map_err(|e| format!("Can't write the download: {e}"))?;
    let (done, total) = (pr.done.load(Ordering::Relaxed), pr.total.load(Ordering::Relaxed));
    if done != total {
        return Err(format!("The download stopped early ({done} of {total} bytes)"));
    }
    Ok(())
}

/// Unpack the libraries into `lib.part`, each checked against the package's own checksum, then
/// put them in place as `lib`.
fn unpack(zip_path: &Path, folder: &Path, pr: &Progress) -> Result<(), String> {
    let file = std::fs::File::open(zip_path).map_err(|e| format!("{}: {e}", zip_path.display()))?;
    let mut z = zip::ZipArchive::new(std::io::BufReader::new(file)).map_err(|e| format!("The download isn't a whole package: {e}"))?;
    let names: Vec<(usize, String)> = (0..z.len()).filter_map(|i| z.by_index_raw(i).ok().and_then(|e| wanted(e.name()).map(|n| (i, n.to_string())))).collect();
    if names.is_empty() {
        return Err("The package has no libraries in it".into());
    }
    let part = folder.join("lib.part");
    let _ = std::fs::remove_dir_all(&part);
    std::fs::create_dir_all(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    *pr.stage.lock().unwrap() = "Unpacking".into();
    let total: u64 = names.iter().filter_map(|(i, _)| z.by_index_raw(*i).ok().map(|e| e.size())).sum();
    pr.total.store(total, Ordering::Relaxed);
    pr.done.store(0, Ordering::Relaxed);
    let mut buf = vec![0u8; 1 << 20];
    for (i, name) in &names {
        if pr.cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let mut e = z.by_index(*i).map_err(|e| e.to_string())?;
        let out = part.join(name);
        let mut f = std::io::BufWriter::new(std::fs::File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?);
        // Reading to the end checks the file against the package's CRC.
        loop {
            let n = e.read(&mut buf).map_err(|e| format!("{name} in the package is damaged: {e}"))?;
            if n == 0 {
                break;
            }
            f.write_all(&buf[..n]).map_err(|e| format!("Can't write {name} (is the disk full?): {e}"))?;
            pr.done.fetch_add(n as u64, Ordering::Relaxed);
        }
        f.flush().map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o755));
        }
    }
    let lib = folder.join("lib");
    let _ = std::fs::remove_dir_all(&lib);
    std::fs::rename(&part, &lib).map_err(|e| format!("{}: {e}", lib.display()))
}

/// Delete an installed add-on: its libraries and `addon.json`, and its folder if nothing else
/// is in it.
pub fn remove(a: &Addon) -> Result<(), String> {
    std::fs::remove_dir_all(a.lib()).map_err(|e| format!("{}: {e}", a.lib().display()))?;
    let _ = std::fs::remove_file(a.folder.join("addon.json"));
    let _ = std::fs::remove_dir(&a.folder);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_libraries_are_kept() {
        let ext = if cfg!(windows) { "dll" } else if cfg!(target_os = "macos") { "dylib" } else { "so" };
        assert_eq!(wanted(&format!("libtorch/lib/torch_cpu.{ext}")), Some(format!("torch_cpu.{ext}").as_str()));
        assert_eq!(wanted("libtorch/lib/torch_cpu.lib"), None);
        assert_eq!(wanted("libtorch/include/torch/torch.h"), None);
        assert_eq!(wanted(&format!("libtorch/lib/sub/x.{ext}")), None);
        assert_eq!(wanted("libtorch/lib/"), None);
        // Names that would leave the add-on's folder.
        for bad in ["..\\..\\x", "..", "C:x", "a\\b"] {
            assert_eq!(wanted(&format!("libtorch/lib/{bad}.{ext}")), None, "{bad}");
        }
    }

    /// A package as pytorch.org's: its version file and one library.
    fn package(path: &Path, version: &str, lib: &str) {
        let mut z = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        let o = zip::write::FileOptions::default();
        z.start_file("libtorch/build-version", o).unwrap();
        z.write_all(version.as_bytes()).unwrap();
        z.start_file(format!("libtorch/lib/{lib}"), o).unwrap();
        z.write_all(b"library").unwrap();
        z.start_file("libtorch/include/torch.h", o).unwrap();
        z.write_all(b"header").unwrap();
        z.finish().unwrap();
    }

    #[test]
    fn a_package_brought_from_another_computer_installs() {
        let ext = if cfg!(windows) { "dll" } else if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let d = std::env::temp_dir().join(format!("stem_addon_file_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let (zip, folder) = (d.join("libtorch.zip"), d.join("Noise2Void add-on"));
        package(&zip, &format!("{LIBTORCH}+cu128"), &format!("torch_cuda.{ext}"));
        let a = install_from_file(&zip, &folder, &Progress::default()).unwrap();
        assert_eq!(a.kind, Kind::Nvidia);
        assert!(folder.join("lib").join(format!("torch_cuda.{ext}")).is_file());
        assert!(!folder.join("lib").join("torch.h").exists());
        assert_eq!(read(&folder).map(|x| x.kind), Some(Kind::Nvidia));
        // Another version is refused, and leaves what is installed alone.
        let old = d.join("old.zip");
        package(&old, "2.4.1+cpu", &format!("torch_cpu.{ext}"));
        let e = install_from_file(&old, &folder, &Progress::default()).unwrap_err();
        assert!(e.contains("2.4.1") && e.contains(LIBTORCH), "{e}");
        assert!(folder.join("lib").join(format!("torch_cuda.{ext}")).is_file());
        // Another system's package says so.
        let (other, name) = if cfg!(windows) { ("libtorch_cpu.so", "Linux") } else { ("torch_cpu.dll", "Windows") };
        let foreign = d.join("foreign.zip");
        package(&foreign, &format!("{LIBTORCH}+cpu"), other);
        let e = install_from_file(&foreign, &folder, &Progress::default()).unwrap_err();
        assert!(e.contains(&format!("for {name}")), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn this_computer_has_a_package_and_a_suggestion() {
        if cfg!(any(windows, all(target_os = "linux", target_arch = "x86_64"))) {
            assert_eq!(suggested(Some("NVIDIA GeForce RTX 4080 SUPER")).unwrap().kind, Kind::Nvidia);
            assert_eq!(suggested(None).unwrap().kind, Kind::Cpu);
            assert!(unsupported().is_none());
        }
        for p in packages() {
            assert!(p.url.starts_with("https://download-r2.pytorch.org/libtorch/") && p.url.contains(LIBTORCH));
        }
    }
}
