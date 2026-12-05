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
