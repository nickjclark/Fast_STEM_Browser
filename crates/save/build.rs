//! With the `mp4` feature: finds x264 and builds the small C file that calls it
//! (src/x264_shim.c). x264 is linked into the program, so users install nothing.
//!
//! Where x264 is looked for, in order:
//! - `X264_DIR`: a folder with `include/x264.h` and `lib/` (libx264.a, or x264.lib / libx264.lib
//!   on Windows);
//! - on Windows, vcpkg's copy: `VCPKG_ROOT` (or `VCPKG_INSTALLATION_ROOT`, set on GitHub's
//!   machines), `installed/x64-windows-static-md`, or `x64-windows-static` when the C runtime is
//!   built in (`-C target-feature=+crt-static`, as scripts/build_share.ps1 does);
//! - elsewhere, pkg-config (`x264`), then Homebrew (`brew --prefix x264`).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "mp4")]
    x264::build();
}

#[cfg(feature = "mp4")]
mod x264 {
    use std::env;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    pub fn build() {
        for v in ["X264_DIR", "VCPKG_ROOT", "VCPKG_INSTALLATION_ROOT", "PKG_CONFIG_PATH"] {
            println!("cargo:rerun-if-env-changed={v}");
        }
        println!("cargo:rerun-if-changed=src/x264_shim.c");
        let windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
        let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
        let Some((include, lib)) = find(windows) else { missing("x264 wasn't found") };
        if !include.join("x264.h").is_file() {
            missing(&format!("no x264.h in {}", include.display()));
        }
        // A copy of the library on its own in the build folder, so the folder it came from (a
        // system or Homebrew folder) isn't searched for any other library.
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("x264");
        std::fs::create_dir_all(&out).unwrap();
        let names: &[&str] = if msvc { &["x264.lib", "libx264.lib"] } else { &["libx264.a"] };
        match names.iter().map(|n| lib.join(n)).find(|p| p.is_file()) {
            Some(found) => {
                let copy = out.join(if msvc { "x264.lib" } else { "libx264.a" });
                std::fs::copy(&found, &copy).unwrap_or_else(|e| missing(&format!("can't copy {}: {e}", found.display())));
                println!("cargo:rustc-link-search=native={}", out.display());
                println!("cargo:rustc-link-lib=static=x264");
            }
            None if !windows => {
                println!("cargo:warning=No libx264.a in {}: x264 is linked as a shared library, which the program then needs when it runs", lib.display());
                println!("cargo:rustc-link-search=native={}", lib.display());
                println!("cargo:rustc-link-lib=x264");
            }
            None => missing(&format!("no x264.lib in {}", lib.display())),
        }
        if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
            for l in ["pthread", "m", "dl"] {
                println!("cargo:rustc-link-lib={l}");
            }
        }
        cc::Build::new().file("src/x264_shim.c").include(&include).warnings(false).compile("fsb_x264_shim");
    }

    /// x264's include and library folders.
    fn find(windows: bool) -> Option<(PathBuf, PathBuf)> {
        if let Some(d) = env::var_os("X264_DIR") {
            let d = PathBuf::from(d);
            return Some((d.join("include"), d.join("lib")));
        }
        if windows {
            let root = env::var_os("VCPKG_ROOT").or_else(|| env::var_os("VCPKG_INSTALLATION_ROOT"))?;
            let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
                Ok("aarch64") => "arm64",
                Ok("x86") => "x86",
                _ => "x64",
            };
            let crt_static = env::var("CARGO_CFG_TARGET_FEATURE").is_ok_and(|f| f.split(',').any(|x| x == "crt-static"));
            let triplet = format!("{arch}-windows-static{}", if crt_static { "" } else { "-md" });
            let d = Path::new(&root).join("installed").join(&triplet);
            if !d.join("include/x264.h").is_file() {
                missing(&format!("vcpkg at {} has no x264 for {triplet}: run  vcpkg install x264:{triplet}", Path::new(&root).display()));
            }
            return Some((d.join("include"), d.join("lib")));
        }
        let var = |v: &str| {
            let o = Command::new("pkg-config").args([&format!("--variable={v}"), "x264"]).output().ok().filter(|o| o.status.success())?;
            let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
            (!s.is_empty()).then(|| PathBuf::from(s))
        };
        if let (Some(i), Some(l)) = (var("includedir"), var("libdir")) {
            return Some((i, l));
        }
        let o = Command::new("brew").args(["--prefix", "x264"]).output().ok().filter(|o| o.status.success())?;
        let d = PathBuf::from(String::from_utf8_lossy(&o.stdout).trim());
        d.join("include/x264.h").is_file().then(|| (d.join("include"), d.join("lib")))
    }

    fn missing(why: &str) -> ! {
        eprintln!(
            "\nMP4 saving (the `mp4` feature) needs x264: {why}.\n\
             \x20 Windows: vcpkg install x264:x64-windows-static-md x264:x64-windows-static, and set VCPKG_ROOT to vcpkg's folder\n\
             \x20 macOS:   brew install x264\n\
             \x20 Ubuntu:  sudo apt install libx264-dev pkg-config\n\
             \x20 Or set X264_DIR to a folder with include/x264.h and lib/.\n\
             See docs/windows_build.md, docs/mac_build.md or docs/linux_build.md. Without x264, build without `--features mp4`.\n"
        );
        std::process::exit(1);
    }
}
