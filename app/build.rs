//! Built into the program: the commit it was built from (shown in About and recorded in saved
//! files), and on Windows the icon and the version details Explorer shows.

use std::path::Path;
use std::process::Command;

fn main() {
    commit();
    #[cfg(windows)]
    windows_resources();
}

/// `FSB_COMMIT`: the short commit, with "+" when there were changes not yet committed; "unknown"
/// outside a git checkout (a source download).
fn commit() {
    let git = |args: &[&str]| {
        Command::new("git").args(args).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let commit = match git(&["rev-parse", "--short=9", "HEAD"]) {
        Some(c) if !c.is_empty() => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            if dirty { format!("{c}+") } else { c }
        }
        _ => "unknown".to_string(),
    };
    println!("cargo:rustc-env=FSB_COMMIT={commit}");
    // Built again when the commit changes; not on every edit (that would rebuild the window's
    // code each time a file is saved).
    if let Some(dir) = git(&["rev-parse", "--absolute-git-dir"]) {
        let head = Path::new(&dir).join("HEAD");
        println!("cargo:rerun-if-changed={}", head.display());
        if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) {
            println!("cargo:rerun-if-changed={}", Path::new(&dir).join(r).display());
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
}

#[cfg(windows)]
fn windows_resources() {
    let icon = "../assets/icon/icon.ico";
    println!("cargo:rerun-if-changed={icon}");
    let mut res = winresource::WindowsResource::new();
    res.set_icon(icon);
    res.set("ProductName", "Fast STEM Browser");
    res.set("FileDescription", "Fast STEM Browser");
    res.set("LegalCopyright", "GPL-3.0-or-later");
    res.compile().expect("Windows resources (icon): is the Windows SDK's rc.exe installed?");
}
