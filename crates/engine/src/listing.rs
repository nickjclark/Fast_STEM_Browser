//! Folder listing, cloud (online-only) detection and folder watching by polling.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use crate::reader::is_image_file;
use crate::thumb::fnv;

#[derive(Debug)]
pub struct Entry {
    pub path: PathBuf,
    pub name: String,
    /// Folder relative to the listed folder ("" when not listing subfolders).
    pub sub: String,
    pub size: u64,
    /// Modified time, ns since 1970.
    pub mtime: u64,
    /// Dropbox / OneDrive placeholder: opening it would download it.
    pub online: bool,
    /// Path + size + modified time: changes whenever the file does.
    pub key: u64,
}

#[cfg(windows)]
pub(crate) fn online_only(m: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    // RECALL_ON_DATA_ACCESS | RECALL_ON_OPEN | OFFLINE
    m.file_attributes() & (0x0040_0000 | 0x0004_0000 | 0x0000_1000) != 0
}
#[cfg(target_os = "macos")]
pub(crate) fn online_only(m: &fs::Metadata) -> bool {
    use std::os::macos::fs::MetadataExt;
    // SF_DATALESS: a cloud placeholder (Dropbox, iCloud); reading it downloads it.
    m.st_flags() & 0x4000_0000 != 0
}
#[cfg(not(any(windows, target_os = "macos")))]
pub(crate) fn online_only(_: &fs::Metadata) -> bool {
    false
}

pub struct Listing {
    pub files: Vec<Arc<Entry>>,
    pub dirs: Vec<PathBuf>,
}

/// An error that means the drive couldn't be read, not that something was taken away or is
/// closed to us.
fn unreadable(e: &std::io::Error) -> bool {
    !matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied)
}

/// Walk `dir` into `files` and `dirs`. False when part of it couldn't be read (a network share
/// dropping part-way): the listing is then not to be taken as files removed.
fn walk(root: &Path, dir: &Path, recursive: bool, keep_going: &dyn Fn() -> bool, files: &mut Vec<Arc<Entry>>, dirs: &mut Vec<PathBuf>) -> bool {
    if !keep_going() {
        return true;
    }
    let rd = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => return !unreadable(&e),
    };
    let mut whole = true;
    for e in rd {
        let e = match e {
            Ok(e) => e,
            Err(err) => {
                whole &= !unreadable(&err);
                continue;
            }
        };
        // On Windows the directory listing already carries size, times and attributes.
        let m = match e.metadata() {
            Ok(m) => m,
            Err(err) => {
                whole &= !unreadable(&err);
                continue;
            }
        };
        let p = e.path();
        if m.is_dir() {
            if dir == root {
                dirs.push(p.clone());
            }
            if recursive {
                whole &= walk(root, &p, true, keep_going, files, dirs);
            }
        } else if is_image_file(&p) {
            let mtime = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64);
            let ps = p.to_string_lossy();
            let key = fnv(&[ps.as_bytes(), &m.len().to_le_bytes(), &mtime.to_le_bytes()]);
            let sub = p.parent().and_then(|q| q.strip_prefix(root).ok()).map(|q| q.to_string_lossy().into_owned()).unwrap_or_default();
            files.push(Arc::new(Entry {
                name: e.file_name().to_string_lossy().into_owned(),
                sub,
                size: m.len(),
                mtime,
                online: online_only(&m),
                key,
                path: p,
            }));
        }
    }
    whole
}

/// Image files in `dir` (and its subfolders if `recursive`), sorted by folder then name,
/// plus the subfolders of `dir` itself.
pub fn list(dir: &Path, recursive: bool) -> Listing {
    list_while(dir, recursive, &|| true).expect("never called off")
}

/// As `list`, but gives up and returns None once `keep_going` says false (the user has moved on
/// from a folder that takes a long time to walk).
pub fn list_while(dir: &Path, recursive: bool, keep_going: &dyn Fn() -> bool) -> Option<Listing> {
    list_whole(dir, recursive, keep_going).map(|(l, _)| l)
}

/// As `list_while`, also saying whether all of it could be read.
fn list_whole(dir: &Path, recursive: bool, keep_going: &dyn Fn() -> bool) -> Option<(Listing, bool)> {
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    let whole = walk(dir, dir, recursive, keep_going, &mut files, &mut dirs);
    if !keep_going() {
        return None;
    }
    // Each name's sort key made once, not at every comparison (a folder of 100,000 files took
    // about a second, and the folder watcher sorts again at every change).
    files.sort_by_cached_key(|a| (a.sub.clone(), natural(&a.name)));
    dirs.sort_by_cached_key(|d| natural(&d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()));
    Some((Listing { files, dirs }, whole))
}

/// Subfolders only (for the folder tree).
pub fn subdirs(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .map(|rd| rd.flatten().filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false)).map(|e| e.path()).collect())
        .unwrap_or_default();
    v.sort_by_cached_key(|d| natural(&d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()));
    v
}

/// Sort key that orders "img2" before "img10".
pub fn natural(s: &str) -> Vec<(u8, u64, String)> {
    let mut out = Vec::new();
    let mut num = String::new();
    let mut txt = String::new();
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !txt.is_empty() {
                out.push((1, 0, std::mem::take(&mut txt).to_lowercase()));
            }
            num.push(c);
        } else {
            if !num.is_empty() {
                out.push((0, num.parse().unwrap_or(u64::MAX), std::mem::take(&mut num)));
            }
            txt.push(c);
        }
    }
    if !num.is_empty() {
        out.push((0, num.parse().unwrap_or(u64::MAX), num));
    }
    if !txt.is_empty() {
        out.push((1, 0, txt.to_lowercase()));
    }
    out
}

/// Polls a folder (listing is a few ms). New files are only shown once their size and time
/// have stayed the same between two polls, so a file still being written by the microscope
/// software is not read half-finished.
pub struct Watch {
    pub dir: PathBuf,
    pub recursive: bool,
    shown: HashMap<PathBuf, (u64, u64)>,
    pending: HashMap<PathBuf, (u64, u64)>,
    dirs: Vec<PathBuf>,
}

impl Watch {
    pub fn new(dir: PathBuf, recursive: bool, first: &Listing) -> Self {
        let shown = first.files.iter().map(|e| (e.path.clone(), (e.size, e.mtime))).collect();
        Watch { dir, recursive, shown, pending: HashMap::new(), dirs: first.dirs.clone() }
    }

    /// A new listing when something changed (stable new files, changed or removed files). An
    /// error when part of the folder couldn't be read: nothing is taken as removed then.
    pub fn poll(&mut self) -> Result<Option<Listing>, String> {
        let (l, whole) = list_whole(&self.dir, self.recursive, &|| true).expect("never called off");
        if !whole {
            return Err("Part of the folder can't be read".into());
        }
        let mut changed = false;
        let mut keep = Vec::with_capacity(l.files.len());
        let mut seen = HashMap::with_capacity(l.files.len());
        let mut pending = HashMap::new();
        for e in l.files {
            let st = (e.size, e.mtime);
            seen.insert(e.path.clone(), st);
            match self.shown.get(&e.path) {
                Some(s) if *s == st => keep.push(e),
                _ => {
                    if self.pending.get(&e.path) == Some(&st) {
                        changed = true;
                        keep.push(e);
                    } else {
                        pending.insert(e.path.clone(), st);
                        // A shown file that is changing stays shown (with its old picture)
                        // until it settles.
                        if self.shown.contains_key(&e.path) {
                            keep.push(e);
                        }
                    }
                }
            }
        }
        if self.shown.keys().any(|p| !seen.contains_key(p)) {
            changed = true;
        }
        self.pending = pending;
        if l.dirs != self.dirs {
            self.dirs = l.dirs.clone();
            changed = true;
        }
        if changed {
            self.shown = keep.iter().map(|e| (e.path.clone(), (e.size, e.mtime))).collect();
            Ok(Some(Listing { files: keep, dirs: l.dirs }))
        } else {
            Ok(None)
        }
    }
}
