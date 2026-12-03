//! Folder listing, cloud (online-only) detection and folder watching by polling.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, UNIX_EPOCH};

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

/// The key a listing gives the file at `path`, as it is now: None if it can't be looked at.
pub fn key_of(path: &Path) -> Option<u64> {
    let m = fs::metadata(path).ok()?;
    let mtime = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64);
    Some(fnv(&[path.to_string_lossy().as_bytes(), &m.len().to_le_bytes(), &mtime.to_le_bytes()]))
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

/// A name no one means to open: dot files (the Mac's `._` companions among them), the Mac's
/// `__MACOSX` folder in unpacked archives, and Windows' recycle bin.
fn hidden_name(name: &std::ffi::OsStr) -> bool {
    let n = name.to_string_lossy();
    n.starts_with('.') || n == "__MACOSX" || n.eq_ignore_ascii_case("$RECYCLE.BIN")
}

/// Marked hidden or system on Windows (System Volume Information, the recycle bin).
#[cfg(windows)]
fn hidden_attributes(m: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    // FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM
    m.file_attributes() & 0x6 != 0
}
#[cfg(not(windows))]
fn hidden_attributes(_: &fs::Metadata) -> bool {
    false
}

/// An error that means the drive couldn't be read, not that something was taken away or is
/// closed to us.
fn unreadable(e: &std::io::Error) -> bool {
    !matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied)
}

/// Walk `dir` into `files` and `dirs`, and into `failed` each folder or entry that couldn't be
/// read (a network share dropping part-way, an online-only subfolder while Dropbox isn't running,
/// a link to a share that's gone): what was there is not to be taken as removed.
fn walk(root: &Path, dir: &Path, recursive: bool, keep_going: &dyn Fn() -> bool, files: &mut Vec<Arc<Entry>>, dirs: &mut Vec<PathBuf>, failed: &mut Vec<PathBuf>) {
    if !keep_going() {
        return;
    }
    let rd = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            if unreadable(&e) {
                failed.push(dir.to_path_buf());
            }
            return;
        }
    };
    for e in rd {
        let e = match e {
            Ok(e) => e,
            // The folder's listing broke off: what is missing from it can't be told.
            Err(err) => {
                if unreadable(&err) {
                    failed.push(dir.to_path_buf());
                }
                break;
            }
        };
        if hidden_name(&e.file_name()) {
            continue;
        }
        // A plain file that isn't an image is passed over by its name, without asking the disk
        // about it: the entry's type comes with the listing, but on Mac and Linux its size and
        // times are one more call each (slow on a network share, at every look for new files).
        if e.file_type().is_ok_and(|t| t.is_file()) && !is_image_file(Path::new(&e.file_name())) {
            continue;
        }
        // On Windows the directory listing already carries size, times and attributes.
        let m = match e.metadata() {
            Ok(m) => m,
            Err(err) => {
                if unreadable(&err) {
                    failed.push(e.path());
                }
                continue;
            }
        };
        if hidden_attributes(&m) {
            continue;
        }
        let p = e.path();
        if m.is_dir() {
            if dir == root {
                dirs.push(p.clone());
            }
            if recursive {
                walk(root, &p, true, keep_going, files, dirs, failed);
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

/// As `list_while`, also giving the folders and entries that couldn't be read (`walk`).
fn list_whole(dir: &Path, recursive: bool, keep_going: &dyn Fn() -> bool) -> Option<(Listing, Vec<PathBuf>)> {
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    let mut failed = Vec::new();
    walk(dir, dir, recursive, keep_going, &mut files, &mut dirs, &mut failed);
    if !keep_going() {
        return None;
    }
    sort_files(&mut files);
    sort_dirs(&mut dirs);
    Some((Listing { files, dirs }, failed))
}

/// By folder, then name, both in natural order ("run2" before "run10"). Each name's sort key is
/// made once, not at every comparison (a folder of 100,000 files took about a second, and the
/// folder watcher sorts again at every change).
fn sort_files(files: &mut [Arc<Entry>]) {
    files.sort_by_cached_key(|a| (a.sub.split(['/', '\\']).map(natural).collect::<Vec<_>>(), natural(&a.name)));
}

fn sort_dirs(dirs: &mut [PathBuf]) {
    dirs.sort_by_cached_key(|d| natural(&d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()));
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

/// File system types of network drives (Linux's mount table, a Mac's `mount`).
#[cfg_attr(windows, allow(dead_code))]
const NETWORK_FS: &[&str] = &["nfs", "nfs4", "cifs", "smb3", "smbfs", "smb2", "afpfs", "webdav", "sshfs", "fuse.sshfs", "9p", "ceph", "glusterfs", "fuse.glusterfs", "lustre"];

/// Whether `path` is on a network drive: a share, or a drive letter mapped to one.
#[cfg(windows)]
pub fn on_network(path: &Path) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Component, Prefix};
    const DRIVE_REMOTE: u32 = 4;
    let p = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let Some(Component::Prefix(x)) = p.components().next() else { return false };
    match x.kind() {
        Prefix::UNC(..) | Prefix::VerbatimUNC(..) => true,
        Prefix::Disk(d) | Prefix::VerbatimDisk(d) => {
            let root: Vec<u16> = std::ffi::OsString::from(format!("{}:\\", d as char)).encode_wide().chain(Some(0)).collect();
            // SAFETY: a plain call with a nul-terminated string made here.
            unsafe { windows_sys::Win32::Storage::FileSystem::GetDriveTypeW(root.as_ptr()) == DRIVE_REMOTE }
        }
        _ => false,
    }
}
#[cfg(target_os = "linux")]
pub fn on_network(path: &Path) -> bool {
    let p = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    fs::read_to_string("/proc/self/mounts").ok().and_then(|m| mount_type(&linux_mounts(&m), &p)).is_some_and(|t| NETWORK_FS.contains(&t.as_str()))
}
#[cfg(target_os = "macos")]
pub fn on_network(path: &Path) -> bool {
    let p = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let out = std::process::Command::new("/sbin/mount").output().ok();
    out.and_then(|o| mount_type(&mac_mounts(&String::from_utf8_lossy(&o.stdout)), &p)).is_some_and(|t| NETWORK_FS.contains(&t.as_str()))
}
#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
pub fn on_network(_: &Path) -> bool {
    false
}

/// (mount point, type) from Linux's mount table: "device point type options 0 0", spaces in
/// the point written \040.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn linux_mounts(text: &str) -> Vec<(PathBuf, String)> {
    text.lines()
        .filter_map(|l| {
            let mut f = l.split_whitespace();
            let (_, at, ty) = (f.next()?, f.next()?, f.next()?);
            Some((PathBuf::from(at.replace("\\040", " ").replace("\\011", "\t")), ty.to_string()))
        })
        .collect()
}

/// (mount point, type) from a Mac's `mount`: "device on point (type, options...)".
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn mac_mounts(text: &str) -> Vec<(PathBuf, String)> {
    text.lines()
        .filter_map(|l| {
            let (_, rest) = l.split_once(" on ")?;
            let i = rest.rfind(" (")?;
            Some((PathBuf::from(&rest[..i]), rest[i + 2..].split([',', ')']).next()?.trim().to_string()))
        })
        .collect()
}

/// The type of the mount that holds `path`: the deepest mount point it is under.
#[cfg_attr(windows, allow(dead_code))]
fn mount_type(mounts: &[(PathBuf, String)], path: &Path) -> Option<String> {
    mounts.iter().filter(|(at, _)| path.starts_with(at)).max_by_key(|(at, _)| at.as_os_str().len()).map(|(_, t)| t.clone())
}

/// How long a new or changed file must stay the same before the watcher passes it on, beyond
/// one poll: on a network drive longer than its own caching of file sizes (3 to 10 s for SMB
/// and NFS), during which a file still growing looked unchanged.
pub fn settle_time(dir: &Path) -> Duration {
    if on_network(dir) { Duration::from_secs(12) } else { Duration::ZERO }
}

/// Polls a folder (listing is a few ms). New files are only shown once their size and time
/// have stayed the same between two polls (and for `settle_time`), so a file still being written
/// by the microscope software is not read half-finished.
pub struct Watch {
    pub dir: PathBuf,
    pub recursive: bool,
    /// The entries last handed to the window.
    shown: HashMap<PathBuf, Arc<Entry>>,
    /// Files new or changing: their size and time, and since when they have been so.
    pending: HashMap<PathBuf, ((u64, u64), Instant)>,
    dirs: Vec<PathBuf>,
    settle: Duration,
}

impl Watch {
    pub fn new(dir: PathBuf, recursive: bool, first: &Listing) -> Self {
        let shown = first.files.iter().map(|e| (e.path.clone(), e.clone())).collect();
        let settle = settle_time(&dir);
        Watch { dir, recursive, shown, pending: HashMap::new(), dirs: first.dirs.clone(), settle }
    }

    /// A new listing when something changed (stable new files, changed or removed files). An
    /// error when the folder itself couldn't be read. A subfolder or entry that couldn't be read
    /// keeps what was shown of it, and the rest is kept up to date: one that failed every time
    /// (a link to a share that's gone) stopped all updates before.
    pub fn poll(&mut self) -> Result<Option<Listing>, String> {
        let (l, failed) = list_whole(&self.dir, self.recursive, &|| true).expect("never called off");
        self.take(l, &failed, Instant::now())
    }

    fn take(&mut self, l: Listing, failed: &[PathBuf], now: Instant) -> Result<Option<Listing>, String> {
        if failed.contains(&self.dir) {
            return Err("The folder can't be read".into());
        }
        let mut changed = false;
        let mut keep = Vec::with_capacity(l.files.len());
        let mut seen = std::collections::HashSet::with_capacity(l.files.len());
        let mut pending = HashMap::new();
        for e in l.files {
            let st = (e.size, e.mtime);
            seen.insert(e.path.clone());
            let shown = self.shown.get(&e.path);
            if shown.is_some_and(|s| (s.size, s.mtime) == st) {
                keep.push(e);
            } else if self.pending.get(&e.path).is_some_and(|(s, since)| *s == st && now.duration_since(*since) >= self.settle) {
                changed = true;
                keep.push(e);
            } else {
                let since = self.pending.get(&e.path).filter(|(s, _)| *s == st).map_or(now, |(_, t)| *t);
                pending.insert(e.path.clone(), (st, since));
                // A shown file that is changing stays as it was shown until it settles: its new
                // entry would have the window read it half-written whenever another file settled
                // in the same poll.
                if let Some(s) = shown {
                    keep.push(s.clone());
                }
            }
        }
        // What couldn't be read this time stays as it was.
        let lost = |p: &Path| failed.iter().any(|f| p.starts_with(f));
        let mut held = false;
        for (p, e) in &self.shown {
            if !seen.contains(p) {
                if lost(p) {
                    keep.push(e.clone());
                    held = true;
                } else {
                    changed = true;
                }
            }
        }
        if held {
            sort_files(&mut keep);
        }
        self.pending = pending;
        let mut dirs = l.dirs;
        let before = dirs.len();
        dirs.extend(self.dirs.iter().filter(|d| failed.contains(d) && !dirs.contains(d)).cloned().collect::<Vec<_>>());
        if dirs.len() > before {
            sort_dirs(&mut dirs);
        }
        if dirs != self.dirs {
            self.dirs = dirs.clone();
            changed = true;
        }
        if changed {
            self.shown = keep.iter().map(|e| (e.path.clone(), e.clone())).collect();
            Ok(Some(Listing { files: keep, dirs }))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(path: &str, size: u64, mtime: u64) -> Arc<Entry> {
        let p = PathBuf::from(path);
        let sub = p.parent().and_then(|q| q.strip_prefix("/top").ok()).map(|q| q.to_string_lossy().into_owned()).unwrap_or_default();
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        Arc::new(Entry { key: fnv(&[path.as_bytes(), &size.to_le_bytes(), &mtime.to_le_bytes()]), path: p, name, sub, size, mtime, online: false })
    }

    fn listing(files: &[&Arc<Entry>], dirs: &[&str]) -> Listing {
        Listing { files: files.iter().map(|e| (*e).clone()).collect(), dirs: dirs.iter().map(PathBuf::from).collect() }
    }

    fn names(l: &Listing) -> Vec<(String, u64)> {
        l.files.iter().map(|e| (e.name.clone(), e.size)).collect()
    }

    #[test]
    fn a_subfolder_that_cant_be_read_keeps_its_files_and_the_rest_still_updates() {
        let (a, b) = (entry("/top/a.tif", 10, 1), entry("/top/cloud/b.tif", 20, 1));
        let mut w = Watch::new("/top".into(), true, &listing(&[&a, &b], &["/top/cloud"]));
        let failed = vec![PathBuf::from("/top/cloud")];
        // Every poll fails on the subfolder; a new file in the folder still comes through.
        let c = entry("/top/c.tif", 30, 1);
        assert!(w.take(listing(&[&a, &c], &["/top/cloud"]), &failed, Instant::now()).unwrap().is_none(), "not settled yet");
        let l = w.take(listing(&[&a, &c], &["/top/cloud"]), &failed, Instant::now()).unwrap().expect("c settled");
        assert_eq!(names(&l), [("a.tif".into(), 10), ("c.tif".into(), 30), ("b.tif".into(), 20)]);
        assert!(w.take(listing(&[&a, &c], &["/top/cloud"]), &failed, Instant::now()).unwrap().is_none());
        // Gone for real once the subfolder reads again without it.
        let l = w.take(listing(&[&a, &c], &["/top/cloud"]), &[], Instant::now()).unwrap().expect("b removed");
        assert_eq!(names(&l), [("a.tif".into(), 10), ("c.tif".into(), 30)]);
        // A subfolder of the folder that can't be looked up stays in the folder list.
        let l = w.take(listing(&[&a, &c], &[]), &[PathBuf::from("/top/cloud")], Instant::now()).unwrap();
        assert!(l.is_none());
        // The folder itself: an error.
        assert!(w.take(listing(&[], &[]), &[PathBuf::from("/top")], Instant::now()).is_err());
    }

    #[test]
    fn on_a_network_drive_a_file_must_stay_the_same_for_a_while() {
        let a = entry("/top/a.tif", 10, 1);
        let mut w = Watch::new("/top".into(), false, &listing(&[], &[]));
        w.settle = Duration::from_secs(12);
        let t0 = Instant::now();
        assert!(w.take(listing(&[&a], &[]), &[], t0).unwrap().is_none());
        // Unchanged at the next poll, but the drive's cache may be hiding its growth.
        assert!(w.take(listing(&[&a], &[]), &[], t0 + Duration::from_secs(5)).unwrap().is_none());
        assert!(w.take(listing(&[&a], &[]), &[], t0 + Duration::from_secs(13)).unwrap().is_some());
    }

    #[test]
    fn mount_tables_give_the_drive_a_folder_is_on() {
        let linux = "/dev/nvme0n1p2 / ext4 rw 0 0\nserver:/data /mnt/my\\040data nfs4 rw 0 0\n//nas/scans /mnt/scans cifs rw 0 0\n";
        let m = linux_mounts(linux);
        assert_eq!(mount_type(&m, Path::new("/mnt/my data/run1")).as_deref(), Some("nfs4"));
        assert_eq!(mount_type(&m, Path::new("/mnt/scans/a.tif")).as_deref(), Some("cifs"));
        assert_eq!(mount_type(&m, Path::new("/home/nick")).as_deref(), Some("ext4"));
        let mac = "/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)\n//nick@nas._smb._tcp.local/scans on /Volumes/scans (smbfs, nodev, nosuid, mounted by nick)\n";
        let m = mac_mounts(mac);
        assert_eq!(mount_type(&m, Path::new("/Volumes/scans/x")).as_deref(), Some("smbfs"));
        assert_eq!(mount_type(&m, Path::new("/Users/nick")).as_deref(), Some("apfs"));
        assert!(NETWORK_FS.contains(&"smbfs") && !NETWORK_FS.contains(&"apfs"));
    }

    #[test]
    fn hidden_entries_are_left_out_and_subfolders_sort_naturally_in_the_list() {
        let dir = std::env::temp_dir().join(format!("stem_listing_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for sub in ["run10", "run2", "__MACOSX", ".hidden"] {
            fs::create_dir_all(dir.join(sub)).unwrap();
            fs::write(dir.join(sub).join("a.tif"), b"x").unwrap();
        }
        fs::write(dir.join("._b.tif"), b"x").unwrap();
        fs::write(dir.join("b.tif"), b"x").unwrap();
        let l = list(&dir, true);
        let got: Vec<String> = l.files.iter().map(|e| if e.sub.is_empty() { e.name.clone() } else { format!("{}/{}", e.sub, e.name) }).collect();
        assert_eq!(got, ["b.tif", "run2/a.tif", "run10/a.tif"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_still_being_written_is_handed_on_as_it_was_while_another_settles() {
        let a = entry("/top/a.tif", 10, 1);
        let mut w = Watch::new("/top".into(), false, &listing(&[&a], &[]));
        let (a2, b) = (entry("/top/a.tif", 15, 2), entry("/top/b.tif", 5, 1));
        assert!(w.take(listing(&[&a2, &b], &[]), &[], Instant::now()).unwrap().is_none());
        // b settles while a grows again: the window gets a as it was, not half-written.
        let a3 = entry("/top/a.tif", 25, 3);
        let l = w.take(listing(&[&a3, &b], &[]), &[], Instant::now()).unwrap().expect("b settled");
        assert_eq!(names(&l), [("a.tif".into(), 10), ("b.tif".into(), 5)]);
        assert_eq!(l.files[0].key, a.key);
        // a settles: its new entry.
        let l = w.take(listing(&[&a3, &b], &[]), &[], Instant::now()).unwrap().expect("a settled");
        assert_eq!(names(&l), [("a.tif".into(), 25), ("b.tif".into(), 5)]);
    }
}
