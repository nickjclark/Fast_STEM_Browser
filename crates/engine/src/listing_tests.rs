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
