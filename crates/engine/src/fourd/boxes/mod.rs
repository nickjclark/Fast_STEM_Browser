//! The boxes of the graph that work on 4D scans.

mod com;
mod detector;
#[cfg(test)]
mod masked_tests;
mod mean_pattern;
mod optics;
mod parallax;
mod prepare;
mod profile;
mod reduce;
mod ssb;
mod upsample;

pub use com::{CentreOfMass, Integrate};
pub use detector::VirtualDetector;
pub use mean_pattern::MeanPattern;
pub use parallax::Parallax;
pub use prepare::Prepare;
pub use profile::PatternProfile;
pub use reduce::{FourDReduce, WAYS, list_text, rebuild_of, rebuild_text, upgrade_rebuild};
pub use ssb::Ssb;

/// Runs `work` in the heavy lane with the progress it reports (`fourd::report`) going to the job's
/// bar and message.
pub(crate) fn reporting<R: Send>(progress: &std::sync::atomic::AtomicU32, note: &std::sync::Mutex<Option<String>>, work: impl FnOnce() -> R + Send) -> R {
    use std::sync::atomic::{AtomicBool, Ordering};
    struct Done<'a>(&'a AtomicBool);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let p = crate::fourd::Progress::new();
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                let (frac, what) = p.get();
                progress.store((frac * 1000.0) as u32, Ordering::Relaxed);
                if !what.is_empty() {
                    *note.lock().unwrap() = Some(what);
                }
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
        });
        let _done = Done(&done);
        crate::fourd::in_background_with(Some(p.clone()), work)
    })
}

/// What the tests of the boxes are given.
#[cfg(test)]
mod made_up {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use crate::graph::{FileId, Files, OnDisk, Read, Scan};

    /// A Merlin file of an 8 x 8 scan of 16 x 16 patterns, each a bright disc of radius 4 that
    /// drifts a little across the scan, on a faint background, with one hot pixel at (2, 3).
    pub fn tiny_file(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("stem_boxes_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scan.mib");
        let mut bytes = Vec::new();
        for f in 0..64u32 {
            let mut h = format!("MQ1,{:06},00064,01,0016,0016,U16,   1x1", f + 1).into_bytes();
            h.resize(64, b' ');
            bytes.extend(h);
            let (dx, dy) = ((f % 8) as f64 * 0.4, (f / 8) as f64 * 0.3);
            for p in 0..256u32 {
                let (x, y) = ((p % 16) as f64 + 0.5, (p / 16) as f64 + 0.5);
                let v: u16 = if p == 3 * 16 + 2 { 60000 } else if (x - 6.0 - dx).hypot(y - 6.0 - dy) < 4.0 { 1000 + (f % 7) as u16 * 10 } else { 5 + ((p + f) % 3) as u16 };
                bytes.extend(v.to_be_bytes());
            }
        }
        std::fs::write(&path, bytes).unwrap();
        path
    }

    pub fn read_scan(path: &std::path::Path) -> Scan {
        let file = FileId { key: 1, path: path.to_path_buf(), version: 0 };
        OnDisk::new().scan(&file, "4D scan", &Read::new(Arc::new(AtomicBool::new(false)), 64)).unwrap()
    }
}
