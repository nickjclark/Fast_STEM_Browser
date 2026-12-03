//! The boxes of the graph that work on 4D scans.

mod com;
mod detector;
mod mean_pattern;
mod prepare;

pub use com::{CentreOfMass, Integrate};
pub use detector::VirtualDetector;
pub use mean_pattern::MeanPattern;
pub use prepare::Prepare;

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
