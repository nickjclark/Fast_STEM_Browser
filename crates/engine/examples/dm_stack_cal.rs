//! Which DM files get their calibration from `plane info` because their normal calibration is
//! 1 with no unit:
//!   cargo run --release -p browse_core --example dm_stack_cal -- <folder>
//! Online-only files are never opened.

use std::collections::{BTreeMap, BTreeSet};

use openreadout_em::dm::{DmDataset, Tag};

#[derive(Default)]
struct Row {
    blank: usize,
    gained: usize,
    planes_with_cal: BTreeSet<usize>,
    x_ne_y: usize,
    disagree: usize,
    scales: BTreeSet<String>,
}

fn main() {
    let root = std::env::args().nth(1).expect("folder");
    let l = browse_core::listing::list(std::path::Path::new(&root), true);
    let (mut local, mut online) = (0, 0);
    let mut rows: BTreeMap<String, Row> = BTreeMap::new();
    for e in &l.files {
        let n = e.name.to_lowercase();
        if !n.ends_with(".dm3") && !n.ends_with(".dm4") {
            continue;
        }
        if e.online {
            online += 1;
            continue;
        }
        local += 1;
        let Ok(ds) = DmDataset::open(&e.path) else { continue };
        let Some(im) = ds.images().iter().find(|i| !i.thumbnail && i.dimensions.len() >= 2) else { continue };
        let c = im.calibrations.first();
        let blank = c.is_none_or(|c| c.units.trim().is_empty()) && c.and_then(|c| c.scale).is_none_or(|s| (s - 1.0).abs() < 1e-9);
        if !blank {
            continue;
        }
        let r = rows.entry(e.sub.split(std::path::MAIN_SEPARATOR).next().unwrap_or("").to_string()).or_default();
        r.blank += 1;
        let tags = ds.tags().group("ImageList").and_then(|x| x.children().get(im.list_index).copied());
        if let Some(Tag::Group(pi)) = tags.and_then(|g| g.path("ImageTags.plane info")) {
            let mut xs = BTreeSet::new();
            let mut with = 0;
            for p in pi.children() {
                let x = p.value("calibration.X.scale").and_then(|v| v.as_f64());
                let y = p.value("calibration.Y.scale").and_then(|v| v.as_f64());
                if let (Some(a), Some(b)) = (x, y) {
                    with += 1;
                    xs.insert((a as f32).to_bits());
                    if (a - b).abs() > 1e-6 * a {
                        r.x_ne_y += 1;
                    }
                }
            }
            r.planes_with_cal.insert(with);
            r.disagree += (xs.len() > 1) as usize;
        }
        // What the viewer's reader now reports.
        if let Ok(o) = browse_core::reader::open(&e.path, 0) {
            if !o.unit.trim().is_empty() {
                r.gained += 1;
                r.scales.insert(format!("{:.5} {}", o.scale.unwrap_or(0.0), o.unit));
            }
        }
    }
    println!("{local} local DM files, {online} online-only (not opened)");
    println!("{:8} {:>10} {:>8} {:>26} {:>14} {:>8}  pixel sizes", "folder", "1, no unit", "gained", "frames with a calibration", "frames differ", "X != Y");
    let (mut b, mut g) = (0, 0);
    for (k, r) in &rows {
        b += r.blank;
        g += r.gained;
        println!("{k:8} {:>10} {:>8} {:>26} {:>14} {:>8}  {}", r.blank, r.gained, format!("{:?}", r.planes_with_cal), r.disagree, r.x_ne_y, r.scales.iter().cloned().collect::<Vec<_>>().join(", "));
    }
    println!("total: {b} files with scale 1 and no unit, {g} gain a calibration");
}
