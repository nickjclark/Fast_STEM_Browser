//! Line profiles as CSV.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::safe::{IfExists, write_atomic};
use crate::{Job, SaveError, Stage};

/// A line profile: distance along the line and one or more value columns.
#[derive(Clone, Debug, Default)]
pub struct LineProfile {
    pub title: String,
    pub distance: Vec<f64>,
    pub distance_units: String,
    /// (column name, values), one value per distance.
    pub columns: Vec<(String, Vec<f64>)>,
    /// Ends of the line in pixels, as (x, y).
    pub start: (f64, f64),
    pub end: (f64, f64),
    /// Width the profile was averaged over, in pixels.
    pub width_px: f64,
}

fn quoted(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Write the profile. Lines starting with `#` describe it; numbers keep full precision.
pub fn export_profile(path: &Path, p: &LineProfile, if_exists: IfExists, job: &Job) -> Result<PathBuf, SaveError> {
    if p.distance.is_empty() {
        return Err(SaveError::Invalid("The line profile is empty".into()));
    }
    if let Some((name, _)) = p.columns.iter().find(|(_, v)| v.len() != p.distance.len()) {
        return Err(SaveError::Invalid(format!("Column {name} has a different length from the distances")));
    }
    let total = p.distance.len() as u64;
    let done = write_atomic(path, if_exists, |w| {
        let distance = if p.distance_units.is_empty() {
            "distance".to_string()
        } else {
            format!("distance ({})", p.distance_units)
        };
        let names: Vec<String> = std::iter::once(quoted(&distance))
            .chain(p.columns.iter().map(|(n, _)| quoted(n)))
            .collect();
        let mut head = String::new();
        if !p.title.is_empty() {
            head += &format!("# {}\n", p.title.replace(['\n', '\r'], " "));
        }
        head += &format!("# from x={} y={} to x={} y={} (pixels), width {} pixels\n",
                         p.start.0, p.start.1, p.end.0, p.end.1, p.width_px);
        head += &names.join(",");
        head.push('\n');
        // Excel needs the byte-order mark to read characters such as µ correctly.
        if !head.is_ascii() {
            w.write_all(b"\xEF\xBB\xBF")?;
        }
        w.write_all(head.as_bytes())?;
        let mut line = String::new();
        for (i, d) in p.distance.iter().enumerate() {
            if i % 4096 == 0 {
                job.check()?;
                job.report(i as u64, total, Stage::Writing);
            }
            line.clear();
            line += &d.to_string();
            for (_, v) in &p.columns {
                line.push(',');
                line += &v[i].to_string();
            }
            line.push('\n');
            w.write_all(line.as_bytes())?;
        }
        job.report(total, total, Stage::Finishing);
        Ok(())
    })?;
    job.report(total, total, Stage::Done);
    Ok(done)
}
