//! The microscope's record beside a 4D file.

use super::*;

/// The microscope's record for the 4D-STEM file at `path`, if there is one beside it.
pub fn microscope(path: &Path) -> Microscope {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let base = stem.strip_suffix("_data").or_else(|| stem.strip_suffix("_4D")).unwrap_or(stem);
    let Some(dir) = path.parent() else { return Microscope::default() };
    for name in [format!("{base}.hdf"), format!("{base}.hdf5"), format!("{base}_metadata.hdf")] {
        let p = dir.join(&name);
        // Not one only in the cloud: reading it would download it.
        if p == path || !std::fs::metadata(&p).is_ok_and(|m| m.is_file() && !crate::listing::online_only(&m)) {
            continue;
        }
        let Ok(f) = hdf5_pure::File::open_streaming(&p) else { continue };
        let num = |k: &str| f.dataset(&format!("metadata/{k}")).ok().and_then(|d| d.read_f64().ok()).and_then(|v| v.first().copied()).filter(|v| v.is_finite());
        let m = Microscope {
            volts: num("ht_value(V)").filter(|v| *v > 0.0),
            semi_angle: num("convergence_semi-angle(rad)").filter(|v| *v > 0.0),
            step_m: num("step_size(m)").filter(|v| *v > 0.0),
            defocus_m: num("defocus(nm)").map(|v| v * 1e-9),
        };
        if m != Microscope::default() {
            return m;
        }
    }
    Microscope::default()
}

/// The microscope's record as [`microscope`] reads it, with a damaged file no record.
pub fn microscope_safe(path: &Path) -> Microscope {
    std::panic::catch_unwind(|| microscope(path)).unwrap_or_default()
}

/// The scan's step between positions: the microscope's (`step_m`), else the file's own in
/// whatever unit it gives.
pub fn scan_step(cube: &Cube, mic: &Microscope) -> Option<(f64, String)> {
    mic.step_m.map(|m| (m * 1e9, "nm".to_string())).or_else(|| cube.scan_step.as_ref().map(|s| (s.size, s.unit.clone())))
}

/// The microscope's record with the scan step settled: set by hand (`hand`, nm) first, then the
/// file's own step when it is a length, then the record beside the file.
pub fn settled(mut mic: Microscope, cube: &Cube, hand: Option<f64>) -> Microscope {
    if let Some(m) = cube.scan_step.as_ref().and_then(|s| crate::nm_per_unit(&s.unit).map(|k| s.size * k * 1e-9)).filter(|m| m.is_finite() && *m > 0.0) {
        mic.step_m = Some(m);
    }
    if let Some(nm) = hand {
        mic.step_m = Some(nm * 1e-9);
    }
    mic
}
