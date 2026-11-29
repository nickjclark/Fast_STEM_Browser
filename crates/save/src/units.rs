//! Length units as files write them: the one table every part of the viewer reads them with.
//! There were four, and only one knew "Å" written as the Ångström sign or "angstrom": for such a
//! file measuring gave nm while the filters took the image as uncalibrated.

/// Metres in one of `unit`, a length unit in any of its usual spellings, or None.
pub fn metres_per(unit: &str) -> Option<f64> {
    Some(match unit.trim() {
        "m" | "metre" | "meter" | "metres" | "meters" => 1.0,
        "mm" => 1e-3,
        "\u{B5}m" | "\u{3BC}m" | "um" | "micron" | "microns" => 1e-6,
        "nm" => 1e-9,
        "\u{C5}" | "\u{212B}" | "A" | "angstrom" | "Angstrom" | "angstroms" => 1e-10,
        "pm" => 1e-12,
        _ => return None,
    })
}

/// The usual spelling of a length unit: "µm" for "um" and the Greek mu, "Å" for the Ångström
/// sign and "angstrom"; any other unit as it is, trimmed.
pub fn canonical(unit: &str) -> &str {
    match unit.trim() {
        "\u{3BC}m" | "um" | "micron" | "microns" => "\u{B5}m",
        "\u{212B}" | "A" | "angstrom" | "Angstrom" | "angstroms" => "\u{C5}",
        "metre" | "meter" | "metres" | "meters" => "m",
        u => u,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_spelling_of_a_unit_is_the_same_length() {
        for a in ["\u{C5}", "\u{212B}", "A", "angstrom", " \u{C5} "] {
            assert_eq!(metres_per(a), Some(1e-10), "{a:?}");
            assert_eq!(canonical(a), "\u{C5}");
        }
        for u in ["\u{B5}m", "\u{3BC}m", "um", "micron"] {
            assert_eq!(metres_per(u), Some(1e-6), "{u:?}");
            assert_eq!(canonical(u), "\u{B5}m");
        }
        assert_eq!(metres_per("px"), None);
        assert_eq!(metres_per("1/nm"), None);
    }
}
