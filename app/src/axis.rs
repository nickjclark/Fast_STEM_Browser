//! Round numbers for the axes of plots, and their labels.

/// How a plot's tick spacing follows from the number of ticks it asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Spacing {
    /// No more than about `n` ticks: the smallest round step at least the span over `n`.
    AtMost,
    /// About `n` ticks, a few more or fewer: the round step nearest the span over `n`.
    Nearest,
}

/// Round numbers from `lo` to `hi`, with their step: 1, 2 or 5 times a power of ten. No ticks for
/// an empty or endless range.
pub(crate) fn ticks(lo: f64, hi: f64, n: usize, spacing: Spacing) -> (Vec<f64>, f64) {
    let span = hi - lo;
    if !(span > 0.0) || !span.is_finite() {
        return (Vec::new(), 1.0);
    }
    let rough = span / n.max(1) as f64;
    let e = rough.log10().floor() as i32;
    let f = rough / 10f64.powi(e);
    let m = match spacing {
        Spacing::AtMost => [1.0, 2.0, 5.0, 10.0].into_iter().find(|m| *m >= f).unwrap_or(10.0),
        Spacing::Nearest => {
            if f < 1.5 { 1.0 } else if f < 3.5 { 2.0 } else if f < 7.5 { 5.0 } else { 10.0 }
        }
    };
    // A whole number over a power of ten, so that the third of 0.1 steps is 0.3, not 0.30000000000000004.
    let at = |k: i64| if e >= 0 { k as f64 * m * 10f64.powi(e) } else { k as f64 * m / 10f64.powi(-e) };
    let step = at(1);
    let first = (lo / step).ceil() as i64;
    let last = (hi / step + 1e-9).floor() as i64;
    ((first..=last).map(at).collect(), step)
}

/// A tick's label, with as many decimals as its step needs; in powers of ten for very large or
/// very small steps.
pub(crate) fn tick_text(v: f64, step: f64) -> String {
    if step >= 1e6 || step < 1e-4 {
        return format!("{v:.1e}");
    }
    let places = (-step.log10().floor()).max(0.0) as usize;
    let s = format!("{v:.places$}");
    // A small negative number rounded to nothing reads as 0, not -0.
    if s.starts_with('-') && s[1..].chars().all(|c| c == '0' || c == '.') { s[1..].to_string() } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_round_and_inside_the_range() {
        let (t, step) = ticks(-0.37, 1.22, 5, Spacing::AtMost);
        assert_eq!(step, 0.5);
        assert_eq!(t, vec![0.0, 0.5, 1.0]);
        let (t, step) = ticks(0.0, 2048.0, 8, Spacing::AtMost);
        assert_eq!(step, 500.0);
        assert_eq!(*t.last().unwrap(), 2000.0);
        assert_eq!(ticks(0.0, 120.0, 6, Spacing::AtMost).0, vec![0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0]);
        assert_eq!(ticks(0.0, 7.0, 6, Spacing::AtMost).0, vec![0.0, 2.0, 4.0, 6.0]);
        assert_eq!(ticks(0.0, 10.0, 5, Spacing::AtMost).0, vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
        assert_eq!(ticks(-50.0, 462.0, 4, Spacing::AtMost).0, vec![0.0, 200.0, 400.0]);
        assert!(ticks(3.0, 3.0, 5, Spacing::AtMost).0.is_empty());
        assert!(ticks(0.0, f64::INFINITY, 5, Spacing::AtMost).0.is_empty());
    }

    #[test]
    fn nearest_spacing_can_give_more_ticks_than_asked() {
        let (t, step) = ticks(0.0, 4.3, 4, Spacing::Nearest);
        assert_eq!(step, 1.0);
        assert_eq!(t, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        let (t, step) = ticks(812.0, 1377.0, 5, Spacing::Nearest);
        assert_eq!(step, 100.0);
        assert_eq!(t.first(), Some(&900.0));
    }

    #[test]
    fn ticks_are_the_decimals_they_look_like() {
        let (t, _) = ticks(0.0, 1.0, 10, Spacing::AtMost);
        assert_eq!(t.iter().map(|v| v.to_string()).collect::<Vec<_>>(), ["0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1"]);
    }

    #[test]
    fn labels_have_the_decimals_their_step_needs() {
        assert_eq!(tick_text(0.5, 0.5), "0.5");
        assert_eq!(tick_text(1500.0, 500.0), "1500");
        assert_eq!(tick_text(0.25, 0.05), "0.25");
        assert_eq!(tick_text(-0.001, 0.1), "0.0");
        assert_eq!(tick_text(-0.3, 0.1), "-0.3");
        assert_eq!(tick_text(2e6, 1e6), "2.0e6");
    }
}
