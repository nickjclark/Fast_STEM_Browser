//! Three or four outputs side by side: where each picture sits in the main area, and what the
//! views show of them. The pictures themselves are those of a comparison (`Which::Before`,
//! `After`, `Third` and `Fourth`).

use eframe::egui::{Pos2, Rect, Vec2};

use crate::picture::compare::{Part, ViewMode, Which};

/// The versions side by side, in order: three or four.
pub fn versions(n: usize) -> Vec<Which> {
    [Which::Before, Which::After, Which::Third, Which::Fourth].into_iter().take(n.clamp(2, 4)).collect()
}

/// How many columns and rows `n` pictures fill in an area of this width over height: three in a
/// row when the area is at least twice as wide as it is tall, otherwise two above and one below;
/// four two by two.
pub fn grid(n: usize, aspect: f32) -> (usize, usize) {
    match n {
        0 | 1 => (1, 1),
        2 => (2, 1),
        3 if aspect >= 2.0 => (3, 1),
        3 | 4 => (2, 2),
        _ => (3, 2),
    }
}

/// The place of each of `n` pictures in `area`, a line of 2 points between them. A picture alone
/// in the last row of two is centred.
pub fn cells(area: Rect, n: usize) -> Vec<Rect> {
    let (columns, rows) = grid(n, area.width() / area.height().max(1.0));
    let gap = 2.0;
    let size = Vec2::new(((area.width() - gap * (columns as f32 - 1.0)) / columns as f32).max(1.0), ((area.height() - gap * (rows as f32 - 1.0)) / rows as f32).max(1.0));
    (0..n)
        .map(|i| {
            let (row, column) = (i / columns, i % columns);
            let in_row = (n - row * columns).min(columns);
            // The pictures of a short last row sit in the middle.
            let lead = (columns - in_row) as f32 * (size.x + gap) / 2.0;
            let at = Pos2::new(area.left() + lead + column as f32 * (size.x + gap), area.top() + row as f32 * (size.y + gap));
            Rect::from_min_size(at, size)
        })
        .collect()
}

/// What the main area and the small pane show with `n` outputs side by side, in view `mode`.
/// `blink`: the one Blink shows, of the `n`. A view that is not one of the three that apply to
/// these (Split image, Split FFT and Blink) shows as Split image.
pub fn layout(mode: ViewMode, n: usize, swapped: bool, blink: usize) -> (Vec<Part>, Part) {
    let all = versions(n);
    match mode {
        ViewMode::SplitFft => (all.iter().map(|w| Part::Fft(*w)).collect(), Part::Image(Which::After)),
        ViewMode::Blink => {
            let w = all[blink % all.len()];
            if swapped { (vec![Part::Fft(w)], Part::Image(w)) } else { (vec![Part::Image(w)], Part::Fft(w)) }
        }
        _ => (all.iter().map(|w| Part::Image(*w)).collect(), Part::Fft(Which::After)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_sit_in_a_row_in_a_wide_area_and_two_over_one_otherwise() {
        assert_eq!(grid(3, 2.4), (3, 1));
        assert_eq!(grid(3, 2.0), (3, 1));
        assert_eq!(grid(3, 1.3), (2, 2));
        assert_eq!(grid(4, 1.3), (2, 2));
        assert_eq!(grid(4, 2.4), (2, 2));
        assert_eq!(grid(2, 1.0), (2, 1));
    }

    #[test]
    fn the_cells_fill_the_area_without_overlapping() {
        let area = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(600.0, 400.0));
        for (n, wide) in [(3, false), (4, false), (3, true), (4, true)] {
            let area = if wide { Rect::from_min_size(area.min, Vec2::new(1000.0, 300.0)) } else { area };
            let c = cells(area, n);
            assert_eq!(c.len(), n);
            for (i, a) in c.iter().enumerate() {
                assert!(area.contains_rect(*a), "{n} {a:?}");
                assert!(c[i + 1..].iter().all(|b| !a.intersects(*b)), "{n} {i}");
                assert_eq!(a.size(), c[0].size(), "equal sizes: the same scale on screen");
            }
        }
        // Three in a square area: two above, the third centred below.
        let c = cells(area, 3);
        assert_eq!((c[0].top(), c[1].top()), (c[0].top(), c[0].top()));
        assert!(c[2].top() > c[0].bottom());
        assert!((c[2].center().x - area.center().x).abs() < 0.5);
    }

    #[test]
    fn the_views_of_three_and_four() {
        let b = Which::Before;
        let (main, small) = layout(ViewMode::SplitImage, 3, false, 0);
        assert_eq!(main, vec![Part::Image(b), Part::Image(Which::After), Part::Image(Which::Third)]);
        assert_eq!(small, Part::Fft(Which::After));
        let (main, small) = layout(ViewMode::SplitFft, 4, false, 0);
        assert_eq!(main, vec![Part::Fft(b), Part::Fft(Which::After), Part::Fft(Which::Third), Part::Fft(Which::Fourth)]);
        assert_eq!(small, Part::Image(Which::After));
        // Blink steps through every one and starts again.
        let shown: Vec<Part> = (0..4).map(|k| layout(ViewMode::Blink, 3, false, k).0[0]).collect();
        assert_eq!(shown, vec![Part::Image(b), Part::Image(Which::After), Part::Image(Which::Third), Part::Image(b)]);
        // A view that does not apply is the split.
        assert_eq!(layout(ViewMode::Divider, 4, false, 0), layout(ViewMode::SplitImage, 4, false, 0));
    }
}
