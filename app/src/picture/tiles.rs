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

