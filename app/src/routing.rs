//! Where the arrow keys go, and how clicks change which layers are selected. Plain logic, with no
//! window involved, so that it can be tested.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arrow {
    Left,
    Right,
    Up,
    Down,
}

/// What an arrow key does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    /// Nothing: a text box has it.
    None,
    PrevImage,
    NextImage,
    /// A video's frames.
    PrevFrame,
    NextFrame,
    /// A row up or down in the browser.
    RowUp,
    RowDown,
    /// The comparison view, one step along the bar.
    PrevView,
    NextView,
    /// The selection, to the layer above or below in the list.
    LayerAbove,
    LayerBelow,
    /// One small step down or up of the selected layer's setting: its main one, or the one given.
    NudgeLess(Option<usize>),
    NudgeMore(Option<usize>),
}

/// What the arrow keys act on: whatever was clicked last.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ArrowsOn {
    /// The image, the FFT or the browser: Left and Right change image.
    #[default]
    Images,
    /// A layer's row, the layers panel or the settings bar: Up and Down move between layers, Left
    /// and Right nudge the layer's main setting.
    Layers,
    /// One setting of a layer, by layer and setting: Left and Right nudge it. The layer is the
    /// selected one, or one whose row is open.
    Slider(u64, usize),
    /// The comparison bar: Left and Right step through its views.
    Views,
    /// The graph on the canvas: as the layers, but they stay here with nothing selected, so that
    /// the arrow keys do not change the image after a click on the canvas.
    Canvas,
}

impl ArrowsOn {
    /// What they act on now. A setting in a row that is open keeps them, selected or not.
    /// Otherwise, with no layer selected, the images; a setting of a layer that is no longer the
    /// selected one counts as the layers.
    pub fn now(self, selected: Option<u64>, any_selected: bool, open: impl Fn(u64) -> bool) -> ArrowsOn {
        match self {
            ArrowsOn::Slider(id, _) if open(id) => self,
            ArrowsOn::Canvas => self,
            _ if !any_selected => ArrowsOn::Images,
            ArrowsOn::Slider(id, _) if Some(id) != selected => ArrowsOn::Layers,
            a => a,
        }
    }
}

/// The place a click lands in: the smallest of the areas drawn this frame that holds it, so that a
/// slider wins over the panel it is in. Areas are left, top, right, bottom.
pub fn clicked_area(areas: &[([f32; 4], ArrowsOn)], x: f32, y: f32) -> Option<ArrowsOn> {
    let size = |r: &[f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    areas.iter().filter(|(r, _)| x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3]).min_by(|a, b| size(&a.0).total_cmp(&size(&b.0))).map(|a| a.1)
}

/// One arrow key does one thing, decided by what was clicked last. Away from the images, Left and
/// Right never change the image, and Up and Down move between layers.
pub fn route(arrow: Arrow, typing: bool, on: ArrowsOn, video: bool) -> Action {
    if typing {
        return Action::None;
    }
    match (on, arrow) {
        (ArrowsOn::Images, Arrow::Left) => Action::PrevImage,
        (ArrowsOn::Images, Arrow::Right) => Action::NextImage,
        (ArrowsOn::Images, Arrow::Up) if video => Action::PrevFrame,
        (ArrowsOn::Images, Arrow::Down) if video => Action::NextFrame,
        (ArrowsOn::Images, Arrow::Up) => Action::RowUp,
        (ArrowsOn::Images, Arrow::Down) => Action::RowDown,
        (_, Arrow::Up) => Action::LayerAbove,
        (_, Arrow::Down) => Action::LayerBelow,
        (ArrowsOn::Layers | ArrowsOn::Canvas, Arrow::Left) => Action::NudgeLess(None),
        (ArrowsOn::Layers | ArrowsOn::Canvas, Arrow::Right) => Action::NudgeMore(None),
        (ArrowsOn::Slider(_, pi), Arrow::Left) => Action::NudgeLess(Some(pi)),
        (ArrowsOn::Slider(_, pi), Arrow::Right) => Action::NudgeMore(Some(pi)),
        (ArrowsOn::Views, Arrow::Left) => Action::PrevView,
        (ArrowsOn::Views, Arrow::Right) => Action::NextView,
    }
}

/// A setting one small step along its slider: one for whole numbers, a hundredth of the range
/// otherwise (of the ratio, on a logarithmic slider), never past its ends.
pub fn nudged(v: f64, min: f64, max: f64, log: bool, int: bool, up: bool) -> f64 {
    let dir = if up { 1.0 } else { -1.0 };
    let out = if int {
        v.round() + dir
    } else if log && min > 0.0 {
        v * (max / min).powf(dir / 100.0)
    } else if log {
        // A log scale that starts at 0: 0, then the smallest value, then up by steps of a ratio.
        let first = max * crate::filters::LOG_FROM_ZERO;
        if v <= 0.0 {
            if up { first } else { 0.0 }
        } else if !up && v <= first {
            0.0
        } else {
            v * (max / first).powf(dir / 100.0)
        }
    } else {
        v + dir * (max - min) / 100.0
    };
    out.clamp(min, max)
}

/// The selection after a click on a row. `order` is the rows from top to bottom, and `anchor` the
/// row a Shift-click extends from. Returns the new selection and anchor.
pub fn click_row(selection: &[u64], anchor: Option<u64>, id: u64, ctrl: bool, shift: bool, order: &[u64]) -> (Vec<u64>, Option<u64>) {
    if shift {
        let from = anchor.filter(|a| order.contains(a)).unwrap_or(id);
        let (Some(a), Some(b)) = (order.iter().position(|x| *x == from), order.iter().position(|x| *x == id)) else {
            return (vec![id], Some(id));
        };
        let (lo, hi) = (a.min(b), a.max(b));
        return (order[lo..=hi].to_vec(), Some(from));
    }
    if ctrl {
        let mut s = selection.to_vec();
        if let Some(i) = s.iter().position(|x| *x == id) {
            s.remove(i);
            return (s, anchor);
        }
        s.push(id);
        return (s, Some(id));
    }
    (vec![id], Some(id))
}

/// The layer to select after moving up or down the list, stopping at the ends. From several
/// selected, it moves from the outermost one in that direction.
pub fn step_selection(order: &[u64], selection: &[u64], up: bool) -> Option<u64> {
    let places: Vec<usize> = selection.iter().filter_map(|s| order.iter().position(|x| x == s)).collect();
    if up {
        let top = *places.iter().min()?;
        Some(order[top.saturating_sub(1)])
    } else {
        let bottom = *places.iter().max()?;
        Some(order[(bottom + 1).min(order.len() - 1)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGES: ArrowsOn = ArrowsOn::Images;

    #[test]
    fn browsing_arrows_change_image_and_frame() {
        assert_eq!(route(Arrow::Left, false, IMAGES, false), Action::PrevImage);
        assert_eq!(route(Arrow::Right, false, IMAGES, true), Action::NextImage);
        assert_eq!(route(Arrow::Up, false, IMAGES, false), Action::RowUp);
        assert_eq!(route(Arrow::Down, false, IMAGES, false), Action::RowDown);
        assert_eq!(route(Arrow::Up, false, IMAGES, true), Action::PrevFrame);
        assert_eq!(route(Arrow::Down, false, IMAGES, true), Action::NextFrame);
    }

    #[test]
    fn away_from_the_images_arrows_never_change_the_image() {
        for video in [false, true] {
            for on in [ArrowsOn::Layers, ArrowsOn::Slider(7, 2), ArrowsOn::Views, ArrowsOn::Canvas] {
                assert_eq!(route(Arrow::Up, false, on, video), Action::LayerAbove);
                assert_eq!(route(Arrow::Down, false, on, video), Action::LayerBelow);
                for a in [Arrow::Left, Arrow::Right] {
                    assert!(!matches!(route(a, false, on, video), Action::PrevImage | Action::NextImage));
                }
            }
            // On a layer, Left and Right change its main setting; on a slider, that setting.
            assert_eq!(route(Arrow::Left, false, ArrowsOn::Layers, video), Action::NudgeLess(None));
            assert_eq!(route(Arrow::Right, false, ArrowsOn::Slider(7, 2), video), Action::NudgeMore(Some(2)));
            // On the comparison bar, they step through its views.
            assert_eq!(route(Arrow::Right, false, ArrowsOn::Views, video), Action::NextView);
        }
    }

    #[test]
    fn with_no_layer_selected_the_arrows_go_back_to_the_images() {
        let closed = |_| false;
        assert_eq!(ArrowsOn::Layers.now(None, false, closed), ArrowsOn::Images);
        assert_eq!(ArrowsOn::Views.now(None, false, closed), ArrowsOn::Images);
        assert_eq!(ArrowsOn::Layers.now(Some(3), true, closed), ArrowsOn::Layers);
        // A slider of another layer: the arrows stay on the layers.
        assert_eq!(ArrowsOn::Slider(3, 0).now(Some(3), true, closed), ArrowsOn::Slider(3, 0));
        assert_eq!(ArrowsOn::Slider(3, 0).now(Some(4), true, closed), ArrowsOn::Layers);
    }

    #[test]
    fn after_a_click_on_the_canvas_the_arrows_stay_on_it_with_nothing_selected() {
        let closed = |_| false;
        assert_eq!(ArrowsOn::Canvas.now(None, false, closed), ArrowsOn::Canvas);
        assert_eq!(ArrowsOn::Canvas.now(Some(3), true, closed), ArrowsOn::Canvas);
        // So the keys move the selection along the line or nudge it, and never change the image.
        for video in [false, true] {
            assert_eq!(route(Arrow::Left, false, ArrowsOn::Canvas, video), Action::NudgeLess(None));
            assert_eq!(route(Arrow::Right, false, ArrowsOn::Canvas, video), Action::NudgeMore(None));
        }
    }

    #[test]
    fn a_slider_in_an_open_row_keeps_the_arrows_whatever_is_selected() {
        let open = |id| id == 3;
        assert_eq!(ArrowsOn::Slider(3, 1).now(Some(4), true, open), ArrowsOn::Slider(3, 1));
        assert_eq!(ArrowsOn::Slider(3, 1).now(None, false, open), ArrowsOn::Slider(3, 1));
        assert_eq!(ArrowsOn::Slider(5, 1).now(Some(4), true, open), ArrowsOn::Layers);
        assert_eq!(ArrowsOn::Layers.now(None, false, open), ArrowsOn::Images);
    }

    #[test]
    fn a_click_goes_to_the_smallest_area_under_it() {
        let areas = [([0.0, 0.0, 100.0, 100.0], ArrowsOn::Layers), ([10.0, 10.0, 60.0, 20.0], ArrowsOn::Slider(1, 0)), ([200.0, 0.0, 300.0, 50.0], IMAGES)];
        assert_eq!(clicked_area(&areas, 20.0, 15.0), Some(ArrowsOn::Slider(1, 0)));
        assert_eq!(clicked_area(&areas, 50.0, 80.0), Some(ArrowsOn::Layers));
        assert_eq!(clicked_area(&areas, 250.0, 10.0), Some(IMAGES));
        assert_eq!(clicked_area(&areas, 150.0, 10.0), None);
    }

    #[test]
    fn a_nudge_is_a_small_step_and_stops_at_the_ends() {
        assert_eq!(nudged(5.0, 1.0, 9.0, false, true, true), 6.0);
        assert_eq!(nudged(9.0, 1.0, 9.0, false, true, true), 9.0);
        assert!((nudged(0.5, 0.0, 1.0, false, false, false) - 0.49).abs() < 1e-12);
        // Logarithmic: the same ratio each step.
        let up = nudged(10.0, 1.0, 100.0, true, false, true);
        assert!((up / 10.0 - 100f64.powf(0.01)).abs() < 1e-12);
        assert_eq!(nudged(1.0, 1.0, 100.0, true, false, false), 1.0);
    }

    #[test]
    fn a_text_box_keeps_its_arrows() {
        for a in [Arrow::Left, Arrow::Right, Arrow::Up, Arrow::Down] {
            for on in [IMAGES, ArrowsOn::Layers, ArrowsOn::Views] {
                for video in [false, true] {
                    assert_eq!(route(a, true, on, video), Action::None);
                }
            }
        }
    }

    #[test]
    fn clicks_select_one_toggle_or_extend() {
        let order = [5, 4, 3, 2, 1];
        assert_eq!(click_row(&[3], Some(3), 2, false, false, &order), (vec![2], Some(2)));
        assert_eq!(click_row(&[3], Some(3), 2, true, false, &order), (vec![3, 2], Some(2)));
        assert_eq!(click_row(&[3, 2], Some(2), 2, true, false, &order), (vec![3], Some(2)));
        // Shift extends from the anchor, in either direction, and the anchor stays.
        assert_eq!(click_row(&[4], Some(4), 2, false, true, &order), (vec![4, 3, 2], Some(4)));
        assert_eq!(click_row(&[2], Some(2), 5, false, true, &order), (vec![5, 4, 3, 2], Some(2)));
        // With no anchor, Shift-click selects just that row.
        assert_eq!(click_row(&[], None, 3, false, true, &order), (vec![3], Some(3)));
    }

    #[test]
    fn moving_the_selection_stops_at_the_ends() {
        let order = [5, 4, 3];
        assert_eq!(step_selection(&order, &[4], true), Some(5));
        assert_eq!(step_selection(&order, &[4], false), Some(3));
        assert_eq!(step_selection(&order, &[5], true), Some(5));
        assert_eq!(step_selection(&order, &[3], false), Some(3));
        // From several: the outermost in that direction.
        assert_eq!(step_selection(&order, &[3, 4], true), Some(5));
        assert_eq!(step_selection(&order, &[5, 4], false), Some(3));
        assert_eq!(step_selection(&order, &[], true), None);
    }
}
