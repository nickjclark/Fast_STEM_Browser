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
    /// One step across and down of the box in hand on a 4D scan's image or pattern.
    Move(i64, i64),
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
    /// A 4D scan's image, with a rectangle of positions picked on it: the arrows move it.
    Scan,
    /// A 4D scan's pattern: the arrows move the detector in hand.
    Pattern,
}

impl ArrowsOn {
    /// What they act on now. A setting in a row that is open keeps them, selected or not.
    /// Otherwise, with no layer selected, the images; a setting of a layer that is no longer the
    /// selected one counts as the layers.
    pub fn now(self, selected: Option<u64>, any_selected: bool, open: impl Fn(u64) -> bool) -> ArrowsOn {
        match self {
            ArrowsOn::Slider(id, _) if open(id) => self,
            ArrowsOn::Canvas | ArrowsOn::Scan | ArrowsOn::Pattern => self,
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
        (ArrowsOn::Scan | ArrowsOn::Pattern, a) => match a {
            Arrow::Left => Action::Move(-1, 0),
            Arrow::Right => Action::Move(1, 0),
            Arrow::Up => Action::Move(0, -1),
            Arrow::Down => Action::Move(0, 1),
        },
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
        let first = max * crate::graph::LOG_FROM_ZERO;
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

