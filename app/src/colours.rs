//! Colours for what a tool draws over a picture: colours chosen to stand out from the colour map
//! in use and from each other, and the swatches a right-click offers.

use fsb_engine::Colormap;
use eframe::egui::{self, Color32, Rect, Sense, Stroke, Vec2};

use crate::tools::overlays::shapes::outline_colour;

/// The colours a right-click offers besides Auto: white and black, then six that read on most
/// pictures.
pub(crate) const SWATCHES: [(&str, [u8; 3]); 8] = [
    ("White", [255, 255, 255]),
    ("Black", [0, 0, 0]),
    ("Yellow", [255, 210, 60]),
    ("Cyan", [90, 210, 255]),
    ("Green", [140, 240, 120]),
    ("Pink", [255, 120, 190]),
    ("Orange", [255, 160, 80]),
    ("Violet", [200, 160, 255]),
];

pub(crate) fn rgb(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

/// A colour for text on the dark box labels have: the colour itself, or white where it is too
/// dark to read there.
pub(crate) fn on_dark(c: Color32) -> Color32 {
    if oklab([c.r(), c.g(), c.b()])[0] < 0.55 { Color32::WHITE } else { c }
}

/// What a right-click menu on a mark chose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Pick {
    /// Back to the colour the colour map gives (`None`), or this one.
    Colour(Option<[u8; 3]>),
    Delete,
}

/// Auto, then the swatches, in a row. `current` is the colour chosen, `None` for Auto, which is
/// shown in `auto`. Returns what was clicked.
pub(crate) fn swatches(ui: &mut egui::Ui, current: Option<[u8; 3]>, auto: Color32) -> Option<Option<[u8; 3]>> {
    let mut picked = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let one = |ui: &mut egui::Ui, colour: Color32, on: bool, tip: &str| {
            let (r, resp) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
            let rim = if on { ui.visuals().strong_text_color() } else { outline_colour(colour) };
            ui.painter().rect_filled(r, 3.0, colour);
            ui.painter().rect_stroke(r, 3.0, Stroke::new(if on { 2.0 } else { 1.0 }, rim), egui::StrokeKind::Inside);
            resp.on_hover_text(tip).on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
        };
        if one(ui, auto, current.is_none(), "Auto") {
            picked = Some(None);
        }
        for (name, c) in SWATCHES {
            if one(ui, rgb(c), current == Some(c), name) {
                picked = Some(Some(c));
            }
        }
    });
    picked
}

/// The right-click menu of a measurement, a spot mark or a ruler: Colour, then Delete. Gives what
/// was chosen, and where the Delete button is.
pub(crate) fn colour_menu(ui: &mut egui::Ui, current: Option<[u8; 3]>, auto: Color32) -> (Option<Pick>, Rect) {
    ui.label("Colour");
    let mut pick = swatches(ui, current, auto).map(Pick::Colour);
    let delete = ui.button("Delete");
    if delete.clicked() {
        pick = Some(Pick::Delete);
    }
    (pick, delete.rect)
}

/// A colour for marks that stands out against every colour of `map`: of a few strong colours,
/// the one furthest (in OKLab) from the nearest colour of the map. Worked out once for each map
/// and direction, then kept: it is asked for every frame.
pub(crate) fn contrast_colour(map: Colormap) -> Color32 {
    static KEPT: std::sync::OnceLock<Vec<std::sync::OnceLock<Color32>>> = std::sync::OnceLock::new();
    let kept = KEPT.get_or_init(|| (0..Colormap::gpu_rows()).map(|_| std::sync::OnceLock::new()).collect());
    *kept[map.gpu_row() as usize].get_or_init(|| find_contrast_colour(map))
}

fn find_contrast_colour(map: Colormap) -> Color32 {
    let lut = map.lut();
    let samples: Vec<[f32; 3]> = (0..32).map(|i| oklab(lut[i * (lut.len() - 1) / 31])).collect();
    let candidates = [[0u8, 255, 255], [255, 0, 255], [60, 255, 60], [255, 255, 0], [255, 60, 40], [40, 130, 255], [255, 255, 255]];
    let best = candidates
        .iter()
        .map(|c| {
            let q = oklab(*c);
            let nearest = samples.iter().map(|s| ((s[0] - q[0]).powi(2) + (s[1] - q[1]).powi(2) + (s[2] - q[2]).powi(2)).sqrt()).fold(f32::INFINITY, f32::min);
            (nearest, *c)
        })
        .fold((f32::NEG_INFINITY, candidates[0]), |a, b| if b.0 > a.0 { b } else { a });
    Color32::from_rgb(best.1[0], best.1[1], best.1[2])
}

/// `n` colours for overlays drawn together, each as far as possible (in OKLab) from the colour map
/// and from the colours chosen before it. Chosen one at a time from a grid over the sRGB colours,
/// kept light enough to read, so the first colours don't change when more are asked for. Draw
/// each with a thin outline (`shapes::outline_colour`) for the contrast colour alone can't give.
/// The longest list asked for of each map and direction is kept, and a shorter one is its start.
pub(crate) fn contrast_colours(map: Colormap, n: usize) -> Vec<Color32> {
    static KEPT: std::sync::Mutex<Vec<Vec<Color32>>> = std::sync::Mutex::new(Vec::new());
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if kept.is_empty() {
        kept.resize(Colormap::gpu_rows() as usize, Vec::new());
    }
    let list = &mut kept[map.gpu_row() as usize];
    if list.len() < n {
        *list = find_contrast_colours(map, n);
    }
    list[..n].to_vec()
}

fn find_contrast_colours(map: Colormap, n: usize) -> Vec<Color32> {
    let lut = map.lut();
    let mut avoid: Vec<[f32; 3]> = (0..32).map(|i| oklab(lut[i * (lut.len() - 1) / 31])).collect();
    const STEPS: [u8; 5] = [0, 64, 128, 192, 255];
    let grid: Vec<([u8; 3], [f32; 3])> = (0..125)
        .map(|i| [STEPS[i / 25], STEPS[i / 5 % 5], STEPS[i % 5]])
        .map(|c| (c, oklab(c)))
        .filter(|(_, q)| q[0] > 0.55)
        .collect();
    let dist = |a: &[f32; 3], b: &[f32; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let best = grid
            .iter()
            .map(|(c, q)| (avoid.iter().map(|a| dist(a, q)).fold(f32::INFINITY, f32::min), *c, *q))
            .fold((f32::NEG_INFINITY, [255u8, 255, 255], [1.0f32, 0.0, 0.0]), |a, b| if b.0 > a.0 { b } else { a });
        out.push(Color32::from_rgb(best.1[0], best.1[1], best.1[2]));
        avoid.push(best.2);
    }
    out
}

/// sRGB to OKLab.
pub(crate) fn oklab(c: [u8; 3]) -> [f32; 3] {
    let lin = |v: u8| {
        let x = v as f32 / 255.0;
        if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
    };
    let (r, g, b) = (lin(c[0]), lin(c[1]), lin(c[2]));
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s, 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s, 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s]
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn several_overlay_colours_differ_from_the_map_and_each_other() {
        for m in Colormap::all() {
            let cs = contrast_colours(m, 4);
            assert_eq!(cs.len(), 4);
            // Asking for more keeps the first ones.
            assert_eq!(contrast_colours(m, 2), cs[..2]);
            let q: Vec<[f32; 3]> = cs.iter().map(|c| oklab([c.r(), c.g(), c.b()])).collect();
            for i in 0..4 {
                for j in 0..i {
                    let d = ((q[i][0] - q[j][0]).powi(2) + (q[i][1] - q[j][1]).powi(2) + (q[i][2] - q[j][2]).powi(2)).sqrt();
                    assert!(d > 0.1, "{}: colours {i} and {j} are close ({d})", m.name());
                }
            }
        }
    }

    #[test]
    fn kept_contrast_colours_are_the_ones_worked_out() {
        for m in Colormap::all().flat_map(|m| [m, m.with_reversed(true)]) {
            // Asked for twice, and in a longer list after a shorter one and the other way round.
            assert_eq!(contrast_colour(m), find_contrast_colour(m), "{}", m.key());
            assert_eq!(contrast_colour(m), find_contrast_colour(m), "{}", m.key());
            for n in [3, 1, 6, 0, 4] {
                assert_eq!(contrast_colours(m, n), find_contrast_colours(m, n), "{} {n}", m.key());
            }
        }
    }

    #[test]
    fn marks_stand_out_against_the_colour_map() {
        // Grey runs from black to white: a strong colour, not white.
        let grey = Colormap::all().find(|m| m.name().eq_ignore_ascii_case("gray") || m.name().eq_ignore_ascii_case("grey")).unwrap_or(Colormap::TORCH);
        assert_ne!(contrast_colour(grey), Color32::WHITE);
        // Every map gets some colour, and it is never one the map is made of.
        for m in Colormap::all() {
            let c = contrast_colour(m);
            let q = oklab([c.r(), c.g(), c.b()]);
            let nearest = m.lut().iter().map(|k| oklab(*k)).map(|s| ((s[0] - q[0]).powi(2) + (s[1] - q[1]).powi(2) + (s[2] - q[2]).powi(2)).sqrt()).fold(f32::INFINITY, f32::min);
            assert!(nearest > 0.05, "{}: {c:?} is close to the map ({nearest})", m.name());
        }
    }
}
