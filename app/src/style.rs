//! Colours, spacing and fonts.

use eframe::egui::{self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Stroke, TextStyle};
use fsb_engine::graph::DataKind;

#[derive(Clone, Copy)]
#[allow(dead_code)] // some colours are not used by the prototype yet
pub struct Pal {
    pub dark: bool,
    pub bg: Color32,   // main panels
    pub bg2: Color32,  // side bar, inspector
    pub bg3: Color32,  // menu bar, status bar
    pub bgv: Color32,  // image view
    pub line: Color32,
    pub line2: Color32,
    pub text: Color32,
    pub text2: Color32,
    pub text3: Color32,
    pub accent: Color32,
    pub accent_bg: Color32,
    pub hover: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub err: Color32,
}

const fn hex(v: u32) -> Color32 {
    Color32::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

pub const DARK: Pal = Pal {
    dark: true,
    bg: hex(0x1d1e22),
    bg2: hex(0x232529),
    bg3: hex(0x18191c),
    bgv: hex(0x101113),
    line: hex(0x2e3036),
    line2: hex(0x3a3d45),
    text: hex(0xd5d8de),
    text2: hex(0x8f949d),
    text3: hex(0x5f646d),
    accent: hex(0x5b9bff),
    accent_bg: Color32::from_rgba_premultiplied(14, 23, 38, 38), // accent at 15 %
    hover: Color32::from_rgba_premultiplied(13, 13, 13, 13),
    ok: hex(0x6cc58a),
    warn: hex(0xe6b450),
    err: hex(0xf07178),
};

pub const LIGHT: Pal = Pal {
    dark: false,
    bg: hex(0xffffff),
    bg2: hex(0xf5f6f8),
    bg3: hex(0xeceef1),
    bgv: hex(0xe3e5e9),
    line: hex(0xe0e3e8),
    line2: hex(0xcdd1d8),
    text: hex(0x1f2328),
    text2: hex(0x5b626d),
    text3: hex(0x8b929c),
    accent: hex(0x2f6fe4),
    accent_bg: Color32::from_rgba_premultiplied(5, 12, 25, 28),
    hover: Color32::from_rgba_premultiplied(0, 0, 0, 11),
    ok: hex(0x2e9d57),
    warn: hex(0xb7800f),
    err: hex(0xd4434c),
};

impl Pal {
    /// The colour of a wire and of its ends, by the kind of data it carries.
    pub fn kind(&self, k: DataKind) -> Color32 {
        let (dark, light) = match k {
            DataKind::Image => ((210, 190, 110), (150, 118, 20)),
            DataKind::Colour => ((205, 130, 205), (150, 60, 160)),
            DataKind::SpectrumImage => ((110, 205, 165), (30, 140, 100)),
            DataKind::FourD => ((240, 150, 100), (200, 90, 30)),
            DataKind::Spectrum => ((120, 180, 230), (40, 110, 190)),
            DataKind::Model => ((160, 160, 240), (90, 90, 200)),
        };
        let (r, g, b) = if self.dark { dark } else { light };
        Color32::from_rgb(r, g, b)
    }
}

/// A shortcut as this platform names it: Ctrl is Cmd on a Mac, Alt is Option, Backspace is Delete.
pub fn keys(s: &str) -> String {
    if cfg!(target_os = "macos") {
        s.replace("Ctrl+", "Cmd+").replace("Alt+", "Option+").replace("Backspace", "Delete")
    } else {
        s.to_owned()
    }
}

/// The first of these font files that exists and can be parsed.
fn first_font(candidates: &[&str]) -> Option<Vec<u8>> {
    candidates.iter().find_map(|c| {
        let b = std::fs::read(c).ok()?;
        skrifa::FontRef::from_index(&b, 0).is_ok().then_some(b)
    })
}

/// Use the system fonts where there are any (Segoe UI on Windows, San Francisco on a Mac), egui's
/// own otherwise.
pub fn fonts(ctx: &egui::Context) {
    let mut defs = FontDefinitions::default();
    let ui = first_font(&[
        r"C:\Windows\Fonts\segoeui.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]);
    if let Some(b) = ui {
        defs.font_data.insert("ui".into(), std::sync::Arc::new(FontData::from_owned(b)));
        defs.families.get_mut(&FontFamily::Proportional).unwrap().insert(0, "ui".into());
    }
    let mono = first_font(&[
        r"C:\Windows\Fonts\consola.ttf",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]);
    if let Some(b) = mono {
        defs.font_data.insert("mono".into(), std::sync::Arc::new(FontData::from_owned(b)));
        defs.families.get_mut(&FontFamily::Monospace).unwrap().insert(0, "mono".into());
    }
    ctx.set_fonts(defs);
}

pub fn apply(ctx: &egui::Context, p: &Pal) {
    let theme = if p.dark { egui::Theme::Dark } else { egui::Theme::Light };
    ctx.set_theme(theme);
    ctx.style_mut_of(theme, |s| {
        s.text_styles = [
            (TextStyle::Small, FontId::proportional(11.0)),
            (TextStyle::Body, FontId::proportional(13.0)),
            (TextStyle::Button, FontId::proportional(13.0)),
            (TextStyle::Heading, FontId::proportional(15.0)),
            (TextStyle::Monospace, FontId::monospace(12.0)),
        ]
        .into();
        s.spacing.item_spacing = egui::vec2(8.0, 5.0);
        s.spacing.button_padding = egui::vec2(8.0, 3.0);
        s.spacing.interact_size.y = 22.0;
        s.spacing.slider_width = 150.0;
        s.spacing.menu_margin = egui::Margin::same(6);
        let v = &mut s.visuals;
        v.dark_mode = p.dark;
        v.override_text_color = None;
        v.panel_fill = p.bg;
        v.window_fill = p.bg2;
        v.extreme_bg_color = p.bg3;
        v.faint_bg_color = p.bg2;
        v.window_stroke = Stroke::new(1.0, p.line2);
        v.window_corner_radius = CornerRadius::same(8);
        v.menu_corner_radius = CornerRadius::same(6);
        v.selection.bg_fill = p.accent_bg;
        v.selection.stroke = Stroke::new(1.0, p.accent);
        v.hyperlink_color = p.accent;
        v.warn_fg_color = p.warn;
        v.error_fg_color = p.err;
        v.slider_trailing_fill = true;
        v.indent_has_left_vline = false;
        let r = CornerRadius::same(4);
        let w = &mut v.widgets;
        w.noninteractive.bg_fill = p.bg;
        w.noninteractive.weak_bg_fill = p.bg;
        w.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
        w.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
        w.noninteractive.corner_radius = r;
        w.inactive.bg_fill = p.line;
        w.inactive.weak_bg_fill = Color32::TRANSPARENT;
        w.inactive.bg_stroke = Stroke::NONE;
        w.inactive.fg_stroke = Stroke::new(1.0, p.text);
        w.inactive.corner_radius = r;
        w.hovered.bg_fill = p.line2;
        w.hovered.weak_bg_fill = p.hover;
        w.hovered.bg_stroke = Stroke::NONE;
        w.hovered.fg_stroke = Stroke::new(1.0, p.text);
        w.hovered.corner_radius = r;
        w.hovered.expansion = 0.0;
        w.active.bg_fill = p.accent;
        w.active.weak_bg_fill = p.accent_bg;
        w.active.bg_stroke = Stroke::NONE;
        w.active.fg_stroke = Stroke::new(1.0, p.text);
        w.active.corner_radius = r;
        w.active.expansion = 0.0;
        w.open.bg_fill = p.accent_bg;
        w.open.weak_bg_fill = p.accent_bg;
        w.open.bg_stroke = Stroke::NONE;
        w.open.fg_stroke = Stroke::new(1.0, p.text);
        w.open.corner_radius = r;
    });
}
