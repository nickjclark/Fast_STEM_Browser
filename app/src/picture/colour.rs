//! A picture that is already in colour (an Overlay's result): kept as the engine made it, drawn as
//! a texture in the place the grey picture would be, with the same pan and zoom.

use std::sync::Arc;

use eframe::egui::{self, Rect};
use fsb_engine::graph::Rgba;

/// The colour picture on screen: the finished one, and a quick one drawn over it while the
/// finished one is being worked out.
#[derive(Default)]
pub struct ColourShown {
    full: Option<Arc<Rgba>>,
    quick: Option<Arc<Rgba>>,
    /// The texture of each, with the picture it was made from.
    tex: [Option<(Arc<Rgba>, egui::TextureHandle)>; 2],
}

impl ColourShown {
    /// What the engine just handed over: a colour picture, or None when the result is a grey one.
    pub fn take(&mut self, got: Option<Arc<Rgba>>, full: bool) {
        match (got, full) {
            (Some(c), true) => {
                self.full = Some(c);
                self.quick = None;
            }
            (Some(c), false) => self.quick = Some(c),
            (None, _) => self.clear(),
        }
    }

    pub fn clear(&mut self) {
        self.full = None;
        self.quick = None;
        self.tex = Default::default();
    }

    /// A colour picture is what the picture shows.
    pub fn is_shown(&self) -> bool {
        self.full.is_some() || self.quick.is_some()
    }

    /// The finished picture, the whole of it at full size.
    pub fn finished(&self) -> Option<&Arc<Rgba>> {
        self.full.as_ref()
    }

    /// The three bytes at a pixel of the whole picture: the quick picture's where it covers it.
    pub fn rgb_at(&self, x: usize, y: usize) -> Option<[u8; 3]> {
        let at = |c: &Arc<Rgba>| {
            let r = c.part.rect;
            (x >= r[0] && x < r[2] && y >= r[1] && y < r[3]).then(|| c.rgb_at((x - r[0]) / c.part.step.max(1), (y - r[1]) / c.part.step.max(1))).flatten()
        };
        self.quick.as_ref().and_then(at).or_else(|| self.full.as_ref().and_then(at))
    }

    /// The pictures to draw, finished first: each with the part of the whole picture it covers, in
    /// full-size pixels, and its texture. A picture wider than the card's texture is drawn from a
    /// shrunk copy.
    pub fn textures(&mut self, ctx: &egui::Context, max_side: usize) -> Vec<([usize; 4], egui::TextureId)> {
        let mut out = Vec::new();
        for (slot, c) in [self.full.clone(), self.quick.clone()].into_iter().enumerate() {
            let Some(c) = c else {
                self.tex[slot] = None;
                continue;
            };
            if self.tex[slot].as_ref().is_none_or(|t| !Arc::ptr_eq(&t.0, &c)) {
                let side = c.w.max(c.h);
                let k = side.div_ceil(max_side.max(1));
                let shrunk = (k >= 2).then(|| c.reduced(k));
                let src = shrunk.as_ref().unwrap_or(&c);
                let image = egui::ColorImage::from_rgba_unmultiplied([src.w, src.h], &src.px);
                let options = egui::TextureOptions { magnification: if c.part.step > 1 { egui::TextureFilter::Linear } else { egui::TextureFilter::Nearest }, minification: egui::TextureFilter::Linear, ..egui::TextureOptions::LINEAR };
                self.tex[slot] = Some((c.clone(), ctx.load_texture(format!("colour picture {slot}"), image, options)));
            }
            if let Some((c, t)) = &self.tex[slot] {
                out.push((c.part.rect, t.id()));
            }
        }
        out
    }
}

/// Where a part of the picture, in full-size pixels, is on screen.
pub fn screen_rect(part: [usize; 4], origin: egui::Pos2, zoom: f32) -> Rect {
    Rect::from_min_max(origin + egui::vec2(part[0] as f32, part[1] as f32) * zoom, origin + egui::vec2(part[2] as f32, part[3] as f32) * zoom)
}
