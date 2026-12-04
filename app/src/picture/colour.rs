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
    /// The texture of each, with the picture it was made from, how much it is shrunk and whether
    /// it is smoothed.
    tex: [Option<(Arc<Rgba>, (usize, bool), egui::TextureHandle)>; 2],
    /// The texture of the key to its colours, with the bytes it was made from.
    key: Option<(Arc<Vec<u8>>, egui::TextureHandle)>,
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
        self.key = None;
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

    /// The key to the colours on screen, as a texture.
    pub fn key_texture(&mut self, ctx: &egui::Context) -> Option<egui::TextureId> {
        let bytes = self.full.as_ref().or(self.quick.as_ref()).and_then(|c| c.key.clone());
        let Some(bytes) = bytes else {
            self.key = None;
            return None;
        };
        let side = ((bytes.len() / 4) as f64).sqrt() as usize;
        if self.key.as_ref().is_none_or(|k| !Arc::ptr_eq(&k.0, &bytes)) {
            let image = egui::ColorImage::from_rgba_unmultiplied([side, side], &bytes);
            self.key = Some((bytes, ctx.load_texture("colour key", image, egui::TextureOptions::LINEAR)));
        }
        self.key.as_ref().map(|k| k.1.id())
    }

    /// The pictures to draw, finished first: each with the part of the whole picture it covers, in
    /// full-size pixels, and its texture. `scale` is screen pixels to an image pixel. From one to
    /// one up each pixel is drawn as it is; smaller than that the picture is drawn from a copy
    /// shrunk by whole numbers and smoothed, and one wider than the card's texture is shrunk to fit.
    pub fn textures(&mut self, ctx: &egui::Context, max_side: usize, scale: f32) -> Vec<([usize; 4], egui::TextureId)> {
        let mut out = Vec::new();
        for (slot, c) in [self.full.clone(), self.quick.clone()].into_iter().enumerate() {
            let Some(c) = c else {
                self.tex[slot] = None;
                continue;
            };
            let zoomed_out = scale < 0.99;
            let shrink = if zoomed_out { (1.0 / scale.max(1e-6)).floor() as usize } else { 1 };
            let k = shrink.max(c.w.max(c.h).div_ceil(max_side.max(1))).max(1);
            let smooth = zoomed_out || c.part.step > 1;
            if self.tex[slot].as_ref().is_none_or(|t| !Arc::ptr_eq(&t.0, &c) || t.1 != (k, smooth)) {
                let shrunk = (k >= 2).then(|| c.reduced(k));
                let src = shrunk.as_ref().unwrap_or(&c);
                let image = egui::ColorImage::from_rgba_unmultiplied([src.w, src.h], &src.px);
                let filter = if smooth { egui::TextureFilter::Linear } else { egui::TextureFilter::Nearest };
                let options = egui::TextureOptions { magnification: filter, minification: filter, ..egui::TextureOptions::LINEAR };
                self.tex[slot] = Some((c.clone(), (k, smooth), ctx.load_texture(format!("colour picture {slot}"), image, options)));
            }
            if let Some((c, _, t)) = &self.tex[slot] {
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

#[cfg(test)]
mod tests {
    use super::*;
    use fsb_engine::graph::Part;
    use fsb_engine::filters::ImageInfo;

    fn picture(w: usize, h: usize, part: Part, f: impl Fn(usize, usize) -> [u8; 3]) -> Arc<Rgba> {
        let px = (0..w * h).flat_map(|at| {
            let [r, g, b] = f(at % w, at / w);
            [r, g, b, 255]
        });
        Arc::new(Rgba::new(w, h, px.collect(), part, Arc::new(ImageInfo { w: 8, h: 8, ..Default::default() })))
    }

    #[test]
    fn a_finished_picture_replaces_the_quick_one_and_a_grey_result_clears_both() {
        let mut s = ColourShown::default();
        assert!(!s.is_shown());
        let quick = picture(2, 2, Part { rect: [0, 0, 8, 8], step: 4 }, |_, _| [1, 2, 3]);
        let full = picture(8, 8, Part::whole(8, 8, 1), |x, y| [x as u8, y as u8, 9]);
        s.take(Some(quick), false);
        assert!(s.is_shown() && s.finished().is_none());
        // The quick picture's pixel stands for a block of four each way.
        assert_eq!(s.rgb_at(7, 7), Some([1, 2, 3]));
        s.take(Some(full), true);
        assert!(s.finished().is_some());
        assert_eq!(s.rgb_at(5, 6), Some([5, 6, 9]));
        assert_eq!(s.rgb_at(8, 0), None);
        s.take(None, true);
        assert!(!s.is_shown() && s.rgb_at(0, 0).is_none());
    }

    #[test]
    fn a_quick_picture_of_a_part_gives_its_bytes_there_and_the_finished_ones_elsewhere() {
        let mut s = ColourShown::default();
        s.take(Some(picture(8, 8, Part::whole(8, 8, 1), |_, _| [10, 10, 10])), true);
        s.take(Some(picture(2, 2, Part { rect: [4, 4, 6, 6], step: 1 }, |_, _| [200, 0, 0])), false);
        assert_eq!((s.rgb_at(4, 5), s.rgb_at(3, 5), s.rgb_at(6, 5)), (Some([200, 0, 0]), Some([10, 10, 10]), Some([10, 10, 10])));
    }

    #[test]
    fn a_part_is_where_its_full_size_pixels_are_on_screen() {
        let r = screen_rect([4, 2, 8, 6], egui::pos2(100.0, 50.0), 2.0);
        assert_eq!((r.min, r.max), (egui::pos2(108.0, 54.0), egui::pos2(116.0, 62.0)));
    }
}
