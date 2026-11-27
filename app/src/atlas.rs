//! Small (64 px) pictures of every file seen, packed into one big texture. While the browser
//! is flung fast, tiles are drawn from here: one texture, small uploads, never blank once a
//! file has had any thumbnail.

use std::collections::{HashMap, VecDeque};

use browse_core::sched::Stage;
use browse_core::thumb::Thumb;
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, TextureHandle, TextureOptions};

const CELL: usize = 64;
const SIDE: usize = 4096;
const PER_ROW: usize = SIDE / CELL;
const CAP: usize = PER_ROW * PER_ROW; // 4096 files

pub struct Atlas {
    pub tex: TextureHandle,
    /// key -> (slot, width and height used in the cell, stage of the picture it came from)
    slots: HashMap<u64, (usize, usize, usize, Stage)>,
    order: VecDeque<u64>,
}

impl Atlas {
    pub fn new(ctx: &egui::Context) -> Self {
        let tex = ctx.load_texture("atlas", ColorImage::filled([SIDE, SIDE], Color32::TRANSPARENT), TextureOptions::LINEAR);
        Atlas { tex, slots: HashMap::new(), order: VecDeque::new() }
    }

    pub fn stage(&self, key: u64) -> Option<Stage> {
        self.slots.get(&key).map(|s| s.3)
    }

    /// Store a small copy of this thumbnail (box-averaged to fit 64 px).
    pub fn put(&mut self, key: u64, t: &Thumb, stage: Stage) {
        let s = t.w.max(t.h).div_ceil(CELL).max(1);
        let (mw, mh) = ((t.w / s).max(1), (t.h / s).max(1));
        let mut px = Vec::with_capacity(mw * mh);
        for y in 0..mh {
            for x in 0..mw {
                let mut acc = 0u32;
                let mut n = 0u32;
                for yy in y * s..((y + 1) * s).min(t.h) {
                    for xx in x * s..((x + 1) * s).min(t.w) {
                        acc += t.grey[yy * t.w + xx] as u32;
                        n += 1;
                    }
                }
                let g = (acc / n.max(1)) as u8;
                px.push(Color32::from_gray(g));
            }
        }
        let slot = match self.slots.get(&key) {
            Some(&(slot, ..)) => slot,
            None if self.slots.len() < CAP => self.slots.len(),
            None => {
                // Full: reuse the slot of the oldest picture.
                let old = self.order.pop_front().unwrap();
                self.slots.remove(&old).unwrap().0
            }
        };
        if !self.slots.contains_key(&key) {
            self.order.push_back(key);
        }
        self.slots.insert(key, (slot, mw, mh, stage));
        let pos = [(slot % PER_ROW) * CELL, (slot / PER_ROW) * CELL];
        self.tex.set_partial(pos, ColorImage::new([mw, mh], px), TextureOptions::LINEAR);
    }

    /// Texture coordinates of a file's small picture, and its aspect ratio (w / h).
    pub fn uv(&self, key: u64) -> Option<(Rect, f32)> {
        let &(slot, w, h, _) = self.slots.get(&key)?;
        let (x, y) = ((slot % PER_ROW) * CELL, (slot / PER_ROW) * CELL);
        let f = SIDE as f32;
        // Half a texel in from the edges, so linear filtering doesn't pick up the neighbour.
        let uv = Rect::from_min_max(
            Pos2::new((x as f32 + 0.5) / f, (y as f32 + 0.5) / f),
            Pos2::new((x + w) as f32 / f - 0.5 / f, (y + h) as f32 / f - 0.5 / f),
        );
        Some((uv, w as f32 / h as f32))
    }
}
