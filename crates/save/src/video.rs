//! Videos: an animated GIF made from pictures drawn with a colour map. Each frame keeps the colour
//! map's own colours, plus black and white for the scale bar and labels, so nothing is dithered
//! or guessed. Frames are encoded on any thread and written in order.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::SaveError;
use crate::render::RgbaImage;
use crate::safe::{IfExists, TempFile};

/// A quick hash for colours packed in a u32.
#[derive(Default)]
struct ColourHash(u64);

impl Hasher for ColourHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ *b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.0 = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

fn pack(c: [u8; 3]) -> u32 {
    (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32
}

fn distance(a: [u8; 3], b: [u8; 3]) -> u32 {
    a.iter().zip(&b).map(|(x, y)| (*x as i32 - *y as i32).pow(2) as u32).sum()
}

/// At most 256 colours for a GIF: a colour map's, with black and white.
#[derive(Clone, Debug)]
pub struct Palette {
    colours: Vec<[u8; 3]>,
    lookup: HashMap<u32, u8, BuildHasherDefault<ColourHash>>,
}

impl Palette {
    /// The colours of `lut` (a colour map as shown), with black and white added. A map with too
    /// many colours for that loses those closest to their neighbour, each drawn as that neighbour.
    pub fn for_colormap(lut: &[[u8; 3]]) -> Palette {
        let mut colours: Vec<[u8; 3]> = Vec::with_capacity(lut.len());
        for c in lut {
            if !colours.contains(c) {
                colours.push(*c);
            }
        }
        let extras: Vec<[u8; 3]> = [[0, 0, 0], [255, 255, 255]].into_iter().filter(|c| !colours.contains(c)).collect();
        while colours.len() + extras.len() > 256 {
            // Neighbours along the map are the colours nearest each other.
            let i = (0..colours.len() - 1).min_by_key(|&i| distance(colours[i], colours[i + 1])).unwrap_or(0);
            colours.remove(i + 1);
        }
        colours.extend(extras);
        let mut p = Palette { colours, lookup: HashMap::default() };
        for c in lut.iter().chain(&[[0, 0, 0], [255, 255, 255]]) {
            let k = p.nearest(*c);
            p.lookup.insert(pack(*c), k);
        }
        p
    }

    /// The colours, red, green and blue of each, for the file.
    pub fn rgb(&self) -> Vec<u8> {
        self.colours.iter().flatten().copied().collect()
    }

    pub fn len(&self) -> usize {
        self.colours.len()
    }

    pub fn is_empty(&self) -> bool {
        self.colours.is_empty()
    }

    /// The entry nearest a colour.
    pub fn nearest(&self, c: [u8; 3]) -> u8 {
        (0..self.colours.len()).min_by_key(|&i| distance(self.colours[i], c)).unwrap_or(0) as u8
    }

    /// Each pixel of a picture as its palette entry.
    pub fn indices(&self, im: &RgbaImage) -> Vec<u8> {
        let mut out = vec![0u8; im.width * im.height];
        out.par_chunks_mut(1 << 14).zip(im.rgba.par_chunks(4 << 14)).for_each(|(o, px)| {
            for (k, p) in o.iter_mut().zip(px.chunks_exact(4)) {
                let c = [p[0], p[1], p[2]];
                *k = match self.lookup.get(&pack(c)) {
                    Some(k) => *k,
                    None => self.nearest(c),
                };
            }
        });
        out
    }
}

/// A frame ready to go in the file, compressed.
pub struct GifFrame {
    frame: gif::Frame<'static>,
}

fn gif_err(e: gif::EncodingError) -> SaveError {
    match e {
        gif::EncodingError::Io(e) => SaveError::Io(e),
        other => SaveError::Invalid(format!("Could not write the GIF: {other}")),
    }
}

/// An animated GIF being written: to a temporary file beside the destination, moved into place
/// by [`GifFile::finish`] and deleted if it is dropped before that.
pub struct GifFile {
    tmp: TempFile,
    enc: gif::Encoder<BufWriter<File>>,
    width: usize,
    height: usize,
    delay: u16,
}

impl GifFile {
    /// A GIF of pictures `width` by `height` that loops for ever, each shown for `delay`
    /// hundredths of a second.
    pub fn create(dest: &Path, if_exists: IfExists, width: usize, height: usize, palette: &Palette, delay: u16) -> Result<GifFile, SaveError> {
        let (Ok(w), Ok(h)) = (u16::try_from(width), u16::try_from(height)) else {
            return Err(SaveError::Invalid(format!("A GIF can be at most 65535 pixels wide and high; this is {width} × {height}")));
        };
        let tmp = TempFile::begin(dest, if_exists)?;
        let file = OpenOptions::new().write(true).truncate(true).open(tmp.path())?;
        let mut enc = gif::Encoder::new(BufWriter::with_capacity(1 << 20, file), w, h, &palette.rgb()).map_err(gif_err)?;
        enc.set_repeat(gif::Repeat::Infinite).map_err(gif_err)?;
        Ok(GifFile { tmp, enc, width, height, delay: delay.max(1) })
    }

    /// Compress a picture as a frame. Any thread can do this, several at once.
    pub fn encode(palette: &Palette, im: &RgbaImage) -> GifFrame {
        let mut frame = gif::Frame { width: im.width as u16, height: im.height as u16, buffer: palette.indices(im).into(), ..Default::default() };
        frame.make_lzw_pre_encoded();
        GifFrame { frame }
    }

    /// Add the next frame.
    pub fn add(&mut self, f: GifFrame) -> Result<(), SaveError> {
        if (f.frame.width as usize, f.frame.height as usize) != (self.width, self.height) {
            return Err(SaveError::Invalid("A frame of a different size".into()));
        }
        let frame = gif::Frame { delay: self.delay, ..f.frame };
        self.enc.write_lzw_pre_encoded_frame(&frame).map_err(gif_err)
    }

    /// End the file and move it into place.
    pub fn finish(self) -> Result<PathBuf, SaveError> {
        let mut w = self.enc.into_inner().map_err(gif_err)?;
        w.flush()?;
        w.get_ref().sync_all()?;
        drop(w);
        self.tmp.commit()
    }
}

/// The delay between frames, in the hundredths of a second a GIF counts in, for a speed in frames
/// per second: from 2 (50 frames a second; most programs show anything faster slowly).
pub fn gif_delay(fps: f64) -> u16 {
    if !(fps > 0.0) {
        return 10;
    }
    (100.0 / fps).round().clamp(2.0, 65535.0) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grey_map_keeps_every_level_and_a_coloured_one_gains_black_and_white() {
        let grey: Vec<[u8; 3]> = (0..=255u8).map(|v| [v, v, v]).collect();
        let p = Palette::for_colormap(&grey);
        assert_eq!(p.len(), 256);
        let im = RgbaImage { width: 256, height: 1, rgba: grey.iter().flat_map(|c| [c[0], c[1], c[2], 255]).collect() };
        assert_eq!(p.indices(&im), (0..=255u8).collect::<Vec<_>>());
        // 256 colours, none black or white: two go, black and white come in.
        let map: Vec<[u8; 3]> = (0..=255u8).map(|i| [i, 40, 255 - i]).collect();
        let p = Palette::for_colormap(&map);
        assert_eq!(p.len(), 256);
        let rgb = p.rgb();
        let has = |c: [u8; 3]| rgb.chunks_exact(3).any(|x| x == c);
        assert!(has([0, 0, 0]) && has([255, 255, 255]));
        // Every map colour lands on an entry no further than its neighbour along the map.
        for c in &map {
            let k = p.nearest(*c) as usize;
            assert!(distance(p.colours[k], *c) <= 2, "{c:?}");
        }
    }

    #[test]
    fn speeds_become_hundredths_of_a_second() {
        assert_eq!(gif_delay(10.0), 10);
        assert_eq!(gif_delay(30.0), 3);
        assert_eq!(gif_delay(200.0), 2);
        assert_eq!(gif_delay(0.0), 10);
    }
}
