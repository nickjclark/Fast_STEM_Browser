//! What travels along a wire, and what is known of it before it is worked out.

use std::sync::Arc;

use crate::fourd::mask::{Cross, Fill, Marks, mean_without};
use crate::fourd::{Cube, Held, Microscope};
use crate::filters::{ImageInfo, Params, Plane, PlaneData, Shading};
use crate::n2v::filter::Model;
use crate::spectrum::{EelsSignal, EnergyAxis};

/// The kinds of thing a wire carries. A wire joins an output to an input of the same kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataKind {
    Image,
    /// A picture already in colour: an overlay of several maps.
    Colour,
    SpectrumImage,
    FourD,
    Spectrum,
    Model,
}

impl DataKind {
    /// What it is called to the user, in lower case.
    pub fn name(&self) -> &'static str {
        match self {
            DataKind::Image => "image",
            DataKind::Colour => "colour picture",
            DataKind::SpectrumImage => "spectrum image",
            DataKind::FourD => "4D scan",
            DataKind::Spectrum => "spectrum",
            DataKind::Model => "model",
        }
    }
}

/// What is on a wire: a handle to shared data, never a copy.
#[derive(Clone)]
pub enum Data {
    Image(Image),
    Colour(Arc<Rgba>),
    SpectrumImage(Arc<EelsSignal>),
    FourD(Scan),
    Spectrum(Arc<Curves>),
    Model(Arc<Model>),
}

impl Data {
    pub fn kind(&self) -> DataKind {
        match self {
            Data::Image(_) => DataKind::Image,
            Data::Colour(_) => DataKind::Colour,
            Data::SpectrumImage(_) => DataKind::SpectrumImage,
            Data::FourD(_) => DataKind::FourD,
            Data::Spectrum(_) => DataKind::Spectrum,
            Data::Model(_) => DataKind::Model,
        }
    }
}

/// An image: one frame or many, shared without copying.
#[derive(Clone)]
pub struct Image {
    /// `frames` frames one after another, each `w` x `h`.
    pub data: PlaneData,
    pub w: usize,
    pub h: usize,
    pub frames: usize,
    /// Which part of the whole image these pixels are.
    pub part: Part,
    /// The whole image at full size: its size, pixel size, channel names and scan timing.
    pub info: Arc<ImageInfo>,
    pub values: Values,
}

impl Image {
    /// One frame as the plane a filter works on, without copying it.
    pub fn frame(&self, k: usize) -> Plane {
        let (buf, at) = self.data.buffer();
        Plane { w: self.w, h: self.h, data: PlaneData::frame(buf.clone(), at + k * self.w * self.h, self.w * self.h) }
    }
}

/// The part of a whole image that some pixels cover: a rectangle of it in full-size pixels
/// (x0, y0, x1, y1), and how many full-size pixels each pixel stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Part {
    pub rect: [usize; 4],
    pub step: usize,
}

impl Part {
    /// The whole of a `w` x `h` image, one pixel in every `step` each way.
    pub fn whole(w: usize, h: usize, step: usize) -> Part {
        Part { rect: [0, 0, w, h], step }
    }
}

/// What an image's numbers are: their unit (empty for counts, "eV" for a shift map, "%" for
/// strain) and how they are best coloured.
#[derive(Clone, Debug, PartialEq)]
pub struct Values {
    pub unit: String,
    pub look: Shading,
}

impl Values {
    /// Counts, coloured as an image.
    pub fn counts() -> Values {
        Values { unit: String::new(), look: Shading::Image }
    }
}

/// A picture in colour, four bytes a pixel (red, green, blue, 255).
pub struct Rgba {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
    pub part: Part,
    /// The whole picture at full size: its size, pixel size and channel names.
    pub info: Arc<ImageInfo>,
    /// How bright each pixel is (0 to 255), for its statistics, its FFT and the value beside it.
    pub bright: PlaneData,
    /// A key to its colours, drawn over it on screen: a square, four bytes a pixel.
    pub key: Option<Arc<Vec<u8>>>,
    /// What a saved file's name gains.
    pub ending: &'static str,
    /// The image the colours stand for, which a file of numbers (Each output, a Save box, Batch)
    /// is written from.
    pub plain: Option<Arc<Image>>,
}

/// What a filter gives for an output that is a colour picture: its bytes, and its key if it has one.
pub struct Coloured {
    pub px: Vec<u8>,
    pub key: Option<Vec<u8>>,
    pub ending: &'static str,
    /// The numbers the colours stand for, one for each pixel.
    pub plain: Option<Vec<f32>>,
}

impl Rgba {
    pub fn new(w: usize, h: usize, px: Vec<u8>, part: Part, info: Arc<ImageInfo>) -> Rgba {
        let bright: Vec<f32> = px.chunks_exact(4).map(|c| 0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32).collect();
        Rgba { w, h, px, part, info, bright: bright.into(), key: None, ending: "_overlay", plain: None }
    }

    /// The same with a key and a file name ending.
    pub fn with(mut self, key: Option<Arc<Vec<u8>>>, ending: &'static str) -> Rgba {
        self.key = key;
        self.ending = ending;
        self
    }

    /// The same with the image its colours stand for.
    pub fn with_plain(mut self, plain: Option<Arc<Image>>) -> Rgba {
        self.plain = plain;
        self
    }

    /// Its brightness as an image: what the statistics and the FFT are made of.
    pub fn as_image(&self) -> Image {
        Image { data: self.bright.clone(), w: self.w, h: self.h, frames: 1, part: self.part, info: self.info.clone(), values: Values::counts() }
    }

    /// One pixel's three bytes.
    pub fn rgb_at(&self, x: usize, y: usize) -> Option<[u8; 3]> {
        (x < self.w && y < self.h).then(|| {
            let i = (y * self.w + x) * 4;
            [self.px[i], self.px[i + 1], self.px[i + 2]]
        })
    }

    /// One pixel in every `k` each way, each the mean of the `k` x `k` it stands for.
    pub fn reduced(&self, k: usize) -> Rgba {
        let k = k.max(1);
        let (nw, nh) = (self.w.div_ceil(k), self.h.div_ceil(k));
        let mut px = vec![255u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                let (x1, y1) = (((x + 1) * k).min(self.w), ((y + 1) * k).min(self.h));
                let mut sum = [0u32; 3];
                for sy in y * k..y1 {
                    for sx in x * k..x1 {
                        let i = (sy * self.w + sx) * 4;
                        sum[0] += self.px[i] as u32;
                        sum[1] += self.px[i + 1] as u32;
                        sum[2] += self.px[i + 2] as u32;
                    }
                }
                let n = ((x1 - x * k) * (y1 - y * k)).max(1) as u32;
                let o = (y * nw + x) * 4;
                for c in 0..3 {
                    px[o + c] = ((sum[c] + n / 2) / n) as u8;
                }
            }
        }
        Rgba::new(nw, nh, px, Part { rect: self.part.rect, step: self.part.step * k }, self.info.clone()).with(self.key.clone(), self.ending)
    }

    /// A rectangle of it, `w` x `h` from (`x0`, `y0`), at full size.
    pub fn cropped(&self, x0: usize, y0: usize, w: usize, h: usize) -> Rgba {
        let mut px = Vec::with_capacity(w * h * 4);
        for y in y0..y0 + h {
            px.extend_from_slice(&self.px[(y * self.w + x0) * 4..(y * self.w + x0 + w) * 4]);
        }
        let (px0, py0) = (self.part.rect[0] + x0, self.part.rect[1] + y0);
        Rgba::new(w, h, px, Part { rect: [px0, py0, px0 + w, py0 + h], step: 1 }, self.info.clone()).with(self.key.clone(), self.ending)
    }
}

/// A 4D scan as held in memory, with the file it came from.
#[derive(Clone)]
pub struct Scan {
    /// The patterns: binned for a quick result, full size for the finished one.
    pub held: Arc<Held>,
    /// The full-size patterns, when `held` is binned: read from the file or packed in memory.
    pub full: Option<Arc<Held>>,
    /// Pattern pixels to leave out (the file's mask, the detector's cross, hot and blinking
    /// pixels): every step leaves them out. Leaving them out changes no data.
    pub left_out: Option<Arc<Vec<bool>>>,
    /// The same for the full-size patterns.
    pub left_out_full: Option<Arc<Vec<bool>>>,
    /// What each pixel of the finest patterns is left out for, to show on the pattern.
    pub marks: Option<Arc<Marks>>,
    /// The cross left out, in full pattern pixels; None when there is none.
    pub cross: Option<Cross>,
    /// The file: step sizes, its own marked pixels, and the patterns at full size.
    pub cube: Arc<Cube>,
    /// The microscope's settings, which SSB reads.
    pub microscope: Arc<Microscope>,
}

impl Scan {
    /// The pixels left out of patterns `held` (the held copy or the full-size one).
    pub fn mask_of(&self, held: &Held) -> Option<&[bool]> {
        let per = held.det[0] * held.det[1];
        if self.full.as_ref().is_some_and(|f| f.id() == held.id()) {
            return self.left_out_full.as_deref().map(|m| m.as_slice()).filter(|m| m.len() == per);
        }
        self.left_out.as_deref().map(|m| m.as_slice()).filter(|m| m.len() == per)
    }

    /// The held copy's mean pattern with the pixels left out filled from their neighbours, for
    /// finding the bright disc.
    pub fn disc_mean(&self) -> Vec<f32> {
        mean_without(&self.held.mean, self.held.det, self.mask_of(&self.held))
    }

    /// How to fill the pixels left out of patterns `held`, if any are.
    pub fn fill_of(&self, held: &Held) -> Option<Fill> {
        self.mask_of(held).filter(|m| m.iter().any(|v| *v)).map(|m| Fill::of(m, held.det))
    }
}

/// Curves along one axis: a summed spectrum, the spectra of PCA's components, a pattern's radial
/// or angle profile.
pub struct Curves {
    pub start: f64,
    pub step: f64,
    /// The axis' unit ("eV", "mrad") and the values' unit.
    pub unit: String,
    pub value_unit: String,
    /// Each curve with its name.
    pub each: Vec<(String, Vec<f64>)>,
}

/// What is known of an output before it is worked out.
#[derive(Clone, Debug)]
pub enum Shape {
    /// `frames` is as far as is known before the run: PCA's count of maps is only certain after.
    Image { info: ImageInfo, frames: usize, values: Values },
    Colour { info: ImageInfo },
    SpectrumImage { nx: usize, ny: usize, energy: EnergyAxis, step: Option<(f64, String)> },
    /// `convergence` in mrad and `kv`, where the file or the user gave them; `quad`: the frames
    /// come from a Merlin Quad.
    FourD { scan: [usize; 2], det: [usize; 2], scan_step: Option<(f64, String)>, det_step: Option<(f64, String)>, convergence: Option<f64>, kv: Option<f64>, quad: bool },
    Spectrum { n: usize, curves: usize, unit: String },
    Model { deconvolves: bool },
    /// Not known yet: a file not opened, or an input with no wire.
    Unknown(DataKind),
}

impl Shape {
    pub fn kind(&self) -> DataKind {
        match self {
            Shape::Image { .. } => DataKind::Image,
            Shape::Colour { .. } => DataKind::Colour,
            Shape::SpectrumImage { .. } => DataKind::SpectrumImage,
            Shape::FourD { .. } => DataKind::FourD,
            Shape::Spectrum { .. } => DataKind::Spectrum,
            Shape::Model { .. } => DataKind::Model,
            Shape::Unknown(k) => *k,
        }
    }
}

/// What one wire will bring to an input: what it will be, and the wire's own settings.
#[derive(Clone, Debug)]
pub struct Feed {
    pub shape: Shape,
    pub v: Params,
}
