//! What travels along a wire, and what is known of it before it is worked out.

use std::sync::Arc;

use crate::fourd::{Cube, Held, Microscope};
use crate::layers::{ImageInfo, Params, Plane, PlaneData, Shading};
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

/// A picture in colour, four bytes a pixel.
pub struct Rgba {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
    pub part: Part,
    pub info: ImageInfo,
}

/// A 4D scan as held in memory, with the file it came from.
#[derive(Clone)]
pub struct Scan {
    /// The patterns: binned for a quick result, full size for the finished one.
    pub held: Arc<Held>,
    /// The full-size patterns, when `held` is binned: read from the file or packed in memory.
    pub full: Option<Arc<Held>>,
    /// Pattern pixels to leave out (hot pixels, the detector's cross). Leaving them out changes
    /// no data.
    pub left_out: Option<Arc<Vec<bool>>>,
    /// The same for the full-size patterns.
    pub left_out_full: Option<Arc<Vec<bool>>>,
    /// The width in pixels of the cross a Merlin Quad's raw frames have no mask for, left out of
    /// the patterns; None when there is none.
    pub cross: Option<usize>,
    /// The file: step sizes, its own marked pixels, and the patterns at full size.
    pub cube: Arc<Cube>,
    /// The microscope's settings, which SSB reads.
    pub microscope: Arc<Microscope>,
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
    Colour { w: usize, h: usize },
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
