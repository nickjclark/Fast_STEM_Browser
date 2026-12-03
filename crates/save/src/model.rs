//! What gets saved: pixels, their shape and type, axes and metadata.

use crate::{Meta, SaveError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelType { U8, I8, U16, I16, U32, I32, U64, I64, F32, F64, C64, C128 }

impl PixelType {
    pub const ALL: [PixelType; 12] = [
        PixelType::U8, PixelType::I8, PixelType::U16, PixelType::I16, PixelType::U32, PixelType::I32,
        PixelType::U64, PixelType::I64, PixelType::F32, PixelType::F64, PixelType::C64, PixelType::C128,
    ];
    pub fn bytes(self) -> usize {
        use PixelType::*;
        match self {
            U8 | I8 => 1,
            U16 | I16 => 2,
            U32 | I32 | F32 => 4,
            U64 | I64 | F64 | C64 => 8,
            C128 => 16,
        }
    }
    /// The NumPy name of the type.
    pub fn name(self) -> &'static str {
        use PixelType::*;
        match self {
            U8 => "uint8", I8 => "int8", U16 => "uint16", I16 => "int16", U32 => "uint32", I32 => "int32",
            U64 => "uint64", I64 => "int64", F32 => "float32", F64 => "float64", C64 => "complex64",
            C128 => "complex128",
        }
    }
    pub fn is_complex(self) -> bool {
        matches!(self, PixelType::C64 | PixelType::C128)
    }
}

/// Rust types that can be pixels. Complex pixels are `[f32; 2]` or `[f64; 2]`.
pub trait Element: bytemuck::Pod {
    const TYPE: PixelType;
}
macro_rules! element {
    ($($t:ty => $v:ident),*) => { $(impl Element for $t { const TYPE: PixelType = PixelType::$v; })* };
}
element!(u8 => U8, i8 => I8, u16 => U16, i16 => I16, u32 => U32, i32 => I32, u64 => U64, i64 => I64,
         f32 => F32, f64 => F64, [f32; 2] => C64, [f64; 2] => C128);

/// Pixels that are read as they are saved, for data too large to hold in memory.
pub trait BlockSource: Sync {
    /// Fill `out` with the block starting at `start` of size `count`, in row-major order and
    /// native byte order.
    fn read_block(&self, start: &[usize], count: &[usize], out: &mut [u8]) -> Result<(), String>;
}

#[derive(Clone, Copy)]
pub enum Source<'a> {
    /// All pixels, row-major, native byte order.
    Memory(&'a [u8]),
    Blocks(&'a dyn BlockSource),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    pub name: String,
    /// Length of one step in `units`.
    pub scale: f64,
    pub offset: f64,
    pub units: String,
    /// True for navigation axes (frames, scan positions), false for signal axes.
    pub navigate: bool,
}

impl Axis {
    pub fn new(name: &str, scale: f64, offset: f64, units: &str, navigate: bool) -> Self {
        Axis { name: name.into(), scale, offset, units: units.into(), navigate }
    }
}

/// One dataset to save: an image, a series, a spectrum image, or anything else with axes.
#[derive(Clone)]
pub struct Signal<'a> {
    pub title: String,
    pub pixel_type: PixelType,
    /// Size of each dimension, slowest first: (y, x), (frame, y, x) or (y, x, energy).
    pub shape: Vec<usize>,
    /// One per dimension, in the same order as `shape`.
    pub axes: Vec<Axis>,
    pub source: Source<'a>,
    /// HyperSpy's signal type, such as "EELS"; empty for images.
    pub signal_type: String,
    /// What the values are, such as "Intensity".
    pub quantity: String,
    /// Extra HyperSpy metadata, merged over the defaults.
    pub metadata: Meta,
    /// The source file's metadata, carried across unchanged.
    pub original_metadata: Meta,
    /// The layer stack, if any.
    pub recipe: Option<crate::Recipe>,
    /// The graph that made the image, as JSON, where it is not a plain line of layers (which the
    /// `recipe` holds). A signal has one or the other.
    pub graph: Option<serde_json::Value>,
}

impl<'a> Signal<'a> {
    pub fn new(title: &str, pixel_type: PixelType, shape: Vec<usize>, axes: Vec<Axis>, source: Source<'a>) -> Self {
        Signal {
            title: title.into(), pixel_type, shape, axes, source,
            signal_type: String::new(), quantity: "Intensity".into(),
            metadata: Meta::map(), original_metadata: Meta::map(), recipe: None, graph: None,
        }
    }

    /// A 2D image, uncalibrated until [`Signal::calibrated`].
    pub fn image<T: Element>(title: &str, h: usize, w: usize, data: &'a [T]) -> Self {
        let axes = vec![Axis::new("y", 1.0, 0.0, "", false), Axis::new("x", 1.0, 0.0, "", false)];
        Self::new(title, T::TYPE, vec![h, w], axes, Source::Memory(bytemuck::cast_slice(data)))
    }

    /// A series of images, one after another.
    pub fn series<T: Element>(title: &str, frames: usize, h: usize, w: usize, data: &'a [T]) -> Self {
        let axes = vec![Axis::new("frame", 1.0, 0.0, "", true), Axis::new("y", 1.0, 0.0, "", false),
                        Axis::new("x", 1.0, 0.0, "", false)];
        Self::new(title, T::TYPE, vec![frames, h, w], axes, Source::Memory(bytemuck::cast_slice(data)))
    }

    /// A spectrum image: (y, x, energy).
    pub fn spectrum_image<T: Element>(title: &str, ny: usize, nx: usize, ne: usize, data: &'a [T]) -> Self {
        let axes = vec![Axis::new("y", 1.0, 0.0, "", true), Axis::new("x", 1.0, 0.0, "", true),
                        Axis::new("Energy loss", 1.0, 0.0, "eV", false)];
        Self::new(title, T::TYPE, vec![ny, nx, ne], axes, Source::Memory(bytemuck::cast_slice(data)))
    }

    /// Set the pixel size and unit of the y and x axes.
    pub fn calibrated(mut self, scale: f64, units: &str) -> Self {
        for a in self.axes.iter_mut().filter(|a| a.name == "x" || a.name == "y") {
            a.scale = scale;
            a.units = units.into();
        }
        self
    }

    pub fn total_bytes(&self) -> u64 {
        self.shape.iter().map(|&n| n as u64).product::<u64>() * self.pixel_type.bytes() as u64
    }

    pub(crate) fn validate(&self) -> Result<(), SaveError> {
        let bad = |m: String| Err(SaveError::Invalid(format!("{}: {m}", self.title)));
        if self.shape.is_empty() || self.shape.contains(&0) {
            return bad(format!("empty shape {:?}", self.shape));
        }
        if self.axes.len() != self.shape.len() {
            return bad(format!("{} axes for {} dimensions", self.axes.len(), self.shape.len()));
        }
        if let Some(a) = self.axes.iter().find(|a| !a.scale.is_finite() || !a.offset.is_finite()) {
            return bad(format!("axis {} has a scale or offset that is not a number", a.name));
        }
        if let Source::Memory(b) = self.source {
            if b.len() as u64 != self.total_bytes() {
                return bad(format!("{} bytes of pixels, expected {}", b.len(), self.total_bytes()));
            }
        }
        Ok(())
    }

    /// Fill `out` with a block of pixels.
    pub(crate) fn read_block(&self, start: &[usize], count: &[usize], out: &mut [u8]) -> Result<(), SaveError> {
        match self.source {
            Source::Memory(b) => {
                copy_block(b, &self.shape, self.pixel_type.bytes(), start, count, out);
                Ok(())
            }
            Source::Blocks(s) => s.read_block(start, count, out).map_err(SaveError::Source),
        }
    }

    /// (frames, height, width) for an image or a series of images.
    pub(crate) fn frame_shape(&self) -> Result<(usize, usize, usize), SaveError> {
        let nav: Vec<bool> = self.axes.iter().map(|a| a.navigate).collect();
        match (self.shape.as_slice(), nav.as_slice()) {
            (&[h, w], [false, false]) => Ok((1, h, w)),
            (&[n, h, w], [true, false, false]) => Ok((n, h, w)),
            _ => Err(SaveError::Invalid(format!(
                "{}: this export needs an image or a series of images, not a shape of {:?}", self.title, self.shape))),
        }
    }

    /// Read one frame of an image or series as bytes.
    pub(crate) fn read_frame(&self, frame: usize, out: &mut Vec<u8>) -> Result<(), SaveError> {
        let (_, h, _) = self.frame_shape()?;
        self.read_rows(frame, 0, h, out)
    }

    /// Read rows `y0..y0 + rows` of one frame of an image or series as bytes.
    pub(crate) fn read_rows(&self, frame: usize, y0: usize, rows: usize, out: &mut Vec<u8>) -> Result<(), SaveError> {
        let (n, h, w) = self.frame_shape()?;
        if frame >= n {
            return Err(SaveError::Invalid(format!("{}: no frame {frame} (it has {n})", self.title)));
        }
        if y0 + rows > h {
            return Err(SaveError::Invalid(format!("{}: no rows {y0} to {} (it has {h})", self.title, y0 + rows)));
        }
        out.resize(rows * w * self.pixel_type.bytes(), 0);
        if self.shape.len() == 2 {
            self.read_block(&[y0, 0], &[rows, w], out)
        } else {
            self.read_block(&[frame, y0, 0], &[1, rows, w], out)
        }
    }
}

/// Copy a block out of a row-major array.
pub(crate) fn copy_block(src: &[u8], shape: &[usize], elem: usize, start: &[usize], count: &[usize], out: &mut [u8]) {
    let n = shape.len();
    let mut stride = vec![elem; n];
    for d in (0..n - 1).rev() {
        stride[d] = stride[d + 1] * shape[d + 1];
    }
    let run = count[n - 1] * elem;
    let mut idx = vec![0usize; n - 1];
    let mut o = 0;
    loop {
        let mut off = start[n - 1] * elem;
        for d in 0..n - 1 {
            off += (start[d] + idx[d]) * stride[d];
        }
        out[o..o + run].copy_from_slice(&src[off..off + run]);
        o += run;
        let mut d = n - 1;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            idx[d] += 1;
            if idx[d] < count[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

/// Convert pixels to f32 (complex pixels to their magnitude).
pub(crate) fn to_f32(ty: PixelType, bytes: &[u8], out: &mut Vec<f32>) {
    out.clear();
    fn conv<T: bytemuck::Pod>(b: &[u8], out: &mut Vec<f32>, f: impl Fn(T) -> f32) {
        out.extend(b.chunks_exact(size_of::<T>()).map(|c| f(bytemuck::pod_read_unaligned::<T>(c))));
    }
    match ty {
        PixelType::U8 => conv::<u8>(bytes, out, |v| v as f32),
        PixelType::I8 => conv::<i8>(bytes, out, |v| v as f32),
        PixelType::U16 => conv::<u16>(bytes, out, |v| v as f32),
        PixelType::I16 => conv::<i16>(bytes, out, |v| v as f32),
        PixelType::U32 => conv::<u32>(bytes, out, |v| v as f32),
        PixelType::I32 => conv::<i32>(bytes, out, |v| v as f32),
        PixelType::U64 => conv::<u64>(bytes, out, |v| v as f32),
        PixelType::I64 => conv::<i64>(bytes, out, |v| v as f32),
        PixelType::F32 => conv::<f32>(bytes, out, |v| v),
        PixelType::F64 => conv::<f64>(bytes, out, |v| v as f32),
        PixelType::C64 => conv::<[f32; 2]>(bytes, out, |v| v[0].hypot(v[1])),
        PixelType::C128 => conv::<[f64; 2]>(bytes, out, |v| v[0].hypot(v[1]) as f32),
    }
}
