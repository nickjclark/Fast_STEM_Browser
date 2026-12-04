//! NumPy `.npy` files: one array, its shape and number type in a short text header. A 2-D array
//! is an image, a 4-D one a 4D-STEM scan (scan rows, scan columns, pattern rows, pattern columns).
//! A 3-D array is a video, a spectrum image or a 4D-STEM scan whose positions are listed one after
//! another, guessed from its shape (`readings`); when more than one is likely, each is a channel
//! of the file, the guess first, so the channel list switches between them.
//!
//! Numbers: floats of 32 and 64 bits, integers of 8 to 64 bits signed or not, and booleans, in
//! either byte order and in C or Fortran order. Little-endian C-order arrays of the types the
//! viewer reads directly are read straight from the file; anything else (big-endian, Fortran
//! order, 64-bit integers) is put in order in memory when the file is opened. Python objects,
//! complex numbers, 16-bit floats, text and records are refused with a message. No pixel size:
//! the file has none.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::{Image, Layout, Px, ScanTiming, err, file_size, floats, image_bytes, open_pixels, read_at};

/// The number type of an array, as its header names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}

impl Dtype {
    pub fn bytes(self) -> usize {
        match self {
            Dtype::Bool | Dtype::U8 | Dtype::I8 => 1,
            Dtype::U16 | Dtype::I16 => 2,
            Dtype::U32 | Dtype::I32 | Dtype::F32 => 4,
            Dtype::U64 | Dtype::I64 | Dtype::F64 => 8,
        }
    }

    /// The viewer's own pixel type, where it reads this type directly.
    fn px(self) -> Option<Px> {
        Some(match self {
            Dtype::Bool | Dtype::U8 => Px::U8,
            Dtype::I8 => Px::I8,
            Dtype::U16 => Px::U16,
            Dtype::I16 => Px::I16,
            Dtype::U32 => Px::U32,
            Dtype::I32 => Px::I32,
            Dtype::F32 => Px::F32,
            Dtype::F64 => Px::F64,
            Dtype::U64 | Dtype::I64 => return None,
        })
    }

    /// One value from its bytes, little-endian.
    fn value(self, b: &[u8]) -> f32 {
        match self {
            Dtype::Bool | Dtype::U8 => b[0] as f32,
            Dtype::I8 => b[0] as i8 as f32,
            Dtype::U16 => u16::from_le_bytes([b[0], b[1]]) as f32,
            Dtype::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
            Dtype::U32 => u32::from_le_bytes(b[..4].try_into().unwrap()) as f32,
            Dtype::I32 => i32::from_le_bytes(b[..4].try_into().unwrap()) as f32,
            Dtype::U64 => u64::from_le_bytes(b[..8].try_into().unwrap()) as f32,
            Dtype::I64 => i64::from_le_bytes(b[..8].try_into().unwrap()) as f32,
            Dtype::F32 => f32::from_le_bytes(b[..4].try_into().unwrap()),
            Dtype::F64 => f64::from_le_bytes(b[..8].try_into().unwrap()) as f32,
        }
    }
}

/// What an `.npy` file's header says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    /// Most significant byte first.
    pub big: bool,
    /// Fortran (column-major) order: the first index changes fastest.
    pub fortran: bool,
    /// Where the numbers start in the file.
    pub data_at: u64,
}

impl Header {
    fn values(&self) -> Option<usize> {
        self.shape.iter().try_fold(1usize, |a, s| a.checked_mul(*s))
    }

    /// Bytes of numbers the header declares.
    fn data_bytes(&self) -> Option<u64> {
        self.values()?.checked_mul(self.dtype.bytes()).map(|v| v as u64)
    }

    /// Read straight from the file: little-endian (or one byte), C order, a type read directly.
    fn direct(&self) -> bool {
        !self.fortran && (!self.big || self.dtype.bytes() == 1) && self.dtype.px().is_some()
    }

    /// The place in the file's numbers of the value at index `i` (one per axis).
    fn place(&self, i: &[usize]) -> usize {
        let mut at = 0;
        if self.fortran {
            for (k, s) in i.iter().zip(&self.shape).rev() {
                at = at * s + k;
            }
        } else {
            for (k, s) in i.iter().zip(&self.shape) {
                at = at * s + k;
            }
        }
        at
    }
}

/// Read and check an `.npy` header from the start of a file.
pub fn parse_header(b: &[u8]) -> Result<Header, String> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err("not a NumPy file".into());
    }
    let (len, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 if b.len() >= 12 => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
        v => return Err(format!("NumPy file version {v} isn't read")),
    };
    let text = b.get(start..start + len).ok_or("the file is shorter than its header says")?;
    let text = std::str::from_utf8(text).map_err(|_| "the file's header isn't text")?;
    let descr = value_of(text, "descr").ok_or("the file's header has no number type")?;
    if descr.starts_with('[') {
        return Err("arrays of records aren't read".into());
    }
    let descr = descr.trim_matches(|c| c == '\'' || c == '"');
    let (big, code) = match descr.split_at(1.min(descr.len())) {
        (">", c) => (true, c),
        ("<" | "|" | "=", c) => (false, c),
        _ => (false, descr),
    };
    let dtype = match code {
        "b1" | "?" => Dtype::Bool,
        "u1" | "B" => Dtype::U8,
        "i1" | "b" => Dtype::I8,
        "u2" => Dtype::U16,
        "i2" => Dtype::I16,
        "u4" => Dtype::U32,
        "i4" => Dtype::I32,
        "u8" => Dtype::U64,
        "i8" => Dtype::I64,
        "f4" => Dtype::F32,
        "f8" => Dtype::F64,
        c if c.starts_with('O') => return Err("it holds Python objects, not numbers (saved with allow_pickle)".into()),
        c if c.starts_with('c') => return Err("complex numbers aren't read".into()),
        "f2" | "e" => return Err("16-bit floats aren't read".into()),
        c => return Err(format!("numbers of type '{c}' aren't read")),
    };
    let fortran = match value_of(text, "fortran_order") {
        Some("True") => true,
        Some("False") => false,
        _ => return Err("the file's header doesn't give the order".into()),
    };
    let shape = value_of(text, "shape").ok_or("the file's header has no shape")?;
    let shape: Vec<usize> = shape
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('L').parse::<usize>().map_err(|_| "the file's header has a bad shape".to_string()))
        .collect::<Result<_, _>>()?;
    Ok(Header { shape, dtype, big, fortran, data_at: (start + len) as u64 })
}

/// The text of one entry of the header's dictionary: a quoted string, a word, a tuple or a list.
fn value_of<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let at = ["'", "\""].iter().find_map(|q| text.find(&format!("{q}{key}{q}")))? + key.len() + 2;
    let rest = text[at..].trim_start().strip_prefix(':')?.trim_start();
    let end = match rest.chars().next()? {
        '(' => rest.find(')')? + 1,
        '[' => rest.rfind(']')? + 1,
        q @ ('\'' | '"') => rest[1..].find(q)? + 2,
        _ => rest.find([',', '}']).unwrap_or(rest.len()),
    };
    Some(rest[..end].trim())
}

/// The header of the `.npy` file at `path`.
pub fn header(path: &Path) -> Result<Header, String> {
    let f = open_pixels(path).map_err(err)?;
    let len = file_size(path)?;
    let mut b = vec![0u8; 12.min(len as usize)];
    read_at(&f, 0, &mut b).map_err(err)?;
    let need = match b.get(6) {
        Some(1) if b.len() >= 10 => 10 + u16::from_le_bytes([b[8], b[9]]) as u64,
        Some(2 | 3) if b.len() >= 12 => 12 + u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as u64,
        _ => b.len() as u64,
    };
    // A real header is a few hundred bytes; one claiming more than a megabyte is damaged.
    let need = need.min(len).min(1 << 20) as usize;
    b.resize(need, 0);
    read_at(&f, 0, &mut b).map_err(err)?;
    let h = parse_header(&b)?;
    if h.data_bytes().is_none_or(|n| h.data_at.checked_add(n).is_none_or(|end| end > len)) {
        return Err("the file is shorter than its header says".into());
    }
    Ok(h)
}

/// How an array is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A 2-D array.
    Image,
    /// A 3-D array as frames along axis 0 or 2, the other two the image's rows and columns.
    Video { axis: usize },
    /// A 3-D array as a spectrum image: the energy channels along axis 0 or 2, the other two the
    /// scan's rows and columns. Shown as a series of energy slices for now.
    Spectra { axis: usize },
    /// A 4-D array, or a 3-D one whose first axis lists a square scan's positions row by row.
    FourD,
}

impl Kind {
    /// Its name in the channel list.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Image => "Image",
            Kind::Video { .. } => "Video",
            Kind::Spectra { .. } => "Spectrum image",
            Kind::FourD => FOURD_CHANNEL,
        }
    }
}

/// The channel name of a 3-D array read as 4D-STEM, when the file has other readings too (a
/// 4D-STEM file that is only that has the one channel "Sum").
pub const FOURD_CHANNEL: &str = "4D-STEM";

/// The side of a square scan of `n` positions, if `n` is a square of at least 2 x 2.
fn square_side(n: usize) -> Option<usize> {
    let k = (n as f64).sqrt().round() as usize;
    (k >= 2 && k * k == n).then_some(k)
}

/// How an array of this shape can be read, the likeliest first; empty for a shape that isn't an
/// image of any kind.
///
/// A 3-D array (a, b, c):
/// - a video has two image axes of about the same size (within 4 times) and its frames along the
///   other, first (NumPy's usual order) or last;
/// - a spectrum image has two scan axes of about the same size and a long energy axis: at least
///   100 channels and longer than both;
/// - a 4D-STEM scan listed position by position: `a` a square number of positions (16 x 16 or
///   more), `b` and `c` the pattern's rows and columns.
///
/// Each that fits is scored: a spectrum image with an energy axis at least twice the others,
/// last, scores highest; then a scan of at least 64 x 64 positions with square patterns; then a
/// video with square frames (frames first, then frames last); then the others that fit. A
/// spectrum image with its energy first is offered only when that axis is at least twice the
/// others.
pub fn readings(shape: &[usize]) -> Vec<Kind> {
    match shape.len() {
        2 => return vec![Kind::Image],
        4 => return vec![Kind::FourD],
        3 => {}
        _ => return Vec::new(),
    }
    let (a, b, c) = (shape[0], shape[1], shape[2]);
    let similar = |p: usize, q: usize| p.max(q) <= 4 * p.min(q).max(1);
    let long = |n: usize, p: usize, q: usize| n >= 100 && n > p.max(q);
    let mut found: Vec<(u32, Kind)> = Vec::new();
    if long(c, a, b) && similar(a, b) {
        found.push((if c >= 2 * a.max(b) { 90 } else { 40 }, Kind::Spectra { axis: 2 }));
    }
    if let Some(k) = square_side(a).filter(|k| *k >= 16 && similar(b, c)) {
        found.push((if k >= 64 && b == c { 80 } else { 20 }, Kind::FourD));
    }
    if similar(b, c) {
        found.push((if b == c { 70 } else { 50 }, Kind::Video { axis: 0 }));
    }
    if similar(a, b) && !long(c, a, b) {
        found.push((if a == b { 60 } else { 45 }, Kind::Video { axis: 2 }));
    }
    if long(a, b, c) && a >= 2 * b.max(c) && similar(b, c) {
        found.push((30, Kind::Spectra { axis: 0 }));
    }
    found.sort_by(|x, y| y.0.cmp(&x.0));
    let mut out: Vec<Kind> = found.into_iter().map(|f| f.1).collect();
    // Never two videos to choose between: the likelier one.
    if let Some(first) = out.iter().position(|k| matches!(k, Kind::Video { .. })) {
        let mut i = 0;
        out.retain(|k| {
            i += 1;
            !matches!(k, Kind::Video { .. }) || i - 1 == first
        });
    }
    if out.is_empty() {
        out.push(Kind::Video { axis: 0 });
    }
    out
}

/// The channel names of a file of this shape: one per reading, except that a 4D-STEM file with
/// no other reading has the 4D file's one channel, "Sum".
fn channel_names(kinds: &[Kind]) -> Vec<String> {
    if kinds == [Kind::FourD] {
        return vec![super::SCAN_PICTURE.into()];
    }
    kinds.iter().map(|k| k.name().to_string()).collect()
}

/// Files whose 3-D array was asked for as 4D-STEM, when that isn't its first reading: the 4D view
/// opens them as such (`open_4d`). A file opened in any other reading leaves the list.
static AS_FOURD: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Open one reading (`channel`) of an `.npy` file as an image.
pub(crate) fn open(path: &Path, channel: usize) -> Result<Image, String> {
    let h = header(path)?;
    let kinds = readings(&h.shape);
    if kinds.is_empty() {
        return Err(match h.shape.len() {
            0 => "it holds a single number, not an image".to_string(),
            1 => format!("it holds a list of {} numbers, not an image", h.shape[0]),
            n => format!("arrays of {n} dimensions aren't read"),
        });
    }
    let channel = channel.min(kinds.len() - 1);
    let kind = kinds[channel];
    let names = channel_names(&kinds);
    {
        let mut list = AS_FOURD.lock().unwrap();
        list.retain(|p| p != path);
        if kind == Kind::FourD && channel > 0 {
            list.push(path.to_path_buf());
        }
    }
    if kind == Kind::FourD {
        let mut im = super::image_of_4d(path, cube(path, &h)?)?;
        im.channels = names;
        im.channel = channel;
        return Ok(im);
    }
    // The frame axis, then the image's rows and columns, as axes of the array.
    let (frame_axis, y_axis, x_axis) = match kind {
        Kind::Image => (None, 0, 1),
        Kind::Video { axis } | Kind::Spectra { axis } if axis == 0 => (Some(0), 1, 2),
        _ => (Some(2), 0, 1),
    };
    let (w, hh) = (h.shape[x_axis], h.shape[y_axis]);
    let frames = frame_axis.map_or(1, |a| h.shape[a]);
    let (px, layout, mem) = if h.direct() {
        let px = h.dtype.px().unwrap();
        image_bytes(w, hh, frames, px)?;
        let frame_stride = if frame_axis == Some(2) { frames } else { 1 };
        (px, Layout::Contiguous { offset: h.data_at, frame_stride }, None)
    } else {
        image_bytes(w, hh, frames, Px::F32)?;
        (Px::F32, Layout::Contiguous { offset: 0, frame_stride: 1 }, Some(in_order(path, &h, frame_axis, y_axis, x_axis)?))
    };
    Ok(Image {
        w,
        h: hh,
        frames,
        px,
        scale: None,
        unit: String::new(),
        channels: names,
        channel,
        timing: ScanTiming::default(),
        missing_tiles: 0,
        spectra: Vec::new(),
        layout,
        stack: None,
        file: open_pixels(path).map_err(err)?,
        path: path.to_path_buf(),
        mem,
        lazy: None,
        facts: None,
    })
}

/// Every number of the file, as 32-bit floats, little-endian, frame after frame and row after row:
/// for files that can't be read straight from disk.
fn in_order(path: &Path, h: &Header, frame_axis: Option<usize>, y_axis: usize, x_axis: usize) -> Result<Vec<u8>, String> {
    let raw = all_bytes(path, h)?;
    let (w, hh) = (h.shape[x_axis], h.shape[y_axis]);
    let frames = frame_axis.map_or(1, |a| h.shape[a]);
    let mut out = floats(w * hh * frames)?;
    let b = h.dtype.bytes();
    let mut idx = vec![0usize; h.shape.len()];
    let mut one = [0u8; 8];
    let mut k = 0;
    for f in 0..frames {
        for y in 0..hh {
            for x in 0..w {
                if let Some(a) = frame_axis {
                    idx[a] = f;
                }
                idx[y_axis] = y;
                idx[x_axis] = x;
                let at = h.place(&idx) * b;
                out[k] = value_at(&raw[at..at + b], h, &mut one);
                k += 1;
            }
        }
    }
    Ok(out.iter().flat_map(|v| v.to_le_bytes()).collect())
}

/// One value from its bytes as stored.
fn value_at(s: &[u8], h: &Header, one: &mut [u8; 8]) -> f32 {
    if h.big && s.len() > 1 {
        let n = s.len();
        for (o, v) in one[..n].iter_mut().zip(s.iter().rev()) {
            *o = *v;
        }
        h.dtype.value(&one[..n])
    } else {
        h.dtype.value(s)
    }
}

/// The file's numbers, read whole, if they fit in memory.
fn all_bytes(path: &Path, h: &Header) -> Result<Vec<u8>, String> {
    let n = h.data_bytes().and_then(|n| usize::try_from(n).ok()).ok_or("the array is too large to hold in memory")?;
    if let Some(room) = crate::memory_room(0).filter(|r| (n as u64).saturating_mul(2) > *r) {
        return Err(format!("its numbers must be put in order in memory, which needs {:.1} GB, and {:.1} GB is free", n as f64 * 2e-9, room as f64 * 1e-9));
    }
    let mut raw = Vec::new();
    raw.try_reserve_exact(n).map_err(|_| "the array is too large to hold in memory".to_string())?;
    raw.resize(n, 0);
    read_at(&open_pixels(path).map_err(err)?, h.data_at, &mut raw).map_err(err)?;
    Ok(raw)
}

/// The file as 4D-STEM data: a 4-D array, or a 3-D one whose first reading is 4D-STEM or that was
/// asked for as 4D-STEM (`open` with that channel).
pub(crate) fn open_4d(path: &Path) -> Result<crate::fourd::Cube, String> {
    let h = header(path)?;
    let kinds = readings(&h.shape);
    let asked = AS_FOURD.lock().unwrap().iter().any(|p| p == path);
    if kinds.first() != Some(&Kind::FourD) && !(asked && kinds.contains(&Kind::FourD)) {
        return Err("not 4D-STEM data".into());
    }
    cube(path, &h)
}

/// The array as 4D-STEM data: scan rows and columns, pattern rows and columns.
fn cube(path: &Path, h: &Header) -> Result<crate::fourd::Cube, String> {
    let (scan, det) = match h.shape[..] {
        [a, b, c, d] => ([a, b], [c, d]),
        [n, c, d] => {
            let k = square_side(n).ok_or("its positions don't make a square scan")?;
            ([k, k], [c, d])
        }
        _ => return Err("not 4D-STEM data".into()),
    };
    if scan.iter().chain(&det).any(|v| *v == 0) {
        return Err("the array is empty".into());
    }
    match h.dtype.px() {
        // C order: each pattern's pixels together, patterns one after another.
        Some(px) if !h.fortran => crate::fourd::Cube::of_frames(path, scan, det, px, h.data_at, h.big),
        // Fortran order or 64-bit integers: put in order in memory.
        _ => {
            let raw = all_bytes(path, h)?;
            let b = h.dtype.bytes();
            let (np, n) = (det[0] * det[1], scan[0] * scan[1]);
            let mut out = Vec::new();
            out.try_reserve_exact(np * n).map_err(|_| "the array is too large to hold in memory".to_string())?;
            let mut idx = vec![0usize; h.shape.len()];
            let mut one = [0u8; 8];
            for i in 0..n {
                for p in 0..np {
                    let (dy, dx) = (p / det[1], p % det[1]);
                    if h.shape.len() == 4 {
                        idx.copy_from_slice(&[i / scan[1], i % scan[1], dy, dx]);
                    } else {
                        idx.copy_from_slice(&[i, dy, dx]);
                    }
                    let at = h.place(&idx) * b;
                    out.push(value_at(&raw[at..at + b], h, &mut one));
                }
            }
            crate::fourd::Cube::of_values(path, scan, det, out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(dict: &str) -> Vec<u8> {
        let mut text = dict.to_string();
        while (10 + text.len() + 1) % 64 != 0 {
            text.push(' ');
        }
        text.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend((text.len() as u16).to_le_bytes());
        b.extend(text.as_bytes());
        b
    }

    #[test]
    fn headers_give_shape_type_order_and_byte_order() {
        let h = parse_header(&head("{'descr': '>i2', 'fortran_order': True, 'shape': (3, 4, 5), }")).unwrap();
        assert_eq!((h.shape.clone(), h.dtype, h.big, h.fortran, h.data_at % 64), (vec![3, 4, 5], Dtype::I16, true, true, 0));
        let h = parse_header(&head("{'descr': '|u1', 'fortran_order': False, 'shape': (7,), }")).unwrap();
        assert_eq!((h.shape, h.dtype, h.big), (vec![7], Dtype::U8, false));
        assert!(parse_header(&head("{'descr': '|O', 'fortran_order': False, 'shape': (2, 2), }")).unwrap_err().contains("Python objects"));
        assert!(parse_header(&head("{'descr': '<c8', 'fortran_order': False, 'shape': (2, 2), }")).unwrap_err().contains("complex"));
        assert!(parse_header(&head("{'descr': [('a', '<f4')], 'fortran_order': False, 'shape': (2,), }")).unwrap_err().contains("records"));
        assert!(parse_header(b"PK\x03\x04 not numpy").is_err());
    }

    #[test]
    fn places_follow_the_order() {
        let c = Header { shape: vec![2, 3, 4], dtype: Dtype::U8, big: false, fortran: false, data_at: 0 };
        assert_eq!(c.place(&[1, 2, 3]), 23);
        let f = Header { fortran: true, ..c };
        assert_eq!(f.place(&[1, 2, 3]), 1 + 2 * (2 + 3 * 3));
    }

    #[test]
    fn three_axes_are_guessed_from_their_sizes() {
        use Kind::*;
        // Frames first, square frames: a video, and nothing else likely.
        assert_eq!(readings(&[2, 48, 48]), vec![Video { axis: 0 }]);
        assert_eq!(readings(&[100, 512, 512]), vec![Video { axis: 0 }]);
        // Frames last.
        assert_eq!(readings(&[512, 512, 40]), vec![Video { axis: 2 }]);
        // A long last axis: a spectrum image.
        assert_eq!(readings(&[64, 80, 2048])[0], Spectra { axis: 2 });
        // A square number of positions of square patterns: 4D-STEM first, a video second.
        assert_eq!(readings(&[65536, 128, 128]), vec![FourD, Video { axis: 0 }, Spectra { axis: 0 }]);
        // Fewer positions: a video first.
        assert_eq!(readings(&[400, 64, 64]), vec![Video { axis: 0 }, Spectra { axis: 0 }, FourD]);
        assert_eq!(readings(&[64, 80, 2048]), vec![Spectra { axis: 2 }]);
        // A long first axis: a video, or a spectrum image with its energy first.
        assert_eq!(readings(&[2048, 64, 64]), vec![Video { axis: 0 }, Spectra { axis: 0 }]);
        assert_eq!(readings(&[5, 6]), vec![Image]);
        assert_eq!(readings(&[2, 3, 4, 5]), vec![FourD]);
        assert!(readings(&[5]).is_empty());
    }
}
