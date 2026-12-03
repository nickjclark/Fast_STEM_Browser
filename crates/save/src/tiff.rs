//! TIFF export with calibration ImageJ / Fiji reads.
//!
//! Calibration is stored the way ImageJ writes it: pixels per unit in the X and Y resolution
//! tags, and the unit, origin and frame interval in an "ImageJ=" description. Series under
//! 4 GB have one directory per frame, so any TIFF reader sees all frames. Larger series use
//! ImageJ's own layout (one directory, frames one after another), which ImageJ and tifffile
//! read but simpler readers show as a single image.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::model::{PixelType, Signal, to_f32};
use crate::safe::{IfExists, write_atomic};
use crate::{Job, SaveError, Stage};

/// How values become 16-bit integers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum U16Scaling {
    /// Map the data's smallest and largest finite values to 0 and 65535.
    #[default]
    Auto,
    /// Map this range to 0 and 65535; values outside it are clipped.
    Range { min: f64, max: f64 },
    /// Keep the values. Refused if any is not a whole number from 0 to 65535.
    Exact,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TiffDepth {
    /// The data's own type, written as it is: a 16-bit image stays 16-bit integers, a filtered
    /// result (32-bit floats) stays 32-bit float. No more precision than the data has.
    Native,
    Float32,
    U16(U16Scaling),
}

#[derive(Clone, Copy, Debug)]
pub struct TiffOptions {
    pub depth: TiffDepth,
    pub if_exists: IfExists,
}

impl Default for TiffOptions {
    fn default() -> Self {
        TiffOptions { depth: TiffDepth::Native, if_exists: IfExists::Refuse }
    }
}

/// Above this total size the file uses ImageJ's single-directory layout.
const CLASSIC_LIMIT: u64 = 0xF000_0000;

/// A unit and factor ImageJ understands (ASCII; it shows "um" as µm).
fn imagej_unit(u: &str) -> (String, f64) {
    match crate::units::canonical(u) {
        "µm" => ("um".into(), 1.0),
        "Å" => ("nm".into(), 0.1),
        u => (u.chars().filter(|c| c.is_ascii_graphic()).collect(), 1.0),
    }
}

/// `v` as a fraction of two 32-bit integers (continued fractions).
fn rational(v: f64) -> (u32, u32) {
    if !(v > 0.0) || !v.is_finite() {
        return (1, 1);
    }
    let max = u32::MAX as f64;
    let (mut h0, mut h1, mut k0, mut k1) = (0f64, 1f64, 1f64, 0f64);
    let mut x = v;
    for _ in 0..40 {
        let a = x.floor();
        let (h2, k2) = (a * h1 + h0, a * k1 + k0);
        if h2 > max || k2 > max {
            break;
        }
        (h0, h1, k0, k1) = (h1, h2, k1, k2);
        let f = x - a;
        if f < 1e-12 || (h1 / k1 - v).abs() <= v * 1e-15 {
            break;
        }
        x = 1.0 / f;
    }
    if k1 == 0.0 || h1 == 0.0 {
        // Too large or too small for a fraction: use the closest one that fits.
        return if v > 1.0 { (u32::MAX, 1) } else { (1, u32::MAX) };
    }
    (h1 as u32, k1 as u32)
}

struct Entry {
    tag: u16,
    ty: u16,
    count: u32,
    value: u32,
}

const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const ASCII: u16 = 2;

/// Export an image or series.
pub fn export_tiff(path: &Path, s: &Signal, opt: &TiffOptions, job: &Job) -> Result<PathBuf, SaveError> {
    s.validate()?;
    let (frames, h, w) = s.frame_shape()?;
    if s.pixel_type.is_complex() {
        return Err(SaveError::Invalid("Complex images can't be saved as TIFF".into()));
    }
    let bytes_per = match opt.depth { TiffDepth::Native => s.pixel_type.bytes() as u64, TiffDepth::Float32 => 4u64, TiffDepth::U16(_) => 2 };
    let frame_bytes = w as u64 * h as u64 * bytes_per;
    if frame_bytes > u32::MAX as u64 {
        return Err(SaveError::Invalid("One frame is too large for a TIFF file".into()));
    }
    let total = frame_bytes * frames as u64;

    // Find the 16-bit mapping first: it can need a pass through all the data.
    let mapping = match opt.depth {
        TiffDepth::Native | TiffDepth::Float32 => None,
        TiffDepth::U16(U16Scaling::Exact) => Some((0.0, 1.0)),
        TiffDepth::U16(U16Scaling::Range { min, max }) => {
            if !(max > min) || !min.is_finite() || !max.is_finite() {
                return Err(SaveError::Invalid("The 16-bit range must have max above min".into()));
            }
            Some((min, (max - min) / 65535.0))
        }
        TiffDepth::U16(U16Scaling::Auto) => {
            let (lo, hi) = finite_range(s, frames, job)?;
            Some((lo, if hi > lo { (hi - lo) / 65535.0 } else { 1.0 }))
        }
    };
    let exact = matches!(opt.depth, TiffDepth::U16(U16Scaling::Exact));

    let description = describe(s, frames, opt.depth, mapping);
    let (xres, yres) = {
        let n = s.axes.len();
        let (_, fy) = imagej_unit(&s.axes[n - 2].units);
        let (_, fx) = imagej_unit(&s.axes[n - 1].units);
        (rational(1.0 / (s.axes[n - 1].scale.abs() * fx)), rational(1.0 / (s.axes[n - 2].scale.abs() * fy)))
    };

    // Layout: header, description, the program's name, resolutions, directories, then the pixels.
    let classic = total <= CLASSIC_LIMIT;
    let n_ifds = if classic { frames } else { 1 };
    let desc_off = 8u64;
    let desc_len = description.len() as u64 + 1;
    let software = crate::software();
    let soft_off = (desc_off + desc_len + 1) & !1;
    let soft_len = software.len() as u64 + 1;
    let res_off = (soft_off + soft_len + 1) & !1;
    let ifd_off = res_off + 16;
    const N_TAGS: u64 = 15;
    let ifd_size = 2 + N_TAGS * 12 + 4;
    let data_off = (ifd_off + n_ifds as u64 * ifd_size + 15) & !15;
    if data_off + frame_bytes > u32::MAX as u64 {
        return Err(SaveError::Invalid("Too many frames for a TIFF file".into()));
    }

    let done = write_atomic(path, opt.if_exists, |f| {
        f.write_all(b"II\x2A\x00")?;
        f.write_all(&(ifd_off as u32).to_le_bytes())?;
        f.write_all(description.as_bytes())?;
        f.write_all(&[0])?;
        if (desc_off + desc_len) % 2 == 1 {
            f.write_all(&[0])?;
        }
        f.write_all(software.as_bytes())?;
        f.write_all(&[0])?;
        if (soft_off + soft_len) % 2 == 1 {
            f.write_all(&[0])?;
        }
        for v in [xres.0, xres.1, yres.0, yres.1] {
            f.write_all(&v.to_le_bytes())?;
        }
        let (bits, format) = match opt.depth {
            TiffDepth::Native => {
                use PixelType::*;
                let format = match s.pixel_type {
                    U8 | U16 | U32 | U64 => 1u32,
                    I8 | I16 | I32 | I64 => 2,
                    _ => 3,
                };
                (8 * s.pixel_type.bytes() as u32, format)
            }
            TiffDepth::Float32 => (32u32, 3u32),
            TiffDepth::U16(_) => (16, 1),
        };
        for i in 0..n_ifds {
            let strip = data_off + i as u64 * frame_bytes;
            let (d_count, d_off) = if i == 0 { (desc_len as u32, desc_off as u32) } else { (2, u32::from_le_bytes(*b"-\0\0\0")) };
            let tags = [
                Entry { tag: 254, ty: LONG, count: 1, value: if i == 0 { 0 } else { 2 } },
                Entry { tag: 256, ty: LONG, count: 1, value: w as u32 },
                Entry { tag: 257, ty: LONG, count: 1, value: h as u32 },
                Entry { tag: 258, ty: SHORT, count: 1, value: bits },
                Entry { tag: 259, ty: SHORT, count: 1, value: 1 },
                Entry { tag: 262, ty: SHORT, count: 1, value: 1 },
                Entry { tag: 270, ty: ASCII, count: d_count, value: d_off },
                Entry { tag: 273, ty: LONG, count: 1, value: strip as u32 },
                Entry { tag: 277, ty: SHORT, count: 1, value: 1 },
                Entry { tag: 278, ty: LONG, count: 1, value: h as u32 },
                Entry { tag: 279, ty: LONG, count: 1, value: frame_bytes as u32 },
                Entry { tag: 282, ty: RATIONAL, count: 1, value: res_off as u32 },
                Entry { tag: 283, ty: RATIONAL, count: 1, value: res_off as u32 + 8 },
                Entry { tag: 305, ty: ASCII, count: soft_len as u32, value: soft_off as u32 },
                Entry { tag: 339, ty: SHORT, count: 1, value: format },
            ];
            debug_assert_eq!(tags.len() as u64, N_TAGS);
            f.write_all(&(N_TAGS as u16).to_le_bytes())?;
            for t in &tags {
                f.write_all(&t.tag.to_le_bytes())?;
                f.write_all(&t.ty.to_le_bytes())?;
                f.write_all(&t.count.to_le_bytes())?;
                f.write_all(&t.value.to_le_bytes())?;
            }
            let next = if i + 1 < n_ifds { ifd_off + (i as u64 + 1) * ifd_size } else { 0 };
            f.write_all(&(next as u32).to_le_bytes())?;
        }
        f.seek(SeekFrom::Start(data_off))?;

        let mut raw = Vec::new();
        let mut floats = Vec::new();
        let mut out = Vec::new();
        job.report(0, total, Stage::Writing);
        let band = band_rows(w, s.pixel_type.bytes());
        for frame in 0..frames {
            for y0 in (0..h).step_by(band) {
                job.check()?;
                s.read_rows(frame, y0, band.min(h - y0), &mut raw)?;
                if opt.depth == TiffDepth::Native {
                    // In the machine's byte order, which is little-endian like the file ("II").
                    f.write_all(&raw)?;
                    continue;
                }
                match mapping {
                    None => {
                        to_f32(s.pixel_type, &raw, &mut floats);
                        f.write_all(bytemuck::cast_slice(&floats))?;
                    }
                    Some(_) if exact => {
                        to_u16_exact(s.pixel_type, &raw, &mut out)?;
                        f.write_all(bytemuck::cast_slice(&out))?;
                    }
                    Some((lo, step)) => {
                        to_u16_mapped(s.pixel_type, &raw, lo, step, &mut out);
                        f.write_all(bytemuck::cast_slice(&out))?;
                    }
                }
            }
            job.report((frame as u64 + 1) * frame_bytes, total, Stage::Writing);
        }
        job.report(total, total, Stage::Finishing);
        Ok(())
    })?;
    job.report(total, total, Stage::Done);
    Ok(done)
}

/// Write a colour picture (`rgba`, four bytes a pixel, the fourth ignored) as an 8-bit RGB TIFF,
/// with its pixel size when `unit` is a length.
pub fn write_rgb(path: &Path, w: usize, h: usize, rgba: &[u8], scale: f64, unit: &str, if_exists: IfExists) -> Result<PathBuf, SaveError> {
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return Err(SaveError::Invalid("The picture has no pixels".into()));
    }
    let bytes = (w * h * 3) as u64;
    if bytes + 4096 > u32::MAX as u64 {
        return Err(SaveError::Invalid("The picture is too large for a TIFF file".into()));
    }
    let (unit_name, factor) = imagej_unit(unit);
    let calibrated = scale > 0.0 && scale.is_finite() && !unit_name.is_empty();
    let res = if calibrated { rational(1.0 / (scale * factor)) } else { (1, 1) };
    let mut description = String::from("ImageJ=1.54f
");
    if calibrated {
        description += &format!("unit={unit_name}
");
    }
    description += "loop=false
";
    let software = crate::software();
    let pad = |n: u64| n & 1;
    // The pixels, then what the tags point at, then the directory.
    let bits_off = 8 + bytes + pad(bytes);
    let res_off = bits_off + 6;
    let desc_off = res_off + 16;
    let desc_len = description.len() as u64 + 1;
    let soft_off = desc_off + desc_len + pad(desc_len);
    let soft_len = software.len() as u64 + 1;
    let ifd_off = soft_off + soft_len + pad(soft_len);
    let tags = [
        Entry { tag: 256, ty: LONG, count: 1, value: w as u32 },
        Entry { tag: 257, ty: LONG, count: 1, value: h as u32 },
        Entry { tag: 258, ty: SHORT, count: 3, value: bits_off as u32 },
        Entry { tag: 259, ty: SHORT, count: 1, value: 1 },
        Entry { tag: 262, ty: SHORT, count: 1, value: 2 },
        Entry { tag: 270, ty: ASCII, count: desc_len as u32, value: desc_off as u32 },
        Entry { tag: 273, ty: LONG, count: 1, value: 8 },
        Entry { tag: 277, ty: SHORT, count: 1, value: 3 },
        Entry { tag: 278, ty: LONG, count: 1, value: h as u32 },
        Entry { tag: 279, ty: LONG, count: 1, value: bytes as u32 },
        Entry { tag: 282, ty: RATIONAL, count: 1, value: res_off as u32 },
        Entry { tag: 283, ty: RATIONAL, count: 1, value: res_off as u32 + 8 },
        Entry { tag: 305, ty: ASCII, count: soft_len as u32, value: soft_off as u32 },
    ];
    let done = write_atomic(path, if_exists, |f| {
        f.write_all(b"II* ")?;
        f.write_all(&(ifd_off as u32).to_le_bytes())?;
        let mut row = Vec::with_capacity(w * 3);
        for line in rgba.chunks_exact(w * 4) {
            row.clear();
            row.extend(line.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]));
            f.write_all(&row)?;
        }
        f.write_all(&[0u8; 1][..pad(bytes) as usize])?;
        for b in [8u16, 8, 8] {
            f.write_all(&b.to_le_bytes())?;
        }
        for v in [res.0, res.1, res.0, res.1] {
            f.write_all(&v.to_le_bytes())?;
        }
        f.write_all(description.as_bytes())?;
        f.write_all(&[0])?;
        f.write_all(&[0u8; 1][..pad(desc_len) as usize])?;
        f.write_all(software.as_bytes())?;
        f.write_all(&[0])?;
        f.write_all(&[0u8; 1][..pad(soft_len) as usize])?;
        f.write_all(&(tags.len() as u16).to_le_bytes())?;
        for t in &tags {
            f.write_all(&t.tag.to_le_bytes())?;
            f.write_all(&t.ty.to_le_bytes())?;
            f.write_all(&t.count.to_le_bytes())?;
            f.write_all(&t.value.to_le_bytes())?;
        }
        f.write_all(&0u32.to_le_bytes())?;
        Ok(())
    })?;
    Ok(done)
}

/// The ImageJ description. `mapping` is (value of pixel 0, value step per grey level).
fn describe(s: &Signal, frames: usize, depth: TiffDepth, mapping: Option<(f64, f64)>) -> String {
    let n = s.axes.len();
    let (x, y) = (&s.axes[n - 1], &s.axes[n - 2]);
    let mut d = String::from("ImageJ=1.54f\n");
    if frames > 1 {
        d += &format!("images={frames}\nframes={frames}\nhyperstack=true\nmode=grayscale\n");
    }
    let (unit, _) = imagej_unit(&x.units);
    if !unit.is_empty() {
        d += &format!("unit={unit}\n");
    }
    // ImageJ's origin is the position of zero, in pixels.
    if x.offset != 0.0 && x.scale != 0.0 {
        d += &format!("xorigin={}\n", -x.offset / x.scale);
    }
    if y.offset != 0.0 && y.scale != 0.0 {
        d += &format!("yorigin={}\n", -y.offset / y.scale);
    }
    if frames > 1 {
        let t = &s.axes[0];
        if !t.units.is_empty() && t.scale > 0.0 {
            d += &format!("finterval={}\ntunit={}\n", t.scale, t.units.replace('µ', "u").replace('μ', "u"));
        }
    }
    if let (TiffDepth::U16(U16Scaling::Auto | U16Scaling::Range { .. }), Some((lo, step))) = (depth, mapping) {
        // Linear calibration so ImageJ shows the original values.
        d += &format!("cf=0\nc0={lo}\nc1={step}\nvunit=value\n");
    }
    d += "loop=false\n";
    if matches!(depth, TiffDepth::U16(_)) {
        d += "min=0.0\nmax=65535.0\n";
    }
    d
}

/// Rows of a frame read and converted at a time: about 8 MB of the source's pixels. A whole
/// frame at once held a copy of it in bytes and another converted (2.4 GB more for a 16k image
/// to 16-bit, finding its range in 64-bit floats).
fn band_rows(w: usize, elem: usize) -> usize {
    ((8 << 20) / (w * elem).max(1)).max(1)
}

fn finite_range(s: &Signal, frames: usize, job: &Job) -> Result<(f64, f64), SaveError> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut raw = Vec::new();
    let mut vals = Vec::new();
    let (_, h, w) = s.frame_shape()?;
    let band = band_rows(w, s.pixel_type.bytes());
    for frame in 0..frames {
        for y0 in (0..h).step_by(band) {
            job.check()?;
            s.read_rows(frame, y0, band.min(h - y0), &mut raw)?;
            to_f64(s.pixel_type, &raw, &mut vals);
            for &v in &vals {
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
    }
    if lo > hi {
        return Err(SaveError::Invalid("The image has no finite values".into()));
    }
    Ok((lo, hi))
}

/// Pixels as f64, exact for every type except 64-bit integers beyond 2^53.
fn to_f64(ty: PixelType, raw: &[u8], out: &mut Vec<f64>) {
    out.clear();
    fn conv<T: bytemuck::Pod>(b: &[u8], out: &mut Vec<f64>, f: impl Fn(T) -> f64) {
        out.extend(b.chunks_exact(size_of::<T>()).map(|c| f(bytemuck::pod_read_unaligned::<T>(c))));
    }
    match ty {
        PixelType::U8 => conv::<u8>(raw, out, f64::from),
        PixelType::I8 => conv::<i8>(raw, out, f64::from),
        PixelType::U16 => conv::<u16>(raw, out, f64::from),
        PixelType::I16 => conv::<i16>(raw, out, f64::from),
        PixelType::U32 => conv::<u32>(raw, out, f64::from),
        PixelType::I32 => conv::<i32>(raw, out, f64::from),
        PixelType::U64 => conv::<u64>(raw, out, |v| v as f64),
        PixelType::I64 => conv::<i64>(raw, out, |v| v as f64),
        PixelType::F32 => conv::<f32>(raw, out, f64::from),
        PixelType::F64 => conv::<f64>(raw, out, |v| v),
        PixelType::C64 => conv::<[f32; 2]>(raw, out, |v| f64::from(v[0]).hypot(f64::from(v[1]))),
        PixelType::C128 => conv::<[f64; 2]>(raw, out, |v| v[0].hypot(v[1])),
    }
}

fn to_u16_mapped(ty: PixelType, raw: &[u8], lo: f64, step: f64, out: &mut Vec<u16>) {
    let mut v = Vec::new();
    to_f64(ty, raw, &mut v);
    out.clear();
    // NaN becomes 0 (`as` turns NaN into 0 and clips).
    out.extend(v.iter().map(|&x| ((x - lo) / step + 0.5).clamp(0.0, 65535.0) as u16));
}

fn to_u16_exact(ty: PixelType, raw: &[u8], out: &mut Vec<u16>) -> Result<(), SaveError> {
    let mut v = Vec::new();
    to_f64(ty, raw, &mut v);
    out.clear();
    out.reserve(v.len());
    for &x in &v {
        if !(0.0..=65535.0).contains(&x) || x.fract() != 0.0 {
            return Err(SaveError::Invalid(format!(
                "The value {x} can't be stored exactly in 16 bits; choose a range instead")));
        }
        out.push(x as u16);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag(file: &[u8], ifd: usize, want: u16) -> Option<(u16, u32, u32)> {
        let n = u16::from_le_bytes([file[ifd], file[ifd + 1]]) as usize;
        (0..n).map(|i| ifd + 2 + i * 12).find(|&at| u16::from_le_bytes([file[at], file[at + 1]]) == want).map(|at| {
            (u16::from_le_bytes([file[at + 2], file[at + 3]]), u32::from_le_bytes(file[at + 4..at + 8].try_into().unwrap()), u32::from_le_bytes(file[at + 8..at + 12].try_into().unwrap()))
        })
    }

    #[test]
    fn a_colour_tiff_holds_the_three_bytes_of_each_pixel() {
        let dir = std::env::temp_dir().join(format!("fsb_rgb_tiff_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.tif");
        // 3 x 2 pixels, an odd number of bytes in a row.
        let rgba: Vec<u8> = (0..6u8).flat_map(|i| [i * 40, 255 - i * 30, i * 7 + 1, 255]).collect();
        write_rgb(&path, 3, 2, &rgba, 0.5, "nm", IfExists::Replace).unwrap();
        let file = std::fs::read(&path).unwrap();
        assert_eq!(&file[..4], b"II\x2A\x00");
        let ifd = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
        let value = |t: u16| tag(&file, ifd, t).unwrap().2;
        assert_eq!((value(256), value(257), value(262), value(277)), (3, 2, 2, 3));
        assert_eq!(tag(&file, ifd, 258).map(|t| t.1), Some(3));
        let at = value(273) as usize;
        let want: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        assert_eq!(&file[at..at + 18], &want[..]);
        assert_eq!(value(279), 18);
        // The pixel size: 2 pixels to the nanometre, with its unit in the description.
        let res = value(282) as usize;
        let (n, d) = (u32::from_le_bytes(file[res..res + 4].try_into().unwrap()), u32::from_le_bytes(file[res + 4..res + 8].try_into().unwrap()));
        assert_eq!(n as f64 / d as f64, 2.0);
        let text = String::from_utf8_lossy(&file);
        assert!(text.contains("unit=nm"));
        // Not over a file that is there.
        assert!(write_rgb(&path, 3, 2, &rgba, 0.5, "nm", IfExists::Refuse).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
