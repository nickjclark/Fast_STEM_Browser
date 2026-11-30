//! TIFF images. Pages of the same size and kind are the frames of one image; reduced-resolution
//! pages (previews) are left out. A greyscale image is one channel, a colour one its red, green
//! and blue. Uncompressed little-endian pixels stored in one run per page, page after page, are
//! read straight from the file; anything else is decoded into memory once, at open.
//!
//! The pixel size comes from, in this order: the Velox metadata Thermo Fisher software writes
//! (XML in tag 34683), Thermo Fisher's text block (tag 34682, `[Scan] PixelWidth`), or ImageJ's
//! description with the resolution tags. Otherwise the image is not calibrated. ImageJ's
//! straight-line value calibration (`cf=0`, `c0`, `c1`, as the viewer's 16-bit export writes) is
//! applied, so the values are the original ones.
//!
//! Samples that are not whole bytes (1 to 15 bits, such as 12-bit camera images) are unpacked
//! here, as the TIFF library leaves them out: to 8 bits up to 7, otherwise to 16.

use std::borrow::Cow;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use ::tiff::ColorType;
use ::tiff::decoder::ifd::Value as TagValue;
use ::tiff::decoder::{Decoder, DecodingResult, Limits};
use ::tiff::tags::{ByteOrder, Tag, Type};
use serde_json::{Map, Value};

use super::{Cal, Calibration, Image, Layout, MOST_PER_FILE_BYTE, MOST_TEXT, Px, ScanTiming, buffer, decode_into, err, file_size, image_bytes, open_pixels, read_at, too_large};

const FEI_TEXT: u16 = 34682;
const VELOX_XML: u16 = 34683;
/// Most pages looked at. A file with more has the rest left off.
const MOST_PAGES: usize = 1 << 20;

type Reader = Decoder<BufReader<File>>;

/// A page used as a frame: its place among the file's pages, and where its pixels are when they
/// are stored uncompressed in one run.
struct Page {
    index: usize,
    run: Option<u64>,
}

/// What a TIFF file holds, read from its directories without decoding any pixels.
pub(crate) struct Tiff {
    pub w: usize,
    pub h: usize,
    /// The stored pixel type.
    px: Px,
    samples: usize,
    planar: bool,
    little_endian: bool,
    /// Bits per sample when they are not whole bytes, unpacked here.
    packed: Option<u8>,
    pages: Vec<Page>,
    /// Frames of ImageJ's single-directory series, one after another from page 0's pixels.
    imagej_frames: usize,
    /// Channels of an ImageJ hyperstack (1 otherwise). Its images go channel first: image k is
    /// channel k % channels of frame k / channels (slices and frames both count as frames).
    imagej_channels: usize,
    pub cal: Calibration,
    /// ImageJ's value calibration: value = c0 + c1 × stored value.
    values: Option<(f64, f64)>,
    /// The Velox metadata as a tree, its custom properties keyed by name as in an EMD.
    pub velox: Option<Value>,
    /// The rest of what the file records: "TIFF" (its tags), "ImageJ" (the description) and
    /// "FEI" (the text block).
    pub other: Map<String, Value>,
}

impl Tiff {
    /// Images in the file, every channel's.
    fn images(&self) -> usize {
        if self.imagej_frames > 1 { self.imagej_frames } else { self.pages.len() }
    }

    /// Frames of one channel.
    pub fn frames(&self) -> usize {
        self.images() / self.imagej_channels
    }

    pub fn detector(&self) -> Option<String> {
        let d = self.velox.as_ref()?["BinaryResult"]["Detector"].as_str()?.trim();
        (!d.is_empty()).then(|| d.to_string())
    }

    pub fn channels(&self) -> Vec<String> {
        if self.samples >= 3 {
            ["Red", "Green", "Blue"].map(String::from).to_vec()
        } else if self.imagej_channels > 1 {
            (1..=self.imagej_channels).map(|c| format!("Channel {c}")).collect()
        } else {
            vec![self.detector().unwrap_or_else(|| "Image".into())]
        }
    }

    pub fn timing(&self) -> ScanTiming {
        let Some(v) = &self.velox else { return ScanTiming::default() };
        let sc = &v["ScanSettings"];
        let (dwell_s, line_s) = (num(&sc["DwellTime"]).filter(|d| *d > 0.0), num(&sc["LineTime"]).filter(|d| *d > 0.0));
        // The scan's width, not the image's: an exported image can be a crop.
        let flyback_s = match (dwell_s, line_s, num(&sc["ScanSize"]["Width"])) {
            (Some(d), Some(l), Some(w)) => Some((l - w * d).max(0.0)),
            _ => None,
        };
        let line_sync = sc["MainsLockOn"].as_str().map(|s| s.trim().eq_ignore_ascii_case("true"));
        ScanTiming { dwell_s, flyback_s, line_s, line_sync }
    }
}

/// Velox and ImageJ store numbers as text.
fn num(v: &Value) -> Option<f64> {
    v.as_str().and_then(|s| s.trim().parse().ok()).or(v.as_f64()).filter(|x: &f64| x.is_finite())
}

/// The most a tag's values may take in memory while the directories are read: the `tiff` crate
/// checks a tag's count only against the decoding buffer's size (not `ifd_value_size`), so with
/// that unlimited one tag claiming 4 billion values asked for 137 GB and ended the program.
/// A tag over this is skipped; real metadata is far smaller (an ICC profile is a few MB).
const SCAN_BUFFER: usize = 16 << 20;

/// A decoder for reading the directories (`for_pixels` false) or the pixels. Memory for the
/// pixels is checked before decoding, so the one that decodes them limits neither the whole image
/// nor one strip (the crate's default stops at a 128 MiB strip: the viewer's own 16-bit exports
/// above 8192 x 8192 px are one strip). It only runs on pages `scan` has already read with limits.
fn decoder(path: &Path, for_pixels: bool) -> Result<Reader, String> {
    let mut limits = Limits::default();
    if for_pixels {
        limits.decoding_buffer_size = usize::MAX;
        limits.intermediate_buffer_size = usize::MAX;
    } else {
        limits.decoding_buffer_size = SCAN_BUFFER;
    }
    limits.ifd_value_size = MOST_TEXT as usize;
    Ok(Decoder::new(BufReader::new(File::open(path).map_err(err)?)).map_err(err)?.with_limits(limits))
}

fn reduced(d: &mut Reader) -> bool {
    d.find_tag_unsigned::<u32>(Tag::NewSubfileType).ok().flatten().is_some_and(|t| t & 1 != 0)
}

fn sample_format(d: &mut Reader) -> u16 {
    d.find_tag_unsigned_vec::<u16>(Tag::SampleFormat).ok().flatten().and_then(|v| v.first().copied()).unwrap_or(1)
}

/// The pixel type and samples per pixel of a page.
fn pixel_kind(c: ColorType, format: u16) -> Result<(Px, usize), String> {
    let (bits, samples) = match c {
        // A palette image is read as its index values.
        ColorType::Gray(b) | ColorType::Palette(b) => (b, 1),
        ColorType::GrayA(b) => (b, 2),
        ColorType::RGB(b) => (b, 3),
        ColorType::RGBA(b) => (b, 4),
        c => return Err(format!("{c:?} colour (not handled yet)")),
    };
    let px = match (format, bits) {
        (3, 32) => Px::F32,
        (3, 64) => Px::F64,
        (2, 8) => Px::I8,
        (2, 16) => Px::I16,
        (2, 32) => Px::I32,
        (1 | 4, 8) => Px::U8,
        (1 | 4, 16) => Px::U16,
        (1 | 4, 32) => Px::U32,
        (1 | 4, 1..=7) => Px::U8,
        (1 | 4, 9..=15) => Px::U16,
        _ => {
            let kind = match format { 2 => "integer", 3 => "floating-point", _ => "unsigned" };
            return Err(format!("{bits}-bit {kind} pixels (not handled yet)"));
        }
    };
    Ok((px, samples))
}

/// Where the page's pixels start, when they are uncompressed and in one run of at least `bytes`.
fn run(d: &mut Reader, bytes: u64) -> Option<u64> {
    if d.find_tag_unsigned::<u16>(Tag::Compression).ok().flatten().unwrap_or(1) != 1 || d.find_tag(Tag::TileOffsets).ok().flatten().is_some() {
        return None;
    }
    let offs = d.find_tag_unsigned_vec::<u64>(Tag::StripOffsets).ok().flatten()?;
    let counts = d.find_tag_unsigned_vec::<u64>(Tag::StripByteCounts).ok().flatten()?;
    if offs.is_empty() || offs.len() != counts.len() {
        return None;
    }
    let mut end = offs[0];
    for (o, c) in offs.iter().zip(&counts) {
        if *o != end {
            return None;
        }
        end = end.checked_add(*c)?;
    }
    (end - offs[0] >= bytes).then_some(offs[0])
}

/// A tag holding text, read as bytes: some writers' text is not valid UTF-8.
fn text_tag(d: &mut Reader, tag: Tag) -> Option<String> {
    let mut ifd = d.image_ifd();
    let e = ifd.find_entry(tag)?;
    if !matches!(e.field_type(), Type::ASCII | Type::BYTE | Type::UNDEFINED) || e.count() > MOST_TEXT {
        return None;
    }
    let mut buf = vec![0u8; e.count() as usize];
    ifd.find_tag_bytes(tag, &mut buf, 0).ok()??;
    let s = String::from_utf8_lossy(&buf);
    let s = s.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    (!s.is_empty()).then(|| s.to_string())
}

fn ratio(d: &mut Reader, tag: Tag) -> Option<f64> {
    let v = match d.find_tag(tag).ok().flatten()? {
        TagValue::List(l) => l.into_iter().next()?,
        v => v,
    };
    let r = match v {
        TagValue::Rational(n, q) if q != 0 => n as f64 / q as f64,
        TagValue::Float(f) => f as f64,
        TagValue::Double(f) => f,
        _ => return None,
    };
    (r.is_finite() && r > 0.0).then_some(r)
}

fn tag_json(v: TagValue) -> Value {
    use TagValue as V;
    match v {
        V::Byte(x) => x.into(),
        V::Short(x) => x.into(),
        V::SignedByte(x) => x.into(),
        V::SignedShort(x) => x.into(),
        V::Signed(x) => x.into(),
        V::SignedBig(x) => x.into(),
        V::Unsigned(x) => x.into(),
        V::UnsignedBig(x) => x.into(),
        V::Ifd(x) => x.into(),
        V::IfdBig(x) => x.into(),
        V::Float(x) => serde_json::json!(x),
        V::Double(x) => serde_json::json!(x),
        V::Rational(n, q) if q != 0 => serde_json::json!(n as f64 / q as f64),
        V::SRational(n, q) if q != 0 => serde_json::json!(n as f64 / q as f64),
        V::Ascii(s) => s.trim_matches(|c: char| c == '\0' || c.is_whitespace()).into(),
        V::List(l) => Value::Array(l.into_iter().map(tag_json).collect()),
        _ => Value::Null,
    }
}

/// The page's tags by name, leaving out where the pixels are and the text read separately.
fn tag_list(d: &mut Reader) -> Map<String, Value> {
    let skip = [Tag::StripOffsets, Tag::StripByteCounts, Tag::TileOffsets, Tag::TileByteCounts, Tag::JPEGTables, Tag::ImageDescription, Tag::Unknown(FEI_TEXT), Tag::Unknown(VELOX_XML)].map(|t| t.to_u16());
    let mut out = Map::new();
    for (tag, v) in d.tag_iter().filter_map(Result::ok) {
        if skip.contains(&tag.to_u16()) {
            continue;
        }
        let name = match tag {
            Tag::Unknown(c) => format!("Tag {c}"),
            t => format!("{t:?}"),
        };
        out.insert(name, tag_json(v));
    }
    out
}

/// An XML element as a tree: text, or an object of its attributes and children. Repeated
/// children become a list. Velox's custom properties are keyed by their name, as in an EMD.
fn element(n: roxmltree::Node) -> Value {
    let mut m = Map::new();
    for a in n.attributes() {
        m.insert(a.name().to_string(), a.value().into());
    }
    let kids: Vec<_> = n.children().filter(|c| c.is_element()).collect();
    if kids.is_empty() {
        let t = n.text().map(str::trim).unwrap_or("");
        if m.is_empty() {
            return t.into();
        }
        if !t.is_empty() {
            m.insert("value".into(), t.into());
        }
        return Value::Object(m);
    }
    for k in kids {
        let mut v = element(k);
        let key = match (k.tag_name().name(), k.attribute("name")) {
            ("CustomProperty", Some(name)) => {
                if let Value::Object(o) = &mut v {
                    o.remove("name");
                }
                name.to_string()
            }
            (tag, _) => tag.to_string(),
        };
        match m.get_mut(&key) {
            None => {
                m.insert(key, v);
            }
            // `element` never gives a list, so a list here is one this loop made.
            Some(Value::Array(a)) => a.push(v),
            Some(old) => {
                let first = old.take();
                *old = Value::Array(vec![first, v]);
            }
        }
    }
    Value::Object(m)
}

fn xml_tree(text: &str) -> Option<Value> {
    let doc = roxmltree::Document::parse(text).ok()?;
    Some(element(doc.root_element()))
}

/// An INI-style text block: section, then key and value.
fn ini(text: &str) -> Map<String, Value> {
    let mut out = Map::new();
    let mut section = String::new();
    for line in text.lines() {
        let l = line.trim_matches(|c: char| c == '\0' || c.is_whitespace());
        if let Some(s) = l.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            section = s.to_string();
            continue;
        }
        let Some((k, v)) = l.split_once('=') else { continue };
        if let Value::Object(m) = out.entry(section.clone()).or_insert_with(|| Value::Object(Map::new())) {
            m.insert(k.trim().to_string(), v.trim().into());
        }
    }
    out
}

fn imagej_fields(desc: &str) -> Option<Map<String, Value>> {
    desc.starts_with("ImageJ=").then(|| desc.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.trim().to_string(), v.trim().into())).collect())
}

/// ImageJ writes non-ASCII characters as `\uXXXX`.
fn unescape(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("\\u") {
        out += &rest[..i];
        match rest.get(i + 2..i + 6).and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32) {
            Some(c) => {
                out.push(c);
                rest = &rest[i + 6..];
            }
            None => {
                out += "\\u";
                rest = &rest[i + 2..];
            }
        }
    }
    out + rest
}

fn imagej_unit(u: &str) -> String {
    match unescape(u).trim() {
        "micron" | "microns" | "um" | "µm" | "μm" => "µm".into(),
        "pixel" | "pixels" => String::new(),
        u => u.to_string(),
    }
}

fn velox_cal(v: &Value) -> Option<Calibration> {
    let r = &v["BinaryResult"];
    let axis = |k: &str| -> Option<Cal> {
        let scale = num(&r["PixelSize"][k]["value"]).filter(|s| *s > 0.0)?;
        let unit = r["PixelSize"][k]["unit"].as_str()?.trim().to_string();
        (!unit.is_empty()).then(|| Cal { scale, offset: num(&r["Offset"][k]).unwrap_or(0.0), unit })
    };
    Some(Calibration { y: axis("Y")?, x: axis("X")?, frame: Cal::default() })
}

fn fei_cal(m: &Map<String, Value>) -> Option<Calibration> {
    ["Scan", "EScan", "IScan"].iter().find_map(|s| {
        let size = |k: &str| num(m.get(*s)?.get(k)?).filter(|v| *v > 0.0);
        let (x, y) = (size("PixelWidth")?, size("PixelHeight")?);
        let cal = |scale| Cal { scale, offset: 0.0, unit: "m".into() };
        Some(Calibration { y: cal(y), x: cal(x), frame: Cal::default() })
    })
}

fn imagej_cal(j: &Map<String, Value>, xres: Option<f64>, yres: Option<f64>, series: bool) -> Option<Calibration> {
    let unit = imagej_unit(j.get("unit")?.as_str()?);
    let x = 1.0 / xres?;
    let y = 1.0 / yres.or(xres)?;
    if unit.is_empty() || !x.is_finite() || !y.is_finite() {
        return None;
    }
    // ImageJ's origin is where zero is, in pixels.
    let origin = |k: &str| j.get(k).and_then(num).unwrap_or(0.0);
    let mut frame = Cal::default();
    if series {
        let t = j.get("finterval").and_then(num).filter(|t| *t > 0.0);
        let u = j.get("tunit").and_then(|u| u.as_str()).map(|u| match unescape(u).trim() {
            "sec" => "s".to_string(),
            "us" => "µs".to_string(),
            u => u.to_string(),
        });
        if let (Some(scale), Some(unit)) = (t, u) {
            frame = Cal { scale, offset: 0.0, unit };
        }
    }
    Some(Calibration {
        y: Cal { scale: y, offset: -origin("yorigin") * y + 0.0, unit: unit.clone() },
        x: Cal { scale: x, offset: -origin("xorigin") * x + 0.0, unit },
        frame,
    })
}

/// Read a TIFF file's directories: its size, kind, pages and metadata.
pub(crate) fn scan(path: &Path) -> Result<Tiff, String> {
    let file_len = file_size(path)?;
    let mut d = decoder(path, false)?;
    let little_endian = matches!(d.byte_order(), ByteOrder::LittleEndian);
    // The first full-size page says what the image is.
    let mut index = 0;
    while reduced(&mut d) {
        if !d.more_images() || index >= MOST_PAGES {
            return Err("no full-size image in file".into());
        }
        d.next_image().map_err(err)?;
        index += 1;
    }
    let (w, h) = d.dimensions().map_err(err)?;
    let colour = d.colortype().map_err(err)?;
    let format = sample_format(&mut d);
    let (px, samples) = pixel_kind(colour, format)?;
    let (w, h) = (w as usize, h as usize);
    let frame_bytes = image_bytes(w, h, samples, px)?;
    let planar = samples > 1 && d.find_tag_unsigned::<u16>(Tag::PlanarConfiguration).ok().flatten() == Some(2);
    let bits = colour.bit_depth();
    let packed = (usize::from(bits) != px.bytes() * 8).then_some(bits);
    // Packed pixels are always unpacked into memory.
    let run = |d: &mut Reader| if packed.is_some() { None } else { run(d, frame_bytes) };

    let velox = text_tag(&mut d, Tag::Unknown(VELOX_XML)).and_then(|t| xml_tree(&t));
    let fei = text_tag(&mut d, Tag::Unknown(FEI_TEXT)).map(|t| ini(&t));
    let description = text_tag(&mut d, Tag::ImageDescription);
    let imagej = description.as_deref().and_then(imagej_fields);
    let (xres, yres) = (ratio(&mut d, Tag::XResolution), ratio(&mut d, Tag::YResolution));
    let mut tags = tag_list(&mut d);
    if let (Some(t), None) = (&description, &imagej) {
        tags.insert("ImageDescription".into(), t.as_str().into());
    }

    let mut pages = vec![Page { index, run: run(&mut d) }];
    while d.more_images() && pages.len() < MOST_PAGES && index < MOST_PAGES {
        // A damaged later page ends the series there.
        if d.next_image().is_err() {
            break;
        }
        index += 1;
        let same = d.dimensions().ok() == Some((w as u32, h as u32)) && d.colortype().ok() == Some(colour) && sample_format(&mut d) == format;
        if same && !reduced(&mut d) {
            pages.push(Page { index, run: run(&mut d) });
        }
    }
    // ImageJ writes a series too large for one directory per frame as one directory, with the
    // frames one after another. Only those the file holds are read.
    let declared = imagej.as_ref().and_then(|j| j.get("images")).and_then(num).map_or(1, |n| n.max(1.0).min(MOST_PAGES as f64) as usize);
    let imagej_frames = match (pages.len(), pages[0].run) {
        (1, Some(off)) if declared > 1 => (declared as u64).min(file_len.saturating_sub(off) / frame_bytes).max(1) as usize,
        _ => 1,
    };
    let series = pages.len() > 1 || imagej_frames > 1;
    // A hyperstack's channels, when every frame has each of them.
    let images = if imagej_frames > 1 { imagej_frames } else { pages.len() };
    let imagej_channels = match imagej.as_ref().and_then(|j| j.get("channels")).and_then(num) {
        Some(c) if samples == 1 && c >= 2.0 && c <= images as f64 && images % c as usize == 0 => c as usize,
        _ => 1,
    };

    let cal = velox
        .as_ref()
        .and_then(velox_cal)
        .or_else(|| fei.as_ref().and_then(fei_cal))
        .or_else(|| imagej.as_ref().and_then(|j| imagej_cal(j, xres, yres, series)))
        .unwrap_or_default();
    let values = imagej.as_ref().and_then(|j| {
        let (c0, c1) = (num(j.get("c0")?)?, num(j.get("c1")?)?);
        (j.get("cf")?.as_str()? == "0" && c1 != 0.0).then_some((c0, c1))
    });

    let mut other = Map::new();
    other.insert("TIFF".into(), Value::Object(tags));
    if let Some(j) = imagej {
        other.insert("ImageJ".into(), Value::Object(j));
    }
    if let Some(f) = fei {
        other.insert("FEI".into(), Value::Object(f));
    }
    Ok(Tiff { w, h, px, samples, planar, little_endian, packed, pages, imagej_frames, imagej_channels, cal, values, velox, other })
}

/// The current page's pixels when their samples are not whole bytes, unpacked to one sample per
/// byte or two (little-endian), laid out as the TIFF library lays out the others.
fn unpack_page(d: &mut Reader, t: &Tiff, bits: u8, file: &File, file_len: u64) -> Result<Vec<u8>, String> {
    let tag = |d: &mut Reader, tag| d.find_tag_unsigned::<u32>(tag).ok().flatten();
    if tag(d, Tag::Predictor).unwrap_or(1) != 1 {
        return Err(format!("{bits}-bit pixels with a predictor (not handled yet)"));
    }
    if d.find_tag(Tag::TileOffsets).ok().flatten().is_some() {
        return Err(format!("tiled {bits}-bit pixels (not handled yet)"));
    }
    if tag(d, Tag::FillOrder).unwrap_or(1) != 1 {
        return Err(format!("{bits}-bit pixels in reversed bit order (not handled yet)"));
    }
    let compression = tag(d, Tag::Compression).unwrap_or(1);
    let offs = d.find_tag_unsigned_vec::<u64>(Tag::StripOffsets).ok().flatten().ok_or("no pixel data")?;
    let counts = d.find_tag_unsigned_vec::<u64>(Tag::StripByteCounts).ok().flatten().ok_or("no pixel data")?;
    let per_strip = tag(d, Tag::RowsPerStrip).map_or(t.h, |r| (r as usize).clamp(1, t.h));
    // White is zero: the stored values run the other way.
    let invert = tag(d, Tag::PhotometricInterpretation) == Some(0);

    let (bits_n, ob) = (usize::from(bits), t.px.bytes());
    let per_row = if t.planar { 1 } else { t.samples };
    let planes = if t.planar { t.samples } else { 1 };
    let row_in = (t.w * per_row * bits_n).div_ceil(8);
    let row_out = t.w * per_row * ob;
    let strips = t.h.div_ceil(per_strip);
    if offs.len() < strips * planes || counts.len() < offs.len() {
        return Err("the file's list of pixel strips is incomplete".into());
    }
    let mut out = vec![0u8; row_out * t.h * planes];
    let mut raw = Vec::new();
    for s in 0..strips * planes {
        let (plane, k) = (s / strips, s % strips);
        let rows = per_strip.min(t.h - k * per_strip);
        let want = rows * row_in;
        let (off, count) = (offs[s], if compression == 1 { counts[s].min(want as u64) } else { counts[s] });
        if off.checked_add(count).is_none_or(|end| end > file_len) {
            return Err("the file is shorter than its header says".into());
        }
        raw.resize(count as usize, 0);
        read_at(file, off, &mut raw).map_err(err)?;
        let data: Cow<[u8]> = match compression {
            1 => Cow::Borrowed(&raw),
            5 => Cow::Owned(lzw(&raw, want)),
            8 | 32946 => {
                let mut v = Vec::with_capacity(want);
                flate2::read::ZlibDecoder::new(&raw[..]).take(want as u64).read_to_end(&mut v).map_err(err)?;
                Cow::Owned(v)
            }
            32773 => Cow::Owned(unpackbits(&raw, want)),
            c => return Err(format!("{bits}-bit pixels with compression {c} (not handled yet)")),
        };
        if data.len() < want {
            return Err("the file holds fewer pixels than it declares".into());
        }
        let at = plane * row_out * t.h + k * per_strip * row_out;
        for (src, dst) in data[..want].chunks_exact(row_in).zip(out[at..at + rows * row_out].chunks_exact_mut(row_out)) {
            unpack_row(src, bits_n, dst, invert);
        }
    }
    Ok(out)
}

/// A row of samples packed most significant bit first, to one byte each (up to 8 bits) or two.
fn unpack_row(src: &[u8], bits: usize, dst: &mut [u8], invert: bool) {
    let mask = (1u32 << bits) - 1;
    let (mut acc, mut have, mut next) = (0u32, 0, 0);
    let mut sample = || {
        while have < bits {
            acc = (acc << 8) | u32::from(src[next]);
            next += 1;
            have += 8;
        }
        have -= bits;
        let v = (acc >> have) & mask;
        acc &= (1 << have) - 1;
        if invert { mask - v } else { v }
    };
    if bits <= 8 {
        dst.iter_mut().for_each(|o| *o = sample() as u8);
    } else {
        dst.chunks_exact_mut(2).for_each(|o| o.copy_from_slice(&(sample() as u16).to_le_bytes()));
    }
}

/// TIFF's LZW, up to `want` bytes; a damaged stream gives what came before the damage.
fn lzw(src: &[u8], want: usize) -> Vec<u8> {
    let mut dec = weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
    let mut out = vec![0u8; want];
    let (mut read, mut filled) = (0, 0);
    while filled < want {
        let r = dec.decode_bytes(&src[read..], &mut out[filled..]);
        read += r.consumed_in;
        filled += r.consumed_out;
        if !matches!(r.status, Ok(weezl::LzwStatus::Ok)) || r.consumed_in + r.consumed_out == 0 {
            break;
        }
    }
    out.truncate(filled);
    out
}

/// PackBits run-length coding, up to `want` bytes.
fn unpackbits(src: &[u8], want: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(want);
    let mut i = 0;
    while i < src.len() && out.len() < want {
        let n = src[i] as i8;
        i += 1;
        if n >= 0 {
            let k = (n as usize + 1).min(src.len() - i);
            out.extend_from_slice(&src[i..i + k]);
            i += k;
        } else if n != -128 && i < src.len() {
            out.extend(std::iter::repeat_n(src[i], (1 - i32::from(n)) as usize));
            i += 1;
        }
    }
    out.truncate(want);
    out
}

/// One channel of a frame's samples, little-endian, put in `out` as the image's pixel type.
fn put(t: &Tiff, raw: &[u8], channel: usize, out: &mut [u8]) {
    let (b, n) = (t.px.bytes(), t.w * t.h);
    let chan: Cow<[u8]> = if t.samples == 1 {
        Cow::Borrowed(&raw[..n * b])
    } else if t.planar {
        Cow::Borrowed(&raw[channel * n * b..(channel + 1) * n * b])
    } else {
        Cow::Owned(raw[channel * b..].chunks(t.samples * b).flat_map(|s| s[..b].iter().copied()).collect())
    };
    match t.values {
        None => out.copy_from_slice(&chan),
        Some((c0, c1)) => {
            let mut v = vec![0f32; n];
            decode_into(t.px, &chan, 1, &mut v);
            for (o, x) in out.chunks_exact_mut(4).zip(v) {
                o.copy_from_slice(&((c0 + c1 * x as f64) as f32).to_le_bytes());
            }
        }
    }
}

/// Open one channel of a TIFF file.
pub(crate) fn open(path: &Path, channel: usize) -> Result<Image, String> {
    let t = scan(path)?;
    let channels = t.channels();
    let channel = channel.min(channels.len() - 1);
    let frames = t.frames();
    // A hyperstack's image k is channel k % nc of frame k / nc: this channel's frame, or None. Its
    // pixels have one sample; a colour image's channel is a sample of each pixel.
    let nc = t.imagej_channels;
    let (stack_ch, sample) = if nc > 1 { (channel, 0) } else { (0, channel) };
    let frame_of = |k: usize| (k % nc == stack_ch).then_some(k / nc);
    let file_len = file_size(path)?;
    let out_px = if t.values.is_some() { Px::F32 } else { t.px };
    let total = image_bytes(t.w, t.h, frames, out_px)?;
    let plane = image_bytes(t.w, t.h, 1, t.px)?;
    let frame_bytes = plane * t.samples as u64;

    // Straight from the file when each frame's pixels follow the last one's.
    let direct = t.pages[0].run.filter(|&off| {
        t.little_endian
            && t.samples == 1
            && nc == 1
            && t.values.is_none()
            && t.pages.iter().enumerate().all(|(k, p)| p.run.is_some() && p.run == (k as u64).checked_mul(plane).and_then(|o| off.checked_add(o)))
    });
    let (offset, mem) = match direct {
        Some(off) => {
            if off.checked_add(total).is_none_or(|end| end > file_len) {
                return Err("the file is shorter than its header says".into());
            }
            (off, None)
        }
        None => {
            if total > file_len.saturating_mul(MOST_PER_FILE_BYTE) {
                return Err(too_large(t.w, t.h, frames));
            }
            let mut mem = buffer(usize::try_from(total).ok(), crate::memory_room(0))?;
            let out_plane = t.w * t.h * out_px.bytes();
            let mut d = decoder(path, true)?;
            let file = open_pixels(path).map_err(err)?;
            let mut at = 0;
            for (k, p) in t.pages.iter().enumerate() {
                let Some(f) = frame_of(k) else { continue };
                while at < p.index {
                    d.next_image().map_err(err)?;
                    at += 1;
                }
                let mut r = DecodingResult::U8(Vec::new());
                let (unpacked, decoded);
                let raw: &[u8] = match t.packed {
                    Some(bits) => {
                        unpacked = unpack_page(&mut d, &t, bits, &file, file_len)?;
                        &unpacked
                    }
                    None => {
                        d.read_image_to_buffer(&mut r).map_err(err)?;
                        // Native byte order, which is little-endian on every machine the viewer
                        // runs on.
                        decoded = r.as_buffer(0);
                        decoded.as_bytes()
                    }
                };
                if (raw.len() as u64) < frame_bytes {
                    return Err("the file holds fewer pixels than it declares".into());
                }
                put(&t, raw, sample, &mut mem[f * out_plane..(f + 1) * out_plane]);
            }
            if t.imagej_frames > 1 {
                let off = t.pages[0].run.ok_or("no pixel data")?;
                let mut raw = vec![0u8; frame_bytes as usize];
                for k in 1..t.imagej_frames {
                    let Some(f) = frame_of(k) else { continue };
                    read_at(&file, off + k as u64 * frame_bytes, &mut raw).map_err(err)?;
                    if !t.little_endian {
                        raw.chunks_exact_mut(t.px.bytes()).for_each(|s| s.reverse());
                    }
                    put(&t, &raw, sample, &mut mem[f * out_plane..(f + 1) * out_plane]);
                }
            }
            (0, Some(mem))
        }
    };
    let scale = (!t.cal.x.unit.is_empty()).then_some(t.cal.x.scale);
    Ok(Image {
        w: t.w,
        h: t.h,
        frames,
        px: out_px,
        scale,
        unit: t.cal.x.unit.clone(),
        channels,
        channel,
        timing: t.timing(),
        missing_tiles: 0,
        spectra: Vec::new(),
        layout: Layout::Contiguous { offset, frame_stride: 1 },
        stack: None,
        file: open_pixels(path).map_err(err)?,
        path: path.to_path_buf(),
        mem,
        lazy: None,
        facts: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velox_xml_reads_as_a_tree_like_an_emd() {
        let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Metadata xmlns:nil="http://schemas.fei.com/Metadata/v1/2013/07">
  <Optics><AccelerationVoltage>300000</AccelerationVoltage></Optics>
  <Detectors>
    <ScanningDetector><DetectorName>BF-S</DetectorName></ScanningDetector>
    <ScanningDetector><DetectorName>DF-S</DetectorName></ScanningDetector>
  </Detectors>
  <BinaryResult>
    <Detector>DF-S</Detector>
    <PixelSize><X unit="m">1.15e-11</X><Y unit="m">1.2e-11</Y></PixelSize>
    <Offset><X>0</X><Y>2e-9</Y></Offset>
  </BinaryResult>
  <CustomPropertyGroup><CustomProperties>
    <CustomProperty name="StemMagnification" value="10000000" type="double"/>
  </CustomProperties></CustomPropertyGroup>
</Metadata>"#;
        let v = xml_tree(xml).unwrap();
        assert_eq!(v["Optics"]["AccelerationVoltage"], "300000");
        assert_eq!(v["Detectors"]["ScanningDetector"][1]["DetectorName"], "DF-S");
        assert_eq!(v["CustomPropertyGroup"]["CustomProperties"]["StemMagnification"]["value"], "10000000");
        let c = velox_cal(&v).unwrap();
        assert_eq!((c.x.scale, c.y.scale, c.y.offset, c.x.unit.as_str()), (1.15e-11, 1.2e-11, 2e-9, "m"));
    }

    #[test]
    fn fei_text_block_gives_the_pixel_size() {
        let m = ini("[Beam]\r\nBeam=EBeam\r\n[Scan]\r\nPixelWidth=1.153202e-11\r\nPixelHeight=1.2e-11\r\n\0");
        let c = fei_cal(&m).unwrap();
        assert_eq!((c.x.scale, c.y.scale, c.x.unit.as_str()), (1.153202e-11, 1.2e-11, "m"));
        assert_eq!(m["Beam"]["Beam"], "EBeam");
    }

    #[test]
    fn imagej_units_and_origin() {
        let j = imagej_fields("ImageJ=1.54f\nimages=3\nunit=\\u00C5\nxorigin=10\nfinterval=0.5\ntunit=sec\n").unwrap();
        let c = imagej_cal(&j, Some(4.0), None, true).unwrap();
        assert_eq!((c.x.scale, c.y.scale, c.x.unit.as_str(), c.x.offset), (0.25, 0.25, "Å", -2.5));
        assert_eq!((c.frame.scale, c.frame.unit.as_str()), (0.5, "s"));
        assert_eq!(imagej_unit("micron"), "µm");
        let none = imagej_fields("ImageJ=1.54f\nunit=pixel\n").unwrap();
        assert!(imagej_cal(&none, Some(1.0), Some(1.0), false).is_none());
        assert!(imagej_fields("{\"shape\": [4, 4]}").is_none());
    }
}
