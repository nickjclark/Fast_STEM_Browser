//! TIFF files: Velox exports (made here with the same tags), the viewer's own TIFF export,
//! compressed, colour, big-endian and damaged files. When `TIFF_TEST_DIR` names a folder of
//! TIFFs with a `reference.json` from `verify/engine/tiff_reference.py` (tifffile's reading of them),
//! they are checked against it.

use std::path::{Path, PathBuf};

use fsb_engine::{export, metadata, reader};
use fsb_save::tiff::{TiffDepth, TiffOptions, U16Scaling, export_tiff};
use fsb_save::{Axis, IfExists, Job, Signal};

fn folder(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("tiff_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const H: usize = 5;
const W: usize = 6;

/// An uncompressed 16-bit TIFF, one strip per page, with text tags on the first page.
fn write_tiff(path: &Path, big_endian: bool, pages: &[Vec<u16>], text: &[(u16, &str)]) {
    let be = big_endian;
    let mut b: Vec<u8> = if be { b"MM".to_vec() } else { b"II".to_vec() };
    let u16b = |v: u16| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    let u32b = |v: u32| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    b.extend(u16b(42));
    b.extend(u32b(0));
    let mut link = 4;
    for (k, p) in pages.iter().enumerate() {
        let data = b.len() as u32;
        p.iter().for_each(|v| b.extend(u16b(*v)));
        let mut e: Vec<(u16, u16, u32, u32)> = vec![
            (256, 4, 1, W as u32), (257, 4, 1, H as u32), (258, 3, 1, 16), (259, 3, 1, 1), (262, 3, 1, 1),
            (273, 4, 1, data), (277, 3, 1, 1), (278, 4, 1, H as u32), (279, 4, 1, (W * H * 2) as u32),
        ];
        for (tag, t) in text.iter().filter(|_| k == 0) {
            let at = b.len() as u32;
            b.extend(t.as_bytes());
            b.push(0);
            e.push((*tag, 2, t.len() as u32 + 1, at));
        }
        if b.len() % 2 == 1 {
            b.push(0);
        }
        let ifd = b.len() as u32;
        b[link..link + 4].copy_from_slice(&u32b(ifd));
        e.sort_by_key(|x| x.0);
        b.extend(u16b(e.len() as u16));
        for (tag, ty, n, v) in e {
            b.extend(u16b(tag));
            b.extend(u16b(ty));
            b.extend(u32b(n));
            if ty == 3 {
                b.extend(u16b(v as u16));
                b.extend(u16b(0));
            } else {
                b.extend(u32b(v));
            }
        }
        link = b.len();
        b.extend(u32b(0));
    }
    std::fs::write(path, b).unwrap();
}

fn pixels(k: usize) -> Vec<u16> {
    (0..W * H).map(|i| (i * 100 + k * 7) as u16).collect()
}

const VELOX: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<Metadata xmlns:nil="http://schemas.fei.com/Metadata/v1/2013/07" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
    <Acquisition>
        <AcquisitionStartDatetime>2026-11-14T16:39:29.000Z</AcquisitionStartDatetime>
        <AcquisitionDatetime>1970-01-01T00:00:00.000Z</AcquisitionDatetime>
    </Acquisition>
    <Optics>
        <AccelerationVoltage>300000</AccelerationVoltage>
    </Optics>
    <ScanSettings>
        <ScanSize><Width>1024</Width><Height>1024</Height></ScanSize>
        <DwellTime>1.0000000000000001e-05</DwellTime>
        <MainsLockOn>false</MainsLockOn>
        <LineTime>0.011460000000000001</LineTime>
    </ScanSettings>
    <BinaryResult>
        <DetectorIndex>2</DetectorIndex>
        <Detector>DF-S</Detector>
        <PixelSize>
            <X unit="m">1.1532021421668355e-11</X>
            <Y unit="m">1.1532021421668355e-11</Y>
        </PixelSize>
        <Offset><X>0</X><Y>0</Y></Offset>
    </BinaryResult>
    <CustomPropertyGroup>
        <CustomProperties>
            <CustomProperty name="StemMagnification" value="10000000" type="double" rawdatatype="Double"/>
        </CustomProperties>
    </CustomPropertyGroup>
</Metadata>"#;

const FEI: &str = "[Beam]\r\nBeam=EBeam\r\nScan=EScan\r\n[Scan]\r\nPixelWidth=1.153202e-11\r\nPixelHeight=1.153202e-11\r\n";

#[test]
fn a_velox_tiff_reads_with_its_metadata() {
    let p = folder("velox").join("1639 DPC HAADF-DF 8.50 Mx Crop#2(iDPC).tif");
    write_tiff(&p, false, &[pixels(0)], &[(34682, FEI), (34683, VELOX)]);
    assert!(reader::is_image_file(&p));

    let im = reader::open(&p, 0).unwrap();
    assert_eq!((im.w, im.h, im.frames, im.px), (W, H, 1, reader::Px::U16));
    assert_eq!(im.channels, ["DF-S"]);
    assert_eq!((im.scale, im.unit.as_str()), (Some(1.1532021421668355e-11), "m"));
    let want: Vec<f32> = pixels(0).iter().map(|v| *v as f32).collect();
    assert_eq!(im.frame().unwrap(), want);
    assert_eq!(im.timing.dwell_s, Some(1.0000000000000001e-05));
    assert_eq!(im.timing.line_sync, Some(false));
    let fly = im.timing.flyback_s.unwrap();
    assert!((fly - (0.01146 - 1024.0 * 1e-5)).abs() < 1e-12, "flyback {fly}");

    let m = metadata::read(&p).unwrap();
    assert_eq!(m.format, metadata::Format::Tiff);
    assert_eq!(m.images.len(), 1);
    let i = &m.images[0];
    assert_eq!((i.detector.as_deref(), i.unit.as_deref(), i.dwell_s), (Some("DF-S"), Some("nm"), Some(1.0000000000000001e-05)));
    assert!((i.pixel_size.unwrap()[0] - 0.011532021421668355).abs() < 1e-15);
    assert_eq!((m.voltage_v, m.magnification), (Some(300000.0), Some(1e7)));
    let a = m.acquired.unwrap();
    assert_eq!((a.date.as_deref(), a.time.as_deref(), a.clock, a.epoch_s), (Some("2026-11-14"), Some("16:39:29"), metadata::Clock::Utc, Some(1794674369)));

    let tags = metadata::all_tags(&p).unwrap();
    assert_eq!(tags.len(), 1);
    let has = |k: &str, v: &str| tags[0].iter().any(|(a, b)| a == k && b == v);
    assert!(has("Optics.AccelerationVoltage", "300000"));
    assert!(has("CustomPropertyGroup.CustomProperties.StemMagnification.value", "10000000"));
    assert!(has("TIFF.ImageWidth", "6"));
    assert!(has("FEI.Scan.PixelWidth", "1.153202e-11"));

    let s = export::source_info(&p, 0).unwrap();
    assert_eq!((s.title.as_str(), s.x.unit.as_str(), s.beam_kv), ("DF-S", "nm", Some(300.0)));
    assert!((s.x.scale - 0.011532021421668355).abs() < 1e-15);
    assert_eq!(s.original["Optics"]["AccelerationVoltage"], "300000");
    assert_eq!(s.original["TIFF"]["ImageLength"], 5);
}

#[test]
fn without_the_xml_the_text_block_gives_the_pixel_size() {
    let p = folder("fei").join("sem.tif");
    write_tiff(&p, false, &[pixels(0)], &[(306, "2025:04:05 17:19:04"), (34682, FEI)]);
    let im = reader::open(&p, 0).unwrap();
    assert_eq!((im.scale, im.unit.as_str()), (Some(1.153202e-11), "m"));
    assert_eq!(im.channels, ["Image"]);
    let a = metadata::read(&p).unwrap().acquired.unwrap();
    assert_eq!((a.date.as_deref(), a.time.as_deref(), a.clock, a.epoch_s), (Some("2025-04-05"), Some("17:19:04"), metadata::Clock::Local, None));

    // No calibration at all.
    let q = p.with_file_name("plain.tif");
    write_tiff(&q, false, &[pixels(0)], &[]);
    let im = reader::open(&q, 0).unwrap();
    assert_eq!((im.scale, im.unit.as_str()), (None, ""));
    assert_eq!(metadata::read(&q).unwrap().images[0].pixel_size, None);
}

#[test]
fn an_imagej_hyperstack_has_its_channels_apart() {
    // ImageJ's order: channel first, so pages go c0 f0, c1 f0, c0 f1, ...
    let d = folder("hyperstack");
    let pages: Vec<Vec<u16>> = (0..6).map(pixels).collect();
    let p = d.join("hyper.tif");
    write_tiff(&p, false, &pages, &[(270, "ImageJ=1.54f\nimages=6\nchannels=2\nframes=3\nhyperstack=true\nmode=grayscale\n")]);
    for ch in 0..2 {
        let im = reader::open(&p, ch).unwrap();
        assert_eq!((im.frames, im.channels.len(), im.channel), (3, 2, ch));
        let want: Vec<f32> = (0..3).flat_map(|f| pages[f * 2 + ch].iter().map(|v| *v as f32)).collect();
        assert_eq!(im.frames_up_to(3).unwrap(), want, "channel {ch}");
    }
    // Channels that don't divide the pages: read as plain frames.
    let p = d.join("odd.tif");
    write_tiff(&p, false, &pages[..5], &[(270, "ImageJ=1.54f\nimages=5\nchannels=2\n")]);
    let im = reader::open(&p, 0).unwrap();
    assert_eq!((im.frames, im.channels.len()), (5, 1));
}

#[test]
fn pages_are_frames_in_either_byte_order() {
    let d = folder("pages");
    let pages: Vec<Vec<u16>> = (0..3).map(pixels).collect();
    let want: Vec<f32> = pages.concat().iter().map(|v| *v as f32).collect();
    for be in [false, true] {
        let p = d.join(format!("stack_{be}.tif"));
        write_tiff(&p, be, &pages, &[]);
        let im = reader::open(&p, 0).unwrap();
        assert_eq!((im.w, im.h, im.frames), (W, H, 3), "big-endian {be}");
        assert_eq!(im.frames_up_to(3).unwrap(), want, "big-endian {be}");
        assert_eq!(im.frames_range(1, 1).unwrap(), want[W * H..2 * W * H]);
        assert_eq!(im.raw_frames(0).unwrap().len(), 3 * W * H * 2);
        assert_eq!(metadata::read(&p).unwrap().images[0].frames, 3);
    }
}

#[test]
fn the_viewers_own_tiffs_read_back_with_their_calibration() {
    let d = folder("own");
    let img: Vec<f32> = (0..H * W).map(|i| i as f32 * 0.5 - 3.0).collect();
    let mut a = Signal::image("HAADF", H, W, &img).calibrated(0.0125, "nm");
    a.axes[1].offset = 1.5;
    let p = d.join("float.tif");
    export_tiff(&p, &a, &TiffOptions { depth: TiffDepth::Float32, if_exists: IfExists::Replace }, &Job::new()).unwrap();
    let im = reader::open(&p, 0).unwrap();
    assert_eq!((im.w, im.h, im.frames, im.px), (W, H, 1, reader::Px::F32));
    assert_eq!(im.unit, "nm");
    assert!((im.scale.unwrap() - 0.0125).abs() < 1e-12);
    assert_eq!(im.frame().unwrap(), img);
    let s = export::source_info(&p, 0).unwrap();
    assert!((s.x.offset - 1.5).abs() < 1e-9 && s.y.offset == 0.0, "offsets {} {}", s.x.offset, s.y.offset);

    // 16-bit with the values mapped: read back as the original values. Å is written as nm.
    let series: Vec<f32> = (0..4 * H * W).map(|i| (i as f32).sin() * 40.0).collect();
    let mut b = Signal::series("Series", 4, H, W, &series).calibrated(0.5, "Å");
    b.axes[0] = Axis::new("time", 0.2, 0.0, "s", true);
    let p = d.join("u16.tif");
    export_tiff(&p, &b, &TiffOptions { depth: TiffDepth::U16(U16Scaling::Auto), if_exists: IfExists::Replace }, &Job::new()).unwrap();
    let im = reader::open(&p, 0).unwrap();
    assert_eq!((im.frames, im.px, im.unit.as_str()), (4, reader::Px::F32, "nm"));
    assert!((im.scale.unwrap() - 0.05).abs() < 1e-12);
    let step = 80.0 / 65535.0;
    for (got, want) in im.frames_up_to(4).unwrap().iter().zip(&series) {
        assert!((got - want).abs() <= step, "{got} vs {want}");
    }
    let s = export::source_info(&p, 0).unwrap();
    assert_eq!((s.frame.scale, s.frame.unit.as_str()), (0.2, "s"));

    // Without a mapping, one directory per frame, read straight from the file.
    let raw: Vec<u16> = (0..4 * H * W).map(|i| i as u16 * 3).collect();
    let c = Signal::series("Raw", 4, H, W, &raw);
    let p = d.join("exact.tif");
    export_tiff(&p, &c, &TiffOptions { depth: TiffDepth::U16(U16Scaling::Exact), if_exists: IfExists::Replace }, &Job::new()).unwrap();
    let im = reader::open(&p, 0).unwrap();
    assert_eq!(im.px, reader::Px::U16);
    assert_eq!(im.frames_up_to(4).unwrap(), raw.iter().map(|v| *v as f32).collect::<Vec<_>>());

    // Every page names the program that wrote it, in the Software tag another reader sees.
    let mut dec = tiff::decoder::Decoder::new(std::io::BufReader::new(std::fs::File::open(&p).unwrap())).unwrap();
    assert_eq!(dec.get_tag_ascii_string(tiff::tags::Tag::Software).unwrap(), fsb_save::software());
    dec.next_image().unwrap();
    assert_eq!(dec.get_tag_ascii_string(tiff::tags::Tag::Software).unwrap(), fsb_save::software());
}

#[test]
fn exact_tiffs_keep_the_data_s_own_type_and_values() {
    // Each type written as it is (no wider than the data), read back as the same type and values.
    let d = folder("exact_types");
    fn check<T: fsb_save::Element + Copy + Into<f64>>(d: &Path, name: &str, px: reader::Px, data: &[T]) {
        let p = d.join(format!("{name}.tif"));
        export_tiff(&p, &Signal::image(name, H, W, data), &TiffOptions { depth: TiffDepth::Native, if_exists: IfExists::Replace }, &Job::new()).unwrap();
        assert!(std::fs::metadata(&p).unwrap().len() < (H * W * size_of::<T>()) as u64 + 1024, "{name}: larger than its pixels");
        let im = reader::open(&p, 0).unwrap();
        assert_eq!((im.w, im.h, im.px), (W, H, px), "{name}");
        let back = im.frame().unwrap();
        for (got, want) in back.iter().zip(data) {
            assert_eq!(*got as f64, (*want).into() as f32 as f64, "{name}");
        }
    }
    check(&d, "u8", reader::Px::U8, &(0..H * W).map(|i| (i * 7) as u8).collect::<Vec<u8>>());
    check(&d, "u16", reader::Px::U16, &(0..H * W).map(|i| (i * 2000) as u16).collect::<Vec<u16>>());
    check(&d, "i16", reader::Px::I16, &(0..H * W).map(|i| i as i16 * 900 - 12000).collect::<Vec<i16>>());
    check(&d, "u32", reader::Px::U32, &(0..H * W).map(|i| i as u32 * 140_000).collect::<Vec<u32>>());
    check(&d, "f32", reader::Px::F32, &(0..H * W).map(|i| i as f32 * 0.37 - 4.0).collect::<Vec<f32>>());
    // A series: every frame.
    let raw: Vec<u16> = (0..3 * H * W).map(|i| i as u16 * 11).collect();
    let p = d.join("series.tif");
    export_tiff(&p, &Signal::series("Series", 3, H, W, &raw), &TiffOptions { depth: TiffDepth::Native, if_exists: IfExists::Replace }, &Job::new()).unwrap();
    let im = reader::open(&p, 0).unwrap();
    assert_eq!((im.frames, im.px), (3, reader::Px::U16));
    assert_eq!(im.frames_up_to(3).unwrap(), raw.iter().map(|v| *v as f32).collect::<Vec<_>>());
}

#[test]
fn a_strip_over_128_mib_opens() {
    // The viewer's 16-bit export of an 8200 x 8200 image: one strip of 134 MB, with a value mapping,
    // so the reader decodes it rather than reading the file directly.
    let d = folder("big_strip");
    let n = 8200;
    let img: Vec<f32> = (0..n * n).map(|i| ((i % 977) as f32) * 0.25).collect();
    let p = d.join("big.tif");
    export_tiff(&p, &Signal::image("Big", n, n, &img), &TiffOptions { depth: TiffDepth::U16(U16Scaling::Auto), if_exists: IfExists::Replace }, &Job::new()).unwrap();
    let im = reader::open(&p, 0).unwrap();
    assert_eq!((im.w, im.h), (n, n));
    let back = im.frame().unwrap();
    let step = 244.0 / 65535.0;
    for i in [0, 1, 976, n * n / 2 + 13, n * n - 1] {
        assert!((back[i] - img[i]).abs() <= step, "pixel {i}: {} against {}", back[i], img[i]);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_large_frame_read_in_blocks_comes_back_exactly() {
    // 27 MB of 32-bit floats: read in blocks on every core, on Windows through several handles.
    let d = folder("blocks");
    let (w, h) = (2600, 2611);
    let img: Vec<f32> = (0..w * h).map(|i| (i as f32 * 0.37).sin() * 1000.0 + (i / w) as f32).collect();
    let p = d.join("blocks.tif");
    export_tiff(&p, &Signal::image("Blocks", h, w, &img), &TiffOptions { depth: TiffDepth::Native, if_exists: IfExists::Replace }, &Job::new()).unwrap();
    let back = reader::open(&p, 0).unwrap().frame().unwrap();
    assert!(back == img, "the frame read back differs");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn compressed_and_colour_tiffs() {
    use tiff::encoder::{Compression, DeflateLevel, TiffEncoder, colortype};
    let d = folder("encoded");
    let p = d.join("deflate.tif");
    let mut e = TiffEncoder::new(std::fs::File::create(&p).unwrap()).unwrap().with_compression(Compression::Deflate(DeflateLevel::Balanced));
    for k in 0..2 {
        e.write_image::<colortype::Gray16>(W as u32, H as u32, &pixels(k)).unwrap();
    }
    drop(e);
    let im = reader::open(&p, 0).unwrap();
    assert_eq!(im.frames, 2);
    assert_eq!(im.frames_up_to(2).unwrap(), [pixels(0), pixels(1)].concat().iter().map(|v| *v as f32).collect::<Vec<_>>());

    let p = d.join("colour.tiff");
    let rgb: Vec<u8> = (0..W * H * 3).map(|i| (i % 251) as u8).collect();
    let mut e = TiffEncoder::new(std::fs::File::create(&p).unwrap()).unwrap().with_compression(Compression::Lzw);
    e.write_image::<colortype::RGB8>(W as u32, H as u32, &rgb).unwrap();
    drop(e);
    let im = reader::open(&p, 1).unwrap();
    assert_eq!((im.channels.as_slice(), im.channel, im.px), (&["Red", "Green", "Blue"].map(String::from)[..], 1, reader::Px::U8));
    let green: Vec<f32> = rgb.iter().skip(1).step_by(3).map(|v| *v as f32).collect();
    assert_eq!(im.frame().unwrap(), green);
    let m = metadata::read(&p).unwrap();
    assert_eq!(m.images.iter().map(|i| i.name.clone().unwrap()).collect::<Vec<_>>(), ["Red", "Green", "Blue"]);
    assert_eq!(metadata::all_tags(&p).unwrap().len(), 3);
}

/// PackBits with runs of three or more equal bytes, the rest as literals.
fn packbits(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let mut r = 1;
        while i + r < raw.len() && raw[i + r] == raw[i] && r < 128 {
            r += 1;
        }
        if r >= 3 {
            out.push((1 - r as i32) as i8 as u8);
            out.push(raw[i]);
            i += r;
        } else {
            let start = i;
            while i < raw.len() && i - start < 128 && !(i + 2 < raw.len() && raw[i] == raw[i + 1] && raw[i] == raw[i + 2]) {
                i += 1;
            }
            out.push((i - start - 1) as u8);
            out.extend_from_slice(&raw[start..i]);
        }
    }
    out
}

/// A greyscale little-endian TIFF with `bits` per sample packed most significant bit first, each
/// row padded to a whole byte, in strips of `per_strip` rows compressed with `compression`.
fn write_packed(path: &Path, w: usize, h: usize, bits: usize, values: &[u32], per_strip: usize, compression: u16, photometric: u16) {
    let row_bytes = (w * bits).div_ceil(8);
    let mut strips = Vec::new();
    for rows in values.chunks(w * per_strip) {
        let mut raw = Vec::new();
        for row in rows.chunks(w) {
            let (mut acc, mut have, start) = (0u64, 0, raw.len());
            for &v in row {
                acc = (acc << bits) | u64::from(v);
                have += bits;
                while have >= 8 {
                    have -= 8;
                    raw.push((acc >> have) as u8);
                    acc &= (1 << have) - 1;
                }
            }
            if have > 0 {
                raw.push((acc << (8 - have)) as u8);
            }
            assert_eq!(raw.len() - start, row_bytes);
        }
        strips.push(match compression {
            1 => raw,
            5 => weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8).encode(&raw).unwrap(),
            8 => {
                use std::io::Write;
                let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
                e.write_all(&raw).unwrap();
                e.finish().unwrap()
            }
            32773 => packbits(&raw),
            c => panic!("compression {c}"),
        });
    }
    let mut b = b"II".to_vec();
    b.extend(42u16.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    let (mut offs, mut counts) = (Vec::new(), Vec::new());
    for s in &strips {
        offs.push(b.len() as u32);
        counts.push(s.len() as u32);
        b.extend(s);
        if b.len() % 2 == 1 {
            b.push(0);
        }
    }
    let n = strips.len() as u32;
    let (offs_at, counts_at) = (b.len() as u32, (b.len() + strips.len() * 4) as u32);
    offs.iter().chain(&counts).for_each(|v| b.extend(v.to_le_bytes()));
    let one = |list: &[u32], at| if n == 1 { list[0] } else { at };
    let e: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, w as u32), (257, 4, 1, h as u32), (258, 3, 1, bits as u32), (259, 3, 1, compression.into()), (262, 3, 1, photometric.into()),
        (273, 4, n, one(&offs, offs_at)), (277, 3, 1, 1), (278, 4, 1, per_strip as u32), (279, 4, n, one(&counts, counts_at)),
    ];
    let ifd = b.len() as u32;
    b[4..8].copy_from_slice(&ifd.to_le_bytes());
    b.extend((e.len() as u16).to_le_bytes());
    for (tag, ty, count, v) in e {
        b.extend(tag.to_le_bytes());
        b.extend(ty.to_le_bytes());
        b.extend(count.to_le_bytes());
        if ty == 3 {
            b.extend((v as u16).to_le_bytes());
            b.extend(0u16.to_le_bytes());
        } else {
            b.extend(v.to_le_bytes());
        }
    }
    b.extend(0u32.to_le_bytes());
    std::fs::write(path, b).unwrap();
}

#[test]
fn twelve_bit_and_other_packed_tiffs() {
    let d = folder("packed");
    // An odd width, so rows end part-way through a byte; strips of two rows, the last of one.
    let (w, h) = (7, 5);
    let values: Vec<u32> = (0..w * h).map(|i| if i % 9 < 3 { 0 } else { (i as u32 * 577) % 4096 }).collect();
    let want: Vec<f32> = values.iter().map(|v| *v as f32).collect();
    for compression in [1, 5, 8, 32773] {
        let p = d.join(format!("12bit_{compression}.tif"));
        write_packed(&p, w, h, 12, &values, 2, compression, 1);
        let im = reader::open(&p, 0).unwrap_or_else(|e| panic!("compression {compression}: {e}"));
        assert_eq!((im.w, im.h, im.frames, im.px), (w, h, 1, reader::Px::U16), "compression {compression}");
        assert_eq!(im.frame().unwrap(), want, "compression {compression}");
        assert!(metadata::read(&p).is_ok());
    }

    // White is zero: the values run the other way.
    let p = d.join("12bit_white_is_zero.tif");
    write_packed(&p, w, h, 12, &values, 5, 1, 0);
    assert_eq!(reader::open(&p, 0).unwrap().frame().unwrap(), values.iter().map(|v| (4095 - v) as f32).collect::<Vec<_>>());

    for bits in [1, 4, 10, 14] {
        let values: Vec<u32> = (0..w * h).map(|i| ((i as u32 + 1).wrapping_mul(2654435761) >> 11) % (1 << bits)).collect();
        let p = d.join(format!("{bits}bit.tif"));
        write_packed(&p, w, h, bits, &values, 3, 8, 1);
        let im = reader::open(&p, 0).unwrap_or_else(|e| panic!("{bits} bits: {e}"));
        assert_eq!(im.px, if bits < 8 { reader::Px::U8 } else { reader::Px::U16 }, "{bits} bits");
        assert_eq!(im.frame().unwrap(), values.iter().map(|v| *v as f32).collect::<Vec<_>>(), "{bits} bits");
    }

    // Strips that hold less than the image declares.
    let p = d.join("12bit_short.tif");
    write_packed(&p, w, h, 12, &values[..w * 3], 2, 8, 1);
    let mut b = std::fs::read(&p).unwrap();
    let ifd = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    b[ifd + 2 + 12 + 8..ifd + 2 + 12 + 12].copy_from_slice(&(h as u32).to_le_bytes());
    std::fs::write(&p, b).unwrap();
    assert!(reader::open(&p, 0).is_err());
}

#[test]
fn damaged_tiffs_are_refused() {
    let d = folder("damaged");
    let p = d.join("good.tif");
    write_tiff(&p, false, &[pixels(0)], &[]);
    let good = std::fs::read(&p).unwrap();

    let ifd = u32::from_le_bytes(good[4..8].try_into().unwrap()) as usize;
    let entry = |k: usize| ifd + 2 + k * 12 + 8;

    // The pixels said to start 10 bytes before the end of the file.
    let mut short = good.clone();
    let at = entry(5);
    short[at..at + 4].copy_from_slice(&(good.len() as u32 - 10).to_le_bytes());
    let q = d.join("short.tif");
    std::fs::write(&q, &short).unwrap();
    assert!(reader::open(&q, 0).is_err());

    let q = d.join("garbage.tif");
    std::fs::write(&q, b"II*\0\x08\0\0\0\xff\xff\x01\x00").unwrap();
    assert!(reader::open(&q, 0).is_err());
    assert!(metadata::read(&q).is_err());
    std::fs::write(&q, b"not a tiff").unwrap();
    assert!(reader::open(&q, 0).is_err());
    assert!(metadata::read(&q).is_err());

    // Cut off inside its directory.
    std::fs::write(&q, &good[..good.len() - 20]).unwrap();
    assert!(reader::open(&q, 0).is_err());

    // A directory declaring 100000 × 100000 px in a small file.
    let mut big = good.clone();
    for k in 0..2 {
        big[entry(k)..entry(k) + 4].copy_from_slice(&100_000u32.to_le_bytes());
    }
    std::fs::write(&q, &big).unwrap();
    assert!(reader::open(&q, 0).is_err());
}

#[test]
fn sample_files_match_tifffile() {
    let Some(dir) = std::env::var_os("TIFF_TEST_DIR").map(PathBuf::from) else {
        eprintln!("TIFF_TEST_DIR not set: skipped");
        return;
    };
    let text = std::fs::read_to_string(dir.join("reference.json")).unwrap();
    let refs: serde_json::Value = serde_json::from_str(&text).unwrap();
    for (name, r) in refs.as_object().unwrap() {
        let p = dir.join(name);
        let im = reader::open(&p, 0).unwrap();
        assert_eq!((im.w, im.h, im.frames), (r["w"].as_u64().unwrap() as usize, r["h"].as_u64().unwrap() as usize, r["frames"].as_u64().unwrap() as usize), "{name}");
        assert_eq!(im.px.name(), r["dtype"].as_str().unwrap(), "{name}");
        let px = im.frame().unwrap();
        let sum: f64 = px.iter().map(|v| *v as f64).sum();
        assert_eq!(sum, r["sum"].as_f64().unwrap(), "{name}");
        let first: Vec<f64> = px.iter().take(8).map(|v| *v as f64).collect();
        let want: Vec<f64> = r["first"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(first, want, "{name}");
        if let Some(s) = r["pixel_m"].as_f64() {
            assert_eq!((im.scale, im.unit.as_str()), (Some(s), "m"), "{name}");
        }
        let m = metadata::read(&p).unwrap();
        eprintln!("{name}: {} x {} px, {:?} {:?}, {:?} V, {:?}x, {:?}, {:?}", im.w, im.h, im.scale, im.unit, m.voltage_v, m.magnification, m.images[0].detector, m.acquired.and_then(|a| a.date.zip(a.time)));
    }
}
