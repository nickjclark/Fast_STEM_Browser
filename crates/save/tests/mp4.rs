//! MP4 videos, read back with the `mp4` crate: one H.264 track of the right size, speed and
//! number of frames, main profile, and the index before the pictures.
#![cfg(feature = "mp4")]

use std::io::BufReader;
use std::path::{Path, PathBuf};

use fsb_save::IfExists;
use fsb_save::mp4::{Mp4File, mp4_size};
use fsb_save::render::RgbaImage;

fn folder(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("mp4_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Noisy stripes that move from frame to frame, in a colour map from blue to yellow.
fn picture(k: usize, w: usize, h: usize, seed: &mut u32) -> RgbaImage {
    let mut rgba = Vec::with_capacity(w * h * 4);
    for i in 0..w * h {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let x = i % w;
        let v = (((x + 3 * k) % 16) as u32 * 12 + (*seed >> 26)) as u8;
        rgba.extend_from_slice(&[v, v, 255 - v, 255]);
    }
    RgbaImage { width: w, height: h, rgba }
}

/// The top-level boxes of an MP4: (type, size).
fn boxes(bytes: &[u8]) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let mut size = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as u64;
        let kind = String::from_utf8_lossy(&bytes[at + 4..at + 8]).into_owned();
        if size == 1 {
            size = u64::from_be_bytes(bytes[at + 8..at + 16].try_into().unwrap());
        }
        out.push((kind, size));
        at += size as usize;
    }
    assert_eq!(at, bytes.len(), "the boxes fill the file");
    out
}

fn write(path: &Path, frames: usize, w: usize, h: usize, fps: f64, crf: f32) {
    let mut f = Mp4File::create(path, IfExists::Refuse, w, h, frames, fps, crf, 2).unwrap();
    let mut seed = 5;
    for k in 0..frames {
        f.add(Mp4File::convert(&picture(k, w, h, &mut seed))).unwrap();
    }
    assert_eq!(f.finish().unwrap(), path);
}

#[test]
fn an_mp4_reads_back_with_every_frame_and_its_index_first() {
    let dir = folder("read_back");
    let path = dir.join("clip.mp4");
    let (frames, w, h) = (30, 97, 64);
    write(&path, frames, w, h, 12.5, 18.0);
    // Nothing else left in the folder (the temporary file became the MP4).
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

    let bytes = std::fs::read(&path).unwrap();
    let order: Vec<String> = boxes(&bytes).into_iter().map(|b| b.0).collect();
    let (moov, mdat) = (order.iter().position(|b| b == "moov").unwrap(), order.iter().position(|b| b == "mdat").unwrap());
    assert_eq!(order[0], "ftyp");
    assert!(moov < mdat, "{order:?}");

    let mut r = mp4::Mp4Reader::read_header(BufReader::new(std::fs::File::open(&path).unwrap()), bytes.len() as u64).unwrap();
    assert_eq!(r.tracks().len(), 1);
    let track = r.tracks().values().next().unwrap();
    let id = track.track_id();
    assert_eq!(track.box_type().unwrap(), mp4::FourCC::from(mp4::BoxType::Avc1Box));
    assert_eq!((track.width() as usize, track.height() as usize), mp4_size(w, h));
    assert_eq!((track.width(), track.height()), (98, 64));
    // 12.5 frames a second: a clock of 10000 ticks a second, 800 a frame.
    assert_eq!(track.timescale(), 10_000);
    assert_eq!(track.sample_count(), frames as u32);
    assert_eq!(track.duration().as_secs_f64(), frames as f64 / 12.5);
    // Main profile.
    assert_eq!(track.sequence_parameter_set().unwrap()[1], 77);

    let mut shown = Vec::new();
    let mut keys = 0;
    for s in 1..=frames as u32 {
        let sample = r.read_sample(id, s).unwrap().unwrap();
        assert_eq!(sample.duration, 800);
        keys += sample.is_sync as usize;
        shown.push(sample.start_time as i64 + sample.rendering_offset as i64);
        // NAL units with their lengths in front, filling the sample.
        let b = &sample.bytes;
        let mut at = 0;
        while at < b.len() {
            at += 4 + u32::from_be_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        }
        assert_eq!(at, b.len());
    }
    assert!(r.read_sample(id, 1).unwrap().unwrap().is_sync);
    assert!(keys >= 1);
    // Each picture shown once, one frame apart.
    shown.sort();
    for (k, t) in shown.iter().enumerate() {
        assert_eq!(t - shown[0], 800 * k as i64);
    }
}

#[test]
fn an_mp4_left_unfinished_leaves_nothing_and_a_name_in_use_is_refused() {
    let dir = folder("unfinished");
    let path = dir.join("clip.mp4");
    {
        let mut f = Mp4File::create(&path, IfExists::Refuse, 32, 32, 10, 10.0, 18.0, 1).unwrap();
        let mut seed = 1;
        f.add(Mp4File::convert(&picture(0, 32, 32, &mut seed))).unwrap();
    }
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    std::fs::write(&path, b"x").unwrap();
    assert!(Mp4File::create(&path, IfExists::Refuse, 32, 32, 10, 10.0, 18.0, 1).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"x");
}

#[test]
fn more_detail_kept_means_a_larger_file() {
    let dir = folder("quality");
    let (fine, coarse) = (dir.join("fine.mp4"), dir.join("coarse.mp4"));
    write(&fine, 12, 64, 48, 10.0, 12.0);
    write(&coarse, 12, 64, 48, 10.0, 30.0);
    let size = |p: &Path| std::fs::metadata(p).unwrap().len();
    assert!(size(&fine) > size(&coarse), "{} {}", size(&fine), size(&coarse));
}

/// Red, green, blue and grey quarters, kept for a look with other programs (ffprobe, PyAV).
#[test]
fn colours_are_written() {
    let dir = folder("colours");
    let (w, h) = (64, 64);
    let mut rgba = Vec::with_capacity(w * h * 4);
    for i in 0..w * h {
        let (x, y) = (i % w, i / w);
        let c = match (x < w / 2, y < h / 2) {
            (true, true) => [255, 0, 0],
            (false, true) => [0, 255, 0],
            (true, false) => [0, 0, 255],
            (false, false) => [128, 128, 128],
        };
        rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
    }
    let im = RgbaImage { width: w, height: h, rgba };
    let path = dir.join("colours.mp4");
    let mut f = Mp4File::create(&path, IfExists::Refuse, w, h, 3, 10.0, 18.0, 1).unwrap();
    for _ in 0..3 {
        f.add(Mp4File::convert(&im)).unwrap();
    }
    f.finish().unwrap();
}
