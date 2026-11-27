//! A damaged file is shown as unreadable and the program carries on. Each file here declares a
//! size it can't hold: if a size were trusted, the memory request would end this test program.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use browse_core::loader::Loader;
use browse_core::{reader, thumb};
use rust_hdf5::H5File;

const H: usize = 37;
const W: usize = 41;

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("stem_damaged_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A small valid file, stored contiguously or in tiles.
fn write(path: &Path, chunked: bool) {
    let f = H5File::create(path).unwrap();
    let g = f.create_group("Data").unwrap().create_group("Image").unwrap().create_group("image0").unwrap();
    let d: Vec<u16> = (0..H * W).map(|i| i as u16).collect();
    if chunked {
        let ds = g.new_dataset::<u16>().shape([H, W, 1]).chunk(&[H, W, 1]).create("Data").unwrap();
        let bytes: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
        ds.write_chunk_at(&[0, 0, 0], &bytes).unwrap();
    } else {
        g.new_dataset::<u16>().shape([H, W, 1]).create("Data").unwrap().write_raw(&d).unwrap();
    }
    f.close().unwrap();
}

/// A well-formed file that declares this shape, in tiles, and holds no pixels.
fn declaring(path: &Path, h: usize, w: usize) {
    let f = H5File::create(path).unwrap();
    let g = f.create_group("Data").unwrap().create_group("Image").unwrap().create_group("image0").unwrap();
    g.new_dataset::<u16>().shape([h, w, 1]).chunk(&[(h / 64).max(1), (w / 64).max(1), 1]).create("Data").unwrap();
    f.close().unwrap();
}

#[test]
fn a_file_declaring_an_impossible_size_is_refused() {
    let dir = folder("sizes");
    for (h, w) in [(1usize << 19, 1usize << 19), (1 << 26, 1 << 26), (0, W), (H, 0)] {
        let p = dir.join(format!("bad_{h}_{w}.emd"));
        declaring(&p, h, w);
        assert!(reader::open(&p, 0).and_then(|im| im.frame()).is_err(), "{h} x {w} was accepted");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_valid_file_still_reads() {
    let dir = folder("valid");
    for chunked in [false, true] {
        let p = dir.join(format!("good_{chunked}.emd"));
        write(&p, chunked);
        let im = reader::open(&p, 0).unwrap();
        assert_eq!((im.w, im.h, im.frames), (W, H, 1));
        let d = im.frame().unwrap();
        assert!(d.iter().enumerate().all(|(i, v)| *v == i as u16 as f32));
        assert!(thumb::full(&im, 16).is_ok() && thumb::rough(&im, 16).is_ok());
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_file_cut_short_is_refused() {
    let dir = folder("short");
    let p = dir.join("short.emd");
    write(&p, false);
    let b = std::fs::read(&p).unwrap();
    std::fs::write(&p, &b[..b.len() - 2 * W]).unwrap();
    assert!(reader::open(&p, 0).and_then(|im| im.frame()).is_err());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn read_ahead_past_a_damaged_file_shows_it_as_unreadable_and_carries_on() {
    let dir = folder("ahead");
    let (good1, bad, good2) = (dir.join("a.emd"), dir.join("b.emd"), dir.join("c.emd"));
    write(&good1, false);
    declaring(&bad, 1 << 19, 1 << 19);
    write(&good2, true);
    let l = Loader::new(2, 1 << 24, Box::new(|| {}));
    l.want(vec![(1, 0, good1, true), (2, 0, bad, false), (3, 0, good2, false)]);
    let t = Instant::now();
    let done = |k: u64| l.get(k, 0);
    while done(1).is_none() || done(2).is_none() || done(3).is_none() {
        assert!(t.elapsed() < Duration::from_secs(20), "the loader stopped");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(done(1).unwrap().is_ok(), "the file before it");
    assert!(done(2).unwrap().is_err(), "the damaged file");
    let after: Arc<_> = done(3).unwrap().unwrap();
    assert_eq!((after.meta.w, after.meta.h), (W, H), "the file after it");
    drop(l);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_missing_tile_reads_as_zero_and_is_counted() {
    let dir = folder("tile");
    let p = dir.join("tile.emd");
    let value = |y: usize, x: usize| (y * 16 + x + 1) as u16;
    {
        let f = H5File::create(&p).unwrap();
        let g = f.create_group("Data").unwrap().create_group("Image").unwrap().create_group("image0").unwrap();
        let ds = g.new_dataset::<u16>().shape([16, 16, 1]).chunk(&[4, 4, 1]).create("Data").unwrap();
        for ty in 0..4 {
            for tx in 0..4 {
                if (ty, tx) == (1, 1) {
                    continue;
                }
                let bytes: Vec<u8> = (0..4).flat_map(|r| (0..4).flat_map(move |c| value(ty * 4 + r, tx * 4 + c).to_le_bytes())).collect();
                ds.write_chunk_at(&[ty, tx, 0], &bytes).unwrap();
            }
        }
        f.close().unwrap();
    }
    let im = reader::open(&p, 0).unwrap();
    assert_eq!(im.missing_tiles, 1);
    let shown = im.frame().unwrap();
    let saved = im.raw_frames(0).unwrap();
    for y in 0..16 {
        for x in 0..16 {
            let want = if (4..8).contains(&y) && (4..8).contains(&x) { 0.0 } else { value(y, x) as f32 };
            assert_eq!(shown[y * 16 + x], want, "pixel ({x}, {y}) on screen");
            let s = u16::from_le_bytes([saved[(y * 16 + x) * 2], saved[(y * 16 + x) * 2 + 1]]);
            assert_eq!(s as f32, want, "pixel ({x}, {y}) as saved");
        }
    }
    std::fs::remove_dir_all(dir).ok();
}
