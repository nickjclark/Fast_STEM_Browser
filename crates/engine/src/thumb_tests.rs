use super::*;

#[test]
fn a_final_thumbnail_from_every_few_rows_is_close_to_one_from_every_pixel() {
    // A lattice, a slope and noise, 2048 px, in blocks as wide as a real use's: 64 px with
    // every 8th row (a 16384 px image of 16-bit values), 32 px with every 2nd or 4th (8192 px
    // of 16 or 32-bit values).
    let n = 2048;
    let mut seed = 1u32;
    let img: Vec<f32> = (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f32, (i / n) as f32);
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
            1000.0 + 300.0 * ((x * 0.71).sin() * (y * 0.53).cos()) + 0.2 * x + 0.1 * y + 200.0 * noise
        })
        .collect();
    let d = std::env::temp_dir().join(format!("stem_thumb_rows_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join("a.npy");
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    let mut head = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({n}, {n}), }}");
    while (10 + head.len() + 1) % 64 != 0 {
        head.push(' ');
    }
    head.push('\n');
    b.extend((head.len() as u16).to_le_bytes());
    b.extend(head.as_bytes());
    b.extend(img.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(&p, b).unwrap();
    let im = crate::reader::open(&p, 0).unwrap();
    for (size, every) in [(32, 8), (64, 2), (64, 4)] {
        let all = full_every(&im, size, 1).unwrap();
        let some = full_every(&im, size, every).unwrap();
        assert_eq!((some.w, some.h), (all.w, all.h));
        let diff: Vec<i32> = all.grey.iter().zip(&some.grey).map(|(a, b)| (*a as i32 - *b as i32).abs()).collect();
        let mean = diff.iter().sum::<i32>() as f64 / diff.len() as f64;
        let max = *diff.iter().max().unwrap();
        // Of 255 grey levels: measured mean 1.1, 0.7 and 1.2, largest 5, 4 and 6.
        assert!(mean < 2.0 && max <= 10, "{size} px, every {every} rows: mean difference {mean:.2}, largest {max}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn clearing_deletes_only_the_viewers_own_thumbnails() {
    let d = std::env::temp_dir().join(format!("stem_clear_cache_{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(d.join("results")).unwrap();
    fs::create_dir_all(d.join("0123456789abcdef.thumb")).unwrap();
    let own = ["0123456789abcdef.thumb", "fedcba9876543210.tmp"];
    let others = ["notes.txt", "data.thumb", "report.tmp", "0123456789abcde.thumb", "results/0123456789abcdef.thumb"];
    fs::write(d.join(own[1]), b"x").unwrap();
    fs::write(d.join("1123456789abcdef.thumb"), b"x").unwrap();
    for f in others {
        fs::write(d.join(f), b"keep").unwrap();
    }
    let _ = Cache::clear(&d);
    assert!(d.is_dir(), "the folder itself stays");
    assert!(!is_thumb_file(&d.join("0123456789ABCDEF.thumb")), "the viewer writes lower-case names");
    for f in others {
        assert!(d.join(f).is_file(), "{f} was deleted");
    }
    assert!(d.join(own[0]).is_dir(), "a folder with a thumbnail's name is not a thumbnail");
    assert!(!d.join(own[1]).exists() && !d.join("1123456789abcdef.thumb").exists(), "own thumbnails should go");
    let _ = fs::remove_dir_all(&d);
}
