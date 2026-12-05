use super::*;

#[test]
fn a_matrix_sent_by_rows_gives_the_same_products() {
    let Ok(gpu) = Gpu::new() else {
        eprintln!("no graphics card: skipped");
        return;
    };
    // Rows not a whole number of blocks; pieces of a few columns (PIECE_BYTES is 1 GB, so a
    // small budget is what makes several).
    let (n, p, l) = (1003usize, 517usize, 5usize);
    let val = |i: usize, j: usize| ((i * 7 + j * 13) % 61) as u8;
    let x: Vec<f32> = (0..p * l).map(|t| ((t % 17) as f32 - 8.0) * 0.1).collect();
    let y: Vec<f32> = (0..n * l).map(|t| ((t % 11) as f32 - 5.0) * 0.1).collect();
    for (elem, budget, host) in [(Elem::U8, u64::MAX, u64::MAX), (Elem::U16, 0, u64::MAX), (Elem::F32, u64::MAX, 0)] {
        let scale = match elem {
            Elem::U8 => 1.0,
            Elem::U16 => 300.0,
            Elem::F32 => 0.5,
        };
        let rows = |i0: usize, i1: usize, c: usize, out: &mut [u8]| -> Result<(), String> {
            let es = elem.bytes();
            for i in i0..i1 {
                for j in 0..c {
                    let at = ((i - i0) * c + j) * es;
                    match elem {
                        Elem::U8 => out[at] = val(i, j),
                        Elem::U16 => out[at..at + 2].copy_from_slice(&(val(i, j) as u16 * 300).to_le_bytes()),
                        Elem::F32 => out[at..at + 4].copy_from_slice(&(val(i, j) as f32 * 0.5).to_le_bytes()),
                    }
                }
            }
            Ok(())
        };
        let m = Matrix::from_rows(&gpu, n, p, elem, budget, host, &rows, &|_| {}).unwrap();
        let c = m.cols();
        assert_eq!(c, p, "{elem:?}: every column fits");
        let a = |i: usize, j: usize| val(i, j) as f32 * scale;
        let ax = m.mul(&x[..c * l], l, None).unwrap();
        let aty = m.mul_t(&y, l, None).unwrap();
        for cc in 0..l {
            for i in (0..n).step_by(97) {
                let want: f32 = (0..c).map(|j| a(i, j) * x[cc * p + j]).sum();
                assert!((ax[cc * n + i] - want).abs() < 1e-3 * want.abs().max(scale * 10.0), "{elem:?} A x ({i}, {cc}): {} vs {want}", ax[cc * n + i]);
            }
            for j in (0..c).step_by(31) {
                let want: f32 = (0..n).map(|i| a(i, j) * y[cc * n + i]).sum();
                assert!((aty[cc * c + j] - want).abs() < 1e-3 * want.abs().max(scale * 10.0), "{elem:?} A^T y ({j}, {cc}): {} vs {want}", aty[cc * c + j]);
            }
        }
    }
    // Pieces of 100 columns (1024 bytes each: 8 blocks of 128 rows): two on the card, one more
    // in main memory, the rest left out.
    set_piece_bytes(100 * 1024);
    let rows = |i0: usize, i1: usize, c: usize, out: &mut [u8]| -> Result<(), String> {
        for i in i0..i1 {
            for j in 0..c {
                out[(i - i0) * c + j] = val(i, j);
            }
        }
        Ok(())
    };
    let m = Matrix::from_rows(&gpu, n, p, Elem::U8, 2 * 100 * 1024, 100 * 1024, &rows, &|_| {}).unwrap();
    set_piece_bytes(PIECE_BYTES);
    let c = m.cols();
    assert_eq!((c, m.sizes()), (300, (2 * 100 * 1024, 100 * 1024, 0)));
    let ax = m.mul(&x[..c * l], l, None).unwrap();
    let aty = m.mul_t(&y, l, None).unwrap();
    for cc in 0..l {
        for i in (0..n).step_by(97) {
            let want: f32 = (0..c).map(|j| val(i, j) as f32 * x[cc * c + j]).sum();
            assert!((ax[cc * n + i] - want).abs() < 1e-3 * want.abs().max(10.0), "part: A x ({i}, {cc}): {} vs {want}", ax[cc * n + i]);
        }
        for j in (0..c).step_by(31) {
            let want: f32 = (0..n).map(|i| val(i, j) as f32 * y[cc * n + i]).sum();
            assert!((aty[cc * c + j] - want).abs() < 1e-3 * want.abs().max(10.0), "part: A^T y ({j}, {cc}): {} vs {want}", aty[cc * c + j]);
        }
    }
    // Room for none: an error, not an empty matrix.
    let rows = |_: usize, _: usize, _: usize, _: &mut [u8]| Ok(());
    assert!(Matrix::from_rows(&gpu, n, p, Elem::U8, 0, 0, &rows, &|_| {}).is_err());
    // A failing row ends it with that error.
    let rows = |i0: usize, _: usize, _: usize, _: &mut [u8]| if i0 > 0 { Err("stopped".to_string()) } else { Ok(()) };
    assert_eq!(Matrix::from_rows(&gpu, n, p, Elem::U8, u64::MAX, u64::MAX, &rows, &|_| {}).err().as_deref(), Some("stopped"));
}

#[test]
fn products_on_the_card_match_the_processor() {
    let Ok(gpu) = Gpu::new() else {
        eprintln!("no graphics card: skipped");
        return;
    };
    let (n, p, l) = (1003usize, 517usize, 5usize);
    let val = |i: usize, j: usize| ((i * 7 + j * 13) % 61) as u8;
    let x: Vec<f32> = (0..p * l).map(|t| ((t % 17) as f32 - 8.0) * 0.1).collect();
    let y: Vec<f32> = (0..n * l).map(|t| ((t % 11) as f32 - 5.0) * 0.1).collect();
    // All on the card; kept here to send across; made again for each product.
    for (elem, budget, host) in [(Elem::U8, u64::MAX, u64::MAX), (Elem::U16, 0, u64::MAX), (Elem::F32, 0, 0)] {
        let fill = |j: usize, bytes: &mut [u8]| {
            for i in 0..n {
                match elem {
                    Elem::U8 => bytes[i] = val(i, j),
                    Elem::U16 => bytes[2 * i..2 * i + 2].copy_from_slice(&(val(i, j) as u16 * 300).to_le_bytes()),
                    Elem::F32 => bytes[4 * i..4 * i + 4].copy_from_slice(&(val(i, j) as f32 * 0.5).to_le_bytes()),
                }
            }
        };
        let m = Matrix::new(&gpu, n, p, elem, budget, host, &fill, &|_| {}).unwrap();
        let (on, here, again) = m.sizes();
        assert!(if budget > 0 { on > 0 && here + again == 0 } else if host > 0 { here > 0 && on + again == 0 } else { again > 0 && on + here == 0 }, "{elem:?}: {on} {here} {again}");
        let scale = match elem {
            Elem::U8 => 1.0,
            Elem::U16 => 300.0,
            Elem::F32 => 0.5,
        };
        let a = |i: usize, j: usize| val(i, j) as f32 * scale;
        let ax = m.mul(&x, l, Some(&fill)).unwrap();
        let aty = m.mul_t(&y, l, Some(&fill)).unwrap();
        let sq = m.mul_t_squares(&y, l, Some(&fill)).unwrap();
        for c in 0..l {
            for j in (0..p).step_by(29) {
                let want: f64 = (0..n).map(|i| (a(i, j) as f64).powi(2) * y[c * n + i] as f64).sum();
                let size: f64 = (0..n).map(|i| (a(i, j) as f64).powi(2) * (y[c * n + i] as f64).abs()).sum();
                assert!((sq[c * p + j] as f64 - want).abs() < 1e-5 * size.max(1.0), "{elem:?} (A o A)^T y ({j}, {c}): {} vs {want}", sq[c * p + j]);
            }
            for i in (0..n).step_by(97) {
                let want: f32 = (0..p).map(|j| a(i, j) * x[c * p + j]).sum();
                assert!((ax[c * n + i] - want).abs() < 1e-3 * want.abs().max(scale * 10.0), "{elem:?} A x ({i}, {c}): {} vs {want}", ax[c * n + i]);
            }
            for j in (0..p).step_by(31) {
                let want: f32 = (0..n).map(|i| a(i, j) * y[c * n + i]).sum();
                assert!((aty[c * p + j] - want).abs() < 1e-3 * want.abs().max(scale * 10.0), "{elem:?} A^T y ({j}, {c}): {} vs {want}", aty[c * p + j]);
            }
        }
    }
}
