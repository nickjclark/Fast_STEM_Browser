use super::*;

fn image(w: usize, h: usize) -> Vec<f32> {
    (0..w * h).map(|i| ((i * 7919) % 101) as f32 * 0.1 - 3.0 + (i % w) as f32 * 0.02).collect()
}

#[test]
fn the_complex_transforms_hold_the_real_one_s_half() {
    let st = Stop::never();
    for (w, h) in [(8, 6), (5, 7), (31, 30), (64, 48), (1, 4), (9, 1)] {
        let v = image(w, h);
        let half = rfft2(&v, w, h, &st).unwrap();
        let complex: Vec<C> = v.iter().map(|x| C::new(*x, 0.0)).collect();
        let by_columns = fft2_by_columns(complex.clone(), w, h, &st).unwrap();
        let mut by_rows = complex;
        fft2(&mut by_rows, w, h, false, &st).unwrap();
        let big = by_columns.iter().map(|z| z.norm()).fold(0f32, f32::max);
        for kx in 0..w {
            for ky in 0..h {
                // The same transforms in the same order, so the same to the bit.
                assert_eq!(by_rows[ky * w + kx], by_columns[kx * h + ky], "{w} x {h} at ({kx}, {ky})");
                if kx < half.nx {
                    assert!((half.data[kx * h + ky] - by_columns[kx * h + ky]).norm() <= 1e-5 * big, "{w} x {h} at ({kx}, {ky})");
                }
            }
        }
    }
}

#[test]
fn forward_then_back_gives_the_image() {
    let st = Stop::never();
    for (w, h) in [(8, 6), (5, 7), (31, 30), (64, 48)] {
        let v = image(w, h);
        let close = |got: &[f32]| got.iter().zip(&v).all(|(a, b)| (a - b).abs() < 1e-4);
        assert!(close(&irfft2(rfft2(&v, w, h, &st).unwrap(), w, h, &st).unwrap()), "{w} x {h}, real");
        let scale = 1.0 / (w * h) as f32;
        let mut z: Vec<C> = v.iter().map(|x| C::new(*x, 0.0)).collect();
        fft2(&mut z, w, h, false, &st).unwrap();
        fft2(&mut z, w, h, true, &st).unwrap();
        assert!(close(&z.iter().map(|z| z.re * scale).collect::<Vec<f32>>()), "{w} x {h}, by rows");
        let z: Vec<C> = v.iter().map(|x| C::new(*x, 0.0)).collect();
        let z = ifft2_from_columns(fft2_by_columns(z, w, h, &st).unwrap(), w, h, &st).unwrap();
        assert!(close(&z.iter().map(|z| z.re * scale).collect::<Vec<f32>>()), "{w} x {h}, by columns");
    }
}

#[test]
fn a_padded_image_s_transform_is_that_of_the_square_of_zeros_around_it() {
    let st = Stop::never();
    let (w, h, n) = (10, 7, 16);
    let v = image(w, h);
    let (x0, y0) = ((n - w) / 2, (n - h) / 2);
    let mut square = vec![0f32; n * n];
    for y in 0..h {
        square[(y + y0) * n + x0..(y + y0) * n + x0 + w].copy_from_slice(&v[y * w..(y + 1) * w]);
    }
    let (got, want) = (rfft2_padded(&v, w, h, n, &st).unwrap(), rfft2(&square, n, n, &st).unwrap());
    assert_eq!((got.nx, got.h), (want.nx, want.h));
    assert!(got.data == want.data);
}

#[test]
fn a_plan_is_made_once_for_a_length() {
    assert!(Arc::ptr_eq(&real_plan(40), &real_plan(40)));
    assert!(Arc::ptr_eq(&complex_plan(40, true), &complex_plan(40, true)));
    assert!(!Arc::ptr_eq(&complex_plan(40, true), &complex_plan(40, false)));
    // The f64 plans are kept too, but only so many: any number of lengths can be asked for.
    for n in 16..16 + 3 * F64_KEPT {
        assert_eq!((real_plan_f64(2 * n).len(), complex_plan_f64(n).len()), (2 * n, n));
    }
    let kept = Plans64::kept();
    assert!(kept.r2c.len() + kept.forward.len() <= F64_KEPT);
}

#[test]
fn background_work_gets_the_lowest_fft_threads_and_the_window_the_others() {
    // A pool larger than the FFT pool, so its work moves over.
    let big = rayon::ThreadPoolBuilder::new().num_threads(64).build().unwrap();
    let name = |level: Option<i32>| {
        big.install(|| {
            let (tx, rx) = std::sync::mpsc::channel();
            rayon::scope(|s| {
                s.spawn(|_| {
                    if let Some(l) = level {
                        crate::background_priority(l);
                    }
                    let n = on_fft_threads(|| std::thread::current().name().map(String::from));
                    tx.send(n).unwrap();
                })
            });
            rx.recv().unwrap()
        })
    };
    let lowest = name(Some(2)).unwrap_or_default();
    let normal = name(Some(1)).unwrap_or_default();
    assert!(lowest.starts_with("fft2-"), "{lowest}");
    assert!(normal.starts_with("fft1-"), "{normal}");
    // A pool no larger than the FFT pool keeps its own threads.
    let small = rayon::ThreadPoolBuilder::new().num_threads(2).thread_name(|i| format!("own-{i}")).build().unwrap();
    let here = small.install(|| on_fft_threads(|| std::thread::current().name().map(String::from))).unwrap_or_default();
    assert!(here.starts_with("own-"), "{here}");
}
