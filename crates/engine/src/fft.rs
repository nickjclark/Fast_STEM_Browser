//! Fourier transforms: the plans, the 2-D transforms and the threads they run on.
//!
//! A plan for a length is made once and kept, so every part of the engine that transforms that
//! length shares it. The 2-D transforms of a real image keep the half of the spectrum that isn't
//! repeated ([`Spectrum`]); those of a complex one keep it all.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use crate::layers::dsp::{Res, transpose, zeros};
use crate::task::{Cancelled, Stop};

pub(crate) type C = Complex<f32>;

// ---------------------------------------------------------------- plans

/// The transforms of real runs of one length: forward, to the half spectrum, and back.
pub(crate) struct RealPlans {
    pub(crate) r2c: Arc<dyn RealToComplex<f32>>,
    pub(crate) c2r: Arc<dyn ComplexToReal<f32>>,
}

/// The plans for real runs of `n`.
pub(crate) fn real_plan(n: usize) -> Arc<RealPlans> {
    type Store = (RealFftPlanner<f32>, HashMap<usize, Arc<RealPlans>>);
    static P: OnceLock<Mutex<Store>> = OnceLock::new();
    let mut g = P.get_or_init(|| Mutex::new((RealFftPlanner::new(), HashMap::new()))).lock().unwrap();
    if let Some(p) = g.1.get(&n) {
        return p.clone();
    }
    let p = Arc::new(RealPlans { r2c: g.0.plan_fft_forward(n), c2r: g.0.plan_fft_inverse(n) });
    g.1.insert(n, p.clone());
    p
}

/// The plan for complex runs of `n`, forward or back.
pub(crate) fn complex_plan(n: usize, inverse: bool) -> Arc<dyn Fft<f32>> {
    type Store = (FftPlanner<f32>, HashMap<(usize, bool), Arc<dyn Fft<f32>>>);
    static P: OnceLock<Mutex<Store>> = OnceLock::new();
    let mut g = P.get_or_init(|| Mutex::new((FftPlanner::new(), HashMap::new()))).lock().unwrap();
    if let Some(p) = g.1.get(&(n, inverse)) {
        return p.clone();
    }
    let p = if inverse { g.0.plan_fft_inverse(n) } else { g.0.plan_fft_forward(n) };
    g.1.insert((n, inverse), p.clone());
    p
}

/// The f64 plans, forward only: the two places that use them transform one series at a time.
struct Plans64 {
    real: RealFftPlanner<f64>,
    complex: FftPlanner<f64>,
    r2c: HashMap<usize, Arc<dyn RealToComplex<f64>>>,
    forward: HashMap<usize, Arc<dyn Fft<f64>>>,
}

/// Most f64 plans kept. A line profile can have any length, and a plan holds a table as long as
/// its series, so past this many the plans are dropped and made again as they are asked for.
const F64_KEPT: usize = 32;

impl Plans64 {
    fn new() -> Self {
        Plans64 { real: RealFftPlanner::new(), complex: FftPlanner::new(), r2c: HashMap::new(), forward: HashMap::new() }
    }

    fn kept() -> std::sync::MutexGuard<'static, Plans64> {
        static P: OnceLock<Mutex<Plans64>> = OnceLock::new();
        P.get_or_init(|| Mutex::new(Plans64::new())).lock().unwrap()
    }

    /// Before a plan is added.
    fn make_room(&mut self) {
        if self.r2c.len() + self.forward.len() >= F64_KEPT {
            *self = Plans64::new();
        }
    }
}

/// The forward plan for real f64 runs of `n`.
pub(crate) fn real_plan_f64(n: usize) -> Arc<dyn RealToComplex<f64>> {
    let mut g = Plans64::kept();
    if let Some(p) = g.r2c.get(&n) {
        return p.clone();
    }
    g.make_room();
    let p = g.real.plan_fft_forward(n);
    g.r2c.insert(n, p.clone());
    p
}

/// The forward plan for complex f64 runs of `n`.
pub(crate) fn complex_plan_f64(n: usize) -> Arc<dyn Fft<f64>> {
    let mut g = Plans64::kept();
    if let Some(p) = g.forward.get(&n) {
        return p.clone();
    }
    g.make_room();
    let p = g.complex.plan_fft_forward(n);
    g.forward.insert(n, p.clone());
    p
}

// ---------------------------------------------------------------- threads

/// Most threads a 2-D FFT runs on. Its stages wait on memory, and on a 16-core Ryzen 9950X more
/// threads made it slower: a 2250 px FFT took 4.0 ms on 8 threads and 5.2 to 6.7 ms on 32, a
/// 1024 px one 0.7 against 1.9 ms (`fft_speed` in crates/devtools). The cosine transforms (`dct2`) are
/// not run this way: limited to 8 threads, the FFT filter took 24 ms instead of 17 at 2048 px.
const FFT_THREADS: usize = 8;

/// The FFTs' own threads: one set at the filters' priority, and one at the lowest for background
/// work (a video's frames, saving), so that work never holds up the window's own FFTs.
fn fft_pool(lowest: bool) -> Option<&'static rayon::ThreadPool> {
    static POOLS: [OnceLock<Option<rayon::ThreadPool>>; 2] = [OnceLock::new(), OnceLock::new()];
    let level = if lowest { 2 } else { 1 };
    POOLS[lowest as usize]
        .get_or_init(|| {
            // STEM_FFT_THREADS sets another limit, for timing on other computers.
            let most = std::env::var("STEM_FFT_THREADS").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(FFT_THREADS);
            let n = std::thread::available_parallelism().map_or(4, |v| v.get()).min(most);
            rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(move |i| format!("fft{level}-{i}")).start_handler(move |_| crate::background_priority(level)).build().ok()
        })
        .as_ref()
}

/// `f` on the FFT threads of the caller's priority when the caller's pool has more threads than
/// they do. A smaller pool, as when the user limits the threads, keeps its own.
pub(crate) fn on_fft_threads<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match fft_pool(crate::priority_level() >= 2) {
        Some(p) if rayon::current_num_threads() > p.current_num_threads() => p.install(f),
        _ => f(),
    }
}

// ---------------------------------------------------------------- a real image's transforms

/// The non-redundant half of a 2-D FFT of a real image, stored as `kx * h + ky` with
/// kx in 0..=w/2 and ky in 0..h (above h/2 meaning negative frequencies).
#[derive(Clone)]
pub struct Spectrum {
    pub nx: usize,
    pub h: usize,
    pub data: Vec<C>,
}

/// Each `n`-long run of `data` transformed in place, forward or back.
fn runs(data: &mut [C], n: usize, inverse: bool, stop: &Stop) -> Res<()> {
    let plan = complex_plan(n, inverse);
    data.par_chunks_mut(n).try_for_each_init(
        || vec![C::new(0.0, 0.0); plan.get_inplace_scratch_len()],
        |s, run| {
            stop.check()?;
            plan.process_with_scratch(run, s);
            Ok::<(), Cancelled>(())
        },
    )
}

/// The 2-D FFT of a real `w` x `h` image by rows: the half that isn't repeated.
pub fn rfft2(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Spectrum> {
    on_fft_threads(|| rfft2_here(src, w, h, stop))
}

fn rfft2_here(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Spectrum> {
    let nx = w / 2 + 1;
    let p = real_plan(w);
    let mut rows = zeros::<C>(nx * h);
    rows.par_chunks_mut(nx).enumerate().try_for_each_init(
        || (vec![0f32; w], vec![C::new(0.0, 0.0); p.r2c.get_scratch_len()]),
        |(t, s), (y, o)| {
            stop.check()?;
            t.copy_from_slice(&src[y * w..(y + 1) * w]);
            p.r2c.process_with_scratch(t, o, s).expect("fft sizes");
            Ok::<(), Cancelled>(())
        },
    )?;
    let mut data = transpose(&rows, nx, h);
    drop(rows);
    runs(&mut data, h, false, stop)?;
    Ok(Spectrum { nx, h, data })
}

/// As [`rfft2`], for a `w` x `h` image placed in the middle of an `n` x `n` square of zeros. Rows
/// that are all zero are skipped.
pub fn rfft2_padded(src: &[f32], w: usize, h: usize, n: usize, stop: &Stop) -> Res<Spectrum> {
    on_fft_threads(|| rfft2_padded_here(src, w, h, n, stop))
}

fn rfft2_padded_here(src: &[f32], w: usize, h: usize, n: usize, stop: &Stop) -> Res<Spectrum> {
    let nx = n / 2 + 1;
    let (x0, y0) = ((n - w) / 2, (n - h) / 2);
    let p = real_plan(n);
    let mut rows = zeros::<C>(nx * n);
    rows[y0 * nx..(y0 + h) * nx].par_chunks_mut(nx).enumerate().try_for_each_init(
        || (vec![0f32; n], vec![C::new(0.0, 0.0); p.r2c.get_scratch_len()]),
        |(t, s), (y, o)| {
            stop.check()?;
            t.fill(0.0);
            t[x0..x0 + w].copy_from_slice(&src[y * w..(y + 1) * w]);
            p.r2c.process_with_scratch(t, o, s).expect("fft sizes");
            Ok::<(), Cancelled>(())
        },
    )?;
    let mut data = transpose(&rows, nx, n);
    drop(rows);
    runs(&mut data, n, false, stop)?;
    Ok(Spectrum { nx, h: n, data })
}

/// The inverse of [`rfft2`], scaled: the `w` x `h` image a spectrum came from.
pub fn irfft2(sp: Spectrum, w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    on_fft_threads(|| irfft2_here(sp, w, h, stop))
}

fn irfft2_here(mut sp: Spectrum, w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    let nx = sp.nx;
    runs(&mut sp.data, h, true, stop)?;
    let mut rows = transpose(&sp.data, h, nx);
    drop(sp);
    let p = real_plan(w);
    let g = 1.0 / (w * h) as f32;
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).zip(rows.par_chunks_mut(nx)).try_for_each_init(
        || vec![C::new(0.0, 0.0); p.c2r.get_scratch_len()],
        |s, (o, r)| {
            stop.check()?;
            r[0].im = 0.0;
            if w % 2 == 0 {
                r[nx - 1].im = 0.0;
            }
            p.c2r.process_with_scratch(r, o, s).expect("fft sizes");
            for v in o.iter_mut() {
                *v *= g;
            }
            Ok::<(), Cancelled>(())
        },
    )?;
    Ok(out)
}

// ---------------------------------------------------------------- a complex image's transforms

/// The full complex 2-D FFT of a `w` x `h` image by rows, in place: its rows, then its columns.
/// Forward or back, neither scaled, so one after the other gives `w * h` times the image. On the
/// caller's threads.
pub fn fft2(data: &mut [C], w: usize, h: usize, inverse: bool, stop: &Stop) -> Res<()> {
    runs(data, w, inverse, stop)?;
    let mut t = transpose(data, w, h);
    runs(&mut t, h, inverse, stop)?;
    data.copy_from_slice(&transpose(&t, h, w));
    Ok(())
}

/// The full complex 2-D FFT of an image (`w` x `h` by rows), left by columns: bin (kx, ky) at
/// `kx * h + ky`. The inverse below starts from that order, so each takes one transpose, not two.
pub fn fft2_by_columns(mut data: Vec<C>, w: usize, h: usize, stop: &Stop) -> Res<Vec<C>> {
    runs(&mut data, w, false, stop)?;
    let mut t = transpose(&data, w, h);
    drop(data);
    runs(&mut t, h, false, stop)?;
    Ok(t)
}

/// The inverse of [`fft2_by_columns`], not scaled: a spectrum by columns back to an image by rows.
pub fn ifft2_from_columns(mut t: Vec<C>, w: usize, h: usize, stop: &Stop) -> Res<Vec<C>> {
    runs(&mut t, h, true, stop)?;
    let mut data = transpose(&t, h, w);
    drop(t);
    runs(&mut data, w, true, stop)?;
    Ok(data)
}

#[cfg(test)]
mod tests {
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
}
