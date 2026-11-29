use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use pca_core::decomp::{self, Method, Options, RowSource, Scaling, SliceRows};
use pca_core::patch::{self, PatchSettings};
use pca_core::spectrum::{self, CubeSlice, SpectrumSettings};
use pca_core::{Control, Error, Setting, filter, peaks};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.next().max(1e-12), self.next());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
    /// Poisson-like count: normal with the right variance, for means well above zero.
    fn counts(&mut self, mean: f64) -> f64 {
        (mean + mean.sqrt() * self.normal()).round().max(0.0)
    }
}

/// A lattice of bright columns with shot noise, and the same without noise.
fn lattice(n: usize, period: f64, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let mut clean = Vec::with_capacity(n * n);
    let mut noisy = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            let (u, v) = (std::f64::consts::TAU * x as f64 / period, std::f64::consts::TAU * y as f64 / period);
            let m = 60.0 + 30.0 * (u.cos() + v.cos()) + 12.0 * (u + v).cos();
            clean.push(m as f32);
            noisy.push(rng.counts(m.max(1.0)) as f32);
        }
    }
    (noisy, clean)
}

fn rmse(a: &[f32], b: &[f32]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

fn manual(r: &patch::Resolved, k: usize) -> PatchSettings {
    PatchSettings {
        half: Setting::Value(r.half),
        min_distance: Setting::Value(r.min_distance),
        threshold: Setting::Value(r.threshold),
        smooth_sigma: Setting::Value(r.smooth_sigma),
        components: Setting::Value(k),
        poisson: Setting::Value(r.poisson),
        subpixel: Setting::Value(r.subpixel),
        passes: Setting::Value(r.passes),
        peak_channel: Setting::Value(r.peak_channel),
        preview: false,
        ..PatchSettings::default()
    }
}

#[test]
fn typing_in_the_auto_values_gives_the_same_image() {
    let (img, clean) = lattice(256, 9.0, 1);
    let auto = PatchSettings { preview: false, ..PatchSettings::default() };
    let a = patch::run(&[&img], 256, 256, 0.05, &auto, &Control::none(), &mut |_| {}).unwrap();
    let m = manual(&a.settings, a.used_k);
    let b = patch::run(&[&img], 256, 256, 0.05, &m, &Control::none(), &mut |_| {}).unwrap();
    assert_eq!(a.images, b.images);
    assert!(rmse(&a.images[0], &clean) < 0.5 * rmse(&img, &clean), "denoising should cut the error at least in half");
}

#[test]
fn rebuilding_at_the_used_k_matches_the_run() {
    let (img, _) = lattice(200, 9.0, 2);
    let s = PatchSettings { preview: false, ..PatchSettings::default() };
    let r = patch::run(&[&img], 200, 200, 0.05, &s, &Control::none(), &mut |_| {}).unwrap();
    let mut again = r.model.rebuild(r.used_k, &[], 0, &Control::none()).unwrap();
    again.restore_uncovered(&[&img]);
    assert_eq!(again.images, r.images);
}

#[test]
fn stop_cancels_and_keeps_the_last_published_result() {
    let (img, _) = lattice(1024, 6.0, 3);
    let stop = AtomicBool::new(false);
    let is_stopped = || stop.load(Ordering::Relaxed);
    let report = |_: &'static str, _: f64| {};
    let ctl = Control::new(&is_stopped, &report);
    let s = PatchSettings { template_nm: 0.5, ..PatchSettings::default() };
    let mut got = Vec::new();
    let r = patch::run(&[&img], 1024, 1024, 0.05, &s, &ctl, &mut |x| {
        got.push(x);
        stop.store(true, Ordering::Relaxed); // stop as soon as the quick result arrives
    });
    assert!(matches!(r, Err(Error::Cancelled)));
    assert_eq!(got.len(), 1, "the quick result should have been published first");
    assert_eq!(got[0][0].len(), 1024 * 1024);
}

#[test]
fn progress_only_moves_forward_and_ends_at_one() {
    let (img, _) = lattice(512, 7.0, 4);
    let last = Mutex::new(Vec::<f64>::new());
    let is_stopped = || false;
    let report = |_: &'static str, f: f64| last.lock().unwrap().push(f);
    let ctl = Control::new(&is_stopped, &report);
    let s = PatchSettings { preview: false, ..PatchSettings::default() };
    patch::run(&[&img], 512, 512, 0.05, &s, &ctl, &mut |_| {}).unwrap();
    let v = last.into_inner().unwrap();
    assert!(v.len() > 5);
    assert!((v.last().unwrap() - 1.0).abs() < 1e-9);
    assert!(v.iter().all(|f| (0.0..=1.0).contains(f)));
}

#[test]
fn channels_are_denoised_together() {
    let (a, ca) = lattice(256, 9.0, 5);
    let (b, cb) = lattice(256, 9.0, 6);
    // The second channel is a signed, rescaled view of the same structure.
    let b2: Vec<f32> = b.iter().map(|v| (v - 60.0) * 40.0).collect();
    let cb2: Vec<f32> = cb.iter().map(|v| (v - 60.0) * 40.0).collect();
    let s = PatchSettings { preview: false, ..PatchSettings::default() };
    let r = patch::run(&[&a, &b2], 256, 256, 0.05, &s, &Control::none(), &mut |_| {}).unwrap();
    assert!(!r.settings.poisson, "several channels use per-channel noise scaling instead");
    assert_eq!(r.images.len(), 2);
    assert!(rmse(&r.images[0], &ca) < 0.5 * rmse(&a, &ca));
    assert!(rmse(&r.images[1], &cb2) < 0.5 * rmse(&b2, &cb2));
}

#[test]
fn peaks_on_a_known_grid() {
    let (w, h) = (128, 96);
    let mut img = vec![0.0f32; w * h];
    let mut truth = Vec::new();
    for y in (10..h - 5).step_by(16) {
        for x in (10..w - 5).step_by(16) {
            img[y * w + x] = 100.0 + 0.1 * (x + y) as f32;
            truth.push([y as u32, x as u32]);
        }
    }
    let sm = filter::gaussian(&img, w, h, 1.5, &Control::none()).unwrap();
    let thr = peaks::robust_threshold(&sm, 0.25).unwrap();
    let mut found = peaks::find_peaks(&sm, w, h, 6, thr, &Control::none()).unwrap();
    assert_eq!(found.len(), truth.len());
    found.sort();
    truth.sort();
    assert_eq!(found, truth);
}

#[test]
fn percentile_matches_a_full_sort() {
    let mut rng = Rng(9);
    for n in [1usize, 2, 17, 1000, 300_000] {
        let v: Vec<f32> = (0..n).map(|_| (rng.normal() * 3.0).exp() as f32).collect();
        let mut s = v.clone();
        s.sort_by(f32::total_cmp);
        let q = 0.999 * (n - 1) as f64;
        let i = q.floor() as usize;
        let t = q - q.floor();
        let (a, b) = (s[i] as f64, s[(i + 1).min(n - 1)] as f64);
        let want = a + (b - a) * t;
        let got = peaks::percentile(&v, 99.9).unwrap();
        assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "n={n}: {got} vs {want}");
    }
}

fn low_rank_cube(nx: usize, ny: usize, ne: usize, rank: usize) -> Vec<f32> {
    let mut rng = Rng(11);
    let shapes: Vec<Vec<f64>> = (0..rank)
        .map(|k| {
            let c = (k as f64 + 0.7) / (rank as f64 + 0.4) * ne as f64;
            let s = ne as f64 / (18.0 + 3.0 * k as f64);
            (0..ne).map(|j| 3.0 + 60.0 * (-0.5 * ((j as f64 - c) / s).powi(2)).exp()).collect()
        })
        .collect();
    let mut out = Vec::with_capacity(nx * ny * ne);
    for y in 0..ny {
        for x in 0..nx {
            let (u, v) = (x as f64 / nx as f64, y as f64 / ny as f64);
            let wts: Vec<f64> = (0..rank).map(|k| 0.55 + 0.45 * (std::f64::consts::TAU * (k as f64 + 1.0) * (0.7 * u + 0.4 * v) + k as f64).sin()).collect();
            for j in 0..ne {
                let m: f64 = wts.iter().zip(&shapes).map(|(a, s)| a * s[j]).sum();
                out.push(rng.counts(m) as f32);
            }
        }
    }
    out
}

#[test]
fn spectrum_pca_finds_the_true_number_of_components() {
    let (nx, ny, ne, rank) = (48, 40, 256, 4);
    let cube = low_rank_cube(nx, ny, ne, rank);
    let src = CubeSlice { data: &cube, nx, ny, ne };
    let r = spectrum::fit(&src, nx, ny, &SpectrumSettings::default(), &Control::none()).unwrap();
    assert_eq!(r.suggestion.k, rank);
    assert!(r.decomposition.exact);
    assert_eq!(r.singular_values().len(), ne);
}

#[test]
fn exact_and_randomized_agree() {
    let (nx, ny, ne, rank) = (40, 40, 200, 3);
    let cube = low_rank_cube(nx, ny, ne, rank);
    let src = SliceRows { data: &cube, cols: ne };
    let base = Options { components: 6, scaling: Scaling::Poisson, ..Options::default() };
    let a = decomp::decompose(&src, &Options { method: Method::Exact, ..base.clone() }, &Control::none()).unwrap();
    let b = decomp::decompose(&src, &Options { method: Method::Randomized, ..base }, &Control::none()).unwrap();
    for i in 0..rank {
        let rel = (a.singular_values[i] - b.singular_values[i]).abs() / a.singular_values[i];
        assert!(rel < 1e-6, "singular value {i} differs by {rel}");
        let dot: f64 = a.component(i).iter().zip(b.component(i)).map(|(x, y)| *x as f64 * *y as f64).sum();
        assert!(dot.abs() > 0.9999, "component {i}: {dot}");
    }
}

/// Records the largest block asked for.
struct Counting<'a> {
    inner: SliceRows<'a>,
    largest: AtomicUsize,
}

impl RowSource for Counting<'_> {
    fn n_rows(&self) -> usize {
        self.inner.n_rows()
    }
    fn n_cols(&self) -> usize {
        self.inner.n_cols()
    }
    fn read(&self, start: usize, out: &mut [f32]) -> Result<(), String> {
        self.largest.fetch_max(out.len(), Ordering::Relaxed);
        self.inner.read(start, out)
    }
}

#[test]
fn spectrum_pca_reads_small_blocks_under_a_memory_limit() {
    let (nx, ny, ne, rank) = (64, 64, 128, 3);
    let cube = low_rank_cube(nx, ny, ne, rank);
    let src = Counting { inner: SliceRows { data: &cube, cols: ne }, largest: AtomicUsize::new(0) };
    let s = SpectrumSettings { memory_limit: 2 << 20, ..SpectrumSettings::default() };
    let r = spectrum::fit(&src, nx, ny, &s, &Control::none()).unwrap();
    assert!(src.largest.load(Ordering::Relaxed) * 4 < cube.len() * 4 / 4, "must not read the cube in one go");
    assert_eq!(r.suggestion.k, rank);
}

#[test]
fn negative_data_with_poisson_gives_a_clear_error() {
    let cube = vec![1.0f32, -2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let src = CubeSlice { data: &cube, nx: 2, ny: 2, ne: 2 };
    let r = spectrum::fit(&src, 2, 2, &SpectrumSettings::default(), &Control::none());
    assert!(matches!(r, Err(Error::Invalid(_))));
    // Infinite values give a clear error.
    {
        let cube = vec![1.0f32, f32::INFINITY, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let src = CubeSlice { data: &cube, nx: 2, ny: 2, ne: 2 };
        let r = spectrum::fit(&src, 2, 2, &SpectrumSettings::default(), &Control::none());
        assert!(matches!(r, Err(Error::Invalid(_))));
    }
}

/// Runs `f` on its own thread and fails if it takes longer than `secs`.
fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(std::time::Duration::from_secs(secs)).expect("still running: the search did not finish")
}

#[test]
fn percentile_finishes_when_it_falls_between_two_large_groups() {
    // The 99.9th percentile falls exactly at the boundary between the two values.
    let mut v = vec![0f32; 4_995_000];
    v.extend(std::iter::repeat_n(1f32, 5_000));
    let p = within(20, move || peaks::percentile(&v, 99.9).unwrap());
    assert!((p - 0.001).abs() < 1e-6, "got {p}");
    // Three groups, with the wanted pair in the two upper ones.
    let mut v = vec![0f32; 4_000_000];
    v.extend(std::iter::repeat_n(0.5f32, 995_000));
    v.extend(std::iter::repeat_n(1f32, 5_000));
    let p = within(20, move || peaks::percentile(&v, 99.9).unwrap());
    assert!((p - 0.5005).abs() < 1e-6, "got {p}");
}

#[test]
fn pixels_no_patch_reached_keep_their_original_value() {
    // Atoms exactly on a 24 px grid with patches of half-size 12: the outer rows are touched only
    // by the zero edge of the patches.
    let n = 241;
    let img: Vec<f32> = (0..n * n)
        .map(|i| {
            let (y, x) = ((i / n) as f32, (i % n) as f32);
            let d = |v: f32| (v - 12.0).rem_euclid(24.0).min(24.0 - (v - 12.0).rem_euclid(24.0));
            100.0 + 400.0 * (-(d(x).powi(2) + d(y).powi(2)) / 18.0).exp()
        })
        .collect();
    let s = PatchSettings { preview: false, half: Setting::Value(12), components: Setting::Value(3), min_distance: Setting::Value(8), ..PatchSettings::default() };
    let mut seen = Vec::new();
    let r = patch::run(&[&img], n, n, 0.05, &s, &Control::none(), &mut |x| seen.push(x)).unwrap();
    let raw = r.model.rebuild(3, &[], 0, &Control::none()).unwrap();
    let unreached: Vec<usize> = (0..n * n).filter(|&i| !raw.covered[i]).collect();
    assert!(!unreached.is_empty(), "this image should leave some pixels unreached");
    for &i in &unreached {
        assert_eq!(r.images[0][i], img[i], "pixel {i} of the result");
        assert!(seen.iter().all(|x| x[0][i] == img[i]), "pixel {i} of a published result");
    }
    // A rebuild at another number of components, as the layer does.
    let mut again = r.model.rebuild(2, &[], 0, &Control::none()).unwrap();
    again.restore_uncovered(&[&img]);
    for &i in &unreached {
        assert_eq!(again.images[0][i], img[i], "pixel {i} of a rebuild");
    }
}

#[test]
fn given_the_same_peaks_the_run_with_peaks_matches_the_searching_run() {
    // The viewer finds the peaks itself and hands them over; with the peaks the searching run
    // would find, the result must be the same image.
    let (img, _) = lattice(256, 12.0, 7);
    let s = PatchSettings {
        half: Setting::Value(8),
        min_distance: Setting::Value(6),
        threshold: Setting::Value(0.25),
        smooth_sigma: Setting::Value(1.0),
        components: Setting::Value(4),
        subpixel: Setting::Value(false),
        preview: false,
        ..PatchSettings::default()
    };
    let searched = patch::run(&[&img], 256, 256, 0.05, &s, &Control::none(), &mut |_| {}).unwrap();
    let sm = filter::gaussian(&img, 256, 256, 1.0, &Control::none()).unwrap();
    let thr = peaks::robust_threshold(&sm, 0.25).unwrap();
    let found = peaks::find_peaks(&sm, 256, 256, 6, thr, &Control::none()).unwrap();
    assert_eq!(found.len(), searched.model.n_peaks);
    let given = patch::run_with_peaks(&[&img], &found, &sm, 2, 256, 256, 0.05, &s, &Control::none(), &mut |_, _| {}).unwrap();
    assert_eq!(given.images, searched.images);
    assert_eq!(given.used_k, searched.used_k);
    // Sub-pixel alignment uses the peak image's centroids, as the searching run does.
    let sub = PatchSettings { subpixel: Setting::Value(true), ..s.clone() };
    let searched = patch::run(&[&img], 256, 256, 0.05, &sub, &Control::none(), &mut |_| {}).unwrap();
    let given = patch::run_with_peaks(&[&img], &found, &sm, 2, 256, 256, 0.05, &sub, &Control::none(), &mut |_, _| {}).unwrap();
    assert_eq!(given.images, searched.images);
}

#[test]
fn round_patches_leave_the_corners_out_and_still_denoise() {
    let (img, clean) = lattice(192, 12.0, 11);
    let s = PatchSettings {
        half: Setting::Value(8),
        min_distance: Setting::Value(6),
        threshold: Setting::Value(0.25),
        smooth_sigma: Setting::Value(1.0),
        components: Setting::Value(4),
        subpixel: Setting::Value(false),
        preview: false,
        round: true,
        ..PatchSettings::default()
    };
    let r = patch::run(&[&img], 192, 192, 0.05, &s, &Control::none(), &mut |_| {}).unwrap();
    // The corners of every component are empty: they were never part of the fit.
    let (p, c) = (17usize, 8isize);
    for k in 0..4 {
        let comp = r.model.component_picture(k);
        let largest = comp.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (i, v) in comp.iter().enumerate() {
            let (y, x) = ((i / p) as isize - c, (i % p) as isize - c);
            if y * y + x * x > c * c {
                assert!(v.abs() < 1e-6 * largest, "component {k} at ({y}, {x}): {v}");
            }
        }
    }
    // It denoises about as well as square patches.
    let square = patch::run(&[&img], 192, 192, 0.05, &PatchSettings { round: false, ..s.clone() }, &Control::none(), &mut |_| {}).unwrap();
    let (before, round_err, square_err) = (rmse(&img, &clean), rmse(&r.images[0], &clean), rmse(&square.images[0], &clean));
    assert!(round_err < 0.5 * before, "round {round_err:.2} from {before:.2}");
    assert!(round_err < 1.5 * square_err, "round {round_err:.2}, square {square_err:.2}");
    assert_ne!(r.images[0], square.images[0]);
}

#[test]
fn the_automatic_patch_is_1_nm_and_0_8_nm_where_that_is_large() {
    // 1 nm at 0.02 nm a pixel: 51 px across, under the limit.
    assert_eq!(2 * patch::auto_half(1.0, 0.02) + 1, 51);
    // At 0.0082 nm (12 Mx) 1 nm is 123 px: 0.8 nm, 99 px.
    assert_eq!(2 * patch::half_from_nm(1.0, 0.0082) + 1, 123);
    assert_eq!(2 * patch::auto_half(1.0, 0.0082) + 1, 99);
    // Just over the limit: 65 px becomes 53.
    assert!(2 * patch::auto_half(1.0, 1.0 / 64.6) + 1 <= patch::LARGE_PATCH_PX);
    // Uncalibrated: 25 px, as before.
    assert_eq!(2 * patch::auto_half(1.0, 0.0) + 1, 25);
}
