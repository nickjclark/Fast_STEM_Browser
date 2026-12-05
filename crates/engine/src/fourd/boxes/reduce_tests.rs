use std::sync::atomic::AtomicU32;


use super::*;
use crate::fourd::Detector;
use crate::fourd::boxes::made_up::{read_scan, tiny_file};
use crate::graph::{Boxes, Graph, Node, Slot, What, Wired};
use crate::filters::{NoChannels, Stop};

/// The settings, rebuilt from the first `rebuild` if given.
fn settings(k: usize, region: usize, rebuild: Option<usize>) -> Params {
    let v = vec![Value::Num(k as f64), Value::Choice(region)];
    match rebuild {
        Some(n) => ticks(v, &(1..=n).collect::<Vec<_>>(), false),
        None => v,
    }
}

/// `v` with the settings after it at PCA's defaults, up to `n` of them.
fn padded(mut v: Params, n: usize) -> Params {
    let d = FourDReduce::pca().params(&[]);
    while v.len() < n {
        v.push(d[v.len()].default.clone());
    }
    v
}

/// `v` rebuilt from the components `t` (from 1), kept or taken away.
fn ticks(v: Params, t: &[usize], remove: bool) -> Params {
    let mut v = padded(v, FourDReduce::TICKED + 1);
    v[FourDReduce::REBUILD] = Value::Choice(1);
    v[FourDReduce::WAY] = Value::Choice(remove as usize);
    v[FourDReduce::TICKED] = Value::Weights(t.iter().map(|c| *c as f64).collect());
    v
}

fn with_poisson(v: Params, on: bool) -> Params {
    let mut v = padded(v, FourDReduce::POISSON + 1);
    v[FourDReduce::POISSON] = Value::Choice(on as usize);
    v
}

type Seen = Vec<(Quality, Made)>;

fn run_on(def: &FourDReduce, scan: &Scan, v: &Params, pass: Pass, kept: &Slot, room: &(dyn Fn(u64) -> bool + Sync)) -> (Result<Made, FilterError>, Seen) {
    let none = Vec::new();
    let wired = vec![vec![Wired { data: In::One(Data::FourD(scan.clone())), v: &none }]];
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    let mut seen = Vec::new();
    let made = def.run(&Job { inputs: &wired, v, wanted: &[true; 3], pass, frame: 0, stop: &stop, progress: &progress, note: &note, slow: None, channels: &NoChannels, kept, room }, &mut |m, q| seen.push((q, m)));
    (made, seen)
}

fn image(d: &Option<Data>) -> &Image {
    match d {
        Some(Data::Image(i)) => i,
        _ => panic!("not an image"),
    }
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    let range = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(worst <= 1e-5 * range, "worst difference {worst} of a range {range}");
}

/// The pixels an Inside or Outside disc keeps, worked out from the detector's own disc and ring.
fn kept_by(scan: &Scan, region: usize) -> Vec<bool> {
    let held = &scan.held;
    let (c, r) = bright_disc(&scan.disc_mean(), held.det).unwrap();
    let det = if region == 1 { Detector::ring(held.det, c[0], c[1], 0.0, r) } else { Detector::ring(held.det, c[0], c[1], FourDReduce::OUTSIDE_FROM * r, 1e6) };
    let mut kept = vec![false; held.det[0] * held.det[1]];
    det.pixels.iter().for_each(|(p, _)| kept[*p as usize] = true);
    kept
}

#[test]
fn the_maps_and_patterns_are_what_the_maths_makes() {
    let path = tiny_file("pca");
    let scan = read_scan(&path);
    let held = scan.held.clone();
    let hot = scan.left_out.as_ref().map(|m| m.as_slice());
    for def in [FourDReduce::pca(), FourDReduce::nmf()] {
        let want = reduce::reduce(&held, def.method, 4, hot, &Stop::never()).unwrap();
        let (made, seen) = run_on(&def, &scan, &settings(4, 0, None), Pass::Full, &Slot::default(), &|_| true);
        let made = made.unwrap();
        assert!(seen.is_empty(), "one pass makes no interim result");
        let (maps, patterns) = (image(&made[0]), image(&made[1]));
        assert_eq!((maps.w, maps.h, maps.frames, patterns.w, patterns.h, patterns.frames), (8, 8, 4, 16, 16, 4));
        if def.method == Method::Pca {
            close(&maps.data.to_vec(), &want.maps.concat());
            close(&patterns.data.to_vec(), &want.patterns.concat());
        } else {
            // NMF's sums are added in an order that changes: the fit and the shares are as good.
            let got = reduce::run(&reduce::prepare(&held, held.bin, hot, &Stop::never()).unwrap(), Method::Nmf, 4, &Stop::never()).unwrap();
            assert!((got.misfit.unwrap() - want.misfit.unwrap()).abs() < 1e-3);
            assert_eq!(maps.data.to_vec().len(), want.maps.concat().len());
        }
        // Not ticked, the scan goes through.
        assert!(matches!(&made[2], Some(Data::FourD(s)) if Arc::ptr_eq(&s.held, &held)));
    }
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn inside_and_outside_the_disc_leave_out_what_the_other_keeps_and_the_rim_between() {
    let path = tiny_file("pcaregion");
    let scan = read_scan(&path);
    let held = scan.held.clone();
    let (inside, outside) = (kept_by(&scan, 1), kept_by(&scan, 2));
    let rim = (0..inside.len()).filter(|p| !inside[*p] && !outside[*p]).count();
    assert!(rim > 0 && (0..inside.len()).all(|p| !(inside[p] && outside[p])));
    let hot = scan.left_out.as_ref().map(|m| m.as_slice());
    let (c, r) = bright_disc(&scan.disc_mean(), held.det).unwrap();
    for region in [1, 2] {
        let kept = if region == 1 { &inside } else { &outside };
        let mask = FourDReduce::region_mask(region, hot, held.det, c, r).unwrap();
        assert!((0..mask.len()).all(|p| mask[p] == (!kept[p] || hot.is_some_and(|h| h[p]))));
        let want = reduce::reduce(&held, Method::Pca, 3, Some(&mask), &Stop::never()).unwrap();
        let (made, _) = run_on(&FourDReduce::pca(), &scan, &settings(3, region, None), Pass::Full, &Slot::default(), &|_| true);
        let made = made.unwrap();
        close(&image(&made[0]).data.to_vec(), &want.maps.concat());
        close(&image(&made[1]).data.to_vec(), &want.patterns.concat());
        // What was left out is zero in every pattern.
        let patterns = image(&made[1]).data.to_vec();
        for f in 0..3 {
            assert!((0..256).all(|p| kept[p] || patterns[f * 256 + p] == 0.0));
        }
    }
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn rebuilt_gives_the_same_detector_images_as_the_rebuilt_data() {
    let path = tiny_file("pcarebuilt");
    let scan = read_scan(&path);
    let want = reduce::reduce(&scan.held, Method::Pca, 4, scan.left_out.as_ref().map(|m| m.as_slice()), &Stop::never()).unwrap();
    let (made, _) = run_on(&FourDReduce::pca(), &scan, &settings(4, 0, Some(2)), Pass::Full, &Slot::default(), &|_| true);
    let Some(Data::FourD(s)) = &made.unwrap()[2] else { panic!("not a scan") };
    assert!(s.held.is_rebuilt() && s.full.is_none());
    let det = Detector::ring(s.held.det, 8.0, 8.0, 0.0, 5.0);
    let (got, expect) = (s.held.images(&[det.clone()]).remove(0), want.rebuilt(2).images(&[det]).remove(0));
    close(&got, &expect);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_binned_scan_gives_the_binned_result_first_and_the_full_size_one_after() {
    let path = tiny_file("pcabinned");
    let one = read_scan(&path);
    let raw = one.held.clone();
    let binned = Arc::new(raw.binned(2));
    let scan = Scan { held: binned.clone(), full: Some(raw.clone()), left_out: None, left_out_full: None, ..one };
    let def = FourDReduce::pca();
    let (made, seen) = run_on(&def, &scan, &settings(3, 0, None), Pass::Full, &Slot::default(), &|_| true);
    let made = made.unwrap();
    assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), vec![Quality::Interim, Quality::Complete]);
    let quick = image(&seen[0].1[1]);
    assert_eq!((quick.w, quick.info.w, quick.part.step), (8, 16, 2));
    close(&quick.data.to_vec(), &reduce::reduce(&binned, Method::Pca, 3, None, &Stop::never()).unwrap().patterns.concat());
    let full = image(&made[1]);
    assert_eq!((full.w, full.part.step), (16, 1));
    close(&full.data.to_vec(), &reduce::reduce(&raw, Method::Pca, 3, None, &Stop::never()).unwrap().patterns.concat());
    close(&image(&made[0]).data.to_vec(), &reduce::reduce(&raw, Method::Pca, 3, None, &Stop::never()).unwrap().maps.concat());
    // The quick pass alone stops at the binned result.
    let (made, seen) = run_on(&def, &scan, &settings(3, 0, None), Pass::Quick, &Slot::default(), &|_| true);
    assert!(seen.is_empty() && image(&made.unwrap()[1]).w == 8);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// The scan's matrix as it is, positions by pattern pixels, without the pixels left out; with
/// each value divided by the square roots of its position's and its pixel's totals if
/// `poisson`. Also the pixels kept, and the factors (1 where not scaled).
fn dense(scan: &Scan, poisson: bool) -> (Vec<Vec<f64>>, Vec<usize>, Vec<f64>, Vec<f64>) {
    let held = &scan.held;
    let cols: Vec<usize> = (0..held.det[0] * held.det[1]).filter(|p| !scan.left_out.as_ref().is_some_and(|m| m[*p])).collect();
    let a: Vec<Vec<f64>> = (0..held.scan[0] * held.scan[1]).map(|i| {
        let pat = held.pattern(i / held.scan[1], i % held.scan[1]);
        cols.iter().map(|&j| pat[j] as f64).collect()
    }).collect();
    let (n, p) = (a.len(), cols.len());
    let inv = |t: f64| if poisson && t > 0.0 { 1.0 / t.sqrt() } else if poisson { 0.0 } else { 1.0 };
    let rows: Vec<f64> = a.iter().map(|r| inv(r.iter().sum())).collect();
    let colf: Vec<f64> = (0..p).map(|j| inv((0..n).map(|i| a[i][j]).sum())).collect();
    let a = a.iter().enumerate().map(|(i, r)| r.iter().enumerate().map(|(j, v)| v * rows[i] * colf[j]).collect()).collect();
    (a, cols, rows, colf)
}

/// The eigenvalues of A^T A, largest first, and the first eigenvector.
fn eigen(a: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let p = a[0].len();
    let mut g = faer::Mat::<f64>::zeros(p, p);
    for r in a {
        for j in 0..p {
            for k in 0..p {
                g[(j, k)] += r[j] * r[k];
            }
        }
    }
    let e = g.self_adjoint_eigen(faer::Side::Lower).unwrap();
    let vals: Vec<f64> = (0..p).rev().map(|c| e.S().column_vector()[c]).collect();
    let first = (0..p).map(|j| e.U()[(j, p - 1)]).collect();
    (vals, first)
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    d.abs() / (a.iter().map(|x| x * x).sum::<f64>() * b.iter().map(|y| y * y).sum::<f64>()).sqrt()
}

/// The components the box last found.
fn found(kept: &Slot) -> Arc<Reduced> {
    kept.get::<Last>().unwrap().cells[0].0.lock().unwrap().last.clone().unwrap().2
}

#[test]
fn poisson_on_and_off_give_what_the_dense_maths_gives() {
    let path = tiny_file("poisson");
    let scan = read_scan(&path);
    for poisson in [false, true] {
        // PCA: each component's share and the first pattern, against the eigenvalues of the
        // matrix (centred when not Poisson-scaled, as the box's PCA is then).
        let kept = Slot::default();
        run_on(&FourDReduce::pca(), &scan, &with_poisson(settings(3, 0, None), poisson), Pass::Full, &kept, &|_| true).0.unwrap();
        let r = found(&kept);
        let (mut a, cols, _, colf) = dense(&scan, poisson);
        let n = a.len();
        if !poisson {
            for j in 0..cols.len() {
                let m = a.iter().map(|r| r[j]).sum::<f64>() / n as f64;
                a.iter_mut().for_each(|r| r[j] -= m);
            }
        }
        let (vals, first) = eigen(&a);
        let total: f64 = vals.iter().map(|v| v.max(0.0)).sum();
        for c in 0..2 {
            let want = vals[c] / total;
            assert!((r.weight[c] - want).abs() < 2e-3 * want.max(0.01), "Poisson {poisson}, component {c}: {} against {want}", r.weight[c]);
        }
        // The pattern in counts: scaled back by the square root of each pixel's total.
        let got: Vec<f64> = cols.iter().zip(&colf).map(|(&j, f)| r.patterns[0][j] as f64 * f).collect();
        assert!(cosine(&got, &first) > 0.999, "Poisson {poisson}: first pattern {}", cosine(&got, &first));
        assert_eq!(r.mean.as_ref().unwrap().iter().all(|v| *v == 0.0), poisson);
        // NMF: its misfit is that of the data scaled (or not) as asked, and the scan rebuilt is
        // in counts: the sum of each map times its pattern.
        let kept = Slot::default();
        let (made, _) = run_on(&FourDReduce::nmf(), &scan, &with_poisson(settings(3, 0, Some(3)), poisson), Pass::Full, &kept, &|_| true);
        let made = made.unwrap();
        let r = found(&kept);
        let (a, cols, rows, colf) = dense(&scan, poisson);
        let (mut err, mut size) = (0f64, 0f64);
        for (i, row) in a.iter().enumerate() {
            for (jj, &j) in cols.iter().enumerate() {
                let m: f64 = (0..3).map(|c| r.maps[c][i] as f64 * r.patterns[c][j] as f64).sum();
                err += (row[jj] - m * rows[i] * colf[jj]).powi(2);
                size += row[jj].powi(2);
            }
        }
        let want = (err / size).sqrt();
        assert!((r.misfit.unwrap() - want).abs() < 1e-3, "Poisson {poisson}: misfit {:?} against {want}", r.misfit);
        let Some(Data::FourD(rb)) = &made[2] else { panic!("not a scan") };
        let (i, (y, x)) = (19, (2, 3));
        let pat = rb.held.pattern(y, x);
        for &j in cols.iter().take(40) {
            let m: f32 = (0..3).map(|c| r.maps[c][i] * r.patterns[c][j]).sum();
            assert!((pat[j] - m).abs() <= 1e-4 * m.abs().max(1.0), "rebuilt {} against {m}", pat[j]);
        }
    }
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_copy_of_rebuilt_patterns_that_does_not_fit_says_so() {
    let path = tiny_file("pcaroom");
    let scan = read_scan(&path);
    let (made, _) = run_on(&FourDReduce::pca(), &scan, &settings(3, 0, Some(2)), Pass::Full, &Slot::default(), &|_| true);
    let Some(Data::FourD(rebuilt)) = &made.unwrap()[2] else { panic!("not a scan") };
    let again = FourDReduce::nmf();
    let (made, _) = run_on(&again, rebuilt, &settings(2, 0, None), Pass::Full, &Slot::default(), &|_| false);
    assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Not enough memory"));
    let (made, _) = run_on(&again, rebuilt, &settings(2, 0, None), Pass::Full, &Slot::default(), &|_| true);
    assert!(made.is_ok());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_rebuild_from_a_set_is_the_sum_of_its_maps_times_patterns_and_remove_is_the_rest() {
    let path = tiny_file("pcaset");
    let scan = read_scan(&path);
    for def in [FourDReduce::pca(), FourDReduce::nmf()] {
        let kept = Slot::default();
        let v = with_poisson(ticks(settings(4, 0, None), &[1, 3], false), def.method == Method::Nmf);
        let (made, _) = run_on(&def, &scan, &v, Pass::Full, &kept, &|_| true);
        let Some(Data::FourD(keep)) = &made.unwrap()[2] else { panic!("not a scan") };
        let r = found(&kept);
        let none = vec![0f32; r.det[0] * r.det[1]];
        let mean = if def.method == Method::Pca { r.mean.clone().unwrap() } else { none.clone() };
        // Rebuilt: the mean (PCA) and components 1 and 3, each map times its pattern.
        for (y, x) in [(0, 0), (2, 3), (7, 5)] {
            let i = y * scan.held.scan[1] + x;
            let want: Vec<f32> = (0..mean.len()).map(|p| mean[p] + r.maps[0][i] * r.patterns[0][p] + r.maps[2][i] * r.patterns[2][p]).collect();
            close(&keep.held.pattern(y, x), &want);
        }
        // Remove: the data less what Keep gives without the mean, on every pattern pixel.
        let v = with_poisson(ticks(settings(4, 0, None), &[1, 3], true), def.method == Method::Nmf);
        let (made, _) = run_on(&def, &scan, &v, Pass::Full, &kept, &|_| true);
        let Some(Data::FourD(rest)) = &made.unwrap()[2] else { panic!("not a scan") };
        assert!(!rest.held.is_rebuilt() && rest.held.det == scan.held.det);
        for (y, x) in [(0, 0), (2, 3), (7, 5)] {
            let (data, kept_part) = (scan.held.pattern(y, x), keep.held.pattern(y, x));
            let want: Vec<f32> = (0..data.len()).map(|p| data[p] - (kept_part[p] - mean[p])).collect();
            close(&rest.held.pattern(y, x), &want);
        }
        // Remove that does not fit in memory says so.
        let (made, _) = run_on(&def, &scan, &v, Pass::Full, &kept, &|_| false);
        assert!(matches!(made, Err(FilterError::Msg(m)) if m == "Not enough memory"));
    }
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn an_old_rebuild_from_the_first_n_loads_as_those_ticked() {
    let def: Arc<dyn BoxDef> = Arc::new(FourDReduce::pca());
    let mut v = padded(vec![Value::Num(8.0), Value::Choice(0), Value::Choice(1), Value::Num(3.0)], FourDReduce::TICKED + 1);
    def.upgrade(&mut v);
    assert_eq!((v[FourDReduce::REBUILD].choice(), v[FourDReduce::WAY].choice(), v[FourDReduce::TICKED].numbers()), (1, 0, vec![1, 2, 3]));
    // Read once: ticks written since are kept.
    v[FourDReduce::TICKED] = Value::Weights(vec![2.0]);
    def.upgrade(&mut v);
    assert_eq!(v[FourDReduce::TICKED].numbers(), [2]);
    // Through a saved recipe: the old names read into the ticks.
    let mut g = Graph::default();
    let mut old = padded(vec![Value::Num(8.0), Value::Choice(0), Value::Choice(1), Value::Num(2.0)], FourDReduce::TICKED + 1);
    old[FourDReduce::REBUILD] = Value::Choice(0);
    g.add(Node::new(What::Box(def.clone()), old));
    let json = crate::graph::Recipe::new(g).to_json(&crate::graph::Hooks::plain());
    let back = crate::graph::Recipe::from_json(&json, &Boxes::builtin(), &crate::graph::Hooks::plain()).unwrap();
    let v = &back.graph().nodes()[0].v;
    assert_eq!((v[FourDReduce::REBUILD].choice(), v[FourDReduce::TICKED].numbers()), (1, vec![1, 2]));
    // Nothing to read when the old tick was off.
    let mut v = padded(vec![Value::Num(8.0)], FourDReduce::TICKED + 1);
    def.upgrade(&mut v);
    assert_eq!((v[FourDReduce::REBUILD].choice(), v[FourDReduce::TICKED].numbers()), (0, Vec::<usize>::new()));
    assert_eq!(list_text(&[1, 2, 4, 5, 6, 9]), "1, 2, 4–6, 9");
}
