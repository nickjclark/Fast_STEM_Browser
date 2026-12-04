//! Command-line runner used by the checks in `verify/pca/`. Reads and writes raw little-endian files.
//!
//! pca_tool peaks  in.f32 W H SIGMA MIN_DIST THRESH OUT_PREFIX [threads=4]
//! pca_tool patch  a.f32[,b.f32..] W H SCALE_NM OUT_PREFIX [key=value..]
//! pca_tool si     cube.raw u16|f32 NX NY NE OUT_PREFIX [key=value..]
//! pca_tool synth  NX NY NE RANK OUT_PREFIX [key=value..]

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Mutex;
use std::time::Instant;

use fsb_pca::decomp::RowSource;
use fsb_pca::patch::{self, PatchSettings};
use fsb_pca::spectrum::{self, SpectrumPca, SpectrumSettings};
use fsb_pca::{Control, Setting, filter, peaks};

#[cfg(windows)]
fn peak_memory() -> usize {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        page_faults: u32,
        peak_ws: usize,
        ws: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        e: usize,
        f: usize,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(p: isize, c: *mut Counters, cb: u32) -> i32;
    }
    let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
    // SAFETY: `c` is a valid buffer of the size passed.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, std::mem::size_of::<Counters>() as u32) };
    c.peak_ws
}

#[cfg(not(windows))]
fn peak_memory() -> usize {
    0
}

fn read_f32(path: &str) -> Vec<f32> {
    let mut b = Vec::new();
    File::open(path).unwrap().read_to_end(&mut b).unwrap();
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn write_f32(path: &str, v: &[f32]) {
    let mut f = std::io::BufWriter::new(File::create(path).unwrap());
    for x in v {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
}

fn write_f64(path: &str, v: &[f64]) {
    let mut f = std::io::BufWriter::new(File::create(path).unwrap());
    for x in v {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
}

fn write_u32(path: &str, v: &[[u32; 2]]) {
    let mut f = std::io::BufWriter::new(File::create(path).unwrap());
    for x in v {
        f.write_all(&x[0].to_le_bytes()).unwrap();
        f.write_all(&x[1].to_le_bytes()).unwrap();
    }
}

fn keys(args: &[String]) -> HashMap<String, String> {
    args.iter().filter_map(|a| a.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn num<T: std::str::FromStr>(k: &HashMap<String, String>, name: &str) -> Setting<T> {
    match k.get(name).map(String::as_str) {
        None | Some("auto") => Setting::Auto,
        Some(v) => Setting::Value(v.parse().ok().unwrap_or_else(|| panic!("bad value for {name}"))),
    }
}

fn cmd_peaks(a: &[String]) {
    let (w, h): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let (sigma, d, rel): (f64, usize, f64) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap());
    let img = read_f32(&a[0]);
    let ctl = Control::none();
    let t = Instant::now();
    let sm = filter::gaussian(&img, w, h, sigma, &ctl).unwrap();
    let t_smooth = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let thr = peaks::robust_threshold(&sm, rel).unwrap();
    let t_pct = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let pk = peaks::find_peaks(&sm, w, h, d, thr, &ctl).unwrap();
    let t_find = t.elapsed().as_secs_f64();
    write_u32(&format!("{}_peaks.u32", a[6]), &pk);
    if w * h <= 1 << 26 {
        write_f32(&format!("{}_smooth.f32", a[6]), &sm);
    }
    println!(
        "{{\"n\":{},\"threshold\":{},\"smooth_s\":{t_smooth:.4},\"percentile_s\":{t_pct:.4},\"find_s\":{t_find:.4},\"total_s\":{:.4},\"threads\":{},\"peak_mb\":{}}}",
        pk.len(),
        thr,
        t_smooth + t_pct + t_find,
        rayon::current_num_threads(),
        peak_memory() >> 20
    );
}

fn cmd_patch(a: &[String]) {
    let paths: Vec<&str> = a[0].split(',').collect();
    let (w, h): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let scale: f64 = a[3].parse().unwrap();
    let k = keys(&a[5..]);
    let imgs: Vec<Vec<f32>> = paths.iter().map(|p| read_f32(p)).collect();
    let refs: Vec<&[f32]> = imgs.iter().map(|v| v.as_slice()).collect();
    let s = PatchSettings {
        half: num(&k, "half"),
        min_distance: num(&k, "min_distance"),
        threshold: num(&k, "threshold"),
        smooth_sigma: num(&k, "sigma"),
        components: num(&k, "k"),
        poisson: num(&k, "poisson"),
        subpixel: num(&k, "subpixel"),
        exact: num(&k, "exact"),
        passes: num(&k, "passes"),
        peak_channel: num(&k, "peak_channel"),
        template_nm: k.get("template_nm").map_or(1.0, |v| v.parse().unwrap()),
        mask_centre: k.get("mask").map_or(0, |v| v.parse().unwrap()),
        preview: k.get("preview").is_some_and(|v| v == "1"),
        ..PatchSettings::default()
    };
    let mut emitted = 0;
    let t = Instant::now();
    let mut first_ms = None;
    // STAGES=1: each stage's start, to stderr, for finding where the time goes.
    let last = Mutex::new(("", Instant::now()));
    let stages = |stage: &'static str, _f: f64| {
        let mut l = last.lock().unwrap();
        if l.0 != stage {
            eprintln!("  {:>7.3} s  {} ({:.3} s)", t.elapsed().as_secs_f64(), stage, l.1.elapsed().as_secs_f64());
            *l = (stage, Instant::now());
        }
    };
    let never = || false;
    let ctl = if std::env::var("STAGES").is_ok_and(|v| v == "1") { Control::new(&never, &stages) } else { Control::none() };
    let r = patch::run(&refs, w, h, scale, &s, &ctl, &mut |_| {
        emitted += 1;
        first_ms.get_or_insert(t.elapsed().as_secs_f64());
    })
    .unwrap();
    let secs = t.elapsed().as_secs_f64();
    for (c, img) in r.images.iter().enumerate() {
        write_f32(&format!("{}_ch{c}.f32", a[4]), img);
    }
    write_f32(&format!("{}_structure.f32", a[4]), &r.model.structure);
    write_f64(&format!("{}_sv.f64", a[4]), &r.model.decomposition.singular_values);
    let m = &r.settings;
    println!(
        "{{\"half\":{},\"min_distance\":{},\"threshold\":{},\"sigma\":{},\"poisson\":{},\"n_peaks\":{},\"n_patches\":{},\"k_auto\":{},\"k_used\":{},\"exact\":{},\"seconds\":{secs:.3},\"first_result_s\":{:.3},\"results_published\":{emitted},\"threads\":{},\"peak_mb\":{},\"noise\":{:?}}}",
        m.half,
        m.min_distance,
        m.threshold,
        m.smooth_sigma,
        m.poisson,
        r.model.n_peaks,
        r.model.centres.len(),
        r.model.suggested,
        r.used_k,
        r.model.decomposition.exact,
        first_ms.unwrap_or(secs),
        rayon::current_num_threads(),
        peak_memory() >> 20,
        r.model.noise,
    );
}

/// A cube in a raw file, read a block at a time.
struct RawCube {
    file: Mutex<File>,
    n: usize,
    ne: usize,
    u16_data: bool,
}

impl RowSource for RawCube {
    fn n_rows(&self) -> usize {
        self.n
    }
    fn n_cols(&self) -> usize {
        self.ne
    }
    fn read(&self, start: usize, out: &mut [f32]) -> Result<(), String> {
        let size = if self.u16_data { 2 } else { 4 };
        let mut buf = vec![0u8; out.len() * size];
        {
            let mut f = self.file.lock().unwrap();
            f.seek(SeekFrom::Start((start * self.ne * size) as u64)).map_err(|e| e.to_string())?;
            f.read_exact(&mut buf).map_err(|e| e.to_string())?;
        }
        if self.u16_data {
            out.iter_mut().zip(buf.chunks_exact(2)).for_each(|(o, c)| *o = u16::from_le_bytes([c[0], c[1]]) as f32);
        } else {
            out.iter_mut().zip(buf.chunks_exact(4)).for_each(|(o, c)| *o = f32::from_le_bytes(c.try_into().unwrap()));
        }
        Ok(())
    }
}

/// A cube generated on the fly: a few smooth maps times Gaussian-peak spectra, with Poisson noise.
struct SynthCube {
    nx: usize,
    ny: usize,
    ne: usize,
    spectra: Vec<Vec<f32>>,
}

impl SynthCube {
    fn new(nx: usize, ny: usize, ne: usize, rank: usize) -> Self {
        let spectra = (0..rank)
            .map(|k| {
                let c = (k as f64 + 0.7) / (rank as f64 + 0.4) * ne as f64;
                let sw = ne as f64 / (18.0 + 3.0 * k as f64);
                (0..ne)
                    .map(|j| {
                        let d = (j as f64 - c) / sw;
                        (2.0 + 40.0 * (-0.5 * d * d).exp()) as f32
                    })
                    .collect()
            })
            .collect();
        SynthCube { nx, ny, ne, spectra }
    }

    fn weight(&self, k: usize, x: usize, y: usize) -> f64 {
        let (u, v) = (x as f64 / self.nx as f64, y as f64 / self.ny as f64);
        let f = k as f64 + 1.0;
        0.55 + 0.45 * (std::f64::consts::TAU * (f * u * 0.7 + (f + 1.0) * v * 0.45) + f).sin()
    }
}

#[inline]
fn split_mix(z: &mut u64) -> u64 {
    *z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut x = *z;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Poisson sample: inversion for small means, rounded normal for large ones.
#[inline]
fn poisson(mean: f32, z: &mut u64) -> f32 {
    if mean > 25.0 {
        let r = split_mix(z);
        let (a, b) = ((r >> 32) as u32 as f32 / 4294967296.0, r as u32 as f32 / 4294967296.0);
        let g = (-2.0 * (1.0 - a).max(1e-7).ln()).sqrt() * (std::f32::consts::TAU * b).cos();
        return (mean + mean.sqrt() * g + 0.5).floor().max(0.0);
    }
    let limit = (-mean).exp();
    let (mut k, mut p) = (0.0f32, 1.0f32);
    loop {
        let r = split_mix(z);
        p *= (r >> 40) as f32 / 16777216.0;
        if p <= limit {
            return k;
        }
        k += 1.0;
    }
}

impl RowSource for SynthCube {
    fn n_rows(&self) -> usize {
        self.nx * self.ny
    }
    fn n_cols(&self) -> usize {
        self.ne
    }
    fn read(&self, start: usize, out: &mut [f32]) -> Result<(), String> {
        use rayon::prelude::*;
        out.par_chunks_mut(self.ne).enumerate().for_each_init(
            || vec![0.0f32; self.ne],
            |mean, (i, row)| {
                let idx = start + i;
                let (y, x) = (idx / self.nx, idx % self.nx);
                mean.fill(0.0);
                for (k, s) in self.spectra.iter().enumerate() {
                    let a = self.weight(k, x, y) as f32;
                    mean.iter_mut().zip(s).for_each(|(m, &v)| *m += a * v);
                }
                let mut z = (idx as u64).wrapping_mul(0x1234_5678_9ABC_DEF1) ^ 0xDEAD_BEEF;
                row.iter_mut().zip(mean.iter()).for_each(|(o, &m)| *o = poisson(m, &mut z));
            },
        );
        Ok(())
    }
}

fn si_settings(k: &HashMap<String, String>) -> SpectrumSettings {
    SpectrumSettings {
        components: num(k, "k"),
        poisson: num(k, "poisson"),
        keep: num(k, "keep"),
        exact: num(k, "exact"),
        memory_limit: k.get("memory_mb").map_or(4096, |v| v.parse::<usize>().unwrap()) << 20,
    }
}

fn report_si(r: &SpectrumPca, secs: f64, prefix: &str, save: bool) {
    let d = &r.decomposition;
    write_f64(&format!("{prefix}_sv.f64"), &d.singular_values);
    if save {
        let n = r.nx * r.ny;
        let keep = r.scores.k;
        let mut maps = Vec::with_capacity(n * keep);
        let mut spectra = Vec::with_capacity(r.ne * keep);
        for c in 0..keep {
            maps.extend(r.map(c));
            spectra.extend(r.spectrum(c));
        }
        write_f32(&format!("{prefix}_maps.f32"), &maps);
        write_f32(&format!("{prefix}_spectra.f32"), &spectra);
    }
    let top: Vec<String> = r.explained_ratio().iter().take(6).map(|v| format!("{v:.5e}")).collect();
    println!(
        "{{\"nx\":{},\"ny\":{},\"ne\":{},\"exact\":{},\"components_computed\":{},\"maps_kept\":{},\"suggested_k\":{},\"from_noise_edge\":{},\"above_noise_edge\":{},\"elbow\":{},\"noise_edge\":{:.5e},\"used_k\":{},\"seconds\":{secs:.3},\"peak_mb\":{},\"threads\":{},\"ratio_top\":[{}]}}",
        r.nx,
        r.ny,
        r.ne,
        d.exact,
        d.singular_values.len(),
        r.scores.k,
        r.suggestion.k,
        r.suggestion.from_noise_edge,
        r.suggestion.above_noise_edge,
        r.suggestion.elbow,
        r.suggestion.noise_edge,
        r.used_k,
        peak_memory() >> 20,
        rayon::current_num_threads(),
        top.join(",")
    );
}

fn cmd_si(a: &[String]) {
    let u16_data = a[1] == "u16";
    let (nx, ny, ne): (usize, usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let k = keys(&a[6..]);
    let src = RawCube { file: Mutex::new(File::open(&a[0]).unwrap()), n: nx * ny, ne, u16_data };
    let t = Instant::now();
    let r = spectrum::fit(&src, nx, ny, &si_settings(&k), &Control::none()).unwrap();
    let secs = t.elapsed().as_secs_f64();
    report_si(&r, secs, &a[5], true);
    if let Some(list) = k.get("rebuild") {
        for kk in list.split(',') {
            let n: usize = kk.parse().unwrap();
            let comps: Vec<usize> = (0..n).collect();
            let mut out = vec![0.0f32; nx * ny * ne];
            r.rebuild_block(0, &comps, &mut out);
            write_f32(&format!("{}_rebuild{n}.f32", a[5]), &out);
        }
    }
}

fn cmd_synth(a: &[String]) {
    let (nx, ny, ne, rank): (usize, usize, usize, usize) = (a[0].parse().unwrap(), a[1].parse().unwrap(), a[2].parse().unwrap(), a[3].parse().unwrap());
    let k = keys(&a[5..]);
    let src = SynthCube::new(nx, ny, ne, rank);
    let t = Instant::now();
    let r = spectrum::fit(&src, nx, ny, &si_settings(&k), &Control::none()).unwrap();
    let secs = t.elapsed().as_secs_f64();
    report_si(&r, secs, &a[4], false);
    println!("{{\"true_rank\":{rank},\"cube_gb_as_f32\":{:.1}}}", (nx * ny * ne * 4) as f64 / (1u64 << 30) as f64);
}

pub fn main() {
    let args: Vec<String> = crate::args().skip(1).collect();
    let k = keys(&args);
    let threads = k.get("threads").map_or(4, |v| v.parse().unwrap());
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let rest: Vec<String> = args[1..].to_vec();
    // Everything runs inside the pool so the linear algebra uses the same thread limit.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| match args[0].as_str() {
        "peaks" => cmd_peaks(&rest),
        "patch" => cmd_patch(&rest),
        "si" => cmd_si(&rest),
        "synth" => cmd_synth(&rest),
        other => panic!("unknown command {other}"),
    });
}
